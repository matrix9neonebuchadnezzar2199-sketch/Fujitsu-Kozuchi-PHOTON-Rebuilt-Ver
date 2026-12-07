"""Separate the effect of the calibrated scalars from that of chunk compression itself.

Writes two sidecars that differ only in the native calibration point, packs each with
converter.py --sidecar, runs both suites of tests/reading_comparison.py, and counts
correct answers by when the first chunk was compressed.

  identity     the starting point of calibrate_native.py (slope 0, gain 1)
  zero_prefix  prefix gain near zero, so the latent prefix carries no content

If identity, zero_prefix, and any calibrated bundle passed with --bundle score the same,
the latents carry no recoverable content, and a change to the hierarchy should be judged
by whether it beats zero_prefix. Incorrect answers do not fail the command.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from gguf import GGUFReader, dequantize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bundle import inspect
from calibration_data import write_sidecar
from converter import DEFAULT_WORKER, digest

# The defaults of converter.py convert, so the sidecars match an automatically converted bundle.
CONFIG = {"chunk_size": 64, "prefix_tokens": 4, "rank": 16, "prompt_tail_tokens": 16, "training_steps": 8}
POINTS = {"identity": (0.0, 1.0), "zero_prefix": (0.0, 1e-6)}
# reading_comparison.py generates this many tokens, so a prompt this close to a boundary
# is compressed while the answer is being written.
ANSWER_TOKENS = 8
GROUPS = ("none", "during answer", "in prompt")
# The worker writes UTF-8. Child Pythons must read it the same way whatever the locale.
CHILD = {"encoding": "utf-8", "env": dict(os.environ, PYTHONUTF8="1")}


def write_sidecars(gguf, folder):
    reader = GGUFReader(gguf)
    table = next(tensor for tensor in reader.tensors if tensor.name == "token_embd.weight")
    width = int(table.shape[0])
    # Sampled as in calibrate_native.py, so identity is exactly its starting point.
    indices = np.linspace(0, len(table.data) - 1, min(512, len(table.data)), dtype=np.int64)
    sample = dequantize(table.data[indices], table.tensor_type)
    scale = float(np.sqrt(np.mean(np.square(sample, dtype=np.float64))))
    # Windows cannot remove or replace the GGUF while it is memory-mapped.
    del reader, table, sample
    rank, prefix, chunk = CONFIG["rank"], CONFIG["prefix_tokens"], CONFIG["chunk_size"]
    zeros = {
        "chunk_down": np.zeros((rank, 4 * width), dtype=np.float32),
        "chunk_up": np.zeros((width, rank), dtype=np.float32),
        "converter_down": np.zeros((rank, width), dtype=np.float32),
        "converter_up": np.zeros((prefix * width, rank), dtype=np.float32),
        "converter_bias": np.zeros((prefix, width), dtype=np.float32),
        "embedding_rms": np.array([scale], dtype=np.float32),
    }
    positions = np.linspace(-1, 1, chunk, dtype=np.float32)
    source_sha = digest(gguf)
    paths = {}
    for name, (slope, gain) in POINTS.items():
        weights = np.exp(positions * slope)
        tensors = {
            **zeros,
            "chunk_weights": weights / weights.sum(dtype=np.float64),
            "converter_gate": np.full((prefix, width), gain, dtype=np.float32),
        }
        paths[name] = folder / f"{name}.gguf"
        write_sidecar(paths[name], source_sha, CONFIG, {"ablation": name}, tensors)
    return paths


def run_logged(command, log, timeout):
    # llama.cpp logs tens of megabytes to stderr, which would bury the summary.
    with log.open("w", encoding="utf-8") as errors:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=errors, timeout=timeout, **CHILD)
    if result.returncode:
        raise SystemExit(f"{Path(command[1]).name} failed with exit code {result.returncode}; see {log}")
    return result.stdout


def pack(args, sidecar, bundle):
    # An explicit --sidecar keeps the converter from reusing another sidecar next to the GGUF.
    run_logged([
        sys.executable, ROOT / "converter.py", "--worker", args.worker, "convert", args.gguf, bundle,
        "--sidecar", sidecar, "--retrieval-tokens", str(args.retrieval_tokens),
    ], bundle.with_suffix(".log"), 600)


def compare(args, name, bundle, suite):
    stdout = run_logged([
        sys.executable, ROOT / "tests" / "reading_comparison.py", args.gguf, bundle,
        "--llama-simple", args.llama_simple, "--worker", args.worker,
        "--bundle-cache", args.output / "cache", "--suite", suite,
    ], args.output / f"{name}-{suite}.log", 3600)
    (args.output / f"{name}-{suite}.jsonl").write_text(stdout, encoding="utf-8")
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def group(row, chunk_size):
    if row["chunks"]:
        return "in prompt"
    return "during answer" if row["prompt_tokens"] + ANSWER_TOKENS > chunk_size else "none"


def score(rows, key, selected=None):
    picked = [row for row in rows if selected is None or row["group"] == selected]
    return f"{sum(row[key] for row in picked)}/{len(picked)}" if picked else "-"


def summarize(results):
    lines = [
        "| bundle | suite | llama.cpp | HierGen | " + " | ".join(f"compressed {name}" for name in GROUPS) + " |",
        "|---|---|---|---|" + "---|" * len(GROUPS),
    ]
    for (bundle, suite), rows in results.items():
        groups = " | ".join(score(rows, "hiergen_exact", group_name) for group_name in GROUPS)
        lines.append(
            f"| {bundle} | {suite} | {score(rows, 'baseline_exact')} | {score(rows, 'hiergen_exact')} | {groups} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gguf", type=Path, help="Original Qwen-Instruct GGUF")
    parser.add_argument("output", type=Path, help="New folder for sidecars, bundles, and JSONL logs")
    parser.add_argument("--llama-simple", required=True, type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--bundle", type=Path, action="append", default=[],
                        help="Also compare an existing bundle made from the same GGUF, such as a calibrated one")
    parser.add_argument("--retrieval-tokens", type=int, choices=range(65), default=0, metavar="0–64",
                        help="Prompt recall for the ablation bundles; 0 isolates the hierarchy")
    parser.add_argument("--suite", choices=("reading", "boundary", "both"), default="both")
    args = parser.parse_args()
    args.gguf = args.gguf.resolve()
    args.llama_simple = args.llama_simple.resolve()
    args.worker = args.worker.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    bundles = {}
    for name, sidecar in write_sidecars(args.gguf, args.output).items():
        bundles[name] = args.output / f"{name}.photon"
        pack(args, sidecar, bundles[name])
    for extra in args.bundle:
        if extra.stem in bundles:
            parser.error(f"bundle name {extra.stem} is already used")
        bundles[extra.stem] = extra.resolve()

    suites = ("reading", "boundary") if args.suite == "both" else (args.suite,)
    results = {}
    for name, bundle in bundles.items():
        with bundle.open("rb") as stream:
            header, _, _ = inspect(stream)
        chunk_size = header["runtime"]["hierarchy"]["chunk_size"]
        for suite in suites:
            rows = compare(args, name, bundle, suite)
            for row in rows:
                row["group"] = group(row, chunk_size)
            results[name, suite] = rows
            print(f"{name} {suite}: {score(rows, 'hiergen_exact')} correct", file=sys.stderr, flush=True)

    table = summarize(results)
    (args.output / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
