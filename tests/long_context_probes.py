"""Probe multi-line instructions, system framing, recall limits, and CoT rollover.

Converts a Qwen-Instruct GGUF into two bundles in a clean temporary sidecar search
path (default retrieval_tokens=32 and hierarchy-only retrieval_tokens=0), runs
tests/reading_comparison.py to separate PromptRecall from latent compression, and
evaluates five targeted prompts that exercise post-alpha-1.2.1 failure modes:

  trailing_format_line   format instruction on a new line after the question
  mcq_question_archived  question + four multi-word choices exceeding prompt_tail
  four_scattered_facts   four homogeneous facts sharing the same query terms
  system_prompt_lost     output format constraint placed in the system turn
  cot_rollover_amnesia   short prompt whose step-by-step CoT crosses chunk_size

Diagnostic mismatches are recorded in JSONL and Markdown tables and do not fail
the command.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bundle import inspect
from converter import DEFAULT_WORKER

ANSWER_TOKENS = 8
# Worker and child scripts emit UTF-8 regardless of the Windows console code page.
CHILD = {"encoding": "utf-8", "env": dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")}


def chatml(user_body, system_body=None):
    prefix = f"<|im_start|>system\n{system_body}<|im_end|>\n" if system_body else ""
    return f"{prefix}<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\n"


def targeted_probes():
    # Distractors share stopwords and format words ("the", "code", "locker", "three-digit")
    # so single-line query extraction from a trailing format line matches filler instead of Section 0.
    locker_distractors = "\n".join(
        f"Section {i}: The technician checked the blue locker and confirmed "
        "the old three-digit code was retired after the audit."
        for i in range(18)
    )
    log_fillers = "\n".join(
        f"Log {i}: routine inspection completed with status normal and zero alerts."
        for i in range(18)
    )
    return [
        {
            "name": "trailing_format_line",
            "expected": "517",
            "max_tokens": 12,
            "check": "exact",
            "prompt": chatml(
                f"Section 0: The access code for the green locker is 517.\n{locker_distractors}\n"
                "Question: What is the access code for the green locker?\n"
                "Important instruction: write only the three digits from the section above."
            ),
        },
        {
            "name": "mcq_question_archived",
            "expected": "(B) / Sendai",
            "accept": ("(B)", "Sendai"),
            "max_tokens": 12,
            "check": "any",
            "prompt": chatml(
                "Report A: Project Aurora launched in 2019 in Sapporo.\n"
                "Report B: Project Borealis launched in 2021 in Sendai.\n"
                "Report C: Project Corona launched in 2023 in Fukuoka.\n"
                "Report D: Project Delta launched in 2024 in Naha.\n"
                f"{locker_distractors}\n"
                "Question: In which city did Project Borealis launch?\n"
                "Choices:\n"
                "(A) Sapporo, the northern prefectural capital on Hokkaido island\n"
                "(B) Sendai, the largest city in the Tohoku region of Japan\n"
                "(C) Fukuoka, the major port city on the northern shore of Kyushu\n"
                "(D) Naha, the capital city of Okinawa Prefecture\n"
                "Answer with only the city name."
            ),
        },
        {
            "name": "four_scattered_facts",
            "expected": "100, 200, 300, 400",
            "accept": ("100", "200", "300", "400"),
            "max_tokens": 48,
            "check": "all_substrings",
            "prompt": chatml(
                "Q1 revenue: 100.\n"
                + "\n".join(f"Note {i}: routine log entry for department review." for i in range(6))
                + "\nQ2 revenue: 200.\n"
                + "\n".join(f"Note {i}: routine log entry for department review." for i in range(6, 12))
                + "\nQ3 revenue: 300.\n"
                + "\n".join(f"Note {i}: routine log entry for department review." for i in range(12, 18))
                + "\nQ4 revenue: 400.\n"
                + "\n".join(f"Note {i}: routine log entry for department review." for i in range(18, 24))
                + "\nList the four quarterly revenue numbers (Q1, Q2, Q3, Q4) separated by commas."
            ),
        },
        {
            "name": "system_prompt_lost",
            "expected": "<ans>517</ans>",
            "max_tokens": 16,
            "check": "exact",
            "prompt": chatml(
                f"{log_fillers}\nCompute 200 + 317.",
                system_body="Always wrap your final numeric answer in XML tags like <ans>123</ans>. Output nothing else.",
            ),
        },
        {
            "name": "cot_rollover_amnesia",
            "expected": r"\boxed{517}",
            "accept": (r"\boxed{517}",),
            "max_tokens": 192,
            "check": "all_substrings",
            "prompt": chatml(
                "Solve step by step: Start with 100, add 200, and then add 217. "
                r"Show each addition step and put the final number in \boxed{}."
            ),
        },
    ]


def matches(text, spec):
    cleaned = text.strip()
    if spec["check"] == "exact":
        return cleaned == spec["expected"]
    if spec["check"] == "any":
        return cleaned in spec["accept"]
    return all(part in cleaned for part in spec["accept"])


def run_logged(command, log, timeout, stdin=None):
    # Redirect llama.cpp stderr diagnostics to per-step log files so tables stay readable.
    with log.open("w", encoding="utf-8") as errors:
        result = subprocess.run(
            command, input=stdin, stdout=subprocess.PIPE, stderr=errors, timeout=timeout, **CHILD,
        )
    if result.returncode:
        raise SystemExit(f"{Path(command[0]).name} failed with exit code {result.returncode}; see {log}")
    return result.stdout


def convert_bundle(args, name, extra_args=()):
    bundle = args.output / f"{name}.photon"
    # Pass an empty --sidecar-dir so conversion never picks up an unrelated sidecar next to the GGUF.
    empty_sidecars = args.output / f"empty-{name}"
    empty_sidecars.mkdir(parents=True, exist_ok=True)
    run_logged(
        [
            sys.executable, ROOT / "converter.py", "--worker", args.worker,
            "convert", args.gguf, bundle, "--sidecar-dir", empty_sidecars, *extra_args,
        ],
        bundle.with_suffix(".log"),
        timeout=900,
    )
    return bundle


def run_official_suite(args, label, bundle, suite):
    stdout = run_logged(
        [
            sys.executable, ROOT / "tests" / "reading_comparison.py", args.gguf, bundle,
            "--llama-simple", args.llama_simple, "--worker", args.worker,
            "--bundle-cache", args.output / "cache", "--suite", suite,
        ],
        args.output / f"{label}-{suite}.log",
        timeout=3600,
    )
    (args.output / f"{label}-{suite}.jsonl").write_text(stdout, encoding="utf-8")
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def run_probe(args, bundle, spec):
    prompt = spec["prompt"]
    max_tokens = str(spec["max_tokens"])
    echoed = run_logged(
        [args.llama_simple, "-m", args.gguf, "-ngl", "0", "-n", max_tokens, prompt],
        args.output / f"probe-{spec['name']}-baseline.log",
        timeout=300,
    )
    if not echoed.startswith(prompt):
        raise ValueError(f"llama-simple did not echo the full prompt for {spec['name']}")
    baseline_text = echoed[len(prompt):].strip()
    hiergen = json.loads(
        run_logged(
            [
                sys.executable, ROOT / "converter.py", "--worker", args.worker, "run", bundle,
                "--bundle-cache", args.output / "cache", "--device", "cpu", "--max-tokens", max_tokens,
            ],
            args.output / f"probe-{spec['name']}-hiergen.log",
            timeout=300,
            stdin=prompt,
        )
    )
    hiergen_text = hiergen["text"].strip()
    return {
        "probe": spec["name"],
        "expected": spec["expected"],
        "prompt_tokens": hiergen["prompt_tokens"],
        "prefill_chunks": hiergen["prefill_chunks"],
        "global_positions": hiergen["global_positions"],
        "copied_archive_tokens": hiergen["copied_archive_tokens"],
        "generated_tokens": len(hiergen["tokens"]),
        "baseline": baseline_text,
        "hiergen": hiergen_text,
        "baseline_ok": matches(baseline_text, spec),
        "hiergen_ok": matches(hiergen_text, spec),
    }


def compact(text, limit=44):
    single_line = " \\n ".join(line.strip() for line in text.strip().splitlines() if line.strip())
    if len(single_line) <= limit:
        return single_line
    return "..." + single_line[-(limit - 3):]


def format_summary(official_rows, chunk_size, probe_rows):
    lines = [
        "### Official reading_comparison suites",
        "",
        "| bundle | suite | llama.cpp | HierGen | compressed | misses |",
        "|---|---|---|---|---|---|",
    ]
    for (label, suite), rows in official_rows.items():
        compressed = [
            row for row in rows if row["chunks"] > 0 or row["prompt_tokens"] + ANSWER_TOKENS > chunk_size
        ]
        misses = [
            (
                f"records={row['records']},{row['position']}:{row['hiergen'].strip()!r}"
                if "records" in row
                else f"tokens={row['target_prompt_tokens']}:{row['hiergen'].strip()!r}"
            )
            for row in rows if not row["hiergen_exact"]
        ]
        lines.append(
            f"| {label} | {suite} | {sum(r['baseline_exact'] for r in rows)}/{len(rows)} "
            f"| {sum(r['hiergen_exact'] for r in rows)}/{len(rows)} "
            f"| {sum(r['hiergen_exact'] for r in compressed)}/{len(compressed)} "
            f"| {', '.join(misses[:3]) + (' ...' if len(misses) > 3 else '') or '-'} |"
        )
    lines.extend([
        "",
        "### Targeted post-alpha-1.2.1 probes (default retrieval_tokens=32)",
        "",
        "| probe | prompt_tok | prefill_chunks | global_pos | copied_recall | expected | llama.cpp | HierGen |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ])
    for row in probe_rows:
        base_mark = "OK" if row["baseline_ok"] else "FAIL"
        hg_mark = "OK" if row["hiergen_ok"] else "FAIL"
        lines.append(
            f"| {row['probe']} | {row['prompt_tokens']} | {row['prefill_chunks']} "
            f"| {row['global_positions']} | {row['copied_archive_tokens']} | `{row['expected']}` "
            f"| {base_mark}: `{compact(row['baseline'])}` | {hg_mark}: `{compact(row['hiergen'])}` |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gguf", type=Path, help="Original Qwen-Instruct GGUF")
    parser.add_argument("output", type=Path, help="New directory for bundles, logs, JSONL, and summary.md")
    parser.add_argument("--llama-simple", required=True, type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--skip-r0", action="store_true", help="Skip the retrieval_tokens=0 baseline suites")
    args = parser.parse_args()
    args.gguf = args.gguf.resolve()
    args.llama_simple = args.llama_simple.resolve()
    args.worker = args.worker.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    default_bundle = convert_bundle(args, "default-r32")
    with default_bundle.open("rb") as stream:
        header, _, _ = inspect(stream)
    chunk_size = header["runtime"]["hierarchy"]["chunk_size"]

    official_rows = {}
    if not args.skip_r0:
        r0_bundle = convert_bundle(args, "hierarchy-only-r0", ["--retrieval-tokens", "0"])
        for suite in ("reading", "boundary"):
            official_rows["r=0", suite] = run_official_suite(args, "r0", r0_bundle, suite)
    official_rows["default(r=32)", "reading"] = run_official_suite(args, "r32", default_bundle, "reading")

    probe_rows = [run_probe(args, default_bundle, spec) for spec in targeted_probes()]
    (args.output / "probes.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in probe_rows) + "\n",
        encoding="utf-8",
    )

    summary = format_summary(official_rows, chunk_size, probe_rows)
    (args.output / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
