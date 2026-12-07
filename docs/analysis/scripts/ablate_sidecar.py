"""Write PHOTON sidecars that differ only in the native calibration point.

Packing each with converter.py --sidecar and running tests/reading_comparison.py
separates the effect of the calibrated scalars from that of the hierarchy itself.

  identity     the starting point of calibrate_native.py (slope 0, gain 1)
  zero_prefix  prefix gain near zero, which removes the latent prefix content

Usage: python docs/analysis/scripts/ablate_sidecar.py MODEL.gguf OUTPUT_DIR
"""
from pathlib import Path
import sys

import numpy as np
from gguf import GGUFReader, dequantize

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from calibration_data import write_sidecar
from converter import digest

# Match the defaults of converter.py convert so the bundles are comparable.
CHUNK,PREFIX,RANK,TAIL,STEPS=64,4,16,16,8
POINTS={"identity":(0.0,1.0),"zero_prefix":(0.0,1e-6)}


def main():
    source=Path(sys.argv[1]).resolve()
    output=Path(sys.argv[2]).resolve()
    output.mkdir(parents=True,exist_ok=True)
    table=next(tensor for tensor in GGUFReader(source).tensors if tensor.name=="token_embd.weight")
    width=int(table.shape[0])
    sample=dequantize(table.data[:512],table.tensor_type)
    scale=float(np.sqrt(np.mean(np.square(sample,dtype=np.float64))))
    del table,sample
    config={"chunk_size":CHUNK,"prefix_tokens":PREFIX,"rank":RANK,
            "prompt_tail_tokens":TAIL,"training_steps":STEPS}
    zeros={
        "chunk_down":np.zeros((RANK,4*width),dtype=np.float32),
        "chunk_up":np.zeros((width,RANK),dtype=np.float32),
        "converter_down":np.zeros((RANK,width),dtype=np.float32),
        "converter_up":np.zeros((PREFIX*width,RANK),dtype=np.float32),
        "converter_bias":np.zeros((PREFIX,width),dtype=np.float32),
        "embedding_rms":np.array([scale],dtype=np.float32),
    }
    positions=np.linspace(-1,1,CHUNK,dtype=np.float32)
    source_sha=digest(source)
    for name,(slope,gain) in POINTS.items():
        weights=np.exp(positions*slope)
        tensors={**zeros,"chunk_weights":weights/weights.sum(dtype=np.float64),
                 "converter_gate":np.full((PREFIX,width),gain,dtype=np.float32)}
        path=output/f"{name}.gguf"
        write_sidecar(path,source_sha,config,{"ablation":name},tensors)
        print(path)


if __name__=="__main__":
    main()
