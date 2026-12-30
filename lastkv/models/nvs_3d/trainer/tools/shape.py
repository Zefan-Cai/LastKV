#!/usr/bin/env python3
"""Compute per-GPU batch sizes and memory estimates for ``LastKV-NVS`` stage configs.

Each stage config targets a fixed GLOBAL batch size; the ``batch_size_per_gpu`` field in
each YAML is configured for a default reference cluster size. When moving to a different
GPU count, run this tool to calculate the matching per-GPU batch size:

    python3 lastkv/models/nvs_3d/trainer/tools/shape.py lastkv/models/nvs_3d/trainer/configs/lastkv_nvs_obj_256.yaml 32
    python3 lastkv/models/nvs_3d/trainer/tools/shape.py --all 32

Memory scales linearly with tokens per GPU (with ``LASTKV_SHARED_STORAGE=1``):
    90,112 tok/GPU  -> ~16.4 GiB      360,448 tok/GPU -> ~58.1 GiB   (single 80GB GPU)
    135,168 tok/GPU -> ~23.5 GiB      720,896 tok/GPU -> ~113 GiB    (exceeds 80GB GPU)
Add ~3.4 GiB for DDP gradient buckets + NCCL overhead on multi-GPU runs.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

try:
    import yaml
except ImportError:
    sys.exit("pyyaml is required: pip install pyyaml")

# Single-GPU empirical fit (80GB GPU, shared KV storage ON, perceptual loss ON): (tok/GPU, GiB)
_FIT = ((90_112, 16.38), (360_448, 58.05))
_SLOPE = (_FIT[1][1] - _FIT[0][1]) / (_FIT[1][0] - _FIT[0][0])
_FLOOR = _FIT[0][1] - _SLOPE * _FIT[0][0]
DDP_OVERHEAD = 3.4  # GiB (DDP gradient buckets + NCCL)


def estimate_gib(tok_per_gpu: int, ddp: bool = True) -> float:
    return _FLOOR + _SLOPE * tok_per_gpu + (DDP_OVERHEAD if ddp else 0.0)


def report(path: str, n_gpus: int) -> None:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    cfg = yaml.safe_load(text)
    m = re.search(r"global batch \*\*(\d+)\*\*", text)
    if not m:
        print(f"{os.path.basename(path)}: missing 'global batch **N**' header, skipping")
        return
    gb = int(m.group(1))
    img = cfg["model"]["image_size"]
    views = cfg["training"]["num_views"]
    seq = 2 * (views - 1) * (img // 8) ** 2
    in_file = cfg["training"]["batch_size_per_gpu"]

    print(f"\n{os.path.basename(path)}  (global batch {gb}, image {img}^2, {views} views)")
    if gb % n_gpus:
        divisors = [d for d in (1, 2, 4, 8, 16, 32, 64, 128) if gb % d == 0]
        print(f"  [!] global batch {gb} is not divisible by {n_gpus} GPUs without grad_accum.")
        print(f"      Divisible GPU counts: {divisors}")
        return
    bsz = gb // n_gpus
    tok = bsz * seq
    gib = estimate_gib(tok)
    flag = "OK" if gib < 78 else ("TIGHT" if gib < 80 else "EXCEEDS_80GB")
    print(f"  {n_gpus} GPUs -> bsz {bsz}  ({tok:,} tok/GPU)  est. {gib:.1f} GiB/GPU (with DDP) -> {flag}")
    if bsz != in_file:
        print(
            f"  [!] YAML sets batch_size_per_gpu={in_file}. Override with "
            f"-s training.batch_size_per_gpu {bsz} (or BSZ={bsz}) to preserve global batch {gb}."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", nargs="?", help="Path to a stage YAML config")
    ap.add_argument("n_gpus", type=int, help="Total GPU count")
    ap.add_argument("--all", action="store_true", help="Compute batch sizes for all 6 stage configs")
    args = ap.parse_args()
    if args.all:
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "lastkv_nvs_*.yaml")
        paths = sorted(glob.glob(base))
    else:
        if not args.config:
            ap.error("Provide a config path or pass --all")
        paths = [args.config]
    for p in paths:
        report(p, args.n_gpus)


if __name__ == "__main__":
    main()
