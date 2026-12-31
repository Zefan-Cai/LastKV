#!/usr/bin/env python3
"""H100 50 MB L2 Cache Residency Benchmark for Sub-64K Shared LastKV Decode (R19).

Uses CUDA-Graph captured 28-layer GQA split-K Flash-Decoding (zero Python launch
overhead) to measure true GPU silicon bandwidth on NVIDIA H100 (50 MB L2,
3.35 TB/s HBM3) across L=28 layers:
  1. Full-KV (L distinct KV buffers per step -> exceeds 50 MB L2, HBM3-bound)
  2. LastKV Shared 1-KV (default cache policy)
  3. LastKV Shared 1-KV + Triton ``eviction_policy="evict_last"`` + CUDA
     ``L2PersistingWindow`` (clamped to ``cudaDevAttrMaxPersistingL2CacheSize``)

When the shared 1-KV buffer fits inside H100's 50 MB L2 (e.g. 16K–64K FP8 =
8–32 MiB or 16K–32K BF16 = 16–32 MiB), effective cross-layer KV bandwidth
breaks past H100's 3.35 TB/s HBM3 ceiling!
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import torch

from lastkv.ops.l2_persistent_lastkv import (
    L2PersistingWindow,
    get_max_persisting_l2_bytes,
    l2_persistent_shared_kv_decode,
)


def _time_cudagraph(fn, warmup: int = 5, iters: int = 80) -> float:
    """Capture ``fn`` in a CUDA Graph and time GPU execution in microseconds."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters  # microseconds


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark H100 L2 residency for LastKV decode (R19).")
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--hq", type=int, default=16)
    parser.add_argument("--hkv", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--num-splits", type=int, default=64)
    parser.add_argument("--seq-lens", type=str, default="16384,32768,65536")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("R19 L2 persistence benchmark requires a CUDA GPU.")

    device = torch.device("cuda")
    L = args.layers
    H_q = args.hq
    H_kv = args.hkv
    D = args.head_dim
    sp = args.num_splits
    hw_l2_persist_mib = round(get_max_persisting_l2_bytes(0) / (1024**2), 2)
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]

    workspace = (
        torch.empty((H_q, sp, D), device=device, dtype=torch.float32),
        torch.empty((H_q, sp), device=device, dtype=torch.float32),
        torch.empty((H_q, D), device=device, dtype=torch.bfloat16),
        torch.empty((H_q,), device=device, dtype=torch.float32),
    )
    qs = [torch.randn(1, H_q, 1, D, device=device, dtype=torch.bfloat16) for _ in range(L)]
    rows: List[Dict] = []

    for dtype_label in ("bf16", "fp8"):
        kv_dtype = torch.bfloat16 if dtype_label == "bf16" else torch.float8_e4m3fn
        elem_bytes = 2 if dtype_label == "bf16" else 1

        for S in seq_lens:
            shared_kv = torch.randn(2, 1, H_kv, S, D, device=device, dtype=torch.bfloat16).to(kv_dtype)
            k_shared, v_shared = shared_kv[0], shared_kv[1]
            single_kv_mib = (2 * H_kv * S * D * elem_bytes) / (1024**2)
            logical_bytes_read = L * 2 * H_kv * S * D * elem_bytes

            full_kv = torch.randn(L, 2, 1, H_kv, S, D, device=device, dtype=torch.bfloat16).to(kv_dtype)
            full_kv_mib = L * single_kv_mib

            def _run_full_kv():
                for l in range(L):
                    l2_persistent_shared_kv_decode(
                        qs[l],
                        full_kv[l, 0],
                        full_kv[l, 1],
                        num_splits=sp,
                        use_evict_last=False,
                        workspace=workspace,
                    )

            def _run_lastkv_default():
                for l in range(L):
                    l2_persistent_shared_kv_decode(
                        qs[l],
                        k_shared,
                        v_shared,
                        num_splits=sp,
                        use_evict_last=False,
                        workspace=workspace,
                    )

            def _run_lastkv_l2_persist():
                for l in range(L):
                    l2_persistent_shared_kv_decode(
                        qs[l],
                        k_shared,
                        v_shared,
                        num_splits=sp,
                        use_evict_last=True,
                        workspace=workspace,
                    )

            full_us = _time_cudagraph(_run_full_kv)
            lkv_def_us = _time_cudagraph(_run_lastkv_default)
            with L2PersistingWindow(shared_kv, enabled=True) as win:
                win_active = win.active
                win_pinned_mib = round(win.pinned_bytes / (1024**2), 2)
                lkv_l2_us = _time_cudagraph(_run_lastkv_l2_persist)

            full_bw_tbs = logical_bytes_read / (full_us * 1e-6) / 1e12
            lkv_def_bw_tbs = logical_bytes_read / (lkv_def_us * 1e-6) / 1e12
            lkv_l2_bw_tbs = logical_bytes_read / (lkv_l2_us * 1e-6) / 1e12

            rows.append(
                {
                    "kv_dtype": dtype_label,
                    "seq_len": S,
                    "layers": L,
                    "full_kv_mib": round(full_kv_mib, 2),
                    "shared_1kv_mib": round(single_kv_mib, 2),
                    "fits_in_50mb_l2": bool(single_kv_mib <= 48.0),
                    "cuda_l2_window_active": win_active,
                    "cuda_l2_pinned_mib": win_pinned_mib,
                    "full_kv_us": round(full_us, 1),
                    "lastkv_default_us": round(lkv_def_us, 1),
                    "lastkv_l2_persist_us": round(lkv_l2_us, 1),
                    "full_kv_eff_bw_tbs": round(full_bw_tbs, 2),
                    "lastkv_default_eff_bw_tbs": round(lkv_def_bw_tbs, 2),
                    "lastkv_l2_persist_eff_bw_tbs": round(lkv_l2_bw_tbs, 2),
                    "exceeds_hbm3_3_35_tbs": bool(lkv_l2_bw_tbs > 3.35),
                    "speedup_vs_fullkv_x": round(full_us / max(1e-6, lkv_l2_us), 2),
                }
            )
            del full_kv, shared_kv
            torch.cuda.empty_cache()

    report = {
        "device": torch.cuda.get_device_name(0),
        "hw_max_persisting_l2_mib": hw_l2_persist_mib,
        "config": {"layers": L, "hq": H_q, "hkv": H_kv, "head_dim": D, "num_splits": sp, "cudagraph": True},
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
