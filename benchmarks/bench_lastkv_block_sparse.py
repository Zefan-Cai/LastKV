#!/usr/bin/env python3
"""Benchmark LastKV vs LastKV + Single-Indexer Block-Sparse Attention on 128K–512K Decode (R16).

Measures single-stream (B=1) HBM decode attention latency and needle-retrieval accuracy when
a single coarse block-level Top-K Indexer runs once on the shared donor KV cache and its block
shortlist is reused across all consumer layers (e.g., 9 consumer layers on Qwen4 or 31 on Llama-3).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import torch

from lastkv.ops.block_sparse_lastkv import (
    LastKVBlockSparseIndexer,
    lastkv_block_sparse_decode_attn,
)


def bench_horizon(
    seq_len: int,
    *,
    num_consumer_layers: int = 9,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    own_window: int = 2048,
    block_size: int = 128,
    top_k_blocks: int = 32,
    iters: int = 40,
    device: torch.device,
) -> Dict[str, Any]:
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    s_don = max(block_size, seq_len - own_window)

    q_layers = [torch.randn(1, num_q_heads, 1, head_dim, device=device, dtype=dtype) * 0.15 for _ in range(num_consumer_layers)]
    k_own_layers = [torch.randn(1, num_kv_heads, own_window, head_dim, device=device, dtype=dtype) * 0.15 for _ in range(num_consumer_layers)]
    v_own_layers = [torch.randn(1, num_kv_heads, own_window, head_dim, device=device, dtype=dtype) * 0.15 for _ in range(num_consumer_layers)]

    # Single shared donor KV pool across all consumer layers (LastKV!)
    k_don = torch.randn(1, num_kv_heads, s_don, head_dim, device=device, dtype=dtype) * 0.1
    v_don = torch.randn(1, num_kv_heads, s_don, head_dim, device=device, dtype=dtype) * 0.1

    # Plant strong needle in donor block #N//3 to verify single-indexer recall
    n_blks = (s_don + block_size - 1) // block_size
    needle_blk = max(0, n_blks // 3)
    q0_grp = q_layers[0].view(1, num_kv_heads, num_q_heads // num_kv_heads, 1, head_dim).mean(dim=2)
    k_don[:, :, needle_blk * block_size : min(s_don, (needle_blk + 1) * block_size), :] = q0_grp * 4.0

    centroids = LastKVBlockSparseIndexer.build_block_summaries(k_don, block_size=block_size)
    G = num_q_heads // num_kv_heads
    scale = head_dim ** -0.5

    def _run_dense_lastkv():
        out = None
        for l in range(num_consumer_layers):
            ko = torch.cat([k_own_layers[l], k_don], dim=2)
            vo = torch.cat([v_own_layers[l], v_don], dim=2)
            out = torch.nn.functional.scaled_dot_product_attention(
                q_layers[l],
                ko.repeat_interleave(G, dim=1),
                vo.repeat_interleave(G, dim=1),
                is_causal=False,
                scale=scale,
            )
        return out

    def _run_sparse_single_indexer():
        # Run coarse block Top-K Indexer ONCE across the entire network!
        shared_idx = LastKVBlockSparseIndexer.select_topk_blocks(q_layers[0], centroids, top_k_blocks=top_k_blocks)
        out = None
        bw_red = 1.0
        for l in range(num_consumer_layers):
            out, bw_red = lastkv_block_sparse_decode_attn(
                q_layers[l],
                k_own_layers[l],
                v_own_layers[l],
                k_don,
                v_don,
                shared_idx,
                block_size=block_size,
                softmax_scale=scale,
            )
        return out, shared_idx, bw_red

    # Warmup
    for _ in range(5):
        _ = _run_dense_lastkv()
        _, sidx, bw_red = _run_sparse_single_indexer()
    if device.type == "cuda":
        torch.cuda.synchronize()

    needle_recalled = needle_blk in sidx[0, 0].tolist()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = _run_dense_lastkv()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dense_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        _ = _run_sparse_single_indexer()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sparse_ms = (time.perf_counter() - t1) * 1000.0 / iters

    return {
        "seq_len": seq_len,
        "num_consumer_layers": num_consumer_layers,
        "top_k_blocks": top_k_blocks,
        "active_donor_tokens": top_k_blocks * block_size,
        "donor_bandwidth_reduction_x": round(bw_red, 2),
        "dense_lastkv_ms": round(dense_ms, 3),
        "sparse_single_indexer_ms": round(sparse_ms, 3),
        "decode_attn_speedup_x": round(dense_ms / max(sparse_ms, 1e-6), 2),
        "needle_block_recalled": bool(needle_recalled),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="R16 LastKV x Block-Sparse Single-Indexer Decode Benchmark")
    ap.add_argument("--lengths", type=str, default="65536,131072,262144,524288")
    ap.add_argument("--top-k-blocks", type=int, default=32)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, Any]] = []
    for L in [int(x) for x in args.lengths.split(",") if x.strip()]:
        row = bench_horizon(L, top_k_blocks=args.top_k_blocks, iters=args.iters, device=device)
        rows.append(row)
        print(
            f"[R16 @ {L:>6d} tok] Dense-LastKV={row['dense_lastkv_ms']:>6.2f} ms | "
            f"BlockSparse-1Idx={row['sparse_single_indexer_ms']:>6.2f} ms | "
            f"Speedup={row['decode_attn_speedup_x']:.2f}x | "
            f"BW-cut={row['donor_bandwidth_reduction_x']:.1f}x | needle={row['needle_block_recalled']}",
            flush=True,
        )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump({"benchmark": "R16_LastKV_x_BlockSparse_SingleIndexer", "rows": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
