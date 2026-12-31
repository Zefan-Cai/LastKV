"""Unit tests for R18/R21 Zero-Extra-KV Top-K Layer Gated 1-Slot Fusion & Adaptive Chunks."""

from __future__ import annotations

import os
import sys

import torch


def test_topk_layer_kv_fusion_and_adaptive_chunks() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ab_dir = os.path.join(repo_root, "research", "ablations")
    if ab_dir not in sys.path:
        sys.path.insert(0, ab_dir)
    from topk_kv_fusion_ablation import (
        TopKLayerKVFusion,
        run_ablation,
        select_adaptive_chunk_boundaries,
    )
    import argparse

    # 1. Shape & zero-extra-KV invariant
    fusion = TopKLayerKVFusion(num_source_layers=3, num_kv_heads=4, head_dim=64)
    ks = [torch.randn(1, 4, 128, 64) for _ in range(3)]
    vs = [torch.randn(1, 4, 128, 64) for _ in range(3)]
    kf, vf = fusion(ks, vs)
    assert kf.shape == ks[-1].shape and vf.shape == vs[-1].shape

    # 2. Adaptive chunk boundaries tighten on high-entropy spans
    ent = torch.cat([torch.full((2048,), 1.0), torch.full((2048,), 3.5)])
    bounds = select_adaptive_chunk_boundaries(ent, min_chunk=1024, max_chunk=2048, high_entropy_threshold=2.5)
    assert bounds == [(0, 2048), (2048, 3072), (3072, 4096)]

    # 3. Synthetic multi-layer temporal binding ablation: Top-K 1-Slot Fusion beats Pure Last-1L
    out = run_ablation(
        argparse.Namespace(
            model_path="",
            data_jsonl="",
            seq_len=256,
            chunk_size=64,
            num_seqs=4,
            steps=40,
            seed=42,
            out_json="",
        )
    )
    assert out["topk_fused_1slot"]["final_mse"] < out["pure_last_1L"]["final_mse"]
    assert out["topk_fused_1slot"]["extra_kv_bytes_per_token"] == 0
