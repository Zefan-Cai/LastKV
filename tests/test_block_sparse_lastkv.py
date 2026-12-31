"""Unit tests for LastKV × Block-Sparse Single-Indexer Reuse (R16)."""

from __future__ import annotations

import torch

from lastkv.ops.block_sparse_lastkv import (
    LastKVBlockSparseIndexer,
    lastkv_block_sparse_decode_attn,
)


def test_lastkv_block_sparse_single_indexer_exact_recovery_and_reuse() -> None:
    torch.manual_seed(16)
    B, Hq, Hkv, D = 1, 8, 2, 64
    S_don = 4096
    S_own = 256
    block_size = 128

    q = torch.randn(B, Hq, 1, D) * 0.2
    k_own = torch.randn(B, Hkv, S_own, D) * 0.2
    v_own = torch.randn(B, Hkv, S_own, D) * 0.2
    k_don = torch.randn(B, Hkv, S_don, D) * 0.1
    v_don = torch.randn(B, Hkv, S_don, D) * 0.1

    # Plant a strong needle inside donor block #13 so Top-K indexer must retrieve it
    needle_blk = 13
    q_mean = q.view(B, Hkv, Hq // Hkv, 1, D).mean(dim=2)
    k_don[:, :, needle_blk * block_size : (needle_blk + 1) * block_size, :] = q_mean * 3.0

    centroids = LastKVBlockSparseIndexer.build_block_summaries(k_don, block_size=block_size)
    assert centroids.shape == (B, Hkv, S_don // block_size, D)

    # 1. Exact full-donor parity when top_k_blocks == N_blk
    all_blks = LastKVBlockSparseIndexer.select_topk_blocks(q, centroids, top_k_blocks=S_don // block_size)
    out_full_sparse, bw_full = lastkv_block_sparse_decode_attn(
        q, k_own, v_own, k_don, v_don, all_blks, block_size=block_size
    )
    assert abs(bw_full - 1.0) < 1e-6

    # Compare against dense concatenated reference
    G = Hq // Hkv
    k_cat = torch.cat([k_own, k_don], dim=2).repeat_interleave(G, dim=1)
    v_cat = torch.cat([v_own, v_don], dim=2).repeat_interleave(G, dim=1)
    sc_ref = torch.matmul(q.float(), k_cat.float().transpose(-2, -1)) * (D ** -0.5)
    out_ref = torch.matmul(torch.softmax(sc_ref, dim=-1), v_cat.float())
    assert torch.allclose(out_full_sparse, out_ref, atol=1e-4, rtol=1e-4)

    # 2. Sparse Top-4 reuse (8x donor bandwidth reduction) retrieves needle block #13 and preserves output
    top4_blks = LastKVBlockSparseIndexer.select_topk_blocks(q, centroids, top_k_blocks=4)
    assert needle_blk in top4_blks[0, 0].tolist()
    out_top4, bw_top4 = lastkv_block_sparse_decode_attn(
        q, k_own, v_own, k_don, v_don, top4_blks, block_size=block_size
    )
    assert bw_top4 == 8.0
    assert torch.isfinite(out_top4).all()
