"""LastKV × Block-Sparse Attention Orthogonal Composition: Single-Indexer Full-Network Reuse (R16).

Why LastKV + Block-Sparse Attention are strictly orthogonal and synergistic:
  - **LastKV** compresses the **depth axis** (``L -> 1`` shared donor KV pool, ``1/L`` memory).
  - **Block-Sparse Attention** compresses the **sequence axis** (``T -> k`` active blocks, ``O(T·k)`` bandwidth).
  - Because every consumer layer attends over the **exact same shared donor KV blocks** from
    ``L_donor``, a **single** coarse block-level Top-K Indexer run over the donor pool can be
    reused across all ``L - 1`` consumer layers—eliminating ``(L - 1)`` redundant indexer passes
    and cutting single-stream decode HBM read traffic by ``(T / (k * B_blk))``× on top of LastKV's
    ``L``× KV memory reduction!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from lastkv.ops.lse_merge import merge_lse_2way


class LastKVBlockSparseIndexer:
    """Computes coarse block centroids on the shared donor KV cache and selects Top-K blocks once."""

    def __init__(self, block_size: int = 128) -> None:
        self.block_size = int(block_size)

    @staticmethod
    def build_block_summaries(k_donor: torch.Tensor, block_size: int = 128) -> torch.Tensor:
        """Pool shared donor keys ``[B, Hkv, S, D]`` into mean block descriptors ``[B, Hkv, N_blk, D]``."""
        B, Hkv, S, D = k_donor.shape
        n_full = S // block_size
        if n_full == 0:
            return k_donor.mean(dim=2, keepdim=True)
        k_trim = k_donor[:, :, : n_full * block_size, :].view(B, Hkv, n_full, block_size, D)
        centroids = k_trim.mean(dim=3)
        rem = S - n_full * block_size
        if rem > 0:
            tail = k_donor[:, :, n_full * block_size :, :].mean(dim=2, keepdim=True)
            centroids = torch.cat([centroids, tail], dim=2)
        return centroids

    @staticmethod
    def select_topk_blocks(
        q_probe: torch.Tensor,
        k_block_centroids: torch.Tensor,
        top_k_blocks: int,
    ) -> torch.Tensor:
        """Select Top-K shared donor block indices ONCE for reuse across all consumer layers.

        Args:
            q_probe: ``[B, Hq, Sq, D]`` probe queries (e.g., from first or mean consumer head).
            k_block_centroids: ``[B, Hkv, N_blk, D]`` pooled donor key descriptors.
            top_k_blocks: Number of coarse donor blocks to retrieve per query.

        Returns:
            ``block_indices``: ``[B, Sq, K_eff]`` integer indices in ``[0, N_blk)`` shared across all layers.
        """
        B, Hq, Sq, D = q_probe.shape
        Hkv = k_block_centroids.size(1)
        N_blk = k_block_centroids.size(2)
        k_eff = min(int(top_k_blocks), N_blk)
        G = Hq // Hkv

        # Group-average query per KV head to produce one lightweight cross-layer block shortlist
        q_grp = q_probe.view(B, Hkv, G, Sq, D).mean(dim=2)  # [B, Hkv, Sq, D]
        scores = torch.matmul(q_grp.float(), k_block_centroids.float().transpose(-2, -1)) * (D ** -0.5)
        # Aggregate max-importance across KV heads so a single shared shortlist preserves all heads' needles
        agg = scores.amax(dim=1)  # [B, Sq, N_blk]
        _, top_idx = torch.topk(agg, k=k_eff, dim=-1, sorted=False)
        return top_idx


def lastkv_block_sparse_decode_attn(
    q: torch.Tensor,
    k_own: torch.Tensor,
    v_own: torch.Tensor,
    k_donor: torch.Tensor,
    v_donor: torch.Tensor,
    shared_block_indices: torch.Tensor,
    *,
    block_size: int = 128,
    softmax_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Two-zone LastKV decode attention reusing precomputed ``shared_block_indices`` across layers.

    Args:
        q: ``[B, Hq, 1, D]`` single-step decode query.
        k_own, v_own: ``[B, Hkv, S_own, D]`` local consumer window + sink tokens.
        k_donor, v_donor: ``[B, Hkv, S_don, D]`` shared donor far-history pool.
        shared_block_indices: ``[B, 1, K]`` block indices computed once by ``LastKVBlockSparseIndexer``.

    Returns:
        ``(output [B, Hq, 1, D], donor_bandwidth_reduction_x)``
    """
    B, Hq, Sq, D = q.shape
    assert Sq == 1, "Decode helper expects Sq == 1"
    Hkv = k_donor.size(1)
    S_don = k_donor.size(2)
    G = Hq // Hkv
    scale = (D ** -0.5) if softmax_scale is None else float(softmax_scale)

    # 1. Own local window SDPA + LSE
    ko = k_own.repeat_interleave(G, dim=1)
    vo = v_own.repeat_interleave(G, dim=1)
    sc_o = torch.matmul(q.float(), ko.float().transpose(-2, -1)) * scale
    lse_o = torch.logsumexp(sc_o, dim=-1)
    o_own = torch.matmul(torch.softmax(sc_o, dim=-1), vo.float()).to(q.dtype)

    if S_don == 0 or shared_block_indices.numel() == 0:
        return o_own, 1.0

    # 2. Gather ONLY the selected Top-K blocks from shared donor pool (O(K * block_size) HBM read!)
    blk_ids = shared_block_indices[:, 0, :]  # [B, K]
    offsets = torch.arange(block_size, device=q.device, dtype=torch.long)  # [block_size]
    tok_idx = (blk_ids.unsqueeze(-1) * block_size + offsets.view(1, 1, -1)).reshape(B, -1)  # [B, K*B_blk]
    valid = tok_idx < S_don
    safe_idx = tok_idx.clamp(0, S_don - 1)  # [B, M]
    gather_idx = safe_idx[:, None, :, None].expand(B, Hkv, -1, D)
    kd_sel = torch.gather(k_donor, dim=2, index=gather_idx).repeat_interleave(G, dim=1)
    vd_sel = torch.gather(v_donor, dim=2, index=gather_idx).repeat_interleave(G, dim=1)

    sc_d = torch.matmul(q.float(), kd_sel.float().transpose(-2, -1)) * scale
    sc_d = sc_d.masked_fill(~valid[:, None, None, :], float("-inf"))
    lse_d = torch.logsumexp(sc_d, dim=-1)
    o_don = torch.matmul(torch.softmax(sc_d, dim=-1), vd_sel.float()).to(q.dtype)

    # 3. Exact LSE merge across own window and sparse shared donor shortlist
    out, _ = merge_lse_2way(o_own, lse_o, o_don, lse_d, layout="bhsd")
    bw_reduction = float(S_don) / float(max(1, safe_idx.size(1)))
    return out, bw_reduction
