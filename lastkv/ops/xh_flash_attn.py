"""Differentiable 4-Head Cross-Head (1024-Dim) Causal Donor FlashAttention with Exact LSE.

Implements ``xh4_causal_attn_with_lse`` for ``H_kv = 4, head_dim = 256`` donor KV heads (e.g.,
``Qwen/Qwen3.5-4B``, ``4 x 256 = 1,024`` floats per token stored in donor ``L23`` with ZERO extra
KV cache bytes):

  - For each query ``m`` at global token position ``p = c_start + m``, attends strictly to far donor
    positions ``j in [sink_tokens, min(S_don - 1, p - chunk_size)]`` using a single summed-logit
    softmax across all 4 donor KV heads:
        ``s[i, j] = softmax_scale * sum_{h=0..3} <q_xh[i, h, :], k_don[h, j, :]>``
        ``P[i, j] = softmax_j(s[i, j])``
        ``o_xh[i, h, :] = sum_j P[i, j] * v_don[h, j, :]``   (h = 0..3)
  - Returns ``(o_xh [B, H_q, Q, 4, D], lse [B, H_q, Q] fp32)`` where queries with empty donor range
    (``p < chunk_size + sink_tokens`` or ``S_don <= sink_tokens``) return ``o_xh = 0`` and ``lse = -inf``.
  - Uses zero-spill Hopper WGMMA ``64x64`` ``BLOCK_K=64`` 2-split Triton kernels with fast unmasked
    causal interior loops for forward, ``dq``, ``dv``, and ``dk`` (separately launched only when
    ``k_don`` / ``v_don`` require gradients), propagating exact ``dLSE`` gradients through 2-way LSE merge
    with zero atomics and ``O(S)`` activation memory.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


def xh4_causal_attn_with_lse_ref(
    q_xh: torch.Tensor,
    k_don: torch.Tensor,
    v_don: torch.Tensor,
    *,
    c_start: int,
    chunk_size: int,
    sink_tokens: int,
    softmax_scale: Optional[float] = None,
    donor_excluded_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference for cross-head causal donor attention (any H_kv, any D, CPU/CUDA)."""
    B, H_q, Q, H_kv, D = q_xh.shape
    S_don = k_don.size(2)
    scale = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
    dev = q_xh.device
    orig_dtype = q_xh.dtype

    if S_don <= sink_tokens or Q == 0:
        return (
            torch.zeros((B, H_q, Q, H_kv, D), dtype=orig_dtype, device=dev),
            torch.full((B, H_q, Q), float("-inf"), dtype=torch.float32, device=dev),
        )

    k_slice = k_don[:, :, sink_tokens:, :]  # [B, H_kv, S_eff, D]
    v_slice = v_don[:, :, sink_tokens:, :]
    S_eff = k_slice.size(2)

    q_pos = torch.arange(c_start, c_start + Q, device=dev).unsqueeze(1)               # [Q, 1]
    k_pos = torch.arange(sink_tokens, sink_tokens + S_eff, device=dev).unsqueeze(0)   # [1, S_eff]
    vis = k_pos <= (q_pos - chunk_size)
    if donor_excluded_mask is not None:
        vis = vis & (~donor_excluded_mask[sink_tokens : sink_tokens + S_eff].to(dev).unsqueeze(0))

    if not vis.any():
        return (
            torch.zeros((B, H_q, Q, H_kv, D), dtype=orig_dtype, device=dev),
            torch.full((B, H_q, Q), float("-inf"), dtype=torch.float32, device=dev),
        )

    qf = q_xh.float()
    kf = k_slice.float()
    vf = v_slice.float()
    scores = torch.einsum("bhqkd,bknd->bhqn", qf, kf) * scale
    scores = scores.masked_fill(~vis.view(1, 1, Q, S_eff), float("-inf"))

    has_any = vis.any(dim=-1)  # [Q]
    m = scores.max(dim=-1).values  # [B, H_q, Q]
    m_safe = torch.where(has_any.view(1, 1, Q), m, torch.zeros_like(m))
    p = torch.exp(scores - m_safe.unsqueeze(-1))
    p = torch.where(vis.view(1, 1, Q, S_eff), p, torch.zeros_like(p))
    l_sum = p.sum(dim=-1)  # [B, H_q, Q]
    lse = torch.where(has_any.view(1, 1, Q) & (l_sum > 0.0), m_safe + torch.log(l_sum.clamp_min(1e-30)), float("-inf"))
    p_norm = p / l_sum.clamp_min(1e-30).unsqueeze(-1)
    p_norm = torch.where(has_any.view(1, 1, Q, 1), p_norm, torch.zeros_like(p_norm))

    o_xh = torch.einsum("bhqn,bknd->bhqkd", p_norm, vf).to(orig_dtype)
    return o_xh, lse


if _TRITON_AVAILABLE:

    @triton.jit
    def _xh4_fwd_2split_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        LSE_ptr,
        sq_bh,
        sq_m,
        sk_b,
        sk_n,
        sv_b,
        sv_n,
        so_bh,
        so_m,
        sl_bh,
        sl_m,
        Q_len,
        S_don,
        H_Q,
        C_START,
        CHUNK_SIZE: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Zero-spill Hopper WGMMA 64x64 K=64 2-split forward kernel on flattened [*, 1024]."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_vp = tl.program_id(2)  # 0 -> cols [0:512], 1 -> cols [512:1024]
        b = pid_bh // H_Q

        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        row_valid = offs_m < Q_len
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, 256)

        q_pos = C_START + offs_m
        min_q_pos = C_START + m_start
        max_q_pos = C_START + tl.minimum(m_start + BLOCK_M, Q_len) - 1
        hi_k = tl.minimum(S_don, max_q_pos - CHUNK_SIZE + 1)

        v_col0 = pid_vp * 512
        v_col1 = v_col0 + 256
        o_base = O_ptr + pid_bh.to(tl.int64) * so_bh + offs_m[:, None].to(tl.int64) * so_m
        lse_ptrs = LSE_ptr + pid_bh.to(tl.int64) * sl_bh + offs_m.to(tl.int64) * sl_m

        if hi_k <= SINK_TOKENS:
            z = tl.zeros((BLOCK_M, 256), dtype=O_ptr.dtype.element_ty)
            tl.store(o_base + v_col0 + offs_v[None, :], z, mask=row_valid[:, None])
            tl.store(o_base + v_col1 + offs_v[None, :], z, mask=row_valid[:, None])
            if pid_vp == 0:
                tl.store(lse_ptrs, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=row_valid)
            return

        full_k_end = tl.minimum(hi_k, tl.maximum(SINK_TOKENS, min_q_pos - CHUNK_SIZE + 1))
        n_full_tiles = (full_k_end - SINK_TOKENS) // BLOCK_N
        full_hi = SINK_TOKENS + n_full_tiles * BLOCK_N

        q_base = Q_ptr + pid_bh.to(tl.int64) * sq_bh + offs_m[:, None].to(tl.int64) * sq_m
        k_b_ptr = K_ptr + b.to(tl.int64) * sk_b
        v_b_ptr = V_ptr + b.to(tl.int64) * sv_b
        Q_DTYPE: tl.constexpr = Q_ptr.dtype.element_ty

        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        qk_scale = sm_scale * LOG2E

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)

        # Fast unmasked causal interior loop [SINK_TOKENS, full_hi)
        for k_start in range(SINK_TOKENS, full_hi, BLOCK_N):
            keys = k_start + offs_n
            k_row = k_b_ptr + keys[:, None].to(tl.int64) * sk_n
            v_row = v_b_ptr + keys[:, None].to(tl.int64) * sv_n
            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kd in range(0, 1024, BLOCK_K):
                q_sub = tl.load(q_base + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                k_sub = tl.load(k_row + kd + offs_k[None, :]).to(Q_DTYPE)
                s = tl.dot(q_sub, tl.trans(k_sub), s)
            s = s * qk_scale
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_t = p.to(Q_DTYPE)
            v0 = tl.load(v_row + v_col0 + offs_v[None, :]).to(Q_DTYPE)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_t, v0)
            v1 = tl.load(v_row + v_col1 + offs_v[None, :]).to(Q_DTYPE)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_t, v1)
            m_i = m_new

        # Masked causal boundary tail [full_hi, hi_k)
        for k_start in range(full_hi, hi_k, BLOCK_N):
            keys = k_start + offs_n
            k_valid = keys < hi_k
            k_row = k_b_ptr + keys[:, None].to(tl.int64) * sk_n
            v_row = v_b_ptr + keys[:, None].to(tl.int64) * sv_n
            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kd in range(0, 1024, BLOCK_K):
                q_sub = tl.load(q_base + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                k_sub = tl.load(k_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                s = tl.dot(q_sub, tl.trans(k_sub), s)
            vis = row_valid[:, None] & k_valid[None, :] & (keys[None, :] <= (q_pos[:, None] - CHUNK_SIZE))
            s = tl.where(vis, s * qk_scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_safe))
            p = tl.where(vis, tl.exp2(s - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_t = p.to(Q_DTYPE)
            v0 = tl.load(v_row + v_col0 + offs_v[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
            acc0 = acc0 * alpha[:, None] + tl.dot(p_t, v0)
            v1 = tl.load(v_row + v_col1 + offs_v[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
            acc1 = acc1 * alpha[:, None] + tl.dot(p_t, v1)
            m_i = m_new

        has_val = l_i > 0.0
        inv_l = tl.where(has_val, 1.0 / tl.maximum(l_i, 1e-30), 0.0)
        lse = tl.where(has_val, m_i * LN2 + tl.log(tl.maximum(l_i, 1e-30)), float("-inf"))
        tl.store(o_base + v_col0 + offs_v[None, :], (acc0 * inv_l[:, None]).to(O_ptr.dtype.element_ty), mask=row_valid[:, None])
        tl.store(o_base + v_col1 + offs_v[None, :], (acc1 * inv_l[:, None]).to(O_ptr.dtype.element_ty), mask=row_valid[:, None])
        if pid_vp == 0:
            tl.store(lse_ptrs, lse, mask=row_valid)


    @triton.jit
    def _xh4_bwd_dq_2split_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DO_ptr,
        LSE_ptr,
        DELTA_ptr,
        DQ_ptr,
        sq_bh,
        sq_m,
        sk_b,
        sk_n,
        sv_b,
        sv_n,
        sdo_bh,
        sdo_m,
        sl_bh,
        sl_m,
        sdq_bh,
        sdq_m,
        Q_len,
        S_don,
        H_Q,
        C_START,
        CHUNK_SIZE: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Zero-spill Hopper WGMMA 64x64 K=64 2-split backward dQ kernel."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_hp = tl.program_id(2)  # 0 -> [0:512], 1 -> [512:1024]
        b = pid_bh // H_Q

        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        row_valid = offs_m < Q_len
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, 256)

        q_pos = C_START + offs_m
        min_q_pos = C_START + m_start
        max_q_pos = C_START + tl.minimum(m_start + BLOCK_M, Q_len) - 1
        hi_k = tl.minimum(S_don, max_q_pos - CHUNK_SIZE + 1)

        c0 = pid_hp * 512
        c1 = c0 + 256
        dq_base = DQ_ptr + pid_bh.to(tl.int64) * sdq_bh + offs_m[:, None].to(tl.int64) * sdq_m

        if hi_k <= SINK_TOKENS:
            z = tl.zeros((BLOCK_M, 256), dtype=DQ_ptr.dtype.element_ty)
            tl.store(dq_base + c0 + offs_v[None, :], z, mask=row_valid[:, None])
            tl.store(dq_base + c1 + offs_v[None, :], z, mask=row_valid[:, None])
            return

        full_k_end = tl.minimum(hi_k, tl.maximum(SINK_TOKENS, min_q_pos - CHUNK_SIZE + 1))
        n_full_tiles = (full_k_end - SINK_TOKENS) // BLOCK_N
        full_hi = SINK_TOKENS + n_full_tiles * BLOCK_N

        LOG2E: tl.constexpr = 1.4426950408889634
        qk_scale = sm_scale * LOG2E
        Q_DTYPE: tl.constexpr = Q_ptr.dtype.element_ty

        lse_off = pid_bh.to(tl.int64) * sl_bh + offs_m.to(tl.int64) * sl_m
        lse = tl.load(LSE_ptr + lse_off, mask=row_valid, other=float("-inf"))
        lse_valid = lse > float("-inf")
        lse_2 = tl.where(lse_valid, lse * LOG2E, 0.0)
        delta_t = tl.load(DELTA_ptr + lse_off, mask=row_valid, other=0.0)

        q_base = Q_ptr + pid_bh.to(tl.int64) * sq_bh + offs_m[:, None].to(tl.int64) * sq_m
        do_base = DO_ptr + pid_bh.to(tl.int64) * sdo_bh + offs_m[:, None].to(tl.int64) * sdo_m
        k_b_ptr = K_ptr + b.to(tl.int64) * sk_b
        v_b_ptr = V_ptr + b.to(tl.int64) * sv_b

        dq0 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)
        dq1 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)

        # Fast unmasked interior loop [SINK_TOKENS, full_hi)
        for k_start in range(SINK_TOKENS, full_hi, BLOCK_N):
            keys = k_start + offs_n
            k_row = k_b_ptr + keys[:, None].to(tl.int64) * sk_n
            v_row = v_b_ptr + keys[:, None].to(tl.int64) * sv_n
            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kd in range(0, 1024, BLOCK_K):
                q_sub = tl.load(q_base + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                k_sub = tl.load(k_row + kd + offs_k[None, :]).to(Q_DTYPE)
                s = tl.dot(q_sub, tl.trans(k_sub), s)
                do_sub = tl.load(do_base + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                v_sub = tl.load(v_row + kd + offs_k[None, :]).to(Q_DTYPE)
                dp = tl.dot(do_sub, tl.trans(v_sub), dp)
            p = tl.where(row_valid[:, None] & lse_valid[:, None], tl.exp2(s * qk_scale - lse_2[:, None]), 0.0)
            ds = (p * (dp - delta_t[:, None])).to(Q_DTYPE)
            k0 = tl.load(k_row + c0 + offs_v[None, :]).to(Q_DTYPE)
            dq0 = tl.dot(ds, k0, dq0)
            k1 = tl.load(k_row + c1 + offs_v[None, :]).to(Q_DTYPE)
            dq1 = tl.dot(ds, k1, dq1)

        # Masked boundary tail [full_hi, hi_k)
        for k_start in range(full_hi, hi_k, BLOCK_N):
            keys = k_start + offs_n
            k_valid = keys < hi_k
            k_row = k_b_ptr + keys[:, None].to(tl.int64) * sk_n
            v_row = v_b_ptr + keys[:, None].to(tl.int64) * sv_n
            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kd in range(0, 1024, BLOCK_K):
                q_sub = tl.load(q_base + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                k_sub = tl.load(k_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                s = tl.dot(q_sub, tl.trans(k_sub), s)
                do_sub = tl.load(do_base + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                v_sub = tl.load(v_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                dp = tl.dot(do_sub, tl.trans(v_sub), dp)
            vis = (
                row_valid[:, None]
                & lse_valid[:, None]
                & k_valid[None, :]
                & (keys[None, :] <= (q_pos[:, None] - CHUNK_SIZE))
            )
            p = tl.where(vis, tl.exp2(s * qk_scale - lse_2[:, None]), 0.0)
            ds = (p * (dp - delta_t[:, None])).to(Q_DTYPE)
            k0 = tl.load(k_row + c0 + offs_v[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
            dq0 = tl.dot(ds, k0, dq0)
            k1 = tl.load(k_row + c1 + offs_v[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
            dq1 = tl.dot(ds, k1, dq1)

        tl.store(dq_base + c0 + offs_v[None, :], (dq0 * sm_scale).to(DQ_ptr.dtype.element_ty), mask=row_valid[:, None])
        tl.store(dq_base + c1 + offs_v[None, :], (dq1 * sm_scale).to(DQ_ptr.dtype.element_ty), mask=row_valid[:, None])


    @triton.jit
    def _xh4_bwd_dv_2split_kernel(
        Q_ptr,
        K_ptr,
        DO_ptr,
        LSE_ptr,
        DV_ptr,
        sq_bh,
        sq_m,
        sk_b,
        sk_n,
        sdo_bh,
        sdo_m,
        sl_bh,
        sl_m,
        sdv_b,
        sdv_n,
        Q_len,
        S_don,
        H_Q,
        C_START,
        CHUNK_SIZE: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Hopper WGMMA 64x64 K=64 2-split backward dV kernel (zero V loads, zero dP dots, zero atomics)."""
        pid_n = tl.program_id(0)
        b = tl.program_id(1)
        pid_vp = tl.program_id(2)  # 0 -> [0:512], 1 -> [512:1024]

        k_start = pid_n * BLOCK_N
        offs_n = tl.arange(0, BLOCK_N)
        keys = k_start + offs_n
        in_sdon = keys < S_don
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, 256)
        c0 = pid_vp * 512
        c1 = c0 + 256

        max_don_hi = tl.minimum(S_don, C_START + Q_len - CHUNK_SIZE)
        dv_base = DV_ptr + b.to(tl.int64) * sdv_b + keys[:, None].to(tl.int64) * sdv_n
        if (k_start + BLOCK_N <= SINK_TOKENS) or (k_start >= max_don_hi):
            z = tl.zeros((BLOCK_N, 256), dtype=DV_ptr.dtype.element_ty)
            tl.store(dv_base + c0 + offs_v[None, :], z, mask=in_sdon[:, None])
            tl.store(dv_base + c1 + offs_v[None, :], z, mask=in_sdon[:, None])
            return

        k_valid = (keys >= SINK_TOKENS) & (keys < max_don_hi)
        k_row = K_ptr + b.to(tl.int64) * sk_b + keys[:, None].to(tl.int64) * sk_n
        Q_DTYPE: tl.constexpr = Q_ptr.dtype.element_ty

        dv0 = tl.zeros((BLOCK_N, 256), dtype=tl.float32)
        dv1 = tl.zeros((BLOCK_N, 256), dtype=tl.float32)

        LOG2E: tl.constexpr = 1.4426950408889634
        qk_scale = sm_scale * LOG2E
        offs_m_base = tl.arange(0, BLOCK_M)

        first_valid_k = tl.maximum(k_start, SINK_TOKENS)
        last_valid_k = tl.minimum(k_start + BLOCK_N - 1, max_don_hi - 1)
        m_lo = tl.maximum(0, first_valid_k + CHUNK_SIZE - C_START)
        m_full_lo = tl.maximum(m_lo, last_valid_k + CHUNK_SIZE - C_START)
        full_tile_start = m_lo + ((m_full_lo - m_lo + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
        full_tile_end = m_lo + ((Q_len - m_lo) // BLOCK_M) * BLOCK_M
        all_k_valid = (k_start >= SINK_TOKENS) & (k_start + BLOCK_N <= max_don_hi)
        run_fast = all_k_valid & (full_tile_end > full_tile_start)
        b_end = tl.minimum(full_tile_start, Q_len)
        tail_start = tl.where(run_fast, full_tile_end, b_end)

        for hq in range(0, H_Q):
            bh = b * H_Q + hq
            q_bh_ptr = Q_ptr + bh.to(tl.int64) * sq_bh
            do_bh_ptr = DO_ptr + bh.to(tl.int64) * sdo_bh
            lse_bh_ptr = LSE_ptr + bh.to(tl.int64) * sl_bh

            for m_start in range(m_lo, b_end, BLOCK_M):
                offs_m = m_start + offs_m_base
                row_valid = offs_m < Q_len
                q_pos = C_START + offs_m
                lse = tl.load(lse_bh_ptr + offs_m.to(tl.int64) * sl_m, mask=row_valid, other=float("-inf"))
                lse_valid = lse > float("-inf")
                lse_2 = tl.where(lse_valid, lse * LOG2E, 0.0)
                q_row = q_bh_ptr + offs_m[:, None].to(tl.int64) * sq_m
                do_row = do_bh_ptr + offs_m[:, None].to(tl.int64) * sdo_m
                s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for kd in range(0, 1024, BLOCK_K):
                    q_sub = tl.load(q_row + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                    k_sub = tl.load(k_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                    s = tl.dot(q_sub, tl.trans(k_sub), s)
                vis = (
                    row_valid[:, None]
                    & lse_valid[:, None]
                    & k_valid[None, :]
                    & (keys[None, :] <= (q_pos[:, None] - CHUNK_SIZE))
                )
                p_t = tl.trans(tl.where(vis, tl.exp2(s * qk_scale - lse_2[:, None]), 0.0)).to(Q_DTYPE)
                do0 = tl.load(do_row + c0 + offs_v[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                dv0 = tl.dot(p_t, do0, dv0)
                do1 = tl.load(do_row + c1 + offs_v[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                dv1 = tl.dot(p_t, do1, dv1)

            if run_fast:
                for m_start in range(full_tile_start, full_tile_end, BLOCK_M):
                    offs_m = m_start + offs_m_base
                    lse_2 = tl.load(lse_bh_ptr + offs_m.to(tl.int64) * sl_m) * LOG2E
                    q_row = q_bh_ptr + offs_m[:, None].to(tl.int64) * sq_m
                    do_row = do_bh_ptr + offs_m[:, None].to(tl.int64) * sdo_m
                    s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    for kd in range(0, 1024, BLOCK_K):
                        q_sub = tl.load(q_row + kd + offs_k[None, :])
                        k_sub = tl.load(k_row + kd + offs_k[None, :]).to(Q_DTYPE)
                        s = tl.dot(q_sub, tl.trans(k_sub), s)
                    p_t = tl.trans(tl.exp2(s * qk_scale - lse_2[:, None])).to(Q_DTYPE)
                    do0 = tl.load(do_row + c0 + offs_v[None, :]).to(Q_DTYPE)
                    dv0 = tl.dot(p_t, do0, dv0)
                    do1 = tl.load(do_row + c1 + offs_v[None, :]).to(Q_DTYPE)
                    dv1 = tl.dot(p_t, do1, dv1)

            for m_start in range(tail_start, Q_len, BLOCK_M):
                offs_m = m_start + offs_m_base
                row_valid = offs_m < Q_len
                q_pos = C_START + offs_m
                lse = tl.load(lse_bh_ptr + offs_m.to(tl.int64) * sl_m, mask=row_valid, other=float("-inf"))
                lse_valid = lse > float("-inf")
                lse_2 = tl.where(lse_valid, lse * LOG2E, 0.0)
                q_row = q_bh_ptr + offs_m[:, None].to(tl.int64) * sq_m
                do_row = do_bh_ptr + offs_m[:, None].to(tl.int64) * sdo_m
                s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for kd in range(0, 1024, BLOCK_K):
                    q_sub = tl.load(q_row + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                    k_sub = tl.load(k_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                    s = tl.dot(q_sub, tl.trans(k_sub), s)
                vis = (
                    row_valid[:, None]
                    & lse_valid[:, None]
                    & k_valid[None, :]
                    & (keys[None, :] <= (q_pos[:, None] - CHUNK_SIZE))
                )
                p_t = tl.trans(tl.where(vis, tl.exp2(s * qk_scale - lse_2[:, None]), 0.0)).to(Q_DTYPE)
                do0 = tl.load(do_row + c0 + offs_v[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                dv0 = tl.dot(p_t, do0, dv0)
                do1 = tl.load(do_row + c1 + offs_v[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                dv1 = tl.dot(p_t, do1, dv1)

        tl.store(dv_base + c0 + offs_v[None, :], dv0.to(DV_ptr.dtype.element_ty), mask=in_sdon[:, None])
        tl.store(dv_base + c1 + offs_v[None, :], dv1.to(DV_ptr.dtype.element_ty), mask=in_sdon[:, None])


    @triton.jit
    def _xh4_bwd_dk_2split_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DO_ptr,
        LSE_ptr,
        DELTA_ptr,
        DK_ptr,
        sq_bh,
        sq_m,
        sk_b,
        sk_n,
        sv_b,
        sv_n,
        sdo_bh,
        sdo_m,
        sl_bh,
        sl_m,
        sdk_b,
        sdk_n,
        Q_len,
        S_don,
        H_Q,
        C_START,
        CHUNK_SIZE: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Hopper WGMMA 128x64 K=64 2-split backward dK kernel (zero atomics)."""
        pid_n = tl.program_id(0)
        b = tl.program_id(1)
        pid_vp = tl.program_id(2)  # 0 -> [0:512], 1 -> [512:1024]

        k_start = pid_n * BLOCK_N
        offs_n = tl.arange(0, BLOCK_N)
        keys = k_start + offs_n
        in_sdon = keys < S_don
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, 256)
        c0 = pid_vp * 512
        c1 = c0 + 256

        max_don_hi = tl.minimum(S_don, C_START + Q_len - CHUNK_SIZE)
        dk_base = DK_ptr + b.to(tl.int64) * sdk_b + keys[:, None].to(tl.int64) * sdk_n
        if (k_start + BLOCK_N <= SINK_TOKENS) or (k_start >= max_don_hi):
            z = tl.zeros((BLOCK_N, 256), dtype=DK_ptr.dtype.element_ty)
            tl.store(dk_base + c0 + offs_v[None, :], z, mask=in_sdon[:, None])
            tl.store(dk_base + c1 + offs_v[None, :], z, mask=in_sdon[:, None])
            return

        k_valid = (keys >= SINK_TOKENS) & (keys < max_don_hi)
        k_row = K_ptr + b.to(tl.int64) * sk_b + keys[:, None].to(tl.int64) * sk_n
        v_row = V_ptr + b.to(tl.int64) * sv_b + keys[:, None].to(tl.int64) * sv_n
        Q_DTYPE: tl.constexpr = Q_ptr.dtype.element_ty

        dk0 = tl.zeros((BLOCK_N, 256), dtype=tl.float32)
        dk1 = tl.zeros((BLOCK_N, 256), dtype=tl.float32)

        LOG2E: tl.constexpr = 1.4426950408889634
        qk_scale = sm_scale * LOG2E
        offs_m_base = tl.arange(0, BLOCK_M)

        first_valid_k = tl.maximum(k_start, SINK_TOKENS)
        last_valid_k = tl.minimum(k_start + BLOCK_N - 1, max_don_hi - 1)
        m_lo = tl.maximum(0, first_valid_k + CHUNK_SIZE - C_START)
        m_full_lo = tl.maximum(m_lo, last_valid_k + CHUNK_SIZE - C_START)
        full_tile_start = m_lo + ((m_full_lo - m_lo + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
        full_tile_end = m_lo + ((Q_len - m_lo) // BLOCK_M) * BLOCK_M
        all_k_valid = (k_start >= SINK_TOKENS) & (k_start + BLOCK_N <= max_don_hi)
        run_fast = all_k_valid & (full_tile_end > full_tile_start)
        b_end = tl.minimum(full_tile_start, Q_len)
        tail_start = tl.where(run_fast, full_tile_end, b_end)

        for hq in range(0, H_Q):
            bh = b * H_Q + hq
            q_bh_ptr = Q_ptr + bh.to(tl.int64) * sq_bh
            do_bh_ptr = DO_ptr + bh.to(tl.int64) * sdo_bh
            lse_bh_ptr = LSE_ptr + bh.to(tl.int64) * sl_bh
            delta_bh_ptr = DELTA_ptr + bh.to(tl.int64) * sl_bh

            for m_start in range(m_lo, b_end, BLOCK_M):
                offs_m = m_start + offs_m_base
                row_valid = offs_m < Q_len
                q_pos = C_START + offs_m
                lse = tl.load(lse_bh_ptr + offs_m.to(tl.int64) * sl_m, mask=row_valid, other=float("-inf"))
                lse_valid = lse > float("-inf")
                lse_2 = tl.where(lse_valid, lse * LOG2E, 0.0)
                delta_t = tl.load(delta_bh_ptr + offs_m.to(tl.int64) * sl_m, mask=row_valid, other=0.0)
                q_row = q_bh_ptr + offs_m[:, None].to(tl.int64) * sq_m
                do_row = do_bh_ptr + offs_m[:, None].to(tl.int64) * sdo_m
                s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for kd in range(0, 1024, BLOCK_K):
                    q_sub = tl.load(q_row + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                    k_sub = tl.load(k_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                    s = tl.dot(q_sub, tl.trans(k_sub), s)
                    do_sub = tl.load(do_row + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                    v_sub = tl.load(v_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                    dp = tl.dot(do_sub, tl.trans(v_sub), dp)
                vis = (
                    row_valid[:, None]
                    & lse_valid[:, None]
                    & k_valid[None, :]
                    & (keys[None, :] <= (q_pos[:, None] - CHUNK_SIZE))
                )
                p = tl.where(vis, tl.exp2(s * qk_scale - lse_2[:, None]), 0.0)
                ds_t = tl.trans(p * (dp - delta_t[:, None])).to(Q_DTYPE)
                q0 = tl.load(q_row + c0 + offs_v[None, :], mask=row_valid[:, None], other=0.0)
                dk0 = tl.dot(ds_t, q0, dk0)
                q1 = tl.load(q_row + c1 + offs_v[None, :], mask=row_valid[:, None], other=0.0)
                dk1 = tl.dot(ds_t, q1, dk1)

            if run_fast:
                for m_start in range(full_tile_start, full_tile_end, BLOCK_M):
                    offs_m = m_start + offs_m_base
                    lse_2 = tl.load(lse_bh_ptr + offs_m.to(tl.int64) * sl_m) * LOG2E
                    delta_t = tl.load(delta_bh_ptr + offs_m.to(tl.int64) * sl_m)
                    q_row = q_bh_ptr + offs_m[:, None].to(tl.int64) * sq_m
                    do_row = do_bh_ptr + offs_m[:, None].to(tl.int64) * sdo_m
                    s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    for kd in range(0, 1024, BLOCK_K):
                        q_sub = tl.load(q_row + kd + offs_k[None, :])
                        k_sub = tl.load(k_row + kd + offs_k[None, :]).to(Q_DTYPE)
                        s = tl.dot(q_sub, tl.trans(k_sub), s)
                        do_sub = tl.load(do_row + kd + offs_k[None, :]).to(Q_DTYPE)
                        v_sub = tl.load(v_row + kd + offs_k[None, :]).to(Q_DTYPE)
                        dp = tl.dot(do_sub, tl.trans(v_sub), dp)
                    p = tl.exp2(s * qk_scale - lse_2[:, None])
                    ds_t = tl.trans(p * (dp - delta_t[:, None])).to(Q_DTYPE)
                    q0 = tl.load(q_row + c0 + offs_v[None, :])
                    dk0 = tl.dot(ds_t, q0, dk0)
                    q1 = tl.load(q_row + c1 + offs_v[None, :])
                    dk1 = tl.dot(ds_t, q1, dk1)

            for m_start in range(tail_start, Q_len, BLOCK_M):
                offs_m = m_start + offs_m_base
                row_valid = offs_m < Q_len
                q_pos = C_START + offs_m
                lse = tl.load(lse_bh_ptr + offs_m.to(tl.int64) * sl_m, mask=row_valid, other=float("-inf"))
                lse_valid = lse > float("-inf")
                lse_2 = tl.where(lse_valid, lse * LOG2E, 0.0)
                delta_t = tl.load(delta_bh_ptr + offs_m.to(tl.int64) * sl_m, mask=row_valid, other=0.0)
                q_row = q_bh_ptr + offs_m[:, None].to(tl.int64) * sq_m
                do_row = do_bh_ptr + offs_m[:, None].to(tl.int64) * sdo_m
                s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for kd in range(0, 1024, BLOCK_K):
                    q_sub = tl.load(q_row + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0)
                    k_sub = tl.load(k_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                    s = tl.dot(q_sub, tl.trans(k_sub), s)
                    do_sub = tl.load(do_row + kd + offs_k[None, :], mask=row_valid[:, None], other=0.0).to(Q_DTYPE)
                    v_sub = tl.load(v_row + kd + offs_k[None, :], mask=k_valid[:, None], other=0.0).to(Q_DTYPE)
                    dp = tl.dot(do_sub, tl.trans(v_sub), dp)
                vis = (
                    row_valid[:, None]
                    & lse_valid[:, None]
                    & k_valid[None, :]
                    & (keys[None, :] <= (q_pos[:, None] - CHUNK_SIZE))
                )
                p = tl.where(vis, tl.exp2(s * qk_scale - lse_2[:, None]), 0.0)
                ds_t = tl.trans(p * (dp - delta_t[:, None])).to(Q_DTYPE)
                q0 = tl.load(q_row + c0 + offs_v[None, :], mask=row_valid[:, None], other=0.0)
                dk0 = tl.dot(ds_t, q0, dk0)
                q1 = tl.load(q_row + c1 + offs_v[None, :], mask=row_valid[:, None], other=0.0)
                dk1 = tl.dot(ds_t, q1, dk1)

        tl.store(dk_base + c0 + offs_v[None, :], (dk0 * sm_scale).to(DK_ptr.dtype.element_ty), mask=in_sdon[:, None])
        tl.store(dk_base + c1 + offs_v[None, :], (dk1 * sm_scale).to(DK_ptr.dtype.element_ty), mask=in_sdon[:, None])


class _XH4CausalAttnWithLSEFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_xh: torch.Tensor,
        k_don: torch.Tensor,
        v_don: torch.Tensor,
        c_start: int,
        chunk_size: int,
        sink_tokens: int,
        softmax_scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H_q, Q, H_kv, D = q_xh.shape
        S_don = k_don.size(2)
        q_flat = q_xh.contiguous().view(B * H_q, Q, H_kv * D)
        k_flat = k_don.transpose(1, 2).contiguous().view(B, S_don, H_kv * D)
        v_flat = v_don.transpose(1, 2).contiguous().view(B, S_don, H_kv * D)

        o_flat = torch.empty_like(q_flat)
        lse_flat = torch.empty((B * H_q, Q), dtype=torch.float32, device=q_flat.device)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        _xh4_fwd_2split_kernel[(triton.cdiv(Q, BLOCK_M), B * H_q, 2)](
            q_flat,
            k_flat,
            v_flat,
            o_flat,
            lse_flat,
            q_flat.stride(0),
            q_flat.stride(1),
            k_flat.stride(0),
            k_flat.stride(1),
            v_flat.stride(0),
            v_flat.stride(1),
            o_flat.stride(0),
            o_flat.stride(1),
            lse_flat.stride(0),
            lse_flat.stride(1),
            Q,
            S_don,
            H_q,
            int(c_start),
            CHUNK_SIZE=int(chunk_size),
            SINK_TOKENS=int(sink_tokens),
            sm_scale=float(softmax_scale),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=8,
            num_stages=3,
        )
        o_xh = o_flat.view(B, H_q, Q, H_kv, D)
        lse = lse_flat.view(B, H_q, Q)
        ctx.save_for_backward(q_flat, k_flat, v_flat, o_flat, lse_flat)
        ctx.shape_meta = (B, H_q, Q, H_kv, D, S_don)
        ctx.c_start = int(c_start)
        ctx.chunk_size = int(chunk_size)
        ctx.sink_tokens = int(sink_tokens)
        ctx.softmax_scale = float(softmax_scale)
        return o_xh, lse

    @staticmethod
    def backward(ctx, do_xh: Optional[torch.Tensor], dlse: Optional[torch.Tensor]):
        q_flat, k_flat, v_flat, o_flat, lse_flat = ctx.saved_tensors
        B, H_q, Q, H_kv, D, S_don = ctx.shape_meta
        do_flat = torch.zeros_like(o_flat) if do_xh is None else do_xh.contiguous().view(B * H_q, Q, H_kv * D)

        # Combined delta_tilde = sum_{d=0..1023} (o_flat * do_flat) - dlse
        delta_flat = (o_flat.float() * do_flat.float()).sum(dim=-1)  # [B*H_q, Q]
        if dlse is not None:
            dlse_f = dlse.contiguous().view(B * H_q, Q).float()
            dlse_safe = torch.where(torch.isfinite(lse_flat) & torch.isfinite(dlse_f), dlse_f, torch.zeros_like(delta_flat))
            delta_flat = delta_flat - dlse_safe
        delta_flat = delta_flat.contiguous()

        dq: Optional[torch.Tensor] = None
        if ctx.needs_input_grad[0]:
            dq_flat = torch.empty_like(q_flat)
            _xh4_bwd_dq_2split_kernel[(triton.cdiv(Q, 64), B * H_q, 2)](
                q_flat,
                k_flat,
                v_flat,
                do_flat,
                lse_flat,
                delta_flat,
                dq_flat,
                q_flat.stride(0),
                q_flat.stride(1),
                k_flat.stride(0),
                k_flat.stride(1),
                v_flat.stride(0),
                v_flat.stride(1),
                do_flat.stride(0),
                do_flat.stride(1),
                lse_flat.stride(0),
                lse_flat.stride(1),
                dq_flat.stride(0),
                dq_flat.stride(1),
                Q,
                S_don,
                H_q,
                ctx.c_start,
                CHUNK_SIZE=ctx.chunk_size,
                SINK_TOKENS=ctx.sink_tokens,
                sm_scale=ctx.softmax_scale,
                BLOCK_M=64,
                BLOCK_N=64,
                BLOCK_K=64,
                num_warps=8,
                num_stages=3,
            )
            dq = dq_flat.view(B, H_q, Q, H_kv, D)

        dk: Optional[torch.Tensor] = None
        if ctx.needs_input_grad[1]:
            dk_flat = torch.empty_like(k_flat)
            _xh4_bwd_dk_2split_kernel[(triton.cdiv(S_don, 64), B, 2)](
                q_flat,
                k_flat,
                v_flat,
                do_flat,
                lse_flat,
                delta_flat,
                dk_flat,
                q_flat.stride(0),
                q_flat.stride(1),
                k_flat.stride(0),
                k_flat.stride(1),
                v_flat.stride(0),
                v_flat.stride(1),
                do_flat.stride(0),
                do_flat.stride(1),
                lse_flat.stride(0),
                lse_flat.stride(1),
                dk_flat.stride(0),
                dk_flat.stride(1),
                Q,
                S_don,
                H_q,
                ctx.c_start,
                CHUNK_SIZE=ctx.chunk_size,
                SINK_TOKENS=ctx.sink_tokens,
                sm_scale=ctx.softmax_scale,
                BLOCK_M=128,
                BLOCK_N=64,
                BLOCK_K=64,
                num_warps=8,
                num_stages=2,
            )
            dk = dk_flat.view(B, S_don, H_kv, D).transpose(1, 2).contiguous()

        dv: Optional[torch.Tensor] = None
        if ctx.needs_input_grad[2]:
            dv_flat = torch.empty_like(v_flat)
            _xh4_bwd_dv_2split_kernel[(triton.cdiv(S_don, 64), B, 2)](
                q_flat,
                k_flat,
                do_flat,
                lse_flat,
                dv_flat,
                q_flat.stride(0),
                q_flat.stride(1),
                k_flat.stride(0),
                k_flat.stride(1),
                do_flat.stride(0),
                do_flat.stride(1),
                lse_flat.stride(0),
                lse_flat.stride(1),
                dv_flat.stride(0),
                dv_flat.stride(1),
                Q,
                S_don,
                H_q,
                ctx.c_start,
                CHUNK_SIZE=ctx.chunk_size,
                SINK_TOKENS=ctx.sink_tokens,
                sm_scale=ctx.softmax_scale,
                BLOCK_M=64,
                BLOCK_N=64,
                BLOCK_K=64,
                num_warps=8,
                num_stages=3,
            )
            dv = dv_flat.view(B, S_don, H_kv, D).transpose(1, 2).contiguous()

        return dq, dk, dv, None, None, None, None


def xh4_causal_attn_with_lse(
    q_xh: torch.Tensor,
    k_don: torch.Tensor,
    v_don: torch.Tensor,
    *,
    c_start: int,
    chunk_size: int,
    sink_tokens: int,
    softmax_scale: Optional[float] = None,
    donor_excluded_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable cross-head causal donor attention returning ``(o_xh [B,H_q,Q,H_kv,D], lse [B,H_q,Q])``."""
    B, H_q, Q, H_kv, D = q_xh.shape
    scale = (D ** -0.5) if softmax_scale is None else float(softmax_scale)
    has_excl = donor_excluded_mask is not None and bool(donor_excluded_mask[sink_tokens : k_don.size(2)].any().item())
    if (
        _TRITON_AVAILABLE
        and (not has_excl)
        and q_xh.is_cuda
        and torch.cuda.get_device_capability(q_xh.device)[0] >= 8
        and H_kv == 4
        and D == 256
        and q_xh.dtype in (torch.bfloat16, torch.float16)
        and Q > 0
        and k_don.size(2) > sink_tokens
    ):
        return _XH4CausalAttnWithLSEFunc.apply(
            q_xh,
            k_don,
            v_don,
            int(c_start),
            int(chunk_size),
            int(sink_tokens),
            scale,
        )
    return xh4_causal_attn_with_lse_ref(
        q_xh,
        k_don,
        v_don,
        c_start=c_start,
        chunk_size=chunk_size,
        sink_tokens=sink_tokens,
        softmax_scale=scale,
        donor_excluded_mask=donor_excluded_mask,
    )
