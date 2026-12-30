"""Zero-approximation fused Triton kernel suite and workspace for LastKV-H3 Turbo inference.

Provides symmetric Hopper-optimized inference kernels for both ``akv_turbo`` (1-layer LastKV)
and ``hf_turbo`` (50-layer Full-KV), with exact PyTorch fallbacks on CPU / FP32 / non-Triton:
  1. ``triton_rmsnorm_adaln``:
     Fuses RMSNorm + modality-indexed AdaLN (shift/scale) with zero ``index_select`` materialization.
  2. ``triton_gated_res_rmsnorm_adaln``:
     Fuses gated attention residual (in-place) + post-attention RMSNorm + MLP AdaLN in one pass.
  3. ``triton_gated_res_inplace``:
     Fuses gated FFN residual in-place.
  4. ``triton_qkv_rmsnorm_rope_to_bhsd``:
     Single pass from packed QKV GEMM output -> QK RMSNorm + 3-axis RoPE -> direct write to
     ``q_bhsd (B, H, S, D)`` and ``k_dst/v_dst[:, :, k_offset:k_offset+S, :]``.
  5. ``triton_regain_k_rope_bhsd_v2``:
     Coalesced key-norm gain + 3-axis RoPE into an L2-resident K tile.
  6. ``triton_merge_lse_inplace`` & ``triton_merge_lse_to_bsd``:
     Zero-allocation in-place online-softmax LSE accumulation and fused final ``v_scale``
     merge + ``(B, H, S, D) -> (B, S, H*D)`` transpose in one write.
  7. ``triton_swiglu_chunk2``:
     Coalesced SwiGLU activation directly on double-width FFN projection buffers.
  8. ``AKVTurboWorkspace``:
     Fixed-budget reusable scratchpad bounded by ``b_tile`` for zero-allocation steady-state
     steps, multi-GPU CUDA Graph compatibility, and high-concurrency micro-batching.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


def _pt_apply_rotary_emb_bshd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot_dim = cos.shape[-1]
    x_rot = x[..., :rot_dim].float()
    x_pass = x[..., rot_dim:]
    c = cos.float()[None, :, None, :]
    s = sin.float()[None, :, None, :]
    x1, x2 = x_rot.chunk(2, dim=-1)
    x_rotated = torch.cat((-x2, x1), dim=-1)
    y_rot = (x_rot * c + x_rotated * s).to(x.dtype)
    return torch.cat((y_rot, x_pass), dim=-1)


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_adaln_kernel(
        X_ptr,
        W_ptr,
        Ada_ptr,
        Idx_ptr,
        Out_ptr,
        sx_r,
        so_r,
        sa_m,
        sa_k,
        S,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        s = pid % S
        idx = tl.load(Idx_ptr + s).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D

        x = tl.load(X_ptr + pid * sx_r + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(Ada_ptr + idx * sa_m + 0 * sa_k + offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(Ada_ptr + idx * sa_m + 1 * sa_k + offs, mask=mask, other=0.0).to(tl.float32)

        out = (x * rstd * w) * (1.0 + scale) + shift
        tl.store(Out_ptr + pid * so_r + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gated_res_rmsnorm_adaln_kernel(
        X_ptr,
        Sub_ptr,
        W2_ptr,
        Ada_ptr,
        Idx_ptr,
        Norm2_out_ptr,
        sx_r,
        ss_r,
        so_r,
        sa_m,
        sa_k,
        S,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        s = pid % S
        idx = tl.load(Idx_ptr + s).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D

        x = tl.load(X_ptr + pid * sx_r + offs, mask=mask, other=0.0).to(tl.float32)
        sub = tl.load(Sub_ptr + pid * ss_r + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(Ada_ptr + idx * sa_m + 2 * sa_k + offs, mask=mask, other=0.0).to(tl.float32)

        h = x + gate * sub
        tl.store(X_ptr + pid * sx_r + offs, h.to(X_ptr.dtype.element_ty), mask=mask)

        var = tl.sum(h * h, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        w2 = tl.load(W2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(Ada_ptr + idx * sa_m + 3 * sa_k + offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(Ada_ptr + idx * sa_m + 4 * sa_k + offs, mask=mask, other=0.0).to(tl.float32)

        norm2 = (h * rstd * w2) * (1.0 + scale) + shift
        tl.store(Norm2_out_ptr + pid * so_r + offs, norm2.to(Norm2_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gated_res_inplace_kernel(
        X_ptr,
        Sub_ptr,
        Ada_ptr,
        Idx_ptr,
        sx_r,
        ss_r,
        sa_m,
        sa_k,
        S,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        s = pid % S
        idx = tl.load(Idx_ptr + s).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D

        x = tl.load(X_ptr + pid * sx_r + offs, mask=mask, other=0.0).to(tl.float32)
        sub = tl.load(Sub_ptr + pid * ss_r + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(Ada_ptr + idx * sa_m + 5 * sa_k + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(X_ptr + pid * sx_r + offs, (x + gate * sub).to(X_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _qkv_rmsnorm_rope_to_bhsd_kernel(
        QKV_ptr,
        NQ_ptr,
        NK_ptr,
        Cos_ptr,
        Sin_ptr,
        Q_out_ptr,
        K_out_ptr,
        V_out_ptr,
        K_dir_ptr,
        sqkv_r,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        skd_b,
        skd_s,
        skd_h,
        sc_s,
        S,
        H,
        k_offset,
        EPS: tl.constexpr,
        SAVE_K_DIR: tl.constexpr,
    ):
        pid_bs = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bs // S
        s = pid_bs % S

        inner = H * 128
        row_ptr = QKV_ptr + pid_bs * sqkv_r
        q_in = row_ptr + h * 128
        k_in = row_ptr + inner + h * 128
        v_in = row_ptr + 2 * inner + h * 128

        o128 = tl.arange(0, 128).to(tl.int64)
        q_full = tl.load(q_in + o128).to(tl.float32)
        rstd_q = tl.rsqrt(tl.sum(q_full * q_full, axis=0) / 128.0 + EPS)

        k_full = tl.load(k_in + o128).to(tl.float32)
        rstd_k = tl.rsqrt(tl.sum(k_full * k_full, axis=0) / 128.0 + EPS)

        v_full = tl.load(v_in + o128)
        s_dst = k_offset.to(tl.int64) + s
        tl.store(V_out_ptr + b * sv_b + h * sv_h + s_dst * sv_s + o128, v_full.to(V_out_ptr.dtype.element_ty))

        if SAVE_K_DIR:
            tl.store(
                K_dir_ptr + b * skd_b + s * skd_s + h * skd_h + o128,
                (k_full * rstd_k).to(K_dir_ptr.dtype.element_ty),
            )

        q_out = Q_out_ptr + b * sq_b + h * sq_h + s * sq_s
        k_out = K_out_ptr + b * sk_b + h * sk_h + s_dst * sk_s
        c_base = Cos_ptr + s * sc_s
        s_base = Sin_ptr + s * sc_s

        o32 = tl.arange(0, 32)
        o16 = tl.arange(0, 16)

        c0 = tl.load(c_base + o32).to(tl.float32)
        s0 = tl.load(s_base + o32).to(tl.float32)

        qa0 = tl.load(q_in + o32).to(tl.float32) * rstd_q * tl.load(NQ_ptr + o32).to(tl.float32)
        qb0 = tl.load(q_in + (48 + o32)).to(tl.float32) * rstd_q * tl.load(NQ_ptr + (48 + o32)).to(tl.float32)
        tl.store(q_out + o32, (qa0 * c0 - qb0 * s0).to(Q_out_ptr.dtype.element_ty))
        tl.store(q_out + (48 + o32), (qb0 * c0 + qa0 * s0).to(Q_out_ptr.dtype.element_ty))

        ka0 = tl.load(k_in + o32).to(tl.float32) * rstd_k * tl.load(NK_ptr + o32).to(tl.float32)
        kb0 = tl.load(k_in + (48 + o32)).to(tl.float32) * rstd_k * tl.load(NK_ptr + (48 + o32)).to(tl.float32)
        tl.store(k_out + o32, (ka0 * c0 - kb0 * s0).to(K_out_ptr.dtype.element_ty))
        tl.store(k_out + (48 + o32), (kb0 * c0 + ka0 * s0).to(K_out_ptr.dtype.element_ty))

        c1 = tl.load(c_base + (32 + o16)).to(tl.float32)
        s1 = tl.load(s_base + (32 + o16)).to(tl.float32)

        qa1 = tl.load(q_in + (32 + o16)).to(tl.float32) * rstd_q * tl.load(NQ_ptr + (32 + o16)).to(tl.float32)
        qb1 = tl.load(q_in + (80 + o16)).to(tl.float32) * rstd_q * tl.load(NQ_ptr + (80 + o16)).to(tl.float32)
        tl.store(q_out + (32 + o16), (qa1 * c1 - qb1 * s1).to(Q_out_ptr.dtype.element_ty))
        tl.store(q_out + (80 + o16), (qb1 * c1 + qa1 * s1).to(Q_out_ptr.dtype.element_ty))

        ka1 = tl.load(k_in + (32 + o16)).to(tl.float32) * rstd_k * tl.load(NK_ptr + (32 + o16)).to(tl.float32)
        kb1 = tl.load(k_in + (80 + o16)).to(tl.float32) * rstd_k * tl.load(NK_ptr + (80 + o16)).to(tl.float32)
        tl.store(k_out + (32 + o16), (ka1 * c1 - kb1 * s1).to(K_out_ptr.dtype.element_ty))
        tl.store(k_out + (80 + o16), (kb1 * c1 + ka1 * s1).to(K_out_ptr.dtype.element_ty))

        qp = tl.load(q_in + (96 + o32)).to(tl.float32) * rstd_q * tl.load(NQ_ptr + (96 + o32)).to(tl.float32)
        kp = tl.load(k_in + (96 + o32)).to(tl.float32) * rstd_k * tl.load(NK_ptr + (96 + o32)).to(tl.float32)
        tl.store(q_out + (96 + o32), qp.to(Q_out_ptr.dtype.element_ty))
        tl.store(k_out + (96 + o32), kp.to(K_out_ptr.dtype.element_ty))

    @triton.jit
    def _regain_k_rope_bhsd_v2_kernel(
        K_in_ptr,
        Cos_ptr,
        Sin_ptr,
        Gain_ptr,
        K_out_ptr,
        si_b,
        si_h,
        si_s,
        so_b,
        so_h,
        so_s,
        sc_s,
        S_tile,
        H,
        BLOCK_S: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        mask_s = offs_s < S_tile
        o32 = tl.arange(0, 32).to(tl.int64)
        o16 = tl.arange(0, 16).to(tl.int64)

        in_base = (
            K_in_ptr
            + pid_b * tl.cast(si_b, tl.int64)
            + pid_h * tl.cast(si_h, tl.int64)
            + offs_s[:, None] * tl.cast(si_s, tl.int64)
        )
        out_base = (
            K_out_ptr
            + pid_b * tl.cast(so_b, tl.int64)
            + pid_h * tl.cast(so_h, tl.int64)
            + offs_s[:, None] * tl.cast(so_s, tl.int64)
        )
        c_base = Cos_ptr + offs_s[:, None] * tl.cast(sc_s, tl.int64)
        s_base = Sin_ptr + offs_s[:, None] * tl.cast(sc_s, tl.int64)

        g_a0 = tl.load(Gain_ptr + o32).to(tl.float32)
        g_b0 = tl.load(Gain_ptr + (48 + o32)).to(tl.float32)
        k_a0 = tl.load(in_base + o32[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_a0[None, :]
        k_b0 = tl.load(in_base + (48 + o32)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_b0[None, :]
        c0 = tl.load(c_base + o32[None, :], mask=mask_s[:, None], other=1.0).to(tl.float32)
        s0 = tl.load(s_base + o32[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
        tl.store(out_base + o32[None, :], (k_a0 * c0 - k_b0 * s0).to(K_out_ptr.dtype.element_ty), mask=mask_s[:, None])
        tl.store(
            out_base + (48 + o32)[None, :],
            (k_b0 * c0 + k_a0 * s0).to(K_out_ptr.dtype.element_ty),
            mask=mask_s[:, None],
        )

        g_a1 = tl.load(Gain_ptr + (32 + o16)).to(tl.float32)
        g_b1 = tl.load(Gain_ptr + (80 + o16)).to(tl.float32)
        k_a1 = tl.load(in_base + (32 + o16)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_a1[None, :]
        k_b1 = tl.load(in_base + (80 + o16)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_b1[None, :]
        c1 = tl.load(c_base + (32 + o16)[None, :], mask=mask_s[:, None], other=1.0).to(tl.float32)
        s1 = tl.load(s_base + (32 + o16)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
        tl.store(
            out_base + (32 + o16)[None, :],
            (k_a1 * c1 - k_b1 * s1).to(K_out_ptr.dtype.element_ty),
            mask=mask_s[:, None],
        )
        tl.store(
            out_base + (80 + o16)[None, :],
            (k_b1 * c1 + k_a1 * s1).to(K_out_ptr.dtype.element_ty),
            mask=mask_s[:, None],
        )

        g_p = tl.load(Gain_ptr + (96 + o32)).to(tl.float32)
        k_p = tl.load(in_base + (96 + o32)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_p[None, :]
        tl.store(out_base + (96 + o32)[None, :], k_p.to(K_out_ptr.dtype.element_ty), mask=mask_s[:, None])

    @triton.jit
    def _merge_lse_inplace_kernel(
        O_acc_ptr,
        LSE_acc_ptr,
        O_new_ptr,
        LSE_new_ptr,
        N_rows,
        BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = rows < N_rows
        offs_d = tl.arange(0, 128).to(tl.int64)

        lse1 = tl.load(LSE_acc_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        lse2 = tl.load(LSE_new_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        m = tl.maximum(lse1, lse2)
        w1_raw = tl.exp(lse1 - m)
        w2_raw = tl.exp(lse2 - m)
        z = tl.maximum(w1_raw + w2_raw, 1e-30)
        inv_z = 1.0 / z
        tl.store(LSE_acc_ptr + rows, m + tl.log(z), mask=mask_r)

        w1 = w1_raw * inv_z
        w2 = w2_raw * inv_z
        o1 = tl.load(O_acc_ptr + rows[:, None] * 128 + offs_d[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        o2 = tl.load(O_new_ptr + rows[:, None] * 128 + offs_d[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        out = (w1[:, None] * o1 + w2[:, None] * o2).to(O_acc_ptr.dtype.element_ty)
        tl.store(O_acc_ptr + rows[:, None] * 128 + offs_d[None, :], out, mask=mask_r[:, None])

    @triton.jit
    def _merge_lse_to_bsd_kernel(
        O1_ptr,
        LSE1_ptr,
        O2_ptr,
        LSE2_ptr,
        VScale_ptr,
        Out_bsd_ptr,
        N_rows,
        H,
        S_q,
        SCALE_O1: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = rows < N_rows
        offs_d = tl.arange(0, 128).to(tl.int64)

        lse1 = tl.load(LSE1_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        lse2 = tl.load(LSE2_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        m = tl.maximum(lse1, lse2)
        w1 = tl.exp(lse1 - m)
        w2 = tl.exp(lse2 - m)
        inv_z = 1.0 / tl.maximum(w1 + w2, 1e-30)
        w1 = w1 * inv_z
        w2 = w2 * inv_z

        hs = H * S_q
        b_idx = rows // hs
        rem = rows - b_idx * hs
        h_idx = rem // S_q
        s_idx = rem - h_idx * S_q

        if SCALE_O1:
            vs = tl.load(VScale_ptr + h_idx, mask=mask_r, other=1.0).to(tl.float32)
            w1 = w1 * vs

        o1 = tl.load(O1_ptr + rows[:, None] * 128 + offs_d[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        o2 = tl.load(O2_ptr + rows[:, None] * 128 + offs_d[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        out = (w1[:, None] * o1 + w2[:, None] * o2).to(Out_bsd_ptr.dtype.element_ty)

        dst_rows = (b_idx * S_q + s_idx) * H + h_idx
        tl.store(Out_bsd_ptr + dst_rows[:, None] * 128 + offs_d[None, :], out, mask=mask_r[:, None])

    @triton.jit
    def _bhsd_to_bsd_kernel(
        In_ptr,
        Out_bsd_ptr,
        N_rows,
        H,
        S_q,
        BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = rows < N_rows
        offs_d = tl.arange(0, 128).to(tl.int64)
        hs = H * S_q
        b_idx = rows // hs
        rem = rows - b_idx * hs
        h_idx = rem // S_q
        s_idx = rem - h_idx * S_q
        val = tl.load(In_ptr + rows[:, None] * 128 + offs_d[None, :], mask=mask_r[:, None], other=0.0)
        dst_rows = (b_idx * S_q + s_idx) * H + h_idx
        tl.store(Out_bsd_ptr + dst_rows[:, None] * 128 + offs_d[None, :], val.to(Out_bsd_ptr.dtype.element_ty), mask=mask_r[:, None])

    @triton.jit
    def _swiglu_chunk2_kernel(
        In_ptr,
        Out_ptr,
        M,
        BLOCK_M: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask = offs < M
        base_in = In_ptr + row * (2 * M)
        x1 = tl.load(base_in + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(base_in + M + offs, mask=mask, other=0.0).to(tl.float32)
        out = x1 * (x2 * tl.sigmoid(x2))
        tl.store(Out_ptr + row * M + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm_adaln(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    adaln_layer: torch.Tensor,
    adaln_indices: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda:
        B, S, D = x.shape
        N = B * S
        BLOCK_D = triton.next_power_of_2(D)
        _rmsnorm_adaln_kernel[(N,)](
            x,
            norm_w,
            adaln_layer,
            adaln_indices,
            out,
            D,
            D,
            adaln_layer.stride(0),
            adaln_layer.stride(1),
            S,
            D=D,
            EPS=eps,
            BLOCK_D=BLOCK_D,
            num_warps=8,
        )
        return out
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    h = xf * rstd * norm_w.float()
    shift = adaln_layer[:, 0, :].index_select(0, adaln_indices).float()
    scale = adaln_layer[:, 1, :].index_select(0, adaln_indices).float()
    out.copy_((h * (1.0 + scale) + shift).to(out.dtype))
    return out


def triton_gated_res_rmsnorm_adaln(
    x_inplace: torch.Tensor,
    sub_out: torch.Tensor,
    norm2_w: torch.Tensor,
    adaln_layer: torch.Tensor,
    adaln_indices: torch.Tensor,
    norm2_out: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    if HAS_TRITON and x_inplace.is_cuda:
        B, S, D = x_inplace.shape
        N = B * S
        BLOCK_D = triton.next_power_of_2(D)
        _gated_res_rmsnorm_adaln_kernel[(N,)](
            x_inplace,
            sub_out,
            norm2_w,
            adaln_layer,
            adaln_indices,
            norm2_out,
            D,
            D,
            D,
            adaln_layer.stride(0),
            adaln_layer.stride(1),
            S,
            D=D,
            EPS=eps,
            BLOCK_D=BLOCK_D,
            num_warps=8,
        )
        return norm2_out
    gate = adaln_layer[:, 2, :].index_select(0, adaln_indices).float()
    h = x_inplace.float() + gate * sub_out.float()
    x_inplace.copy_(h.to(x_inplace.dtype))
    rstd = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + eps)
    shift = adaln_layer[:, 3, :].index_select(0, adaln_indices).float()
    scale = adaln_layer[:, 4, :].index_select(0, adaln_indices).float()
    norm2_out.copy_(((h * rstd * norm2_w.float()) * (1.0 + scale) + shift).to(norm2_out.dtype))
    return norm2_out


def triton_gated_res_inplace(
    x_inplace: torch.Tensor,
    sub_out: torch.Tensor,
    adaln_layer: torch.Tensor,
    adaln_indices: torch.Tensor,
) -> torch.Tensor:
    if HAS_TRITON and x_inplace.is_cuda:
        B, S, D = x_inplace.shape
        N = B * S
        BLOCK_D = triton.next_power_of_2(D)
        _gated_res_inplace_kernel[(N,)](
            x_inplace,
            sub_out,
            adaln_layer,
            adaln_indices,
            D,
            D,
            adaln_layer.stride(0),
            adaln_layer.stride(1),
            S,
            D=D,
            BLOCK_D=BLOCK_D,
            num_warps=8,
        )
        return x_inplace
    gate = adaln_layer[:, 5, :].index_select(0, adaln_indices).float()
    x_inplace.copy_((x_inplace.float() + gate * sub_out.float()).to(x_inplace.dtype))
    return x_inplace


def triton_qkv_rmsnorm_rope_to_bhsd(
    qkv: torch.Tensor,
    norm_q_w: torch.Tensor,
    norm_k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    k_offset: int = 0,
    k_dir_out: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> None:
    B, S, three_inner = qkv.shape
    H = q_out.shape[1]
    D = q_out.shape[3]
    if HAS_TRITON and qkv.is_cuda and D == 128 and cos.shape[-1] == 96:
        save_kd = k_dir_out is not None
        kd_ptr = k_dir_out if save_kd else q_out
        skd_b = k_dir_out.stride(0) if save_kd else 0
        skd_s = k_dir_out.stride(1) if save_kd else 0
        skd_h = k_dir_out.stride(2) if save_kd else 0
        _qkv_rmsnorm_rope_to_bhsd_kernel[(B * S, H)](
            qkv,
            norm_q_w,
            norm_k_w,
            cos,
            sin,
            q_out,
            k_out,
            v_out,
            kd_ptr,
            three_inner,
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            v_out.stride(0),
            v_out.stride(1),
            v_out.stride(2),
            skd_b,
            skd_s,
            skd_h,
            cos.stride(0),
            S,
            H,
            k_offset,
            EPS=eps,
            SAVE_K_DIR=save_kd,
            num_warps=4,
        )
        return
    q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
    q_raw = q_raw.unflatten(-1, (H, D))
    k_raw = k_raw.unflatten(-1, (H, D))
    v_raw = v_raw.unflatten(-1, (H, D))
    qf = q_raw.float()
    kf = k_raw.float()
    rstd_q = torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + eps)
    rstd_k = torch.rsqrt((kf * kf).mean(dim=-1, keepdim=True) + eps)
    if k_dir_out is not None:
        k_dir_out.copy_((kf * rstd_k).to(k_dir_out.dtype))
    q_norm = (qf * rstd_q * norm_q_w.float()).to(q_out.dtype)
    k_norm = (kf * rstd_k * norm_k_w.float()).to(k_out.dtype)
    q_rot = _pt_apply_rotary_emb_bshd(q_norm, cos, sin)
    k_rot = _pt_apply_rotary_emb_bshd(k_norm, cos, sin)
    q_out.copy_(q_rot.transpose(1, 2))
    k_out[:, :, k_offset : k_offset + S, :].copy_(k_rot.transpose(1, 2))
    v_out[:, :, k_offset : k_offset + S, :].copy_(v_raw.transpose(1, 2).to(v_out.dtype))


def triton_swiglu_chunk2(x_double: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and x_double.is_cuda:
        B, S, two_m = x_double.shape
        M = two_m // 2
        BLOCK_M = 256
        _swiglu_chunk2_kernel[(B * S, triton.cdiv(M, BLOCK_M))](
            x_double,
            out,
            M,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        return out
    x1, x2 = x_double.chunk(2, dim=-1)
    out.copy_((x1.float() * F.silu(x2.float())).to(out.dtype))
    return out


def triton_regain_k_rope_bhsd_v2(
    k_dir: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    gain: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    B, H, S, D = k_dir.shape
    if HAS_TRITON and k_dir.is_cuda and D == 128 and cos.shape[-1] == 96:
        BLOCK_S = 128
        _regain_k_rope_bhsd_v2_kernel[(triton.cdiv(S, BLOCK_S), B * H)](
            k_dir,
            cos,
            sin,
            gain,
            out,
            k_dir.stride(0),
            k_dir.stride(1),
            k_dir.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            cos.stride(0),
            S,
            H,
            BLOCK_S=BLOCK_S,
            num_warps=8,
        )
        return out
    k_bshd = k_dir.transpose(1, 2).float() * gain.float()
    k_rot = _pt_apply_rotary_emb_bshd(k_bshd, cos, sin).to(out.dtype)
    out.copy_(k_rot.transpose(1, 2))
    return out


def _cudnn_fa_with_lse(q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor):
    if q_bhsd.is_cuda and q_bhsd.dtype in (torch.bfloat16, torch.float16):
        out, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            attn_bias=None,
            compute_log_sumexp=True,
            dropout_p=0.0,
            is_causal=False,
        )
        return out, lse.squeeze(-1).contiguous()
    # Exact FP32 reference with log-sum-exp for CPU / FP32
    scale = 1.0 / math.sqrt(q_bhsd.shape[-1])
    scores = torch.matmul(q_bhsd.float(), k_bhsd.float().transpose(-2, -1)) * scale
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v_bhsd.float()).to(q_bhsd.dtype)
    return out, lse.contiguous()


def triton_merge_lse_inplace(o_acc: torch.Tensor, lse_acc: torch.Tensor, o_new: torch.Tensor, lse_new: torch.Tensor):
    B, H, S_q, D = o_acc.shape
    if HAS_TRITON and o_acc.is_cuda and D == 128:
        n_rows = B * H * S_q
        BLOCK_R = 16
        _merge_lse_inplace_kernel[(triton.cdiv(n_rows, BLOCK_R),)](
            o_acc,
            lse_acc,
            o_new,
            lse_new,
            n_rows,
            BLOCK_R=BLOCK_R,
            num_warps=4,
        )
        return
    m = torch.maximum(lse_acc, lse_new)
    w1 = torch.exp(lse_acc - m)
    w2 = torch.exp(lse_new - m)
    z = (w1 + w2).clamp_min(1e-30)
    lse_acc.copy_(m + torch.log(z))
    o_acc.copy_(((w1 / z).unsqueeze(-1) * o_acc.float() + (w2 / z).unsqueeze(-1) * o_new.float()).to(o_acc.dtype))


def triton_merge_lse_to_bsd(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    v_scale: torch.Tensor | None,
    out_bsd: torch.Tensor,
) -> torch.Tensor:
    B, H, S_q, D = o1.shape
    if HAS_TRITON and o1.is_cuda and D == 128:
        n_rows = B * H * S_q
        BLOCK_R = 16
        scale_o1 = v_scale is not None
        vs = v_scale if scale_o1 else o1
        _merge_lse_to_bsd_kernel[(triton.cdiv(n_rows, BLOCK_R),)](
            o1,
            lse1,
            o2,
            lse2,
            vs,
            out_bsd,
            n_rows,
            H,
            S_q,
            SCALE_O1=scale_o1,
            BLOCK_R=BLOCK_R,
            num_warps=4,
        )
        return out_bsd
    m = torch.maximum(lse1, lse2)
    w1 = torch.exp(lse1 - m)
    w2 = torch.exp(lse2 - m)
    z = (w1 + w2).clamp_min(1e-30)
    w1 = w1 / z
    w2 = w2 / z
    if v_scale is not None:
        w1 = w1 * v_scale.float().view(1, H, 1)
    merged = (w1.unsqueeze(-1) * o1.float() + w2.unsqueeze(-1) * o2.float()).to(out_bsd.dtype)
    out_bsd.copy_(merged.transpose(1, 2).reshape(B, S_q, H * D))
    return out_bsd


def triton_bhsd_to_bsd(x_bhsd: torch.Tensor, out_bsd: torch.Tensor) -> torch.Tensor:
    B, H, S_q, D = x_bhsd.shape
    if HAS_TRITON and x_bhsd.is_cuda and D == 128:
        n_rows = B * H * S_q
        BLOCK_R = 16
        _bhsd_to_bsd_kernel[(triton.cdiv(n_rows, BLOCK_R),)](
            x_bhsd,
            out_bsd,
            n_rows,
            H,
            S_q,
            BLOCK_R=BLOCK_R,
            num_warps=4,
        )
        return out_bsd
    out_bsd.copy_(x_bhsd.transpose(1, 2).reshape(B, S_q, H * D).to(out_bsd.dtype))
    return out_bsd


class AKVTurboWorkspace:
    """Zero-allocation reusable scratchpad shared across all LastKV-H3 transformer blocks.

    Bounded by ``b_tile`` so peak activation + workspace memory stays compact even under
    high-concurrency micro-batched video serving.
    """

    def __init__(self, tile_s: int = 16384):
        self.tile_s = int(tile_s)
        self._bufs: dict[str, torch.Tensor] = {}

    def _get(self, key: str, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = self._bufs.get(key)
        need = 1
        for d in shape:
            need *= d
        if t is None or t.device != device or t.dtype != dtype or t.numel() < need:
            t = torch.empty(shape, device=device, dtype=dtype)
            self._bufs[key] = t
            return t
        return t.view(-1)[:need].view(shape)

    def norm_buf(self, b: int, s: int, d: int, dev, dt):
        return self._get("norm", (b, s, d), dev, dt)

    def sub_buf(self, b: int, s: int, d: int, dev, dt):
        return self._get("sub", (b, s, d), dev, dt)

    def qkv_buf(self, b: int, s: int, d3: int, dev, dt):
        return self._get("qkv", (b, s, d3), dev, dt)

    def q_bhsd(self, b: int, h: int, s: int, d: int, dev, dt):
        return self._get("qb", (b, h, s, d), dev, dt)

    def k_loc(self, b: int, h: int, s: int, d: int, dev, dt):
        return self._get("kl", (b, h, s, d), dev, dt)

    def v_loc(self, b: int, h: int, s: int, d: int, dev, dt):
        return self._get("vl", (b, h, s, d), dev, dt)

    def k_tile(self, b: int, h: int, s: int, d: int, dev, dt):
        return self._get("kt", (b, h, s, d), dev, dt)

    def v_tile(self, b: int, h: int, s: int, d: int, dev, dt):
        return self._get("vt", (b, h, s, d), dev, dt)

    def attn_bsd(self, b: int, s: int, hd: int, dev, dt):
        return self._get("ab", (b, s, hd), dev, dt)

    def ff_proj(self, b: int, s: int, m2: int, dev, dt):
        return self._get("fp", (b, s, m2), dev, dt)

    def ff_mid(self, b: int, s: int, m: int, dev, dt):
        return self._get("fm", (b, s, m), dev, dt)

    def clear(self) -> None:
        self._bufs.clear()


def akv_turbo_attention_bhsd_to_bsd(
    q_bhsd: torch.Tensor,
    k_loc_bhsd: torch.Tensor,
    v_loc_bhsd: torch.Tensor,
    out_bsd: torch.Tensor,
    *,
    k_old_bhsd: torch.Tensor | None,
    v_old_bhsd: torch.Tensor | None,
    cos_old: torch.Tensor | None,
    sin_old: torch.Tensor | None,
    gain: torch.Tensor,
    v_scale: torch.Tensor | None,
    workspace: AKVTurboWorkspace,
    tile_s: int | None = None,
) -> torch.Tensor:
    """Zero-allocation tiled attention over shared LastKV + fused transpose directly to ``out_bsd``."""
    B, H, S_q, D = q_bhsd.shape
    S_old = 0 if (k_old_bhsd is None or k_old_bhsd.shape[2] == 0) else int(k_old_bhsd.shape[2])

    if S_old == 0:
        o_loc = F.scaled_dot_product_attention(q_bhsd, k_loc_bhsd, v_loc_bhsd)
        return triton_bhsd_to_bsd(o_loc, out_bsd)

    o_loc, lse_loc = _cudnn_fa_with_lse(q_bhsd, k_loc_bhsd, v_loc_bhsd)

    ts = workspace.tile_s if tile_s is None else int(tile_s)
    o_acc = None
    lse_acc = None
    for start in range(0, S_old, ts):
        end = min(start + ts, S_old)
        t_len = end - start
        k_tile = workspace.k_tile(B, H, t_len, D, q_bhsd.device, q_bhsd.dtype)
        triton_regain_k_rope_bhsd_v2(
            k_old_bhsd[:, :, start:end, :],
            cos_old[start:end],
            sin_old[start:end],
            gain,
            k_tile,
        )
        v_tile = v_old_bhsd[:, :, start:end, :]
        if v_old_bhsd.stride(0) >= (1 << 31) - 1 or (B > 1 and v_old_bhsd.stride(0) * B >= (1 << 31) - 1):
            vt = workspace.v_tile(B, H, t_len, D, q_bhsd.device, q_bhsd.dtype)
            vt.copy_(v_tile)
            v_tile = vt
        o_t, lse_t = _cudnn_fa_with_lse(q_bhsd, k_tile, v_tile)
        if o_acc is None:
            o_acc, lse_acc = o_t, lse_t
        else:
            triton_merge_lse_inplace(o_acc, lse_acc, o_t, lse_t)

    return triton_merge_lse_to_bsd(o_acc, lse_acc, o_loc, lse_loc, v_scale, out_bsd)
