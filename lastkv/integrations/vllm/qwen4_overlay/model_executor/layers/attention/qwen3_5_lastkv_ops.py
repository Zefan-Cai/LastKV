# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the LastKV project
"""Opt-in vLLM V1 Paged Triton 2-Zone ``sliding_1c`` LastKV engine for Qwen3.5 (``8L -> 1L``).

Implements exact shift-invariant ``sliding_1c`` LastKV attention inside vLLM V1's
``unified_attention_with_output`` path for ``Qwen3_5ForConditionalGeneration`` /
``Qwen3_5ForCausalLM``:

  - **Zone 1 (Own Bounded Sliding-Window + Sink KV Cache)**:
      * Pinned sink tokens ``[0, min(sink_tokens, slot_pos - C + 1))``
      * Local sliding window ``[max(0, slot_pos - C + 1), slot_pos]``
    attended with raw post-MRoPE query ``Q``.
  - **Zone 2 (Single Shared Full-KV Donor Layer, e.g. ``L23``)**:
      * Far history ``[sink_tokens, slot_pos - C]`` (when ``slot_pos >= C + sink_tokens``)
    attended with RoPE-equivariant ``PartialRoPEDualSubspaceAdapter.project_query(Q)``,
    output projected by ``project_donor_output(O_don, Q)``, and fused with exact FP32
    2-way LSE merge.
  - **3D MRoPE Safe**: Logical KV slot indices ``slot_pos`` are always derived from
    ``attn_metadata.query_start_loc`` and ``attn_metadata.seq_lens`` (never from 3D MRoPE
    ``positions``), ensuring exact multimodal image & video parity.
  - **R04 Zero-Overhead Short-Context Bypass**: When not capturing a CUDA graph and
    ``attn_metadata.max_seq_len <= chunk_size``, bypasses directly to native FlashAttention.
  - **CUDA-Graph Safe Decode**: Fixed-grid Split-K decode kernel (``max_query_len == 1``)
    dynamically skips the donor loop on-GPU when ``slot_pos < C + sink_tokens`` with zero
    host-device syncs.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load_file


def compute_qwen3_5_apc_safe_sliding_window(chunk_size: int, block_size: int) -> int:
    """APC-safe consumer window for ``sliding_1c`` ensuring ``[i - C + 1, i]`` stays resident."""
    cs = int(chunk_size)
    bs_eff = max(int(block_size), cs)
    return cs + bs_eff


class LastKVQwen3_5ConsumerContext:
    """Holds consumer-layer LastKV metadata and ``PartialRoPEDualSubspaceAdapter`` weights."""

    def __init__(
        self,
        *,
        layer_idx: int,
        donor_layer_idx: int,
        chunk_size: int,
        sink_tokens: int,
        num_heads: int,
        num_kv_heads: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        scaling: float,
        tp_rank: int = 0,
        tp_size: int = 1,
        alphas_path: str = "",
        use_kv_adapter: bool = True,
        use_cross_head: bool = False,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.donor_layer_idx = int(donor_layer_idx)
        self.donor_layer_name: Optional[str] = None
        self.chunk_size = int(chunk_size)
        self.sink_tokens = int(sink_tokens)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.num_groups = self.num_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.half_r = self.rotary_dim // 2
        self.nope_dim = self.head_dim - self.rotary_dim
        self.scaling = float(scaling)
        self.tp_size = int(tp_size)
        self.use_cross_head = bool(use_cross_head)
        if self.use_cross_head:
            assert self.tp_size == 1, (
                f"Cross-head LastKV adapter requires tp_size==1, got tp_size={self.tp_size}"
            )

        # CPU copies loaded at init, moved to GPU in process_weights_after_loading().
        self._device: Optional[torch.device] = None
        self._dtype: Optional[torch.dtype] = None
        self.mk_rope_a: Optional[torch.Tensor] = None  # [1, H_q, half_r] fp32
        self.mk_rope_b: Optional[torch.Tensor] = None  # [1, H_q, half_r] fp32
        self.mk_nope_t: Optional[torch.Tensor] = None  # [H_kv, nope_dim, nope_dim] act_dtype
        self.mv: Optional[torch.Tensor] = None         # [H_kv, D, D] act_dtype
        # Cross-head adapter tensors (used when use_cross_head=True)
        self.xh_rope_a: Optional[torch.Tensor] = None   # [half_r, H_kv, H_kv] fp32
        self.xh_rope_b: Optional[torch.Tensor] = None   # [half_r, H_kv, H_kv] fp32
        self.xh_nope_wq: Optional[torch.Tensor] = None  # [H_kv, nope_dim, H_kv * nope_dim] act_dtype
        self.xh_mv_wv: Optional[torch.Tensor] = None    # [H_kv, H_kv * D, D] act_dtype
        self.dynq_w1: Optional[torch.Tensor] = None    # [H_q, nope_dim, R] act_dtype
        self.dynq_w3: Optional[torch.Tensor] = None
        self.dynq_w2: Optional[torch.Tensor] = None    # [H_q, R, nope_dim or H_kv*nope_dim] act_dtype
        self.dyno_w1: Optional[torch.Tensor] = None    # [H_q, D, R] act_dtype
        self.dyno_wq: Optional[torch.Tensor] = None    # [H_q, nope_dim, R] act_dtype
        self.dyno_w2: Optional[torch.Tensor] = None    # [H_q, R, D] act_dtype

        self._cpu_state: dict[str, torch.Tensor] = {}
        if use_kv_adapter and alphas_path and os.path.isfile(alphas_path):
            sd = load_file(alphas_path, device="cpu")
            prefix = f"adapter.{self.layer_idx}."
            if self.use_cross_head:
                for nm in (
                    "xh_rope_a",
                    "xh_rope_b",
                    "xh_nope",
                    "xh_mv",
                    "dynq_w1",
                    "dynq_w3",
                    "dynq_w2",
                    "dyno_w1",
                    "dyno_wq",
                    "dyno_w2",
                ):
                    k = prefix + nm
                    if k in sd:
                        self._cpu_state[nm] = sd[k].contiguous()
            else:
                # Compute TP slices for KV heads and Q heads
                if total_num_kv_heads >= tp_size:
                    kv_start = tp_rank * num_kv_heads
                    kv_slice = slice(kv_start, kv_start + num_kv_heads)
                else:
                    rep = tp_size // total_num_kv_heads
                    kv_idx = tp_rank // rep
                    kv_slice = slice(kv_idx, kv_idx + 1)
                q_start = tp_rank * num_heads
                q_slice = slice(q_start, q_start + num_heads)

                for nm in ("mk_rope_a", "mk_rope_b", "mk_nope", "mv"):
                    k = prefix + nm
                    if k in sd:
                        self._cpu_state[nm] = sd[k][kv_slice].contiguous()
                for nm in ("dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
                    k = prefix + nm
                    if k in sd:
                        self._cpu_state[nm] = sd[k][q_slice].contiguous()

    def to_device(self, device: torch.device, dtype: torch.dtype) -> None:
        if self._device == device and self._dtype == dtype:
            return
        self._device = device
        self._dtype = dtype
        if self.use_cross_head:
            if "xh_rope_a" in self._cpu_state and "xh_rope_b" in self._cpu_state:
                self.xh_rope_a = self._cpu_state["xh_rope_a"].float().to(device=device).contiguous()
                self.xh_rope_b = self._cpu_state["xh_rope_b"].float().to(device=device).contiguous()
            if "xh_nope" in self._cpu_state:
                self.xh_nope_wq = (
                    self._cpu_state["xh_nope"]
                    .to(device=device, dtype=dtype)
                    .view(self.num_kv_heads * self.nope_dim, self.num_kv_heads, self.nope_dim)
                    .permute(1, 2, 0)
                    .contiguous()
                )
            if "xh_mv" in self._cpu_state:
                self.xh_mv_wv = (
                    self._cpu_state["xh_mv"]
                    .to(device=device, dtype=dtype)
                    .view(self.num_kv_heads * self.head_dim, self.num_kv_heads, self.head_dim)
                    .permute(1, 0, 2)
                    .contiguous()
                )
        else:
            if "mk_rope_a" in self._cpu_state and "mk_rope_b" in self._cpu_state:
                self.mk_rope_a = (
                    self._cpu_state["mk_rope_a"]
                    .float()
                    .repeat_interleave(self.num_groups, dim=0)
                    .unsqueeze(0)
                    .to(device=device)
                    .contiguous()
                )
                self.mk_rope_b = (
                    self._cpu_state["mk_rope_b"]
                    .float()
                    .repeat_interleave(self.num_groups, dim=0)
                    .unsqueeze(0)
                    .to(device=device)
                    .contiguous()
                )
            if "mk_nope" in self._cpu_state:
                self.mk_nope_t = (
                    self._cpu_state["mk_nope"]
                    .to(device=device, dtype=dtype)
                    .transpose(-1, -2)
                    .contiguous()
                )
            if "mv" in self._cpu_state:
                self.mv = self._cpu_state["mv"].to(device=device, dtype=dtype).contiguous()
        for nm in ("dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
            if nm in self._cpu_state:
                setattr(
                    self,
                    nm,
                    self._cpu_state[nm].to(device=device, dtype=dtype).contiguous(),
                )

    @staticmethod
    def _rms_norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)

    def project_query(self, q_nhd: torch.Tensor) -> torch.Tensor:
        """Transform ``q [N, H_q, D]`` -> ``q_past [N, H_q, D]`` (RoPE-equivariant)."""
        if self.mk_rope_a is None and self.mk_nope_t is None:
            return q_nhd
        N, H_q, D = q_nhd.shape
        dtype = q_nhd.dtype
        parts: list[torch.Tensor] = []

        if self.half_r > 0:
            if self.mk_rope_a is not None and self.mk_rope_b is not None:
                q0 = q_nhd[..., : self.half_r].float()
                q1 = q_nhd[..., self.half_r : self.rotary_dim].float()
                r0 = (self.mk_rope_a * q0 + self.mk_rope_b * q1).to(dtype)
                r1 = (-self.mk_rope_b * q0 + self.mk_rope_a * q1).to(dtype)
                parts.extend([r0, r1])
            else:
                parts.append(q_nhd[..., : self.rotary_dim])

        if self.nope_dim > 0:
            qn = q_nhd[..., self.rotary_dim :]  # [N, H_q, nope_dim]
            if self.mk_nope_t is not None:
                qn_h = (
                    qn.view(N, self.num_kv_heads, self.num_groups, self.nope_dim)
                    .permute(1, 0, 2, 3)
                    .reshape(self.num_kv_heads, N * self.num_groups, self.nope_dim)
                )
                qp_n = (
                    torch.bmm(qn_h, self.mk_nope_t)
                    .view(self.num_kv_heads, N, self.num_groups, self.nope_dim)
                    .permute(1, 0, 2, 3)
                    .reshape(N, H_q, self.nope_dim)
                )
            else:
                qp_n = qn

            if self.dynq_w2 is not None and self.dynq_w1 is not None and self.dynq_w3 is not None:
                qn_u = self._rms_norm_last(qn).transpose(0, 1).contiguous()  # [H_q, N, nope_dim]
                h1 = torch.bmm(qn_u, self.dynq_w1)
                h3 = torch.bmm(qn_u, self.dynq_w3)
                dq = torch.bmm(F.silu(h1) * h3, self.dynq_w2).transpose(0, 1)
                rms = torch.sqrt(qp_n.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                qp_n = qp_n + (torch.tanh(dq.float()) * rms).to(dtype)
            parts.append(qp_n)

        return torch.cat(parts, dim=-1).contiguous() if len(parts) > 1 else parts[0].contiguous()

    def project_donor_output(self, o_don_nhd: torch.Tensor, q_raw_nhd: torch.Tensor) -> torch.Tensor:
        """Transform donor attention output ``[N, H_q, D]`` via ``O_don @ M_v`` + gated SwiGLU."""
        if self.mv is None and self.dyno_w2 is None:
            return o_don_nhd
        N, H_q, D = o_don_nhd.shape
        dtype = o_don_nhd.dtype
        if self.mv is not None:
            oh = (
                o_don_nhd.view(N, self.num_kv_heads, self.num_groups, D)
                .permute(1, 0, 2, 3)
                .reshape(self.num_kv_heads, N * self.num_groups, D)
            )
            out = (
                torch.bmm(oh, self.mv)
                .view(self.num_kv_heads, N, self.num_groups, D)
                .permute(1, 0, 2, 3)
                .reshape(N, H_q, D)
            )
        else:
            out = o_don_nhd

        if self.dyno_w2 is not None and self.dyno_w1 is not None and self.dyno_wq is not None:
            on_u = self._rms_norm_last(o_don_nhd).transpose(0, 1).contiguous()  # [H_q, N, D]
            q_src = q_raw_nhd[..., self.rotary_dim :] if self.nope_dim > 0 else q_raw_nhd
            qn_u = self._rms_norm_last(q_src).transpose(0, 1).contiguous()
            g1 = torch.bmm(on_u, self.dyno_w1)
            gq = torch.bmm(qn_u, self.dyno_wq)
            do = torch.bmm(F.silu(g1) * gq, self.dyno_w2).transpose(0, 1)
            rms = torch.sqrt(out.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            out = out + (torch.tanh(do.float()) * rms).to(dtype)
        return out

    def project_query_xh(self, q_nhd: torch.Tensor) -> torch.Tensor:
        """Transform ``q [N, H_q, D]`` -> cross-head ``q_xh [N, H_q, H_kv, D]`` (MRoPE-equivariant)."""
        N, H_q, D = q_nhd.shape
        H_kv = self.num_kv_heads
        G = self.num_groups
        dtype = q_nhd.dtype
        parts: list[torch.Tensor] = []

        if self.half_r > 0:
            q_g = q_nhd.view(N, H_kv, G, D)
            if self.xh_rope_a is not None and self.xh_rope_b is not None:
                q0 = q_g[..., : self.half_r].float()
                q1 = q_g[..., self.half_r : self.rotary_dim].float()
                r0 = (
                    torch.einsum("ncgf,fdc->ncgdf", q0, self.xh_rope_a)
                    + torch.einsum("ncgf,fdc->ncgdf", q1, self.xh_rope_b)
                ).to(dtype)
                r1 = (
                    -torch.einsum("ncgf,fdc->ncgdf", q0, self.xh_rope_b)
                    + torch.einsum("ncgf,fdc->ncgdf", q1, self.xh_rope_a)
                ).to(dtype)
                parts.append(r0.reshape(N, H_q, H_kv, self.half_r))
                parts.append(r1.reshape(N, H_q, H_kv, self.half_r))
            else:
                z_r = torch.zeros((N, H_kv, G, H_kv, self.rotary_dim), dtype=dtype, device=q_nhd.device)
                idx = torch.arange(H_kv, device=q_nhd.device)
                z_r[:, idx, :, idx, :] = q_g[..., : self.rotary_dim]
                parts.append(z_r.reshape(N, H_q, H_kv, self.rotary_dim))

        if self.nope_dim > 0:
            qn = q_nhd[..., self.rotary_dim :]  # [N, H_q, nope_dim]
            if self.xh_nope_wq is not None:
                qn_c = (
                    qn.view(N, H_kv, G, self.nope_dim)
                    .permute(1, 0, 2, 3)
                    .reshape(H_kv, N * G, self.nope_dim)
                )
                qp_flat = (
                    torch.bmm(qn_c, self.xh_nope_wq)
                    .view(H_kv, N, G, H_kv * self.nope_dim)
                    .permute(1, 0, 2, 3)
                    .reshape(N, H_q, H_kv * self.nope_dim)
                )
            else:
                z_n = torch.zeros((N, H_kv, G, H_kv, self.nope_dim), dtype=dtype, device=q_nhd.device)
                idx = torch.arange(H_kv, device=q_nhd.device)
                z_n[:, idx, :, idx, :] = qn.view(N, H_kv, G, self.nope_dim)
                qp_flat = z_n.reshape(N, H_q, H_kv * self.nope_dim)

            if self.dynq_w2 is not None and self.dynq_w1 is not None and self.dynq_w3 is not None:
                qn_u = self._rms_norm_last(qn).transpose(0, 1).contiguous()
                h1 = torch.bmm(qn_u, self.dynq_w1)
                h3 = torch.bmm(qn_u, self.dynq_w3)
                dq = torch.bmm(F.silu(h1) * h3, self.dynq_w2).transpose(0, 1)
                rms = torch.sqrt(qp_flat.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                qp_flat = qp_flat + (torch.tanh(dq.float()) * rms).to(dtype)
            parts.append(qp_flat.view(N, H_q, H_kv, self.nope_dim))

        return torch.cat(parts, dim=-1).contiguous() if len(parts) > 1 else parts[0].contiguous()

    def project_donor_output_xh(self, o_xh_nhkd: torch.Tensor, q_raw_nhd: torch.Tensor) -> torch.Tensor:
        """Transform cross-head donor output ``o_xh [N, H_q, H_kv, D]`` -> ``[N, H_q, D]``."""
        N, H_q, H_kv, D = o_xh_nhkd.shape
        G = self.num_groups
        dtype = o_xh_nhkd.dtype
        if self.xh_mv_wv is not None:
            o_c = (
                o_xh_nhkd.view(N, H_kv, G, H_kv * D)
                .permute(1, 0, 2, 3)
                .reshape(H_kv, N * G, H_kv * D)
            )
            out = (
                torch.bmm(o_c, self.xh_mv_wv)
                .view(H_kv, N, G, D)
                .permute(1, 0, 2, 3)
                .reshape(N, H_q, D)
            )
        else:
            idx = torch.arange(H_kv, device=o_xh_nhkd.device)
            out = o_xh_nhkd.view(N, H_kv, G, H_kv, D)[:, idx, :, idx, :].reshape(N, H_q, D)

        if self.dyno_w2 is not None and self.dyno_w1 is not None and self.dyno_wq is not None:
            on_u = self._rms_norm_last(out).transpose(0, 1).contiguous()
            q_src = q_raw_nhd[..., self.rotary_dim :] if self.nope_dim > 0 else q_raw_nhd
            qn_u = self._rms_norm_last(q_src).transpose(0, 1).contiguous()
            g1 = torch.bmm(on_u, self.dyno_w1)
            gq = torch.bmm(qn_u, self.dyno_wq)
            do = torch.bmm(F.silu(g1) * gq, self.dyno_w2).transpose(0, 1)
            rms = torch.sqrt(out.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            out = out + (torch.tanh(do.float()) * rms).to(dtype)
        return out.contiguous()


# =============================================================================
# Triton Paged 2-Zone sliding_1c Kernels (Decode Split-K + Prefill Tile-Q)
# =============================================================================


@triton.jit
def _load_kv_tile(
    cache_ptr,
    block_table_req_ptr,
    keys,
    key_valid,
    kv_head,
    stride_blk,
    stride_tok,
    stride_h,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    scale_val,
    OUT_DTYPE: tl.constexpr,
):
    offs_d = tl.arange(0, HEAD_DIM)
    blk_idx = keys // PAGE_SIZE
    blk_off = keys % PAGE_SIZE
    phys_blk = tl.load(block_table_req_ptr + blk_idx, mask=key_valid, other=0).to(tl.int64)
    ptrs = (
        cache_ptr
        + phys_blk[:, None] * stride_blk
        + blk_off[:, None].to(tl.int64) * stride_tok
        + kv_head * stride_h
        + offs_d[None, :]
    )
    val = tl.load(ptrs, mask=key_valid[:, None], other=0.0)
    if IS_FP8:
        val = (val.to(tl.float32) * scale_val).to(OUT_DTYPE)
    else:
        val = val.to(OUT_DTYPE)
    return val


@triton.jit
def _qwen3_5_decode_2zone_splitk_kernel(
    q_ptr,
    qp_ptr,
    own_k_ptr,
    own_v_ptr,
    don_k_ptr,
    don_v_ptr,
    own_bt_ptr,
    don_bt_ptr,
    seq_lens_ptr,
    part_o_own_ptr,
    part_m_own_ptr,
    part_l_own_ptr,
    part_o_don_ptr,
    part_m_don_ptr,
    part_l_don_ptr,
    own_k_scale_ptr,
    own_v_scale_ptr,
    don_k_scale_ptr,
    don_v_scale_ptr,
    sm_scale,
    stride_q_row,
    stride_q_h,
    stride_qp_row,
    stride_qp_h,
    stride_ok_blk,
    stride_ok_tok,
    stride_ok_h,
    stride_ov_blk,
    stride_ov_tok,
    stride_ov_h,
    stride_dk_blk,
    stride_dk_tok,
    stride_dk_h,
    stride_dv_blk,
    stride_dv_tok,
    stride_dv_h,
    stride_own_bt,
    stride_don_bt,
    stride_po_row,
    stride_po_h,
    stride_po_sp,
    stride_pm_row,
    stride_pm_h,
    stride_pm_sp,
    num_reqs,
    OWN_PAGE_SIZE: tl.constexpr,
    DON_PAGE_SIZE: tl.constexpr,
    LASTKV_CHUNK: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    kv_h = tl.program_id(1)
    sp = tl.program_id(2)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < GROUP_SIZE
    q_h_base = kv_h * GROUP_SIZE

    if row >= num_reqs:
        m_neg = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        z_l = tl.zeros((BLOCK_M,), dtype=tl.float32)
        z_o = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        pm_off = row * stride_pm_row + (q_h_base + offs_m) * stride_pm_h + sp * stride_pm_sp
        po_off = row * stride_po_row + (q_h_base + offs_m)[:, None] * stride_po_h + sp * stride_po_sp + offs_d[None, :]
        tl.store(part_m_own_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_own_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_own_ptr + po_off, z_o, mask=m_mask[:, None])
        tl.store(part_m_don_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_don_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_don_ptr + po_off, z_o, mask=m_mask[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
    slot_pos = seq_len - 1
    if slot_pos < 0:
        m_neg = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        z_l = tl.zeros((BLOCK_M,), dtype=tl.float32)
        z_o = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        pm_off = row * stride_pm_row + (q_h_base + offs_m) * stride_pm_h + sp * stride_pm_sp
        po_off = row * stride_po_row + (q_h_base + offs_m)[:, None] * stride_po_h + sp * stride_po_sp + offs_d[None, :]
        tl.store(part_m_own_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_own_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_own_ptr + po_off, z_o, mask=m_mask[:, None])
        tl.store(part_m_don_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_don_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_don_ptr + po_off, z_o, mask=m_mask[:, None])
        return

    # Load Q [BLOCK_M, D]
    q_ptrs = q_ptr + row * stride_q_row + (q_h_base + offs_m)[:, None] * stride_q_h + offs_d[None, :]
    q_mat = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    Q_DTYPE: tl.constexpr = q_mat.dtype

    ok_sc = tl.load(own_k_scale_ptr) if IS_FP8 else 1.0
    ov_sc = tl.load(own_v_scale_ptr) if IS_FP8 else 1.0
    dk_sc = tl.load(don_k_scale_ptr) if IS_FP8 else 1.0
    dv_sc = tl.load(don_v_scale_ptr) if IS_FP8 else 1.0

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * LOG2E
    offs_n = tl.arange(0, BLOCK_N)

    # Zone 1 (Own KV): only split 0 processes the small bounded local + sink ranges (<= 2304 toks)
    m_own = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_own = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_own = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    own_bt_req = own_bt_ptr + row * stride_own_bt
    loc_start = tl.maximum(0, slot_pos - LASTKV_CHUNK + 1)
    sink_end = tl.minimum(SINK_TOKENS, loc_start)  # disjoint from local window!

    # Distribute own tiles across splits only if needed; splitting across local+sink keeps load balanced even at short ctx
    n_sink_tiles = (sink_end + BLOCK_N - 1) // BLOCK_N
    loc_len = slot_pos + 1 - loc_start
    n_loc_tiles = (loc_len + BLOCK_N - 1) // BLOCK_N
    tot_own_tiles = n_sink_tiles + n_loc_tiles
    own_tiles_per_sp = (tot_own_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    o_t0 = sp * own_tiles_per_sp
    o_t1 = tl.minimum(tot_own_tiles, o_t0 + own_tiles_per_sp)

    for tile_idx in range(o_t0, o_t1):
        if tile_idx < n_sink_tiles:
            k_start = tile_idx * BLOCK_N
            k_hi = sink_end
        else:
            k_start = loc_start + (tile_idx - n_sink_tiles) * BLOCK_N
            k_hi = slot_pos + 1
        keys = k_start + offs_n
        k_valid = keys < k_hi
        k_tile = _load_kv_tile(
            own_k_ptr, own_bt_req, keys, k_valid, kv_h,
            stride_ok_blk, stride_ok_tok, stride_ok_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ok_sc, Q_DTYPE,
        )
        v_tile = _load_kv_tile(
            own_v_ptr, own_bt_req, keys, k_valid, kv_h,
            stride_ov_blk, stride_ov_tok, stride_ov_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ov_sc, Q_DTYPE,
        )
        s = tl.dot(q_mat, tl.trans(k_tile)) * qk_scale
        s = tl.where(k_valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_own, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_own - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_own = l_own * alpha + tl.sum(p, axis=1)
        acc_own = acc_own * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
        m_own = m_new

    pm_off = row * stride_pm_row + (q_h_base + offs_m) * stride_pm_h + sp * stride_pm_sp
    po_off = row * stride_po_row + (q_h_base + offs_m)[:, None] * stride_po_h + sp * stride_po_sp + offs_d[None, :]
    tl.store(part_m_own_ptr + pm_off, m_own, mask=m_mask)
    tl.store(part_l_own_ptr + pm_off, l_own, mask=m_mask)
    tl.store(part_o_own_ptr + po_off, acc_own, mask=m_mask[:, None])

    # Zone 2 (Donor KV): [SINK_TOKENS, slot_pos - LASTKV_CHUNK + 1)
    m_don = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_don = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_don = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    don_hi = slot_pos - LASTKV_CHUNK + 1
    if don_hi > SINK_TOKENS:
        qp_ptrs = qp_ptr + row * stride_qp_row + (q_h_base + offs_m)[:, None] * stride_qp_h + offs_d[None, :]
        qp_mat = tl.load(qp_ptrs, mask=m_mask[:, None], other=0.0)
        don_bt_req = don_bt_ptr + row * stride_don_bt
        don_len = don_hi - SINK_TOKENS
        tot_don_tiles = (don_len + BLOCK_N - 1) // BLOCK_N
        don_tiles_per_sp = (tot_don_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        d_t0 = sp * don_tiles_per_sp
        d_t1 = tl.minimum(tot_don_tiles, d_t0 + don_tiles_per_sp)

        for tile_idx in range(d_t0, d_t1):
            keys = SINK_TOKENS + tile_idx * BLOCK_N + offs_n
            k_valid = keys < don_hi
            k_tile = _load_kv_tile(
                don_k_ptr, don_bt_req, keys, k_valid, kv_h,
                stride_dk_blk, stride_dk_tok, stride_dk_h,
                DON_PAGE_SIZE, HEAD_DIM, IS_FP8, dk_sc, Q_DTYPE,
            )
            v_tile = _load_kv_tile(
                don_v_ptr, don_bt_req, keys, k_valid, kv_h,
                stride_dv_blk, stride_dv_tok, stride_dv_h,
                DON_PAGE_SIZE, HEAD_DIM, IS_FP8, dv_sc, Q_DTYPE,
            )
            s = tl.dot(qp_mat, tl.trans(k_tile)) * qk_scale
            s = tl.where(k_valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_don, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_don - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            l_don = l_don * alpha + tl.sum(p, axis=1)
            acc_don = acc_don * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
            m_don = m_new

    tl.store(part_m_don_ptr + pm_off, m_don, mask=m_mask)
    tl.store(part_l_don_ptr + pm_off, l_don, mask=m_mask)
    tl.store(part_o_don_ptr + po_off, acc_don, mask=m_mask[:, None])


@triton.jit
def _qwen3_5_merge_splitk_kernel(
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    out_o_ptr,
    out_lse_ptr,
    stride_po_row,
    stride_po_h,
    stride_po_sp,
    stride_pm_row,
    stride_pm_h,
    stride_pm_sp,
    stride_oo_row,
    stride_oo_h,
    stride_ol_row,
    stride_ol_h,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    LN2: tl.constexpr = 0.6931471805599453

    m_max = float("-inf")
    for sp in tl.static_range(NUM_SPLITS):
        m_sp = tl.load(part_m_ptr + row * stride_pm_row + h * stride_pm_h + sp * stride_pm_sp)
        m_max = tl.maximum(m_max, m_sp)

    if m_max == float("-inf"):
        tl.store(out_o_ptr + row * stride_oo_row + h * stride_oo_h + offs_d, tl.zeros((HEAD_DIM,), dtype=tl.float32))
        tl.store(out_lse_ptr + row * stride_ol_row + h * stride_ol_h, float("-inf"))
        return

    l_sum = 0.0
    o_acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for sp in tl.static_range(NUM_SPLITS):
        pm_off = row * stride_pm_row + h * stride_pm_h + sp * stride_pm_sp
        m_sp = tl.load(part_m_ptr + pm_off)
        l_sp = tl.load(part_l_ptr + pm_off)
        w = tl.where(m_sp == float("-inf"), 0.0, tl.exp2(m_sp - m_max))
        l_sum += w * l_sp
        o_sp = tl.load(part_o_ptr + row * stride_po_row + h * stride_po_h + sp * stride_po_sp + offs_d)
        o_acc += w * o_sp

    inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    o_norm = o_acc * inv_l
    lse_nat = tl.where(l_sum > 0.0, m_max * LN2 + tl.log(l_sum), float("-inf"))
    tl.store(out_o_ptr + row * stride_oo_row + h * stride_oo_h + offs_d, o_norm)
    tl.store(out_lse_ptr + row * stride_ol_row + h * stride_ol_h, lse_nat)


@triton.jit
def _qwen3_5_prefill_2zone_tileq_kernel(
    q_ptr,
    qp_ptr,
    own_k_ptr,
    own_v_ptr,
    don_k_ptr,
    don_v_ptr,
    own_bt_ptr,
    don_bt_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    out_o_own_ptr,
    out_lse_own_ptr,
    out_o_don_ptr,
    out_lse_don_ptr,
    own_k_scale_ptr,
    own_v_scale_ptr,
    don_k_scale_ptr,
    don_v_scale_ptr,
    sm_scale,
    stride_q_row,
    stride_q_h,
    stride_qp_row,
    stride_qp_h,
    stride_ok_blk,
    stride_ok_tok,
    stride_ok_h,
    stride_ov_blk,
    stride_ov_tok,
    stride_ov_h,
    stride_dk_blk,
    stride_dk_tok,
    stride_dk_h,
    stride_dv_blk,
    stride_dv_tok,
    stride_dv_h,
    stride_own_bt,
    stride_don_bt,
    stride_oo_row,
    stride_oo_h,
    stride_ol_row,
    stride_ol_h,
    OWN_PAGE_SIZE: tl.constexpr,
    DON_PAGE_SIZE: tl.constexpr,
    LASTKV_CHUNK: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TILE_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """High-intensity Tile-Q x G Paged Prefill Kernel (64 queries per KV tile load!).

    Grid: ``(cdiv(max_query_len, TILE_Q), num_reqs, num_kv_heads)``.
    Every token in a CTA belongs to the same request ``req``, sharing one block table.
    """
    tile_q_id = tl.program_id(0)
    req = tl.program_id(1)
    kv_h = tl.program_id(2)

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int32)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int32)
    q_len = q_end - q_start
    t_base = tile_q_id * TILE_Q
    if t_base >= q_len:
        return

    seq_len = tl.load(seq_lens_ptr + req).to(tl.int32)
    batch_start = seq_len - q_len

    BLOCK_MG: tl.constexpr = TILE_Q * GROUP_SIZE
    offs_mg = tl.arange(0, BLOCK_MG)
    t_rel = offs_mg // GROUP_SIZE          # [0..TILE_Q-1]
    g_idx = offs_mg % GROUP_SIZE           # [0..G-1]
    t_in_req = t_base + t_rel
    mg_valid = t_in_req < q_len
    rows = q_start + tl.minimum(t_in_req, q_len - 1)
    heads = kv_h * GROUP_SIZE + g_idx
    slot_pos = batch_start + t_in_req      # [BLOCK_MG] exact logical KV slot position!

    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    qk_scale = sm_scale * LOG2E

    ok_sc = tl.load(own_k_scale_ptr) if IS_FP8 else 1.0
    ov_sc = tl.load(own_v_scale_ptr) if IS_FP8 else 1.0
    dk_sc = tl.load(don_k_scale_ptr) if IS_FP8 else 1.0
    dv_sc = tl.load(don_v_scale_ptr) if IS_FP8 else 1.0

    min_slot = batch_start + t_base
    max_slot = batch_start + tl.minimum(t_base + TILE_Q, q_len) - 1

    # ----- Pass 1: Zone 1 (Own KV: sink [0, sink_hi) union local [loc_lo, max_slot + 1)) -----
    q_ptrs = q_ptr + rows[:, None] * stride_q_row + heads[:, None] * stride_q_h + offs_d[None, :]
    q_mat = tl.load(q_ptrs, mask=mg_valid[:, None], other=0.0)
    Q_DTYPE: tl.constexpr = q_mat.dtype

    m_i = tl.full((BLOCK_MG,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_MG,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=tl.float32)

    own_bt_req = own_bt_ptr + req * stride_own_bt
    loc_lo = tl.maximum(0, min_slot - LASTKV_CHUNK + 1)
    # Sink tokens strictly older than local window for at least one token in this tile:
    sink_hi = tl.minimum(SINK_TOKENS, tl.maximum(0, max_slot - LASTKV_CHUNK + 1))
    # Avoid visiting [0, loc_lo) twice if loc_lo < sink_hi: clamp sink_hi <= loc_lo
    sink_loop_hi = tl.minimum(sink_hi, loc_lo)

    for k_start in range(0, sink_loop_hi, BLOCK_N):
        keys = k_start + offs_n
        k_in = keys < sink_loop_hi
        k_tile = _load_kv_tile(
            own_k_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ok_blk, stride_ok_tok, stride_ok_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ok_sc, Q_DTYPE,
        )
        v_tile = _load_kv_tile(
            own_v_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ov_blk, stride_ov_tok, stride_ov_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ov_sc, Q_DTYPE,
        )
        s = tl.dot(q_mat, tl.trans(k_tile)) * qk_scale
        # Valid sink key j for query i: j < SINK_TOKENS and j <= i - C
        vis = k_in[None, :] & (keys[None, :] <= (slot_pos[:, None] - LASTKV_CHUNK)) & mg_valid[:, None]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
        m_i = m_new

    for k_start in range(loc_lo, max_slot + 1, BLOCK_N):
        keys = k_start + offs_n
        k_in = keys <= max_slot
        k_tile = _load_kv_tile(
            own_k_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ok_blk, stride_ok_tok, stride_ok_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ok_sc, Q_DTYPE,
        )
        v_tile = _load_kv_tile(
            own_v_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ov_blk, stride_ov_tok, stride_ov_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ov_sc, Q_DTYPE,
        )
        s = tl.dot(q_mat, tl.trans(k_tile)) * qk_scale
        # Valid own key j in [loc_lo, max_slot]: causal (j <= i) AND (j >= i - C + 1 OR j < SINK_TOKENS)
        in_win = keys[None, :] >= (slot_pos[:, None] - LASTKV_CHUNK + 1)
        in_sink = keys[None, :] < SINK_TOKENS
        vis = k_in[None, :] & (keys[None, :] <= slot_pos[:, None]) & (in_win | in_sink) & mg_valid[:, None]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_own_out = (acc * inv_l[:, None]).to(Q_DTYPE)
    lse_own_out = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), float("-inf"))

    oo_ptrs = out_o_own_ptr + rows[:, None] * stride_oo_row + heads[:, None] * stride_oo_h + offs_d[None, :]
    ol_ptrs = out_lse_own_ptr + rows * stride_ol_row + heads * stride_ol_h
    tl.store(oo_ptrs, o_own_out, mask=mg_valid[:, None])
    tl.store(ol_ptrs, lse_own_out, mask=mg_valid)

    # ----- Pass 2: Zone 2 (Donor KV: [SINK_TOKENS, max_slot - LASTKV_CHUNK + 1)) -----
    don_hi = max_slot - LASTKV_CHUNK + 1
    od_ptrs = out_o_don_ptr + rows[:, None] * stride_oo_row + heads[:, None] * stride_oo_h + offs_d[None, :]
    old_ptrs = out_lse_don_ptr + rows * stride_ol_row + heads * stride_ol_h

    if don_hi <= SINK_TOKENS:
        tl.store(od_ptrs, tl.zeros((BLOCK_MG, HEAD_DIM), dtype=Q_DTYPE), mask=mg_valid[:, None])
        tl.store(old_ptrs, tl.full((BLOCK_MG,), float("-inf"), dtype=tl.float32), mask=mg_valid)
        return

    qp_ptrs = qp_ptr + rows[:, None] * stride_qp_row + heads[:, None] * stride_qp_h + offs_d[None, :]
    qp_mat = tl.load(qp_ptrs, mask=mg_valid[:, None], other=0.0)
    don_bt_req = don_bt_ptr + req * stride_don_bt

    m_d = tl.full((BLOCK_MG,), float("-inf"), dtype=tl.float32)
    l_d = tl.zeros((BLOCK_MG,), dtype=tl.float32)
    acc_d = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=tl.float32)

    for k_start in range(SINK_TOKENS, don_hi, BLOCK_N):
        keys = k_start + offs_n
        k_in = keys < don_hi
        k_tile = _load_kv_tile(
            don_k_ptr, don_bt_req, keys, k_in, kv_h,
            stride_dk_blk, stride_dk_tok, stride_dk_h,
            DON_PAGE_SIZE, HEAD_DIM, IS_FP8, dk_sc, Q_DTYPE,
        )
        v_tile = _load_kv_tile(
            don_v_ptr, don_bt_req, keys, k_in, kv_h,
            stride_dv_blk, stride_dv_tok, stride_dv_h,
            DON_PAGE_SIZE, HEAD_DIM, IS_FP8, dv_sc, Q_DTYPE,
        )
        s = tl.dot(qp_mat, tl.trans(k_tile)) * qk_scale
        vis = k_in[None, :] & (keys[None, :] <= (slot_pos[:, None] - LASTKV_CHUNK)) & mg_valid[:, None]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_d, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_d - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_d = l_d * alpha + tl.sum(p, axis=1)
        acc_d = acc_d * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
        m_d = m_new

    inv_ld = tl.where(l_d > 0.0, 1.0 / l_d, 0.0)
    o_don_out = (acc_d * inv_ld[:, None]).to(Q_DTYPE)
    lse_don_out = tl.where(l_d > 0.0, m_d * LN2 + tl.log(l_d), float("-inf"))
    tl.store(od_ptrs, o_don_out, mask=mg_valid[:, None])
    tl.store(old_ptrs, lse_don_out, mask=mg_valid)


@triton.jit
def _qwen3_5_lse_merge_2way_kernel(
    o1_ptr,
    lse1_ptr,
    o2_ptr,
    lse2_ptr,
    out_ptr,
    stride_o1_row,
    stride_o1_h,
    stride_l1_row,
    stride_l1_h,
    stride_o2_row,
    stride_o2_h,
    stride_l2_row,
    stride_l2_h,
    stride_out_row,
    stride_out_h,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)

    l1 = tl.load(lse1_ptr + row * stride_l1_row + h * stride_l1_h)
    l2 = tl.load(lse2_ptr + row * stride_l2_row + h * stride_l2_h)
    o1 = tl.load(o1_ptr + row * stride_o1_row + h * stride_o1_h + offs_d).to(tl.float32)

    if l2 == float("-inf"):
        tl.store(out_ptr + row * stride_out_row + h * stride_out_h + offs_d, o1)
        return

    o2 = tl.load(o2_ptr + row * stride_o2_row + h * stride_o2_h + offs_d).to(tl.float32)
    if l1 == float("-inf"):
        tl.store(out_ptr + row * stride_out_row + h * stride_out_h + offs_d, o2)
        return

    l_max = tl.maximum(l1, l2)
    e1 = tl.exp(l1 - l_max)
    e2 = tl.exp(l2 - l_max)
    inv = 1.0 / (e1 + e2)
    merged = (e1 * o1 + e2 * o2) * inv
    tl.store(out_ptr + row * stride_out_row + h * stride_out_h + offs_d, merged)


# =============================================================================
# Cross-Head (H_kv=4 -> 1024-dim) Paged 2-Zone sliding_1c Triton Kernels
# =============================================================================


@triton.jit
def _qwen3_5_xh_decode_2zone_splitk_kernel(
    q_ptr,
    qp_xh_ptr,
    own_k_ptr,
    own_v_ptr,
    don_k_ptr,
    don_v_ptr,
    own_bt_ptr,
    don_bt_ptr,
    seq_lens_ptr,
    part_o_own_ptr,
    part_m_own_ptr,
    part_l_own_ptr,
    part_o_don_ptr,
    part_m_don_ptr,
    part_l_don_ptr,
    own_k_scale_ptr,
    own_v_scale_ptr,
    don_k_scale_ptr,
    don_v_scale_ptr,
    sm_scale,
    stride_q_row,
    stride_q_h,
    stride_qp_row,
    stride_qp_h,
    stride_qp_dh,
    stride_ok_blk,
    stride_ok_tok,
    stride_ok_h,
    stride_ov_blk,
    stride_ov_tok,
    stride_ov_h,
    stride_dk_blk,
    stride_dk_tok,
    stride_dk_h,
    stride_dv_blk,
    stride_dv_tok,
    stride_dv_h,
    stride_own_bt,
    stride_don_bt,
    stride_poo_row,
    stride_poo_h,
    stride_poo_sp,
    stride_pod_row,
    stride_pod_h,
    stride_pod_sp,
    stride_pod_dh,
    stride_pm_row,
    stride_pm_h,
    stride_pm_sp,
    num_reqs,
    OWN_PAGE_SIZE: tl.constexpr,
    DON_PAGE_SIZE: tl.constexpr,
    LASTKV_CHUNK: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    kv_h = tl.program_id(1)
    sp = tl.program_id(2)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < GROUP_SIZE
    q_h_base = kv_h * GROUP_SIZE

    pm_off = row * stride_pm_row + (q_h_base + offs_m) * stride_pm_h + sp * stride_pm_sp
    poo_off = row * stride_poo_row + (q_h_base + offs_m)[:, None] * stride_poo_h + sp * stride_poo_sp + offs_d[None, :]
    pod_base = row * stride_pod_row + (q_h_base + offs_m)[:, None] * stride_pod_h + sp * stride_pod_sp + offs_d[None, :]

    if row >= num_reqs:
        m_neg = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        z_l = tl.zeros((BLOCK_M,), dtype=tl.float32)
        z_o = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        tl.store(part_m_own_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_own_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_own_ptr + poo_off, z_o, mask=m_mask[:, None])
        tl.store(part_m_don_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_don_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_don_ptr + pod_base + 0 * stride_pod_dh, z_o, mask=m_mask[:, None])
        tl.store(part_o_don_ptr + pod_base + 1 * stride_pod_dh, z_o, mask=m_mask[:, None])
        tl.store(part_o_don_ptr + pod_base + 2 * stride_pod_dh, z_o, mask=m_mask[:, None])
        tl.store(part_o_don_ptr + pod_base + 3 * stride_pod_dh, z_o, mask=m_mask[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
    slot_pos = seq_len - 1
    if slot_pos < 0:
        m_neg = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        z_l = tl.zeros((BLOCK_M,), dtype=tl.float32)
        z_o = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        tl.store(part_m_own_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_own_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_own_ptr + poo_off, z_o, mask=m_mask[:, None])
        tl.store(part_m_don_ptr + pm_off, m_neg, mask=m_mask)
        tl.store(part_l_don_ptr + pm_off, z_l, mask=m_mask)
        tl.store(part_o_don_ptr + pod_base + 0 * stride_pod_dh, z_o, mask=m_mask[:, None])
        tl.store(part_o_don_ptr + pod_base + 1 * stride_pod_dh, z_o, mask=m_mask[:, None])
        tl.store(part_o_don_ptr + pod_base + 2 * stride_pod_dh, z_o, mask=m_mask[:, None])
        tl.store(part_o_don_ptr + pod_base + 3 * stride_pod_dh, z_o, mask=m_mask[:, None])
        return

    q_ptrs = q_ptr + row * stride_q_row + (q_h_base + offs_m)[:, None] * stride_q_h + offs_d[None, :]
    q_mat = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    Q_DTYPE: tl.constexpr = q_mat.dtype

    ok_sc = tl.load(own_k_scale_ptr) if IS_FP8 else 1.0
    ov_sc = tl.load(own_v_scale_ptr) if IS_FP8 else 1.0
    dk_sc = tl.load(don_k_scale_ptr) if IS_FP8 else 1.0
    dv_sc = tl.load(don_v_scale_ptr) if IS_FP8 else 1.0

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * LOG2E
    offs_n = tl.arange(0, BLOCK_N)

    # ----- Zone 1 (Own KV: sink + local window) -----
    m_own = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_own = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_own = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    own_bt_req = own_bt_ptr + row * stride_own_bt
    loc_start = tl.maximum(0, slot_pos - LASTKV_CHUNK + 1)
    sink_end = tl.minimum(SINK_TOKENS, loc_start)

    n_sink_tiles = (sink_end + BLOCK_N - 1) // BLOCK_N
    loc_len = slot_pos + 1 - loc_start
    n_loc_tiles = (loc_len + BLOCK_N - 1) // BLOCK_N
    tot_own_tiles = n_sink_tiles + n_loc_tiles
    own_tiles_per_sp = (tot_own_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    o_t0 = sp * own_tiles_per_sp
    o_t1 = tl.minimum(tot_own_tiles, o_t0 + own_tiles_per_sp)

    for tile_idx in range(o_t0, o_t1):
        if tile_idx < n_sink_tiles:
            k_start = tile_idx * BLOCK_N
            k_hi = sink_end
        else:
            k_start = loc_start + (tile_idx - n_sink_tiles) * BLOCK_N
            k_hi = slot_pos + 1
        keys = k_start + offs_n
        k_valid = keys < k_hi
        k_tile = _load_kv_tile(
            own_k_ptr, own_bt_req, keys, k_valid, kv_h,
            stride_ok_blk, stride_ok_tok, stride_ok_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ok_sc, Q_DTYPE,
        )
        v_tile = _load_kv_tile(
            own_v_ptr, own_bt_req, keys, k_valid, kv_h,
            stride_ov_blk, stride_ov_tok, stride_ov_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ov_sc, Q_DTYPE,
        )
        s = tl.dot(q_mat, tl.trans(k_tile)) * qk_scale
        s = tl.where(k_valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_own, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_own == float("-inf"), 0.0, tl.exp2(m_own - m_safe))
        p = tl.where(k_valid[None, :], tl.exp2(s - m_safe[:, None]), 0.0)
        l_own = l_own * alpha + tl.sum(p, axis=1)
        acc_own = acc_own * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
        m_own = m_new

    tl.store(part_m_own_ptr + pm_off, m_own, mask=m_mask)
    tl.store(part_l_own_ptr + pm_off, l_own, mask=m_mask)
    tl.store(part_o_own_ptr + poo_off, acc_own, mask=m_mask[:, None])

    # ----- Zone 2 (Cross-Head 4-Head Donor KV: [SINK_TOKENS, slot_pos - LASTKV_CHUNK + 1)) -----
    m_don = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_don = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_d0 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    acc_d1 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    acc_d2 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    acc_d3 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    don_hi = slot_pos - LASTKV_CHUNK + 1
    if don_hi > SINK_TOKENS:
        qp_base = qp_xh_ptr + row * stride_qp_row + (q_h_base + offs_m)[:, None] * stride_qp_h + offs_d[None, :]
        qp0 = tl.load(qp_base + 0 * stride_qp_dh, mask=m_mask[:, None], other=0.0)
        qp1 = tl.load(qp_base + 1 * stride_qp_dh, mask=m_mask[:, None], other=0.0)
        qp2 = tl.load(qp_base + 2 * stride_qp_dh, mask=m_mask[:, None], other=0.0)
        qp3 = tl.load(qp_base + 3 * stride_qp_dh, mask=m_mask[:, None], other=0.0)

        don_bt_req = don_bt_ptr + row * stride_don_bt
        don_len = don_hi - SINK_TOKENS
        tot_don_tiles = (don_len + BLOCK_N - 1) // BLOCK_N
        don_tiles_per_sp = (tot_don_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        d_t0 = sp * don_tiles_per_sp
        d_t1 = tl.minimum(tot_don_tiles, d_t0 + don_tiles_per_sp)

        for tile_idx in range(d_t0, d_t1):
            keys = SINK_TOKENS + tile_idx * BLOCK_N + offs_n
            k_valid = keys < don_hi
            blk_idx = keys // DON_PAGE_SIZE
            blk_off = (keys % DON_PAGE_SIZE).to(tl.int64)
            phys_blk = tl.load(don_bt_req + blk_idx, mask=k_valid, other=0).to(tl.int64)
            dk_base = don_k_ptr + phys_blk[:, None] * stride_dk_blk + blk_off[:, None] * stride_dk_tok + offs_d[None, :]
            dv_base = don_v_ptr + phys_blk[:, None] * stride_dv_blk + blk_off[:, None] * stride_dv_tok + offs_d[None, :]

            k0 = tl.load(dk_base + 0 * stride_dk_h, mask=k_valid[:, None], other=0.0)
            k0 = (k0.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k0.to(Q_DTYPE)
            s = tl.dot(qp0, tl.trans(k0))
            k1 = tl.load(dk_base + 1 * stride_dk_h, mask=k_valid[:, None], other=0.0)
            k1 = (k1.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k1.to(Q_DTYPE)
            s += tl.dot(qp1, tl.trans(k1))
            k2 = tl.load(dk_base + 2 * stride_dk_h, mask=k_valid[:, None], other=0.0)
            k2 = (k2.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k2.to(Q_DTYPE)
            s += tl.dot(qp2, tl.trans(k2))
            k3 = tl.load(dk_base + 3 * stride_dk_h, mask=k_valid[:, None], other=0.0)
            k3 = (k3.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k3.to(Q_DTYPE)
            s += tl.dot(qp3, tl.trans(k3))

            s = tl.where(k_valid[None, :], s * qk_scale, float("-inf"))
            m_new = tl.maximum(m_don, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_don == float("-inf"), 0.0, tl.exp2(m_don - m_safe))
            p = tl.where(k_valid[None, :], tl.exp2(s - m_safe[:, None]), 0.0)
            l_don = l_don * alpha + tl.sum(p, axis=1)
            p_t = p.to(Q_DTYPE)

            v0 = tl.load(dv_base + 0 * stride_dv_h, mask=k_valid[:, None], other=0.0)
            v0 = (v0.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v0.to(Q_DTYPE)
            acc_d0 = acc_d0 * alpha[:, None] + tl.dot(p_t, v0)
            v1 = tl.load(dv_base + 1 * stride_dv_h, mask=k_valid[:, None], other=0.0)
            v1 = (v1.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v1.to(Q_DTYPE)
            acc_d1 = acc_d1 * alpha[:, None] + tl.dot(p_t, v1)
            v2 = tl.load(dv_base + 2 * stride_dv_h, mask=k_valid[:, None], other=0.0)
            v2 = (v2.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v2.to(Q_DTYPE)
            acc_d2 = acc_d2 * alpha[:, None] + tl.dot(p_t, v2)
            v3 = tl.load(dv_base + 3 * stride_dv_h, mask=k_valid[:, None], other=0.0)
            v3 = (v3.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v3.to(Q_DTYPE)
            acc_d3 = acc_d3 * alpha[:, None] + tl.dot(p_t, v3)
            m_don = m_new

    tl.store(part_m_don_ptr + pm_off, m_don, mask=m_mask)
    tl.store(part_l_don_ptr + pm_off, l_don, mask=m_mask)
    tl.store(part_o_don_ptr + pod_base + 0 * stride_pod_dh, acc_d0, mask=m_mask[:, None])
    tl.store(part_o_don_ptr + pod_base + 1 * stride_pod_dh, acc_d1, mask=m_mask[:, None])
    tl.store(part_o_don_ptr + pod_base + 2 * stride_pod_dh, acc_d2, mask=m_mask[:, None])
    tl.store(part_o_don_ptr + pod_base + 3 * stride_pod_dh, acc_d3, mask=m_mask[:, None])


@triton.jit
def _qwen3_5_xh_merge_splitk_kernel(
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    out_o_ptr,
    out_lse_ptr,
    stride_po_row,
    stride_po_h,
    stride_po_sp,
    stride_po_dh,
    stride_pm_row,
    stride_pm_h,
    stride_pm_sp,
    stride_oo_row,
    stride_oo_h,
    stride_oo_dh,
    stride_ol_row,
    stride_ol_h,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    LN2: tl.constexpr = 0.6931471805599453

    m_max = float("-inf")
    for sp in tl.static_range(NUM_SPLITS):
        m_sp = tl.load(part_m_ptr + row * stride_pm_row + h * stride_pm_h + sp * stride_pm_sp)
        m_max = tl.maximum(m_max, m_sp)

    oo_base = out_o_ptr + row * stride_oo_row + h * stride_oo_h + offs_d
    if m_max == float("-inf"):
        z = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        tl.store(oo_base + 0 * stride_oo_dh, z)
        tl.store(oo_base + 1 * stride_oo_dh, z)
        tl.store(oo_base + 2 * stride_oo_dh, z)
        tl.store(oo_base + 3 * stride_oo_dh, z)
        tl.store(out_lse_ptr + row * stride_ol_row + h * stride_ol_h, float("-inf"))
        return

    l_sum = 0.0
    o0 = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    o1 = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    o2 = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    o3 = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for sp in tl.static_range(NUM_SPLITS):
        pm_off = row * stride_pm_row + h * stride_pm_h + sp * stride_pm_sp
        m_sp = tl.load(part_m_ptr + pm_off)
        l_sp = tl.load(part_l_ptr + pm_off)
        w = tl.where(m_sp == float("-inf"), 0.0, tl.exp2(m_sp - m_max))
        l_sum += w * l_sp
        po_sp = part_o_ptr + row * stride_po_row + h * stride_po_h + sp * stride_po_sp + offs_d
        o0 += w * tl.load(po_sp + 0 * stride_po_dh)
        o1 += w * tl.load(po_sp + 1 * stride_po_dh)
        o2 += w * tl.load(po_sp + 2 * stride_po_dh)
        o3 += w * tl.load(po_sp + 3 * stride_po_dh)

    inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    lse_nat = tl.where(l_sum > 0.0, m_max * LN2 + tl.log(l_sum), float("-inf"))
    tl.store(oo_base + 0 * stride_oo_dh, o0 * inv_l)
    tl.store(oo_base + 1 * stride_oo_dh, o1 * inv_l)
    tl.store(oo_base + 2 * stride_oo_dh, o2 * inv_l)
    tl.store(oo_base + 3 * stride_oo_dh, o3 * inv_l)
    tl.store(out_lse_ptr + row * stride_ol_row + h * stride_ol_h, lse_nat)


@triton.jit
def _qwen3_5_xh_prefill_2zone_tileq_kernel(
    q_ptr,
    qp_xh_ptr,
    own_k_ptr,
    own_v_ptr,
    don_k_ptr,
    don_v_ptr,
    own_bt_ptr,
    don_bt_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    out_o_own_ptr,
    out_lse_own_ptr,
    out_o_don_ptr,
    out_lse_don_ptr,
    own_k_scale_ptr,
    own_v_scale_ptr,
    don_k_scale_ptr,
    don_v_scale_ptr,
    sm_scale,
    stride_q_row,
    stride_q_h,
    stride_qp_row,
    stride_qp_h,
    stride_qp_dh,
    stride_ok_blk,
    stride_ok_tok,
    stride_ok_h,
    stride_ov_blk,
    stride_ov_tok,
    stride_ov_h,
    stride_dk_blk,
    stride_dk_tok,
    stride_dk_h,
    stride_dv_blk,
    stride_dv_tok,
    stride_dv_h,
    stride_own_bt,
    stride_don_bt,
    stride_oo_row,
    stride_oo_h,
    stride_od_row,
    stride_od_h,
    stride_od_dh,
    stride_ol_row,
    stride_ol_h,
    OWN_PAGE_SIZE: tl.constexpr,
    DON_PAGE_SIZE: tl.constexpr,
    LASTKV_CHUNK: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TILE_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """Cross-head 4-head Tile-Q x G Paged Prefill Kernel (TILE_Q=4, G=4 -> BLOCK_MG=16)."""
    tile_q_id = tl.program_id(0)
    req = tl.program_id(1)
    kv_h = tl.program_id(2)

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int32)
    q_end = tl.load(query_start_loc_ptr + req + 1).to(tl.int32)
    q_len = q_end - q_start
    t_base = tile_q_id * TILE_Q
    if t_base >= q_len:
        return

    seq_len = tl.load(seq_lens_ptr + req).to(tl.int32)
    batch_start = seq_len - q_len

    BLOCK_MG: tl.constexpr = TILE_Q * GROUP_SIZE
    offs_mg = tl.arange(0, BLOCK_MG)
    t_rel = offs_mg // GROUP_SIZE
    g_idx = offs_mg % GROUP_SIZE
    t_in_req = t_base + t_rel
    mg_valid = t_in_req < q_len
    rows = q_start + tl.minimum(t_in_req, q_len - 1)
    heads = kv_h * GROUP_SIZE + g_idx
    slot_pos = batch_start + t_in_req

    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    qk_scale = sm_scale * LOG2E

    ok_sc = tl.load(own_k_scale_ptr) if IS_FP8 else 1.0
    ov_sc = tl.load(own_v_scale_ptr) if IS_FP8 else 1.0
    dk_sc = tl.load(don_k_scale_ptr) if IS_FP8 else 1.0
    dv_sc = tl.load(don_v_scale_ptr) if IS_FP8 else 1.0

    min_slot = batch_start + t_base
    max_slot = batch_start + tl.minimum(t_base + TILE_Q, q_len) - 1

    # ----- Pass 1: Zone 1 (Own KV: sink union local) -----
    q_ptrs = q_ptr + rows[:, None] * stride_q_row + heads[:, None] * stride_q_h + offs_d[None, :]
    q_mat = tl.load(q_ptrs, mask=mg_valid[:, None], other=0.0)
    Q_DTYPE: tl.constexpr = q_mat.dtype

    m_i = tl.full((BLOCK_MG,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_MG,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=tl.float32)

    own_bt_req = own_bt_ptr + req * stride_own_bt
    loc_lo = tl.maximum(0, min_slot - LASTKV_CHUNK + 1)
    sink_hi = tl.minimum(SINK_TOKENS, tl.maximum(0, max_slot - LASTKV_CHUNK + 1))
    sink_loop_hi = tl.minimum(sink_hi, loc_lo)

    for k_start in range(0, sink_loop_hi, BLOCK_N):
        keys = k_start + offs_n
        k_in = keys < sink_loop_hi
        k_tile = _load_kv_tile(
            own_k_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ok_blk, stride_ok_tok, stride_ok_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ok_sc, Q_DTYPE,
        )
        v_tile = _load_kv_tile(
            own_v_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ov_blk, stride_ov_tok, stride_ov_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ov_sc, Q_DTYPE,
        )
        s = tl.dot(q_mat, tl.trans(k_tile)) * qk_scale
        vis = k_in[None, :] & (keys[None, :] <= (slot_pos[:, None] - LASTKV_CHUNK)) & mg_valid[:, None]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_safe))
        p = tl.where(vis, tl.exp2(s - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
        m_i = m_new

    for k_start in range(loc_lo, max_slot + 1, BLOCK_N):
        keys = k_start + offs_n
        k_in = keys <= max_slot
        k_tile = _load_kv_tile(
            own_k_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ok_blk, stride_ok_tok, stride_ok_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ok_sc, Q_DTYPE,
        )
        v_tile = _load_kv_tile(
            own_v_ptr, own_bt_req, keys, k_in, kv_h,
            stride_ov_blk, stride_ov_tok, stride_ov_h,
            OWN_PAGE_SIZE, HEAD_DIM, IS_FP8, ov_sc, Q_DTYPE,
        )
        s = tl.dot(q_mat, tl.trans(k_tile)) * qk_scale
        in_win = keys[None, :] >= (slot_pos[:, None] - LASTKV_CHUNK + 1)
        in_sink = keys[None, :] < SINK_TOKENS
        vis = k_in[None, :] & (keys[None, :] <= slot_pos[:, None]) & (in_win | in_sink) & mg_valid[:, None]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_safe))
        p = tl.where(vis, tl.exp2(s - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(Q_DTYPE), v_tile)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_own_out = (acc * inv_l[:, None]).to(Q_DTYPE)
    lse_own_out = tl.where(l_i > 0.0, m_i * LN2 + tl.log(l_i), float("-inf"))

    oo_ptrs = out_o_own_ptr + rows[:, None] * stride_oo_row + heads[:, None] * stride_oo_h + offs_d[None, :]
    ol_ptrs = out_lse_own_ptr + rows * stride_ol_row + heads * stride_ol_h
    tl.store(oo_ptrs, o_own_out, mask=mg_valid[:, None])
    tl.store(ol_ptrs, lse_own_out, mask=mg_valid)

    # ----- Pass 2: Zone 2 (Cross-Head 4-Head Donor KV: [SINK_TOKENS, max_slot - LASTKV_CHUNK + 1)) -----
    don_hi = max_slot - LASTKV_CHUNK + 1
    od_base = out_o_don_ptr + rows[:, None] * stride_od_row + heads[:, None] * stride_od_h + offs_d[None, :]
    old_ptrs = out_lse_don_ptr + rows * stride_ol_row + heads * stride_ol_h

    if don_hi <= SINK_TOKENS:
        z = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=Q_DTYPE)
        tl.store(od_base + 0 * stride_od_dh, z, mask=mg_valid[:, None])
        tl.store(od_base + 1 * stride_od_dh, z, mask=mg_valid[:, None])
        tl.store(od_base + 2 * stride_od_dh, z, mask=mg_valid[:, None])
        tl.store(od_base + 3 * stride_od_dh, z, mask=mg_valid[:, None])
        tl.store(old_ptrs, tl.full((BLOCK_MG,), float("-inf"), dtype=tl.float32), mask=mg_valid)
        return

    qp_base = qp_xh_ptr + rows[:, None] * stride_qp_row + heads[:, None] * stride_qp_h + offs_d[None, :]
    qp0 = tl.load(qp_base + 0 * stride_qp_dh, mask=mg_valid[:, None], other=0.0)
    qp1 = tl.load(qp_base + 1 * stride_qp_dh, mask=mg_valid[:, None], other=0.0)
    qp2 = tl.load(qp_base + 2 * stride_qp_dh, mask=mg_valid[:, None], other=0.0)
    qp3 = tl.load(qp_base + 3 * stride_qp_dh, mask=mg_valid[:, None], other=0.0)
    don_bt_req = don_bt_ptr + req * stride_don_bt

    m_d = tl.full((BLOCK_MG,), float("-inf"), dtype=tl.float32)
    l_d = tl.zeros((BLOCK_MG,), dtype=tl.float32)
    acc_d0 = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=tl.float32)
    acc_d1 = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=tl.float32)
    acc_d2 = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=tl.float32)
    acc_d3 = tl.zeros((BLOCK_MG, HEAD_DIM), dtype=tl.float32)

    for k_start in range(SINK_TOKENS, don_hi, BLOCK_N):
        keys = k_start + offs_n
        k_in = keys < don_hi
        blk_idx = keys // DON_PAGE_SIZE
        blk_off = (keys % DON_PAGE_SIZE).to(tl.int64)
        phys_blk = tl.load(don_bt_req + blk_idx, mask=k_in, other=0).to(tl.int64)
        dk_base = don_k_ptr + phys_blk[:, None] * stride_dk_blk + blk_off[:, None] * stride_dk_tok + offs_d[None, :]
        dv_base = don_v_ptr + phys_blk[:, None] * stride_dv_blk + blk_off[:, None] * stride_dv_tok + offs_d[None, :]

        k0 = tl.load(dk_base + 0 * stride_dk_h, mask=k_in[:, None], other=0.0)
        k0 = (k0.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k0.to(Q_DTYPE)
        s = tl.dot(qp0, tl.trans(k0))
        k1 = tl.load(dk_base + 1 * stride_dk_h, mask=k_in[:, None], other=0.0)
        k1 = (k1.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k1.to(Q_DTYPE)
        s += tl.dot(qp1, tl.trans(k1))
        k2 = tl.load(dk_base + 2 * stride_dk_h, mask=k_in[:, None], other=0.0)
        k2 = (k2.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k2.to(Q_DTYPE)
        s += tl.dot(qp2, tl.trans(k2))
        k3 = tl.load(dk_base + 3 * stride_dk_h, mask=k_in[:, None], other=0.0)
        k3 = (k3.to(tl.float32) * dk_sc).to(Q_DTYPE) if IS_FP8 else k3.to(Q_DTYPE)
        s += tl.dot(qp3, tl.trans(k3))

        vis = k_in[None, :] & (keys[None, :] <= (slot_pos[:, None] - LASTKV_CHUNK)) & mg_valid[:, None]
        s = tl.where(vis, s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_d, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_d == float("-inf"), 0.0, tl.exp2(m_d - m_safe))
        p = tl.where(vis, tl.exp2(s - m_safe[:, None]), 0.0)
        l_d = l_d * alpha + tl.sum(p, axis=1)
        p_t = p.to(Q_DTYPE)

        v0 = tl.load(dv_base + 0 * stride_dv_h, mask=k_in[:, None], other=0.0)
        v0 = (v0.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v0.to(Q_DTYPE)
        acc_d0 = acc_d0 * alpha[:, None] + tl.dot(p_t, v0)
        v1 = tl.load(dv_base + 1 * stride_dv_h, mask=k_in[:, None], other=0.0)
        v1 = (v1.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v1.to(Q_DTYPE)
        acc_d1 = acc_d1 * alpha[:, None] + tl.dot(p_t, v1)
        v2 = tl.load(dv_base + 2 * stride_dv_h, mask=k_in[:, None], other=0.0)
        v2 = (v2.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v2.to(Q_DTYPE)
        acc_d2 = acc_d2 * alpha[:, None] + tl.dot(p_t, v2)
        v3 = tl.load(dv_base + 3 * stride_dv_h, mask=k_in[:, None], other=0.0)
        v3 = (v3.to(tl.float32) * dv_sc).to(Q_DTYPE) if IS_FP8 else v3.to(Q_DTYPE)
        acc_d3 = acc_d3 * alpha[:, None] + tl.dot(p_t, v3)
        m_d = m_new

    inv_ld = tl.where(l_d > 0.0, 1.0 / l_d, 0.0)
    lse_don_out = tl.where(l_d > 0.0, m_d * LN2 + tl.log(l_d), float("-inf"))
    tl.store(od_base + 0 * stride_od_dh, (acc_d0 * inv_ld[:, None]).to(Q_DTYPE), mask=mg_valid[:, None])
    tl.store(od_base + 1 * stride_od_dh, (acc_d1 * inv_ld[:, None]).to(Q_DTYPE), mask=mg_valid[:, None])
    tl.store(od_base + 2 * stride_od_dh, (acc_d2 * inv_ld[:, None]).to(Q_DTYPE), mask=mg_valid[:, None])
    tl.store(od_base + 3 * stride_od_dh, (acc_d3 * inv_ld[:, None]).to(Q_DTYPE), mask=mg_valid[:, None])
    tl.store(old_ptrs, lse_don_out, mask=mg_valid)


def _split_kv_cache(kv_cache: torch.Tensor, head_dim: int, kv_cache_dtype: str) -> tuple[torch.Tensor, torch.Tensor, bool]:
    # [num_blocks, num_kv_heads, block_size, 2*head_dim] -> [num_blocks, block_size, num_kv_heads, head_dim]
    k_cache, v_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    is_fp8 = kv_cache_dtype in ("fp8", "fp8_e4m3") or k_cache.dtype == torch.uint8 or k_cache.dtype == torch.float8_e4m3fn
    if is_fp8 and k_cache.dtype == torch.uint8:
        k_cache = k_cache.view(torch.float8_e4m3fn)
        v_cache = v_cache.view(torch.float8_e4m3fn)
    return k_cache, v_cache, is_fp8


def qwen3_5_lastkv_unified_attention(
    attn_layer: Any,
    query: torch.Tensor,
    key: Optional[torch.Tensor],
    value: Optional[torch.Tensor],
    output: torch.Tensor,
    own_kv_cache: torch.Tensor,
    own_attn_metadata: Any,
    own_slot_mapping: Optional[torch.Tensor],
    get_attention_context_fn: Any,
) -> bool:
    """Run LastKV 2-zone paged attention for a Qwen3.5 consumer layer.

    Returns ``True`` if handled, or ``False`` to fall through to native FlashAttention
    (e.g., dummy profile run or R04 short-context bypass when ``max_seq_len <= chunk_size``).
    """
    ctx: Optional[LastKVQwen3_5ConsumerContext] = getattr(attn_layer, "_lastkv_consumer_ctx", None)
    if ctx is None or own_attn_metadata is None or own_kv_cache.numel() == 0:
        return False

    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    # R04 zero-overhead short-context bypass (ONLY outside CUDA graph capture!)
    if (not capturing) and int(getattr(own_attn_metadata, "max_seq_len", 0) or 0) <= ctx.chunk_size:
        return False

    # Ensure own KV cache has received current (k, v) if backend bundles update inside forward()
    if (
        getattr(attn_layer.attn_backend, "forward_includes_kv_cache_update", False)
        and key is not None
        and value is not None
        and own_slot_mapping is not None
    ):
        attn_layer.impl.do_kv_cache_update(attn_layer, key, value, own_kv_cache, own_slot_mapping)

    assert ctx.donor_layer_name is not None, f"Missing donor_layer_name for consumer layer {ctx.layer_idx}"
    don_meta, don_layer, don_kv_cache, _ = get_attention_context_fn(ctx.donor_layer_name)
    if don_meta is None or don_kv_cache.numel() == 0:
        return False

    # Lazily ensure adapter weights are on device (handles dummy/test paths cleanly)
    ctx.to_device(query.device, query.dtype)

    num_actual = int(own_attn_metadata.num_actual_tokens)
    if num_actual <= 0:
        return True

    q_act = query[:num_actual].contiguous()  # [N, H_q, D]
    out_act = output[:num_actual]            # [N, H_q, D]

    own_k, own_v, is_fp8 = _split_kv_cache(own_kv_cache, ctx.head_dim, attn_layer.kv_cache_dtype)
    don_k, don_v, _ = _split_kv_cache(don_kv_cache, ctx.head_dim, don_layer.kv_cache_dtype)
    own_page = int(own_k.shape[1])
    don_page = int(don_k.shape[1])

    seq_lens = own_attn_metadata.seq_lens
    own_bt = own_attn_metadata.block_table
    don_bt = don_meta.block_table
    num_reqs = int(seq_lens.shape[0])
    max_q_len = int(own_attn_metadata.max_query_len)

    H_q = ctx.num_heads
    H_kv = ctx.num_kv_heads
    G = ctx.num_groups
    D = ctx.head_dim

    o_own = torch.empty((num_actual, H_q, D), dtype=q_act.dtype, device=q_act.device)
    lse_own = torch.empty((num_actual, H_q), dtype=torch.float32, device=q_act.device)
    lse_don = torch.empty((num_actual, H_q), dtype=torch.float32, device=q_act.device)

    if ctx.use_cross_head:
        assert H_kv == 4, f"Cross-head Triton kernel expects H_kv==4 (TP=1), got {H_kv}"
        qp_xh = ctx.project_query_xh(q_act)  # [N, H_q, 4, D]
        o_don_xh = torch.empty((num_actual, H_q, H_kv, D), dtype=q_act.dtype, device=q_act.device)

        if max_q_len == 1:
            NUM_SPLITS = 8
            BLOCK_M = max(16, triton.next_power_of_2(G))
            BLOCK_N = 32
            part_o_own = torch.empty((num_actual, H_q, NUM_SPLITS, D), dtype=torch.float32, device=q_act.device)
            part_m_own = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)
            part_l_own = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)
            part_o_don = torch.empty((num_actual, H_q, NUM_SPLITS, H_kv, D), dtype=torch.float32, device=q_act.device)
            part_m_don = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)
            part_l_don = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)

            _qwen3_5_xh_decode_2zone_splitk_kernel[(num_actual, H_kv, NUM_SPLITS)](
                q_act, qp_xh,
                own_k, own_v, don_k, don_v,
                own_bt, don_bt, seq_lens,
                part_o_own, part_m_own, part_l_own,
                part_o_don, part_m_don, part_l_don,
                attn_layer._k_scale, attn_layer._v_scale,
                don_layer._k_scale, don_layer._v_scale,
                ctx.scaling,
                q_act.stride(0), q_act.stride(1),
                qp_xh.stride(0), qp_xh.stride(1), qp_xh.stride(2),
                own_k.stride(0), own_k.stride(1), own_k.stride(2),
                own_v.stride(0), own_v.stride(1), own_v.stride(2),
                don_k.stride(0), don_k.stride(1), don_k.stride(2),
                don_v.stride(0), don_v.stride(1), don_v.stride(2),
                own_bt.stride(0), don_bt.stride(0),
                part_o_own.stride(0), part_o_own.stride(1), part_o_own.stride(2),
                part_o_don.stride(0), part_o_don.stride(1), part_o_don.stride(2), part_o_don.stride(3),
                part_m_own.stride(0), part_m_own.stride(1), part_m_own.stride(2),
                num_reqs,
                OWN_PAGE_SIZE=own_page,
                DON_PAGE_SIZE=don_page,
                LASTKV_CHUNK=ctx.chunk_size,
                SINK_TOKENS=ctx.sink_tokens,
                GROUP_SIZE=G,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                HEAD_DIM=D,
                NUM_SPLITS=NUM_SPLITS,
                IS_FP8=is_fp8,
                num_warps=8,
                num_stages=2,
            )
            _qwen3_5_merge_splitk_kernel[(num_actual, H_q)](
                part_o_own, part_m_own, part_l_own, o_own, lse_own,
                part_o_own.stride(0), part_o_own.stride(1), part_o_own.stride(2),
                part_m_own.stride(0), part_m_own.stride(1), part_m_own.stride(2),
                o_own.stride(0), o_own.stride(1),
                lse_own.stride(0), lse_own.stride(1),
                NUM_SPLITS=NUM_SPLITS, HEAD_DIM=D, num_warps=2,
            )
            _qwen3_5_xh_merge_splitk_kernel[(num_actual, H_q)](
                part_o_don, part_m_don, part_l_don, o_don_xh, lse_don,
                part_o_don.stride(0), part_o_don.stride(1), part_o_don.stride(2), part_o_don.stride(3),
                part_m_don.stride(0), part_m_don.stride(1), part_m_don.stride(2),
                o_don_xh.stride(0), o_don_xh.stride(1), o_don_xh.stride(2),
                lse_don.stride(0), lse_don.stride(1),
                NUM_SPLITS=NUM_SPLITS, HEAD_DIM=D, num_warps=4,
            )
        else:
            TILE_Q = max(1, 16 // G)
            BLOCK_N = 32
            q_start_loc = own_attn_metadata.query_start_loc
            grid = (triton.cdiv(max_q_len, TILE_Q), num_reqs, H_kv)
            _qwen3_5_xh_prefill_2zone_tileq_kernel[grid](
                q_act, qp_xh,
                own_k, own_v, don_k, don_v,
                own_bt, don_bt,
                q_start_loc, seq_lens,
                o_own, lse_own, o_don_xh, lse_don,
                attn_layer._k_scale, attn_layer._v_scale,
                don_layer._k_scale, don_layer._v_scale,
                ctx.scaling,
                q_act.stride(0), q_act.stride(1),
                qp_xh.stride(0), qp_xh.stride(1), qp_xh.stride(2),
                own_k.stride(0), own_k.stride(1), own_k.stride(2),
                own_v.stride(0), own_v.stride(1), own_v.stride(2),
                don_k.stride(0), don_k.stride(1), don_k.stride(2),
                don_v.stride(0), don_v.stride(1), don_v.stride(2),
                own_bt.stride(0), don_bt.stride(0),
                o_own.stride(0), o_own.stride(1),
                o_don_xh.stride(0), o_don_xh.stride(1), o_don_xh.stride(2),
                lse_own.stride(0), lse_own.stride(1),
                OWN_PAGE_SIZE=own_page,
                DON_PAGE_SIZE=don_page,
                LASTKV_CHUNK=ctx.chunk_size,
                SINK_TOKENS=ctx.sink_tokens,
                GROUP_SIZE=G,
                TILE_Q=TILE_Q,
                BLOCK_N=BLOCK_N,
                HEAD_DIM=D,
                IS_FP8=is_fp8,
                num_warps=8,
                num_stages=2,
            )

        o_don_proj = ctx.project_donor_output_xh(o_don_xh, q_act)
        _qwen3_5_lse_merge_2way_kernel[(num_actual, H_q)](
            o_own, lse_own, o_don_proj, lse_don, out_act,
            o_own.stride(0), o_own.stride(1),
            lse_own.stride(0), lse_own.stride(1),
            o_don_proj.stride(0), o_don_proj.stride(1),
            lse_don.stride(0), lse_don.stride(1),
            out_act.stride(0), out_act.stride(1),
            HEAD_DIM=D,
            num_warps=2,
        )
        return True

    qp_act = ctx.project_query(q_act)        # [N, H_q, D]
    o_don = torch.empty((num_actual, H_q, D), dtype=q_act.dtype, device=q_act.device)

    if max_q_len == 1:
        # Uniform decode path (CUDA-Graph capture + replay safe, Split-K for peak HBM3e BW!)
        NUM_SPLITS = 8
        BLOCK_M = max(16, triton.next_power_of_2(G))
        BLOCK_N = 64
        part_o_own = torch.empty((num_actual, H_q, NUM_SPLITS, D), dtype=torch.float32, device=q_act.device)
        part_m_own = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)
        part_l_own = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)
        part_o_don = torch.empty((num_actual, H_q, NUM_SPLITS, D), dtype=torch.float32, device=q_act.device)
        part_m_don = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)
        part_l_don = torch.empty((num_actual, H_q, NUM_SPLITS), dtype=torch.float32, device=q_act.device)

        _qwen3_5_decode_2zone_splitk_kernel[(num_actual, H_kv, NUM_SPLITS)](
            q_act, qp_act,
            own_k, own_v, don_k, don_v,
            own_bt, don_bt, seq_lens,
            part_o_own, part_m_own, part_l_own,
            part_o_don, part_m_don, part_l_don,
            attn_layer._k_scale, attn_layer._v_scale,
            don_layer._k_scale, don_layer._v_scale,
            ctx.scaling,
            q_act.stride(0), q_act.stride(1),
            qp_act.stride(0), qp_act.stride(1),
            own_k.stride(0), own_k.stride(1), own_k.stride(2),
            own_v.stride(0), own_v.stride(1), own_v.stride(2),
            don_k.stride(0), don_k.stride(1), don_k.stride(2),
            don_v.stride(0), don_v.stride(1), don_v.stride(2),
            own_bt.stride(0), don_bt.stride(0),
            part_o_own.stride(0), part_o_own.stride(1), part_o_own.stride(2),
            part_m_own.stride(0), part_m_own.stride(1), part_m_own.stride(2),
            num_reqs,
            OWN_PAGE_SIZE=own_page,
            DON_PAGE_SIZE=don_page,
            LASTKV_CHUNK=ctx.chunk_size,
            SINK_TOKENS=ctx.sink_tokens,
            GROUP_SIZE=G,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            HEAD_DIM=D,
            NUM_SPLITS=NUM_SPLITS,
            IS_FP8=is_fp8,
            num_warps=4,
            num_stages=2,
        )
        _qwen3_5_merge_splitk_kernel[(num_actual, H_q)](
            part_o_own, part_m_own, part_l_own, o_own, lse_own,
            part_o_own.stride(0), part_o_own.stride(1), part_o_own.stride(2),
            part_m_own.stride(0), part_m_own.stride(1), part_m_own.stride(2),
            o_own.stride(0), o_own.stride(1),
            lse_own.stride(0), lse_own.stride(1),
            NUM_SPLITS=NUM_SPLITS, HEAD_DIM=D, num_warps=2,
        )
        _qwen3_5_merge_splitk_kernel[(num_actual, H_q)](
            part_o_don, part_m_don, part_l_don, o_don, lse_don,
            part_o_don.stride(0), part_o_don.stride(1), part_o_don.stride(2),
            part_m_don.stride(0), part_m_don.stride(1), part_m_don.stride(2),
            o_don.stride(0), o_don.stride(1),
            lse_don.stride(0), lse_don.stride(1),
            NUM_SPLITS=NUM_SPLITS, HEAD_DIM=D, num_warps=2,
        )
    else:
        # Prefill / mixed extend path: Tile-Q x G Tensor-Core paged kernel
        TILE_Q = 16 if (16 * G <= 64) else max(4, 64 // G)
        BLOCK_N = 64
        q_start_loc = own_attn_metadata.query_start_loc
        grid = (triton.cdiv(max_q_len, TILE_Q), num_reqs, H_kv)
        _qwen3_5_prefill_2zone_tileq_kernel[grid](
            q_act, qp_act,
            own_k, own_v, don_k, don_v,
            own_bt, don_bt,
            q_start_loc, seq_lens,
            o_own, lse_own, o_don, lse_don,
            attn_layer._k_scale, attn_layer._v_scale,
            don_layer._k_scale, don_layer._v_scale,
            ctx.scaling,
            q_act.stride(0), q_act.stride(1),
            qp_act.stride(0), qp_act.stride(1),
            own_k.stride(0), own_k.stride(1), own_k.stride(2),
            own_v.stride(0), own_v.stride(1), own_v.stride(2),
            don_k.stride(0), don_k.stride(1), don_k.stride(2),
            don_v.stride(0), don_v.stride(1), don_v.stride(2),
            own_bt.stride(0), don_bt.stride(0),
            o_own.stride(0), o_own.stride(1),
            lse_own.stride(0), lse_own.stride(1),
            OWN_PAGE_SIZE=own_page,
            DON_PAGE_SIZE=don_page,
            LASTKV_CHUNK=ctx.chunk_size,
            SINK_TOKENS=ctx.sink_tokens,
            GROUP_SIZE=G,
            TILE_Q=TILE_Q,
            BLOCK_N=BLOCK_N,
            HEAD_DIM=D,
            IS_FP8=is_fp8,
            num_warps=4,
            num_stages=2,
        )

    # Apply donor value projection + SwiGLU DynO adapter, then exact FP32 2-way LSE merge
    o_don_proj = ctx.project_donor_output(o_don, q_act)
    _qwen3_5_lse_merge_2way_kernel[(num_actual, H_q)](
        o_own, lse_own, o_don_proj, lse_don, out_act,
        o_own.stride(0), o_own.stride(1),
        lse_own.stride(0), lse_own.stride(1),
        o_don_proj.stride(0), o_don_proj.stride(1),
        lse_don.stride(0), lse_don.stride(1),
        out_act.stride(0), out_act.stride(1),
        HEAD_DIM=D,
        num_warps=2,
    )
    return True
