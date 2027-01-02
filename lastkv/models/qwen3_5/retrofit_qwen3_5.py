"""Qwen3.5 Hybrid GatedDeltaNet + Full-Attention ``N -> 1L`` LastKV Retrofit.

Supports both ``Qwen3_5ForConditionalGeneration`` (e.g., ``Qwen/Qwen3.5-4B``, 24 GDN + 8 Full
layers -> 1 Full-KV donor ``[L23]``, ``-87.5%`` / ``8.0x`` global KV reduction) and
``Qwen3_5ForCausalLM``:
  - **RoPE-Equivariant ``PartialRoPEDualSubspaceAdapter``**: preserves exact relative-position
    extrapolation on the 25% partial-RoPE dimensions (``64`` RoPE + ``192`` NoPE on ``head_dim=256``),
    with per-KV-head complex rotation scalars ``(mk_rope_a, mk_rope_b)``, NoPE subspace ``mk_nope``,
    value subspace ``mv``, and optional bounded gated SwiGLU low-rank residuals (``dyn_rank=64``).
    Initialized to an **exact identity map** at step 0.
  - **Differentiable Chunk-Streaming GDN + Split-DAG**: layers ``0 .. max_donor`` carry exact
    3-token ``conv1d`` halos and GDN recurrent states across chunks with full autograd (accelerated
    by ``fla.ops.gated_delta_rule`` on CUDA, exact PyTorch fallback on CPU); trailing layers
    ``max_donor + 1 .. L - 1`` run 1-shot Layer-Major with zero chunk loop.
  - **Zero-Overhead Short-Context Bypass (R04)**: when ``S <= chunk_size`` (and no pinned spans
    override), bypasses chunk streaming and LSE merges completely into native 1-shot Flash/SDPA.
  - **Pinned Full-KV Tool Spans (R01)**: keeps arbitrary ``[(start, end), ...]`` token spans
    (e.g., dynamically injected mid-turn tool schemas) in every consumer layer's own KV cache with
    disjoint 3-zone LSE merge (zero double-counting).
  - **Zero-Extra-VRAM Same-Weight Teacher (``force_full_kv=True``)**: runs the exact same weights
    in Full-KV mode for Deep-Chunk Top-K KL distillation and OPD-RL.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from lastkv.cache.static_cache import StaticLastKVCache
from lastkv.models.hf_retrofit.pinned_spans import (
    SpansInput,
    normalize_batch_pinned_spans,
    pinned_spans_to_mask,
)
from lastkv.ops.lse_merge import merge_lse_2way
from lastkv.ops.multi_zone_attn import sdpa_with_lse
from lastkv.ops.sliding_1c_kernels import (
    _aten_bottom_right_causal_with_lse_bshd,
    _cuda_has_sm80,
    _flex_attn_with_lse_bshd,
    _sdpa_single_with_lse_bshd,
    chunked_linear_ce_and_logprobs,
    dispatch_single_zone_causal_attn,
    merge_lse_2way_tiled_diff,
)
from lastkv.ops.xh_flash_attn import xh4_causal_attn_with_lse

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_chunk_gdn,
        fused_recurrent_gated_delta_rule as _fla_recurrent_gdn,
    )

    _FLA_AVAILABLE = True
except Exception:
    _fla_chunk_gdn = None
    _fla_recurrent_gdn = None
    _FLA_AVAILABLE = False

_TRITON_CHUNK_GDN = None
if not _FLA_AVAILABLE:
    try:
        from qwen4.qwen4_kernels import triton_chunk_gated_delta_rule as _TRITON_CHUNK_GDN
    except Exception:
        _TRITON_CHUNK_GDN = None


@dataclass
class LastKVQwen3_5Config:
    """Configuration for ``N -> 1L`` LastKV retrofit on Qwen3.5 Hybrid GDN + Full-Attention models."""

    donor_layers: Tuple[int, ...] = (23,)
    chunk_size: int = 2048
    sink_tokens: int = 256
    prev_chunk_mode: str = "sliding_1c"
    use_dual_subspace: bool = True
    use_cross_head: bool = False
    dyn_rank: int = 64
    gated_dyn: bool = True
    ce_chunk_tokens: int = 2048
    gradient_checkpointing: bool = False
    use_fla_gdn: bool = True
    detach_donor_kv: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be non-negative, got {self.sink_tokens}")
        if self.prev_chunk_mode != "sliding_1c":
            raise ValueError(f"Qwen3.5 LastKV supports prev_chunk_mode='sliding_1c', got {self.prev_chunk_mode!r}")
        self.donor_layers = tuple(sorted(set(int(i) for i in self.donor_layers)))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _apply_partial_rope_bhsd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [B, S, rotary_dim] -> [B, 1, S, rotary_dim]
    c = cos.unsqueeze(1).to(q.dtype)
    s = sin.unsqueeze(1).to(q.dtype)
    rot_dim = c.shape[-1]
    if rot_dim == q.shape[-1]:
        return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    q_out = torch.cat([(q_rot * c) + (_rotate_half(q_rot) * s), q_pass], dim=-1)
    k_out = torch.cat([(k_rot * c) + (_rotate_half(k_rot) * s), k_pass], dim=-1)
    return q_out, k_out


def _l2norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _torch_chunk_gdn_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact pure-PyTorch chunked Gated Delta Rule fallback (CPU / unit tests)."""
    orig_dtype = query.dtype
    q = _l2norm_last(query).transpose(1, 2).float()  # [B, H, T, K]
    k = _l2norm_last(key).transpose(1, 2).float()
    v = value.transpose(1, 2).float()  # [B, H, T, V]
    beta_t = beta.transpose(1, 2).float()
    g_t = g.transpose(1, 2).float()

    B, H, T, K_dim = k.shape
    V_dim = v.shape[-1]
    scale = 1.0 / math.sqrt(K_dim)
    q = q * scale

    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta_t = F.pad(beta_t, (0, pad))
        g_t = F.pad(g_t, (0, pad))
    T_pad = q.shape[2]
    n_chunks = T_pad // chunk_size

    v_beta = v * beta_t.unsqueeze(-1)
    k_beta = k * beta_t.unsqueeze(-1)
    q_c = q.reshape(B, H, n_chunks, chunk_size, K_dim)
    k_c = k.reshape(B, H, n_chunks, chunk_size, K_dim)
    v_c = v_beta.reshape(B, H, n_chunks, chunk_size, V_dim)
    kb_c = k_beta.reshape(B, H, n_chunks, chunk_size, K_dim)
    g_c = g_t.reshape(B, H, n_chunks, chunk_size).cumsum(dim=-1)

    decay_mask = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).tril().exp().tril()
    strict_upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    attn = -((kb_c @ k_c.transpose(-1, -2)) * decay_mask).masked_fill(strict_upper, 0.0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(dim=-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value_u = attn @ v_c
    k_cumdecay = attn @ (kb_c * g_c.exp().unsqueeze(-1))

    state = (
        torch.zeros(B, H, K_dim, V_dim, dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float()
    )
    upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    out_chunks = []
    for i in range(n_chunks):
        qi, ki, vi = q_c[:, :, i], k_c[:, :, i], value_u[:, :, i]
        gi = g_c[:, :, i]
        att_i = (qi @ ki.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill(upper, 0.0)
        v_prime = k_cumdecay[:, :, i] @ state
        v_new = vi - v_prime
        o_inter = (qi * gi.exp().unsqueeze(-1)) @ state
        out_chunks.append(o_inter + att_i @ v_new)
        g_last = gi[:, :, -1]
        state = state * g_last.exp().unsqueeze(-1).unsqueeze(-1)
        state = state + (ki * (g_last.unsqueeze(-1) - gi).exp().unsqueeze(-1)).transpose(-1, -2) @ v_new

    out = torch.cat(out_chunks, dim=2)[:, :, :T, :].transpose(1, 2).to(orig_dtype).contiguous()
    return out, (state if output_final_state else None)


def _torch_recurrent_gdn_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-token Gated Delta Rule recurrent decode step."""
    orig_dtype = query.dtype
    q = _l2norm_last(query)[:, 0].float() * (1.0 / math.sqrt(query.shape[-1]))  # [B, H, K]
    k = _l2norm_last(key)[:, 0].float()
    v = value[:, 0].float()  # [B, H, V]
    b = beta[:, 0].float().unsqueeze(-1)  # [B, H, 1]
    decay = g[:, 0].float().exp().unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]

    B, H, K_dim = k.shape
    V_dim = v.shape[-1]
    state = (
        torch.zeros(B, H, K_dim, V_dim, dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float()
    )
    state = state * decay
    kv_mem = (state * k.unsqueeze(-1)).sum(dim=-2)  # [B, H, V]
    delta = (v - kv_mem) * b
    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).to(orig_dtype)
    return out, state


class PartialRoPEDualSubspaceAdapter(nn.Module):
    """RoPE-equivariant per-KV-head DualSubspace adapter for partial-RoPE GQA models (Qwen3.5 / Qwen4).

    Guarantees exact relative-position length extrapolation (e.g. 16K training -> 128K-262K eval) by:
      - Restricting the ``rotary_dim`` coordinates (``[0 : rotary_dim]``) to 2x2 rotation-commuting
        complex scalars ``(mk_rope_a, mk_rope_b)`` per KV head & frequency pair,
      - Applying a full per-KV-head linear map ``mk_nope`` + optional bounded gated SwiGLU ``dynq``
        on the unrotated ``[rotary_dim : head_dim]`` NoPE subspace,
      - Applying a full per-KV-head linear map ``mv`` + optional bounded gated SwiGLU ``dyno``
        on donor value outputs ``O_donor`` before LSE merge.

    At initialization: ``mk_rope_a = 1``, ``mk_rope_b = 0``, ``mk_nope = I``, ``mv = I``,
    ``dynq_w2 = 0``, ``dyno_w2 = 0`` -> **exact identity transformation** at step 0!
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_q_heads: int,
        head_dim: int,
        rotary_dim: int,
        *,
        dyn_rank: int = 64,
        gated_dyn: bool = True,
    ) -> None:
        super().__init__()
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        if rotary_dim % 2 != 0 or rotary_dim < 0 or rotary_dim > head_dim:
            raise ValueError(f"Invalid rotary_dim={rotary_dim} for head_dim={head_dim}")

        self.num_kv_heads = int(num_kv_heads)
        self.num_q_heads = int(num_q_heads)
        self.num_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.half_r = self.rotary_dim // 2
        self.nope_dim = self.head_dim - self.rotary_dim
        self.dyn_rank = int(dyn_rank)
        self.gated_dyn = bool(gated_dyn)

        if self.half_r > 0:
            self.mk_rope_a = nn.Parameter(torch.ones(self.num_kv_heads, self.half_r))
            self.mk_rope_b = nn.Parameter(torch.zeros(self.num_kv_heads, self.half_r))
        else:
            self.register_parameter("mk_rope_a", None)
            self.register_parameter("mk_rope_b", None)

        if self.nope_dim > 0:
            eye_n = torch.eye(self.nope_dim).unsqueeze(0).expand(self.num_kv_heads, -1, -1).clone()
            self.mk_nope = nn.Parameter(eye_n)
        else:
            self.register_parameter("mk_nope", None)

        eye_v = torch.eye(self.head_dim).unsqueeze(0).expand(self.num_kv_heads, -1, -1).clone()
        self.mv = nn.Parameter(eye_v)

        if self.dyn_rank > 0 and self.gated_dyn:
            scale = 0.02
            if self.nope_dim > 0:
                self.dynq_w1 = nn.Parameter(torch.randn(self.num_q_heads, self.nope_dim, self.dyn_rank) * scale)
                self.dynq_w3 = nn.Parameter(torch.randn(self.num_q_heads, self.nope_dim, self.dyn_rank) * scale)
                self.dynq_w2 = nn.Parameter(torch.zeros(self.num_q_heads, self.dyn_rank, self.nope_dim))
            else:
                self.register_parameter("dynq_w1", None)
                self.register_parameter("dynq_w3", None)
                self.register_parameter("dynq_w2", None)
            self.dyno_w1 = nn.Parameter(torch.randn(self.num_q_heads, self.head_dim, self.dyn_rank) * scale)
            q_in_d = self.nope_dim if self.nope_dim > 0 else self.head_dim
            self.dyno_wq = nn.Parameter(torch.randn(self.num_q_heads, q_in_d, self.dyn_rank) * scale)
            self.dyno_w2 = nn.Parameter(torch.zeros(self.num_q_heads, self.dyn_rank, self.head_dim))
        else:
            for nm in ("dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
                self.register_parameter(nm, None)

    @staticmethod
    def _rms_norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)

    def project_query(self, q_bhsd: torch.Tensor) -> torch.Tensor:
        """Transform ``q`` of shape ``[B, H_q, Sq, D]`` into RoPE-equivariant ``Q_past``."""
        B, H_q, Sq, D = q_bhsd.shape
        dtype = q_bhsd.dtype
        parts: List[torch.Tensor] = []

        if self.half_r > 0:
            q0 = q_bhsd[..., : self.half_r].float()
            q1 = q_bhsd[..., self.half_r : self.rotary_dim].float()
            # Expand [H_kv, half_r] -> [1, H_q, 1, half_r]
            a = self.mk_rope_a.float().repeat_interleave(self.num_groups, dim=0).view(1, H_q, 1, self.half_r)
            b = self.mk_rope_b.float().repeat_interleave(self.num_groups, dim=0).view(1, H_q, 1, self.half_r)
            r0 = (a * q0 + b * q1).to(dtype)
            r1 = (-b * q0 + a * q1).to(dtype)
            parts.extend([r0, r1])

        if self.nope_dim > 0:
            qn = q_bhsd[..., self.rotary_dim :]  # [B, H_q, Sq, nope_dim]
            qn_h = (
                qn.view(B, self.num_kv_heads, self.num_groups, Sq, self.nope_dim)
                .permute(1, 0, 2, 3, 4)
                .reshape(self.num_kv_heads, B * self.num_groups * Sq, self.nope_dim)
            )
            mk_t = self.mk_nope.to(dtype).transpose(-1, -2)
            qp_n = (
                torch.bmm(qn_h, mk_t)
                .view(self.num_kv_heads, B, self.num_groups, Sq, self.nope_dim)
                .permute(1, 0, 2, 3, 4)
                .reshape(B, H_q, Sq, self.nope_dim)
            )
            if self.dynq_w2 is not None:
                qn_u = self._rms_norm_last(qn).permute(1, 0, 2, 3).reshape(H_q, B * Sq, self.nope_dim)
                h1 = torch.bmm(qn_u, self.dynq_w1.to(dtype))
                h3 = torch.bmm(qn_u, self.dynq_w3.to(dtype))
                dq = torch.bmm(F.silu(h1) * h3, self.dynq_w2.to(dtype))
                dq = dq.view(H_q, B, Sq, self.nope_dim).permute(1, 0, 2, 3)
                rms = torch.sqrt(qp_n.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                qp_n = qp_n + (torch.tanh(dq.float()) * rms).to(dtype)
            parts.append(qp_n)

        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def project_donor_output(
        self,
        o_donor_bhsd: torch.Tensor,
        q_raw_bhsd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Transform donor attention output ``[B, H_q, Sq, D]`` via ``O_donor @ M_v`` + optional bounded SwiGLU."""
        B, H_q, Sq, D = o_donor_bhsd.shape
        dtype = o_donor_bhsd.dtype
        oh = (
            o_donor_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
            .permute(1, 0, 2, 3, 4)
            .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
        )
        out = (
            torch.bmm(oh, self.mv.to(dtype))
            .view(self.num_kv_heads, B, self.num_groups, Sq, D)
            .permute(1, 0, 2, 3, 4)
            .reshape(B, H_q, Sq, D)
        )
        if self.dyno_w2 is not None:
            on_u = self._rms_norm_last(o_donor_bhsd).permute(1, 0, 2, 3).reshape(H_q, B * Sq, D)
            q_src = q_raw_bhsd if q_raw_bhsd is not None else o_donor_bhsd
            if self.nope_dim > 0 and q_src.shape[-1] == D:
                q_src = q_src[..., self.rotary_dim :]
            qn_u = self._rms_norm_last(q_src).permute(1, 0, 2, 3).reshape(H_q, B * Sq, q_src.shape[-1])
            g1 = torch.bmm(on_u, self.dyno_w1.to(dtype))
            gq = torch.bmm(qn_u, self.dyno_wq.to(dtype))
            do = torch.bmm(F.silu(g1) * gq, self.dyno_w2.to(dtype)).view(H_q, B, Sq, D).permute(1, 0, 2, 3)
            rms = torch.sqrt(out.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            out = out + (torch.tanh(do.float()) * rms).to(dtype)
        return out

    def export_state(self, prefix: str = "") -> Dict[str, torch.Tensor]:
        p = f"{prefix}." if prefix else ""
        out: Dict[str, torch.Tensor] = {}
        for nm in ("mk_rope_a", "mk_rope_b", "mk_nope", "mv"):
            param = getattr(self, nm, None)
            if param is not None:
                out[f"{p}{nm}"] = param.detach().float().cpu().contiguous()
        for nm in ("dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
            param = getattr(self, nm, None)
            if param is not None:
                out[f"{p}{nm}"] = param.detach().bfloat16().cpu().contiguous()
        return out

    @torch.no_grad()
    def load_exported_state(self, state: Dict[str, torch.Tensor], prefix: str = "") -> None:
        p = f"{prefix}." if prefix else ""
        for nm in ("mk_rope_a", "mk_rope_b", "mk_nope", "mv", "dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
            param = getattr(self, nm, None)
            key = f"{p}{nm}"
            if param is not None and key in state:
                param.copy_(state[key].to(device=param.device, dtype=param.dtype))


class CrossHeadPartialRoPEAdapter(nn.Module):
    """MRoPE-equivariant Cross-Head (``H_kv * D`` = 1024-dim) DualSubspace adapter at ZERO extra KV bytes.

    Reconstructs each consumer KV head from ALL ``H_kv`` donor KV heads simultaneously:
      - RoPE ``[0 : rotary_dim]``: ``H_kv x H_kv`` complex mixing matrix ``(xh_rope_a, xh_rope_b)``
        per frequency ``f in [0, rotary_dim/2)``, commuting identically with 1D & 3D MRoPE at any length.
      - NoPE ``[rotary_dim : head_dim]``: full ``(H_kv * nope_dim) x (H_kv * nope_dim)`` linear map
        ``xh_nope`` + optional bounded gated SwiGLU ``dynq`` (``[H_q, R, H_kv * nope_dim]``).
      - Value output: single unified softmax across all ``H_kv`` donor heads produces ``o_xh``
        ``[B, H_q, Sq, H_kv, D]``, projected by full ``(H_kv * D) x (H_kv * D)`` matrix ``xh_mv``
        + optional bounded gated SwiGLU ``dyno`` (``[H_q, R, D]``).

    At initialization: ``xh_rope_a = I``, ``xh_rope_b = 0``, ``xh_nope = I``, ``xh_mv = I``,
    ``dynq_w2 = 0``, ``dyno_w2 = 0`` -> **exact identity transformation** at step 0!
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_q_heads: int,
        head_dim: int,
        rotary_dim: int,
        *,
        dyn_rank: int = 128,
        gated_dyn: bool = True,
    ) -> None:
        super().__init__()
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        if rotary_dim % 2 != 0 or rotary_dim < 0 or rotary_dim > head_dim:
            raise ValueError(f"Invalid rotary_dim={rotary_dim} for head_dim={head_dim}")

        self.num_kv_heads = int(num_kv_heads)
        self.num_q_heads = int(num_q_heads)
        self.num_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.half_r = self.rotary_dim // 2
        self.nope_dim = self.head_dim - self.rotary_dim
        self.dyn_rank = int(dyn_rank)
        self.gated_dyn = bool(gated_dyn)

        if self.half_r > 0:
            eye_h = torch.eye(self.num_kv_heads).unsqueeze(0).expand(self.half_r, -1, -1).clone()
            self.xh_rope_a = nn.Parameter(eye_h)
            self.xh_rope_b = nn.Parameter(torch.zeros(self.half_r, self.num_kv_heads, self.num_kv_heads))
        else:
            self.register_parameter("xh_rope_a", None)
            self.register_parameter("xh_rope_b", None)

        if self.nope_dim > 0:
            self.xh_nope = nn.Parameter(torch.eye(self.num_kv_heads * self.nope_dim))
        else:
            self.register_parameter("xh_nope", None)

        self.xh_mv = nn.Parameter(torch.eye(self.num_kv_heads * self.head_dim))

        if self.dyn_rank > 0 and self.gated_dyn:
            scale = 0.02
            if self.nope_dim > 0:
                self.dynq_w1 = nn.Parameter(torch.randn(self.num_q_heads, self.nope_dim, self.dyn_rank) * scale)
                self.dynq_w3 = nn.Parameter(torch.randn(self.num_q_heads, self.nope_dim, self.dyn_rank) * scale)
                self.dynq_w2 = nn.Parameter(
                    torch.zeros(self.num_q_heads, self.dyn_rank, self.num_kv_heads * self.nope_dim)
                )
            else:
                self.register_parameter("dynq_w1", None)
                self.register_parameter("dynq_w3", None)
                self.register_parameter("dynq_w2", None)
            self.dyno_w1 = nn.Parameter(torch.randn(self.num_q_heads, self.head_dim, self.dyn_rank) * scale)
            q_in_d = self.nope_dim if self.nope_dim > 0 else self.head_dim
            self.dyno_wq = nn.Parameter(torch.randn(self.num_q_heads, q_in_d, self.dyn_rank) * scale)
            self.dyno_w2 = nn.Parameter(torch.zeros(self.num_q_heads, self.dyn_rank, self.head_dim))
        else:
            for nm in ("dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
                self.register_parameter(nm, None)

    @staticmethod
    def _rms_norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)

    def project_query_xh(self, q_bhsd: torch.Tensor) -> torch.Tensor:
        """Transform ``q [B, H_q, Sq, D]`` into MRoPE-equivariant ``q_xh [B, H_q, Sq, H_kv, D]``."""
        B, H_q, Sq, D = q_bhsd.shape
        H_kv = self.num_kv_heads
        G = self.num_groups
        dtype = q_bhsd.dtype
        parts: List[torch.Tensor] = []

        if self.half_r > 0:
            q_g = q_bhsd.view(B, H_kv, G, Sq, D)
            q0 = q_g[..., : self.half_r].float()
            q1 = q_g[..., self.half_r : self.rotary_dim].float()
            a = self.xh_rope_a.float()  # [half_r, H_don, H_cons]
            b = self.xh_rope_b.float()
            r0 = (torch.einsum("bcgtf,fdc->bcgtdf", q0, a) + torch.einsum("bcgtf,fdc->bcgtdf", q1, b)).to(dtype)
            r1 = (-torch.einsum("bcgtf,fdc->bcgtdf", q0, b) + torch.einsum("bcgtf,fdc->bcgtdf", q1, a)).to(dtype)
            parts.append(r0.reshape(B, H_q, Sq, H_kv, self.half_r))
            parts.append(r1.reshape(B, H_q, Sq, H_kv, self.half_r))

        if self.nope_dim > 0:
            qn = q_bhsd[..., self.rotary_dim :]  # [B, H_q, Sq, nope_dim]
            qn_c = (
                qn.view(B, H_kv, G, Sq, self.nope_dim)
                .permute(1, 0, 2, 3, 4)
                .reshape(H_kv, B * G * Sq, self.nope_dim)
            )
            w_q = self.xh_nope.to(dtype).view(H_kv * self.nope_dim, H_kv, self.nope_dim).permute(1, 2, 0).contiguous()
            qp_flat = (
                torch.bmm(qn_c, w_q)
                .view(H_kv, B, G, Sq, H_kv * self.nope_dim)
                .permute(1, 0, 2, 3, 4)
                .reshape(B, H_q, Sq, H_kv * self.nope_dim)
            )
            if self.dynq_w2 is not None:
                qn_u = self._rms_norm_last(qn).permute(1, 0, 2, 3).reshape(H_q, B * Sq, self.nope_dim)
                h1 = torch.bmm(qn_u, self.dynq_w1.to(dtype))
                h3 = torch.bmm(qn_u, self.dynq_w3.to(dtype))
                dq = (
                    torch.bmm(F.silu(h1) * h3, self.dynq_w2.to(dtype))
                    .view(H_q, B, Sq, H_kv * self.nope_dim)
                    .permute(1, 0, 2, 3)
                )
                rms = torch.sqrt(qp_flat.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                qp_flat = qp_flat + (torch.tanh(dq.float()) * rms).to(dtype)
            parts.append(qp_flat.view(B, H_q, Sq, H_kv, self.nope_dim))

        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def project_donor_output_xh(
        self,
        o_xh: torch.Tensor,
        q_raw_bhsd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Transform cross-head donor output ``o_xh [B, H_q, Sq, H_kv, D]`` -> ``[B, H_q, Sq, D]``."""
        B, H_q, Sq, H_kv, D = o_xh.shape
        G = self.num_groups
        dtype = o_xh.dtype
        o_c = (
            o_xh.view(B, H_kv, G, Sq, H_kv * D)
            .permute(1, 0, 2, 3, 4)
            .reshape(H_kv, B * G * Sq, H_kv * D)
        )
        w_v = self.xh_mv.to(dtype).view(H_kv * D, H_kv, D).permute(1, 0, 2).contiguous()
        out = (
            torch.bmm(o_c, w_v)
            .view(H_kv, B, G, Sq, D)
            .permute(1, 0, 2, 3, 4)
            .reshape(B, H_q, Sq, D)
        )
        if self.dyno_w2 is not None:
            on_u = self._rms_norm_last(out).permute(1, 0, 2, 3).reshape(H_q, B * Sq, D)
            q_src = q_raw_bhsd if q_raw_bhsd is not None else out
            if self.nope_dim > 0 and q_src.shape[-1] == D:
                q_src = q_src[..., self.rotary_dim :]
            qn_u = self._rms_norm_last(q_src).permute(1, 0, 2, 3).reshape(H_q, B * Sq, q_src.shape[-1])
            g1 = torch.bmm(on_u, self.dyno_w1.to(dtype))
            gq = torch.bmm(qn_u, self.dyno_wq.to(dtype))
            do = torch.bmm(F.silu(g1) * gq, self.dyno_w2.to(dtype)).view(H_q, B, Sq, D).permute(1, 0, 2, 3)
            rms = torch.sqrt(out.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            out = out + (torch.tanh(do.float()) * rms).to(dtype)
        return out

    def export_state(self, prefix: str = "") -> Dict[str, torch.Tensor]:
        p = f"{prefix}." if prefix else ""
        out: Dict[str, torch.Tensor] = {}
        for nm in ("xh_rope_a", "xh_rope_b", "xh_nope", "xh_mv"):
            param = getattr(self, nm, None)
            if param is not None:
                out[f"{p}{nm}"] = param.detach().float().cpu().contiguous()
        for nm in ("dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
            param = getattr(self, nm, None)
            if param is not None:
                out[f"{p}{nm}"] = param.detach().bfloat16().cpu().contiguous()
        return out

    @torch.no_grad()
    def load_exported_state(self, state: Dict[str, torch.Tensor], prefix: str = "") -> None:
        p = f"{prefix}." if prefix else ""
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
            param = getattr(self, nm, None)
            key = f"{p}{nm}"
            if param is not None and key in state:
                param.copy_(state[key].to(device=param.device, dtype=param.dtype))


def _unwrap_qwen3_5_text(base_model: nn.Module) -> Tuple[nn.Module, Any, Optional[nn.Module]]:
    """Return ``(text_model, text_config, lm_head)`` for Qwen3_5ForCausalLM or Qwen3_5ForConditionalGeneration."""
    lm_head = getattr(base_model, "lm_head", None)
    model_attr = getattr(base_model, "model", None)
    if model_attr is not None and hasattr(model_attr, "language_model"):
        text_model = model_attr.language_model
        text_cfg = getattr(base_model.config, "text_config", text_model.config)
        return text_model, text_cfg, lm_head
    if model_attr is not None and hasattr(model_attr, "layers"):
        return model_attr, base_model.config, lm_head
    raise ValueError(
        "Expected Qwen3_5ForCausalLM or Qwen3_5ForConditionalGeneration with `.model.layers` or `.model.language_model.layers`."
    )


def _fast_causal_with_lse_bhsd(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(S)-memory bottom-right causal attention returning ``(O [B,H,Q,D], LSE [B,H,Q] fp32)``."""
    scale = (q_bhsd.size(-1) ** -0.5) if softmax_scale is None else float(softmax_scale)
    if q_bhsd.is_cuda and _cuda_has_sm80(q_bhsd.device) and q_bhsd.dtype in (torch.bfloat16, torch.float16) and q_bhsd.size(2) >= 16:
        q_bshd = q_bhsd.transpose(1, 2).contiguous()
        k_bshd = k_bhsd.transpose(1, 2).contiguous()
        v_bshd = v_bhsd.transpose(1, 2).contiguous()
        if window_size is not None:
            o_bshd, lse = _flex_attn_with_lse_bshd(q_bshd, k_bshd, v_bshd, win=window_size, softmax_scale=scale)
            return o_bshd.transpose(1, 2).contiguous(), lse
        if k_bshd.size(1) >= q_bshd.size(1):
            o_bshd, lse = _aten_bottom_right_causal_with_lse_bshd(q_bshd, k_bshd, v_bshd, softmax_scale=scale)
            return o_bshd.transpose(1, 2).contiguous(), lse

    # Tiled exact fallback for pre-Ampere GPUs (e.g. Turing sm_75) and long CPU sequences
    if q_bhsd.size(2) >= 16 and k_bhsd.size(2) >= q_bhsd.size(2):
        o_bshd, lse = _sdpa_single_with_lse_bshd(
            q_bhsd.transpose(1, 2).contiguous(),
            k_bhsd.transpose(1, 2).contiguous(),
            v_bhsd.transpose(1, 2).contiguous(),
            window_size=window_size,
            softmax_scale=scale,
        )
        return o_bshd.transpose(1, 2).contiguous(), lse

    # Exact fallback (CPU or tiny decode Sq < 16)
    Q, Sk = q_bhsd.size(2), k_bhsd.size(2)
    off = Sk - Q
    qp = torch.arange(Q, device=q_bhsd.device).view(Q, 1) + off
    kp = torch.arange(Sk, device=q_bhsd.device).view(1, Sk)
    mask = kp <= qp
    if window_size is not None:
        mask = mask & (kp >= qp - (window_size - 1))
    return sdpa_with_lse(q_bhsd, k_bhsd, v_bhsd, attn_mask=mask, is_causal=False, softmax_scale=scale)


def _merge_lse_bhsd(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if o1.is_cuda and o1.dtype in (torch.bfloat16, torch.float16):
        om, lm = merge_lse_2way_tiled_diff(
            o1.transpose(1, 2).contiguous(),
            lse1.float(),
            o2.transpose(1, 2).contiguous(),
            lse2.float(),
        )
        return om.transpose(1, 2).contiguous(), lm
    return merge_lse_2way(o1, lse1, o2, lse2, layout="bhsd")


class LastKVQwen3_5Model(nn.Module):
    """Wraps a Qwen3.5 hybrid GDN + Full-Attention model for ``8L -> 1L`` LastKV training & inference."""

    def __init__(self, base_model: nn.Module, retrofit_config: LastKVQwen3_5Config) -> None:
        super().__init__()
        self.base_model = base_model
        self.retrofit_config = retrofit_config
        self.text_model, self.text_config, self.lm_head = _unwrap_qwen3_5_text(base_model)

        self.num_layers = len(self.text_model.layers)
        self.layer_types: Tuple[str, ...] = tuple(self.text_config.layer_types[: self.num_layers])
        self.full_attn_layers: Tuple[int, ...] = tuple(
            i for i, t in enumerate(self.layer_types) if t == "full_attention"
        )
        self.gdn_layers: Tuple[int, ...] = tuple(
            i for i, t in enumerate(self.layer_types) if t == "linear_attention"
        )
        if not self.full_attn_layers:
            raise ValueError("Qwen3.5 model has zero 'full_attention' layers")

        self.num_q_heads = int(self.text_config.num_attention_heads)
        self.num_kv_heads = int(self.text_config.num_key_value_heads)
        self.head_dim = int(getattr(self.text_config, "head_dim", self.text_config.hidden_size // self.num_q_heads))
        rope_params = getattr(self.text_config, "rope_parameters", None) or {}
        partial_factor = float(rope_params.get("partial_rotary_factor", getattr(self.text_config, "partial_rotary_factor", 0.25)))
        self.rotary_dim = int(round(self.head_dim * partial_factor))
        self.scaling = self.head_dim ** -0.5

        donors = retrofit_config.donor_layers
        if not donors:
            # Default: ~75% depth full-attention layer (L23 on 32-layer Qwen3.5-4B)
            donors = (self.full_attn_layers[max(0, int(len(self.full_attn_layers) * 0.75) - 1)],)
        for d in donors:
            if d not in self.full_attn_layers:
                raise ValueError(
                    f"Donor layer {d} must be a 'full_attention' layer; available full_attention layers: {self.full_attn_layers}"
                )
        self.donor_layers: Tuple[int, ...] = tuple(sorted(set(donors)))
        self.donor_set = set(self.donor_layers)
        self.consumer_to_donor: Dict[int, int] = {}
        for l_idx in self.full_attn_layers:
            if l_idx in self.donor_set:
                continue
            higher = [d for d in self.donor_layers if d >= l_idx]
            self.consumer_to_donor[l_idx] = higher[0] if higher else self.donor_layers[-1]

        self.adapters = nn.ModuleDict()
        ref_param = next(base_model.parameters())
        adapter_cls = CrossHeadPartialRoPEAdapter if retrofit_config.use_cross_head else PartialRoPEDualSubspaceAdapter
        for l_idx in sorted(self.consumer_to_donor.keys()):
            if retrofit_config.use_dual_subspace:
                self.adapters[str(l_idx)] = adapter_cls(
                    num_kv_heads=self.num_kv_heads,
                    num_q_heads=self.num_q_heads,
                    head_dim=self.head_dim,
                    rotary_dim=self.rotary_dim,
                    dyn_rank=retrofit_config.dyn_rank,
                    gated_dyn=retrofit_config.gated_dyn,
                ).to(device=ref_param.device, dtype=torch.float32)

    def _compute_mrope_cos_sin(self, hidden: torch.Tensor, start_pos: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = hidden.shape
        pos_1d = torch.arange(start_pos, start_pos + S, device=hidden.device, dtype=torch.long)
        pos_3d = pos_1d.view(1, 1, S).expand(3, B, S)
        return self.text_model.rotary_emb(hidden, pos_3d)

    def _run_gdn(
        self,
        gdn: nn.Module,
        norm_h: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        rec_state: Optional[torch.Tensor] = None,
        *,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, S, _ = norm_h.shape
        if S > 32768 and conv_state is None and not return_state:
            # Tile linear projections & short-conv input slices in 32K chunks for 131K/256K VRAM bounds.
            proj_tile = 32768
            qkv_parts = [gdn.in_proj_qkv(norm_h[:, s : s + proj_tile, :]) for s in range(0, S, proj_tile)]
            mixed_qkv = torch.cat(qkv_parts, dim=1).transpose(1, 2)
            del qkv_parts
            z_parts = [gdn.in_proj_z(norm_h[:, s : s + proj_tile, :]).reshape(B, -1, gdn.num_v_heads, gdn.head_v_dim) for s in range(0, S, proj_tile)]
            z = torch.cat(z_parts, dim=1)
            del z_parts
            b = torch.cat([gdn.in_proj_b(norm_h[:, s : s + proj_tile, :]) for s in range(0, S, proj_tile)], dim=1)
            a = torch.cat([gdn.in_proj_a(norm_h[:, s : s + proj_tile, :]) for s in range(0, S, proj_tile)], dim=1)
        else:
            mixed_qkv = gdn.in_proj_qkv(norm_h).transpose(1, 2)  # [B, C_conv, S]
            z = gdn.in_proj_z(norm_h).reshape(B, S, -1, gdn.head_v_dim)
            b = gdn.in_proj_b(norm_h)
            a = gdn.in_proj_a(norm_h)

        k_w = gdn.conv1d.kernel_size[0]
        halo = k_w - 1
        if halo > 0:
            if conv_state is None:
                padded = F.pad(mixed_qkv, (halo, 0))
            else:
                padded = torch.cat([conv_state.to(mixed_qkv.dtype), mixed_qkv], dim=-1)
            new_conv_state = padded[:, :, -halo:].contiguous() if return_state else None
            mixed_qkv = F.silu(
                F.conv1d(
                    padded,
                    gdn.conv1d.weight,
                    gdn.conv1d.bias,
                    stride=1,
                    padding=0,
                    groups=gdn.conv_dim,
                )
            )
        else:
            new_conv_state = None
            mixed_qkv = F.silu(mixed_qkv)

        mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, S, C_conv]
        q, k, v = torch.split(mixed_qkv, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
        q = q.reshape(B, S, -1, gdn.head_k_dim)
        k = k.reshape(B, S, -1, gdn.head_k_dim)
        v = v.reshape(B, S, -1, gdn.head_v_dim)

        if gdn.num_v_heads != gdn.num_k_heads:
            rep = gdn.num_v_heads // gdn.num_k_heads
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        beta = b.sigmoid()
        g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)

        use_fla = bool(self.retrofit_config.use_fla_gdn and _FLA_AVAILABLE and norm_h.is_cuda)
        if S == 1 and rec_state is not None:
            if use_fla and _fla_recurrent_gdn is not None:
                core_out, new_rec = _fla_recurrent_gdn(
                    q, k, v, g=g, beta=beta,
                    initial_state=rec_state,
                    output_final_state=return_state,
                    use_qk_l2norm_in_kernel=True,
                )
            else:
                core_out, new_rec = _torch_recurrent_gdn_step(q, k, v, g=g, beta=beta, initial_state=rec_state)
        else:
            if use_fla and _fla_chunk_gdn is not None:
                core_out, new_rec = _fla_chunk_gdn(
                    q, k, v, g=g, beta=beta,
                    initial_state=rec_state,
                    output_final_state=return_state,
                    use_qk_l2norm_in_kernel=True,
                )
            elif (
                self.retrofit_config.use_fla_gdn
                and _TRITON_CHUNK_GDN is not None
                and norm_h.is_cuda
                and (S % 64 == 0)
            ):
                if S <= 65536:
                    core_out, new_rec = _TRITON_CHUNK_GDN(
                        q.contiguous(),
                        k.contiguous(),
                        v.contiguous(),
                        g=g.contiguous(),
                        beta=beta.contiguous(),
                        chunk_size=64,
                        initial_state=rec_state,
                        output_final_state=return_state,
                        use_qk_l2norm_in_kernel=True,
                    )
                else:
                    seg_outs: List[torch.Tensor] = []
                    cur_st = rec_state
                    for seg_s in range(0, S, 65536):
                        seg_e = min(seg_s + 65536, S)
                        so, cur_st = _TRITON_CHUNK_GDN(
                            q[:, seg_s:seg_e].contiguous(),
                            k[:, seg_s:seg_e].contiguous(),
                            v[:, seg_s:seg_e].contiguous(),
                            g=g[:, seg_s:seg_e].contiguous(),
                            beta=beta[:, seg_s:seg_e].contiguous(),
                            chunk_size=64,
                            initial_state=cur_st,
                            output_final_state=(return_state or seg_e < S),
                            use_qk_l2norm_in_kernel=True,
                        )
                        seg_outs.append(so)
                    core_out = torch.cat(seg_outs, dim=1)
                    new_rec = cur_st if return_state else None
            else:
                core_out, new_rec = _torch_chunk_gdn_ref(
                    q, k, v, g=g, beta=beta, initial_state=rec_state, output_final_state=return_state
                )

        if S > 32768:
            out_parts: List[torch.Tensor] = []
            for s in range(0, S, 32768):
                e = min(s + 32768, S)
                co_s = gdn.norm(
                    core_out[:, s:e].reshape(-1, gdn.head_v_dim),
                    z[:, s:e].reshape(-1, gdn.head_v_dim),
                ).reshape(B, e - s, -1)
                out_parts.append(gdn.out_proj(co_s))
            out = torch.cat(out_parts, dim=1)
        else:
            core_out = gdn.norm(core_out.reshape(-1, gdn.head_v_dim), z.reshape(-1, gdn.head_v_dim))
            core_out = core_out.reshape(B, S, -1)
            out = gdn.out_proj(core_out)
        return out, new_conv_state, (new_rec if return_state else None)

    def _project_full_attn(
        self,
        attn: nn.Module,
        norm_h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = norm_h.shape
        tile = getattr(self, "_proj_tile", 16384)
        if S > tile:
            use_tile_ckpt = (
                self.retrofit_config.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and (norm_h.requires_grad or any(p.requires_grad for p in attn.parameters()))
            )
            q_parts, g_parts, k_parts, v_parts = [], [], [], []
            for s in range(0, S, tile):
                e = min(s + tile, S)
                nh = norm_h[:, s:e, :]
                cs_t = cos[:, s:e, :]
                sn_t = sin[:, s:e, :]

                def _proj_tile(x_t, c_t, s_t, _attn=attn):
                    t_len = x_t.size(1)
                    qr, gt = torch.chunk(_attn.q_proj(x_t).view(B, t_len, -1, self.head_dim * 2), 2, dim=-1)
                    qt = _attn.q_norm(qr.view(B, t_len, self.num_q_heads, self.head_dim)).transpose(1, 2)
                    gt = gt.reshape(B, t_len, -1)
                    kt = _attn.k_norm(_attn.k_proj(x_t).view(B, t_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
                    vt = _attn.v_proj(x_t).view(B, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                    qt, kt = _apply_partial_rope_bhsd(qt, kt, c_t, s_t)
                    return qt, kt, vt, gt

                if use_tile_ckpt:
                    qt, kt, vt, gt = torch_checkpoint(_proj_tile, nh, cs_t, sn_t, use_reentrant=False)
                else:
                    qt, kt, vt, gt = _proj_tile(nh, cs_t, sn_t)
                q_parts.append(qt)
                k_parts.append(kt)
                v_parts.append(vt)
                g_parts.append(gt)
            q = torch.cat(q_parts, dim=2)
            gate = torch.cat(g_parts, dim=1)
            k = torch.cat(k_parts, dim=2)
            v = torch.cat(v_parts, dim=2)
            del q_parts, g_parts, k_parts, v_parts
            return q, k, v, gate
        q_raw, gate = torch.chunk(attn.q_proj(norm_h).view(B, S, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(B, S, -1)
        q = attn.q_norm(q_raw.view(B, S, self.num_q_heads, self.head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(norm_h).view(B, S, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = attn.v_proj(norm_h).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_partial_rope_bhsd(q, k, cos, sin)
        return q, k, v, gate

    @staticmethod
    def _apply_mlp(mlp: nn.Module, x: torch.Tensor, tile: int = 8192, *, tile_ckpt: bool = False) -> torch.Tensor:
        """Apply SwiGLU MLP in exact sequence tiles (with optional per-tile checkpointing) to avoid multi-GiB spikes."""
        S = x.size(1)
        if S <= tile:
            return mlp(x)
        do_ckpt = (
            tile_ckpt
            and torch.is_grad_enabled()
            and (x.requires_grad or any(p.requires_grad for p in mlp.parameters()))
        )
        parts: List[torch.Tensor] = []
        for s in range(0, S, tile):
            xs = x[:, s : min(s + tile, S), :]
            parts.append(torch_checkpoint(mlp, xs, use_reentrant=False) if do_ckpt else mlp(xs))
        return torch.cat(parts, dim=1)

    def _finish_full_layer(
        self,
        layer: nn.Module,
        hidden: torch.Tensor,
        attn_out_bhsd: torch.Tensor,
        gate: torch.Tensor,
        *,
        tile_ckpt: bool = False,
    ) -> torch.Tensor:
        B, Hq, S, D = attn_out_bhsd.shape
        tile = getattr(self, "_finish_tile", 8192)
        if S > tile:
            do_ckpt = (
                tile_ckpt
                and torch.is_grad_enabled()
                and (hidden.requires_grad or attn_out_bhsd.requires_grad or gate.requires_grad)
            )
            h_parts: List[torch.Tensor] = []
            for s in range(0, S, tile):
                e = min(s + tile, S)
                h_s = hidden[:, s:e, :]
                ao_s = attn_out_bhsd[:, :, s:e, :]
                g_s = gate[:, s:e, :]

                def _fin_tile(ht_in, aot_in, gt_in, _layer=layer):
                    t_len = ht_in.size(1)
                    o_t = (
                        aot_in.transpose(1, 2)
                        .contiguous()
                        .view(B, t_len, Hq * D)
                        .to(ht_in.dtype)
                    )
                    o_t = o_t * torch.sigmoid(gt_in)
                    ht = ht_in + _layer.self_attn.o_proj(o_t)
                    ht = ht + _layer.mlp(_layer.post_attention_layernorm(ht))
                    return ht

                h_parts.append(
                    torch_checkpoint(_fin_tile, h_s, ao_s, g_s, use_reentrant=False)
                    if do_ckpt
                    else _fin_tile(h_s, ao_s, g_s)
                )
            return torch.cat(h_parts, dim=1)
        o_in = attn_out_bhsd.transpose(1, 2).contiguous().view(B, S, Hq * D).to(hidden.dtype)
        o_in = o_in * torch.sigmoid(gate)
        h = hidden + layer.self_attn.o_proj(o_in)
        h = h + self._apply_mlp(layer.mlp, layer.post_attention_layernorm(h), tile_ckpt=tile_ckpt)
        return h

    def _finish_gdn_layer(
        self, layer: nn.Module, hidden: torch.Tensor, gdn_out: torch.Tensor, *, tile_ckpt: bool = False
    ) -> torch.Tensor:
        h = hidden + gdn_out
        tile = getattr(self, "_finish_tile", 8192)
        if h.size(1) > tile and tile_ckpt and torch.is_grad_enabled():
            parts: List[torch.Tensor] = []
            for s in range(0, h.size(1), tile):
                hs = h[:, s : min(s + tile, h.size(1)), :]
                parts.append(
                    torch_checkpoint(
                        lambda x, _l=layer: x + _l.mlp(_l.post_attention_layernorm(x)),
                        hs,
                        use_reentrant=False,
                    )
                )
            return torch.cat(parts, dim=1)
        h = h + self._apply_mlp(layer.mlp, layer.post_attention_layernorm(h), tile=tile, tile_ckpt=tile_ckpt)
        return h

    def _consumer_sliding_1c_attn(
        self,
        q: torch.Tensor,
        k_loc: torch.Tensor,
        v_loc: torch.Tensor,
        k_don: Optional[torch.Tensor],
        v_don: Optional[torch.Tensor],
        *,
        c_start: int,
        k_pin: Optional[torch.Tensor] = None,
        v_pin: Optional[torch.Tensor] = None,
        pin_positions: Optional[torch.Tensor] = None,
        donor_excluded_mask: Optional[torch.Tensor] = None,
        adapter: Optional[PartialRoPEDualSubspaceAdapter] = None,
        tile_ckpt: bool = False,
    ) -> torch.Tensor:
        """Exact disjoint 3-zone sliding_1c attention: Local Own (<=C) + Sink/Pinned Own + Far Donor."""
        Q = q.size(2)
        C = self.retrofit_config.chunk_size
        default_q_tile = 8192 if self.retrofit_config.use_cross_head else 16384
        q_tile = getattr(self, "_attn_query_tile", default_q_tile)
        # In trailing Split-DAG (k_loc spans [0 .. c_start + Q)), tile long Q to bound adapter/attention VRAM O(q_tile)
        if Q > q_tile and c_start >= C and k_loc.size(2) == c_start + Q:
            do_ckpt = (
                tile_ckpt
                and torch.is_grad_enabled()
                and (q.requires_grad or k_loc.requires_grad or (k_don is not None and k_don.requires_grad))
            )
            out_tiles: List[torch.Tensor] = []
            for qs in range(0, Q, q_tile):
                qe = min(qs + q_tile, Q)
                abs_s = c_start + qs
                abs_e = c_start + qe
                q_sub = q[:, :, qs:qe, :]
                k_loc_sub = k_loc[:, :, abs_s - C : abs_e, :]
                v_loc_sub = v_loc[:, :, abs_s - C : abs_e, :]
                if k_don is not None and v_don is not None:
                    don_need = min(k_don.size(2), max(0, abs_e - C))
                    kd_sub: Optional[torch.Tensor] = k_don[:, :, :don_need, :]
                    vd_sub: Optional[torch.Tensor] = v_don[:, :, :don_need, :]
                else:
                    kd_sub = vd_sub = None

                def _tile_attn(qt, klt, vlt, kdt, vdt, _as=abs_s):
                    return self._consumer_sliding_1c_attn_single_tile(
                        qt,
                        klt,
                        vlt,
                        kdt,
                        vdt,
                        c_start=_as,
                        k_pin=k_pin,
                        v_pin=v_pin,
                        pin_positions=pin_positions,
                        donor_excluded_mask=donor_excluded_mask,
                        adapter=adapter,
                    )

                if do_ckpt:
                    out_tiles.append(
                        torch_checkpoint(_tile_attn, q_sub, k_loc_sub, v_loc_sub, kd_sub, vd_sub, use_reentrant=False)
                    )
                else:
                    out_tiles.append(_tile_attn(q_sub, k_loc_sub, v_loc_sub, kd_sub, vd_sub))
            return torch.cat(out_tiles, dim=2)
        return self._consumer_sliding_1c_attn_single_tile(
            q,
            k_loc,
            v_loc,
            k_don,
            v_don,
            c_start=c_start,
            k_pin=k_pin,
            v_pin=v_pin,
            pin_positions=pin_positions,
            donor_excluded_mask=donor_excluded_mask,
            adapter=adapter,
        )

    def _consumer_sliding_1c_attn_single_tile(
        self,
        q: torch.Tensor,
        k_loc: torch.Tensor,
        v_loc: torch.Tensor,
        k_don: Optional[torch.Tensor],
        v_don: Optional[torch.Tensor],
        *,
        c_start: int,
        k_pin: Optional[torch.Tensor] = None,
        v_pin: Optional[torch.Tensor] = None,
        pin_positions: Optional[torch.Tensor] = None,
        donor_excluded_mask: Optional[torch.Tensor] = None,
        adapter: Optional[PartialRoPEDualSubspaceAdapter] = None,
    ) -> torch.Tensor:
        """Exact disjoint 3-zone sliding_1c attention: Local Own (<=C) + Sink/Pinned Own + Far Donor."""
        B, Hq, Q, D = q.shape
        C = self.retrofit_config.chunk_size
        sink = self.retrofit_config.sink_tokens
        dev = q.device

        # Zone 1a: local own KV sliding window [i - C + 1, i]
        o_own, lse_own = _fast_causal_with_lse_bhsd(q, k_loc, v_loc, window_size=C, softmax_scale=self.scaling)

        # Zone 1b: own sink + pinned tool-schema tokens strictly older than local window (j <= i - C)
        if k_pin is not None and v_pin is not None and k_pin.size(2) > 0 and pin_positions is not None:
            q_abs = torch.arange(c_start, c_start + Q, device=dev).unsqueeze(1)
            p_abs = pin_positions.to(dev).unsqueeze(0)
            pin_mask = p_abs <= (q_abs - C)
            if pin_mask.any():
                o_pin, lse_pin = sdpa_with_lse(
                    q, k_pin, v_pin, attn_mask=pin_mask, is_causal=False, softmax_scale=self.scaling
                )
                o_own, lse_own = _merge_lse_bhsd(o_own, lse_own, o_pin, lse_pin)

        # Zone 2: far donor KV for positions [sink, ...) satisfying j <= i - C (excluding pinned positions)
        if k_don is None or v_don is None or k_don.size(2) <= sink:
            return o_own

        k_d_all = k_don[:, :, sink:, :]
        v_d_all = v_don[:, :, sink:, :]
        s_d_all = k_d_all.size(2)
        if s_d_all == 0:
            return o_own

        # Queries with global position i < C + sink have empty donor range [sink, i - C]
        q_skip = max(0, (C + sink) - c_start)
        if q_skip >= Q:
            return o_own

        p0 = c_start + q_skip  # >= C + sink
        q_act_raw = q[:, :, q_skip:, :] if q_skip > 0 else q
        q_act_len = q_act_raw.size(2)
        max_need = min(s_d_all, (p0 + q_act_len - C) - sink)
        if max_need <= 0:
            return o_own

        if isinstance(adapter, CrossHeadPartialRoPEAdapter):
            q_xh = adapter.project_query_xh(q_act_raw)
            o_xh, lse_don = xh4_causal_attn_with_lse(
                q_xh,
                k_don[:, :, : sink + max_need, :],
                v_don[:, :, : sink + max_need, :],
                c_start=p0,
                chunk_size=C,
                sink_tokens=sink,
                softmax_scale=self.scaling,
                donor_excluded_mask=donor_excluded_mask,
            )
            o_don = adapter.project_donor_output_xh(o_xh, q_raw_bhsd=q_act_raw)
        else:
            k_d = k_d_all[:, :, :max_need, :]
            v_d = v_d_all[:, :, :max_need, :]
            q_past = adapter.project_query(q_act_raw) if adapter is not None else q_act_raw
            has_excl = donor_excluded_mask is not None and bool(donor_excluded_mask[sink : sink + max_need].any().item())

            if (not has_excl) and max_need >= q_act_len and (p0 + q_act_len - C - sink) == max_need:
                # Exact O(S) bottom-right causal FlashAttention (works for BOTH chunked & full-seq trailing layers up to 128K+!)
                o_don, lse_don = _fast_causal_with_lse_bhsd(
                    q_past, k_d, v_d, window_size=None, softmax_scale=self.scaling
                )
            else:
                q_abs = torch.arange(p0, p0 + q_act_len, device=dev).unsqueeze(1)
                d_abs = torch.arange(sink, sink + max_need, device=dev).unsqueeze(0)
                don_mask = d_abs <= (q_abs - C)
                if has_excl and donor_excluded_mask is not None:
                    don_mask = don_mask & (~donor_excluded_mask[sink : sink + max_need].to(dev).unsqueeze(0))
                if not don_mask.any():
                    return o_own
                o_don, lse_don = sdpa_with_lse(
                    q_past, k_d, v_d, attn_mask=don_mask, is_causal=False, softmax_scale=self.scaling
                )

            if adapter is not None:
                o_don = adapter.project_donor_output(o_don, q_raw_bhsd=q_act_raw)

        if q_skip == 0:
            o_tot, _ = _merge_lse_bhsd(o_own, lse_own, o_don, lse_don)
            return o_tot

        o_merged_act, _ = _merge_lse_bhsd(
            o_own[:, :, q_skip:, :],
            lse_own[:, :, q_skip:],
            o_don,
            lse_don,
        )
        return torch.cat([o_own[:, :, :q_skip, :], o_merged_act], dim=2)

    def _forward_layer_major_full_kv(
        self,
        input_ids: torch.Tensor,
        *,
        aux_collector: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """1-shot Layer-Major Full-KV forward (used for teacher mode AND S <= chunk_size short-context bypass)."""
        hidden = self.text_model.embed_tokens(input_ids)
        cos, sin = self._compute_mrope_cos_sin(hidden, start_pos=0)
        use_ckpt = self.retrofit_config.gradient_checkpointing and self.training and torch.is_grad_enabled()
        collect_ao = bool(aux_collector is not None and aux_collector.get("collect_attn_out"))
        deep_start = min(input_ids.size(1), self.retrofit_config.chunk_size + self.retrofit_config.sink_tokens)

        for l_idx, layer in enumerate(self.text_model.layers):
            if self.layer_types[l_idx] == "linear_attention":
                def _gdn_fn(h, _layer=layer):
                    gdn_out, _, _ = self._run_gdn(_layer.linear_attn, _layer.input_layernorm(h), return_state=False)
                    return self._finish_gdn_layer(_layer, h, gdn_out)

                hidden = torch_checkpoint(_gdn_fn, hidden, use_reentrant=False) if use_ckpt else _gdn_fn(hidden)
            else:
                if collect_ao and l_idx in self.consumer_to_donor and not use_ckpt:
                    q, k, v, gate = self._project_full_attn(layer.self_attn, layer.input_layernorm(hidden), cos, sin)
                    out_bshd = dispatch_single_zone_causal_attn(
                        q.transpose(1, 2).contiguous(),
                        k.transpose(1, 2).contiguous(),
                        v.transpose(1, 2).contiguous(),
                        window_size=None,
                        softmax_scale=self.scaling,
                    )
                    ao_bhsd = out_bshd.transpose(1, 2)
                    if deep_start < input_ids.size(1):
                        ao_slice = ao_bhsd[:, :, deep_start:, :].detach()
                        if input_ids.size(1) >= 98304 and ao_slice.is_cuda:
                            ao_slice = ao_slice.to("cpu", non_blocking=True)
                        aux_collector.setdefault("attn_out", {})[l_idx] = ao_slice
                    hidden = self._finish_full_layer(layer, hidden, ao_bhsd, gate)
                else:
                    def _attn_fn(h, _layer=layer):
                        q, k, v, gate = self._project_full_attn(_layer.self_attn, _layer.input_layernorm(h), cos, sin)
                        out_bshd = dispatch_single_zone_causal_attn(
                            q.transpose(1, 2).contiguous(),
                            k.transpose(1, 2).contiguous(),
                            v.transpose(1, 2).contiguous(),
                            window_size=None,
                            softmax_scale=self.scaling,
                        )
                        return self._finish_full_layer(_layer, h, out_bshd.transpose(1, 2), gate)

                    hidden = torch_checkpoint(_attn_fn, hidden, use_reentrant=False) if use_ckpt else _attn_fn(hidden)

        return self.text_model.norm(hidden)

    @staticmethod
    def _adapter_zero_touch(adapter: Optional[PartialRoPEDualSubspaceAdapter], ref: torch.Tensor) -> torch.Tensor:
        if adapter is None:
            return ref.new_zeros(())
        z = ref.new_zeros((), dtype=torch.float32)
        for p in adapter.parameters():
            if p.requires_grad:
                z = z + p.float().sum() * 0.0
        return z.to(ref.dtype)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        force_full_kv: bool = False,
        pinned_full_kv_spans: SpansInput = None,
        anneal_lambda_map: Optional[Dict[int, float]] = None,
        aux_collector: Optional[Dict[str, Any]] = None,
        teacher_aux: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Compute final normalized text hidden states under LastKV (or Full-KV when ``force_full_kv=True``)."""
        B, S = input_ids.shape
        C = self.retrofit_config.chunk_size
        # Zero-overhead R04 short-context bypass: for S <= C, every token is inside chunk 0 (no donor read!)
        if force_full_kv or S <= C:
            return self._forward_layer_major_full_kv(input_ids, aux_collector=aux_collector)

        sink = self.retrofit_config.sink_tokens
        deep_start = C + sink
        max_donor = max(self.donor_layers)
        chunk_end_layer = max_donor + 1
        use_ckpt = self.retrofit_config.gradient_checkpointing and self.training and torch.is_grad_enabled()
        t_attn_map: Dict[int, torch.Tensor] = (
            teacher_aux.get("attn_out", {}) if (teacher_aux is not None and isinstance(teacher_aux, dict)) else {}
        )
        prefix_attn_loss_acc: Dict[int, List[Tuple[torch.Tensor, int]]] = {}

        # Normalize optional pinned full-KV spans (e.g. mid-turn dynamic tool definitions)
        norm_spans = normalize_batch_pinned_spans(pinned_full_kv_spans, B, seq_len=S)
        # Shared pin mask across batch (union when batch > 1, exact when B == 1)
        pin_mask_global: Optional[torch.Tensor] = None
        if norm_spans is not None:
            m = torch.zeros(S, dtype=torch.bool, device=input_ids.device)
            for sp_list in norm_spans:
                m |= pinned_spans_to_mask(sp_list, S, device=input_ids.device)
            if m.any():
                pin_mask_global = m

        hidden_in = self.text_model.embed_tokens(input_ids)
        cos_full, sin_full = self._compute_mrope_cos_sin(hidden_in, start_pos=0)

        # State buffers for chunk-streaming prefix layers 0 .. max_donor
        gdn_conv_states: Dict[int, Optional[torch.Tensor]] = {
            l: None for l in range(chunk_end_layer) if self.layer_types[l] == "linear_attention"
        }
        gdn_rec_states: Dict[int, Optional[torch.Tensor]] = {
            l: None for l in range(chunk_end_layer) if self.layer_types[l] == "linear_attention"
        }
        donor_hist: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {d: [] for d in self.donor_layers}
        consumer_prev: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {
            l: None for l in range(chunk_end_layer) if l in self.consumer_to_donor
        }
        consumer_full_hist: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {
            l: []
            for l in range(chunk_end_layer)
            if l in self.consumer_to_donor and float((anneal_lambda_map or {}).get(l, 1.0)) < 1.0
        }
        consumer_pin_kv: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
            l: [] for l in range(chunk_end_layer) if l in self.consumer_to_donor
        }

        chunk_outputs: List[torch.Tensor] = []
        for c_start in range(0, S, C):
            c_end = min(c_start + C, S)
            h_chunk = hidden_in[:, c_start:c_end, :]
            cos_c = cos_full[:, c_start:c_end, :]
            sin_c = sin_full[:, c_start:c_end, :]
            q_len = c_end - c_start
            n_prev_chunks = c_start // C

            for l_idx in range(chunk_end_layer):
                layer = self.text_model.layers[l_idx]
                if self.layer_types[l_idx] == "linear_attention":
                    cs_prev = gdn_conv_states[l_idx]
                    rs_prev = gdn_rec_states[l_idx]
                    if use_ckpt:
                        def _gdn_c(h, cs, rs, _layer=layer):
                            gout, ncs, nrs = self._run_gdn(
                                _layer.linear_attn, _layer.input_layernorm(h), cs, rs, return_state=True
                            )
                            return self._finish_gdn_layer(_layer, h, gout), ncs, nrs

                        h_chunk, new_cs, new_rs = torch_checkpoint(
                            _gdn_c, h_chunk, cs_prev, rs_prev, use_reentrant=False
                        )
                    else:
                        gout, new_cs, new_rs = self._run_gdn(
                            layer.linear_attn, layer.input_layernorm(h_chunk), cs_prev, rs_prev, return_state=True
                        )
                        h_chunk = self._finish_gdn_layer(layer, h_chunk, gout)
                    gdn_conv_states[l_idx] = new_cs
                    gdn_rec_states[l_idx] = new_rs
                    continue

                # Full-attention layer (either donor or consumer)
                if l_idx in self.donor_set:
                    d_prev_k = tuple(x[0] for x in donor_hist[l_idx])
                    d_prev_v = tuple(x[1] for x in donor_hist[l_idx])
                    n_dprev = len(d_prev_k)

                    def _donor_fn(h, *flat_d_kv, _layer=layer, _cc=cos_c, _sc=sin_c, _ndp=n_dprev):
                        q_l, kc_l, vc_l, g_l = self._project_full_attn(_layer.self_attn, _layer.input_layernorm(h), _cc, _sc)
                        if _ndp > 0:
                            k_all = torch.cat([*flat_d_kv[:_ndp], kc_l], dim=2)
                            v_all = torch.cat([*flat_d_kv[_ndp:], vc_l], dim=2)
                        else:
                            k_all, v_all = kc_l, vc_l
                        ao_bshd = dispatch_single_zone_causal_attn(
                            q_l.transpose(1, 2).contiguous(),
                            k_all.transpose(1, 2).contiguous(),
                            v_all.transpose(1, 2).contiguous(),
                            window_size=None,
                            softmax_scale=self.scaling,
                        )
                        return self._finish_full_layer(_layer, h, ao_bshd.transpose(1, 2), g_l), kc_l, vc_l

                    if use_ckpt:
                        h_chunk, k_curr, v_curr = torch_checkpoint(_donor_fn, h_chunk, *d_prev_k, *d_prev_v, use_reentrant=False)
                    else:
                        h_chunk, k_curr, v_curr = _donor_fn(h_chunk, *d_prev_k, *d_prev_v)
                    donor_hist[l_idx].append((k_curr, v_curr))
                else:
                    d_id = self.consumer_to_donor[l_idx]
                    adapter = self.adapters[str(l_idx)] if str(l_idx) in self.adapters else None
                    lam_l = float((anneal_lambda_map or {}).get(l_idx, 1.0))
                    prev_kv = consumer_prev[l_idx]
                    d_past = donor_hist[d_id][:n_prev_chunks]
                    d_past_k = tuple(x[0] for x in d_past)
                    d_past_v = tuple(x[1] for x in d_past)
                    n_don_chunks = len(d_past_k)
                    c_full_k = tuple(x[0] for x in consumer_full_hist[l_idx]) if l_idx in consumer_full_hist else ()
                    c_full_v = tuple(x[1] for x in consumer_full_hist[l_idx]) if l_idx in consumer_full_hist else ()
                    n_cfull = len(c_full_k)
                    if consumer_pin_kv[l_idx]:
                        k_pin_c = torch.cat([x[0] for x in consumer_pin_kv[l_idx]], dim=2)
                        v_pin_c = torch.cat([x[1] for x in consumer_pin_kv[l_idx]], dim=2)
                        p_pos_c = torch.cat([x[2] for x in consumer_pin_kv[l_idx]], dim=0)
                    else:
                        k_pin_c = v_pin_c = p_pos_c = None
                    pk_prev = prev_kv[0] if prev_kv is not None else None
                    pv_prev = prev_kv[1] if prev_kv is not None else None

                    # Optional deep-zone teacher attention output slice for this chunk
                    t_ao_chunk: Optional[torch.Tensor] = None
                    ov_lo = max(c_start, deep_start)
                    ov_hi = c_end
                    ov_len = max(0, ov_hi - ov_lo)
                    if ov_len > 0 and l_idx in t_attn_map and lam_l > 0.0:
                        t_ao_chunk = t_attn_map[l_idx][:, :, ov_lo - deep_start : ov_hi - deep_start, :].to(
                            device=h_chunk.device, non_blocking=True
                        )

                    def _cons_fn(
                        h,
                        pkp,
                        pvp,
                        kpc,
                        vpc,
                        ppc,
                        tao_c,
                        *flat_kv,
                        _layer=layer,
                        _ad=adapter,
                        _cc=cos_c,
                        _sc=sin_c,
                        _cs=c_start,
                        _npc=n_prev_chunks,
                        _ndc=n_don_chunks,
                        _ncf=n_cfull,
                        _lam=lam_l,
                        _ov_off=(ov_lo - c_start),
                        _ov_len=ov_len,
                    ):
                        q_l, kc_l, vc_l, g_l = self._project_full_attn(_layer.self_attn, _layer.input_layernorm(h), _cc, _sc)
                        if _npc == 0 or pkp is None:
                            ao_bshd = dispatch_single_zone_causal_attn(
                                q_l.transpose(1, 2).contiguous(),
                                kc_l.transpose(1, 2).contiguous(),
                                vc_l.transpose(1, 2).contiguous(),
                                window_size=None,
                                softmax_scale=self.scaling,
                            )
                            ao = ao_bshd.transpose(1, 2)
                        else:
                            kdc = torch.cat(flat_kv[:_ndc], dim=2) if _ndc > 0 else None
                            vdc = torch.cat(flat_kv[_ndc : 2 * _ndc], dim=2) if _ndc > 0 else None
                            if self.retrofit_config.detach_donor_kv and kdc is not None and vdc is not None:
                                kdc = kdc.detach()
                                vdc = vdc.detach()
                            k_loc = torch.cat([pkp, kc_l], dim=2)
                            v_loc = torch.cat([pvp, vc_l], dim=2)
                            if _lam <= 0.0:
                                k_fa = torch.cat([*flat_kv[2 * _ndc : 2 * _ndc + _ncf], kc_l], dim=2)
                                v_fa = torch.cat([*flat_kv[2 * _ndc + _ncf :], vc_l], dim=2)
                                ao = dispatch_single_zone_causal_attn(
                                    q_l.transpose(1, 2).contiguous(),
                                    k_fa.transpose(1, 2).contiguous(),
                                    v_fa.transpose(1, 2).contiguous(),
                                    window_size=None,
                                    softmax_scale=self.scaling,
                                ).transpose(1, 2)
                                ao = ao + self._adapter_zero_touch(_ad, ao)
                            else:
                                ao_lkv = self._consumer_sliding_1c_attn(
                                    q_l,
                                    k_loc,
                                    v_loc,
                                    kdc,
                                    vdc,
                                    c_start=_cs,
                                    k_pin=kpc,
                                    v_pin=vpc,
                                    pin_positions=ppc,
                                    donor_excluded_mask=pin_mask_global,
                                    adapter=_ad,
                                )
                                if _lam < 1.0:
                                    k_fa = torch.cat([*flat_kv[2 * _ndc : 2 * _ndc + _ncf], kc_l], dim=2)
                                    v_fa = torch.cat([*flat_kv[2 * _ndc + _ncf :], vc_l], dim=2)
                                    ao_full = dispatch_single_zone_causal_attn(
                                        q_l.transpose(1, 2).contiguous(),
                                        k_fa.transpose(1, 2).contiguous(),
                                        v_fa.transpose(1, 2).contiguous(),
                                        window_size=None,
                                        softmax_scale=self.scaling,
                                    ).transpose(1, 2)
                                    ao = (1.0 - _lam) * ao_full + _lam * ao_lkv
                                else:
                                    ao = ao_lkv
                        if tao_c is not None and _ov_len > 0:
                            ao_ov = ao[:, :, _ov_off : _ov_off + _ov_len, :].float()
                            tf = tao_c.float()
                            a_loss = (ao_ov - tf).pow(2).mean() / (tf.pow(2).mean() + 1e-6)
                        else:
                            a_loss = h.new_zeros((), dtype=torch.float32)
                        return self._finish_full_layer(_layer, h, ao, g_l), kc_l, vc_l, a_loss

                    if use_ckpt:
                        h_chunk, k_curr, v_curr, c_aloss = torch_checkpoint(
                            _cons_fn,
                            h_chunk,
                            pk_prev,
                            pv_prev,
                            k_pin_c,
                            v_pin_c,
                            p_pos_c,
                            t_ao_chunk,
                            *d_past_k,
                            *d_past_v,
                            *c_full_k,
                            *c_full_v,
                            use_reentrant=False,
                        )
                    else:
                        h_chunk, k_curr, v_curr, c_aloss = _cons_fn(
                            h_chunk,
                            pk_prev,
                            pv_prev,
                            k_pin_c,
                            v_pin_c,
                            p_pos_c,
                            t_ao_chunk,
                            *d_past_k,
                            *d_past_v,
                            *c_full_k,
                            *c_full_v,
                        )

                    if t_ao_chunk is not None and ov_len > 0:
                        prefix_attn_loss_acc.setdefault(l_idx, []).append((c_aloss, ov_len))
                    if l_idx in consumer_full_hist:
                        consumer_full_hist[l_idx].append((k_curr, v_curr))

                    # Record sink tokens (chunk 0) and any pinned tool-schema tokens from this chunk
                    keep_local = torch.zeros(q_len, dtype=torch.bool, device=h_chunk.device)
                    if sink > 0 and c_start < sink:
                        keep_local[: min(q_len, sink - c_start)] = True
                    if pin_mask_global is not None:
                        keep_local |= pin_mask_global[c_start:c_end]
                    if keep_local.any():
                        idx_loc = torch.nonzero(keep_local, as_tuple=False).squeeze(-1)
                        consumer_pin_kv[l_idx].append(
                            (
                                k_curr[:, :, idx_loc, :],
                                v_curr[:, :, idx_loc, :],
                                idx_loc + c_start,
                            )
                        )
                    consumer_prev[l_idx] = (k_curr, v_curr)

            chunk_outputs.append(h_chunk)

        if teacher_aux is not None and prefix_attn_loss_acc:
            for _l_id, parts in sorted(prefix_attn_loss_acc.items()):
                tot_n = float(sum(n for _, n in parts))
                w_loss = sum(ls * (float(n) / tot_n) for ls, n in parts)
                teacher_aux.setdefault("attn_losses", []).append(w_loss)

        hidden_mid = torch.cat(chunk_outputs, dim=1)

        # Split-DAG Trailing Layers (max_donor + 1 .. num_layers - 1): 1-shot Layer-Major!
        if chunk_end_layer < self.num_layers:
            donor_kv_full = {
                d: (torch.cat([x[0] for x in donor_hist[d]], dim=2), torch.cat([x[1] for x in donor_hist[d]], dim=2))
                for d in self.donor_layers
            }
            use_sub_tile_ckpt = bool(use_ckpt and S > getattr(self, "_split_dag_subckpt_min_s", 32768))
            for l_idx in range(chunk_end_layer, self.num_layers):
                layer = self.text_model.layers[l_idx]
                if self.layer_types[l_idx] == "linear_attention":
                    if use_sub_tile_ckpt:
                        gdn_tile = getattr(self, "_gdn_split_dag_tile", 32768)
                        if S > gdn_tile:
                            g_parts: List[torch.Tensor] = []
                            cs_seg: Optional[torch.Tensor] = None
                            rs_seg: Optional[torch.Tensor] = None
                            for gs in range(0, S, gdn_tile):
                                ge = min(gs + gdn_tile, S)
                                need_st = ge < S

                                def _gdn_seg_fn(hs, cs_in, rs_in, _l=layer, _ns=need_st):
                                    return self._run_gdn(_l.linear_attn, _l.input_layernorm(hs), cs_in, rs_in, return_state=_ns)

                                go_s, cs_seg, rs_seg = torch_checkpoint(
                                    _gdn_seg_fn, hidden_mid[:, gs:ge, :], cs_seg, rs_seg, use_reentrant=False
                                )
                                g_parts.append(go_s)
                            gout = torch.cat(g_parts, dim=1)
                            del g_parts
                        else:
                            gout = torch_checkpoint(
                                lambda h, _l=layer: self._run_gdn(_l.linear_attn, _l.input_layernorm(h), return_state=False)[0],
                                hidden_mid,
                                use_reentrant=False,
                            )
                        hidden_mid = self._finish_gdn_layer(layer, hidden_mid, gout, tile_ckpt=True)
                    else:
                        def _tr_gdn(h, _layer=layer):
                            gout, _, _ = self._run_gdn(_layer.linear_attn, _layer.input_layernorm(h), return_state=False)
                            return self._finish_gdn_layer(_layer, h, gout)

                        hidden_mid = (
                            torch_checkpoint(_tr_gdn, hidden_mid, use_reentrant=False) if use_ckpt else _tr_gdn(hidden_mid)
                        )
                else:
                    d_id = self.consumer_to_donor[l_idx]
                    k_don_full, v_don_full = donor_kv_full[d_id]
                    if self.retrofit_config.detach_donor_kv:
                        k_don_full = k_don_full.detach()
                        v_don_full = v_don_full.detach()
                    adapter = self.adapters[str(l_idx)] if str(l_idx) in self.adapters else None
                    lam_l = float((anneal_lambda_map or {}).get(l_idx, 1.0))
                    t_ao_tr = t_attn_map.get(l_idx) if (lam_l > 0.0 and deep_start < S) else None

                    def _tr_full(h, kd, vd, tao_t, _layer=layer, _ad=adapter, _lam=lam_l, _sub=use_sub_tile_ckpt):
                        q, k_own, v_own, gate = self._project_full_attn(
                            _layer.self_attn, _layer.input_layernorm(h), cos_full, sin_full
                        )
                        if _lam <= 0.0:
                            attn_out = dispatch_single_zone_causal_attn(
                                q.transpose(1, 2).contiguous(),
                                k_own.transpose(1, 2).contiguous(),
                                v_own.transpose(1, 2).contiguous(),
                                window_size=None,
                                softmax_scale=self.scaling,
                            ).transpose(1, 2)
                            attn_out = attn_out + self._adapter_zero_touch(_ad, attn_out)
                        else:
                            # First C tokens: pure local causal
                            out_head = dispatch_single_zone_causal_attn(
                                q[:, :, :C, :].transpose(1, 2).contiguous(),
                                k_own[:, :, :C, :].transpose(1, 2).contiguous(),
                                v_own[:, :, :C, :].transpose(1, 2).contiguous(),
                                window_size=None,
                                softmax_scale=self.scaling,
                            ).transpose(1, 2)
                            # Tail tokens [C .. S): exact 3-zone sliding_1c (per-tile checkpointed when S > 32K)
                            keep_pin = torch.zeros(S, dtype=torch.bool, device=q.device)
                            if sink > 0:
                                keep_pin[: min(sink, S)] = True
                            if pin_mask_global is not None:
                                keep_pin |= pin_mask_global
                            if keep_pin.any():
                                p_idx = torch.nonzero(keep_pin, as_tuple=False).squeeze(-1)
                                k_pin_t = k_own[:, :, p_idx, :]
                                v_pin_t = v_own[:, :, p_idx, :]
                            else:
                                k_pin_t = v_pin_t = p_idx = None

                            out_tail = self._consumer_sliding_1c_attn(
                                q[:, :, C:, :],
                                k_own,
                                v_own,
                                kd[:, :, : S - C, :],
                                vd[:, :, : S - C, :],
                                c_start=C,
                                k_pin=k_pin_t,
                                v_pin=v_pin_t,
                                pin_positions=p_idx,
                                donor_excluded_mask=pin_mask_global,
                                adapter=_ad,
                                tile_ckpt=_sub,
                            )
                            attn_lkv = torch.cat([out_head, out_tail], dim=2)
                            if _lam < 1.0:
                                attn_full = dispatch_single_zone_causal_attn(
                                    q.transpose(1, 2).contiguous(),
                                    k_own.transpose(1, 2).contiguous(),
                                    v_own.transpose(1, 2).contiguous(),
                                    window_size=None,
                                    softmax_scale=self.scaling,
                                ).transpose(1, 2)
                                attn_out = (1.0 - _lam) * attn_full + _lam * attn_lkv
                            else:
                                attn_out = attn_lkv

                        if tao_t is not None and deep_start < S:
                            ao_d = attn_out[:, :, deep_start:, :]
                            d_len = ao_d.size(2)
                            num_acc = h.new_zeros((), dtype=torch.float32)
                            den_acc = h.new_zeros((), dtype=torch.float32)
                            for ts in range(0, d_len, 16384):
                                te = min(ts + 16384, d_len)
                                tf_s = tao_t[:, :, ts:te, :].to(device=ao_d.device, dtype=torch.float32)
                                ad_s = ao_d[:, :, ts:te, :].float()
                                num_acc = num_acc + (ad_s - tf_s).pow(2).sum()
                                den_acc = den_acc + tf_s.pow(2).sum()
                            tr_al = num_acc / (den_acc + 1e-6)
                        else:
                            tr_al = h.new_zeros((), dtype=torch.float32)
                        return self._finish_full_layer(_layer, h, attn_out, gate, tile_ckpt=_sub), tr_al

                    if use_ckpt and not use_sub_tile_ckpt:
                        hidden_mid, tr_aloss = torch_checkpoint(
                            _tr_full, hidden_mid, k_don_full, v_don_full, t_ao_tr, use_reentrant=False
                        )
                    else:
                        hidden_mid, tr_aloss = _tr_full(hidden_mid, k_don_full, v_don_full, t_ao_tr)
                    if teacher_aux is not None and t_ao_tr is not None:
                        teacher_aux.setdefault("attn_losses", []).append(tr_aloss)

        return self.text_model.norm(hidden_mid)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        *,
        force_full_kv: bool = False,
        return_logits: Optional[bool] = None,
        pinned_full_kv_spans: SpansInput = None,
        anneal_lambda_map: Optional[Dict[int, float]] = None,
        aux_collector: Optional[Dict[str, Any]] = None,
        teacher_aux: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hidden = self.forward_hidden(
            input_ids,
            force_full_kv=force_full_kv,
            pinned_full_kv_spans=pinned_full_kv_spans,
            anneal_lambda_map=anneal_lambda_map,
            aux_collector=aux_collector,
            teacher_aux=teacher_aux,
        )
        want_logits = (labels is None) if return_logits is None else bool(return_logits)
        out: Dict[str, Any] = {"hidden_states": hidden}

        if labels is not None and not want_logits and self.lm_head is not None:
            shift_h = hidden[:, :-1, :].contiguous()
            shift_y = labels[:, 1:].contiguous()
            out["loss"] = chunked_linear_ce_and_logprobs(
                shift_h,
                self.lm_head.weight,
                shift_y,
                lm_head_bias=getattr(self.lm_head, "bias", None),
                chunk_tokens=self.retrofit_config.ce_chunk_tokens,
            )
            out["logits"] = None
            return out

        if not want_logits and labels is None:
            out["logits"] = None
            return out

        logits = self.lm_head(hidden) if self.lm_head is not None else hidden
        out["logits"] = logits
        if labels is not None:
            out["loss"] = F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return out

    def cache_memory_report(
        self,
        batch_size: int,
        seq_len: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        """Report exact KV-cache memory & GDN fixed-state bytes for Full-KV vs LastKV."""
        elem = torch.tensor([], dtype=dtype).element_size()
        per_tok_layer = 2 * self.num_kv_heads * self.head_dim * elem
        n_full = len(self.full_attn_layers)
        n_donors = len(self.donor_layers)
        n_consumers = n_full - n_donors
        cons_win = min(seq_len, self.retrofit_config.chunk_size - 1 + self.retrofit_config.sink_tokens)
        fullkv_bytes = batch_size * n_full * seq_len * per_tok_layer
        lastkv_bytes = batch_size * (n_donors * seq_len + n_consumers * cons_win) * per_tok_layer
        # Fixed GDN state across all linear_attention layers (constant wrt seq_len!)
        n_gdn = len(self.gdn_layers)
        k_d = int(getattr(self.text_config, "linear_key_head_dim", 128))
        v_d = int(getattr(self.text_config, "linear_value_head_dim", 128))
        v_h = int(getattr(self.text_config, "linear_num_value_heads", 32))
        gdn_fixed_bytes = batch_size * n_gdn * (v_h * k_d * v_d * 4)  # FP32 recurrent state
        return {
            "num_layers": self.num_layers,
            "num_full_attn_layers": n_full,
            "num_gdn_layers": n_gdn,
            "donor_layers": self.donor_layers,
            "fullkv_bytes": fullkv_bytes,
            "lastkv_bytes": lastkv_bytes,
            "gdn_fixed_state_bytes": gdn_fixed_bytes,
            "kv_compression_ratio": float(fullkv_bytes) / max(float(lastkv_bytes), 1.0),
            "asymptotic_kv_compression": float(n_full) / float(n_donors),
            "snapshot_128k_fp16_mib": (n_donors * 131072 * 2 * self.num_kv_heads * self.head_dim * 2) / (1024**2),
            "snapshot_128k_q4_mib": (n_donors * 131072 * 2 * self.num_kv_heads * self.head_dim * 0.5) / (1024**2),
        }

    @torch.no_grad()
    def prefill_and_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        *,
        pinned_full_kv_spans: SpansInput = None,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Greedy autoregressive generation using real ``1-KV`` donor cache + fixed GDN states + bounded consumer windows."""
        B, S_prompt = input_ids.shape
        total_max = S_prompt + int(max_new_tokens)
        device = input_ids.device
        dtype = self.text_model.embed_tokens.weight.dtype
        C = self.retrofit_config.chunk_size
        sink = self.retrofit_config.sink_tokens

        norm_spans = normalize_batch_pinned_spans(pinned_full_kv_spans, B, seq_len=total_max)
        pin_mask_total: Optional[torch.Tensor] = None
        if norm_spans is not None:
            m = torch.zeros(total_max, dtype=torch.bool, device=device)
            for sp_list in norm_spans:
                m |= pinned_spans_to_mask(sp_list, total_max, device=device)
            if m.any():
                pin_mask_total = m

        gdn_conv_states: Dict[int, Optional[torch.Tensor]] = {l: None for l in self.gdn_layers}
        gdn_rec_states: Dict[int, Optional[torch.Tensor]] = {l: None for l in self.gdn_layers}
        donor_caches: Dict[int, StaticLastKVCache] = {
            d: StaticLastKVCache(B, self.num_kv_heads, total_max, self.head_dim, device=device, dtype=dtype)
            for d in self.donor_layers
        }
        consumer_windows: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {
            l: (None, None) for l in self.consumer_to_donor
        }
        consumer_pins: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
            l: [] for l in self.consumer_to_donor
        }

        def _step(tok_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
            cur_len = tok_ids.shape[1]
            h = self.text_model.embed_tokens(tok_ids)
            cos, sin = self._compute_mrope_cos_sin(h, start_pos=start_pos)
            for l_idx, layer in enumerate(self.text_model.layers):
                if self.layer_types[l_idx] == "linear_attention":
                    gout, ncs, nrs = self._run_gdn(
                        layer.linear_attn,
                        layer.input_layernorm(h),
                        gdn_conv_states[l_idx],
                        gdn_rec_states[l_idx],
                        return_state=True,
                    )
                    gdn_conv_states[l_idx] = ncs
                    gdn_rec_states[l_idx] = nrs
                    h = self._finish_gdn_layer(layer, h, gout)
                    continue

                q, k_new, v_new, gate = self._project_full_attn(layer.self_attn, layer.input_layernorm(h), cos, sin)
                if l_idx in self.donor_set:
                    dc = donor_caches[l_idx]
                    k_prev, v_prev = dc.get_donor()
                    if k_prev is not None and k_prev.size(2) > 0:
                        k_all = torch.cat([k_prev, k_new], dim=2)
                        v_all = torch.cat([v_prev, v_new], dim=2)
                    else:
                        k_all, v_all = k_new, v_new
                    attn_out, _ = _fast_causal_with_lse_bhsd(q, k_all, v_all, window_size=None, softmax_scale=self.scaling)
                    dc.write_donor(k_new, v_new)
                else:
                    d_id = self.consumer_to_donor[l_idx]
                    adapter = self.adapters[str(l_idx)] if str(l_idx) in self.adapters else None
                    wk, wv = consumer_windows[l_idx]
                    k_loc = torch.cat([wk, k_new], dim=2) if wk is not None else k_new
                    v_loc = torch.cat([wv, v_new], dim=2) if wv is not None else v_new

                    dc = donor_caches[d_id]
                    far_n = min(dc.seq_len, max(0, start_pos + cur_len - C))
                    k_don = dc.k_buf[:, :, :far_n, :] if far_n > 0 else None
                    v_don = dc.v_buf[:, :, :far_n, :] if far_n > 0 else None

                    if consumer_pins[l_idx]:
                        k_pin = torch.cat([x[0] for x in consumer_pins[l_idx]], dim=2)
                        v_pin = torch.cat([x[1] for x in consumer_pins[l_idx]], dim=2)
                        p_pos = torch.cat([x[2] for x in consumer_pins[l_idx]], dim=0)
                    else:
                        k_pin = v_pin = p_pos = None

                    attn_out = self._consumer_sliding_1c_attn(
                        q,
                        k_loc,
                        v_loc,
                        k_don,
                        v_don,
                        c_start=start_pos,
                        k_pin=k_pin,
                        v_pin=v_pin,
                        pin_positions=p_pos,
                        donor_excluded_mask=pin_mask_total,
                        adapter=adapter,
                    )

                    # Store sink & pinned tokens for future chunks
                    keep_local = torch.zeros(cur_len, dtype=torch.bool, device=device)
                    if sink > 0 and start_pos < sink:
                        keep_local[: min(cur_len, sink - start_pos)] = True
                    if pin_mask_total is not None:
                        keep_local |= pin_mask_total[start_pos : start_pos + cur_len]
                    if keep_local.any():
                        idx_loc = torch.nonzero(keep_local, as_tuple=False).squeeze(-1)
                        consumer_pins[l_idx].append(
                            (k_new[:, :, idx_loc, :], v_new[:, :, idx_loc, :], idx_loc + start_pos)
                        )

                    # Retain at most C - 1 own tokens
                    s_loc = k_loc.size(2)
                    if s_loc > C - 1:
                        k_loc = k_loc[:, :, s_loc - (C - 1) :, :].contiguous()
                        v_loc = v_loc[:, :, s_loc - (C - 1) :, :].contiguous()
                    consumer_windows[l_idx] = (k_loc, v_loc)

                h = self._finish_full_layer(layer, h, attn_out, gate)

            h = self.text_model.norm(h)
            return self.lm_head(h[:, -1:, :]) if self.lm_head is not None else h[:, -1:, :]

        last_logits = None
        for c_start in range(0, S_prompt, C):
            c_end = min(c_start + C, S_prompt)
            last_logits = _step(input_ids[:, c_start:c_end], c_start)

        generated = [input_ids]
        cur_pos = S_prompt
        for _ in range(int(max_new_tokens)):
            next_tok = last_logits.argmax(dim=-1)
            generated.append(next_tok)
            if eos_token_id is not None and B == 1 and int(next_tok.item()) == int(eos_token_id):
                break
            last_logits = _step(next_tok, cur_pos)
            cur_pos += 1

        seq = torch.cat(generated, dim=1)
        return seq, self.cache_memory_report(B, seq.shape[1], dtype=dtype)

    def export_lastkv_checkpoint(
        self,
        save_dir: str,
        tokenizer: Any = None,
        processor: Any = None,
        source_model_dir: Optional[str] = None,
    ) -> str:
        """Export HF weights, ``lastkv_alphas.safetensors``, VLM processor files, and portable ``lastkv_*`` config."""
        import shutil

        os.makedirs(save_dir, exist_ok=True)
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(save_dir, safe_serialization=True)
        else:
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in self.base_model.state_dict().items()},
                os.path.join(save_dir, "model.safetensors"),
            )
        if processor is not None and hasattr(processor, "save_pretrained"):
            processor.save_pretrained(save_dir)
        elif tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(save_dir)

        src_dir = source_model_dir or getattr(getattr(self.base_model, "config", None), "_name_or_path", None)
        if isinstance(src_dir, str) and os.path.isdir(src_dir):
            for aux_name in (
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "merges.txt",
                "vocab.json",
                "chat_template.jinja",
                "LICENSE",
            ):
                src_p = os.path.join(src_dir, aux_name)
                dst_p = os.path.join(save_dir, aux_name)
                if os.path.isfile(src_p) and not os.path.exists(dst_p):
                    shutil.copy2(src_p, dst_p)

        alpha_sd: Dict[str, torch.Tensor] = {}
        for l_str, ad in self.adapters.items():
            alpha_sd.update(ad.export_state(prefix=f"adapter.{l_str}"))
        save_file(alpha_sd, os.path.join(save_dir, "lastkv_alphas.safetensors"))

        cfg_path = os.path.join(save_dir, "config.json")
        cfg_dict: Dict[str, Any] = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as fh:
                cfg_dict = json.load(fh)
        meta = {
            "lastkv_architecture": "qwen3_5_hybrid_1kv",
            "lastkv_chunk_size": int(self.retrofit_config.chunk_size),
            "lastkv_sink_tokens": int(self.retrofit_config.sink_tokens),
            "lastkv_prev_chunk_mode": str(self.retrofit_config.prev_chunk_mode),
            "lastkv_donor_layers": list(self.donor_layers),
            "lastkv_consumer_to_donor": {str(k): int(v) for k, v in self.consumer_to_donor.items()},
            "lastkv_use_kv_adapter": bool(self.retrofit_config.use_dual_subspace),
            "lastkv_cross_head_adapter": bool(self.retrofit_config.use_cross_head),
            "lastkv_use_partial_rope_adapter": True,
            "lastkv_rotary_dim": int(self.rotary_dim),
            "lastkv_use_dyn_adapter": bool(self.retrofit_config.dyn_rank > 0),
            "lastkv_dyn_rank": int(self.retrofit_config.dyn_rank),
            "lastkv_gated_dyn": bool(self.retrofit_config.gated_dyn),
            "lastkv_alphas_path": "lastkv_alphas.safetensors",
        }
        cfg_dict.update(meta)
        if isinstance(cfg_dict.get("text_config"), dict):
            cfg_dict["text_config"].update(meta)
        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump(cfg_dict, fh, indent=2)
        return save_dir


def retrofit_qwen3_5(
    base_model: nn.Module,
    config: Optional[LastKVQwen3_5Config] = None,
    **kwargs: Any,
) -> LastKVQwen3_5Model:
    """One-call retrofit turning Qwen3.5 (24 GDN + 8 Full) into an ``8L -> 1L`` LastKV model."""
    cfg = config if config is not None else LastKVQwen3_5Config(**kwargs)
    return LastKVQwen3_5Model(base_model, cfg)


def load_lastkv_qwen3_5(
    ckpt_dir: str,
    base_model_cls: Any = None,
    *,
    device: str | torch.device = "cpu",
    dtype: Optional[torch.dtype] = torch.bfloat16,
) -> LastKVQwen3_5Model:
    """Reload a Qwen3.5 LastKV checkpoint exported by :meth:`LastKVQwen3_5Model.export_lastkv_checkpoint`."""
    with open(os.path.join(ckpt_dir, "config.json"), "r", encoding="utf-8") as fh:
        cfg_dict = json.load(fh)
    if base_model_cls is None:
        archs = cfg_dict.get("architectures") or []
        if "Qwen3_5ForConditionalGeneration" in archs:
            from transformers import Qwen3_5ForConditionalGeneration

            base_model_cls = Qwen3_5ForConditionalGeneration
        else:
            from transformers import AutoModelForCausalLM

            base_model_cls = AutoModelForCausalLM

    load_kwargs: Dict[str, Any] = {}
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    base_model = base_model_cls.from_pretrained(ckpt_dir, **load_kwargs).to(device)
    meta = cfg_dict.get("text_config", cfg_dict) if "lastkv_donor_layers" not in cfg_dict else cfg_dict
    rcfg = LastKVQwen3_5Config(
        donor_layers=tuple(int(x) for x in meta.get("lastkv_donor_layers", [23])),
        chunk_size=int(meta.get("lastkv_chunk_size", 2048)),
        sink_tokens=int(meta.get("lastkv_sink_tokens", 256)),
        prev_chunk_mode=str(meta.get("lastkv_prev_chunk_mode", "sliding_1c")),
        use_dual_subspace=bool(meta.get("lastkv_use_kv_adapter", True)),
        use_cross_head=bool(meta.get("lastkv_cross_head_adapter", False)),
        dyn_rank=int(meta.get("lastkv_dyn_rank", 64)),
        gated_dyn=bool(meta.get("lastkv_gated_dyn", True)),
    )
    wrapped = LastKVQwen3_5Model(base_model, rcfg)
    alpha_rel = str(meta.get("lastkv_alphas_path", "lastkv_alphas.safetensors") or "lastkv_alphas.safetensors")
    alpha_path = alpha_rel if os.path.isabs(alpha_rel) and os.path.isfile(alpha_rel) else os.path.join(ckpt_dir, os.path.basename(alpha_rel))
    if os.path.isfile(alpha_path):
        alpha_sd = load_file(alpha_path, device="cpu")
        for l_str, ad in wrapped.adapters.items():
            ad.load_exported_state(alpha_sd, prefix=f"adapter.{l_str}")
    return wrapped
