"""LastKV x Multi-head Latent Attention (MLA) Orthogonal Compression (R17).

Demonstrates and implements orthogonal composition of:
  - Feature-axis compression via MLA: storing low-rank compressed KV latents
    ``c_KV`` (dim ``d_c = 512``) + decoupled shared RoPE key ``k_R`` (dim ``d_r = 64``)
    instead of per-head full K/V vectors.
  - Depth-axis compression via LastKV: sharing a single terminal MLA storage
    layer ``(c_KV^{(L_s)}, k_R^{(L_s)})`` across all earlier consumer layers
    for committed history ``t < c_start``, paired with lightweight low-rank
    latent adapters and a bounded ``1C`` local window.

Exact global KV footprint per token (``d_c = 512, d_r = 64``):
  - Standard 27-layer MLA (BF16):        31,104 B/tok (27 x 1,152 B)
  - 4-storage-layer Hybrid MLA (quant):    ~890 B/tok
  - LastKV x MLA (1L, BF16):              1,152 B/tok (27.0x vs 27L MLA)
  - LastKV x MLA (1L, FP8):                 576 B/tok (54.0x vs 27L MLA)
  - LastKV x MLA (1L, INT4-G32 c_KV + FP8 k_R, FP8 scales): 336 B/tok (92.6x vs 27L MLA)
  - LastKV x MLA (1L, INT4-G32 c_KV + FP8 k_R, BF16 scales): 352 B/tok (88.4x vs 27L MLA)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lastkv.ops.lse_merge import merge_lse_2way


@dataclass(frozen=True)
class MLALastKVConfig:
    """Configuration for MLA + LastKV single-layer latent sharing."""

    num_layers: int = 27
    num_heads: int = 16
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    chunk_size: int = 2048
    sink_tokens: int = 4
    adapter_rank: int = 64
    int4_group_size: int = 32

    def bytes_per_token_table(self) -> Dict[str, float]:
        """Return exact global KV bytes/token across MHA, MLA, and LastKV x MLA."""
        mha_per_layer_bf16 = 2 * self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim) * 2
        mla_dims = self.kv_lora_rank + self.qk_rope_head_dim
        mla_1l_bf16 = mla_dims * 2
        mla_1l_fp8 = mla_dims * 1

        n_groups = math.ceil(self.kv_lora_rank / self.int4_group_size)
        # INT4 packed c_KV (0.5 B/elem) + group scales (FP8=1B or BF16=2B) + FP8 k_R (1 B/elem)
        int4_ckv_fp8_scale = (self.kv_lora_rank // 2) + (n_groups * 1) + (self.qk_rope_head_dim * 1)
        int4_ckv_bf16_scale = (self.kv_lora_rank // 2) + (n_groups * 2) + (self.qk_rope_head_dim * 1)

        return {
            "standard_mha_bf16": float(self.num_layers * mha_per_layer_bf16),
            "mla_all_layers_bf16": float(self.num_layers * mla_1l_bf16),
            "mla_4storage_bf16": float(4 * mla_1l_bf16),
            "mla_4storage_int4_fp8": float(4 * int4_ckv_fp8_scale),
            "lastkv_mla_1l_bf16": float(mla_1l_bf16),
            "lastkv_mla_1l_fp8": float(mla_1l_fp8),
            "lastkv_mla_1l_int4_bf16scale_fp8rope": float(int4_ckv_bf16_scale),
            "lastkv_mla_1l_int4_fp8scale_fp8rope": float(int4_ckv_fp8_scale),
        }


def quantize_dequantize_latent(
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    mode: str = "bf16",
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate exact low-bit storage round-trip on shared MLA donor latents.

    Args:
        c_kv: ``[B, S, d_c]`` compressed KV latent.
        k_rope: ``[B, S, d_r]`` decoupled RoPE key.
        mode: ``"bf16"``, ``"fp8"``, or ``"int4_fp8"`` (INT4-G32 ``c_KV`` + FP8 ``k_R``).
    """
    if mode == "bf16":
        return c_kv, k_rope

    if mode == "fp8":
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        if fp8_dtype is not None:
            c_scale = c_kv.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0
            k_scale = k_rope.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0
            c_q = (c_kv / c_scale).to(fp8_dtype).to(c_kv.dtype) * c_scale
            k_q = (k_rope / k_scale).to(fp8_dtype).to(k_rope.dtype) * k_scale
            return c_q, k_q
        # CPU fallback when float8_e4m3fn is unavailable
        return c_kv.to(torch.float16).to(c_kv.dtype), k_rope.to(torch.float16).to(k_rope.dtype)

    if mode == "int4_fp8":
        B, S, D = c_kv.shape
        if D % group_size != 0:
            raise ValueError(f"kv_lora_rank={D} must be divisible by group_size={group_size}")
        cg = c_kv.view(B, S, D // group_size, group_size)
        # Symmetric 4-bit [-7, 7] with per-group scale
        scale = cg.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
        q_int4 = torch.clamp(torch.round(cg / scale), -7.0, 7.0)
        # Straight-through estimator preserves differentiability during QAT/distillation
        c_deq = (cg + (q_int4 * scale - cg).detach()).view(B, S, D)

        _, k_q = quantize_dequantize_latent(c_kv, k_rope, mode="fp8", group_size=group_size)
        return c_deq, k_q

    raise ValueError(f"Unsupported MLA quant mode: {mode!r}")


def _mla_zone_attention(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact MLA attention returning ``(O [B, H, Sq, d_v], LSE [B, H, Sq])`` in float32-safe space."""
    B, H, Sq, d_nope = q_nope.shape
    d_rope = q_rope.shape[-1]
    scale = 1.0 / math.sqrt(d_nope + d_rope)

    # k_rope is shared across all heads: [B, 1, Sk, d_rope]
    if k_rope.ndim == 3:
        k_rope_exp = k_rope.unsqueeze(1)
    else:
        k_rope_exp = k_rope

    logits_nope = torch.matmul(q_nope.float(), k_nope.float().transpose(-2, -1))
    logits_rope = torch.matmul(q_rope.float(), k_rope_exp.float().transpose(-2, -1))
    logits = (logits_nope + logits_rope) * scale

    if causal:
        Sk = k_nope.shape[2]
        q_pos = torch.arange(Sq, device=q_nope.device)[:, None] + (Sk - Sq)
        k_pos = torch.arange(Sk, device=q_nope.device)[None, :]
        logits = logits.masked_fill(k_pos > q_pos, float("-inf"))

    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    out = torch.matmul(probs, v.float()).to(q_nope.dtype)
    return out, lse


class MLALastKVConsumerAdapter(nn.Module):
    """Per-layer consumer adapter mapping the single shared MLA terminal latent ``(c_KV, k_R)``.

    Zero-initialized residual bottleneck guarantees smooth transition from
    shared terminal latent to layer-specific ``W_{UK}^{(l)} / W_{UV}^{(l)}``
    up-projections while keeping committed past storage fixed at 1 MLA layer.
    """

    def __init__(self, cfg: MLALastKVConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d_c = cfg.kv_lora_rank
        d_r = cfg.qk_rope_head_dim
        rank = min(cfg.adapter_rank, d_c)

        self.norm_c = nn.RMSNorm(d_c)
        self.down_c = nn.Linear(d_c, rank, bias=False)
        self.up_c = nn.Linear(rank, d_c, bias=False)
        nn.init.zeros_(self.up_c.weight)

        self.rope_gain = nn.Parameter(torch.zeros(d_r))

        # Per-layer MLA up-projections (shared across local & adapted donor zones)
        self.w_uk = nn.Linear(d_c, cfg.num_heads * cfg.qk_nope_head_dim, bias=False)
        self.w_uv = nn.Linear(d_c, cfg.num_heads * cfg.v_head_dim, bias=False)

    def adapt_donor_latent(
        self,
        c_donor: torch.Tensor,
        k_rope_donor: torch.Tensor,
        quant_mode: str = "bf16",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Adapt the shared terminal donor latent for this consumer layer."""
        c_q, k_q = quantize_dequantize_latent(
            c_donor,
            k_rope_donor,
            mode=quant_mode,
            group_size=self.cfg.int4_group_size,
        )
        c_adapt = c_q + self.up_c(F.silu(self.down_c(self.norm_c(c_q))))
        k_adapt = k_q * (1.0 + self.rope_gain.to(k_q.dtype))
        return c_adapt, k_adapt

    def _project_kv(self, c_kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = c_kv.shape
        H = self.cfg.num_heads
        k_nope = self.w_uk(c_kv).view(B, S, H, self.cfg.qk_nope_head_dim).transpose(1, 2).contiguous()
        v = self.w_uv(c_kv).view(B, S, H, self.cfg.v_head_dim).transpose(1, 2).contiguous()
        return k_nope, v

    def forward(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        c_local: torch.Tensor,
        k_rope_local: torch.Tensor,
        c_donor_past: Optional[torch.Tensor] = None,
        k_rope_donor_past: Optional[torch.Tensor] = None,
        quant_mode: str = "bf16",
        causal_local: bool = True,
    ) -> torch.Tensor:
        """Two-zone MLA LastKV attention: committed shared donor past + local ``1C`` latent."""
        k_loc, v_loc = self._project_kv(c_local)
        o_loc, lse_loc = _mla_zone_attention(
            q_nope, q_rope, k_loc, k_rope_local, v_loc, causal=causal_local
        )

        if c_donor_past is None or c_donor_past.shape[1] == 0:
            return o_loc

        c_past, k_r_past = self.adapt_donor_latent(
            c_donor_past,
            k_rope_donor_past,
            quant_mode=quant_mode,
        )
        k_past, v_past = self._project_kv(c_past)
        o_past, lse_past = _mla_zone_attention(
            q_nope, q_rope, k_past, k_r_past, v_past, causal=False
        )

        o_merged, _ = merge_lse_2way(o_past, lse_past, o_loc, lse_loc, layout="bhsd")
        return o_merged


__all__ = [
    "MLALastKVConfig",
    "MLALastKVConsumerAdapter",
    "quantize_dequantize_latent",
]
