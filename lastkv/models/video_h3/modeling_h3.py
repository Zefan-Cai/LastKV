"""Standalone Autoregressive Video DiT LastKV Model (``LastKV-H3``, 50L -> 1L).

Exact parameter-for-parameter match to the 33.12B autoregressive Video DiT checkpoint
(``ZefanCai/LastKV-H3``: 638 base keys + 98 AKV scalar-vector keys) with ZERO external
``diffusers`` dependency.

Supports:
  - Single-GPU (``tp_size=1``) and Tensor-Parallel (``tp_size=2, 4, 8``) inference
  - Six execution modes for apples-to-apples verification & benchmarking:
      * ``hf_ref``:    50-layer Full-KV cache with ``torch.cat`` + SDPA
      * ``hf_fast``:   50-layer pre-allocated static KV buffer + SDPA
      * ``hf_turbo``:  50-layer Full-KV with packed QKV/AdaLN, fused Triton kernels & optional CUDA Graphs
      * ``akv_ref``:   1-layer shared LastKV + 1-chunk local_prev (FP32 reference / differentiable training)
      * ``akv_fast``:  Pre-blended 1-chunk ``local_prev`` + zero-allocation tiled ``akv_video_attention``
      * ``akv_turbo``: Packed QKV/AdaLN + fused Triton kernels + ``b_tile`` micro-batching & optional CUDA Graphs
  - Direct loading from sharded safetensors directories or HuggingFace Hub via ``from_pretrained``
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from lastkv.cache.static_cache import AKVWorkspace
from lastkv.models.video_h3.hybrid_forcing import (
    ChunkCPConfig,
    HF_TEXT,
    HF_VIDEO,
    build_hf_dense_mask,
    gather_rows,
    heads_to_seq_a2a,
    local_rows,
    pad_rows,
    seq_to_heads_a2a,
)
from lastkv.models.video_h3.turbo_kernels import (
    AKVTurboWorkspace,
    akv_turbo_attention_bhsd_to_bsd,
    triton_bhsd_to_bsd,
    triton_gated_res_inplace,
    triton_gated_res_rmsnorm_adaln,
    triton_qkv_rmsnorm_rope_to_bhsd,
    triton_rmsnorm_adaln,
    triton_swiglu_chunk2,
)
from lastkv.ops.multi_zone_attn import akv_video_attention
from lastkv.ops.rope_gain import (
    fused_adaln_rmsnorm,
    fused_gated_residual_add,
    fused_qk_rmsnorm_rope_bhsd,
    fused_swiglu_chunk2,
)

H3_MODALITY_NUM = 3
VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2

VALID_HISTORY_ALIGN = ("none", "regain_k", "regain_k_scale_v")
VALID_PREV_MODES = ("blend", "own")
VALID_OLDER_MODES = ("shared", "drop")

H3_33B_CONFIG: dict[str, Any] = {
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "hidden_size": 5376,
    "num_layers": 50,
    "num_refiner_layers": 2,
    "ffn_dim": 14336,
    "in_channels": 24,
    "audio_in_channels": 32,
    "patch_size": [1, 2, 2],
    "text_dim": 5120,
    "freq_dim": 256,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 2688,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "qk_norm_eps": 1e-5,
    "final_norm_eps": 1e-5,
}

KEEP_IN_FP32_MODULES = (
    "proj_in",
    "audio_proj_in",
    "time_embedder",
    "proj_out",
    "audio_proj_out",
    "rope",
)


def _apply_rotary_emb(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate leading ``rotary_dim`` (96) channels; pass remaining 32 channels unchanged."""
    rotary_dim = cos.shape[-1]
    hidden_states_rotary = hidden_states[..., :rotary_dim]
    hidden_states_pass = hidden_states[..., rotary_dim:]

    cos_b = cos.to(hidden_states.dtype)[None, :, None, :]
    sin_b = sin.to(hidden_states.dtype)[None, :, None, :]
    x1, x2 = hidden_states_rotary.chunk(2, dim=-1)
    hidden_states_rotated = torch.cat((-x2, x1), dim=-1)
    hidden_states_rotary = hidden_states_rotary * cos_b + hidden_states_rotated * sin_b
    return torch.cat((hidden_states_rotary, hidden_states_pass), dim=-1).contiguous()


class Timesteps(nn.Module):
    def __init__(self, num_channels: int = 256, flip_sin_to_cos: bool = True, downscale_freq_shift: float = 0.0):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.num_channels // 2
        exponent = -math.log(10000.0) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
        )
        exponent = exponent / (half_dim - self.downscale_freq_shift)
        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.flip_sin_to_cos:
            emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
        return emb


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int, out_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, out_dim, bias=True)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class LastKVH3RotaryPosEmbed(nn.Module):
    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0):
        super().__init__()
        self.rope_freq_dim = rope_freq_dim
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(torch.float32)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
        freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class SwiGLUAct(nn.Module):
    """Exact match to SwiGLU ``FeedForward`` ``net[0]`` projection layout."""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj_out = self.proj(x)
        if not self.training and proj_out.is_cuda:
            return fused_swiglu_chunk2(proj_out)
        x1, x2 = proj_out.chunk(2, dim=-1)
        return x1 * F.silu(x2)


class LastKVH3FeedForward(nn.Module):
    def __init__(self, hidden_size: int, inner_dim: int, tp_size: int = 1, tp_group=None):
        super().__init__()
        assert inner_dim % tp_size == 0
        local_inner = inner_dim // tp_size
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.net = nn.ModuleList(
            [
                SwiGLUAct(hidden_size, local_inner),
                nn.Dropout(0.0),
                nn.Linear(local_inner, hidden_size, bias=False),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net[0](x)
        x = self.net[2](x)
        if self.tp_size > 1:
            dist.all_reduce(x, op=dist.ReduceOp.SUM, group=self.tp_group)
        return x


class LastKVH3AdaLayerNormModulation(nn.Module):
    def __init__(self, time_embed_dim: int, hidden_size: int, tp_size: int = 1, tp_rank: int = 0, tp_group=None):
        super().__init__()
        assert time_embed_dim % tp_size == 0
        self.hidden_size = hidden_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group
        self.local_in = time_embed_dim // tp_size
        self.linear = nn.Linear(self.local_in, 6 * hidden_size * H3_MODALITY_NUM, bias=(tp_rank == 0))

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = F.silu(temb).to(self.linear.weight.dtype)
        if self.tp_size > 1:
            start = self.tp_rank * self.local_in
            x = x[:, start : start + self.local_in]
            out = self.linear(x)
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
        else:
            out = self.linear(x)
        out = out.view(-1, 6 * self.hidden_size)
        return out.chunk(6, dim=-1)


class LastKVH3AdaLayerNormOut(nn.Module):
    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        shift, scale = self.linear(F.silu(temb).to(self.linear.weight.dtype)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )


@dataclass
class AKVHistory:
    k: torch.Tensor  # (B, S_hist, H_local, D) in ref, or (B, H_local, S_hist, D) in fast
    v: torch.Tensor  # (B, S_hist, H_local, D) in ref, or (B, H_local, S_hist, D) in fast
    cos: torch.Tensor | None = None  # (S_hist, rot_dim) when history_align != "none"
    sin: torch.Tensor | None = None  # (S_hist, rot_dim) when history_align != "none"
    bhsd: bool = False


class OwnHist(dict):
    """Mapping from ``own_layer_idx`` to per-layer post-RoPE :class:`AKVHistory`."""


@dataclass
class H3ForwardOutput:
    """Output container returned by :meth:`LastKVH3Model.forward_hybrid_forcing`."""

    sample: torch.Tensor
    audio_sample: torch.Tensor


def _validate_layer_layout(
    num_layers: int,
    history_source: int | None,
    own_layers: Sequence[int] | None,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Validate and resolve ``(source, own_layers_sorted, readers_sorted)``."""
    source = (num_layers - 1) if history_source is None else int(history_source)
    if source < 0 or source >= num_layers:
        raise ValueError(f"history_source={source} out of range [0, {num_layers - 1}]")
    own_list = [] if own_layers is None else [int(i) for i in own_layers]
    if len(set(own_list)) != len(own_list):
        raise ValueError(f"own_layers contains duplicates: {own_list}")
    own_set = set(own_list)
    for idx in own_set:
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"own_layers entry {idx} out of range [0, {num_layers - 1}]")
        if idx == source:
            raise ValueError(f"own_layers cannot contain history_source={source}")
    for above in range(source + 1, num_layers):
        if above not in own_set:
            raise ValueError(
                f"Layer {above} > history_source={source} must be in own_layers (got {sorted(own_set)})"
            )
    own_tuple = tuple(sorted(own_set))
    readers = tuple(i for i in range(source) if i not in own_set)
    return source, own_tuple, readers


@dataclass
class StaticKVBuffer:
    """Pre-allocated static KV buffer in ``(B, H_local, max_S, D)`` layout for zero-copy HF caching."""

    k: torch.Tensor
    v: torch.Tensor
    length: int = 0

    def append_bhsd(self, nk: torch.Tensor, nv: torch.Tensor) -> None:
        n = nk.shape[2]
        end = self.length + n
        self.k[:, :, self.length : end, :].copy_(nk)
        self.v[:, :, self.length : end, :].copy_(nv)
        self.length = end


@dataclass
class StaticAKVHistoryBuffer:
    """Pre-allocated static shared-history buffer for zero-copy ``is_akv=True`` rollout.

    Provides the same ``.k``, ``.v``, ``.cos``, ``.sin``, and ``.bhsd`` interface as
    :class:`AKVHistory` while appending new chunks in-place into pre-allocated storage.
    This removes the ``2x`` transient memory spike of ``torch.cat`` inside
    :meth:`LastKVH3Model.extend_cache` during long sequential rollouts.
    """

    k_buf: torch.Tensor
    v_buf: torch.Tensor
    cos_buf: torch.Tensor | None = None
    sin_buf: torch.Tensor | None = None
    length: int = 0
    bhsd: bool = True

    @property
    def max_seq_len(self) -> int:
        return int(self.k_buf.shape[2] if self.bhsd else self.k_buf.shape[1])

    @property
    def k(self) -> torch.Tensor:
        return self.k_buf[:, :, : self.length, :] if self.bhsd else self.k_buf[:, : self.length, :, :]

    @property
    def v(self) -> torch.Tensor:
        return self.v_buf[:, :, : self.length, :] if self.bhsd else self.v_buf[:, : self.length, :, :]

    @property
    def cos(self) -> torch.Tensor | None:
        return None if self.cos_buf is None else self.cos_buf[: self.length]

    @property
    def sin(self) -> torch.Tensor | None:
        return None if self.sin_buf is None else self.sin_buf[: self.length]

    def append(self, kh: AKVHistory) -> None:
        nk = kh.k
        nv = kh.v
        if bool(kh.bhsd) != bool(self.bhsd):
            nk = nk.transpose(1, 2)
            nv = nv.transpose(1, 2)
        n = int(nk.shape[2] if self.bhsd else nk.shape[1])
        end = self.length + n
        if end > self.max_seq_len:
            raise ValueError(
                f"StaticAKVHistoryBuffer overflow: length {self.length} + {n} > max_seq_len {self.max_seq_len}"
            )
        if self.bhsd:
            self.k_buf[:, :, self.length : end, :].copy_(nk)
            self.v_buf[:, :, self.length : end, :].copy_(nv)
        else:
            self.k_buf[:, self.length : end, :, :].copy_(nk)
            self.v_buf[:, self.length : end, :, :].copy_(nv)
        if self.cos_buf is not None and kh.cos is not None:
            self.cos_buf[self.length : end].copy_(kh.cos)
        if self.sin_buf is not None and kh.sin is not None:
            self.sin_buf[self.length : end].copy_(kh.sin)
        self.length = end


class LastKVH3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        heads: int,
        dim_head: int,
        qk_norm_eps: float = 1e-5,
        tp_size: int = 1,
        tp_group=None,
        is_akv_reader: bool = False,
        is_akv_source: bool = False,
        is_akv_own: bool = False,
        alpha_init_logit: float = -4.0,
        history_align: str = "regain_k_scale_v",
        v_scale_trainable: bool = True,
        local_prev: bool = True,
        prev_mode: str = "blend",
        older: str = "shared",
    ):
        super().__init__()
        assert heads % tp_size == 0
        if history_align not in VALID_HISTORY_ALIGN:
            raise ValueError(f"Invalid history_align={history_align!r}")
        if prev_mode not in VALID_PREV_MODES:
            raise ValueError(f"Invalid prev_mode={prev_mode!r}")
        if older not in VALID_OLDER_MODES:
            raise ValueError(f"Invalid older={older!r}")
        self.total_heads = heads
        self.heads = heads // tp_size
        self.head_dim = dim_head
        self.inner_dim = self.heads * dim_head
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.is_akv_reader = is_akv_reader
        self.is_akv_source = is_akv_source
        self.is_akv_own = is_akv_own
        self.history_align = history_align
        self.v_scale_trainable = bool(v_scale_trainable)
        self.local_prev = bool(local_prev)
        self.prev_mode = prev_mode
        self.older = older

        self.to_q = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, hidden_size, bias=False), nn.Dropout(0.0)])

        if is_akv_reader:
            if history_align == "regain_k_scale_v":
                if v_scale_trainable:
                    self.hist_v_log_scale = nn.Parameter(torch.zeros(self.heads))
                else:
                    self.register_buffer("hist_v_log_scale", torch.zeros(self.heads), persistent=True)
            if local_prev and prev_mode == "blend":
                self.hist_prev_alpha_logit = nn.Parameter(torch.full((self.heads,), float(alpha_init_logit)))
        self._cached_v_scale: torch.Tensor | None = None
        self._fused_qkv_w: torch.Tensor | None = None

    def invalidate_eval_caches(self) -> None:
        self._cached_v_scale = None
        self._fused_qkv_w = None

    def train(self, mode: bool = True):
        if mode:
            self.invalidate_eval_caches()
        return super().train(mode)

    def _project_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (not self.training) and self.tp_size > 1:
            if (
                self._fused_qkv_w is None
                or self._fused_qkv_w.device != self.to_q.weight.device
                or self._fused_qkv_w.dtype != self.to_q.weight.dtype
            ):
                self._fused_qkv_w = torch.cat(
                    (self.to_q.weight.detach(), self.to_k.weight.detach(), self.to_v.weight.detach()),
                    dim=0,
                ).contiguous()
            qkv = F.linear(hidden_states, self._fused_qkv_w)
            q, k, v = qkv.chunk(3, dim=-1)
            return (
                q.unflatten(-1, (self.heads, self.head_dim)),
                k.unflatten(-1, (self.heads, self.head_dim)),
                v.unflatten(-1, (self.heads, self.head_dim)),
            )
        return (
            self.to_q(hidden_states).unflatten(-1, (self.heads, self.head_dim)),
            self.to_k(hidden_states).unflatten(-1, (self.heads, self.head_dim)),
            self.to_v(hidden_states).unflatten(-1, (self.heads, self.head_dim)),
        )

    def get_v_scale_fp32(self) -> torch.Tensor:
        if self.training:
            return self.hist_v_log_scale.float().exp().contiguous()
        if self._cached_v_scale is None:
            self._cached_v_scale = self.hist_v_log_scale.detach().float().exp().contiguous()
        return self._cached_v_scale

    def forward_refiner(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.training:
            q_raw, k_raw, v = self._project_qkv(hidden_states)
            q = self.norm_q(q_raw)
            k = self.norm_k(k_raw)
        else:
            q = self.norm_q(self.to_q(hidden_states).unflatten(-1, (self.heads, -1)))
            k = self.norm_k(self.to_k(hidden_states).unflatten(-1, (self.heads, -1)))
            v = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        out = self.to_out[0](out.flatten(2, 3).type_as(q))
        if self.tp_size > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
        return out

    def forward_hf(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        kv_cache: tuple[torch.Tensor, torch.Tensor] | StaticKVBuffer | None = None,
        return_kv: bool = False,
        static_kv_mode: bool = False,
        attn_mask: Any = None,
    ):
        cos, sin = rotary_emb
        if static_kv_mode and not self.training and attn_mask is None:
            q_raw, k_raw, v = self._project_qkv(hidden_states)
            q_t, k_t, _ = fused_qk_rmsnorm_rope_bhsd(
                q_raw,
                k_raw,
                cos,
                sin,
                self.norm_q.weight,
                self.norm_k.weight,
                eps=self.norm_k.eps,
                return_k_dir=False,
            )
            v_t = v.transpose(1, 2)
            if kv_cache is None:
                out = F.scaled_dot_product_attention(q_t, k_t, v_t.contiguous()).transpose(1, 2)
            elif isinstance(kv_cache, StaticKVBuffer):
                s_hist = kv_cache.length
                s_curr = k_t.shape[2]
                kv_cache.k[:, :, s_hist : s_hist + s_curr, :].copy_(k_t)
                kv_cache.v[:, :, s_hist : s_hist + s_curr, :].copy_(v_t)
                out = F.scaled_dot_product_attention(
                    q_t,
                    kv_cache.k[:, :, : s_hist + s_curr, :],
                    kv_cache.v[:, :, : s_hist + s_curr, :],
                ).transpose(1, 2)
            else:
                key_all = torch.cat([kv_cache[0].transpose(1, 2), k_t], dim=2)
                val_all = torch.cat([kv_cache[1].transpose(1, 2), v_t], dim=2)
                out = F.scaled_dot_product_attention(q_t, key_all, val_all).transpose(1, 2)
            out = self.to_out[0](out.flatten(2, 3).type_as(q_t))
            if self.tp_size > 1:
                dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
            if return_kv:
                return out, k_t.transpose(1, 2), v
            return out

        q = self.norm_q(self.to_q(hidden_states).unflatten(-1, (self.heads, -1)))
        k = self.norm_k(self.to_k(hidden_states).unflatten(-1, (self.heads, -1)))
        v = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))
        q = _apply_rotary_emb(q, cos, sin)
        k = _apply_rotary_emb(k, cos, sin)

        if kv_cache is None:
            if attn_mask is None or isinstance(attn_mask, torch.Tensor):
                out = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=attn_mask,
                ).transpose(1, 2)
            else:
                from torch.nn.attention.flex_attention import flex_attention

                s_orig = q.shape[1]
                s_pad = int(attn_mask.seq_lengths[0])
                q_f = pad_rows(q, s_pad, dim=1).transpose(1, 2)
                k_f = pad_rows(k, s_pad, dim=1).transpose(1, 2)
                v_f = pad_rows(v, s_pad, dim=1).transpose(1, 2)
                out = flex_attention(q_f, k_f, v_f, block_mask=attn_mask).transpose(1, 2)[:, :s_orig]
        elif static_kv_mode and isinstance(kv_cache, StaticKVBuffer):
            q_t = q.transpose(1, 2).contiguous()
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)
            s_hist = kv_cache.length
            s_curr = k_t.shape[2]
            kv_cache.k[:, :, s_hist : s_hist + s_curr, :].copy_(k_t)
            kv_cache.v[:, :, s_hist : s_hist + s_curr, :].copy_(v_t)
            out = F.scaled_dot_product_attention(
                q_t,
                kv_cache.k[:, :, : s_hist + s_curr, :],
                kv_cache.v[:, :, : s_hist + s_curr, :],
            ).transpose(1, 2)
        else:
            key_all = torch.cat([kv_cache[0], k], dim=1)
            val_all = torch.cat([kv_cache[1], v], dim=1)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), key_all.transpose(1, 2), val_all.transpose(1, 2)
            ).transpose(1, 2)
        out = self.to_out[0](out.flatten(2, 3).type_as(q))
        if self.tp_size > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
        if return_kv:
            return out, k, v
        return out

    def _akv_history_kv_ref(
        self,
        history: AKVHistory | None,
        prev_kv: tuple[torch.Tensor, torch.Tensor] | None,
        q_dtype: torch.dtype,
        *,
        sink_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        head_offset: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Exact FP32 reference history reconstruction supporting alignment, prev, sink, and older policy."""
        if history is None:
            return None, None
        if self.is_akv_own:
            return history.k.to(q_dtype), history.v.to(q_dtype)

        wide = torch.float32 if q_dtype in (torch.bfloat16, torch.float16) else q_dtype
        s_hist = int(history.k.shape[1])
        heads = int(history.v.shape[2])

        if self.history_align == "none":
            hk = history.k.to(wide)
            hv = history.v.to(wide)
        else:
            if history.cos is None or history.sin is None:
                raise ValueError("Aligned history requires stored RoPE (cos, sin)")
            gain = self.norm_k.weight.to(wide)
            hk = _apply_rotary_emb(history.k.to(wide) * gain, history.cos, history.sin).to(wide)
            if self.history_align == "regain_k_scale_v" and hasattr(self, "hist_v_log_scale"):
                log_scale = self.hist_v_log_scale[head_offset : head_offset + heads].to(wide)
                scale = log_scale.exp().view(1, 1, -1, 1)
                hv = history.v.to(wide) * scale
            else:
                hv = history.v.to(wide)

        if prev_kv is not None:
            prev_k, prev_v = prev_kv
            n = int(prev_k.shape[1])
            if n < 1 or n > s_hist:
                raise ValueError(f"Invalid prev length n={n} for history length s_hist={s_hist}")
            ns = 0
            if sink_kv is not None:
                ns = int(sink_kv[0].shape[1])
                if ns < 1 or ns + n > s_hist:
                    raise ValueError(f"Invalid sink length ns={ns} + prev n={n} > history length s_hist={s_hist}")

            if self.prev_mode == "blend":
                alpha = torch.sigmoid(
                    self.hist_prev_alpha_logit[head_offset : head_offset + heads].to(wide)
                ).view(1, 1, -1, 1)
                k_prev = alpha * hk[:, s_hist - n :] + (1.0 - alpha) * prev_k.to(wide)
                v_prev = alpha * hv[:, s_hist - n :] + (1.0 - alpha) * prev_v.to(wide)
            else:
                k_prev = prev_k.to(wide)
                v_prev = prev_v.to(wide)

            parts_k: list[torch.Tensor] = []
            parts_v: list[torch.Tensor] = []
            if sink_kv is not None:
                parts_k.append(sink_kv[0].to(wide))
                parts_v.append(sink_kv[1].to(wide))
            if self.older == "shared" and (s_hist - n) > ns:
                parts_k.append(hk[:, ns : s_hist - n])
                parts_v.append(hv[:, ns : s_hist - n])
            parts_k.append(k_prev)
            parts_v.append(v_prev)

            hk = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=1)
            hv = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=1)

        return hk.to(q_dtype), hv.to(q_dtype)

    def forward_akv(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        history: AKVHistory | None = None,
        prev_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        fast_mode: bool = False,
        workspace: AKVWorkspace | None = None,
        sink_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        chunk_cp: ChunkCPConfig | None = None,
    ):
        cos, sin = rotary_emb
        need_dir = self.is_akv_source and return_kv and (self.history_align != "none")
        cp_size = 1 if chunk_cp is None else int(chunk_cp.cp_size)
        cp_group = None if chunk_cp is None else chunk_cp.group
        head_offset = 0 if chunk_cp is None else int(chunk_cp.head_offset)

        if fast_mode and not self.training and cp_size == 1 and sink_kv is None and not self.is_akv_own:
            q_raw, k_raw, v = self._project_qkv(hidden_states)
            q_t, k_t, k_dir = fused_qk_rmsnorm_rope_bhsd(
                q_raw,
                k_raw,
                cos,
                sin,
                self.norm_q.weight,
                self.norm_k.weight,
                eps=self.norm_k.eps,
                return_k_dir=need_dir,
            )
            v_t = v.transpose(1, 2).contiguous()
            s_hist = 0 if history is None else int(history.k.shape[2])
            if s_hist == 0:
                out = F.scaled_dot_product_attention(q_t, k_t, v_t).transpose(1, 2)
            else:
                if prev_kv is not None:
                    n_prev = int(prev_kv[0].shape[2])
                    s_old = s_hist - n_prev
                    k_old = history.k[:, :, :s_old, :] if s_old > 0 else None
                    v_old = history.v[:, :, :s_old, :] if s_old > 0 else None
                    cos_old = history.cos[:s_old] if s_old > 0 else None
                    sin_old = history.sin[:s_old] if s_old > 0 else None
                    k_prev_t, v_prev_t = prev_kv
                    v_scale = self.get_v_scale_fp32() if (s_old > 0 and self.is_akv_reader) else None
                else:
                    k_old, v_old = history.k, history.v
                    cos_old, sin_old = history.cos, history.sin
                    k_prev_t, v_prev_t = None, None
                    v_scale = self.get_v_scale_fp32() if self.is_akv_reader else None

                out = akv_video_attention(
                    q_t,
                    k_t,
                    v_t,
                    k_old_bhsd=k_old,
                    v_old_bhsd=v_old,
                    cos_old=cos_old,
                    sin_old=sin_old,
                    gain=self.norm_k.weight,
                    v_scale=v_scale,
                    k_prev_bhsd=k_prev_t,
                    v_prev_bhsd=v_prev_t,
                    workspace=workspace,
                ).transpose(1, 2)

            out = self.to_out[0](out.flatten(2, 3).type_as(q_t))
            if self.tp_size > 1:
                dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
            if return_kv:
                return out, (k_dir if k_dir is not None else k_t.transpose(1, 2)), v
            return out

        q = self.norm_q(self.to_q(hidden_states).unflatten(-1, (self.heads, -1)))
        k_raw = self.to_k(hidden_states).unflatten(-1, (self.heads, -1))
        v = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))

        k_dir = F.rms_norm(k_raw, (k_raw.shape[-1],), eps=self.norm_k.eps) if need_dir else None
        k = self.norm_k(k_raw)

        q = _apply_rotary_emb(q, cos, sin)
        k = _apply_rotary_emb(k, cos, sin)

        if cp_size > 1:
            real_rows = int(chunk_cp.rows)
            q = seq_to_heads_a2a(q, cp_group, cp_size=cp_size)
            k = seq_to_heads_a2a(k, cp_group, cp_size=cp_size)[:, :real_rows]
            v = seq_to_heads_a2a(v, cp_group, cp_size=cp_size)[:, :real_rows]
            if k_dir is not None:
                k_dir = seq_to_heads_a2a(k_dir, cp_group, cp_size=cp_size)[:, :real_rows]

        s_hist_any = (
            0
            if history is None
            else int(history.k.shape[2] if getattr(history, "bhsd", False) else history.k.shape[1])
        )
        if s_hist_any == 0:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
        elif fast_mode and cp_size == 1 and sink_kv is None and not self.is_akv_own:
            q_t = q.transpose(1, 2).contiguous()
            k_t = k.transpose(1, 2).contiguous()
            v_t = v.transpose(1, 2).contiguous()
            s_hist = int(history.k.shape[2])
            if prev_kv is not None:
                n_prev = int(prev_kv[0].shape[2])
                s_old = s_hist - n_prev
                k_old = history.k[:, :, :s_old, :] if s_old > 0 else None
                v_old = history.v[:, :, :s_old, :] if s_old > 0 else None
                cos_old = history.cos[:s_old] if s_old > 0 else None
                sin_old = history.sin[:s_old] if s_old > 0 else None
                k_prev_t, v_prev_t = prev_kv
                v_scale = self.get_v_scale_fp32() if (s_old > 0 and self.is_akv_reader) else None
            else:
                k_old, v_old = history.k, history.v
                cos_old, sin_old = history.cos, history.sin
                k_prev_t, v_prev_t = None, None
                v_scale = self.get_v_scale_fp32() if self.is_akv_reader else None

            out = akv_video_attention(
                q_t,
                k_t,
                v_t,
                k_old_bhsd=k_old,
                v_old_bhsd=v_old,
                cos_old=cos_old,
                sin_old=sin_old,
                gain=self.norm_k.weight,
                v_scale=v_scale,
                k_prev_bhsd=k_prev_t,
                v_prev_bhsd=v_prev_t,
                workspace=workspace,
            ).transpose(1, 2)
        else:
            hist_k, hist_v = self._akv_history_kv_ref(
                history, prev_kv, q.dtype, sink_kv=sink_kv, head_offset=head_offset
            )
            key_all = torch.cat([hist_k, k], dim=1)
            val_all = torch.cat([hist_v, v], dim=1)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), key_all.transpose(1, 2), val_all.transpose(1, 2)
            ).transpose(1, 2)

        if cp_size > 1:
            out = heads_to_seq_a2a(out, cp_group)

        out = self.to_out[0](out.flatten(2, 3).type_as(q))
        if self.tp_size > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
        if return_kv:
            return out, (k_dir if k_dir is not None else k), v
        return out


class LastKVH3TokenRefinerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
        tp_size: int = 1,
        tp_group=None,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = LastKVH3Attention(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            qk_norm_eps,
            tp_size=tp_size,
            tp_group=tp_group,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = LastKVH3FeedForward(hidden_size, ffn_dim, tp_size=tp_size, tp_group=tp_group)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn.forward_refiner(self.norm1(hidden_states))
        hidden_states = hidden_states + self.ff(self.norm2(hidden_states))
        return hidden_states


class LastKVH3TokenRefiner(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        num_layers: int,
        norm_eps: float,
        qk_norm_eps: float,
        final_norm_eps: float,
        tp_size: int = 1,
        tp_group=None,
    ):
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                LastKVH3TokenRefinerBlock(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_dim,
                    norm_eps,
                    qk_norm_eps,
                    tp_size=tp_size,
                    tp_group=tp_group,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=final_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class LastKVH3TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        time_embed_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group=None,
        is_akv_reader: bool = False,
        is_akv_source: bool = False,
        is_akv_own: bool = False,
        alpha_init_logit: float = -4.0,
        history_align: str = "regain_k_scale_v",
        v_scale_trainable: bool = True,
        local_prev: bool = True,
        prev_mode: str = "blend",
        older: str = "shared",
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = LastKVH3Attention(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            qk_norm_eps,
            tp_size=tp_size,
            tp_group=tp_group,
            is_akv_reader=is_akv_reader,
            is_akv_source=is_akv_source,
            is_akv_own=is_akv_own,
            alpha_init_logit=alpha_init_logit,
            history_align=history_align,
            v_scale_trainable=v_scale_trainable,
            local_prev=local_prev,
            prev_mode=prev_mode,
            older=older,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = LastKVH3FeedForward(hidden_size, ffn_dim, tp_size=tp_size, tp_group=tp_group)
        self.adaln_proj = LastKVH3AdaLayerNormModulation(
            time_embed_dim, hidden_size, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group
        )

    def forward_hf(
        self,
        hidden_states,
        temb,
        adaln_indices,
        rotary_emb,
        kv_cache=None,
        return_kv=False,
        static_kv_mode=False,
        precomputed_adaln=None,
        attn_mask=None,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            precomputed_adaln if precomputed_adaln is not None else self.adaln_proj(temb)
        )

        use_fused = static_kv_mode and not self.training and attn_mask is None
        residual = hidden_states
        if use_fused:
            norm_h = fused_adaln_rmsnorm(
                hidden_states, self.norm1.weight, scale_msa, shift_msa, adaln_indices, eps=self.norm1.eps
            )
        else:
            norm_h = self.norm1(hidden_states)
            norm_h = norm_h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        attn_res = self.attn.forward_hf(
            norm_h,
            rotary_emb,
            kv_cache=kv_cache,
            return_kv=return_kv,
            static_kv_mode=static_kv_mode,
            attn_mask=attn_mask,
        )
        if return_kv:
            attn_out, key, val = attn_res
        else:
            attn_out = attn_res
        if use_fused:
            hidden_states = fused_gated_residual_add(residual, attn_out, gate_msa, adaln_indices)
        else:
            hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_out

        residual = hidden_states
        if use_fused:
            norm_h = fused_adaln_rmsnorm(
                hidden_states, self.norm2.weight, scale_mlp, shift_mlp, adaln_indices, eps=self.norm2.eps
            )
            hidden_states = fused_gated_residual_add(residual, self.ff(norm_h), gate_mlp, adaln_indices)
        else:
            norm_h = self.norm2(hidden_states)
            norm_h = norm_h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
            hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * self.ff(norm_h)
        if return_kv:
            return hidden_states, key, val
        return hidden_states

    def forward_akv(
        self,
        hidden_states,
        temb,
        adaln_indices,
        rotary_emb,
        history=None,
        prev_kv=None,
        return_kv=False,
        fast_mode=False,
        workspace=None,
        precomputed_adaln=None,
        sink_kv=None,
        chunk_cp: ChunkCPConfig | None = None,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            precomputed_adaln if precomputed_adaln is not None else self.adaln_proj(temb)
        )

        use_fused = fast_mode and not self.training and (chunk_cp is None or chunk_cp.cp_size == 1)
        residual = hidden_states
        if use_fused:
            norm_h = fused_adaln_rmsnorm(
                hidden_states, self.norm1.weight, scale_msa, shift_msa, adaln_indices, eps=self.norm1.eps
            )
        else:
            norm_h = self.norm1(hidden_states)
            norm_h = norm_h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        attn_res = self.attn.forward_akv(
            norm_h,
            rotary_emb,
            history=history,
            prev_kv=prev_kv,
            return_kv=return_kv,
            fast_mode=fast_mode,
            workspace=workspace,
            sink_kv=sink_kv,
            chunk_cp=chunk_cp,
        )
        if return_kv:
            attn_out, key, val = attn_res
        else:
            attn_out = attn_res
        if use_fused:
            hidden_states = fused_gated_residual_add(residual, attn_out, gate_msa, adaln_indices)
        else:
            hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_out

        residual = hidden_states
        if use_fused:
            norm_h = fused_adaln_rmsnorm(
                hidden_states, self.norm2.weight, scale_mlp, shift_mlp, adaln_indices, eps=self.norm2.eps
            )
            hidden_states = fused_gated_residual_add(residual, self.ff(norm_h), gate_mlp, adaln_indices)
        else:
            norm_h = self.norm2(hidden_states)
            norm_h = norm_h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
            hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * self.ff(norm_h)
        if return_kv:
            return hidden_states, key, val
        return hidden_states


class LastKVH3Model(nn.Module):
    """Exact standalone LastKV-H3 (33.12B) supporting Full-KV Baseline and AKV (LastKV) variants."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        is_akv: bool = False,
        alpha_init_logit: float = -4.0,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group=None,
        history_align: str = "regain_k_scale_v",
        v_scale_trainable: bool = True,
        local_prev: bool = True,
        prev_mode: str = "blend",
        local_sink: bool = False,
        older: str = "shared",
        history_source: int | None = None,
        own_layers: Sequence[int] = (),
    ):
        super().__init__()
        cfg = dict(H3_33B_CONFIG)
        if config is not None:
            cfg.update({k: v for k, v in config.items() if not k.startswith("_")})
        self.config = cfg
        self.is_akv = bool(is_akv)
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group
        self.history_align = str(history_align)
        self.v_scale_trainable = bool(v_scale_trainable)
        self.local_prev = bool(local_prev)
        self.prev_mode = str(prev_mode)
        self.local_sink = bool(local_sink)
        self.older = str(older)
        if self.local_sink and not self.local_prev:
            raise ValueError("local_sink=True requires local_prev=True")
        if self.older == "drop" and not self.local_prev:
            raise ValueError("older='drop' requires local_prev=True")

        num_layers = int(cfg["num_layers"])
        self.num_layers = num_layers
        if self.is_akv:
            src, own_tuple, readers = _validate_layer_layout(num_layers, history_source, own_layers)
            self.history_source = src
            self.own_layers = own_tuple
            self.own_layers_set = frozenset(own_tuple)
            self.readers = readers
            self.reader_pos = {idx: pos for pos, idx in enumerate(readers)}
        else:
            self.history_source = num_layers - 1
            self.own_layers = ()
            self.own_layers_set = frozenset()
            self.readers = ()
            self.reader_pos = {}

        hidden_size = int(cfg["hidden_size"])
        num_heads = int(cfg["num_attention_heads"])
        head_dim = int(cfg["attention_head_dim"])
        ffn_dim = int(cfg["ffn_dim"])
        in_channels = int(cfg["in_channels"])
        audio_in_channels = int(cfg["audio_in_channels"])
        patch_size = tuple(cfg["patch_size"])
        text_dim = int(cfg["text_dim"])
        freq_dim = int(cfg["freq_dim"])
        time_embed_hidden_dim = int(cfg["time_embed_hidden_dim"])
        time_embed_dim = int(cfg["time_embed_dim"])
        rope_freq_dim = int(cfg["rope_freq_dim"])
        rope_theta = float(cfg["rope_theta"])
        norm_eps = float(cfg["norm_eps"])
        qk_norm_eps = float(cfg["qk_norm_eps"])
        final_norm_eps = float(cfg["final_norm_eps"])

        video_patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]

        self.proj_in = nn.Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(audio_in_channels, hidden_size, bias=True)
        self.context_embedder = nn.Linear(text_dim, hidden_size, bias=True)

        self.time_proj = Timesteps(num_channels=freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0.0)
        self.time_embedder = TimestepEmbedding(
            in_channels=freq_dim, time_embed_dim=time_embed_hidden_dim, out_dim=time_embed_dim
        )
        self.rope = LastKVH3RotaryPosEmbed(rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)
        self.token_refiner = LastKVH3TokenRefiner(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            attention_head_dim=head_dim,
            ffn_dim=ffn_dim,
            num_layers=int(cfg["num_refiner_layers"]),
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
            tp_size=tp_size,
            tp_group=tp_group,
        )

        self.transformer_blocks = nn.ModuleList(
            [
                LastKVH3TransformerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_heads,
                    attention_head_dim=head_dim,
                    ffn_dim=ffn_dim,
                    time_embed_dim=time_embed_dim,
                    norm_eps=norm_eps,
                    qk_norm_eps=qk_norm_eps,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    tp_group=tp_group,
                    is_akv_reader=(self.is_akv and i in self.reader_pos),
                    is_akv_source=(self.is_akv and i == self.history_source),
                    is_akv_own=(self.is_akv and i in self.own_layers_set),
                    alpha_init_logit=alpha_init_logit,
                    history_align=self.history_align,
                    v_scale_trainable=self.v_scale_trainable,
                    local_prev=self.local_prev,
                    prev_mode=self.prev_mode,
                    older=self.older,
                )
                for i in range(num_layers)
            ]
        )

        self.norm_out = LastKVH3AdaLayerNormOut(
            hidden_size=hidden_size, time_embed_dim=time_embed_dim, eps=final_norm_eps
        )
        self.proj_out = nn.Linear(hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(hidden_size, audio_in_channels, bias=True)
        self.akv_workspace = AKVWorkspace(tile_s=min(16384 * max(1, int(tp_size)), 65536))
        self.turbo_workspace = AKVTurboWorkspace(tile_s=min(16384 * max(1, int(tp_size)), 131072))
        self._turbo_prepared: bool = False
        self._all_adaln_w: torch.Tensor | None = None
        self._all_adaln_b: torch.Tensor | None = None
        self._turbo_cg_cache: dict[tuple, Any] = {}
        self.gradient_checkpointing: bool = False

    @property
    def _can_use_akv_fast(self) -> bool:
        return bool(
            self.is_akv
            and self.history_align == "regain_k_scale_v"
            and self.local_prev
            and self.prev_mode == "blend"
            and (not self.local_sink)
            and self.older == "shared"
            and len(self.own_layers) == 0
            and self.history_source == self.num_layers - 1
        )

    @torch.no_grad()
    def attach_v_scale(self, v_log_scale: torch.Tensor) -> None:
        """Populate per-reader ``hist_v_log_scale`` from a ``(num_layers, num_heads)`` calibration table."""
        if not self.is_akv or self.history_align != "regain_k_scale_v":
            return
        table = v_log_scale.to(torch.float64)
        if table.ndim != 2 or table.shape[0] != self.num_layers:
            raise ValueError(f"Expected v_log_scale shape ({self.num_layers}, num_heads), got {tuple(table.shape)}")
        shifted = table - table[self.history_source : self.history_source + 1]
        for layer_idx in self.readers:
            attn = self.transformer_blocks[layer_idx].attn
            if not hasattr(attn, "hist_v_log_scale"):
                continue
            target = attn.hist_v_log_scale
            row = shifted[layer_idx]
            if self.tp_size > 1:
                chunk = row.shape[0] // self.tp_size
                row = row[self.tp_rank * chunk : (self.tp_rank + 1) * chunk]
            target.copy_(row.to(device=target.device, dtype=target.dtype))
            attn.invalidate_eval_caches()

    @torch.no_grad()
    def attach_prev_alpha(self, init_logit: float) -> None:
        """Initialize per-reader ``hist_prev_alpha_logit`` to a scalar logit."""
        if not self.is_akv or not (self.local_prev and self.prev_mode == "blend"):
            return
        for layer_idx in self.readers:
            attn = self.transformer_blocks[layer_idx].attn
            if hasattr(attn, "hist_prev_alpha_logit"):
                attn.hist_prev_alpha_logit.fill_(float(init_logit))
                attn.invalidate_eval_caches()

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def allocate_hf_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[StaticKVBuffer]:
        """Pre-allocate 50-layer static Full-KV buffers in ``(B, H_local, max_seq_len, D)`` layout."""
        attn0 = self.transformer_blocks[0].attn
        dev = attn0.to_q.weight.device if device is None else torch.device(device)
        dt = attn0.to_q.weight.dtype if dtype is None else dtype
        heads = attn0.heads
        head_dim = attn0.head_dim
        return [
            StaticKVBuffer(
                k=torch.empty((batch_size, heads, int(max_seq_len), head_dim), device=dev, dtype=dt),
                v=torch.empty((batch_size, heads, int(max_seq_len), head_dim), device=dev, dtype=dt),
                length=0,
            )
            for _ in range(self.num_layers)
        ]

    def allocate_akv_static_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        *,
        bhsd: bool | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[Any]:
        """Pre-allocate a zero-copy :class:`StaticAKVHistoryBuffer` cache for ``is_akv=True`` rollout.

        Pass the returned cache to :meth:`forward_cached` and :meth:`extend_cache` to append
        each newly committed chunk in-place without ``torch.cat`` reallocation.
        """
        if not self.is_akv:
            raise ValueError("allocate_akv_static_cache requires is_akv=True; use allocate_hf_cache for Full-KV.")
        attn0 = self.transformer_blocks[0].attn
        dev = attn0.to_q.weight.device if device is None else torch.device(device)
        dt = attn0.to_q.weight.dtype if dtype is None else dtype
        heads = attn0.heads
        head_dim = attn0.head_dim
        use_bhsd = self._can_use_akv_fast if bhsd is None else bool(bhsd)
        shape = (
            (batch_size, heads, int(max_seq_len), head_dim)
            if use_bhsd
            else (batch_size, int(max_seq_len), heads, head_dim)
        )
        rot_dim = 6 * int(self.config["rope_freq_dim"])
        need_rope = self.history_align != "none"
        hist_buf = StaticAKVHistoryBuffer(
            k_buf=torch.empty(shape, device=dev, dtype=dt),
            v_buf=torch.empty(shape, device=dev, dtype=dt),
            cos_buf=torch.empty((int(max_seq_len), rot_dim), device=dev, dtype=torch.float32) if need_rope else None,
            sin_buf=torch.empty((int(max_seq_len), rot_dim), device=dev, dtype=torch.float32) if need_rope else None,
            length=0,
            bhsd=use_bhsd,
        )
        own_bufs: OwnHist | None = None
        if self.own_layers:
            own_shape = (batch_size, int(max_seq_len), heads, head_dim)
            own_bufs = OwnHist(
                {
                    idx: StaticAKVHistoryBuffer(
                        k_buf=torch.empty(own_shape, device=dev, dtype=dt),
                        v_buf=torch.empty(own_shape, device=dev, dtype=dt),
                        cos_buf=None,
                        sin_buf=None,
                        length=0,
                        bhsd=False,
                    )
                    for idx in self.own_layers
                }
            )
        return self._pack_akv_cache(hist_buf, None, None, own_bufs)

    @classmethod
    def build_fast_on_device(
        cls,
        device: torch.device | str,
        *,
        is_akv: bool = False,
        config: dict[str, Any] | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group=None,
        seed: int = 42,
        init_std: float = 0.02,
        dtype: torch.dtype = torch.bfloat16,
        alpha_init_logit: float = -4.0,
        history_align: str = "regain_k_scale_v",
        v_scale_trainable: bool = True,
        local_prev: bool = True,
        prev_mode: str = "blend",
        local_sink: bool = False,
        older: str = "shared",
        history_source: int | None = None,
        own_layers: Sequence[int] = (),
    ) -> "LastKVH3Model":
        """Instantiate directly on target device in mixed precision without CPU peak RAM."""
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            with torch.device("meta"):
                model = cls(
                    config=config,
                    is_akv=is_akv,
                    alpha_init_logit=alpha_init_logit,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    tp_group=tp_group,
                    history_align=history_align,
                    v_scale_trainable=v_scale_trainable,
                    local_prev=local_prev,
                    prev_mode=prev_mode,
                    local_sink=local_sink,
                    older=older,
                    history_source=history_source,
                    own_layers=own_layers,
                )
        finally:
            torch.set_default_dtype(prev_dtype)

        model.to_empty(device=device)
        rope_freq_dim = model.rope.rope_freq_dim
        rope_theta = float(model.config["rope_theta"])
        model.rope.inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32, device=device) / (2 * rope_freq_dim))
        )

        for name, param in model.named_parameters():
            if any(tag in name for tag in KEEP_IN_FP32_MODULES):
                param.data = param.data.float()

        gen = torch.Generator(device=device).manual_seed(seed + tp_rank)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "hist_v_log_scale" in name:
                    param.uniform_(-0.3, 0.3, generator=gen)
                elif "hist_prev_alpha_logit" in name:
                    param.fill_(float(alpha_init_logit))
                elif "norm" in name and param.ndim == 1:
                    param.fill_(1.0)
                elif param.ndim == 1:
                    param.zero_()
                else:
                    param.normal_(0.0, init_std, generator=gen)
            for name, buf in model.named_buffers():
                if "hist_v_log_scale" in name:
                    buf.zero_()
        model.eval()
        return model

    def load_diffusers_shards(
        self,
        export_dir: str,
        device: torch.device | str,
        *,
        allow_missing_akv_params: bool = True,
    ) -> None:
        """Load sharded safetensors weights (supports root or ``transformer/`` subdir and ``tp_size>=1``).

        When ``allow_missing_akv_params=True``, a Full-KV base checkpoint can be loaded directly into
        an ``is_akv=True`` model (leaving ``hist_v_log_scale`` and ``hist_prev_alpha_logit`` at their
        initialized/calibrated values) while still verifying all base transformer keys.
        """
        from safetensors.torch import load_file

        weights_dir = export_dir
        sub_dir = os.path.join(export_dir, "transformer")
        if os.path.isdir(sub_dir) and any(
            f.endswith(".safetensors") or f.endswith(".safetensors.index.json")
            for f in os.listdir(sub_dir)
        ):
            weights_dir = sub_dir

        shards: list[str] = []
        for idx_name in ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"):
            index_path = os.path.join(weights_dir, idx_name)
            if os.path.isfile(index_path):
                with open(index_path, "r", encoding="utf-8") as fh:
                    wmap = json.load(fh)["weight_map"]
                shards = sorted(set(wmap.values()))
                break
        if not shards:
            shards = [f for f in sorted(os.listdir(weights_dir)) if f.endswith(".safetensors")]
        if not shards:
            raise FileNotFoundError(f"No .safetensors weight files found in {weights_dir}")
        params: dict[str, torch.Tensor] = dict(self.named_parameters())
        for bname, buf in self.named_buffers():
            if "hist_v_log_scale" in bname:
                params[bname] = buf

        tp_s = self.tp_size
        tp_r = self.tp_rank
        loaded: set[str] = set()

        with torch.no_grad():
            for shard in shards:
                sd = load_file(os.path.join(weights_dir, shard), device="cpu")
                for k, v in sd.items():
                    if k not in params:
                        continue
                    p = params[k]
                    if tp_s == 1:
                        p.copy_(v.to(device=device, dtype=p.dtype))
                    else:
                        if any(tag in k for tag in (".attn.to_q.", ".attn.to_k.", ".attn.to_v.")):
                            chunk = v.shape[0] // tp_s
                            p.copy_(v[tp_r * chunk : (tp_r + 1) * chunk].to(device=device, dtype=p.dtype))
                        elif ".attn.to_out.0." in k:
                            chunk = v.shape[1] // tp_s
                            p.copy_(v[:, tp_r * chunk : (tp_r + 1) * chunk].to(device=device, dtype=p.dtype))
                        elif any(tag in k for tag in (".attn.hist_v_log_scale", ".attn.hist_prev_alpha_logit")):
                            chunk = v.shape[0] // tp_s
                            p.copy_(v[tp_r * chunk : (tp_r + 1) * chunk].to(device=device, dtype=p.dtype))
                        elif ".ff.net.0.proj." in k:
                            x1, x2 = v.chunk(2, dim=0)
                            c = x1.shape[0] // tp_s
                            s = torch.cat([x1[tp_r * c : (tp_r + 1) * c], x2[tp_r * c : (tp_r + 1) * c]], dim=0)
                            p.copy_(s.to(device=device, dtype=p.dtype))
                        elif ".ff.net.2." in k:
                            chunk = v.shape[1] // tp_s
                            p.copy_(v[:, tp_r * chunk : (tp_r + 1) * chunk].to(device=device, dtype=p.dtype))
                        elif ".adaln_proj.linear.weight" in k:
                            chunk = v.shape[1] // tp_s
                            p.copy_(v[:, tp_r * chunk : (tp_r + 1) * chunk].to(device=device, dtype=p.dtype))
                        elif ".adaln_proj.linear.bias" in k:
                            if tp_r == 0:
                                p.copy_(v.to(device=device, dtype=p.dtype))
                        else:
                            p.copy_(v.to(device=device, dtype=p.dtype))
                    loaded.add(k)
                del sd

        missing = set(params.keys()) - loaded
        if allow_missing_akv_params and self.is_akv:
            missing = {
                k
                for k in missing
                if not any(tag in k for tag in (".attn.hist_v_log_scale", ".attn.hist_prev_alpha_logit"))
            }
        if tp_r != 0:
            missing = {k for k in missing if not k.endswith(".adaln_proj.linear.bias")}
        if missing:
            raise RuntimeError(f"Checkpoint load incomplete: {len(missing)} keys missing, e.g. {sorted(missing)[:3]}")
        for blk in self.transformer_blocks:
            blk.attn.invalidate_eval_caches()
        self._turbo_prepared = False
        self._all_adaln_w = None
        self._all_adaln_b = None
        self._turbo_cg_cache.clear()

    def train(self, mode: bool = True) -> "LastKVH3Model":
        if mode and self._turbo_prepared:
            self.unprepare_turbo()
        return super().train(mode)

    @torch.no_grad()
    def prepare_turbo(self) -> None:
        """Zero-extra-VRAM weight packing for ``akv_turbo`` and ``hf_turbo`` inference.

        1. Packs ``[to_q; to_k; to_v]`` per block into one contiguous ``qkv_weight``
           (re-pointing ``to_q/to_k/to_v.weight`` to zero-copy views).
        2. Packs all blocks' ``adaln_proj.linear`` weights into one contiguous ``_all_adaln_w``
           (staging via CPU RAM when GPU headroom is tight), cutting L GEMMs + L NCCL
           all_reduces down to 1 GEMM + 1 all_reduce.
        """
        if self._turbo_prepared:
            return
        dev = next(self.parameters()).device
        dt = self.transformer_blocks[0].attn.to_q.weight.dtype

        for blk in self.transformer_blocks:
            attn = blk.attn
            inner = attn.inner_dim
            qkv_w = torch.cat(
                [attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data], dim=0
            ).contiguous()
            attn.qkv_weight = qkv_w
            attn.to_q.weight = nn.Parameter(qkv_w[0:inner], requires_grad=False)
            attn.to_k.weight = nn.Parameter(qkv_w[inner : 2 * inner], requires_grad=False)
            attn.to_v.weight = nn.Parameter(qkv_w[2 * inner : 3 * inner], requires_grad=False)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        num_layers = len(self.transformer_blocks)
        row_dim = self.transformer_blocks[0].adaln_proj.linear.weight.shape[0]
        in_dim = self.transformer_blocks[0].adaln_proj.linear.weight.shape[1]
        has_bias = self.transformer_blocks[0].adaln_proj.linear.bias is not None

        need_bytes = num_layers * row_dim * in_dim * self.transformer_blocks[0].adaln_proj.linear.weight.element_size()
        free_b, _ = torch.cuda.mem_get_info(dev) if dev.type == "cuda" else (1 << 40, 1 << 40)
        if dev.type == "cuda" and free_b < need_bytes + 4 * (1024**3):
            w_cpu = torch.empty((num_layers * row_dim, in_dim), dtype=dt, device="cpu")
            b_cpu = torch.empty((num_layers * row_dim,), dtype=dt, device="cpu") if has_bias else None
            for i, blk in enumerate(self.transformer_blocks):
                w_cpu[i * row_dim : (i + 1) * row_dim].copy_(blk.adaln_proj.linear.weight.data)
                blk.adaln_proj.linear.weight = nn.Parameter(torch.empty(0, device=dev, dtype=dt), requires_grad=False)
                if has_bias:
                    b_cpu[i * row_dim : (i + 1) * row_dim].copy_(blk.adaln_proj.linear.bias.data)
                    blk.adaln_proj.linear.bias = nn.Parameter(torch.empty(0, device=dev, dtype=dt), requires_grad=False)
            torch.cuda.empty_cache()
            all_w = w_cpu.to(device=dev)
            del w_cpu
            all_b = b_cpu.to(device=dev) if has_bias else None
            if has_bias:
                del b_cpu
        else:
            all_w = torch.cat(
                [blk.adaln_proj.linear.weight.data for blk in self.transformer_blocks], dim=0
            ).contiguous()
            all_b = (
                torch.cat([blk.adaln_proj.linear.bias.data for blk in self.transformer_blocks], dim=0).contiguous()
                if has_bias
                else None
            )

        self._all_adaln_w = all_w
        self._all_adaln_b = all_b
        for i, blk in enumerate(self.transformer_blocks):
            blk.adaln_proj.linear.weight = nn.Parameter(all_w[i * row_dim : (i + 1) * row_dim], requires_grad=False)
            if has_bias:
                blk.adaln_proj.linear.bias = nn.Parameter(all_b[i * row_dim : (i + 1) * row_dim], requires_grad=False)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        self._turbo_prepared = True

    @torch.no_grad()
    def unprepare_turbo(self) -> None:
        """Restore independent trainable ``nn.Parameter`` tensors and clear Turbo caches."""
        if not self._turbo_prepared:
            return
        for blk in self.transformer_blocks:
            attn = blk.attn
            attn.to_q.weight = nn.Parameter(attn.to_q.weight.detach().clone(), requires_grad=True)
            attn.to_k.weight = nn.Parameter(attn.to_k.weight.detach().clone(), requires_grad=True)
            attn.to_v.weight = nn.Parameter(attn.to_v.weight.detach().clone(), requires_grad=True)
            if hasattr(attn, "qkv_weight"):
                attn.qkv_weight = None
            attn.invalidate_eval_caches()

            lin = blk.adaln_proj.linear
            lin.weight = nn.Parameter(lin.weight.detach().clone(), requires_grad=True)
            if lin.bias is not None:
                lin.bias = nn.Parameter(lin.bias.detach().clone(), requires_grad=True)

        self._all_adaln_w = None
        self._all_adaln_b = None
        self._turbo_cg_cache.clear()
        self.turbo_workspace.clear()
        self._turbo_prepared = False

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str,
        *,
        is_akv: bool = True,
        device: torch.device | str = "cpu",
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group=None,
        dtype: torch.dtype = torch.bfloat16,
        alpha_init_logit: float = -4.0,
        history_align: str = "regain_k_scale_v",
        v_scale_trainable: bool = True,
        local_prev: bool = True,
        prev_mode: str = "blend",
        local_sink: bool = False,
        older: str = "shared",
        history_source: int | None = None,
        own_layers: Sequence[int] = (),
        v_scale_calib: torch.Tensor | None = None,
    ) -> "LastKVH3Model":
        """Load a LastKV-H3 checkpoint from a local safetensors folder or HuggingFace Hub repo."""
        if not os.path.isdir(repo_or_dir):
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise ImportError(
                    "Loading from HuggingFace Hub requires `huggingface_hub` (`pip install -e .`)."
                ) from exc
            repo_or_dir = snapshot_download(repo_or_dir)

        cfg = None
        for cfg_path in (
            os.path.join(repo_or_dir, "transformer", "config.json"),
            os.path.join(repo_or_dir, "config.json"),
        ):
            if os.path.isfile(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    cfg = json.load(fh)
                break

        model = cls.build_fast_on_device(
            device=device,
            is_akv=is_akv,
            config=cfg,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
            dtype=dtype,
            alpha_init_logit=alpha_init_logit,
            history_align=history_align,
            v_scale_trainable=v_scale_trainable,
            local_prev=local_prev,
            prev_mode=prev_mode,
            local_sink=local_sink,
            older=older,
            history_source=history_source,
            own_layers=own_layers,
        )
        model.load_diffusers_shards(repo_or_dir, device=device, allow_missing_akv_params=True)
        if v_scale_calib is not None and is_akv:
            model.attach_v_scale(v_scale_calib)
        return model

    def encode_text(self, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        return self.token_refiner(text_embeds)

    def preblend_akv_prev(
        self,
        sk_new: torch.Tensor,
        sv_new: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        own_prev: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Pre-blend 1-chunk ``local_prev`` ONCE at commit time (mathematically identical, 0 extra VRAM)."""
        blended: list[tuple[torch.Tensor, torch.Tensor]] = []
        sk_fp32 = sk_new.float()
        sv_fp32 = sv_new.float()
        q_dtype = sk_new.dtype
        for rpos, layer_idx in enumerate(self.readers):
            attn = self.transformer_blocks[layer_idx].attn
            own_k, own_v = own_prev[rpos]
            own_prev[rpos] = None  # type: ignore[call-overload]
            gain = attn.norm_k.weight.float()
            hk = _apply_rotary_emb(sk_fp32 * gain, cos_k, sin_k).float()
            scale = attn.hist_v_log_scale.float().exp().view(1, 1, -1, 1)
            hv = sv_fp32 * scale
            alpha = torch.sigmoid(attn.hist_prev_alpha_logit.float()).view(1, 1, -1, 1)
            k_p = (alpha * hk + (1.0 - alpha) * own_k.float()).to(q_dtype).transpose(1, 2).contiguous()
            v_p = (alpha * hv + (1.0 - alpha) * own_v.float()).to(q_dtype).transpose(1, 2).contiguous()
            blended.append((k_p, v_p))
            del own_k, own_v, hk, hv
        del sk_fp32, sv_fp32
        return blended

    @torch.no_grad()
    def _forward_akv_turbo(
        self,
        hidden: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Any,
        keep_rows: torch.Tensor | slice | None,
        *,
        b_tile: int | None = None,
        tile_s: int | None = None,
    ):
        """Zero-approximation ``akv_turbo`` forward pass with packed QKV/AdaLN & fused Triton kernels."""
        if not self._turbo_prepared:
            self.prepare_turbo()

        B, S, D = hidden.shape
        dev = hidden.device
        dt = hidden.dtype
        ws = self.turbo_workspace
        need_keep = keep_rows is not None

        if b_tile is None:
            b_tile = (min(B, 2) if B >= 3 else B) if self.tp_size == 1 else (min(B, 8) if B > 8 else B)
        else:
            b_tile = min(B, int(b_tile))

        num_t = temb.shape[0]
        x_t = F.silu(temb).to(self._all_adaln_w.dtype)
        if self.tp_size > 1:
            local_in = self.transformer_blocks[0].adaln_proj.local_in
            start_t = self.tp_rank * local_in
            x_t = x_t[:, start_t : start_t + local_in]
            all_ada = F.linear(x_t, self._all_adaln_w, self._all_adaln_b)
            dist.all_reduce(all_ada, op=dist.ReduceOp.SUM, group=self.tp_group)
        else:
            all_ada = F.linear(x_t, self._all_adaln_w, self._all_adaln_b)

        L = self.num_layers
        if num_t == 1:
            all_ada = all_ada.view(L, H3_MODALITY_NUM, 6, D)
        else:
            all_ada = (
                all_ada.view(num_t, L, H3_MODALITY_NUM, 6, D)
                .permute(1, 0, 2, 3, 4)
                .reshape(L, num_t * H3_MODALITY_NUM, 6, D)
                .contiguous()
            )

        history, prev, _, _ = self._unpack_akv_cache(kv_cache)
        src_kv = None
        new_prev = [] if need_keep else None

        H_loc = self.transformer_blocks[0].attn.heads
        head_dim = self.transformer_blocks[0].attn.head_dim
        inner = H_loc * head_dim
        ff_local = self.transformer_blocks[0].ff.net[2].weight.shape[1]
        norm_eps = float(self.config["norm_eps"])
        qk_eps = float(self.config["qk_norm_eps"])

        for i, block in enumerate(self.transformer_blocks):
            is_src = i == self.history_source
            attn = block.attn
            ada_i = all_ada[i]
            layer_prev = None if (is_src or prev is None) else prev[self.reader_pos[i]]

            s_hist = 0 if history is None else int(history.k.shape[2])
            has_prev = layer_prev is not None
            prev_padded = False
            if has_prev:
                pk_len = int(layer_prev[0].shape[2])
                if hasattr(layer_prev, "__len__") and len(layer_prev) == 3:
                    n_prev = int(layer_prev[2])
                    prev_padded = pk_len >= n_prev + S
                else:
                    n_prev = pk_len
                s_old = s_hist - n_prev
            else:
                n_prev = 0
                s_old = s_hist

            v_scale = attn.get_v_scale_fp32() if (s_old > 0 and attn.is_akv_reader) else None
            cos_old = history.cos[:s_old] if (history is not None and s_old > 0) else None
            sin_old = history.sin[:s_old] if (history is not None and s_old > 0) else None

            k_keep_chunks = [] if need_keep else None
            v_keep_chunks = [] if need_keep else None

            for b0 in range(0, B, b_tile):
                b1 = min(b0 + b_tile, B)
                bt = b1 - b0
                h_slice = hidden[b0:b1]

                norm_buf = ws.norm_buf(bt, S, D, dev, dt)
                triton_rmsnorm_adaln(h_slice, block.norm1.weight, ada_i, adaln_indices, norm_buf, eps=norm_eps)

                qkv_buf = ws.qkv_buf(bt, S, 3 * inner, dev, dt)
                torch.matmul(norm_buf, attn.qkv_weight.t(), out=qkv_buf)

                q_bhsd = ws.q_bhsd(bt, H_loc, S, head_dim, dev, dt)
                if prev_padded:
                    k_loc = layer_prev[0][b0:b1, :, : n_prev + S, :]
                    v_loc = layer_prev[1][b0:b1, :, : n_prev + S, :]
                    k_off = n_prev
                elif has_prev:
                    k_loc = ws.k_loc(bt, H_loc, n_prev + S, head_dim, dev, dt)
                    v_loc = ws.v_loc(bt, H_loc, n_prev + S, head_dim, dev, dt)
                    k_loc[:, :, :n_prev, :].copy_(layer_prev[0][b0:b1])
                    v_loc[:, :, :n_prev, :].copy_(layer_prev[1][b0:b1])
                    k_off = n_prev
                else:
                    k_loc = ws.k_loc(bt, H_loc, S, head_dim, dev, dt)
                    v_loc = ws.v_loc(bt, H_loc, S, head_dim, dev, dt)
                    k_off = 0

                k_dir_out = (
                    torch.empty((bt, S, H_loc, head_dim), device=dev, dtype=dt)
                    if (is_src and need_keep)
                    else None
                )
                triton_qkv_rmsnorm_rope_to_bhsd(
                    qkv_buf,
                    attn.norm_q.weight,
                    attn.norm_k.weight,
                    cos,
                    sin,
                    q_bhsd,
                    k_loc,
                    v_loc,
                    k_offset=k_off,
                    k_dir_out=k_dir_out,
                    eps=qk_eps,
                )

                if need_keep:
                    if is_src:
                        k_keep_chunks.append(k_dir_out[:, keep_rows].contiguous())
                    else:
                        k_keep_chunks.append(k_loc[:, :, k_off:, :].transpose(1, 2)[:, keep_rows].contiguous())
                    v_keep_chunks.append(v_loc[:, :, k_off:, :].transpose(1, 2)[:, keep_rows].contiguous())

                attn_bsd = ws.attn_bsd(bt, S, inner, dev, dt)
                k_old = history.k[b0:b1, :, :s_old, :] if (history is not None and s_old > 0) else None
                v_old = history.v[b0:b1, :, :s_old, :] if (history is not None and s_old > 0) else None
                akv_turbo_attention_bhsd_to_bsd(
                    q_bhsd,
                    k_loc,
                    v_loc,
                    attn_bsd,
                    k_old_bhsd=k_old,
                    v_old_bhsd=v_old,
                    cos_old=cos_old,
                    sin_old=sin_old,
                    gain=attn.norm_k.weight,
                    v_scale=v_scale,
                    workspace=ws,
                    tile_s=tile_s,
                )

                sub_buf = ws.sub_buf(bt, S, D, dev, dt)
                torch.matmul(attn_bsd, attn.to_out[0].weight.t(), out=sub_buf)
                if self.tp_size > 1:
                    dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)

                triton_gated_res_rmsnorm_adaln(
                    h_slice, sub_buf, block.norm2.weight, ada_i, adaln_indices, norm_buf, eps=norm_eps
                )

                ff_proj = ws.ff_proj(bt, S, 2 * ff_local, dev, dt)
                torch.matmul(norm_buf, block.ff.net[0].proj.weight.t(), out=ff_proj)
                ff_mid = ws.ff_mid(bt, S, ff_local, dev, dt)
                triton_swiglu_chunk2(ff_proj, ff_mid)
                torch.matmul(ff_mid, block.ff.net[2].weight.t(), out=sub_buf)
                if self.tp_size > 1:
                    dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)
                triton_gated_res_inplace(h_slice, sub_buf, ada_i, adaln_indices)

            if need_keep:
                kk = k_keep_chunks[0] if len(k_keep_chunks) == 1 else torch.cat(k_keep_chunks, dim=0)
                vk = v_keep_chunks[0] if len(v_keep_chunks) == 1 else torch.cat(v_keep_chunks, dim=0)
                if is_src:
                    src_kv = (kk, vk)
                else:
                    new_prev.append((kk, vk))

        return hidden, src_kv, new_prev

    @torch.no_grad()
    def _forward_hf_turbo(
        self,
        hidden: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Any,
        keep_rows: torch.Tensor | slice | None,
        *,
        b_tile: int | None = None,
    ):
        """Symmetric zero-approximation ``hf_turbo`` (Full-KV) forward pass."""
        if not self._turbo_prepared:
            self.prepare_turbo()

        B, S, D = hidden.shape
        dev = hidden.device
        dt = hidden.dtype
        ws = self.turbo_workspace
        need_keep = keep_rows is not None

        if b_tile is None:
            b_tile = (min(B, 2) if B >= 3 else B) if self.tp_size == 1 else (min(B, 8) if B > 8 else B)
        else:
            b_tile = min(B, int(b_tile))

        num_t = temb.shape[0]
        x_t = F.silu(temb).to(self._all_adaln_w.dtype)
        if self.tp_size > 1:
            local_in = self.transformer_blocks[0].adaln_proj.local_in
            start_t = self.tp_rank * local_in
            x_t = x_t[:, start_t : start_t + local_in]
            all_ada = F.linear(x_t, self._all_adaln_w, self._all_adaln_b)
            dist.all_reduce(all_ada, op=dist.ReduceOp.SUM, group=self.tp_group)
        else:
            all_ada = F.linear(x_t, self._all_adaln_w, self._all_adaln_b)

        L = self.num_layers
        if num_t == 1:
            all_ada = all_ada.view(L, H3_MODALITY_NUM, 6, D)
        else:
            all_ada = (
                all_ada.view(num_t, L, H3_MODALITY_NUM, 6, D)
                .permute(1, 0, 2, 3, 4)
                .reshape(L, num_t * H3_MODALITY_NUM, 6, D)
                .contiguous()
            )

        kept = [] if need_keep else None

        H_loc = self.transformer_blocks[0].attn.heads
        head_dim = self.transformer_blocks[0].attn.head_dim
        inner = H_loc * head_dim
        ff_local = self.transformer_blocks[0].ff.net[2].weight.shape[1]
        norm_eps = float(self.config["norm_eps"])
        qk_eps = float(self.config["qk_norm_eps"])

        for i, block in enumerate(self.transformer_blocks):
            attn = block.attn
            ada_i = all_ada[i]
            layer_cache = None if kv_cache is None else kv_cache[i]

            use_static_tail = isinstance(layer_cache, StaticKVBuffer) and (
                layer_cache.k.shape[2] >= layer_cache.length + S
            )
            if use_static_tail:
                s_hist = int(layer_cache.length)
                ck_raw = cv_raw = None
                is_bhsd = True
            elif layer_cache is not None:
                if isinstance(layer_cache, StaticKVBuffer):
                    ck_raw = layer_cache.k[:, :, : layer_cache.length, :]
                    cv_raw = layer_cache.v[:, :, : layer_cache.length, :]
                    is_bhsd = True
                    s_hist = int(layer_cache.length)
                else:
                    ck_raw, cv_raw = layer_cache[0], layer_cache[1]
                    is_bhsd = ck_raw.shape[1] == H_loc
                    s_hist = int(ck_raw.shape[2]) if is_bhsd else int(ck_raw.shape[1])
            else:
                s_hist = 0
                ck_raw = cv_raw = None
                is_bhsd = True

            k_keep_chunks = [] if need_keep else None
            v_keep_chunks = [] if need_keep else None

            for b0 in range(0, B, b_tile):
                b1 = min(b0 + b_tile, B)
                bt = b1 - b0
                h_slice = hidden[b0:b1]

                norm_buf = ws.norm_buf(bt, S, D, dev, dt)
                triton_rmsnorm_adaln(h_slice, block.norm1.weight, ada_i, adaln_indices, norm_buf, eps=norm_eps)

                qkv_buf = ws.qkv_buf(bt, S, 3 * inner, dev, dt)
                torch.matmul(norm_buf, attn.qkv_weight.t(), out=qkv_buf)

                q_bhsd = ws.q_bhsd(bt, H_loc, S, head_dim, dev, dt)
                if use_static_tail:
                    k_all = layer_cache.k[b0:b1, :, : s_hist + S, :]
                    v_all = layer_cache.v[b0:b1, :, : s_hist + S, :]
                    k_off = s_hist
                elif s_hist > 0:
                    k_all = ws.k_loc(bt, H_loc, s_hist + S, head_dim, dev, dt)
                    v_all = ws.v_loc(bt, H_loc, s_hist + S, head_dim, dev, dt)
                    if is_bhsd:
                        k_all[:, :, :s_hist, :].copy_(ck_raw[b0:b1])
                        v_all[:, :, :s_hist, :].copy_(cv_raw[b0:b1])
                    else:
                        k_all[:, :, :s_hist, :].copy_(ck_raw[b0:b1].transpose(1, 2))
                        v_all[:, :, :s_hist, :].copy_(cv_raw[b0:b1].transpose(1, 2))
                    k_off = s_hist
                else:
                    k_all = ws.k_loc(bt, H_loc, S, head_dim, dev, dt)
                    v_all = ws.v_loc(bt, H_loc, S, head_dim, dev, dt)
                    k_off = 0

                triton_qkv_rmsnorm_rope_to_bhsd(
                    qkv_buf,
                    attn.norm_q.weight,
                    attn.norm_k.weight,
                    cos,
                    sin,
                    q_bhsd,
                    k_all,
                    v_all,
                    k_offset=k_off,
                    k_dir_out=None,
                    eps=qk_eps,
                )

                if need_keep:
                    k_keep_chunks.append(k_all[:, :, k_off:, :][:, :, keep_rows, :].contiguous())
                    v_keep_chunks.append(v_all[:, :, k_off:, :][:, :, keep_rows, :].contiguous())

                o_bhsd = F.scaled_dot_product_attention(q_bhsd, k_all, v_all)
                attn_bsd = ws.attn_bsd(bt, S, inner, dev, dt)
                triton_bhsd_to_bsd(o_bhsd, attn_bsd)

                sub_buf = ws.sub_buf(bt, S, D, dev, dt)
                torch.matmul(attn_bsd, attn.to_out[0].weight.t(), out=sub_buf)
                if self.tp_size > 1:
                    dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)

                triton_gated_res_rmsnorm_adaln(
                    h_slice, sub_buf, block.norm2.weight, ada_i, adaln_indices, norm_buf, eps=norm_eps
                )

                ff_proj = ws.ff_proj(bt, S, 2 * ff_local, dev, dt)
                torch.matmul(norm_buf, block.ff.net[0].proj.weight.t(), out=ff_proj)
                ff_mid = ws.ff_mid(bt, S, ff_local, dev, dt)
                triton_swiglu_chunk2(ff_proj, ff_mid)
                torch.matmul(ff_mid, block.ff.net[2].weight.t(), out=sub_buf)
                if self.tp_size > 1:
                    dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)
                triton_gated_res_inplace(h_slice, sub_buf, ada_i, adaln_indices)

            if need_keep:
                kk = k_keep_chunks[0] if len(k_keep_chunks) == 1 else torch.cat(k_keep_chunks, dim=0)
                vk = v_keep_chunks[0] if len(v_keep_chunks) == 1 else torch.cat(v_keep_chunks, dim=0)
                kept.append((kk, vk))

        return hidden, kept

    def forward_cached(
        self,
        video_states: torch.Tensor,
        text_embeds: torch.Tensor | None,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        text_indices: torch.Tensor | None = None,
        kv_cache: Any = None,
        keep_rows: torch.Tensor | slice | None = None,
        mode: str = "auto",
        b_tile: int | None = None,
        tile_s: int | None = None,
        cudagraph: bool = False,
    ):
        """Per-chunk KV-cached forward supporting ``hf_ref``, ``hf_fast``, ``hf_turbo``, ``akv_ref``, ``akv_fast``, ``akv_turbo``.

        ``akv_fast`` / ``akv_turbo`` / ``hf_fast`` / ``hf_turbo`` execute under ``torch.no_grad()``
        for zero-allocation inference (with optional CUDA Graph capture/replay when ``cudagraph=True``).
        ``akv_ref`` / ``hf_ref`` preserve full PyTorch autograd (including ``norm_k.weight`` gain,
        ``hist_v_log_scale``, and ``hist_prev_alpha_logit``) for end-to-end video DiT training.
        """
        if mode == "auto":
            if self.training:
                mode = "akv_ref" if self.is_akv else "hf_ref"
            elif self.is_akv:
                mode = "akv_fast" if self._can_use_akv_fast else "akv_ref"
            else:
                mode = "hf_fast"
        elif mode in ("akv_fast", "akv_turbo") and not self._can_use_akv_fast:
            mode = "akv_ref"

        is_fast = mode in ("akv_fast", "hf_fast", "akv_turbo", "hf_turbo")
        grad_ctx = torch.no_grad() if is_fast else contextlib.nullcontext()
        with grad_ctx:
            if (
                cudagraph
                and keep_rows is None
                and mode in ("akv_turbo", "hf_turbo")
                and video_states.is_cuda
            ):
                return self._forward_cached_turbo_cudagraph(
                    video_states=video_states,
                    text_embeds=text_embeds,
                    timestep=timestep,
                    timestep_indices=timestep_indices,
                    token_tags=token_tags,
                    position_ids=position_ids,
                    video_indices=video_indices,
                    text_indices=text_indices,
                    kv_cache=kv_cache,
                    mode=mode,
                    b_tile=b_tile,
                    tile_s=tile_s,
                )
            return self._forward_cached_impl(
                video_states=video_states,
                text_embeds=text_embeds,
                timestep=timestep,
                timestep_indices=timestep_indices,
                token_tags=token_tags,
                position_ids=position_ids,
                video_indices=video_indices,
                text_indices=text_indices,
                kv_cache=kv_cache,
                keep_rows=keep_rows,
                mode=mode,
                b_tile=b_tile,
                tile_s=tile_s,
            )

    @torch.no_grad()
    def _forward_cached_turbo_cudagraph(
        self,
        *,
        video_states: torch.Tensor,
        text_embeds: torch.Tensor | None,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        text_indices: torch.Tensor | None,
        kv_cache: Any,
        mode: str,
        b_tile: int | None,
        tile_s: int | None,
    ) -> torch.Tensor:
        if not self._turbo_prepared:
            self.prepare_turbo()
        if mode == "akv_turbo" and kv_cache is not None:
            hist_sig = (int(kv_cache[0].k.data_ptr()), tuple(kv_cache[0].k.shape))
            prev_sig = tuple(
                (int(p[0].data_ptr()), tuple(p[0].shape), int(p[2]) if len(p) == 3 else int(p[0].shape[2]))
                for p in (kv_cache[1] or ())
            )
            cache_key = (hist_sig, prev_sig)
        elif mode == "hf_turbo" and kv_cache is not None:
            c0 = kv_cache[0]
            if isinstance(c0, StaticKVBuffer):
                cache_key = (int(c0.k.data_ptr()), int(c0.length), len(kv_cache))
            else:
                cache_key = (int(c0[0].data_ptr()), tuple(c0[0].shape), len(kv_cache))
        else:
            cache_key = None

        cg_key = (
            mode,
            tuple(video_states.shape),
            None if text_embeds is None else tuple(text_embeds.shape),
            tuple(position_ids.shape),
            b_tile,
            tile_s,
            cache_key,
        )
        entry = self._turbo_cg_cache.get(cg_key)
        if entry is None:
            s_vs = video_states.clone()
            s_te = None if text_embeds is None else text_embeds.clone()
            s_ts = timestep.clone()
            s_ti = timestep_indices.clone()
            s_tags = token_tags.clone()
            s_pos = position_ids.clone()
            s_vi = video_indices.clone()
            s_ti_txt = None if text_indices is None else text_indices.clone()

            stream = torch.cuda.Stream(device=video_states.device)
            stream.wait_stream(torch.cuda.current_stream(device=video_states.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _ = self._forward_cached_impl(
                        video_states=s_vs,
                        text_embeds=s_te,
                        timestep=s_ts,
                        timestep_indices=s_ti,
                        token_tags=s_tags,
                        position_ids=s_pos,
                        video_indices=s_vi,
                        text_indices=s_ti_txt,
                        kv_cache=kv_cache,
                        keep_rows=None,
                        mode=mode,
                        b_tile=b_tile,
                        tile_s=tile_s,
                    )
            torch.cuda.current_stream(device=video_states.device).wait_stream(stream)
            if self.tp_size > 1:
                dist.barrier(group=self.tp_group)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                s_out = self._forward_cached_impl(
                    video_states=s_vs,
                    text_embeds=s_te,
                    timestep=s_ts,
                    timestep_indices=s_ti,
                    token_tags=s_tags,
                    position_ids=s_pos,
                    video_indices=s_vi,
                    text_indices=s_ti_txt,
                    kv_cache=kv_cache,
                    keep_rows=None,
                    mode=mode,
                    b_tile=b_tile,
                    tile_s=tile_s,
                )
            entry = (g, s_vs, s_te, s_ts, s_ti, s_tags, s_pos, s_vi, s_ti_txt, s_out)
            self._turbo_cg_cache[cg_key] = entry

        g, s_vs, s_te, s_ts, s_ti, s_tags, s_pos, s_vi, s_ti_txt, s_out = entry
        s_vs.copy_(video_states)
        if s_te is not None and text_embeds is not None:
            s_te.copy_(text_embeds)
        s_ts.copy_(timestep)
        s_ti.copy_(timestep_indices)
        s_tags.copy_(token_tags)
        s_pos.copy_(position_ids)
        s_vi.copy_(video_indices)
        if s_ti_txt is not None and text_indices is not None:
            s_ti_txt.copy_(text_indices)
        g.replay()
        return s_out.clone()

    def _forward_cached_impl(
        self,
        video_states: torch.Tensor,
        text_embeds: torch.Tensor | None,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        text_indices: torch.Tensor | None = None,
        kv_cache: Any = None,
        keep_rows: torch.Tensor | slice | None = None,
        mode: str = "akv_ref",
        b_tile: int | None = None,
        tile_s: int | None = None,
    ):

        seq_len = int(position_ids.shape[0])
        cos, sin = self.rope(position_ids)
        rot = (cos, sin)

        target_dtype = (
            text_embeds.dtype
            if (text_embeds is not None and text_embeds.shape[1] > 0)
            else self.context_embedder.weight.dtype
        )
        batch_size = video_states.shape[0]
        hidden_dim = self.proj_in.out_features
        has_txt = text_embeds is not None and text_indices is not None and int(text_indices.numel()) > 0
        has_vid = int(video_indices.numel()) > 0

        if mode in ("hf_turbo", "akv_turbo"):
            bt_io = (
                (min(batch_size, 2) if self.tp_size == 1 else min(batch_size, 8))
                if b_tile is None
                else min(batch_size, int(b_tile))
            )
            pin_dt = self.proj_in.weight.dtype
            hidden = torch.zeros((batch_size, seq_len, hidden_dim), device=video_states.device, dtype=target_dtype)
            for b0 in range(0, batch_size, bt_io):
                b1 = min(b0 + bt_io, batch_size)
                if has_txt:
                    hidden[b0:b1].index_copy_(1, text_indices, text_embeds[b0:b1].to(target_dtype))
                if has_vid:
                    ve = self.proj_in(video_states[b0:b1].to(pin_dt)).to(target_dtype)
                    hidden[b0:b1].index_copy_(1, video_indices, ve)
                    del ve
        else:
            video_embeds = self.proj_in(video_states.to(self.proj_in.weight.dtype))
            hidden = video_embeds.new_zeros((batch_size, seq_len, hidden_dim), dtype=target_dtype)
            if has_txt:
                hidden = hidden.index_copy(1, text_indices, text_embeds.to(target_dtype))
            if has_vid:
                hidden = hidden.index_copy(1, video_indices, video_embeds.to(target_dtype))

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        adaln_indices = timestep_indices * H3_MODALITY_NUM + token_tags

        need_keep = keep_rows is not None

        if not self.is_akv and mode == "hf_turbo":
            hidden, kept = self._forward_hf_turbo(
                hidden, temb, adaln_indices, cos, sin, kv_cache, keep_rows, b_tile=b_tile
            )
            vid_t_idx = timestep_indices.index_select(0, video_indices)
            pout_dt = self.proj_out.weight.dtype
            video_output = torch.empty(
                (batch_size, int(video_indices.numel()), self.proj_out.out_features),
                device=hidden.device,
                dtype=pout_dt,
            )
            for b0 in range(0, batch_size, bt_io):
                b1 = min(b0 + bt_io, batch_size)
                h_vid = self.norm_out(hidden[b0:b1].index_select(1, video_indices), temb, vid_t_idx)
                video_output[b0:b1].copy_(self.proj_out(h_vid.to(pout_dt)))
            return (video_output, kept) if need_keep else video_output

        if self.is_akv and mode == "akv_turbo":
            hidden, src_kv, new_prev = self._forward_akv_turbo(
                hidden, temb, adaln_indices, cos, sin, kv_cache, keep_rows, b_tile=b_tile, tile_s=tile_s
            )
            vid_t_idx = timestep_indices.index_select(0, video_indices)
            pout_dt = self.proj_out.weight.dtype
            video_output = torch.empty(
                (batch_size, int(video_indices.numel()), self.proj_out.out_features),
                device=hidden.device,
                dtype=pout_dt,
            )
            for b0 in range(0, batch_size, bt_io):
                b1 = min(b0 + bt_io, batch_size)
                h_vid = self.norm_out(hidden[b0:b1].index_select(1, video_indices), temb, vid_t_idx)
                video_output[b0:b1].copy_(self.proj_out(h_vid.to(pout_dt)))
                del h_vid
            del hidden
            if not need_keep:
                return video_output
            sk, sv = src_kv
            cos_k = cos[keep_rows].contiguous()
            sin_k = sin[keep_rows].contiguous()
            new_prev = self.preblend_akv_prev(sk, sv, cos_k, sin_k, new_prev)
            hist_obj = AKVHistory(
                sk.transpose(1, 2).contiguous(),
                sv.transpose(1, 2).contiguous(),
                cos_k,
                sin_k,
                bhsd=True,
            )
            kept = self._pack_akv_cache(hist_obj, new_prev, None, None)
            return video_output, kept

        # Precompute all blocks' AdaLN modulations with ZERO extra weight memory and
        # ONE single NCCL all_reduce (50 -> 1 barrier on TP > 1) identically for hf_fast & akv_fast.
        precomputed_all: list[tuple[torch.Tensor, ...]] | None = None
        if (not self.training) and mode in ("hf_fast", "akv_fast"):
            mod0 = self.transformer_blocks[0].adaln_proj
            w_dtype = mod0.linear.weight.dtype
            x_temb = F.silu(temb).to(w_dtype)
            if self.tp_size > 1:
                start = self.tp_rank * mod0.local_in
                x_local = x_temb[:, start : start + mod0.local_in]
            else:
                x_local = x_temb
            out_features = mod0.linear.out_features
            adaln_all = torch.empty(
                (self.num_layers, x_local.shape[0], out_features),
                device=x_local.device,
                dtype=w_dtype,
            )
            for i, blk in enumerate(self.transformer_blocks):
                lin = blk.adaln_proj.linear
                torch.matmul(x_local, lin.weight.t(), out=adaln_all[i])
                if lin.bias is not None:
                    adaln_all[i].add_(lin.bias)
            if self.tp_size > 1:
                dist.all_reduce(adaln_all, op=dist.ReduceOp.SUM, group=self.tp_group)
            precomputed_all = [
                adaln_all[i].view(-1, 6 * hidden_dim).chunk(6, dim=-1) for i in range(self.num_layers)
            ]

        if not self.is_akv:
            static_kv_mode = mode == "hf_fast"
            kept = [] if need_keep else None
            for i, block in enumerate(self.transformer_blocks):
                layer_cache = None if kv_cache is None else kv_cache[i]
                adaln_i = None if precomputed_all is None else precomputed_all[i]
                if need_keep:
                    hidden, key, val = block.forward_hf(
                        hidden,
                        temb,
                        adaln_indices,
                        rot,
                        kv_cache=layer_cache,
                        return_kv=True,
                        static_kv_mode=static_kv_mode,
                        precomputed_adaln=adaln_i,
                    )
                    kept.append((key[:, keep_rows].contiguous(), val[:, keep_rows].contiguous()))
                else:
                    hidden = block.forward_hf(
                        hidden,
                        temb,
                        adaln_indices,
                        rot,
                        kv_cache=layer_cache,
                        return_kv=False,
                        static_kv_mode=static_kv_mode,
                        precomputed_adaln=adaln_i,
                    )
            hidden = self.norm_out(hidden, temb, timestep_indices).to(self.proj_out.weight.dtype)
            video_output = self.proj_out(hidden).index_select(1, video_indices)
            return (video_output, kept) if need_keep else video_output

        fast_mode = mode == "akv_fast"
        history, prev, sink, own_hist = self._unpack_akv_cache(kv_cache)

        s_hist = 0 if history is None else int(history.k.shape[2] if history.bhsd else history.k.shape[1])
        n_prev = 0 if (prev is None or len(prev) == 0) else int(prev[0][0].shape[2] if (history is not None and history.bhsd) else prev[0][0].shape[1])
        use_sink_now = bool(self.local_sink and sink is not None and prev is not None and s_hist > n_prev)

        use_ckpt = self.training and self.gradient_checkpointing and torch.is_grad_enabled() and not fast_mode
        src_kv = None
        new_prev: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if (need_keep and self.local_prev) else None
        new_own: OwnHist | None = OwnHist() if (need_keep and self.own_layers) else None

        for i, block in enumerate(self.transformer_blocks):
            is_src = i == self.history_source
            is_own = i in self.own_layers_set
            adaln_i = None if precomputed_all is None else precomputed_all[i]

            if is_own:
                layer_hist = None if own_hist is None else own_hist[i]
                layer_prev = None
                layer_sink = None
                blk_need_keep = bool(need_keep)
            elif is_src:
                layer_hist = history
                layer_prev = None
                layer_sink = None
                blk_need_keep = bool(need_keep)
            else:
                rpos = self.reader_pos[i]
                layer_hist = history
                layer_prev = None if (prev is None or not self.local_prev) else prev[rpos]
                layer_sink = sink[rpos] if use_sink_now else None
                blk_need_keep = bool(need_keep and self.local_prev)

            if blk_need_keep:
                if use_ckpt:
                    def _run_akv_keep(h, t, blk=block, hist=layer_hist, lp=layer_prev, ls=layer_sink):
                        return blk.forward_akv(
                            h, t, adaln_indices, rot,
                            history=hist, prev_kv=lp, return_kv=True,
                            fast_mode=False, workspace=None, precomputed_adaln=None,
                            sink_kv=ls,
                        )
                    hidden, key_out, val_out = torch.utils.checkpoint.checkpoint(
                        _run_akv_keep, hidden, temb, use_reentrant=False
                    )
                else:
                    hidden, key_out, val_out = block.forward_akv(
                        hidden,
                        temb,
                        adaln_indices,
                        rot,
                        history=layer_hist,
                        prev_kv=layer_prev,
                        return_kv=True,
                        fast_mode=fast_mode,
                        workspace=self.akv_workspace if fast_mode else None,
                        precomputed_adaln=adaln_i,
                        sink_kv=layer_sink,
                    )
                k_keep = key_out[:, keep_rows].contiguous()
                v_keep = val_out[:, keep_rows].contiguous()
                if is_src:
                    src_kv = (k_keep, v_keep)
                elif is_own:
                    new_own[i] = AKVHistory(k_keep, v_keep, None, None, bhsd=False)
                else:
                    new_prev.append((k_keep, v_keep))
            else:
                if use_ckpt:
                    def _run_akv_nokeep(h, t, blk=block, hist=layer_hist, lp=layer_prev, ls=layer_sink):
                        return blk.forward_akv(
                            h, t, adaln_indices, rot,
                            history=hist, prev_kv=lp, return_kv=False,
                            fast_mode=False, workspace=None, precomputed_adaln=None,
                            sink_kv=ls,
                        )
                    hidden = torch.utils.checkpoint.checkpoint(
                        _run_akv_nokeep, hidden, temb, use_reentrant=False
                    )
                else:
                    hidden = block.forward_akv(
                        hidden,
                        temb,
                        adaln_indices,
                        rot,
                        history=layer_hist,
                        prev_kv=layer_prev,
                        return_kv=False,
                        fast_mode=fast_mode,
                        workspace=self.akv_workspace if fast_mode else None,
                        precomputed_adaln=adaln_i,
                        sink_kv=layer_sink,
                    )

        hidden = self.norm_out(hidden, temb, timestep_indices).to(self.proj_out.weight.dtype)
        video_output = self.proj_out(hidden).index_select(1, video_indices)
        if not need_keep:
            return video_output

        sk, sv = src_kv
        if self.history_align != "none":
            cos_k = cos[keep_rows].contiguous()
            sin_k = sin[keep_rows].contiguous()
        else:
            cos_k = sin_k = None

        if fast_mode:
            new_prev = self.preblend_akv_prev(sk, sv, cos_k, sin_k, new_prev)
            hist_obj = AKVHistory(
                sk.transpose(1, 2).contiguous(),
                sv.transpose(1, 2).contiguous(),
                cos_k,
                sin_k,
                bhsd=True,
            )
            kept = self._pack_akv_cache(hist_obj, new_prev, None, None)
        else:
            hist_obj = AKVHistory(sk, sv, cos_k, sin_k, bhsd=False)
            init_sink = new_prev if (self.local_sink and kv_cache is None) else None
            kept = self._pack_akv_cache(hist_obj, new_prev, init_sink, new_own)
        return video_output, kept

    def _unpack_akv_cache(
        self, kv_cache: Any
    ) -> tuple[
        AKVHistory | None,
        list[tuple[torch.Tensor, torch.Tensor]] | None,
        list[tuple[torch.Tensor, torch.Tensor]] | None,
        OwnHist | None,
    ]:
        if kv_cache is None:
            return None, None, None, None
        items = list(kv_cache)
        history: AKVHistory = items[0]
        prev = items[1] if len(items) > 1 else None
        sink = None
        own_hist = None
        idx = 2
        if self.local_sink:
            sink = items[idx] if len(items) > idx else None
            idx += 1
        if self.own_layers:
            own_hist = items[idx] if len(items) > idx else None
        return history, prev, sink, own_hist

    def _pack_akv_cache(
        self,
        history: AKVHistory,
        prev: list[tuple[torch.Tensor, torch.Tensor]] | None,
        sink: list[tuple[torch.Tensor, torch.Tensor]] | None,
        own_hist: OwnHist | None,
    ) -> list[Any]:
        out: list[Any] = [history, prev]
        if self.local_sink:
            out.append(sink)
        if self.own_layers:
            out.append(own_hist)
        return out

    def extend_cache(self, cache: Any, kept: Any, mode: str = "auto") -> Any:
        if mode == "auto":
            if self.is_akv:
                mode = "akv_fast" if self._can_use_akv_fast else "akv_ref"
            else:
                mode = "hf_fast"
        if not self.is_akv:
            if mode == "hf_turbo":
                if isinstance(cache[0], StaticKVBuffer):
                    for i, (buf, (nk, nv)) in enumerate(zip(cache, kept)):
                        buf.append_bhsd(nk, nv)
                        kept[i] = None
                    return cache
                for i in range(len(cache)):
                    ck, cv = cache[i]
                    nk, nv = kept[i]
                    cache[i] = (torch.cat([ck, nk], dim=2), torch.cat([cv, nv], dim=2))
                    kept[i] = None
                    del ck, cv, nk, nv
                return cache
            if mode == "hf_fast" and isinstance(cache[0], StaticKVBuffer):
                for buf, (nk, nv) in zip(cache, kept):
                    buf.append_bhsd(nk.transpose(1, 2), nv.transpose(1, 2))
                return cache
            for i in range(len(cache)):
                ck, cv = cache[i]
                nk, nv = kept[i]
                cache[i] = (torch.cat([ck, nk], dim=1), torch.cat([cv, nv], dim=1))
                del ck, cv
            return cache
        if cache is None:
            return kept
        ch, _c_prev, c_sink, c_own = self._unpack_akv_cache(cache)
        kh, k_prev, k_sink, k_own = self._unpack_akv_cache(kept)
        if self.local_sink and c_sink is None:
            c_sink = k_sink
        if isinstance(ch, StaticAKVHistoryBuffer):
            ch.append(kh)
            new_own: OwnHist | None = None
            if self.own_layers and c_own is not None and k_own is not None:
                new_own = OwnHist()
                for idx in self.own_layers:
                    if isinstance(c_own[idx], StaticAKVHistoryBuffer):
                        c_own[idx].append(k_own[idx])
                        new_own[idx] = c_own[idx]
                    else:
                        new_own[idx] = AKVHistory(
                            torch.cat([c_own[idx].k, k_own[idx].k], dim=1),
                            torch.cat([c_own[idx].v, k_own[idx].v], dim=1),
                            None,
                            None,
                            bhsd=False,
                        )
            return self._pack_akv_cache(ch, k_prev, c_sink, new_own)
        cat_dim = 2 if ch.bhsd else 1
        new_hist = AKVHistory(
            torch.cat([ch.k, kh.k], dim=cat_dim),
            torch.cat([ch.v, kh.v], dim=cat_dim),
            None if (ch.cos is None or kh.cos is None) else torch.cat([ch.cos, kh.cos], dim=0),
            None if (ch.sin is None or kh.sin is None) else torch.cat([ch.sin, kh.sin], dim=0),
            bhsd=ch.bhsd,
        )
        new_own = None
        if self.own_layers and c_own is not None and k_own is not None:
            new_own = OwnHist(
                {
                    idx: AKVHistory(
                        torch.cat([c_own[idx].k, k_own[idx].k], dim=1),
                        torch.cat([c_own[idx].v, k_own[idx].v], dim=1),
                        None,
                        None,
                        bhsd=False,
                    )
                    for idx in self.own_layers
                }
            )
        return self._pack_akv_cache(new_hist, k_prev, c_sink, new_own)

    def forward_hybrid_forcing(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        text_indices: torch.Tensor,
        *,
        audio_hidden_states: torch.Tensor | None = None,
        audio_indices: torch.Tensor | None = None,
        attn_mask: Any = None,
        text_copies: int = 1,
        cp_group: Any = None,
        return_dict: bool = True,
    ) -> H3ForwardOutput | tuple[torch.Tensor, torch.Tensor]:
        """Full Hybrid Forcing packed forward for both ``is_akv=True`` and ``is_akv=False``.

        - When ``is_akv=True``: runs sequential chunk-by-chunk AKV forward with optional
          explicit-group Ulysses CP (``cp_group``), ``local_prev``, ``local_sink``, and
          ``own_layers``, preserving full autograd and per-block activation checkpointing.
        - When ``is_akv=False``: runs all 50 Full-KV layers over the packed sequence with the
          block-causal Hybrid Forcing visibility mask (dense SDPA or FlexAttention ``BlockMask``).
        """
        if audio_indices is not None and int(audio_indices.numel()) != 0:
            raise ValueError("Hybrid Forcing forward expects 0 audio rows")
        if audio_hidden_states is not None and int(audio_hidden_states.shape[1]) != 0:
            raise ValueError("Hybrid Forcing forward expects empty audio_hidden_states")
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"position_ids must be (S, 3), got {tuple(position_ids.shape)}")
        seq_len = int(position_ids.shape[0])
        if token_tags.shape != (seq_len,) or timestep_indices.shape != (seq_len,):
            raise ValueError("token_tags and timestep_indices must have shape (S,)")

        n_copies = int(text_copies)
        text_len = int(encoder_hidden_states.shape[1])

        cos_all, sin_all = self.rope(position_ids)
        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        text_embeds = self.encode_text(encoder_hidden_states)
        if n_copies > 1:
            text_embeds = text_embeds.repeat(1, n_copies, 1)

        packed = text_embeds.new_zeros((text_embeds.shape[0], seq_len, text_embeds.shape[-1]))
        if int(text_indices.numel()) > 0:
            packed = packed.index_copy(1, text_indices, text_embeds)
        if int(video_indices.numel()) > 0:
            packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        adaln_all = timestep_indices * H3_MODALITY_NUM + token_tags

        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()

        if not self.is_akv:
            mask = attn_mask
            if mask is None:
                n_text_rows = int(text_indices.numel())
                n_vid_rows = int(video_indices.numel())
                num_chunks = n_copies if n_copies > 1 else 1
                rpc = n_vid_rows // num_chunks
                kind = torch.cat(
                    [
                        torch.full((n_text_rows,), HF_TEXT, dtype=torch.long, device=packed.device),
                        torch.full((n_vid_rows,), HF_VIDEO, dtype=torch.long, device=packed.device),
                    ]
                )
                block = torch.cat(
                    [
                        torch.arange(n_copies, dtype=torch.long, device=packed.device).repeat_interleave(text_len),
                        torch.arange(num_chunks, dtype=torch.long, device=packed.device).repeat_interleave(rpc),
                    ]
                )
                mask = build_hf_dense_mask(
                    kind, block, text_mode="chunk_copies" if n_copies > 1 else "shared"
                )
            elif isinstance(mask, torch.Tensor):
                mask = mask.to(device=packed.device)

            hidden = packed
            rot_all = (cos_all, sin_all)
            for block in self.transformer_blocks:
                if use_ckpt:
                    def _run_hf_blk(h, t, blk=block):
                        return blk.forward_hf(
                            h, t, adaln_all, rot_all,
                            kv_cache=None, return_kv=False, static_kv_mode=False,
                            precomputed_adaln=None, attn_mask=mask,
                        )
                    hidden = torch.utils.checkpoint.checkpoint(_run_hf_blk, hidden, temb, use_reentrant=False)
                else:
                    hidden = block.forward_hf(
                        hidden,
                        temb,
                        adaln_all,
                        rot_all,
                        kv_cache=None,
                        return_kv=False,
                        static_kv_mode=False,
                        precomputed_adaln=None,
                        attn_mask=mask,
                    )

            vid_h = hidden.index_select(1, video_indices)
            vid_tsi = timestep_indices.index_select(0, video_indices)
            vid_h = self.norm_out(vid_h, temb, vid_tsi).to(self.proj_out.weight.dtype)
            video_output = self.proj_out(vid_h)
            audio_output = video_output.new_empty(
                (video_output.shape[0], 0, self.audio_proj_out.out_features)
            )
            return H3ForwardOutput(sample=video_output, audio_sample=audio_output) if return_dict else (video_output, audio_output)

        # AKV sequential chunk-by-chunk forward
        num_chunks = n_copies
        if num_chunks < 1:
            raise ValueError(f"text_copies (num_chunks) must be >= 1, got {num_chunks}")
        if int(text_indices.numel()) != num_chunks * text_len:
            raise ValueError(
                f"AKV Hybrid Forcing requires text_mode='chunk_copies': text_indices len "
                f"{text_indices.numel()} != num_chunks({num_chunks}) * text_len({text_len})"
            )
        vid_total = int(video_indices.numel())
        if vid_total == 0 or vid_total % num_chunks != 0:
            raise ValueError(f"video_indices len {vid_total} must be positive and divisible by num_chunks={num_chunks}")
        rpc = vid_total // num_chunks

        prev_max_t: float | None = None
        for k in range(num_chunks):
            vk = video_indices[k * rpc : (k + 1) * rpc]
            t_pos = position_ids.index_select(0, vk)[:, 0]
            min_t = float(t_pos.min().item())
            max_t = float(t_pos.max().item())
            if prev_max_t is not None and min_t <= prev_max_t:
                raise ValueError(
                    f"Video chunk {k} time positions not strictly increasing: min_t={min_t} <= prev_max_t={prev_max_t}"
                )
            prev_max_t = max_t
            tsi_vk = timestep_indices.index_select(0, vk)
            if not bool((tsi_vk == tsi_vk[0]).all().item()):
                raise ValueError(f"Video chunk {k} does not share a single timestep")

        cp_active = (
            cp_group is not None
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(cp_group) > 1
        )
        if cp_active:
            cp_size = dist.get_world_size(cp_group)
            num_heads = int(self.transformer_blocks[0].attn.heads)
            if num_heads % cp_size != 0:
                raise ValueError(f"num_heads {num_heads} not divisible by cp_size {cp_size}")
            cp_rank = dist.get_rank(cp_group)
            head_offset = cp_rank * (num_heads // cp_size)
        else:
            cp_size = 1
            head_offset = 0

        history: AKVHistory | None = None
        prev: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        sink: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        own_hist: OwnHist | None = None

        chunk_hiddens: list[torch.Tensor] = []
        chunk_tsis: list[torch.Tensor] = []
        chunk_rows = text_len + rpc
        vid_keep_slice = slice(text_len, chunk_rows)

        for k in range(num_chunks):
            tk = text_indices[k * text_len : (k + 1) * text_len]
            vk = video_indices[k * rpc : (k + 1) * rpc]
            ck_idx = torch.cat([tk, vk], dim=0)

            h_ck = packed.index_select(1, ck_idx)
            adaln_ck = adaln_all.index_select(0, ck_idx)
            tsi_ck = timestep_indices.index_select(0, ck_idx)
            cos_ck = cos_all.index_select(0, ck_idx)
            sin_ck = sin_all.index_select(0, ck_idx)

            if cp_active:
                pad_to = ((chunk_rows + cp_size - 1) // cp_size) * cp_size
                h_in = local_rows(pad_rows(h_ck, pad_to, dim=1), dim=1, process_group=cp_group, cp_size=cp_size)
                adaln_in = local_rows(pad_rows(adaln_ck, pad_to, dim=0), dim=0, process_group=cp_group, cp_size=cp_size)
                cos_in = local_rows(pad_rows(cos_ck, pad_to, dim=0), dim=0, process_group=cp_group, cp_size=cp_size)
                sin_in = local_rows(pad_rows(sin_ck, pad_to, dim=0), dim=0, process_group=cp_group, cp_size=cp_size)
                chunk_cp = ChunkCPConfig(rows=chunk_rows, cp_size=cp_size, group=cp_group, head_offset=head_offset)
            else:
                h_in, adaln_in, cos_in, sin_in = h_ck, adaln_ck, cos_ck, sin_ck
                chunk_cp = ChunkCPConfig(rows=chunk_rows, cp_size=1, group=None, head_offset=0)

            need_keep = k < num_chunks - 1
            use_sink = sink if (self.local_sink and k >= 2) else None
            rot_in = (cos_in, sin_in)

            src_kv = None
            new_prev: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if (need_keep and self.local_prev) else None
            new_own: OwnHist | None = OwnHist() if (need_keep and self.own_layers) else None
            h_cur = h_in

            for i, block in enumerate(self.transformer_blocks):
                is_src = i == self.history_source
                is_own = i in self.own_layers_set
                if is_own:
                    layer_hist = None if own_hist is None else own_hist[i]
                    layer_prev = None
                    layer_sink = None
                    blk_keep = bool(need_keep)
                elif is_src:
                    layer_hist = history
                    layer_prev = None
                    layer_sink = None
                    blk_keep = bool(need_keep)
                else:
                    rpos = self.reader_pos[i]
                    layer_hist = history
                    layer_prev = None if (prev is None or not self.local_prev) else prev[rpos]
                    layer_sink = use_sink[rpos] if use_sink is not None else None
                    blk_keep = bool(need_keep and self.local_prev)

                if blk_keep:
                    if use_ckpt:
                        def _run_hf_akv_keep(h, t, blk=block, hist=layer_hist, lp=layer_prev, ls=layer_sink):
                            return blk.forward_akv(
                                h, t, adaln_in, rot_in,
                                history=hist, prev_kv=lp, return_kv=True,
                                fast_mode=False, workspace=None, precomputed_adaln=None,
                                sink_kv=ls, chunk_cp=chunk_cp,
                            )
                        h_cur, key_out, val_out = torch.utils.checkpoint.checkpoint(
                            _run_hf_akv_keep, h_cur, temb, use_reentrant=False
                        )
                    else:
                        h_cur, key_out, val_out = block.forward_akv(
                            h_cur, temb, adaln_in, rot_in,
                            history=layer_hist, prev_kv=layer_prev, return_kv=True,
                            fast_mode=False, workspace=None, precomputed_adaln=None,
                            sink_kv=layer_sink, chunk_cp=chunk_cp,
                        )
                    k_keep = key_out[:, vid_keep_slice]
                    v_keep = val_out[:, vid_keep_slice]
                    if is_src:
                        src_kv = (k_keep, v_keep)
                    elif is_own:
                        new_own[i] = AKVHistory(k_keep, v_keep, None, None, bhsd=False)
                    else:
                        new_prev.append((k_keep, v_keep))
                else:
                    if use_ckpt:
                        def _run_hf_akv_nokeep(h, t, blk=block, hist=layer_hist, lp=layer_prev, ls=layer_sink):
                            return blk.forward_akv(
                                h, t, adaln_in, rot_in,
                                history=hist, prev_kv=lp, return_kv=False,
                                fast_mode=False, workspace=None, precomputed_adaln=None,
                                sink_kv=ls, chunk_cp=chunk_cp,
                            )
                        h_cur = torch.utils.checkpoint.checkpoint(
                            _run_hf_akv_nokeep, h_cur, temb, use_reentrant=False
                        )
                    else:
                        h_cur = block.forward_akv(
                            h_cur, temb, adaln_in, rot_in,
                            history=layer_hist, prev_kv=layer_prev, return_kv=False,
                            fast_mode=False, workspace=None, precomputed_adaln=None,
                            sink_kv=layer_sink, chunk_cp=chunk_cp,
                        )

            h_full = gather_rows(h_cur, dim=1, length=chunk_rows, process_group=cp_group) if cp_active else h_cur
            chunk_hiddens.append(h_full[:, text_len:chunk_rows])
            chunk_tsis.append(tsi_ck[text_len:chunk_rows])

            if need_keep:
                sk_new, sv_new = src_kv
                if self.history_align != "none":
                    cos_v = cos_ck[text_len:chunk_rows]
                    sin_v = sin_ck[text_len:chunk_rows]
                else:
                    cos_v = sin_v = None

                if history is None:
                    history = AKVHistory(sk_new, sv_new, cos_v, sin_v, bhsd=False)
                else:
                    history = AKVHistory(
                        torch.cat([history.k, sk_new], dim=1),
                        torch.cat([history.v, sv_new], dim=1),
                        None if cos_v is None else torch.cat([history.cos, cos_v], dim=0),
                        None if sin_v is None else torch.cat([history.sin, sin_v], dim=0),
                        bhsd=False,
                    )

                if self.local_prev:
                    prev = new_prev
                    if self.local_sink and k == 0:
                        sink = new_prev

                if self.own_layers:
                    if own_hist is None:
                        own_hist = new_own
                    else:
                        own_hist = OwnHist(
                            {
                                idx: AKVHistory(
                                    torch.cat([own_hist[idx].k, new_own[idx].k], dim=1),
                                    torch.cat([own_hist[idx].v, new_own[idx].v], dim=1),
                                    None,
                                    None,
                                    bhsd=False,
                                )
                                for idx in self.own_layers
                            }
                        )

        all_vid_h = torch.cat(chunk_hiddens, dim=1)
        all_vid_tsi = torch.cat(chunk_tsis, dim=0)
        all_vid_h = self.norm_out(all_vid_h, temb, all_vid_tsi).to(self.proj_out.weight.dtype)
        video_output = self.proj_out(all_vid_h)
        audio_output = video_output.new_empty(
            (video_output.shape[0], 0, self.audio_proj_out.out_features)
        )
        return H3ForwardOutput(sample=video_output, audio_sample=audio_output) if return_dict else (video_output, audio_output)

    forward = forward_hybrid_forcing


def make_chunk_inputs(
    batch_size: int,
    chunk_idx: int,
    *,
    num_frame_per_block: int = 5,
    latent_height: int = 30,
    latent_width: int = 52,
    in_channels: int = 24,
    text_len: int = 144,
    text_embeds: torch.Tensor,
    sigma_val: float,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Build exact chunk-k 3-axis RoPE and modality inputs for LastKV-H3."""
    hp = latent_height // 2
    wp = latent_width // 2
    rpc = num_frame_per_block * hp * wp
    video_patch_dim = in_channels * 4

    t_vals = torch.arange(chunk_idx * num_frame_per_block, (chunk_idx + 1) * num_frame_per_block, device=device)
    h_vals = torch.arange(hp, device=device)
    w_vals = torch.arange(wp, device=device)
    tt, hh, ww = torch.meshgrid(t_vals, h_vals, w_vals, indexing="ij")
    v_pos = torch.stack([tt.reshape(-1), hh.reshape(-1), ww.reshape(-1)], dim=-1).to(torch.long)
    t_pos = torch.zeros((text_len, 3), dtype=torch.long, device=device)
    position_ids = torch.cat([t_pos, v_pos], dim=0)

    token_tags = torch.cat(
        [
            torch.full((text_len,), TEXT_TAG, dtype=torch.long, device=device),
            torch.full((rpc,), VIDEO_TAG, dtype=torch.long, device=device),
        ]
    )
    text_indices = torch.arange(0, text_len, dtype=torch.long, device=device)
    video_indices = torch.arange(text_len, text_len + rpc, dtype=torch.long, device=device)

    t_val = 1.0 - float(sigma_val)
    timestep = torch.tensor([t_val], dtype=torch.float32, device=device)
    timestep_indices = torch.zeros((text_len + rpc,), dtype=torch.long, device=device)
    video_states = torch.randn((batch_size, rpc, video_patch_dim), device=device, dtype=dtype)

    return dict(
        video_states=video_states,
        text_embeds=text_embeds,
        timestep=timestep,
        timestep_indices=timestep_indices,
        token_tags=token_tags,
        position_ids=position_ids,
        video_indices=video_indices,
        text_indices=text_indices,
    )
