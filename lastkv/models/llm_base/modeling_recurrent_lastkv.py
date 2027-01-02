"""Native From-Scratch Pretrained LastKV LLM (760M 4K/32K and custom architectures).

Supports both standalone PyTorch inference and end-to-end autograd training on the exact
same ``state_dict``, with zero mandatory ``fla`` or ``transformers`` dependencies:
  - Uses FlashAttention + Triton multi-zone kernels (``sliding_2zone_attn``, ``sliding_3zone_attn``)
    and optional ``fla`` fused RMSNorm/SwiGLU/CrossEntropy when available on CUDA.
  - Falls back transparently to exact PyTorch ``nn.RMSNorm``, SwiGLU MLP, SDPA multi-zone
    attention, and ``nn.CrossEntropyLoss`` on CPU or minimal PyTorch installs.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lastkv.cache.grad_cache import CacheAppend, cache_append
from lastkv.models.llm_base.configuration_recurrent_lastkv import RecurrentLastKVConfig
from lastkv.models.llm_base.rotary import RotaryEmbedding
from lastkv.ops.multi_zone_attn import sliding_2zone_attn, sliding_3zone_attn

try:
    from transformers.generation import GenerationMixin
    from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
    from transformers.modeling_utils import PreTrainedModel

    _TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover - standalone PyTorch without transformers
    _TRANSFORMERS_AVAILABLE = False

    class PreTrainedModel(nn.Module):  # type: ignore[no-redef]
        config_class = RecurrentLastKVConfig
        base_model_prefix = "model"
        _supports_sdpa = True
        _supports_flash_attn_2 = True

        def __init__(self, config: RecurrentLastKVConfig) -> None:
            super().__init__()
            self.config = config

        def post_init(self) -> None:
            self.apply(self._init_weights)

        def _init_weights(self, module: nn.Module) -> None:
            pass

    class GenerationMixin:  # type: ignore[no-redef]
        pass

    @dataclass
    class BaseModelOutputWithPast:  # type: ignore[no-redef]
        last_hidden_state: torch.Tensor
        past_key_values: Any = None
        hidden_states: tuple[torch.Tensor, ...] | None = None
        attentions: Any = None

        def __getitem__(self, idx: int):
            return (self.last_hidden_state, self.past_key_values, self.hidden_states, self.attentions)[idx]

    @dataclass
    class CausalLMOutputWithPast:  # type: ignore[no-redef]
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        past_key_values: Any = None
        hidden_states: tuple[torch.Tensor, ...] | None = None
        attentions: Any = None

        def __getitem__(self, idx: int):
            vals = (self.loss, self.logits, self.past_key_values, self.hidden_states, self.attentions)
            return vals[idx]


try:
    from fla.modules import FusedCrossEntropyLoss, FusedLinearCrossEntropyLoss
    from fla.modules import GatedMLP as _FLAGatedMLP
    from fla.modules import RMSNorm as _FLARMSNorm
    from fla.modules.l2warp import l2_warp as _fla_l2_warp

    _FLA_AVAILABLE = True
except ImportError:  # pragma: no cover - minimal install without flash-linear-attention
    _FLA_AVAILABLE = False
    FusedCrossEntropyLoss = None
    FusedLinearCrossEntropyLoss = None
    _FLAGatedMLP = None
    _FLARMSNorm = None
    _fla_l2_warp = None


def _expand_kv_heads(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if k.shape[1] != q.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    return q, k, v


def _bottom_right_causal_mask(q_len: int, k_len: int, device: torch.device) -> torch.Tensor:
    offset = max(k_len - q_len, 0)
    q_pos = torch.arange(q_len, device=device).view(q_len, 1) + offset
    k_pos = torch.arange(k_len, device=device).view(1, k_len)
    return k_pos <= q_pos


def _sdpa_flash_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False, **kwargs):
    del kwargs
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    q_t, k_t, v_t = _expand_kv_heads(q_t, k_t, v_t)
    if causal and q_t.size(-2) != k_t.size(-2):
        causal_mask = _bottom_right_causal_mask(q_t.size(-2), k_t.size(-2), q.device)
        output = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=causal_mask, is_causal=False)
    else:
        output = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=causal)
    return output.transpose(1, 2).contiguous()


try:
    from flash_attn_interface import flash_attn_func as _cuda_flash_attn_func
except ImportError:
    try:
        from flash_attn import flash_attn_func as _cuda_flash_attn_func
    except ImportError:
        _cuda_flash_attn_func = None


def _dispatch_flash_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True) -> torch.Tensor:
    if _cuda_flash_attn_func is not None and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        out = _cuda_flash_attn_func(q, k, v, causal=causal)
        return out[0] if isinstance(out, tuple) else out
    return _sdpa_flash_attn_func(q, k, v, causal=causal)


class _PureSwiGLUMLP(nn.Module):
    """Exact pure-PyTorch SwiGLU MLP matching ``fla.modules.GatedMLP`` parameter names."""

    def __init__(
        self,
        hidden_size: int,
        hidden_ratio: int | None = 4,
        intermediate_size: int | None = None,
        hidden_act: str = "swish",
        fuse_swiglu: bool = False,
    ) -> None:
        super().__init__()
        del fuse_swiglu
        if intermediate_size is None:
            ratio = 4 if hidden_ratio is None else hidden_ratio
            raw = int(hidden_size * ratio * 2 / 3)
            if hidden_size >= 256:
                intermediate_size = 256 * ((raw + 255) // 256)
            else:
                intermediate_size = max(raw, hidden_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        if hidden_act not in ("swish", "silu"):
            raise ValueError(f"Unsupported hidden_act {hidden_act!r}; expected 'swish' or 'silu'.")

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _make_norm(hidden_size: int, eps: float, fuse_norm: bool) -> nn.Module:
    if fuse_norm and _FLA_AVAILABLE and _FLARMSNorm is not None:
        return _FLARMSNorm(hidden_size, eps=eps)
    return nn.RMSNorm(hidden_size, eps=eps)


def _make_mlp(config: RecurrentLastKVConfig) -> nn.Module:
    if config.fuse_swiglu and _FLA_AVAILABLE and _FLAGatedMLP is not None:
        return _FLAGatedMLP(
            hidden_size=config.hidden_size,
            hidden_ratio=config.hidden_ratio,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            fuse_swiglu=config.fuse_swiglu,
        )
    return _PureSwiGLUMLP(
        hidden_size=config.hidden_size,
        hidden_ratio=config.hidden_ratio,
        intermediate_size=config.intermediate_size,
        hidden_act=config.hidden_act,
        fuse_swiglu=False,
    )


def _validate_no_padding_attention_mask(attention_mask: torch.Tensor | None) -> None:
    if attention_mask is None:
        return
    if not bool(torch.all(attention_mask != 0).item()):
        raise ValueError("RecurrentLastKVModel does not support padded attention_mask.")


class RecurrentLastKVAttention(nn.Module):
    """Chunk-recurrent and shift-invariant sliding LastKV attention module."""

    def __init__(self, config: RecurrentLastKVConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads if config.num_kv_heads is not None else config.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.prev_chunk_mode = config.prev_chunk_mode
        self.history_mode = config.history_mode
        self.blend_ratio = config.blend_ratio

        self.headwise_attn_output_gate = config.headwise_attn_output_gate
        self.elementwise_attn_output_gate = config.elementwise_attn_output_gate
        if self.headwise_attn_output_gate:
            q_out_dim = self.hidden_size + self.num_heads
        elif self.elementwise_attn_output_gate:
            q_out_dim = self.hidden_size * 2
        else:
            q_out_dim = self.hidden_size

        self.q_proj = nn.Linear(self.hidden_size, q_out_dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.qkv_bias)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.rotary = RotaryEmbedding(dim=self.head_dim, base=config.rope_theta)
        self.register_buffer("k_storage", torch.empty(0, 0, self.num_kv_heads, self.head_dim), persistent=False)
        self.register_buffer("v_storage", torch.empty(0, 0, self.num_kv_heads, self.head_dim), persistent=False)
        self.register_buffer(
            "own_history_k_storage", torch.empty(0, 0, self.num_kv_heads, self.head_dim), persistent=False
        )
        self.register_buffer(
            "own_history_v_storage", torch.empty(0, 0, self.num_kv_heads, self.head_dim), persistent=False
        )
        self.register_buffer("fused_k_storage", torch.empty(0, 0, self.num_kv_heads, self.head_dim), persistent=False)
        self.register_buffer("fused_v_storage", torch.empty(0, 0, self.num_kv_heads, self.head_dim), persistent=False)
        self.prev_chunk_alpha = nn.Parameter(torch.zeros(self.num_kv_heads))
        self.history_alpha = nn.Parameter(torch.zeros(self.num_kv_heads))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.prev_chunk_alpha)
        nn.init.zeros_(self.history_alpha)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        state_dict.setdefault(prefix + "prev_chunk_alpha", torch.zeros_like(self.prev_chunk_alpha))
        state_dict.setdefault(prefix + "history_alpha", torch.zeros_like(self.history_alpha))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _ensure_storage(self, batch_size: int, needed_len: int, device: torch.device, dtype: torch.dtype) -> None:
        b, l, h, d = self.k_storage.shape
        batch_size = max(batch_size, b)
        needed_len = max(needed_len, l)
        if b < batch_size or l < needed_len or self.k_storage.device != device or self.k_storage.dtype != dtype:
            self.k_storage = self.k_storage.new_empty(batch_size, needed_len, h, d, device=device, dtype=dtype)
            self.v_storage = self.v_storage.new_empty(batch_size, needed_len, h, d, device=device, dtype=dtype)

    def _ensure_fused_history_storage(
        self, batch_size: int, needed_len: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        b, l, h, d = self.own_history_k_storage.shape
        batch_size = max(batch_size, b)
        needed_len = max(needed_len, l)
        if (
            b < batch_size
            or l < needed_len
            or self.own_history_k_storage.device != device
            or self.own_history_k_storage.dtype != dtype
        ):
            self.own_history_k_storage = self.own_history_k_storage.new_empty(
                batch_size, needed_len, h, d, device=device, dtype=dtype
            )
            self.own_history_v_storage = self.own_history_v_storage.new_empty(
                batch_size, needed_len, h, d, device=device, dtype=dtype
            )
        b, l, h, d = self.fused_k_storage.shape
        batch_size = max(batch_size, b)
        needed_len = max(needed_len, l)
        if (
            b < batch_size
            or l < needed_len
            or self.fused_k_storage.device != device
            or self.fused_k_storage.dtype != dtype
        ):
            self.fused_k_storage = self.fused_k_storage.new_empty(
                batch_size, needed_len, h, d, device=device, dtype=dtype
            )
            self.fused_v_storage = self.fused_v_storage.new_empty(
                batch_size, needed_len, h, d, device=device, dtype=dtype
            )

    def cache_init(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype):
        self._ensure_storage(batch_size, max_len, device=device, dtype=dtype)
        self.rotary._update_cos_sin_cache(max_len * 2, device=device, dtype=dtype)
        return self.k_storage[:batch_size, :0], self.v_storage[:batch_size, :0]

    def fused_history_cache_init(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype):
        self._ensure_fused_history_storage(batch_size, max_len, device=device, dtype=dtype)
        return (
            self.own_history_k_storage[:batch_size, :0],
            self.own_history_v_storage[:batch_size, :0],
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        prev_chunk_curr_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
        prev_chunk_last_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
        own_history_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
        prev2_chunk_curr_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, q_len, _ = hidden_states.size()
        cache_dtype = self.k_storage.dtype if self.k_storage.numel() else hidden_states.dtype

        q_out = self.q_proj(hidden_states)
        gate_score = None
        if self.headwise_attn_output_gate:
            q_out = q_out.view(batch_size, q_len, self.num_kv_heads, -1)
            q, gate_score = q_out.split([self.head_dim * self.num_kv_groups, self.num_kv_groups], dim=-1)
            q = q.reshape(batch_size, q_len, self.num_heads, self.head_dim)
            gate_score = gate_score.reshape(batch_size, q_len, self.num_heads, 1)
        elif self.elementwise_attn_output_gate:
            q_out = q_out.view(batch_size, q_len, self.num_kv_heads, -1)
            q, gate_score = q_out.split(
                [self.head_dim * self.num_kv_groups, self.head_dim * self.num_kv_groups], dim=-1
            )
            q = q.reshape(batch_size, q_len, self.num_heads, self.head_dim)
            gate_score = gate_score.reshape(batch_size, q_len, self.num_heads, self.head_dim)
        else:
            q = q_out.view(batch_size, q_len, self.num_heads, self.head_dim)
        q = q.to(cache_dtype)
        k = self.k_proj(hidden_states).view(batch_size, q_len, self.num_kv_heads, self.head_dim).to(cache_dtype)
        v = self.v_proj(hidden_states).view(batch_size, q_len, self.num_kv_heads, self.head_dim).to(cache_dtype)

        k_cache, v_cache = kv_cache
        prev_currlayer_k, prev_currlayer_v = prev_chunk_curr_layer_kv_cache

        if self.prev_chunk_mode in ("sliding_1c", "sliding_1c_blend_1c"):
            chunk_size = self.config.chunk_size
            past_len = k_cache.size(1)
            q, k = self.rotary(q, k, seqlen_offset=past_len)

            if past_len == 0:
                attn_output = _dispatch_flash_attn(q, k, v, causal=True)
            elif self.prev_chunk_mode == "sliding_1c":
                if prev_currlayer_k is None or prev_currlayer_v is None:
                    raise ValueError("prev_chunk_curr_layer_kv_cache is required for sliding_1c when past_len > 0")
                k_curr_win = torch.cat((prev_currlayer_k.to(cache_dtype), k), dim=1)
                v_curr_win = torch.cat((prev_currlayer_v.to(cache_dtype), v), dim=1)
                far_end = past_len - chunk_size + q_len
                k_far = k_cache[:, :far_end].to(cache_dtype)
                v_far = v_cache[:, :far_end].to(cache_dtype)
                attn_output = sliding_2zone_attn(q, k_curr_win, v_curr_win, k_far, v_far, window_size=chunk_size)
            else:
                if prev_currlayer_k is None or prev_currlayer_v is None:
                    raise ValueError(
                        "prev_chunk_curr_layer_kv_cache is required for sliding_1c_blend_1c when past_len > 0"
                    )
                if self.blend_ratio is not None:
                    blend_alpha = torch.as_tensor(
                        float(self.blend_ratio), dtype=cache_dtype, device=k_cache.device
                    ).view(1, 1, 1, 1)
                else:
                    blend_alpha = self.prev_chunk_alpha.sigmoid().to(dtype=cache_dtype).view(
                        1, 1, self.num_kv_heads, 1
                    )
                k_curr_win = torch.cat((prev_currlayer_k.to(cache_dtype), k), dim=1)
                v_curr_win = torch.cat((prev_currlayer_v.to(cache_dtype), v), dim=1)
                if past_len == chunk_size:
                    last_c0_k = k_cache[:, :q_len].to(cache_dtype)
                    last_c0_v = v_cache[:, :q_len].to(cache_dtype)
                    curr_c0_k = prev_currlayer_k[:, :q_len].to(cache_dtype)
                    curr_c0_v = prev_currlayer_v[:, :q_len].to(cache_dtype)
                    k_blend = blend_alpha * last_c0_k + (1 - blend_alpha) * curr_c0_k
                    v_blend = blend_alpha * last_c0_v + (1 - blend_alpha) * curr_c0_v
                    attn_output = sliding_2zone_attn(
                        q, k_curr_win, v_curr_win, k_blend, v_blend, window_size=chunk_size
                    )
                else:
                    if prev2_chunk_curr_layer_kv_cache is None:
                        raise ValueError("prev2_chunk_curr_layer_kv_cache is required when past_len >= 2 * chunk_size")
                    prev2_currlayer_k, prev2_currlayer_v = prev2_chunk_curr_layer_kv_cache
                    if prev2_currlayer_k is None or prev2_currlayer_v is None:
                        raise ValueError("prev2_chunk_curr_layer_kv_cache tensors must be set for t >= 2")
                    blend_start = past_len - 2 * chunk_size
                    blend_end = past_len - chunk_size + q_len
                    last_2c_k = k_cache[:, blend_start:blend_end].to(cache_dtype)
                    last_2c_v = v_cache[:, blend_start:blend_end].to(cache_dtype)
                    curr_2c_k = torch.cat(
                        (prev2_currlayer_k.to(cache_dtype), prev_currlayer_k[:, :q_len].to(cache_dtype)),
                        dim=1,
                    )
                    curr_2c_v = torch.cat(
                        (prev2_currlayer_v.to(cache_dtype), prev_currlayer_v[:, :q_len].to(cache_dtype)),
                        dim=1,
                    )
                    k_blend_win = blend_alpha * last_2c_k + (1 - blend_alpha) * curr_2c_k
                    v_blend_win = blend_alpha * last_2c_v + (1 - blend_alpha) * curr_2c_v
                    far_end = past_len - 2 * chunk_size + q_len
                    k_far = k_cache[:, :far_end].to(cache_dtype)
                    v_far = v_cache[:, :far_end].to(cache_dtype)
                    attn_output = sliding_3zone_attn(
                        q,
                        k_curr_win,
                        v_curr_win,
                        k_blend_win,
                        v_blend_win,
                        k_far,
                        v_far,
                        window_size=chunk_size,
                    )

            if gate_score is not None:
                attn_output = attn_output * torch.sigmoid(gate_score.float()).to(attn_output.dtype)

            attn_output = attn_output.reshape(batch_size, q_len, self.hidden_size).to(hidden_states.dtype)
            return self.o_proj(attn_output), (k, v)

        prev_lastlayer_k, prev_lastlayer_v = prev_chunk_last_layer_kv_cache
        has_source_prev = prev_lastlayer_k is not None
        if has_source_prev != (prev_lastlayer_v is not None):
            raise ValueError("source-layer prev chunk KV cache must be both set or both None")

        if self.prev_chunk_mode == "blend":
            has_prev = prev_currlayer_k is not None
            if has_prev != (prev_currlayer_v is not None) or has_prev != has_source_prev:
                raise ValueError("prev chunk KV caches must be all None or all set")
            recent_ctx_len = prev_currlayer_k.size(1) if has_prev else 0
        else:
            has_prev = has_source_prev
            recent_ctx_len = prev_lastlayer_k.size(1) if has_prev else 0
        q, k = self.rotary(q, k, seqlen_offset=k_cache.size(1) + recent_ctx_len)

        # In training without CUDA FlashAttention/checkpointing, materialize transient per-chunk
        # concatenation out-of-place so later chunks never overwrite SDPA's saved backward views.
        use_inplace_scratch = (not self.training) or (
            q.is_cuda and _cuda_flash_attn_func is not None and self.config.use_gradient_checkpointing
        )

        if self.history_mode == "fused":
            if own_history_kv_cache is None:
                raise ValueError("`own_history_kv_cache` is required when `history_mode='fused'`")
            own_history_k, own_history_v = own_history_kv_cache
            if own_history_k is None or own_history_v is None:
                raise ValueError("fused history KV caches must be both set")
            if own_history_k.size(1) != k_cache.size(1) or own_history_v.size(1) != v_cache.size(1):
                raise ValueError("fused history KV caches must have matching sequence lengths")

            history_alpha = self.history_alpha.sigmoid().to(dtype=cache_dtype).view(1, 1, self.num_kv_heads, 1)
            fused_history_k = history_alpha * k_cache.to(cache_dtype) + (1 - history_alpha) * own_history_k.to(
                cache_dtype
            )
            fused_history_v = history_alpha * v_cache.to(cache_dtype) + (1 - history_alpha) * own_history_v.to(
                cache_dtype
            )
            if use_inplace_scratch:
                full_k = cache_append(self.fused_k_storage, self.fused_k_storage[:batch_size, :0], fused_history_k)
                full_v = cache_append(self.fused_v_storage, self.fused_v_storage[:batch_size, :0], fused_history_v)
            else:
                full_k = fused_history_k
                full_v = fused_history_v
            k_storage = self.fused_k_storage
            v_storage = self.fused_v_storage
        else:
            full_k = k_cache
            full_v = v_cache
            k_storage = self.k_storage
            v_storage = self.v_storage

        if has_prev:
            if self.prev_chunk_mode == "replace_source":
                prev_window_k = prev_lastlayer_k.to(cache_dtype)
                prev_window_v = prev_lastlayer_v.to(cache_dtype)
            else:
                if self.blend_ratio is not None:
                    blend_alpha = torch.as_tensor(
                        float(self.blend_ratio), dtype=cache_dtype, device=prev_lastlayer_k.device
                    ).view(1, 1, 1, 1)
                else:
                    blend_alpha = self.prev_chunk_alpha.sigmoid().to(dtype=cache_dtype).view(
                        1, 1, self.num_kv_heads, 1
                    )
                prev_window_k = blend_alpha * prev_lastlayer_k.to(cache_dtype) + (1 - blend_alpha) * prev_currlayer_k.to(
                    cache_dtype
                )
                prev_window_v = blend_alpha * prev_lastlayer_v.to(cache_dtype) + (1 - blend_alpha) * prev_currlayer_v.to(
                    cache_dtype
                )
            if use_inplace_scratch:
                full_k = cache_append(k_storage, full_k, prev_window_k)
                full_v = cache_append(v_storage, full_v, prev_window_v)
            else:
                full_k = torch.cat((full_k, prev_window_k), dim=1) if full_k.size(1) > 0 else prev_window_k
                full_v = torch.cat((full_v, prev_window_v), dim=1) if full_v.size(1) > 0 else prev_window_v

        if use_inplace_scratch:
            full_k = cache_append(k_storage, full_k, k)
            full_v = cache_append(v_storage, full_v, v)
        else:
            full_k = torch.cat((full_k, k), dim=1) if full_k.size(1) > 0 else k
            full_v = torch.cat((full_v, v), dim=1) if full_v.size(1) > 0 else v

        attn_output = _dispatch_flash_attn(q, full_k, full_v, causal=True)
        if gate_score is not None:
            attn_output = attn_output * torch.sigmoid(gate_score.float()).to(attn_output.dtype)

        attn_output = attn_output.reshape(batch_size, q_len, self.hidden_size).to(hidden_states.dtype)
        return self.o_proj(attn_output), (k, v)

    def update_last_kv(
        self,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        prev_chunk_last_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lastlayer_k, lastlayer_v = prev_chunk_last_layer_kv_cache
        if lastlayer_k is None or lastlayer_v is None:
            return kv_cache
        k_cache, v_cache = kv_cache
        new_k_cache = cache_append(self.k_storage, k_cache, lastlayer_k)
        new_v_cache = cache_append(self.v_storage, v_cache, lastlayer_v)
        return new_k_cache, new_v_cache

    def update_own_history_kv(
        self,
        own_history_kv_cache: Tuple[torch.Tensor, torch.Tensor],
        prev_chunk_curr_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        currlayer_k, currlayer_v = prev_chunk_curr_layer_kv_cache
        if currlayer_k is None or currlayer_v is None:
            return own_history_kv_cache
        own_history_k, own_history_v = own_history_kv_cache
        return (
            cache_append(self.own_history_k_storage, own_history_k, currlayer_k),
            cache_append(self.own_history_v_storage, own_history_v, currlayer_v),
        )


class RecurrentLastKVBlock(nn.Module):
    def __init__(self, config: RecurrentLastKVConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self._use_fla_fused_norm = bool(config.fuse_norm and _FLA_AVAILABLE and _FLARMSNorm is not None)
        self.attn_norm = _make_norm(config.hidden_size, config.norm_eps, self._use_fla_fused_norm)
        self.attn = RecurrentLastKVAttention(config, layer_idx)
        self.mlp_norm = _make_norm(config.hidden_size, config.norm_eps, self._use_fla_fused_norm)
        self.mlp = _make_mlp(config)

    def _forward(
        self,
        hidden_states: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        prev_chunk_curr_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
        prev_chunk_last_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
        own_history_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
        prev2_chunk_curr_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states_after_attn_norm = hidden_states
        hidden_states, currlayer_kv = self.attn(
            hidden_states=hidden_states,
            kv_cache=kv_cache,
            prev_chunk_curr_layer_kv_cache=prev_chunk_curr_layer_kv_cache,
            prev_chunk_last_layer_kv_cache=prev_chunk_last_layer_kv_cache,
            own_history_kv_cache=own_history_kv_cache,
            prev2_chunk_curr_layer_kv_cache=prev2_chunk_curr_layer_kv_cache,
        )

        if self._use_fla_fused_norm:
            hidden_states, residual = self.mlp_norm(hidden_states, residual, True)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp_norm(hidden_states)

        hidden_states = self.mlp(hidden_states, **kwargs)
        hidden_states = residual + hidden_states
        return hidden_states, hidden_states_after_attn_norm, currlayer_kv

    def forward(self, *args: Any, **kwargs: Any):
        return self._forward(*args, **kwargs)

    def update_kv(
        self,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        prev_chunk_last_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.attn.update_last_kv(kv_cache, prev_chunk_last_layer_kv_cache)

    def update_own_history_kv(
        self,
        own_history_kv_cache: Tuple[torch.Tensor, torch.Tensor],
        prev_chunk_curr_layer_kv_cache: Tuple[torch.Tensor | None, torch.Tensor | None],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.attn.update_own_history_kv(own_history_kv_cache, prev_chunk_curr_layer_kv_cache)


class RecurrentLastKVPreTrainedModel(PreTrainedModel):
    config_class = RecurrentLastKVConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules = ["RecurrentLastKVBlock"]
    _supports_cache_class = False
    _supports_sdpa = True
    _supports_flash_attn_2 = True

    def _init_weights(
        self,
        module: nn.Module,
        rescale_prenorm_residual: bool = False,
        num_residuals_per_layer: int = 2,
    ) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif hasattr(module, "reset_parameters"):
            module.reset_parameters()

        if hasattr(module, "prev_chunk_alpha"):
            nn.init.zeros_(module.prev_chunk_alpha)
        if hasattr(module, "history_alpha"):
            nn.init.zeros_(module.history_alpha)

        if rescale_prenorm_residual:
            p = None
            if hasattr(module, "o_proj"):
                p = module.o_proj.weight
            elif hasattr(module, "down_proj"):
                p = module.down_proj.weight
            if p is not None:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(num_residuals_per_layer * self.config.num_hidden_layers)


class RecurrentLastKVModel(RecurrentLastKVPreTrainedModel):
    def __init__(self, config: RecurrentLastKVConfig) -> None:
        super().__init__(config)
        self.padding_idx = getattr(config, "pad_token_id", None)
        self.vocab_size = config.vocab_size
        self.chunk_size = config.chunk_size
        self.v_gap = config.v_gap
        self.v_layer_abs = config.v_layer_abs

        if self.v_layer_abs is not None:
            self.v_layer_idxs = [self.v_layer_abs] * config.num_hidden_layers
        else:
            self.v_layer_idxs = []
            for i in range(config.num_hidden_layers):
                if self.v_gap is None:
                    self.v_layer_idxs.append(i)
                else:
                    self.v_layer_idxs.append(max(min(i + self.v_gap, config.num_hidden_layers - 1), 0))

        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [RecurrentLastKVBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = _make_norm(config.hidden_size, config.norm_eps, bool(config.fuse_norm and _FLA_AVAILABLE))
        self.shared_kv_proj = bool(getattr(config, "shared_kv_proj", False))
        if self.shared_kv_proj:
            self.deep_kv_norm = _make_norm(
                config.hidden_size, config.norm_eps, bool(config.fuse_norm and _FLA_AVAILABLE)
            )
            attn0 = self.layers[0].attn
            self.deep_kv_proj = nn.Linear(
                config.hidden_size, 2 * attn0.num_kv_heads * attn0.head_dim, bias=config.qkv_bias
            )
        self.gradient_checkpointing = bool(config.use_gradient_checkpointing)
        self.post_init()

    def _project_deep_kv(
        self,
        norm_hidden: torch.Tensor,
        layer: RecurrentLastKVBlock,
        seqlen_offset: int,
        cache_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn = layer.attn
        kv = self.deep_kv_proj(norm_hidden.to(self.deep_kv_proj.weight.dtype))
        k, v = kv.unflatten(-1, (2, attn.num_kv_heads, attn.head_dim)).unbind(2)
        k = k.to(cache_dtype)
        v = v.to(cache_dtype)
        _, k = attn.rotary(None, k, seqlen_offset=seqlen_offset)
        return k, v

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value) -> None:
        self.embeddings = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> tuple | BaseModelOutputWithPast:
        del past_key_values, use_cache, kwargs
        if output_attentions:
            warnings.warn("`RecurrentLastKVModel` does not support output attention weights.")
            output_attentions = False
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else getattr(self.config, "output_hidden_states", False)
        )
        return_dict = return_dict if return_dict is not None else getattr(self.config, "use_return_dict", True)
        _validate_no_padding_attention_mask(attention_mask)

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Cannot specify both input_ids and inputs_embeds.")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Must specify either input_ids or inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)

        batch_size, seq_len, _ = inputs_embeds.shape
        cache_capacity = seq_len + self.chunk_size
        device_type = inputs_embeds.device.type
        cache_dtype = (
            torch.get_autocast_dtype(device_type)
            if torch.is_autocast_enabled(device_type)
            else inputs_embeds.dtype
        )
        sliding_mode = self.config.prev_chunk_mode in ("sliding_1c", "sliding_1c_blend_1c")
        caches = []
        for layer in self.layers:
            k_cache, v_cache = layer.attn.cache_init(
                batch_size,
                cache_capacity,
                device=inputs_embeds.device,
                dtype=cache_dtype,
            )
            own_history_kv_cache = None
            if self.config.history_mode == "fused":
                own_history_kv_cache = layer.attn.fused_history_cache_init(
                    batch_size,
                    cache_capacity,
                    device=inputs_embeds.device,
                    dtype=cache_dtype,
                )
            caches.append(
                {
                    "kv_cache": (k_cache, v_cache),
                    "own_history_kv_cache": own_history_kv_cache,
                    "prev_chunk_kv_cache": (None, None),
                    "prev2_chunk_kv_cache": (None, None),
                    "curr_chunk_kv_cache": (None, None),
                    "prev_chunk_deep_kv_cache": (None, None),
                }
            )

        all_hidden_states = () if output_hidden_states else None
        chunk_outputs = []
        use_deep_kv = self.shared_kv_proj

        for chunk_start in range(0, seq_len, self.chunk_size):
            chunk_end = min(chunk_start + self.chunk_size, seq_len)
            hidden_states = inputs_embeds[:, chunk_start:chunk_end]
            layer_outputs = [] if use_deep_kv else None

            for layer_idx, layer in enumerate(self.layers):
                if output_hidden_states:
                    all_hidden_states = all_hidden_states + (hidden_states,)

                if sliding_mode:
                    prev2_curr = (
                        caches[layer_idx]["prev2_chunk_kv_cache"]
                        if self.config.prev_chunk_mode == "sliding_1c_blend_1c"
                        else (None, None)
                    )
                    layer_fn = layer if chunk_start == 0 else layer.forward
                    if not (self.gradient_checkpointing and self.training):
                        hidden_states, _, chunk_kv_cache = layer_fn(
                            hidden_states,
                            caches[layer_idx]["kv_cache"],
                            caches[layer_idx]["prev_chunk_kv_cache"],
                            (None, None),
                            None,
                            prev2_curr,
                        )
                    else:
                        hidden_states, _, chunk_kv_cache = checkpoint(
                            layer_fn,
                            hidden_states,
                            caches[layer_idx]["kv_cache"],
                            caches[layer_idx]["prev_chunk_kv_cache"],
                            (None, None),
                            None,
                            prev2_curr,
                            use_reentrant=False,
                        )
                    caches[layer_idx]["curr_chunk_kv_cache"] = chunk_kv_cache
                    if layer_outputs is not None:
                        layer_outputs.append(hidden_states)
                    continue

                prev_chunk_curr_layer_kv_cache = caches[layer_idx]["prev_chunk_kv_cache"]
                if self.config.prev_chunk_mode == "replace_source":
                    prev_chunk_curr_layer_kv_cache = (None, None)
                prev_chunk_donor_kv = (
                    caches[layer_idx]["prev_chunk_deep_kv_cache"]
                    if use_deep_kv
                    else caches[self.v_layer_idxs[layer_idx]]["prev_chunk_kv_cache"]
                )
                layer_fn = layer if chunk_start == 0 else layer.forward
                args = (
                    hidden_states,
                    caches[layer_idx]["kv_cache"],
                    prev_chunk_curr_layer_kv_cache,
                    prev_chunk_donor_kv,
                )
                if caches[layer_idx]["own_history_kv_cache"] is not None:
                    args = args + (caches[layer_idx]["own_history_kv_cache"],)
                if not (self.gradient_checkpointing and self.training):
                    hidden_states, _, chunk_kv_cache = layer_fn(*args)
                else:
                    hidden_states, _, chunk_kv_cache = checkpoint(layer_fn, *args, use_reentrant=False)
                caches[layer_idx]["curr_chunk_kv_cache"] = chunk_kv_cache
                if layer_outputs is not None:
                    layer_outputs.append(hidden_states)

            chunk_outputs.append(hidden_states)
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            if sliding_mode:
                if chunk_end < seq_len:
                    normed_by_source: dict[int, torch.Tensor] = {}
                    projected_by_source: dict[tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
                    for layer_idx, layer in enumerate(self.layers):
                        target_idx = self.v_layer_idxs[layer_idx]
                        if use_deep_kv:
                            if target_idx not in normed_by_source:
                                normed_by_source[target_idx] = self.deep_kv_norm(layer_outputs[target_idx])
                            cache_key = (target_idx, chunk_start)
                            if cache_key not in projected_by_source:
                                projected_by_source[cache_key] = self._project_deep_kv(
                                    normed_by_source[target_idx], layer, chunk_start, cache_dtype
                                )
                            donor_kv = projected_by_source[cache_key]
                        else:
                            donor_kv = caches[target_idx]["curr_chunk_kv_cache"]
                        caches[layer_idx]["kv_cache"] = layer.update_kv(caches[layer_idx]["kv_cache"], donor_kv)
                        if self.config.prev_chunk_mode == "sliding_1c_blend_1c":
                            caches[layer_idx]["prev2_chunk_kv_cache"] = caches[layer_idx]["prev_chunk_kv_cache"]
                        caches[layer_idx]["prev_chunk_kv_cache"] = caches[layer_idx]["curr_chunk_kv_cache"]
            else:
                for layer_idx, layer in enumerate(self.layers):
                    if use_deep_kv:
                        prev_k, prev_v = caches[layer_idx]["prev_chunk_deep_kv_cache"]
                        if prev_k is not None and prev_v is not None:
                            caches[layer_idx]["kv_cache"] = layer.update_kv(
                                caches[layer_idx]["kv_cache"],
                                caches[layer_idx]["prev_chunk_deep_kv_cache"],
                            )
                    else:
                        target_idx = self.v_layer_idxs[layer_idx]
                        prev_k, prev_v = caches[target_idx]["prev_chunk_kv_cache"]
                        if prev_k is not None and prev_v is not None:
                            caches[layer_idx]["kv_cache"] = layer.update_kv(
                                caches[layer_idx]["kv_cache"],
                                caches[target_idx]["prev_chunk_kv_cache"],
                            )
                    if self.config.history_mode == "fused":
                        own_prev_k, own_prev_v = caches[layer_idx]["prev_chunk_kv_cache"]
                        if own_prev_k is not None and own_prev_v is not None:
                            caches[layer_idx]["own_history_kv_cache"] = layer.update_own_history_kv(
                                caches[layer_idx]["own_history_kv_cache"],
                                caches[layer_idx]["prev_chunk_kv_cache"],
                            )
                    if not use_deep_kv:
                        caches[layer_idx]["prev_chunk_kv_cache"] = caches[layer_idx]["curr_chunk_kv_cache"]

                if use_deep_kv and chunk_end < seq_len:
                    normed_by_source = {}
                    projected_by_source = {}
                    for layer_idx, layer in enumerate(self.layers):
                        source_idx = self.v_layer_idxs[layer_idx]
                        seqlen_offset = caches[layer_idx]["kv_cache"][0].size(1)
                        if source_idx not in normed_by_source:
                            normed_by_source[source_idx] = self.deep_kv_norm(layer_outputs[source_idx])
                        cache_key = (source_idx, seqlen_offset)
                        if cache_key not in projected_by_source:
                            projected_by_source[cache_key] = self._project_deep_kv(
                                normed_by_source[source_idx], layer, seqlen_offset, cache_dtype
                            )
                        caches[layer_idx]["prev_chunk_deep_kv_cache"] = projected_by_source[cache_key]
                        caches[layer_idx]["prev_chunk_kv_cache"] = caches[layer_idx]["curr_chunk_kv_cache"]

        hidden_states = torch.cat(chunk_outputs, dim=1)
        hidden_states = self.norm(hidden_states)

        if not return_dict:
            return tuple(v for v in [hidden_states, None, all_hidden_states, None] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
            hidden_states=all_hidden_states,
            attentions=None,
        )


class RecurrentLastKVForCausalLM(RecurrentLastKVPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _supports_sdpa = True
    _supports_flash_attn_2 = True

    def __init__(self, config: RecurrentLastKVConfig) -> None:
        super().__init__(config)
        self.model = RecurrentLastKVModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.criterion = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value) -> None:
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings) -> None:
        self.lm_head = new_embeddings

    def set_decoder(self, decoder) -> None:
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | None = 0,
        **kwargs: Any,
    ) -> tuple | CausalLMOutputWithPast:
        return_dict = return_dict if return_dict is not None else getattr(self.config, "use_return_dict", True)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )

        hidden_states = outputs[0]
        use_fused_lce = bool(
            self.config.fuse_linear_cross_entropy
            and labels is not None
            and _FLA_AVAILABLE
            and FusedLinearCrossEntropyLoss is not None
            and hidden_states.is_cuda
        )
        logits = None if use_fused_lce else self.lm_head(
            hidden_states[:, -logits_to_keep:] if logits_to_keep else hidden_states
        )

        loss = None
        if labels is not None:
            if getattr(self, "criterion", None) is None:
                if use_fused_lce:
                    criterion = FusedLinearCrossEntropyLoss(use_l2warp=self.config.use_l2warp)
                elif (
                    self.config.fuse_cross_entropy
                    and _FLA_AVAILABLE
                    and FusedCrossEntropyLoss is not None
                    and hidden_states.is_cuda
                ):
                    criterion = FusedCrossEntropyLoss(inplace_backward=True)
                else:
                    criterion = nn.CrossEntropyLoss()
            else:
                criterion = self.criterion

            labels = labels.to(hidden_states.device)
            labels = torch.cat((labels[..., 1:], torch.full_like(labels[:, :1], criterion.ignore_index)), 1)
            supervision_chunk_gap = getattr(self.config, "supervision_chunk_gap", 0) or 0
            if supervision_chunk_gap:
                cs = self.config.chunk_size
                pos = torch.arange(labels.size(1), device=labels.device)
                supervised = ((pos // cs) % (supervision_chunk_gap + 1) == 0)
                labels = labels.masked_fill(~supervised.view(1, -1), criterion.ignore_index)

            if use_fused_lce:
                loss = criterion(hidden_states, labels, self.lm_head.weight, self.lm_head.bias)
            else:
                if logits_to_keep:
                    labels = labels[:, -logits_to_keep:]
                loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                if self.config.use_l2warp and _FLA_AVAILABLE and _fla_l2_warp is not None and hidden_states.is_cuda:
                    loss = _fla_l2_warp(loss, logits)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


if _TRANSFORMERS_AVAILABLE:
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    AutoConfig.register(RecurrentLastKVConfig.model_type, RecurrentLastKVConfig, exist_ok=True)
    AutoModel.register(RecurrentLastKVConfig, RecurrentLastKVModel, exist_ok=True)
    AutoModelForCausalLM.register(RecurrentLastKVConfig, RecurrentLastKVForCausalLM, exist_ok=True)


# Backward-compatible aliases matching pretraining checkpoint repos
RecurrentAttention = RecurrentLastKVAttention
RecurrentTransformerBlock = RecurrentLastKVBlock
RecurrentTransformerModel = RecurrentLastKVModel
RecurrentTransformerForCausalLM = RecurrentLastKVForCausalLM

__all__ = [
    "CacheAppend",
    "cache_append",
    "RecurrentLastKVConfig",
    "RecurrentLastKVAttention",
    "RecurrentLastKVBlock",
    "RecurrentLastKVModel",
    "RecurrentLastKVForCausalLM",
    "RecurrentAttention",
    "RecurrentTransformerBlock",
    "RecurrentTransformerModel",
    "RecurrentTransformerForCausalLM",
]
