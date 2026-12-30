"""Configuration for native from-scratch Recurrent LastKV LLMs (760M 4K/32K and custom sizes)."""

from __future__ import annotations

import json
import os
import warnings
from typing import Any, ClassVar

try:
    from transformers.configuration_utils import PretrainedConfig as _BaseConfig

    _TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover - standalone PyTorch without transformers
    _TRANSFORMERS_AVAILABLE = False

    class _BaseConfig:  # type: ignore[no-redef]
        model_type: str = ""

        def __init__(self, **kwargs: Any) -> None:
            self.output_attentions = bool(kwargs.pop("output_attentions", False))
            self.output_hidden_states = bool(kwargs.pop("output_hidden_states", False))
            self.use_return_dict = bool(kwargs.pop("use_return_dict", True))
            for k, v in kwargs.items():
                setattr(self, k, v)

        def to_dict(self) -> dict[str, Any]:
            return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

        @classmethod
        def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any):
            merged = dict(config_dict)
            merged.update(kwargs)
            return cls(**merged)

        @classmethod
        def from_json_file(cls, json_file: str):
            with open(json_file, "r", encoding="utf-8") as fh:
                return cls.from_dict(json.load(fh))

        def save_pretrained(self, save_directory: str) -> None:
            os.makedirs(save_directory, exist_ok=True)
            with open(os.path.join(save_directory, "config.json"), "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, indent=2)


class RecurrentLastKVConfig(_BaseConfig):
    """Configuration for ``RecurrentLastKVModel`` / ``RecurrentLastKVForCausalLM``.

    Supports all 4 native LastKV recurrence modes (``prev_chunk_mode``):
      - ``"blend"``:               chunk-aligned learned alpha blend on chunk ``t-1``
      - ``"replace_source"``:      direct source-layer donor replacement on chunk ``t-1``
      - ``"sliding_1c"``:          shift-invariant 2-zone sliding 1-chunk own + far donor
      - ``"sliding_1c_blend_1c"``: shift-invariant 3-zone (1c own + 1c blended + far donor)

    And both 1-layer donor KV constructions (``shared_kv_proj``):
      - ``False`` (default): reuses the source layer's own ``k_proj`` / ``v_proj`` KV directly (0 extra KV params)
      - ``True``:            projects source hidden states via shared ``deep_kv_norm`` + ``deep_kv_proj``
    """

    model_type = "recurrent_lastkv"
    keys_to_ignore_at_inference = ["past_key_values"]
    PRESET_CONFIGS: ClassVar[dict[str, dict[str, Any]]] = {
        "124m": {
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_heads": 12,
            "num_kv_heads": 12,
            "chunk_size": 4096,
            "max_position_embeddings": 32768,
            "v_gap": 95,
            "shared_kv_proj": True,
            "rope_theta": 1000000.0,
            "vocab_size": 32000,
            "prev_chunk_mode": "sliding_1c",
            "norm_eps": 1e-6,
            "tie_word_embeddings": False,
        },
        "760m": {
            "hidden_size": 1536,
            "num_hidden_layers": 24,
            "num_heads": 24,
            "num_kv_heads": 24,
            "chunk_size": 4096,
            "max_position_embeddings": 32768,
            "v_gap": 95,
            "shared_kv_proj": True,
            "rope_theta": 1000000.0,
            "vocab_size": 32000,
            "prev_chunk_mode": "sliding_1c",
            "norm_eps": 1e-6,
            "tie_word_embeddings": False,
        },
    }

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "RecurrentLastKVConfig":
        key = str(preset).strip().lower()
        if key not in cls.PRESET_CONFIGS:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(cls.PRESET_CONFIGS)}")
        cfg = dict(cls.PRESET_CONFIGS[key])
        cfg.update(overrides)
        return cls(**cfg)

    def __init__(
        self,
        hidden_size: int = 2048,
        num_hidden_layers: int = 24,
        num_heads: int = 32,
        num_kv_heads: int | None = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        use_short_conv: bool = False,
        conv_size: int = 4,
        window_size: int | None = None,
        rope_theta: float | None = 10000.0,
        max_position_embeddings: int = 2048,
        hidden_ratio: int | None = 4,
        intermediate_size: int | None = None,
        hidden_act: str = "swish",
        initializer_range: float = 0.02,
        elementwise_affine: bool | None = True,
        norm_eps: float = 1e-6,
        use_cache: bool = True,
        use_gradient_checkpointing: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        fuse_norm: bool = False,
        fuse_swiglu: bool = False,
        fuse_cross_entropy: bool = False,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = False,
        vocab_size: int = 32000,
        chunk_size: int = 1024,
        v_gap: int | None = None,
        v_layer_abs: int | None = None,
        headwise_attn_output_gate: bool = False,
        elementwise_attn_output_gate: bool = False,
        window_num: int = 1,
        prev_chunk_mode: str = "sliding_1c",
        history_mode: str = "source_only",
        blend_ratio: float | None = None,
        supervision_chunk_gap: int = 0,
        shared_kv_proj: bool = False,
        **kwargs: Any,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_heads = int(num_heads)
        self.num_kv_heads = num_kv_heads
        self.qkv_bias = bool(qkv_bias)
        self.qk_norm = bool(qk_norm)
        self.use_short_conv = bool(use_short_conv)
        self.conv_size = int(conv_size)
        self.window_size = window_size
        self.rope_theta = rope_theta
        self.max_position_embeddings = int(max_position_embeddings)

        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act

        self.initializer_range = float(initializer_range)
        self.elementwise_affine = elementwise_affine
        self.norm_eps = float(norm_eps)
        self.use_cache = bool(use_cache)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.fuse_norm = bool(fuse_norm)
        self.fuse_swiglu = bool(fuse_swiglu)
        self.fuse_cross_entropy = bool(fuse_cross_entropy)
        self.fuse_linear_cross_entropy = bool(fuse_linear_cross_entropy)
        self.use_l2warp = bool(use_l2warp)
        self.vocab_size = int(vocab_size)
        self.chunk_size = int(chunk_size)
        self.v_gap = v_gap
        self.v_layer_abs = v_layer_abs
        self.headwise_attn_output_gate = bool(headwise_attn_output_gate)
        self.elementwise_attn_output_gate = bool(elementwise_attn_output_gate)
        self.window_num = int(window_num)
        self.prev_chunk_mode = prev_chunk_mode
        self.history_mode = history_mode
        self.blend_ratio = blend_ratio
        self.supervision_chunk_gap = int(supervision_chunk_gap)
        if not isinstance(shared_kv_proj, bool):
            raise ValueError(f"`shared_kv_proj` must be a boolean, got {shared_kv_proj!r}.")
        self.shared_kv_proj = shared_kv_proj

        if self.window_num != 1:
            raise ValueError("`window_num` must be 1 for RecurrentLastKVConfig.")
        if prev_chunk_mode not in {"blend", "replace_source", "sliding_1c", "sliding_1c_blend_1c"}:
            raise ValueError(
                "`prev_chunk_mode` must be one of "
                "{'blend', 'replace_source', 'sliding_1c', 'sliding_1c_blend_1c'}, "
                f"got {prev_chunk_mode!r}."
            )
        if history_mode not in {"source_only", "fused"}:
            raise ValueError(f"`history_mode` must be 'source_only' or 'fused', got {history_mode!r}.")
        if history_mode == "fused" and prev_chunk_mode in {"sliding_1c", "sliding_1c_blend_1c"}:
            raise ValueError(f"`history_mode='fused'` is not supported with `prev_chunk_mode={prev_chunk_mode!r}`.")
        if blend_ratio is not None and not (0.0 < float(blend_ratio) <= 1.0):
            raise ValueError(f"`blend_ratio` must be in (0, 1], got {blend_ratio!r}.")
        if self.supervision_chunk_gap not in (0, 1, 2):
            raise ValueError(f"`supervision_chunk_gap` must be in {{0, 1, 2}}, got {supervision_chunk_gap!r}.")
        if v_layer_abs is not None and not (0 <= int(v_layer_abs) < self.num_hidden_layers):
            raise ValueError(f"`v_layer_abs` must be in [0, {self.num_hidden_layers}), got {v_layer_abs!r}.")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(f"`hidden_size` ({self.hidden_size}) must be divisible by `num_heads` ({self.num_heads}).")
        if num_kv_heads is not None and self.num_heads % num_kv_heads != 0:
            raise ValueError(f"`num_heads` ({self.num_heads}) must be divisible by `num_kv_heads` ({num_kv_heads}).")
        if rope_theta is None:
            raise ValueError("`rope_theta` must be a positive float.")
        if headwise_attn_output_gate and elementwise_attn_output_gate:
            raise ValueError("`headwise_attn_output_gate` and `elementwise_attn_output_gate` cannot both be True.")
        if fuse_cross_entropy and fuse_linear_cross_entropy:
            raise ValueError("`fuse_cross_entropy` and `fuse_linear_cross_entropy` cannot both be True.")
        if fuse_linear_cross_entropy:
            warnings.warn("`fuse_linear_cross_entropy` is enabled; disable if loss diverges.")

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


RecurrentTransformerConfig = RecurrentLastKVConfig

