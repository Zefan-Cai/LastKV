"""Cross-modality LastKV configuration schema.

Unifies all LastKV regimes across 3D, Video Generation, from-scratch LLM pretraining,
and post-trained frontier LLM/VLM serving:
  - ``shared_last``        : Pure 1-layer last-layer KV sharing (e.g., 3D LastKV-NVS, 24L -> 1L)
  - ``akv_local``          : 1-layer shared history + 1-chunk pre-blended local + RoPE/Gain (Video H3-33B, 50L -> 1L)
  - ``blend``              : Chunk-aligned [0..(t-1)C) donor + [(t-1)C..tC) blended + [tC..i] current
  - ``replace_source``     : Chunk-aligned pure donor replacement without blend
  - ``sliding_1c``         : Shift-invariant 2-zone sliding window (0 <= i-j < C own, i-j >= C donor)
  - ``sliding_1c_blend_1c``: Shift-invariant 3-zone sliding window (1C own + 1C blend + far donor)
  - ``chunk_blend_paged``  : Paged vLLM serving (1 donor + N consumer Sink + 3C sliding window + Mk/Mv)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

VALID_MODES = frozenset({
    "shared_last",
    "akv_local",
    "blend",
    "replace_source",
    "sliding_1c",
    "sliding_1c_blend_1c",
    "chunk_blend_paged",
})

VALID_ADAPTER_MODES = frozenset({
    "none",
    "mkmv",
    "xh_mkmv",
    "regain_rope",
})


@dataclass(frozen=True)
class LastKVConfig:
    """Unified configuration for LastKV models across modalities and train/inference modes."""

    mode: str = "shared_last"
    num_layers: int = 24
    donor_layer_ids: tuple[int, ...] = (23,)
    chunk_size: int = 1024
    sink_tokens: int = 0
    adapter_mode: str = "none"
    dyn_rank: int = 0
    blend_ratio: float | None = None
    vi_rms_norm: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported LastKV mode {self.mode!r}; expected one of {sorted(VALID_MODES)}")
        if self.adapter_mode not in VALID_ADAPTER_MODES:
            raise ValueError(
                f"Unsupported adapter_mode {self.adapter_mode!r}; expected one of {sorted(VALID_ADAPTER_MODES)}"
            )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not self.donor_layer_ids:
            raise ValueError("donor_layer_ids must contain at least one donor layer index")
        for idx in self.donor_layer_ids:
            if not (0 <= idx < self.num_layers):
                raise ValueError(f"donor layer index {idx} out of range [0, {self.num_layers})")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {self.sink_tokens}")
        if self.blend_ratio is not None and not (0.0 < float(self.blend_ratio) <= 1.0):
            raise ValueError(f"blend_ratio must be in (0, 1], got {self.blend_ratio!r}")

    @property
    def num_donor_layers(self) -> int:
        return len(self.donor_layer_ids)

    @property
    def global_kv_reduction_ratio(self) -> float:
        """Theoretical asymptotic long-context global KV reduction fraction."""
        return 1.0 - (self.num_donor_layers / float(self.num_layers))

    def is_donor(self, layer_idx: int) -> bool:
        return layer_idx in self.donor_layer_ids

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["donor_layer_ids"] = list(self.donor_layer_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LastKVConfig":
        d = dict(data)
        if "donor_layer_ids" in d and isinstance(d["donor_layer_ids"], list):
            d["donor_layer_ids"] = tuple(int(x) for x in d["donor_layer_ids"])
        return cls(**d)

    @classmethod
    def from_hf_config(cls, hf_cfg: Any) -> "LastKVConfig":
        """Extract a ``LastKVConfig`` from a HuggingFace PretrainedConfig or raw dict."""
        get = hf_cfg.get if isinstance(hf_cfg, dict) else lambda k, default=None: getattr(hf_cfg, k, default)
        text_cfg = get("text_config", None)
        tget = (
            (text_cfg.get if isinstance(text_cfg, dict) else lambda k, default=None: getattr(text_cfg, k, default))
            if text_cfg is not None
            else get
        )

        num_layers = int(tget("num_hidden_layers", get("num_layers", get("layers", 24))))
        chunk_size = int(tget("lastkv_chunk_size", tget("chunk_size", 1024)) or 1024)
        sink_tokens = int(tget("lastkv_sink_tokens", 0) or 0)

        raw_donors = tget("lastkv_donor_layers", None)
        if raw_donors is None:
            v_layer_abs = tget("v_layer_abs", None)
            raw_donors = [int(v_layer_abs)] if v_layer_abs is not None else [num_layers - 1]
        donor_tuple = tuple(int(x) for x in raw_donors)

        if tget("lastkv_chunk_size", None) is not None:
            mode = "chunk_blend_paged"
            if tget("lastkv_use_xh_mkmv", False):
                adapter_mode = "xh_mkmv"
            elif tget("lastkv_use_ph_mkmv", False) or tget("lastkv_use_mkmv", False):
                adapter_mode = "mkmv"
            else:
                adapter_mode = "none"
            dyn_rank = int(tget("lastkv_dyn_rank", 0) or 0) if tget("lastkv_use_dyn_adapter", False) else 0
        elif tget("prev_chunk_mode", None) is not None:
            mode = str(tget("prev_chunk_mode"))
            adapter_mode = "none"
            dyn_rank = 0
        else:
            mode = "shared_last"
            adapter_mode = "none"
            dyn_rank = 0

        return cls(
            mode=mode,
            num_layers=num_layers,
            donor_layer_ids=donor_tuple,
            chunk_size=chunk_size,
            sink_tokens=sink_tokens,
            adapter_mode=adapter_mode,
            dyn_rank=dyn_rank,
            blend_ratio=tget("blend_ratio", None),
            vi_rms_norm=bool(tget("vi_rms_norm", True)),
        )
