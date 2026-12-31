"""Unified cross-modality LastKV models (3D NVS, Video H3, From-Scratch LLM, HF Retrofit, Qwen4 Post-Train)."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lastkv.models.hf_retrofit import (
        LastKVRetrofitConfig,
        LastKVRetrofittedCausalLM,
        load_lastkv_retrofitted,
        retrofit_hf_causal_lm,
    )
    from lastkv.models.llm_base import (
        FastRecurrentLastKV,
        RecurrentLastKVConfig,
        RecurrentLastKVDecodeCache,
        RecurrentLastKVForCausalLM,
        RecurrentLastKVModel,
    )
    from lastkv.models.nvs_3d import LastKVNVSModel, NVSConfig, NVSModel, compute_rays
    from lastkv.models.qwen3_5 import (
        LastKVQwen3_5Config,
        LastKVQwen3_5Model,
        PartialRoPEDualSubspaceAdapter,
        load_lastkv_qwen3_5,
        retrofit_qwen3_5,
    )
    from lastkv.models.video_h3 import H3_33B_CONFIG, LastKVH3Model

_EXPORTS = {
    # nvs_3d
    "NVSConfig": "lastkv.models.nvs_3d",
    "LastKVNVSModel": "lastkv.models.nvs_3d",
    "NVSModel": "lastkv.models.nvs_3d",
    "compute_rays": "lastkv.models.nvs_3d",
    # video_h3
    "H3_33B_CONFIG": "lastkv.models.video_h3",
    "LastKVH3Model": "lastkv.models.video_h3",
    # llm_base
    "RecurrentLastKVConfig": "lastkv.models.llm_base",
    "RecurrentLastKVModel": "lastkv.models.llm_base",
    "RecurrentLastKVForCausalLM": "lastkv.models.llm_base",
    "FastRecurrentLastKV": "lastkv.models.llm_base",
    "RecurrentLastKVDecodeCache": "lastkv.models.llm_base",
    # hf_retrofit
    "LastKVRetrofitConfig": "lastkv.models.hf_retrofit",
    "LastKVRetrofittedCausalLM": "lastkv.models.hf_retrofit",
    "retrofit_hf_causal_lm": "lastkv.models.hf_retrofit",
    "load_lastkv_retrofitted": "lastkv.models.hf_retrofit",
    # qwen3_5
    "LastKVQwen3_5Config": "lastkv.models.qwen3_5",
    "PartialRoPEDualSubspaceAdapter": "lastkv.models.qwen3_5",
    "LastKVQwen3_5Model": "lastkv.models.qwen3_5",
    "retrofit_qwen3_5": "lastkv.models.qwen3_5",
    "load_lastkv_qwen3_5": "lastkv.models.qwen3_5",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
