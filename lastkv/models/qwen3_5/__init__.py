"""Qwen3.5 Hybrid GDN + Full-Attention ``8L -> 1L`` LastKV Retrofit & Training Stack.

Targets ``Qwen/Qwen3.5-4B`` (24 GatedDeltaNet + 8 Full-Attention -> 1 Full-KV Donor ``[L23]``,
``-87.5%`` / ``8.0x`` global KV reduction, ``512 MiB`` FP16 / ``128 MiB`` Q4_0 @ 128K context)
as well as any other ``Qwen3_5ForCausalLM`` / ``Qwen3_5ForConditionalGeneration`` size.
"""

from lastkv.models.qwen3_5.retrofit_qwen3_5 import (
    CrossHeadPartialRoPEAdapter,
    LastKVQwen3_5Config,
    LastKVQwen3_5Model,
    PartialRoPEDualSubspaceAdapter,
    load_lastkv_qwen3_5,
    retrofit_qwen3_5,
)

__all__ = [
    "LastKVQwen3_5Config",
    "PartialRoPEDualSubspaceAdapter",
    "CrossHeadPartialRoPEAdapter",
    "LastKVQwen3_5Model",
    "retrofit_qwen3_5",
    "load_lastkv_qwen3_5",
]
