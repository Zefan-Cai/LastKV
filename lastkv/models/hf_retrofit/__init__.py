"""Universal HuggingFace CausalLM N -> 1L LastKV Post-Training & Inference Retrofit."""

from lastkv.models.hf_retrofit.pinned_spans import (
    detect_tool_schema_spans,
    detect_tool_schema_spans_in_text,
    normalize_pinned_spans,
    pinned_block_ids_for_spans,
)
from lastkv.models.hf_retrofit.retrofit import (
    LastKVIncrementalSession,
    LastKVRetrofitConfig,
    LastKVRetrofittedCausalLM,
    load_lastkv_retrofitted,
    retrofit_hf_causal_lm,
)

__all__ = [
    "LastKVIncrementalSession",
    "LastKVRetrofitConfig",
    "LastKVRetrofittedCausalLM",
    "retrofit_hf_causal_lm",
    "load_lastkv_retrofitted",
    "detect_tool_schema_spans",
    "detect_tool_schema_spans_in_text",
    "normalize_pinned_spans",
    "pinned_block_ids_for_spans",
]
