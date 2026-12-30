"""Native from-scratch 1-Layer LastKV LLMs (``RecurrentLastKV`` + ``FastRecurrentLastKV``).

Supports 100% ``state_dict``-identical inference and from-scratch training across
``blend``, ``replace_source``, ``sliding_1c``, and ``sliding_1c_blend_1c`` modes
(with optional ``shared_kv_proj=True`` for shared donor KV projection), including
Split-DAG / Layer-Major execution, packed ``varlen`` multi-doc training,
``O(1)`` ring-buffer incremental decode, and FSDP2 + Ulysses Context Parallelism.
"""

from lastkv.models.llm_base.configuration_recurrent_lastkv import (
    RecurrentLastKVConfig,
    RecurrentTransformerConfig,
)
from lastkv.models.llm_base.fast_recurrent import (
    FastRecurrentLastKV,
    RecurrentLastKVDecodeCache,
    enable_fsdp2_recurrent,
    gather_from_recurrent_ulysses,
    shard_for_recurrent_ulysses,
)
from lastkv.models.llm_base.modeling_recurrent_lastkv import (
    RecurrentLastKVAttention,
    RecurrentLastKVBlock,
    RecurrentLastKVForCausalLM,
    RecurrentLastKVModel,
    RecurrentLastKVPreTrainedModel,
    RecurrentTransformerForCausalLM,
    RecurrentTransformerModel,
)
from lastkv.models.llm_base.rotary import RotaryEmbedding

__all__ = [
    "RecurrentLastKVConfig",
    "RecurrentTransformerConfig",
    "RecurrentLastKVAttention",
    "RecurrentLastKVBlock",
    "RecurrentLastKVPreTrainedModel",
    "RecurrentLastKVModel",
    "RecurrentLastKVForCausalLM",
    "RecurrentTransformerModel",
    "RecurrentTransformerForCausalLM",
    "FastRecurrentLastKV",
    "RecurrentLastKVDecodeCache",
    "shard_for_recurrent_ulysses",
    "enable_fsdp2_recurrent",
    "gather_from_recurrent_ulysses",
    "RotaryEmbedding",
]
