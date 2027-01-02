"""Apple Silicon MLX Full-Model Integration for LastKV (`N -> 1L` Shared Global KV).

Provides:
  - ``LastKVMLXConfig`` & ``LastKVMLXSharedCache``: Rollback-safe multi-layer shared-donor KV cache
    with ``S <= chunk_size`` zero-overhead fast path and optional ``pinned_full_kv_spans``.
  - ``LastKVMLXAttention`` & ``LastKVMLXTransformer``: Runnable full multi-layer Transformer
    supporting native ``mlx.core`` (Metal on Apple Silicon) with automatic ``numpy`` CPU fallback.
  - ``retrofit_mlx_lm_model``: Drop-in patcher for ``mlx_lm``-style Qwen / Llama layer stacks.
  - ``plan_apple_silicon_memory``: Unified-memory capacity & cold-resume planner for 16GB–128GB Macs.
"""

from lastkv.integrations.mlx.memory_planner import (
    APPLE_SILICON_PROFILES,
    MODEL_ARCH_PROFILES,
    MacMemoryPlan,
    format_mac_memory_table,
    plan_apple_silicon_memory,
)
from lastkv.integrations.mlx.model import (
    HAS_MLX,
    BoundedConsumerKVState,
    LastKVMLXAttention,
    LastKVMLXConfig,
    LastKVMLXSharedCache,
    LastKVMLXTransformer,
    lse_merge_two_zone,
    retrofit_mlx_lm_model,
)

__all__ = [
    "APPLE_SILICON_PROFILES",
    "MODEL_ARCH_PROFILES",
    "HAS_MLX",
    "BoundedConsumerKVState",
    "LastKVMLXAttention",
    "LastKVMLXConfig",
    "LastKVMLXSharedCache",
    "LastKVMLXTransformer",
    "MacMemoryPlan",
    "format_mac_memory_table",
    "lse_merge_two_zone",
    "plan_apple_silicon_memory",
    "retrofit_mlx_lm_model",
]
