"""LastKV training & post-training distillation primitives (autograd ops, annealing, KL/OPD-RL losses)."""

from lastkv.ops.sliding_1c_kernels import (
    PackedSeqMetadata,
    chunked_linear_ce_and_logprobs,
    sliding_1c_fullseq_attn,
    sliding_1c_varlen_attn,
    sliding_2zone_attn_v2,
)
from lastkv.train.annealing import ProgressiveGateScheduler, SubspaceDistillLoss
from lastkv.train.autograd_ops import (
    CacheAppend,
    DifferentiableLastKVCache,
    SlidingThreeZoneFlashAttnFunc,
    SlidingTwoZoneFlashAttnFunc,
    cache_append,
    sliding_2zone_attn,
    sliding_3zone_attn,
)
from lastkv.train.losses_and_opd import (
    DeepChunkKLDistillLoss,
    chunked_stable_reinforce_plus_opd_loss,
    extract_topk_teacher_logprobs_chunked,
    same_weight_fullkv_to_lastkv_opd_rl_step,
    set_moe_router_trainable,
    sync_lastkv_weights_inplace,
)

__all__ = [
    "CacheAppend",
    "cache_append",
    "DifferentiableLastKVCache",
    "SlidingTwoZoneFlashAttnFunc",
    "SlidingThreeZoneFlashAttnFunc",
    "sliding_2zone_attn",
    "sliding_3zone_attn",
    "sliding_2zone_attn_v2",
    "sliding_1c_fullseq_attn",
    "sliding_1c_varlen_attn",
    "PackedSeqMetadata",
    "chunked_linear_ce_and_logprobs",
    "ProgressiveGateScheduler",
    "SubspaceDistillLoss",
    "DeepChunkKLDistillLoss",
    "set_moe_router_trainable",
    "extract_topk_teacher_logprobs_chunked",
    "chunked_stable_reinforce_plus_opd_loss",
    "same_weight_fullkv_to_lastkv_opd_rl_step",
    "sync_lastkv_weights_inplace",
]
