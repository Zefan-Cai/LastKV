"""Unified cross-modality LastKV Triton, Hopper cuDNN, and FlashAttention operators."""

from lastkv.ops.elementwise import (
    copy_payload_inplace_verify,
    fused_centered_rmsnorm,
    fused_rmsnorm,
    fused_sigmoid_mul,
    fused_silu_mul,
    quant_fp8_per_tensor_triton,
)
from lastkv.ops.fused_fp8k_int4v_decode import (
    FP8KInt4VKVCache,
    dequantize_fp8k_int4v,
    fused_fp8k_int4v_splitk_decode,
    quantize_fp8k_int4v,
)
from lastkv.ops.lse_merge import merge_lse_2way, merge_lse_3way
from lastkv.ops.multi_zone_attn import (
    SlidingThreeZoneFlashAttnFunc,
    SlidingTwoZoneFlashAttnFunc,
    akv_video_attention,
    dual_subspace_multi_zone_attn,
    sdpa_with_lse,
    sliding_2zone_attn,
    sliding_3zone_attn,
)
from lastkv.ops.rope_gain import (
    fused_qk_rmsnorm_rope_bhsd,
    regain_k_rope_bhsd,
    triton_regain_k_rope_bhsd,
)
from lastkv.ops.sliding_1c_kernels import (
    PackedSeqMetadata,
    chunked_linear_ce_and_logprobs,
    merge_lse_2way_tiled,
    merge_lse_2way_tiled_diff,
    sliding_1c_fullseq_attn,
    sliding_1c_varlen_attn,
    sliding_2zone_attn_v2,
)
from lastkv.ops.xh_flash_attn import (
    xh4_causal_attn_with_lse,
    xh4_causal_attn_with_lse_ref,
)

__all__ = [
    "fused_centered_rmsnorm",
    "fused_rmsnorm",
    "fused_silu_mul",
    "fused_sigmoid_mul",
    "quant_fp8_per_tensor_triton",
    "copy_payload_inplace_verify",
    "FP8KInt4VKVCache",
    "quantize_fp8k_int4v",
    "dequantize_fp8k_int4v",
    "fused_fp8k_int4v_splitk_decode",
    "merge_lse_2way",
    "merge_lse_3way",
    "merge_lse_2way_tiled",
    "merge_lse_2way_tiled_diff",
    "regain_k_rope_bhsd",
    "triton_regain_k_rope_bhsd",
    "fused_qk_rmsnorm_rope_bhsd",
    "sdpa_with_lse",
    "akv_video_attention",
    "dual_subspace_multi_zone_attn",
    "SlidingTwoZoneFlashAttnFunc",
    "SlidingThreeZoneFlashAttnFunc",
    "sliding_2zone_attn",
    "sliding_3zone_attn",
    "sliding_2zone_attn_v2",
    "sliding_1c_fullseq_attn",
    "sliding_1c_varlen_attn",
    "PackedSeqMetadata",
    "chunked_linear_ce_and_logprobs",
    "xh4_causal_attn_with_lse",
    "xh4_causal_attn_with_lse_ref",
]
