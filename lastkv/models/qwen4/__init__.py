"""Post-training SFT, RL/OPD-RL, weight sync, vLLM export, and specialist merge stack for ``LastKV-Qwen4-Preview``."""

from lastkv.models.qwen4.export_vllm import export_qwen4_lastkv_checkpoint
from lastkv.models.qwen4.merge import (
    batched_top_right_singular_vectors,
    merge_lastkv_state_dicts,
    nullspace_orthogonal_graft,
)
from lastkv.models.qwen4.qwen4_hf_patch import (
    get_qwen4_fsdp2_ignored_params,
    load_qwen4_ple_shared_cpu,
    patch_qwen4_model,
    qwen4_runtime_context,
)
from lastkv.models.qwen4.qwen4_lastkv_modes import (
    PREV_CHUNK_MODE_TO_ID,
    VALID_QWEN4_PREV_CHUNK_MODES,
    CachedTritonQSAIndexer,
    FastQwen4LastKVConfig,
    FastQwen4LastKVWrapper,
    enable_qwen4_multichunk_fsdp2,
    fold_qwen4_blend_params_for_vllm,
    qwen4_multizone_disjoint_fast_attn,
    qwen4_same_weight_fullkv_to_mode_opd_rl_step,
    resolve_prev_chunk_mode_id,
    sync_qwen4_lastkv_fp8_to_vllm_inplace,
    sync_qwen4_lastkv_to_vllm_inplace,
    triton_qwen4_fullseq_multizone_qsa_attention,
    triton_qwen4_multizone_qsa_attention,
)

__all__ = [
    "VALID_QWEN4_PREV_CHUNK_MODES",
    "PREV_CHUNK_MODE_TO_ID",
    "resolve_prev_chunk_mode_id",
    "CachedTritonQSAIndexer",
    "FastQwen4LastKVConfig",
    "FastQwen4LastKVWrapper",
    "enable_qwen4_multichunk_fsdp2",
    "qwen4_multizone_disjoint_fast_attn",
    "triton_qwen4_multizone_qsa_attention",
    "triton_qwen4_fullseq_multizone_qsa_attention",
    "qwen4_same_weight_fullkv_to_mode_opd_rl_step",
    "fold_qwen4_blend_params_for_vllm",
    "sync_qwen4_lastkv_to_vllm_inplace",
    "sync_qwen4_lastkv_fp8_to_vllm_inplace",
    "patch_qwen4_model",
    "qwen4_runtime_context",
    "get_qwen4_fsdp2_ignored_params",
    "load_qwen4_ple_shared_cpu",
    "export_qwen4_lastkv_checkpoint",
    "batched_top_right_singular_vectors",
    "nullspace_orthogonal_graft",
    "merge_lastkv_state_dicts",
]
