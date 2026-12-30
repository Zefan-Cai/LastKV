"""Paged Triton kernels for sparse/dense LastKV serving (3-mode QSA & Cross-Head Dual)."""

from lastkv.ops.paged.qwen4_qsa_triton import (
    PREV_CHUNK_MODE_TO_ID,
    VALID_QWEN4_PREV_CHUNK_MODES,
    clear_qwen4_vllm_scratch,
    compute_apc_safe_sliding_window,
    qsa_lastkv_multimode_paged_attention,
    qsa_lastkv_sparse_paged_attention,
    qsa_lastkv_xhdual_multimode_paged_attention,
    qsa_lastkv_xhdual_sparse_paged_attention,
    resolve_prev_chunk_mode_id,
    warmup_qsa_lastkv_sparse_paged_attention,
    warmup_qsa_lastkv_xhdual_sparse_paged_attention,
    warmup_qsa_multimode_paged_attention,
    warmup_qsa_xhdual_multimode_paged_attention,
)

__all__ = [
    "VALID_QWEN4_PREV_CHUNK_MODES",
    "PREV_CHUNK_MODE_TO_ID",
    "resolve_prev_chunk_mode_id",
    "compute_apc_safe_sliding_window",
    "clear_qwen4_vllm_scratch",
    "qsa_lastkv_multimode_paged_attention",
    "qsa_lastkv_xhdual_multimode_paged_attention",
    "qsa_lastkv_sparse_paged_attention",
    "qsa_lastkv_xhdual_sparse_paged_attention",
    "warmup_qsa_multimode_paged_attention",
    "warmup_qsa_xhdual_multimode_paged_attention",
    "warmup_qsa_lastkv_sparse_paged_attention",
    "warmup_qsa_lastkv_xhdual_sparse_paged_attention",
]
