# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the LastKV project
"""Unified vLLM V1 Paged Triton Rollout Overlay for Qwen4-35B-A3B LastKV:
  - `blend` (`PREV_CHUNK_MODE=0`):               chunk-aligned t-1 blend, `sliding_window = 3 * C`
  - `sliding_1c` (`PREV_CHUNK_MODE=1`):          shift-invariant 1C own + far donor (zero alpha!),
                                                                 APC-safe `sliding_window = C + block_size` (`2*C` @ `bs=2048`, `-33.3%` window!)
  - `sliding_1c_blend_1c` (`PREV_CHUNK_MODE=2`): shift-invariant 1C own + 1C blend + far donor,
                                                                 APC-safe `sliding_window = 2 * C + block_size` (`3*C` @ `bs=2048`, `0%` extra KV vs Base!)

Key vLLM Hopper Rollout Optimizations (All 3 Modes, 100% Non-Destructive In-Memory Overlay):
  1. Constexpr-Specialized Split-K Paged Triton QSA Kernels (`PREV_CHUNK_MODE` in `{0, 1, 2}`,
     `DONOR_AFTER_CONSUMER` in `{False, True}`):
     - Eliminates `alpha_k/v` HBM loads & blend arithmetic at compile time for `sliding_1c`,
     - Exact shift-invariant `1C own + 1C blend` (`sliding_1c_blend_1c`) with 100% unaligned APC parity (`pos=6500`),
     - Layer-order-aware `DONOR_AFTER_CONSUMER`: `L31, L35, L39` (which follow donor `L27`) never falsely
       clamp tokens `>= batch_start_pos` to Own KV even when `max_num_batched_tokens > C`!
     - Full BF16 & FP8 (`float8_e4m3fn` / `uint8`) KV cache + `NUM_SPLITS >= 1` + PDL + `HAS_LO` support.
  2. Zero-Allocation Pre-Allocated `_QWEN4_VLLM_SCRATCH` Buffer Pool (eliminates 54+ dynamic CUDA
     allocations/forward step across 9 consumer layers; 100% CUDA-Graph capture safe!).
  3. Batched-`bmm` Fast Cross-Head Dual-Q + Bounded Nonlinear `DynQ`/`DynO` Projections
     (`_fast_qwen4_xh_dual_q` & `_fast_qwen4_xh_combine`), cutting per-layer PyTorch launch overhead
     from 23+ eager `einsum`s down to batched cuBLAS BF16/FP32 GEMMs.
"""

from __future__ import annotations

from dataclasses import replace as _dc_replace
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

VALID_QWEN4_PREV_CHUNK_MODES = ("blend", "replace_source", "sliding_1c", "sliding_1c_blend_1c")
PREV_CHUNK_MODE_TO_ID: Dict[str, int] = {
    "blend": 0,
    "replace_source": 0,
    "sliding_1c": 1,
    "sliding_1c_blend_1c": 2,
}


def resolve_prev_chunk_mode_id(mode: str) -> int:
    key = str(mode or "blend").strip().lower()
    if key not in PREV_CHUNK_MODE_TO_ID:
        raise ValueError(
            f"Unsupported LastKV prev_chunk_mode={mode!r}; expected one of {VALID_QWEN4_PREV_CHUNK_MODES}"
        )
    return PREV_CHUNK_MODE_TO_ID[key]

# Pre-allocated scratch pool keyed by (device, dtype) -> eliminates per-layer torch.empty!
_QWEN4_VLLM_SCRATCH: Dict[Tuple[torch.device, torch.dtype], Dict[str, torch.Tensor]] = {}
# Cached packed weights for 1-KV all-16-heads Hopper WGMMA fast path
_QWEN4_VLLM_PACKED_W: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
_VLLM_QSA_HELPERS_CACHE: Optional[Tuple[Any, Any, Any, Any]] = None
_DEV_SM100_CACHE: Dict[Any, bool] = {}


def _get_scratch_tensor(
    device: torch.device,
    dtype: torch.dtype,
    name: str,
    shape: Tuple[int, ...],
) -> torch.Tensor:
    elems = 1
    for s in shape:
        elems *= int(s)
    if elems * dtype.itemsize > 16 * 1024 * 1024:
        # Avoid pinning large prefill/profile_run buffers (~920 MiB at mb=16384) away from vLLM's KV cache!
        return torch.empty(shape, dtype=dtype, device=device)
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        # Never mutate/grow shared cache inside a CUDA Graph capture if undersized!
        entry = _QWEN4_VLLM_SCRATCH.get((device, dtype))
        if entry is not None:
            buf = entry.get(name)
            if buf is not None and buf.numel() >= elems:
                return buf[:elems].view(shape)
        return torch.empty(shape, dtype=dtype, device=device)

    entry = _QWEN4_VLLM_SCRATCH.setdefault((device, dtype), {})
    buf = entry.get(name)
    if buf is None or buf.numel() < elems:
        alloc = max(elems, int(elems * 1.25))
        buf = torch.empty(alloc, dtype=dtype, device=device)
        entry[name] = buf
    return buf[:elems].view(shape)


def clear_qwen4_vllm_scratch() -> None:
    _QWEN4_VLLM_SCRATCH.clear()
    _QWEN4_VLLM_PACKED_W.clear()


def compute_apc_safe_sliding_window(mode: str, chunk_size: int, block_size: int) -> int:
    """Exact APC-safe vLLM `SlidingWindowManager` window preventing unaligned-prefix block eviction.

    When Qwen4's GDN layers force `block_size = 2048 == chunk_size`:
      - `blend`:               `3 * C` = `6144`
      - `sliding_1c`:          `C + block_size` = `4096` (`-33.3%` consumer window vs `blend`!)
      - `sliding_1c_blend_1c`: `2 * C + block_size` = `6144` (`0%` extra KV vs `blend`!)
    """
    mode_id = resolve_prev_chunk_mode_id(mode)
    cs = int(chunk_size)
    # Note: vLLM V1's unify_hybrid_kv_cache_specs raises Qwen4 block_size to ~2112 AFTER get_kv_cache_config;
    # clamping bs_eff >= cs ensures `sliding_1c` stays >= 2*cs (2 blocks) and `sliding_1c_blend_1c` stays >= 3*cs (3 blocks)!
    bs_eff = max(int(block_size), cs)
    if mode_id == 0:
        return 3 * cs
    if mode_id == 1:
        return cs + bs_eff
    return 2 * cs + bs_eff


# Safe fallback dequant / config helpers so kernels work both inside vLLM V1 and standalone!
@triton.jit
def _maybe_dequant_local(x):
    return x if x.dtype == tl.float16 else x.to(tl.bfloat16)


def _get_vllm_qsa_helpers():
    global _VLLM_QSA_HELPERS_CACHE
    if _VLLM_QSA_HELPERS_CACHE is not None:
        return _VLLM_QSA_HELPERS_CACHE
    try:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import (
            _maybe_dequant as v_deq,
            _qsa_merge_splitk_kernel as v_merge,
            _select_config as v_sel,
        )
        from vllm.platforms import current_platform as v_plat

        _VLLM_QSA_HELPERS_CACHE = (v_deq, v_merge, v_sel, v_plat)
    except Exception:
        _VLLM_QSA_HELPERS_CACHE = (None, None, None, None)
    return _VLLM_QSA_HELPERS_CACHE


def _select_config_fallback(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    selection_width: int,
    is_fp8: bool,
) -> Tuple[int, int, int, int]:
    block_n = 64
    num_tiles = triton.cdiv(selection_width, block_n)
    if (not use_prefill_config) and num_rows <= 8:
        num_splits = min(8, max(1, num_tiles))
    elif (not use_prefill_config) and num_rows <= 32:
        num_splits = min(4, max(1, num_tiles))
    else:
        num_splits = 1
    warps = 4
    return block_n, warps, num_tiles, num_splits


# =============================================================================
# 1. Constexpr-Specialized 3-Mode Paged Triton QSA Kernels (Plain / MkMv)
# =============================================================================


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_requests",
        "own_num_cache_blocks",
        "donor_num_cache_blocks",
    ]
)
def _qsa_multimode_paged_gqa_splitk_kernel(
    q_ptr,
    q_past_ptr,
    own_k_cache_ptr,
    own_v_cache_ptr,
    donor_k_cache_ptr,
    donor_v_cache_ptr,
    indices_ptr,
    valid_counts_ptr,
    own_block_table_ptr,
    donor_block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    alpha_k_ptr,
    alpha_v_ptr,
    partial_output_ptr,
    partial_output_donor_ptr,
    partial_lse_ptr,
    output_ptr,
    output_donor_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_qp_row,
    stride_qp_head,
    stride_ok_block,
    stride_ok_token,
    stride_ok_head,
    stride_ov_block,
    stride_ov_token,
    stride_ov_head,
    stride_dk_block,
    stride_dk_token,
    stride_dk_head,
    stride_dv_block,
    stride_dv_token,
    stride_dv_head,
    stride_indices_row,
    stride_valid_counts,
    stride_own_table_req,
    stride_donor_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_donor_row,
    stride_output_donor_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    own_num_cache_blocks,
    donor_num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    OWN_PAGE_TABLE_WIDTH: tl.constexpr,
    DONOR_PAGE_TABLE_WIDTH: tl.constexpr,
    LASTKV_CHUNK: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    HAS_MKMV: tl.constexpr,
    PREV_CHUNK_MODE: tl.constexpr,       # 0=blend, 1=sliding_1c, 2=sliding_1c_blend_1c
    DONOR_AFTER_CONSUMER: tl.constexpr,  # True if donor_layer > consumer_layer
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    USE_OWN_IF_RESIDENT: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(valid_counts_ptr + row * stride_valid_counts)
    query_pos = tl.load(logical_positions_ptr + row).to(tl.int32)
    if DONOR_AFTER_CONSUMER:
        req_seq_len = tl.load(seq_lens_ptr + safe_request).to(tl.int32)
        q_loc_s = tl.load(query_start_loc_ptr + safe_request).to(tl.int32)
        q_loc_e = tl.load(query_start_loc_ptr + safe_request + 1).to(tl.int32)
        batch_start_pos = req_seq_len - (q_loc_e - q_loc_s)
    else:
        batch_start_pos = 2147483647

    if PREV_CHUNK_MODE == 0:
        cur_chunk_start = (query_pos // LASTKV_CHUNK) * LASTKV_CHUNK
        prev_chunk_start = tl.maximum(cur_chunk_start - LASTKV_CHUNK, 0)
    elif PREV_CHUNK_MODE == 1:
        win1_start = tl.maximum(query_pos - LASTKV_CHUNK + 1, 0)
    else:
        win1_start = tl.maximum(query_pos - LASTKV_CHUNK + 1, 0)
        win2_start = tl.maximum(query_pos - 2 * LASTKV_CHUNK + 1, 0)

    if PREV_CHUNK_MODE != 1:
        ak = tl.load(alpha_k_ptr + kv_head).to(tl.float32)
        av = tl.load(alpha_v_ptr + kv_head).to(tl.float32)
        om_ak = 1.0 - ak
        om_av = 1.0 - av
    else:
        ak = 0.0
        av = 0.0
        om_ak = 1.0
        om_av = 1.0

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE

    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    if HAS_MKMV:
        query_past = tl.load(
            q_past_ptr
            + row * stride_qp_row
            + (first_head + head_offsets[:, None]) * stride_qp_head
            + dim_offsets[None, :],
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
    else:
        query_past = query

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_own = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    if HAS_MKMV:
        acc_donor = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(selected_token, 0)
        base_valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)

        if PREV_CHUNK_MODE == 0:
            is_cur = selected_token >= cur_chunk_start
            if DONOR_AFTER_CONSUMER:
                is_cur = is_cur | (selected_token >= batch_start_pos)
            if SINK_TOKENS > 0:
                is_cur = is_cur | (selected_token < SINK_TOKENS)
            is_prev = (selected_token >= prev_chunk_start) & (~is_cur)
        elif PREV_CHUNK_MODE == 1:
            is_cur = selected_token >= win1_start
            if DONOR_AFTER_CONSUMER:
                is_cur = is_cur | (selected_token >= batch_start_pos)
            if SINK_TOKENS > 0:
                is_cur = is_cur | (selected_token < SINK_TOKENS)
            is_prev = selected_token < -2
        else:
            is_cur = selected_token >= win1_start
            if DONOR_AFTER_CONSUMER:
                is_cur = is_cur | (selected_token >= batch_start_pos)
            if SINK_TOKENS > 0:
                is_cur = is_cur | (selected_token < SINK_TOKENS)
            is_prev = (selected_token >= win2_start) & (~is_cur)

        need_own = base_valid & (is_cur | is_prev)
        need_donor = base_valid & (~is_cur)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE

        any_own = tl.max(need_own.to(tl.int32), axis=0) > 0
        any_donor = tl.max(need_donor.to(tl.int32), axis=0) > 0

        if not any_own:
            donor_valid = need_donor & (selected_page < DONOR_PAGE_TABLE_WIDTH)
            donor_phys = tl.load(
                donor_block_table_ptr
                + safe_request * stride_donor_table_req
                + tl.minimum(selected_page, DONOR_PAGE_TABLE_WIDTH - 1),
                mask=donor_valid,
                other=-1,
            )
            donor_valid &= (donor_phys >= 0) & (donor_phys < donor_num_cache_blocks)
            safe_donor_page = tl.maximum(donor_phys, 0).to(tl.int64)
            keys = tl.load(
                donor_k_cache_ptr
                + safe_donor_page[None, :] * stride_dk_block
                + page_offset[None, :] * stride_dk_token
                + kv_head * stride_dk_head
                + dim_offsets[:, None],
                mask=donor_valid[None, :],
                other=0.0,
            )
            if keys.dtype != query_past.dtype:
                keys = keys.to(query_past.dtype)
            scores = tl.dot(query_past, keys) * score_scale
            scores = tl.where(donor_valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(donor_valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            values = tl.load(
                donor_v_cache_ptr
                + safe_donor_page[:, None] * stride_dv_block
                + page_offset[:, None] * stride_dv_token
                + kv_head * stride_dv_head
                + dim_offsets[None, :],
                mask=donor_valid[:, None],
                other=0.0,
            )
            values = _maybe_dequant_local(values)
            if HAS_MKMV:
                acc_own = acc_own * alpha[:, None]
                acc_donor = tl.dot(probabilities.to(values.dtype), values, acc=acc_donor * alpha[:, None])
            else:
                acc_own = tl.dot(probabilities.to(values.dtype), values, acc=acc_own * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
        elif not any_donor:
            own_valid = need_own & (selected_page < OWN_PAGE_TABLE_WIDTH)
            own_phys = tl.load(
                own_block_table_ptr
                + safe_request * stride_own_table_req
                + tl.minimum(selected_page, OWN_PAGE_TABLE_WIDTH - 1),
                mask=own_valid,
                other=-1,
            )
            own_valid &= (own_phys >= 0) & (own_phys < own_num_cache_blocks)
            safe_own_page = tl.maximum(own_phys, 0).to(tl.int64)
            keys = tl.load(
                own_k_cache_ptr
                + safe_own_page[None, :] * stride_ok_block
                + page_offset[None, :] * stride_ok_token
                + kv_head * stride_ok_head
                + dim_offsets[:, None],
                mask=own_valid[None, :],
                other=0.0,
            )
            if keys.dtype != query.dtype:
                keys = keys.to(query.dtype)
            scores = tl.dot(query, keys) * score_scale
            scores = tl.where(own_valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(own_valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            values = tl.load(
                own_v_cache_ptr
                + safe_own_page[:, None] * stride_ov_block
                + page_offset[:, None] * stride_ov_token
                + kv_head * stride_ov_head
                + dim_offsets[None, :],
                mask=own_valid[:, None],
                other=0.0,
            )
            values = _maybe_dequant_local(values)
            acc_own = tl.dot(probabilities.to(values.dtype), values, acc=acc_own * alpha[:, None])
            if HAS_MKMV:
                acc_donor = acc_donor * alpha[:, None]
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
        else:
            own_valid = need_own & (selected_page < OWN_PAGE_TABLE_WIDTH)
            own_phys = tl.load(
                own_block_table_ptr
                + safe_request * stride_own_table_req
                + tl.minimum(selected_page, OWN_PAGE_TABLE_WIDTH - 1),
                mask=own_valid,
                other=-1,
            )
            own_valid &= (own_phys >= 0) & (own_phys < own_num_cache_blocks)
            safe_own_page = tl.maximum(own_phys, 0).to(tl.int64)

            donor_valid = need_donor & (selected_page < DONOR_PAGE_TABLE_WIDTH)
            donor_phys = tl.load(
                donor_block_table_ptr
                + safe_request * stride_donor_table_req
                + tl.minimum(selected_page, DONOR_PAGE_TABLE_WIDTH - 1),
                mask=donor_valid,
                other=-1,
            )
            donor_valid &= (donor_phys >= 0) & (donor_phys < donor_num_cache_blocks)
            safe_donor_page = tl.maximum(donor_phys, 0).to(tl.int64)

            if PREV_CHUNK_MODE == 1:
                valid = tl.where(is_cur, own_valid, donor_valid)
            else:
                valid = tl.where(is_cur, own_valid, tl.where(is_prev, own_valid & donor_valid, donor_valid))

            own_k = tl.load(
                own_k_cache_ptr
                + safe_own_page[None, :] * stride_ok_block
                + page_offset[None, :] * stride_ok_token
                + kv_head * stride_ok_head
                + dim_offsets[:, None],
                mask=own_valid[None, :],
                other=0.0,
            )
            donor_k = tl.load(
                donor_k_cache_ptr
                + safe_donor_page[None, :] * stride_dk_block
                + page_offset[None, :] * stride_dk_token
                + kv_head * stride_dk_head
                + dim_offsets[:, None],
                mask=donor_valid[None, :],
                other=0.0,
            )
            if own_k.dtype != query.dtype:
                own_k = own_k.to(query.dtype)
            if donor_k.dtype != query_past.dtype:
                donor_k = donor_k.to(query_past.dtype)

            s_own = tl.dot(query, own_k)
            s_don = tl.dot(query_past, donor_k)
            if PREV_CHUNK_MODE == 1:
                scores = tl.where(is_cur[None, :], s_own, s_don) * score_scale
            else:
                scores = tl.where(is_cur[None, :], s_own, tl.where(is_prev[None, :], om_ak * s_don + ak * s_own, s_don)) * score_scale

            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)

            own_v = _maybe_dequant_local(
                tl.load(
                    own_v_cache_ptr
                    + safe_own_page[:, None] * stride_ov_block
                    + page_offset[:, None] * stride_ov_token
                    + kv_head * stride_ov_head
                    + dim_offsets[None, :],
                    mask=own_valid[:, None],
                    other=0.0,
                )
            )
            donor_v = _maybe_dequant_local(
                tl.load(
                    donor_v_cache_ptr
                    + safe_donor_page[:, None] * stride_dv_block
                    + page_offset[:, None] * stride_dv_token
                    + kv_head * stride_dv_head
                    + dim_offsets[None, :],
                    mask=donor_valid[:, None],
                    other=0.0,
                )
            )

            if PREV_CHUNK_MODE == 1:
                p_own = tl.where(is_cur[None, :], probabilities, 0.0)
                p_don = tl.where(is_cur[None, :], 0.0, probabilities)
            else:
                p_own = tl.where(is_cur[None, :], probabilities, tl.where(is_prev[None, :], av * probabilities, 0.0))
                p_don = tl.where(is_cur[None, :], 0.0, tl.where(is_prev[None, :], om_av * probabilities, probabilities))

            if HAS_MKMV:
                acc_own = tl.dot(p_own.to(own_v.dtype), own_v, acc=acc_own * alpha[:, None])
                acc_donor = tl.dot(p_don.to(donor_v.dtype), donor_v, acc=acc_donor * alpha[:, None])
            else:
                acc_own = tl.dot(p_own.to(own_v.dtype), own_v, acc=acc_own * alpha[:, None])
                acc_own = tl.dot(p_don.to(donor_v.dtype), donor_v, acc=acc_own)

            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    norm_own = tl.where(has_values[:, None], acc_own * inv_normalizer[:, None], 0.0)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        if HAS_MKMV:
            norm_don = tl.where(has_values[:, None], acc_donor * inv_normalizer[:, None], 0.0)
            tl.store(
                output_ptr
                + row * stride_output_row
                + (first_head + head_offsets[:, None]) * stride_output_head
                + dim_offsets[None, :],
                norm_own.to(output_ptr.dtype.element_ty),
                mask=output_mask,
            )
            tl.store(
                output_donor_ptr
                + row * stride_output_donor_row
                + (first_head + head_offsets[:, None]) * stride_output_donor_head
                + dim_offsets[None, :],
                norm_don.to(output_donor_ptr.dtype.element_ty),
                mask=output_mask,
            )
        else:
            norm_own = norm_own.to(output_ptr.dtype.element_ty)
            output_gate = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + (first_head + head_offsets[:, None]) * stride_output_gate_head
                + dim_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            norm_own = norm_own.to(tl.float32) * tl.sigmoid(output_gate)
            tl.store(
                output_ptr
                + row * stride_output_row
                + (first_head + head_offsets[:, None]) * stride_output_head
                + dim_offsets[None, :],
                norm_own,
                mask=output_mask,
            )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        po_off = (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM + dim_offsets[None, :]
        tl.store(partial_output_ptr + po_off, norm_own, mask=output_mask)
        if HAS_MKMV:
            norm_don = tl.where(has_values[:, None], acc_donor * inv_normalizer[:, None], 0.0)
            tl.store(partial_output_donor_ptr + po_off, norm_don, mask=output_mask)
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_multimode_merge_dual_kernel(
    partial_own_ptr,
    partial_don_ptr,
    partial_lse_ptr,
    out_own_ptr,
    out_don_ptr,
    stride_o_row,
    stride_o_head,
    stride_od_row,
    stride_od_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    splits = tl.arange(0, BLOCK_SPLITS)
    s_valid = splits < NUM_SPLITS
    dims = tl.arange(0, HEAD_DIM)
    p_rows = splits.to(tl.int64) * num_rows + row
    lse = tl.load(partial_lse_ptr + p_rows * NUM_QUERY_HEADS + head, mask=s_valid, other=-float("inf"))
    m_max = tl.max(lse, axis=0)
    has_val = m_max > -float("inf")
    w = tl.where(s_valid & has_val, tl.math.exp2(lse - tl.where(has_val, m_max, 0.0)), 0.0)
    denom = tl.sum(w, axis=0)
    inv_d = 1.0 / tl.maximum(denom, 1.0e-20)
    po_off = (p_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM + dims[None, :]
    po = tl.load(partial_own_ptr + po_off, mask=s_valid[:, None], other=0.0)
    pd = tl.load(partial_don_ptr + po_off, mask=s_valid[:, None], other=0.0)
    m_own = tl.where(denom > 0.0, tl.sum(po * w[:, None], axis=0) * inv_d, 0.0)
    m_don = tl.where(denom > 0.0, tl.sum(pd * w[:, None], axis=0) * inv_d, 0.0)
    tl.store(out_own_ptr + row * stride_o_row + head * stride_o_head + dims, m_own.to(out_own_ptr.dtype.element_ty))
    tl.store(out_don_ptr + row * stride_od_row + head * stride_od_head + dims, m_don.to(out_don_ptr.dtype.element_ty))


@triton.jit
def _qsa_multimode_merge_single_gated_kernel(
    partial_own_ptr,
    partial_lse_ptr,
    out_ptr,
    output_gate_ptr,
    stride_o_row,
    stride_o_head,
    stride_g_row,
    stride_g_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    splits = tl.arange(0, BLOCK_SPLITS)
    s_valid = splits < NUM_SPLITS
    dims = tl.arange(0, HEAD_DIM)
    p_rows = splits.to(tl.int64) * num_rows + row
    lse = tl.load(partial_lse_ptr + p_rows * NUM_QUERY_HEADS + head, mask=s_valid, other=-float("inf"))
    m_max = tl.max(lse, axis=0)
    has_val = m_max > -float("inf")
    w = tl.where(s_valid & has_val, tl.math.exp2(lse - tl.where(has_val, m_max, 0.0)), 0.0)
    denom = tl.sum(w, axis=0)
    inv_d = 1.0 / tl.maximum(denom, 1.0e-20)
    po_off = (p_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM + dims[None, :]
    po = tl.load(partial_own_ptr + po_off, mask=s_valid[:, None], other=0.0)
    m_own = tl.where(denom > 0.0, tl.sum(po * w[:, None], axis=0) * inv_d, 0.0)
    g_val = tl.load(output_gate_ptr + row * stride_g_row + head * stride_g_head + dims).to(tl.float32)
    tl.store(
        out_ptr + row * stride_o_row + head * stride_o_head + dims,
        (m_own * tl.sigmoid(g_val)).to(out_ptr.dtype.element_ty),
    )


# =============================================================================
# 2. Constexpr-Specialized 3-Mode Paged Triton QSA Cross-Head Dual-Donor Kernel
# =============================================================================


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_requests",
        "own_num_cache_blocks",
        "hi_num_cache_blocks",
        "lo_num_cache_blocks",
    ]
)
def _qsa_xhdual_multimode_paged_gqa_splitk_kernel(
    q_ptr,
    q_hi0_ptr,
    q_hi1_ptr,
    q_lo0_ptr,
    q_lo1_ptr,
    own_k_cache_ptr,
    own_v_cache_ptr,
    hi_k_cache_ptr,
    hi_v_cache_ptr,
    lo_k_cache_ptr,
    lo_v_cache_ptr,
    indices_ptr,
    valid_counts_ptr,
    own_block_table_ptr,
    hi_block_table_ptr,
    lo_block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    alpha_k_ptr,
    alpha_v_ptr,
    part_own_ptr,
    part_hi0_ptr,
    part_hi1_ptr,
    part_lo0_ptr,
    part_lo1_ptr,
    part_lse_ptr,
    out_own_ptr,
    out_hi0_ptr,
    out_hi1_ptr,
    out_lo0_ptr,
    out_lo1_ptr,
    softmax_scale,
    output_scale,
    stride_q_row,
    stride_q_head,
    stride_ok_block,
    stride_ok_token,
    stride_ok_head,
    stride_ov_block,
    stride_ov_token,
    stride_ov_head,
    stride_hk_block,
    stride_hk_token,
    stride_hk_head,
    stride_hv_block,
    stride_hv_token,
    stride_hv_head,
    stride_lk_block,
    stride_lk_token,
    stride_lk_head,
    stride_lv_block,
    stride_lv_token,
    stride_lv_head,
    stride_indices_row,
    stride_valid_counts,
    stride_own_table_req,
    stride_hi_table_req,
    stride_lo_table_req,
    stride_o_row,
    stride_o_head,
    num_rows,
    own_num_cache_blocks,
    hi_num_cache_blocks,
    lo_num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    OWN_PAGE_TABLE_WIDTH: tl.constexpr,
    HI_PAGE_TABLE_WIDTH: tl.constexpr,
    LO_PAGE_TABLE_WIDTH: tl.constexpr,
    LASTKV_CHUNK: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    HAS_LO: tl.constexpr,
    PREV_CHUNK_MODE: tl.constexpr,       # 0=blend, 1=sliding_1c, 2=sliding_1c_blend_1c
    DONOR_AFTER_CONSUMER: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    USE_OWN_IF_RESIDENT: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(valid_counts_ptr + row * stride_valid_counts)
    query_pos = tl.load(logical_positions_ptr + row).to(tl.int32)
    if DONOR_AFTER_CONSUMER:
        req_seq_len = tl.load(seq_lens_ptr + safe_request).to(tl.int32)
        q_loc_s = tl.load(query_start_loc_ptr + safe_request).to(tl.int32)
        q_loc_e = tl.load(query_start_loc_ptr + safe_request + 1).to(tl.int32)
        batch_start_pos = req_seq_len - (q_loc_e - q_loc_s)
    else:
        batch_start_pos = 2147483647

    if PREV_CHUNK_MODE == 0:
        cur_chunk_start = (query_pos // LASTKV_CHUNK) * LASTKV_CHUNK
        prev_chunk_start = tl.maximum(cur_chunk_start - LASTKV_CHUNK, 0)
    elif PREV_CHUNK_MODE == 1:
        win1_start = tl.maximum(query_pos - LASTKV_CHUNK + 1, 0)
    else:
        win1_start = tl.maximum(query_pos - LASTKV_CHUNK + 1, 0)
        win2_start = tl.maximum(query_pos - 2 * LASTKV_CHUNK + 1, 0)

    if PREV_CHUNK_MODE != 1:
        ak = tl.load(alpha_k_ptr + kv_head).to(tl.float32)
        av = tl.load(alpha_v_ptr + kv_head).to(tl.float32)
        om_ak = 1.0 - ak
        om_av = 1.0 - av
    else:
        ak = 0.0
        av = 0.0
        om_ak = 1.0
        om_av = 1.0

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    q_mask = head_offsets[:, None] < GROUP_SIZE
    q_off = row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head + dim_offsets[None, :]

    q = tl.load(q_ptr + q_off, mask=q_mask, other=0.0)
    qh0 = tl.load(q_hi0_ptr + q_off, mask=q_mask, other=0.0)
    qh1 = tl.load(q_hi1_ptr + q_off, mask=q_mask, other=0.0)
    if HAS_LO:
        ql0 = tl.load(q_lo0_ptr + q_off, mask=q_mask, other=0.0)
        ql1 = tl.load(q_lo1_ptr + q_off, mask=q_mask, other=0.0)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_own = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    acc_h0 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    acc_h1 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    if HAS_LO:
        acc_l0 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        acc_l1 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(selected_token, 0)
        base_valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)

        if PREV_CHUNK_MODE == 0:
            is_cur = selected_token >= cur_chunk_start
            if DONOR_AFTER_CONSUMER:
                is_cur = is_cur | (selected_token >= batch_start_pos)
            if SINK_TOKENS > 0:
                is_cur = is_cur | (selected_token < SINK_TOKENS)
            is_prev = (selected_token >= prev_chunk_start) & (~is_cur)
        elif PREV_CHUNK_MODE == 1:
            is_cur = selected_token >= win1_start
            if DONOR_AFTER_CONSUMER:
                is_cur = is_cur | (selected_token >= batch_start_pos)
            if SINK_TOKENS > 0:
                is_cur = is_cur | (selected_token < SINK_TOKENS)
            is_prev = selected_token < -2
        else:
            is_cur = selected_token >= win1_start
            if DONOR_AFTER_CONSUMER:
                is_cur = is_cur | (selected_token >= batch_start_pos)
            if SINK_TOKENS > 0:
                is_cur = is_cur | (selected_token < SINK_TOKENS)
            is_prev = (selected_token >= win2_start) & (~is_cur)

        need_own = base_valid & (is_cur | is_prev)
        need_donor = base_valid & (~is_cur)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE

        any_own = tl.max(need_own.to(tl.int32), axis=0) > 0
        any_donor = tl.max(need_donor.to(tl.int32), axis=0) > 0

        if not any_own:
            hi_valid = need_donor & (selected_page < HI_PAGE_TABLE_WIDTH)
            hi_phys = tl.load(
                hi_block_table_ptr
                + safe_request * stride_hi_table_req
                + tl.minimum(selected_page, HI_PAGE_TABLE_WIDTH - 1),
                mask=hi_valid,
                other=-1,
            )
            hi_valid &= (hi_phys >= 0) & (hi_phys < hi_num_cache_blocks)
            safe_hi_page = tl.maximum(hi_phys, 0).to(tl.int64)
            hk_base = safe_hi_page * stride_hk_block + page_offset * stride_hk_token
            hv_base = safe_hi_page * stride_hv_block + page_offset * stride_hv_token
            kh0 = tl.load(hi_k_cache_ptr + hk_base[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            kh1 = tl.load(hi_k_cache_ptr + (hk_base + stride_hk_head)[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            if kh0.dtype != qh0.dtype:
                kh0 = kh0.to(qh0.dtype)
                kh1 = kh1.to(qh1.dtype)
            scores = tl.dot(qh0, kh0) + tl.dot(qh1, kh1)
            valid = hi_valid
            if HAS_LO:
                lo_valid = need_donor & (selected_page < LO_PAGE_TABLE_WIDTH)
                lo_phys = tl.load(
                    lo_block_table_ptr
                    + safe_request * stride_lo_table_req
                    + tl.minimum(selected_page, LO_PAGE_TABLE_WIDTH - 1),
                    mask=lo_valid,
                    other=-1,
                )
                lo_valid &= (lo_phys >= 0) & (lo_phys < lo_num_cache_blocks)
                safe_lo_page = tl.maximum(lo_phys, 0).to(tl.int64)
                lk_base = safe_lo_page * stride_lk_block + page_offset * stride_lk_token
                lv_base = safe_lo_page * stride_lv_block + page_offset * stride_lv_token
                kl0 = tl.load(lo_k_cache_ptr + lk_base[None, :] + dim_offsets[:, None], mask=lo_valid[None, :], other=0.0)
                kl1 = tl.load(lo_k_cache_ptr + (lk_base + stride_lk_head)[None, :] + dim_offsets[:, None], mask=lo_valid[None, :], other=0.0)
                if kl0.dtype != ql0.dtype:
                    kl0 = kl0.to(ql0.dtype)
                    kl1 = kl1.to(ql1.dtype)
                scores = scores + tl.dot(ql0, kl0) + tl.dot(ql1, kl1)
                valid = hi_valid & lo_valid
            scores = scores * score_scale
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            vh0 = _maybe_dequant_local(tl.load(hi_v_cache_ptr + hv_base[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0))
            vh1 = _maybe_dequant_local(tl.load(hi_v_cache_ptr + (hv_base + stride_hv_head)[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0))
            p_v = probabilities.to(vh0.dtype)
            acc_own = acc_own * alpha[:, None]
            acc_h0 = tl.dot(p_v, vh0, acc=acc_h0 * alpha[:, None])
            acc_h1 = tl.dot(p_v, vh1, acc=acc_h1 * alpha[:, None])
            if HAS_LO:
                vl0 = _maybe_dequant_local(tl.load(lo_v_cache_ptr + lv_base[:, None] + dim_offsets[None, :], mask=lo_valid[:, None], other=0.0))
                vl1 = _maybe_dequant_local(tl.load(lo_v_cache_ptr + (lv_base + stride_lv_head)[:, None] + dim_offsets[None, :], mask=lo_valid[:, None], other=0.0))
                acc_l0 = tl.dot(p_v, vl0, acc=acc_l0 * alpha[:, None])
                acc_l1 = tl.dot(p_v, vl1, acc=acc_l1 * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
        elif not any_donor:
            own_valid = need_own & (selected_page < OWN_PAGE_TABLE_WIDTH)
            own_phys = tl.load(
                own_block_table_ptr
                + safe_request * stride_own_table_req
                + tl.minimum(selected_page, OWN_PAGE_TABLE_WIDTH - 1),
                mask=own_valid,
                other=-1,
            )
            own_valid &= (own_phys >= 0) & (own_phys < own_num_cache_blocks)
            safe_own_page = tl.maximum(own_phys, 0).to(tl.int64)
            keys = tl.load(
                own_k_cache_ptr
                + safe_own_page[None, :] * stride_ok_block
                + page_offset[None, :] * stride_ok_token
                + kv_head * stride_ok_head
                + dim_offsets[:, None],
                mask=own_valid[None, :],
                other=0.0,
            )
            if keys.dtype != q.dtype:
                keys = keys.to(q.dtype)
            scores = tl.dot(q, keys) * score_scale
            scores = tl.where(own_valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(own_valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            values = _maybe_dequant_local(
                tl.load(
                    own_v_cache_ptr
                    + safe_own_page[:, None] * stride_ov_block
                    + page_offset[:, None] * stride_ov_token
                    + kv_head * stride_ov_head
                    + dim_offsets[None, :],
                    mask=own_valid[:, None],
                    other=0.0,
                )
            )
            acc_own = tl.dot(probabilities.to(values.dtype), values, acc=acc_own * alpha[:, None])
            acc_h0 = acc_h0 * alpha[:, None]
            acc_h1 = acc_h1 * alpha[:, None]
            if HAS_LO:
                acc_l0 = acc_l0 * alpha[:, None]
                acc_l1 = acc_l1 * alpha[:, None]
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
        else:
            own_valid = need_own & (selected_page < OWN_PAGE_TABLE_WIDTH)
            own_phys = tl.load(
                own_block_table_ptr
                + safe_request * stride_own_table_req
                + tl.minimum(selected_page, OWN_PAGE_TABLE_WIDTH - 1),
                mask=own_valid,
                other=-1,
            )
            own_valid &= (own_phys >= 0) & (own_phys < own_num_cache_blocks)
            safe_own_page = tl.maximum(own_phys, 0).to(tl.int64)

            hi_valid = need_donor & (selected_page < HI_PAGE_TABLE_WIDTH)
            hi_phys = tl.load(
                hi_block_table_ptr
                + safe_request * stride_hi_table_req
                + tl.minimum(selected_page, HI_PAGE_TABLE_WIDTH - 1),
                mask=hi_valid,
                other=-1,
            )
            hi_valid &= (hi_phys >= 0) & (hi_phys < hi_num_cache_blocks)
            safe_hi_page = tl.maximum(hi_phys, 0).to(tl.int64)
            hk_base = safe_hi_page * stride_hk_block + page_offset * stride_hk_token
            hv_base = safe_hi_page * stride_hv_block + page_offset * stride_hv_token

            own_k = tl.load(
                own_k_cache_ptr
                + safe_own_page[None, :] * stride_ok_block
                + page_offset[None, :] * stride_ok_token
                + kv_head * stride_ok_head
                + dim_offsets[:, None],
                mask=own_valid[None, :],
                other=0.0,
            )
            kh0 = tl.load(hi_k_cache_ptr + hk_base[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            kh1 = tl.load(hi_k_cache_ptr + (hk_base + stride_hk_head)[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            if own_k.dtype != q.dtype:
                own_k = own_k.to(q.dtype)
            if kh0.dtype != qh0.dtype:
                kh0 = kh0.to(qh0.dtype)
                kh1 = kh1.to(qh1.dtype)

            s_own = tl.dot(q, own_k)
            s_don = tl.dot(qh0, kh0) + tl.dot(qh1, kh1)
            donor_valid = hi_valid
            if HAS_LO:
                lo_valid = need_donor & (selected_page < LO_PAGE_TABLE_WIDTH)
                lo_phys = tl.load(
                    lo_block_table_ptr
                    + safe_request * stride_lo_table_req
                    + tl.minimum(selected_page, LO_PAGE_TABLE_WIDTH - 1),
                    mask=lo_valid,
                    other=-1,
                )
                lo_valid &= (lo_phys >= 0) & (lo_phys < lo_num_cache_blocks)
                safe_lo_page = tl.maximum(lo_phys, 0).to(tl.int64)
                lk_base = safe_lo_page * stride_lk_block + page_offset * stride_lk_token
                lv_base = safe_lo_page * stride_lv_block + page_offset * stride_lv_token
                kl0 = tl.load(lo_k_cache_ptr + lk_base[None, :] + dim_offsets[:, None], mask=lo_valid[None, :], other=0.0)
                kl1 = tl.load(lo_k_cache_ptr + (lk_base + stride_lk_head)[None, :] + dim_offsets[:, None], mask=lo_valid[None, :], other=0.0)
                if kl0.dtype != ql0.dtype:
                    kl0 = kl0.to(ql0.dtype)
                    kl1 = kl1.to(ql1.dtype)
                s_don = s_don + tl.dot(ql0, kl0) + tl.dot(ql1, kl1)
                donor_valid = hi_valid & lo_valid

            if PREV_CHUNK_MODE == 1:
                valid = tl.where(is_cur, own_valid, donor_valid)
                scores = tl.where(is_cur[None, :], s_own, s_don) * score_scale
            else:
                valid = tl.where(is_cur, own_valid, tl.where(is_prev, own_valid & donor_valid, donor_valid))
                scores = tl.where(is_cur[None, :], s_own, tl.where(is_prev[None, :], om_ak * s_don + ak * s_own, s_don)) * score_scale

            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)

            own_v = _maybe_dequant_local(
                tl.load(
                    own_v_cache_ptr
                    + safe_own_page[:, None] * stride_ov_block
                    + page_offset[:, None] * stride_ov_token
                    + kv_head * stride_ov_head
                    + dim_offsets[None, :],
                    mask=own_valid[:, None],
                    other=0.0,
                )
            )
            vh0 = _maybe_dequant_local(tl.load(hi_v_cache_ptr + hv_base[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0))
            vh1 = _maybe_dequant_local(tl.load(hi_v_cache_ptr + (hv_base + stride_hv_head)[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0))
            if PREV_CHUNK_MODE == 1:
                p_own = tl.where(is_cur[None, :], probabilities, 0.0).to(own_v.dtype)
                p_don = tl.where(is_cur[None, :], 0.0, probabilities).to(vh0.dtype)
            else:
                p_own = tl.where(is_cur[None, :], probabilities, tl.where(is_prev[None, :], av * probabilities, 0.0)).to(own_v.dtype)
                p_don = tl.where(is_cur[None, :], 0.0, tl.where(is_prev[None, :], om_av * probabilities, probabilities)).to(vh0.dtype)
            acc_own = tl.dot(p_own, own_v, acc=acc_own * alpha[:, None])
            acc_h0 = tl.dot(p_don, vh0, acc=acc_h0 * alpha[:, None])
            acc_h1 = tl.dot(p_don, vh1, acc=acc_h1 * alpha[:, None])
            if HAS_LO:
                vl0 = _maybe_dequant_local(tl.load(lo_v_cache_ptr + lv_base[:, None] + dim_offsets[None, :], mask=lo_valid[:, None], other=0.0))
                vl1 = _maybe_dequant_local(tl.load(lo_v_cache_ptr + (lv_base + stride_lv_head)[:, None] + dim_offsets[None, :], mask=lo_valid[:, None], other=0.0))
                acc_l0 = tl.dot(p_don, vl0, acc=acc_l0 * alpha[:, None])
                acc_l1 = tl.dot(p_don, vl1, acc=acc_l1 * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    norm_own = tl.where(has_values[:, None], acc_own * inv_normalizer[:, None], 0.0)
    norm_h0 = tl.where(has_values[:, None], acc_h0 * inv_normalizer[:, None], 0.0)
    norm_h1 = tl.where(has_values[:, None], acc_h1 * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        dst_off = row * stride_o_row + (first_head + head_offsets[:, None]) * stride_o_head + dim_offsets[None, :]
        tl.store(out_own_ptr + dst_off, norm_own.to(out_own_ptr.dtype.element_ty), mask=output_mask)
        tl.store(out_hi0_ptr + dst_off, norm_h0.to(out_hi0_ptr.dtype.element_ty), mask=output_mask)
        tl.store(out_hi1_ptr + dst_off, norm_h1.to(out_hi1_ptr.dtype.element_ty), mask=output_mask)
        if HAS_LO:
            norm_l0 = tl.where(has_values[:, None], acc_l0 * inv_normalizer[:, None], 0.0)
            norm_l1 = tl.where(has_values[:, None], acc_l1 * inv_normalizer[:, None], 0.0)
            tl.store(out_lo0_ptr + dst_off, norm_l0.to(out_lo0_ptr.dtype.element_ty), mask=output_mask)
            tl.store(out_lo1_ptr + dst_off, norm_l1.to(out_lo1_ptr.dtype.element_ty), mask=output_mask)
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        po_off = (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM + dim_offsets[None, :]
        tl.store(part_own_ptr + po_off, norm_own, mask=output_mask)
        tl.store(part_hi0_ptr + po_off, norm_h0, mask=output_mask)
        tl.store(part_hi1_ptr + po_off, norm_h1, mask=output_mask)
        if HAS_LO:
            norm_l0 = tl.where(has_values[:, None], acc_l0 * inv_normalizer[:, None], 0.0)
            norm_l1 = tl.where(has_values[:, None], acc_l1 * inv_normalizer[:, None], 0.0)
            tl.store(part_lo0_ptr + po_off, norm_l0, mask=output_mask)
            tl.store(part_lo1_ptr + po_off, norm_l1, mask=output_mask)
        tl.store(
            part_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_xhdual_multimode_merge_kernel(
    part_own_ptr,
    part_hi0_ptr,
    part_hi1_ptr,
    part_lo0_ptr,
    part_lo1_ptr,
    part_lse_ptr,
    out_own_ptr,
    out_hi0_ptr,
    out_hi1_ptr,
    out_lo0_ptr,
    out_lo1_ptr,
    stride_o_row,
    stride_o_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    HAS_LO: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    splits = tl.arange(0, BLOCK_SPLITS)
    s_valid = splits < NUM_SPLITS
    dims = tl.arange(0, HEAD_DIM)
    p_rows = splits.to(tl.int64) * num_rows + row
    lse = tl.load(part_lse_ptr + p_rows * NUM_QUERY_HEADS + head, mask=s_valid, other=-float("inf"))
    m_max = tl.max(lse, axis=0)
    has_val = m_max > -float("inf")
    w = tl.where(s_valid & has_val, tl.math.exp2(lse - tl.where(has_val, m_max, 0.0)), 0.0)
    denom = tl.sum(w, axis=0)
    inv_d = 1.0 / tl.maximum(denom, 1.0e-20)
    po_off = (p_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM + dims[None, :]
    dst_off = row * stride_o_row + head * stride_o_head + dims
    po = tl.load(part_own_ptr + po_off, mask=s_valid[:, None], other=0.0)
    tl.store(out_own_ptr + dst_off, tl.where(denom > 0.0, tl.sum(po * w[:, None], axis=0) * inv_d, 0.0).to(out_own_ptr.dtype.element_ty))
    ph0 = tl.load(part_hi0_ptr + po_off, mask=s_valid[:, None], other=0.0)
    tl.store(out_hi0_ptr + dst_off, tl.where(denom > 0.0, tl.sum(ph0 * w[:, None], axis=0) * inv_d, 0.0).to(out_hi0_ptr.dtype.element_ty))
    ph1 = tl.load(part_hi1_ptr + po_off, mask=s_valid[:, None], other=0.0)
    tl.store(out_hi1_ptr + dst_off, tl.where(denom > 0.0, tl.sum(ph1 * w[:, None], axis=0) * inv_d, 0.0).to(out_hi1_ptr.dtype.element_ty))
    if HAS_LO:
        pl0 = tl.load(part_lo0_ptr + po_off, mask=s_valid[:, None], other=0.0)
        tl.store(out_lo0_ptr + dst_off, tl.where(denom > 0.0, tl.sum(pl0 * w[:, None], axis=0) * inv_d, 0.0).to(out_lo0_ptr.dtype.element_ty))
        pl1 = tl.load(part_lo1_ptr + po_off, mask=s_valid[:, None], other=0.0)
        tl.store(out_lo1_ptr + dst_off, tl.where(denom > 0.0, tl.sum(pl1 * w[:, None], axis=0) * inv_d, 0.0).to(out_lo1_ptr.dtype.element_ty))


# =============================================================================
# 3. Fast Batched-`bmm` Cross-Head Dual-Q & Combine Projections (Cuts 23 Launches!)
# =============================================================================


def _fast_qwen4_dual_q(
    q: torch.Tensor,
    mk_rope_a: torch.Tensor,
    mk_rope_b: torch.Tensor,
    mk_nope: torch.Tensor,
) -> torch.Tensor:
    n_tok, h_q, d = q.shape
    h_kv = mk_nope.shape[0]
    g = h_q // h_kv
    half_r = mk_rope_a.shape[-1]
    rope_d = half_r * 2
    nope_d = d - rope_d
    orig_dt = q.dtype
    work_dt = torch.bfloat16 if orig_dt in (torch.float8_e4m3fn, torch.uint8) else orig_dt
    qv = q.view(n_tok, h_kv, g, d)
    q0 = qv[..., :half_r].float()
    q1 = qv[..., half_r:rope_d].float()
    a = mk_rope_a.float()[None, :, None, :]
    b = mk_rope_b.float()[None, :, None, :]
    qp0 = (a * q0 + b * q1).to(work_dt)
    qp1 = (-b * q0 + a * q1).to(work_dt)
    qn_b = qv[..., rope_d:].to(work_dt).permute(1, 0, 2, 3).reshape(h_kv, n_tok * g, nope_d)
    qp_nope = torch.bmm(qn_b, mk_nope.to(work_dt).transpose(1, 2)).view(h_kv, n_tok, g, nope_d).permute(1, 0, 2, 3)
    out = torch.cat([qp0, qp1, qp_nope], dim=-1).reshape(n_tok, h_q, d)
    if orig_dt == torch.float8_e4m3fn:
        return out.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return out.to(orig_dt).contiguous()


def _fast_qwen4_xh_dual_q(
    q: torch.Tensor,           # [T, Hq=16, D=256] bf16 or fp8_e4m3fn
    mk_rope_a: torch.Tensor,   # [H_in=2, H_out=2, half_r=32]
    mk_rope_b: torch.Tensor,   # [H_in=2, H_out=2, half_r=32]
    mk_nope: torch.Tensor,     # [H_in*nope_d=384, H_out*nope_d=384]
    dynq_w1: Optional[torch.Tensor] = None,
    dynq_w3: Optional[torch.Tensor] = None,
    dynq_w2: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast batched-`bmm` RoPE-equivariant Cross-Head Dual-Q + Bounded Nonlinear DynQ (BF16 & FP8-Q safe!)."""
    n_tok, h_q, d = q.shape
    h_kv = mk_rope_a.shape[0]
    assert h_kv == 2, f"xhdual expects H_kv=2 (TP=1), got {h_kv}"
    g = h_q // h_kv
    half_r = mk_rope_a.shape[-1]
    rope_d = half_r * 2
    nope_d = d - rope_d
    orig_dt = q.dtype
    work_dt = torch.bfloat16 if orig_dt in (torch.float8_e4m3fn, torch.uint8) else orig_dt

    q4 = q.view(n_tok, h_kv, g, d)
    q0 = q4[..., :half_r].float()
    q1 = q4[..., half_r:rope_d].float()
    a = mk_rope_a.float()
    b = mk_rope_b.float()
    # Direct 2-head unrolled broadcast (zero einsum!)
    a0 = a[0][None, :, None, :]
    b0 = b[0][None, :, None, :]
    a1 = a[1][None, :, None, :]
    b1 = b[1][None, :, None, :]
    qp0_i0 = a0 * q0 + b0 * q1
    qp1_i0 = -b0 * q0 + a0 * q1
    qp0_i1 = a1 * q0 + b1 * q1
    qp1_i1 = -b1 * q0 + a1 * q1

    # Single batched bmm for mk_nope: [H_out=2, T*G, 192] @ [H_out=2, 192, 384] -> [2, T*G, 384]
    qn_b = q4[..., rope_d:].to(work_dt).permute(1, 0, 2, 3).reshape(h_kv, n_tok * g, nope_d)
    mkn_b = mk_nope.view(h_kv, nope_d, h_kv, nope_d).permute(2, 3, 0, 1).reshape(h_kv, nope_d, h_kv * nope_d).to(work_dt)
    qn_flat = (
        torch.bmm(qn_b, mkn_b)
        .view(h_kv, n_tok, g, h_kv * nope_d)
        .permute(1, 0, 2, 3)
        .reshape(n_tok, h_q, h_kv * nope_d)
        .float()
    )

    if dynq_w2 is not None and dynq_w2.numel() > 0:
        qn_raw = q[..., rope_d:].to(work_dt)
        qn_u = (qn_raw * torch.rsqrt(qn_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(work_dt)).transpose(0, 1)  # [Hq, T, 192]
        w13 = torch.cat([dynq_w1.to(work_dt), dynq_w3.to(work_dt)], dim=-1)  # [Hq, 192, 2R]
        h13 = torch.bmm(qn_u, w13)  # [Hq, T, 2R]
        h1, h3 = h13.chunk(2, dim=-1)
        dq = torch.bmm(F.silu(h1) * h3, dynq_w2.to(work_dt)).transpose(0, 1).float()  # [T, Hq, 384]
        qn_rms = torch.sqrt(qn_flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        qn_flat = qn_flat + torch.tanh(dq) * qn_rms

    qn_0 = qn_flat[..., :nope_d].view(n_tok, h_kv, g, nope_d)
    qn_1 = qn_flat[..., nope_d:].view(n_tok, h_kv, g, nope_d)
    q_hi0_f = torch.cat([qp0_i0, qp1_i0, qn_0], dim=-1).reshape(n_tok, h_q, d)
    q_hi1_f = torch.cat([qp0_i1, qp1_i1, qn_1], dim=-1).reshape(n_tok, h_q, d)
    if orig_dt == torch.float8_e4m3fn:
        return (
            q_hi0_f.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous(),
            q_hi1_f.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous(),
        )
    return q_hi0_f.to(orig_dt).contiguous(), q_hi1_f.to(orig_dt).contiguous()


def _fast_qwen4_xh_combine(
    out_own: torch.Tensor,          # [T, Hq, D] bf16
    out_hi0: torch.Tensor,          # [T, Hq, D] bf16
    out_hi1: torch.Tensor,          # [T, Hq, D] bf16
    q_raw: torch.Tensor,            # [T, Hq, D] bf16
    output_gate: torch.Tensor,      # [T, Hq, D]
    mv_hi: torch.Tensor,            # [H_in*D=512, H_out*D=512]
    rope_d: int,
    *,
    has_lo: bool = False,
    out_lo0: Optional[torch.Tensor] = None,
    out_lo1: Optional[torch.Tensor] = None,
    mv_lo: Optional[torch.Tensor] = None,
    dyno_w1: Optional[torch.Tensor] = None,
    dyno_wq: Optional[torch.Tensor] = None,
    dyno_w2: Optional[torch.Tensor] = None,
    out_dst: torch.Tensor,
) -> torch.Tensor:
    """Fast batched-`bmm` output projection + bounded nonlinear DynO + sigmoid output gate."""
    n_tok, h_q, d = out_own.shape
    h_kv = 2
    g = h_q // h_kv
    dt = out_own.dtype

    oh = torch.cat([out_hi0, out_hi1], dim=-1)  # [T, Hq, 2D]
    oh_b = oh.view(n_tok, h_kv, g, 2 * d).permute(1, 0, 2, 3).reshape(h_kv, n_tok * g, 2 * d).to(dt)
    mv_b = mv_hi.view(h_kv, d, h_kv, d).permute(2, 0, 1, 3).reshape(h_kv, 2 * d, d).to(dt)
    o_lin = (
        torch.bmm(oh_b, mv_b)
        .view(h_kv, n_tok, g, d)
        .permute(1, 0, 2, 3)
        .reshape(n_tok, h_q, d)
        .float()
    )
    comb = out_own.float() + o_lin

    if dyno_w2 is not None and dyno_w2.numel() > 0:
        oh_u = (oh * torch.rsqrt(oh.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)).transpose(0, 1)  # [Hq, T, 512]
        qn_raw = q_raw[..., rope_d:].to(dt)
        qn_u = (qn_raw * torch.rsqrt(qn_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)).transpose(0, 1)  # [Hq, T, 192]
        g1 = F.silu(torch.bmm(oh_u, dyno_w1.to(dt)))
        gq = torch.bmm(qn_u, dyno_wq.to(dt))
        do = torch.bmm(g1 * gq, dyno_w2.to(dt)).transpose(0, 1).float()
        ol_rms = torch.sqrt(o_lin.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        comb = comb + torch.tanh(do) * ol_rms

    if has_lo and out_lo0 is not None and out_lo1 is not None and mv_lo is not None:
        ol = torch.cat([out_lo0, out_lo1], dim=-1)
        ol_b = ol.view(n_tok, h_kv, g, 2 * d).permute(1, 0, 2, 3).reshape(h_kv, n_tok * g, 2 * d).to(dt)
        mvl_b = mv_lo.view(h_kv, d, h_kv, d).permute(2, 0, 1, 3).reshape(h_kv, 2 * d, d).to(dt)
        comb = comb + (
            torch.bmm(ol_b, mvl_b)
            .view(h_kv, n_tok, g, d)
            .permute(1, 0, 2, 3)
            .reshape(n_tok, h_q, d)
            .float()
        )

    comb = comb * torch.sigmoid(output_gate.view(n_tok, h_q, d).float())
    out_dst.copy_(comb.to(out_dst.dtype))
    return out_dst


# =============================================================================
# 3.5. Fast Hopper 1-KV All-16-Heads-in-1-CTA (`BLOCK_M=16`) + Fused 1-Row Pre/Post
# =============================================================================


def _pack_xhdual_1kv_weights(
    mk_rope_a_hi: torch.Tensor,
    mk_rope_b_hi: torch.Tensor,
    mk_nope_hi: torch.Tensor,
    mv_hi: torch.Tensor,
    dynq_w1: Optional[torch.Tensor],
    dynq_w3: Optional[torch.Tensor],
    dynq_w2: Optional[torch.Tensor],
    dyno_w1: Optional[torch.Tensor],
    dyno_wq: Optional[torch.Tensor],
    dyno_w2: Optional[torch.Tensor],
    dt: torch.dtype = torch.bfloat16,
) -> Tuple[Any, ...]:
    key = (
        mk_rope_a_hi.data_ptr(),
        mk_nope_hi.data_ptr(),
        mv_hi.data_ptr(),
        dynq_w1.data_ptr() if dynq_w1 is not None else 0,
        dyno_w1.data_ptr() if dyno_w1 is not None else 0,
        mk_nope_hi.device,
        dt,
    )
    cached = _QWEN4_VLLM_PACKED_W.get(key)
    if cached is not None:
        return cached
    half_r = mk_rope_a_hi.shape[-1]
    nope_d = mk_nope_hi.shape[0] // 2
    d_head = half_r * 2 + nope_d
    ra_o = mk_rope_a_hi.float().transpose(0, 1).contiguous()
    rb_o = mk_rope_b_hi.float().transpose(0, 1).contiguous()
    mkn_bmm = (
        mk_nope_hi.to(dt)
        .view(2, nope_d, 2, nope_d)
        .permute(2, 3, 0, 1)
        .reshape(2, nope_d, 2 * nope_d)
        .contiguous()
    )
    mv_bmm = (
        mv_hi.to(dt)
        .view(2, d_head, 2, d_head)
        .permute(2, 0, 1, 3)
        .reshape(2, 2 * d_head, d_head)
        .contiguous()
    )
    dynq_w13 = dynq_w2_c = None
    if dynq_w2 is not None and dynq_w2.numel() > 0:
        dynq_w13 = torch.cat([dynq_w1.to(dt), dynq_w3.to(dt)], dim=-1).contiguous()
        dynq_w2_c = dynq_w2.to(dt).contiguous()
    dyno_w1_c = dyno_wq_c = dyno_w2_c = None
    if dyno_w2 is not None and dyno_w2.numel() > 0:
        dyno_w1_c = dyno_w1.to(dt).contiguous()
        dyno_wq_c = dyno_wq.to(dt).contiguous()
        dyno_w2_c = dyno_w2.to(dt).contiguous()
    dynq_w13_wq = None
    if dynq_w13 is not None and dyno_wq_c is not None:
        dynq_w13_wq = torch.cat([dynq_w13, dyno_wq_c], dim=-1).contiguous()
    val = (ra_o, rb_o, mkn_bmm, mv_bmm, dynq_w13, dynq_w2_c, dyno_w1_c, dyno_wq_c, dyno_w2_c, dynq_w13_wq)
    if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        _QWEN4_VLLM_PACKED_W[key] = val
    return val


@triton.jit
def _mm_extract_nope_rms_kernel(
    Q, QNope, QNopeU,
    N_TOK,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    ROPE_D: tl.constexpr,
    NOPE_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_TOK * H_Q:
        return
    t = row // H_Q
    hq = row % H_Q
    o_kv = hq // 8
    g_h = hq % 8
    offs = tl.arange(0, BLOCK_N)
    mask = offs < NOPE_D
    q_base = row.to(tl.int64) * D + ROPE_D
    x = tl.load(Q + q_base + offs, mask=mask, other=0.0).to(tl.float32)
    dst_kv2 = ((o_kv.to(tl.int64) * N_TOK + t) * 8 + g_h) * NOPE_D
    tl.store(QNope + dst_kv2 + offs, x.to(QNope.dtype.element_ty), mask=mask)
    r = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / NOPE_D) + 1e-6)
    dst_hq16 = (hq.to(tl.int64) * N_TOK + t) * NOPE_D
    tl.store(QNopeU + dst_hq16 + offs, (x * r).to(QNopeU.dtype.element_ty), mask=mask)


@triton.jit
def _mm_rmsnorm_kv2_to_hq16_kernel(
    X, Y, N_TOK, H_Q: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr
):
    row = tl.program_id(0)
    if row >= N_TOK * H_Q:
        return
    t = row // H_Q
    hq = row % H_Q
    o_kv = hq // G
    g_h = hq % G
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    src_base = ((o_kv.to(tl.int64) * N_TOK + t) * G + g_h) * D
    x = tl.load(X + src_base + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + 1e-6)
    dst_base = (hq.to(tl.int64) * N_TOK + t) * D
    tl.store(Y + dst_base + offs, (x * r).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _mm_silu_mul_split_kernel(H13, Out, stride_h_row, N_ROWS, R: tl.constexpr):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    offs = tl.arange(0, R)
    base = row.to(tl.int64) * stride_h_row
    h1 = tl.load(H13 + base + offs).to(tl.float32)
    h3 = tl.load(H13 + base + R + offs).to(tl.float32)
    tl.store(Out + row.to(tl.int64) * R + offs, ((h1 / (1.0 + tl.exp(-h1))) * h3).to(Out.dtype.element_ty))


@triton.jit
def _mm_silu_mul_pair_kernel(G1, GQ, Out, stride_gq_row, gq_col_off, N_ROWS, R: tl.constexpr):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    offs = tl.arange(0, R)
    base = row.to(tl.int64) * R
    gq_base = row.to(tl.int64) * stride_gq_row + gq_col_off
    g1 = tl.load(G1 + base + offs).to(tl.float32)
    gq = tl.load(GQ + gq_base + offs).to(tl.float32)
    tl.store(Out + base + offs, ((g1 / (1.0 + tl.exp(-g1))) * gq).to(Out.dtype.element_ty))


@triton.jit
def _mm_pack_qhi01_kernel(
    Q, RA, RB, QPNopeFlat, DQ,
    QHi0, QHi1,
    N_TOK,
    H_Q: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    HALF_R: tl.constexpr,
    NOPE_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_DQ: tl.constexpr,
    IS_FP8_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_TOK * H_Q:
        return
    t = row // H_Q
    hq = row % H_Q
    o_kv = hq // G
    g_h = hq % G

    offs_r = tl.arange(0, HALF_R)
    q_base = row.to(tl.int64) * D
    q0 = tl.load(Q + q_base + offs_r).to(tl.float32)
    q1 = tl.load(Q + q_base + HALF_R + offs_r).to(tl.float32)
    ra0 = tl.load(RA + (o_kv * 2 + 0) * HALF_R + offs_r)
    rb0 = tl.load(RB + (o_kv * 2 + 0) * HALF_R + offs_r)
    ra1 = tl.load(RA + (o_kv * 2 + 1) * HALF_R + offs_r)
    rb1 = tl.load(RB + (o_kv * 2 + 1) * HALF_R + offs_r)
    r00 = ra0 * q0 + rb0 * q1
    r01 = -rb0 * q0 + ra0 * q1
    r10 = ra1 * q0 + rb1 * q1
    r11 = -rb1 * q0 + ra1 * q1
    if IS_FP8_OUT:
        r00 = tl.minimum(tl.maximum(r00, -448.0), 448.0)
        r01 = tl.minimum(tl.maximum(r01, -448.0), 448.0)
        r10 = tl.minimum(tl.maximum(r10, -448.0), 448.0)
        r11 = tl.minimum(tl.maximum(r11, -448.0), 448.0)
    tl.store(QHi0 + q_base + offs_r, r00.to(QHi0.dtype.element_ty))
    tl.store(QHi0 + q_base + HALF_R + offs_r, r01.to(QHi0.dtype.element_ty))
    tl.store(QHi1 + q_base + offs_r, r10.to(QHi1.dtype.element_ty))
    tl.store(QHi1 + q_base + HALF_R + offs_r, r11.to(QHi1.dtype.element_ty))

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < NOPE_D
    flat_base = ((o_kv.to(tl.int64) * N_TOK + t) * G + g_h) * (2 * NOPE_D)
    n0 = tl.load(QPNopeFlat + flat_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    n1 = tl.load(QPNopeFlat + flat_base + NOPE_D + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if HAS_DQ:
        dq_base = (hq.to(tl.int64) * N_TOK + t) * (2 * NOPE_D)
        rms = tl.sqrt((tl.sum(n0 * n0, axis=0) + tl.sum(n1 * n1, axis=0)) * (1.0 / (2 * NOPE_D)) + 1e-6)
        d0 = tl.minimum(tl.maximum(tl.load(DQ + dq_base + offs_n, mask=mask_n, other=0.0).to(tl.float32), -20.0), 20.0)
        d1 = tl.minimum(tl.maximum(tl.load(DQ + dq_base + NOPE_D + offs_n, mask=mask_n, other=0.0).to(tl.float32), -20.0), 20.0)
        e0 = tl.exp(2.0 * d0)
        e1 = tl.exp(2.0 * d1)
        n0 = n0 + ((e0 - 1.0) / (e0 + 1.0)) * rms
        n1 = n1 + ((e1 - 1.0) / (e1 + 1.0)) * rms
    if IS_FP8_OUT:
        n0 = tl.minimum(tl.maximum(n0, -448.0), 448.0)
        n1 = tl.minimum(tl.maximum(n1, -448.0), 448.0)
    tl.store(QHi0 + q_base + (2 * HALF_R) + offs_n, n0.to(QHi0.dtype.element_ty), mask=mask_n)
    tl.store(QHi1 + q_base + (2 * HALF_R) + offs_n, n1.to(QHi1.dtype.element_ty), mask=mask_n)


@triton.jit
def _mm_dyno_gate_epilogue_kernel(
    OutOwn, OLin, DO, Gate, OutDst,
    stride_g_row, stride_g_head,
    stride_o_row, stride_o_head,
    N_TOK,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    HAS_DO: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_TOK * H_Q:
        return
    t = row // H_Q
    hq = row % H_Q
    o_kv = hq // 8
    g_h = hq % 8
    offs = tl.arange(0, D)
    own_base = row.to(tl.int64) * D
    olin_base = ((o_kv.to(tl.int64) * N_TOK + t) * 8 + g_h) * D
    own = tl.load(OutOwn + own_base + offs).to(tl.float32)
    olin = tl.load(OLin + olin_base + offs).to(tl.float32)
    comb = own + olin
    if HAS_DO:
        do_base = (hq.to(tl.int64) * N_TOK + t) * D
        do = tl.minimum(tl.maximum(tl.load(DO + do_base + offs).to(tl.float32), -20.0), 20.0)
        rms = tl.sqrt(tl.sum(olin * olin, axis=0) * (1.0 / D) + 1e-6)
        e2 = tl.exp(2.0 * do)
        comb = comb + ((e2 - 1.0) / (e2 + 1.0)) * rms
    g = tl.load(Gate + t.to(tl.int64) * stride_g_row + hq * stride_g_head + offs).to(tl.float32)
    comb = comb * (1.0 / (1.0 + tl.exp(-g)))
    tl.store(OutDst + t.to(tl.int64) * stride_o_row + hq * stride_o_head + offs, comb.to(OutDst.dtype.element_ty))


@triton.jit
def _mm_xhdual_merge_cat_kernel(
    part_own_ptr,
    part_hi0_ptr,
    part_hi1_ptr,
    part_lse_ptr,
    out_own_ptr,
    out_hi_cat_ptr,
    out_hi_unit_ptr,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    WRITE_OH_U: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    o_kv = head // 8
    g_h = head % 8
    splits = tl.arange(0, BLOCK_SPLITS)
    s_valid = splits < NUM_SPLITS
    dims = tl.arange(0, HEAD_DIM)
    p_rows = splits.to(tl.int64) * num_rows + row
    lse = tl.load(part_lse_ptr + p_rows * NUM_QUERY_HEADS + head, mask=s_valid, other=-float("inf"))
    m_max = tl.max(lse, axis=0)
    has_val = m_max > -float("inf")
    w = tl.where(s_valid & has_val, tl.math.exp2(lse - tl.where(has_val, m_max, 0.0)), 0.0)
    denom = tl.sum(w, axis=0)
    inv_d = 1.0 / tl.maximum(denom, 1.0e-20)
    po_off = (p_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM + dims[None, :]
    dst_own = (row.to(tl.int64) * NUM_QUERY_HEADS + head) * HEAD_DIM + dims
    dst_cat = ((o_kv.to(tl.int64) * num_rows + row) * 8 + g_h) * (2 * HEAD_DIM) + dims
    po = tl.load(part_own_ptr + po_off, mask=s_valid[:, None], other=0.0)
    tl.store(out_own_ptr + dst_own, tl.where(denom > 0.0, tl.sum(po * w[:, None], axis=0) * inv_d, 0.0).to(out_own_ptr.dtype.element_ty))
    ph0 = tl.load(part_hi0_ptr + po_off, mask=s_valid[:, None], other=0.0)
    m0 = tl.where(denom > 0.0, tl.sum(ph0 * w[:, None], axis=0) * inv_d, 0.0)
    tl.store(out_hi_cat_ptr + dst_cat, m0.to(out_hi_cat_ptr.dtype.element_ty))
    ph1 = tl.load(part_hi1_ptr + po_off, mask=s_valid[:, None], other=0.0)
    m1 = tl.where(denom > 0.0, tl.sum(ph1 * w[:, None], axis=0) * inv_d, 0.0)
    tl.store(out_hi_cat_ptr + dst_cat + HEAD_DIM, m1.to(out_hi_cat_ptr.dtype.element_ty))
    if WRITE_OH_U:
        dst_ohu = (head.to(tl.int64) * num_rows + row) * (2 * HEAD_DIM) + dims
        r_oh = tl.math.rsqrt((tl.sum(m0 * m0, axis=0) + tl.sum(m1 * m1, axis=0)) * (1.0 / (2 * HEAD_DIM)) + 1.0e-6)
        tl.store(out_hi_unit_ptr + dst_ohu, (m0 * r_oh).to(out_hi_unit_ptr.dtype.element_ty))
        tl.store(out_hi_unit_ptr + dst_ohu + HEAD_DIM, (m1 * r_oh).to(out_hi_unit_ptr.dtype.element_ty))


@triton.jit
def _gemv3x64_tile(W_ptr, base_off, stride_k, col_off, x0, x1, x2, k_offs, n_offs):
    w0 = tl.load(W_ptr + base_off + (0 + k_offs) * stride_k + col_off + n_offs).to(tl.float32)
    w1 = tl.load(W_ptr + base_off + (64 + k_offs) * stride_k + col_off + n_offs).to(tl.float32)
    w2 = tl.load(W_ptr + base_off + (128 + k_offs) * stride_k + col_off + n_offs).to(tl.float32)
    return tl.sum(x0[:, None] * w0 + x1[:, None] * w1 + x2[:, None] * w2, axis=0)


@triton.jit
def _add_bounded_tanh_64(p_vec, h_act, W2_ptr, w2_base, stride_k, col_off, rms_scale, k_offs, n_offs):
    ww = tl.load(W2_ptr + w2_base + k_offs * stride_k + col_off + n_offs).to(tl.float32)
    d_val = tl.minimum(tl.maximum(tl.sum(h_act[:, None] * ww, axis=0), -20.0), 20.0)
    e2 = tl.exp(2.0 * d_val)
    return p_vec + ((e2 - 1.0) / (e2 + 1.0)) * rms_scale


@triton.jit
def _finish_gate_64(OutOwn, Gate, OutDst, own_base, gate_base, dst_base, ol_vec, col_off, c64):
    own_v = tl.load(OutOwn + own_base + col_off + c64).to(tl.float32)
    g_v = tl.load(Gate + gate_base + col_off + c64).to(tl.float32)
    res = (own_v + ol_vec) * (1.0 / (1.0 + tl.exp(-g_v)))
    tl.store(OutDst + dst_base + col_off + c64, res.to(OutDst.dtype.element_ty))


@triton.jit
def _mm_fused_pre_qhi_decode_kernel(
    Q, RA, RB, MKn, W13Q, W2,
    QHi0, QHi1, GQ,
    N_TOK,
    stride_w13q_row,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    HALF_R: tl.constexpr,
    NOPE_D: tl.constexpr,
    R: tl.constexpr,
    HAS_DQ: tl.constexpr,
    HAS_WQ: tl.constexpr,
    IS_FP8_OUT: tl.constexpr,
):
    """Fused 1-launch low-batch decode Pre-Q kernel (replaces 6 launches -> 1 for n_tok <= 4).

    Assumes D=256, HALF_R=32 (ROPE_D=64), NOPE_D=192 (=3*64), R=64.
    """
    row = tl.program_id(0)
    if row >= N_TOK * H_Q:
        return
    t = row // H_Q
    hq = row % H_Q
    o_kv = hq // 8

    # 1. RoPE [0:64] -> QHi0[0:64], QHi1[0:64]
    offs_r = tl.arange(0, HALF_R)
    q_base = row.to(tl.int64) * D
    q0 = tl.load(Q + q_base + offs_r).to(tl.float32)
    q1 = tl.load(Q + q_base + HALF_R + offs_r).to(tl.float32)
    ra0 = tl.load(RA + (o_kv * 2 + 0) * HALF_R + offs_r)
    rb0 = tl.load(RB + (o_kv * 2 + 0) * HALF_R + offs_r)
    ra1 = tl.load(RA + (o_kv * 2 + 1) * HALF_R + offs_r)
    rb1 = tl.load(RB + (o_kv * 2 + 1) * HALF_R + offs_r)
    r00 = ra0 * q0 + rb0 * q1
    r01 = -rb0 * q0 + ra0 * q1
    r10 = ra1 * q0 + rb1 * q1
    r11 = -rb1 * q0 + ra1 * q1
    if IS_FP8_OUT:
        r00 = tl.minimum(tl.maximum(r00, -448.0), 448.0)
        r01 = tl.minimum(tl.maximum(r01, -448.0), 448.0)
        r10 = tl.minimum(tl.maximum(r10, -448.0), 448.0)
        r11 = tl.minimum(tl.maximum(r11, -448.0), 448.0)
    tl.store(QHi0 + q_base + offs_r, r00.to(QHi0.dtype.element_ty))
    tl.store(QHi0 + q_base + HALF_R + offs_r, r01.to(QHi0.dtype.element_ty))
    tl.store(QHi1 + q_base + offs_r, r10.to(QHi1.dtype.element_ty))
    tl.store(QHi1 + q_base + HALF_R + offs_r, r11.to(QHi1.dtype.element_ty))

    # 2. Load NoPE x in 3 chunks of 64 (NOPE_D=192)
    c64 = tl.arange(0, 64)
    nope_base = q_base + (2 * HALF_R)
    x0 = tl.load(Q + nope_base + 0 + c64).to(tl.float32)
    x1 = tl.load(Q + nope_base + 64 + c64).to(tl.float32)
    x2 = tl.load(Q + nope_base + 128 + c64).to(tl.float32)

    # 3. Linear qp_nope = x @ MKn[o_kv] -> 6 blocks of 64 ([0..2]=donor0, [3..5]=donor1)
    mkn_base = o_kv.to(tl.int64) * (NOPE_D * (2 * NOPE_D))
    k_offs = c64[:, None]
    n_offs = c64[None, :]
    stride_mkn_k = 2 * NOPE_D
    p0 = _gemv3x64_tile(MKn, mkn_base, stride_mkn_k, 0, x0, x1, x2, k_offs, n_offs)
    p1 = _gemv3x64_tile(MKn, mkn_base, stride_mkn_k, 64, x0, x1, x2, k_offs, n_offs)
    p2 = _gemv3x64_tile(MKn, mkn_base, stride_mkn_k, 128, x0, x1, x2, k_offs, n_offs)
    p3 = _gemv3x64_tile(MKn, mkn_base, stride_mkn_k, 192, x0, x1, x2, k_offs, n_offs)
    p4 = _gemv3x64_tile(MKn, mkn_base, stride_mkn_k, 256, x0, x1, x2, k_offs, n_offs)
    p5 = _gemv3x64_tile(MKn, mkn_base, stride_mkn_k, 320, x0, x1, x2, k_offs, n_offs)

    # 4. Optional bounded SwiGLU DynQ + precompute GQ for DynO
    if HAS_DQ:
        r_x = tl.math.rsqrt((tl.sum(x0 * x0) + tl.sum(x1 * x1) + tl.sum(x2 * x2)) * (1.0 / NOPE_D) + 1e-6)
        u0 = x0 * r_x
        u1 = x1 * r_x
        u2 = x2 * r_x
        w13_base = hq.to(tl.int64) * (NOPE_D * stride_w13q_row)
        h1 = _gemv3x64_tile(W13Q, w13_base, stride_w13q_row, 0, u0, u1, u2, k_offs, n_offs)
        h3 = _gemv3x64_tile(W13Q, w13_base, stride_w13q_row, R, u0, u1, u2, k_offs, n_offs)
        if HAS_WQ:
            gq = _gemv3x64_tile(W13Q, w13_base, stride_w13q_row, 2 * R, u0, u1, u2, k_offs, n_offs)
            tl.store(GQ + (hq.to(tl.int64) * N_TOK + t) * R + c64, gq.to(GQ.dtype.element_ty))
        h_act = (h1 / (1.0 + tl.exp(-h1))) * h3
        rms_p = tl.sqrt(
            (tl.sum(p0 * p0) + tl.sum(p1 * p1) + tl.sum(p2 * p2) + tl.sum(p3 * p3) + tl.sum(p4 * p4) + tl.sum(p5 * p5))
            * (1.0 / (2 * NOPE_D))
            + 1e-6
        )
        w2_base = hq.to(tl.int64) * (R * (2 * NOPE_D))
        p0 = _add_bounded_tanh_64(p0, h_act, W2, w2_base, stride_mkn_k, 0, rms_p, k_offs, n_offs)
        p1 = _add_bounded_tanh_64(p1, h_act, W2, w2_base, stride_mkn_k, 64, rms_p, k_offs, n_offs)
        p2 = _add_bounded_tanh_64(p2, h_act, W2, w2_base, stride_mkn_k, 128, rms_p, k_offs, n_offs)
        p3 = _add_bounded_tanh_64(p3, h_act, W2, w2_base, stride_mkn_k, 192, rms_p, k_offs, n_offs)
        p4 = _add_bounded_tanh_64(p4, h_act, W2, w2_base, stride_mkn_k, 256, rms_p, k_offs, n_offs)
        p5 = _add_bounded_tanh_64(p5, h_act, W2, w2_base, stride_mkn_k, 320, rms_p, k_offs, n_offs)

    if IS_FP8_OUT:
        p0 = tl.minimum(tl.maximum(p0, -448.0), 448.0)
        p1 = tl.minimum(tl.maximum(p1, -448.0), 448.0)
        p2 = tl.minimum(tl.maximum(p2, -448.0), 448.0)
        p3 = tl.minimum(tl.maximum(p3, -448.0), 448.0)
        p4 = tl.minimum(tl.maximum(p4, -448.0), 448.0)
        p5 = tl.minimum(tl.maximum(p5, -448.0), 448.0)
    tl.store(QHi0 + nope_base + 0 + c64, p0.to(QHi0.dtype.element_ty))
    tl.store(QHi0 + nope_base + 64 + c64, p1.to(QHi0.dtype.element_ty))
    tl.store(QHi0 + nope_base + 128 + c64, p2.to(QHi0.dtype.element_ty))
    tl.store(QHi1 + nope_base + 0 + c64, p3.to(QHi1.dtype.element_ty))
    tl.store(QHi1 + nope_base + 64 + c64, p4.to(QHi1.dtype.element_ty))
    tl.store(QHi1 + nope_base + 128 + c64, p5.to(QHi1.dtype.element_ty))


@triton.jit
def _mm_fused_post_o_decode_kernel(
    OutOwn, OutHiCat, MV, W1, GQ, W2, Gate, OutDst,
    stride_g_row, stride_g_head,
    stride_o_row, stride_o_head,
    N_TOK,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    HAS_DO: tl.constexpr,
):
    """Fused 1-launch low-batch decode Post-O + DynO + Gate kernel (replaces 5 launches -> 1 for n_tok <= 4).

    Uses linearity `(oh * r_oh) @ W1 == (oh @ W1) * r_oh` to fuse RMSNorm + MV + DynO in a single pass!
    """
    row = tl.program_id(0)
    if row >= N_TOK * H_Q:
        return
    t = row // H_Q
    hq = row % H_Q
    o_kv = hq // 8
    g_h = hq % 8

    c64 = tl.arange(0, 64)
    k_offs = c64[:, None]
    n_offs = c64[None, :]
    hi_base = ((o_kv.to(tl.int64) * N_TOK + t) * 8 + g_h) * (2 * D)
    mv_base = o_kv.to(tl.int64) * ((2 * D) * D)
    w1_base = hq.to(tl.int64) * ((2 * D) * R)

    ol0 = tl.zeros((64,), dtype=tl.float32)
    ol1 = tl.zeros((64,), dtype=tl.float32)
    ol2 = tl.zeros((64,), dtype=tl.float32)
    ol3 = tl.zeros((64,), dtype=tl.float32)
    oh_sq = 0.0
    g1_raw = tl.zeros((64,), dtype=tl.float32)

    for kb in range(8):
        k0 = kb * 64
        oh_k = tl.load(OutHiCat + hi_base + k0 + c64).to(tl.float32)
        oh_sq += tl.sum(oh_k * oh_k)
        row_mv = mv_base + (k0 + k_offs) * D
        ol0 += tl.sum(oh_k[:, None] * tl.load(MV + row_mv + 0 + n_offs).to(tl.float32), axis=0)
        ol1 += tl.sum(oh_k[:, None] * tl.load(MV + row_mv + 64 + n_offs).to(tl.float32), axis=0)
        ol2 += tl.sum(oh_k[:, None] * tl.load(MV + row_mv + 128 + n_offs).to(tl.float32), axis=0)
        ol3 += tl.sum(oh_k[:, None] * tl.load(MV + row_mv + 192 + n_offs).to(tl.float32), axis=0)
        if HAS_DO:
            w1_tile = tl.load(W1 + w1_base + (k0 + k_offs) * R + n_offs).to(tl.float32)
            g1_raw += tl.sum(oh_k[:, None] * w1_tile, axis=0)

    if HAS_DO:
        r_oh = tl.math.rsqrt(oh_sq * (1.0 / (2 * D)) + 1e-6)
        g1 = g1_raw * r_oh
        gq = tl.load(GQ + (hq.to(tl.int64) * N_TOK + t) * R + c64).to(tl.float32)
        g_act = (g1 / (1.0 + tl.exp(-g1))) * gq
        rms_ol = tl.sqrt((tl.sum(ol0 * ol0) + tl.sum(ol1 * ol1) + tl.sum(ol2 * ol2) + tl.sum(ol3 * ol3)) * (1.0 / D) + 1e-6)
        w2_base = hq.to(tl.int64) * (R * D)
        ol0 = _add_bounded_tanh_64(ol0, g_act, W2, w2_base, D, 0, rms_ol, k_offs, n_offs)
        ol1 = _add_bounded_tanh_64(ol1, g_act, W2, w2_base, D, 64, rms_ol, k_offs, n_offs)
        ol2 = _add_bounded_tanh_64(ol2, g_act, W2, w2_base, D, 128, rms_ol, k_offs, n_offs)
        ol3 = _add_bounded_tanh_64(ol3, g_act, W2, w2_base, D, 192, rms_ol, k_offs, n_offs)

    own_base = row.to(tl.int64) * D
    gate_base = t.to(tl.int64) * stride_g_row + hq * stride_g_head
    dst_base = t.to(tl.int64) * stride_o_row + hq * stride_o_head
    _finish_gate_64(OutOwn, Gate, OutDst, own_base, gate_base, dst_base, ol0, 0, c64)
    _finish_gate_64(OutOwn, Gate, OutDst, own_base, gate_base, dst_base, ol1, 64, c64)
    _finish_gate_64(OutOwn, Gate, OutDst, own_base, gate_base, dst_base, ol2, 128, c64)
    _finish_gate_64(OutOwn, Gate, OutDst, own_base, gate_base, dst_base, ol3, 192, c64)


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_requests",
        "own_num_cache_blocks",
        "hi_num_cache_blocks",
    ]
)
def _qsa_xhdual_allheads_multimode_splitk_kernel(
    q_ptr,
    q_hi0_ptr,
    q_hi1_ptr,
    own_k_cache_ptr,
    own_v_cache_ptr,
    hi_k_cache_ptr,
    hi_v_cache_ptr,
    indices_ptr,
    valid_counts_ptr,
    own_block_table_ptr,
    hi_block_table_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    alpha_k_ptr,
    alpha_v_ptr,
    part_own_ptr,
    part_hi0_ptr,
    part_hi1_ptr,
    part_lse_ptr,
    out_own_ptr,
    out_hi_cat_ptr,
    softmax_scale,
    output_scale,
    stride_q_row,
    stride_q_head,
    stride_ok_block,
    stride_ok_token,
    stride_ok_head,
    stride_ov_block,
    stride_ov_token,
    stride_ov_head,
    stride_hk_block,
    stride_hk_token,
    stride_hk_head,
    stride_hv_block,
    stride_hv_token,
    stride_hv_head,
    stride_indices_row,
    stride_valid_counts,
    stride_own_table_req,
    stride_hi_table_req,
    num_rows,
    own_num_cache_blocks,
    hi_num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    OWN_PAGE_TABLE_WIDTH: tl.constexpr,
    HI_PAGE_TABLE_WIDTH: tl.constexpr,
    LASTKV_CHUNK: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    PREV_CHUNK_MODE: tl.constexpr,
    DONOR_AFTER_CONSUMER: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    USE_OWN_IF_RESIDENT: tl.constexpr = False,
) -> None:
    """All-16-head packed 3-mode QSA 1-KV kernel: 2x fewer sparse KV gathers + 100% WGMMA M=16 fill!"""
    row = tl.program_id(0)
    split_id = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(valid_counts_ptr + row * stride_valid_counts)
    query_pos = tl.load(logical_positions_ptr + row).to(tl.int32)
    if DONOR_AFTER_CONSUMER:
        req_seq_len = tl.load(seq_lens_ptr + safe_request).to(tl.int32)
        q_loc_s = tl.load(query_start_loc_ptr + safe_request).to(tl.int32)
        q_loc_e = tl.load(query_start_loc_ptr + safe_request + 1).to(tl.int32)
        batch_start_pos = req_seq_len - (q_loc_e - q_loc_s)
    else:
        batch_start_pos = 2147483647

    if PREV_CHUNK_MODE == 0:
        own_cut = (query_pos // LASTKV_CHUNK) * LASTKV_CHUNK
        prev_cut = tl.maximum(own_cut - LASTKV_CHUNK, 0)
    elif PREV_CHUNK_MODE == 1:
        own_cut = tl.maximum(query_pos - LASTKV_CHUNK + 1, 0)
        prev_cut = own_cut
    else:
        own_cut = tl.maximum(query_pos - LASTKV_CHUNK + 1, 0)
        prev_cut = tl.maximum(query_pos - 2 * LASTKV_CHUNK + 1, 0)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    is_h0 = head_offsets < (NUM_QUERY_HEADS // 2)

    if PREV_CHUNK_MODE != 1:
        ak_vec = tl.where(is_h0, tl.load(alpha_k_ptr + 0).to(tl.float32), tl.load(alpha_k_ptr + 1).to(tl.float32))[:, None]
        av_vec = tl.where(is_h0, tl.load(alpha_v_ptr + 0).to(tl.float32), tl.load(alpha_v_ptr + 1).to(tl.float32))[:, None]
        om_ak_vec = 1.0 - ak_vec
        om_av_vec = 1.0 - av_vec

    q_off = row * stride_q_row + head_offsets[:, None] * stride_q_head + dim_offsets[None, :]
    q = tl.load(q_ptr + q_off)
    if PREV_CHUNK_MODE == 1 and own_cut == 0:
        qh0 = q
        qh1 = q
    else:
        qh0 = tl.load(q_hi0_ptr + q_off)
        qh1 = tl.load(q_hi1_ptr + q_off)
    if q.dtype == tl.uint8:
        q = _maybe_dequant_local(q)
        qh0 = _maybe_dequant_local(qh0)
        qh1 = _maybe_dequant_local(qh1)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_own = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    acc_h0 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    acc_h1 = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(selected_token, 0)
        base_valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)

        is_cur = selected_token >= own_cut
        if DONOR_AFTER_CONSUMER:
            is_cur = is_cur | (selected_token >= batch_start_pos)
        if SINK_TOKENS > 0:
            is_cur = is_cur | (selected_token < SINK_TOKENS)
        if USE_OWN_IF_RESIDENT:
            sel_page_chk = safe_token // PAGE_SIZE
            own_phys_chk = tl.load(
                own_block_table_ptr + safe_request * stride_own_table_req + tl.minimum(sel_page_chk, OWN_PAGE_TABLE_WIDTH - 1),
                mask=base_valid & (sel_page_chk < OWN_PAGE_TABLE_WIDTH),
                other=0,
            )
            is_cur = is_cur | ((selected_token < own_cut - 2 * PAGE_SIZE) & (own_phys_chk > 0))

        if PREV_CHUNK_MODE == 1:
            need_own = base_valid & is_cur
            need_donor = base_valid & (~is_cur)
        else:
            is_prev = (selected_token >= prev_cut) & (~is_cur)
            need_own = base_valid & (is_cur | is_prev)
            need_donor = base_valid & (~is_cur)

        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        any_own = tl.max(need_own.to(tl.int32), axis=0) > 0
        any_donor = tl.max(need_donor.to(tl.int32), axis=0) > 0

        if not any_own:
            hi_valid = need_donor & (selected_page < HI_PAGE_TABLE_WIDTH)
            hi_phys = tl.load(
                hi_block_table_ptr + safe_request * stride_hi_table_req + tl.minimum(selected_page, HI_PAGE_TABLE_WIDTH - 1),
                mask=hi_valid,
                other=-1,
            )
            hi_valid &= (hi_phys >= 0) & (hi_phys < hi_num_cache_blocks)
            safe_hi_page = tl.maximum(hi_phys, 0).to(tl.int64)
            hk_base = safe_hi_page * stride_hk_block + page_offset * stride_hk_token
            hv_base = safe_hi_page * stride_hv_block + page_offset * stride_hv_token
            kh0 = tl.load(hi_k_cache_ptr + hk_base[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            kh1 = tl.load(hi_k_cache_ptr + (hk_base + stride_hk_head)[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            if kh0.dtype != qh0.dtype:
                kh0 = kh0.to(qh0.dtype)
                kh1 = kh1.to(qh1.dtype)
            scores = (tl.dot(qh0, kh0) + tl.dot(qh1, kh1)) * score_scale
            scores = tl.where(hi_valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(hi_valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            V_DTYPE: tl.constexpr = tl.float16 if out_own_ptr.dtype.element_ty == tl.float16 else tl.bfloat16
            vh0 = tl.load(hi_v_cache_ptr + hv_base[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0).to(V_DTYPE)
            vh1 = tl.load(hi_v_cache_ptr + (hv_base + stride_hv_head)[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0).to(V_DTYPE)
            p_v = probabilities.to(V_DTYPE)
            acc_own = acc_own * alpha[:, None]
            acc_h0 = tl.dot(p_v, vh0, acc=acc_h0 * alpha[:, None])
            acc_h1 = tl.dot(p_v, vh1, acc=acc_h1 * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
        elif not any_donor:
            own_valid = need_own & (selected_page < OWN_PAGE_TABLE_WIDTH)
            own_phys = tl.load(
                own_block_table_ptr + safe_request * stride_own_table_req + tl.minimum(selected_page, OWN_PAGE_TABLE_WIDTH - 1),
                mask=own_valid,
                other=-1,
            )
            own_valid &= (own_phys >= 0) & (own_phys < own_num_cache_blocks)
            safe_own_page = tl.maximum(own_phys, 0).to(tl.int64)
            ok_base = safe_own_page * stride_ok_block + page_offset * stride_ok_token
            ov_base = safe_own_page * stride_ov_block + page_offset * stride_ov_token
            ok0 = tl.load(own_k_cache_ptr + ok_base[None, :] + dim_offsets[:, None], mask=own_valid[None, :], other=0.0)
            ok1 = tl.load(own_k_cache_ptr + (ok_base + stride_ok_head)[None, :] + dim_offsets[:, None], mask=own_valid[None, :], other=0.0)
            if ok0.dtype != q.dtype:
                ok0 = ok0.to(q.dtype)
                ok1 = ok1.to(q.dtype)
            scores = tl.where(is_h0[:, None], tl.dot(q, ok0), tl.dot(q, ok1)) * score_scale
            scores = tl.where(own_valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(own_valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
            V_DTYPE: tl.constexpr = tl.float16 if out_own_ptr.dtype.element_ty == tl.float16 else tl.bfloat16
            ov0 = tl.load(own_v_cache_ptr + ov_base[:, None] + dim_offsets[None, :], mask=own_valid[:, None], other=0.0).to(V_DTYPE)
            ov1 = tl.load(own_v_cache_ptr + (ov_base + stride_ov_head)[:, None] + dim_offsets[None, :], mask=own_valid[:, None], other=0.0).to(V_DTYPE)
            p0 = tl.where(is_h0[:, None], probabilities, 0.0).to(V_DTYPE)
            p1 = tl.where(is_h0[:, None], 0.0, probabilities).to(V_DTYPE)
            acc_own = tl.dot(p0, ov0, acc=acc_own * alpha[:, None])
            acc_own = tl.dot(p1, ov1, acc=acc_own)
            acc_h0 = acc_h0 * alpha[:, None]
            acc_h1 = acc_h1 * alpha[:, None]
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
        else:
            own_valid = need_own & (selected_page < OWN_PAGE_TABLE_WIDTH)
            own_phys = tl.load(
                own_block_table_ptr + safe_request * stride_own_table_req + tl.minimum(selected_page, OWN_PAGE_TABLE_WIDTH - 1),
                mask=own_valid,
                other=-1,
            )
            own_valid &= (own_phys >= 0) & (own_phys < own_num_cache_blocks)
            safe_own_page = tl.maximum(own_phys, 0).to(tl.int64)
            ok_base = safe_own_page * stride_ok_block + page_offset * stride_ok_token
            ov_base = safe_own_page * stride_ov_block + page_offset * stride_ov_token

            hi_valid = need_donor & (selected_page < HI_PAGE_TABLE_WIDTH)
            hi_phys = tl.load(
                hi_block_table_ptr + safe_request * stride_hi_table_req + tl.minimum(selected_page, HI_PAGE_TABLE_WIDTH - 1),
                mask=hi_valid,
                other=-1,
            )
            hi_valid &= (hi_phys >= 0) & (hi_phys < hi_num_cache_blocks)
            safe_hi_page = tl.maximum(hi_phys, 0).to(tl.int64)
            hk_base = safe_hi_page * stride_hk_block + page_offset * stride_hk_token
            hv_base = safe_hi_page * stride_hv_block + page_offset * stride_hv_token

            ok0 = tl.load(own_k_cache_ptr + ok_base[None, :] + dim_offsets[:, None], mask=own_valid[None, :], other=0.0)
            ok1 = tl.load(own_k_cache_ptr + (ok_base + stride_ok_head)[None, :] + dim_offsets[:, None], mask=own_valid[None, :], other=0.0)
            kh0 = tl.load(hi_k_cache_ptr + hk_base[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            kh1 = tl.load(hi_k_cache_ptr + (hk_base + stride_hk_head)[None, :] + dim_offsets[:, None], mask=hi_valid[None, :], other=0.0)
            if ok0.dtype != q.dtype:
                ok0 = ok0.to(q.dtype)
                ok1 = ok1.to(q.dtype)
            if kh0.dtype != qh0.dtype:
                kh0 = kh0.to(qh0.dtype)
                kh1 = kh1.to(qh1.dtype)

            s_own = tl.where(is_h0[:, None], tl.dot(q, ok0), tl.dot(q, ok1))
            s_don = tl.dot(qh0, kh0) + tl.dot(qh1, kh1)
            if PREV_CHUNK_MODE == 1:
                valid = tl.where(is_cur, own_valid, hi_valid)
                scores = tl.where(is_cur[None, :], s_own, s_don) * score_scale
            else:
                valid = tl.where(is_cur, own_valid, tl.where(is_prev, own_valid & hi_valid, hi_valid))
                scores = tl.where(is_cur[None, :], s_own, tl.where(is_prev[None, :], om_ak_vec * s_don + ak_vec * s_own, s_don)) * score_scale
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)

            V_DTYPE: tl.constexpr = tl.float16 if out_own_ptr.dtype.element_ty == tl.float16 else tl.bfloat16
            ov0 = tl.load(own_v_cache_ptr + ov_base[:, None] + dim_offsets[None, :], mask=own_valid[:, None], other=0.0).to(V_DTYPE)
            ov1 = tl.load(own_v_cache_ptr + (ov_base + stride_ov_head)[:, None] + dim_offsets[None, :], mask=own_valid[:, None], other=0.0).to(V_DTYPE)
            vh0 = tl.load(hi_v_cache_ptr + hv_base[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0).to(V_DTYPE)
            vh1 = tl.load(hi_v_cache_ptr + (hv_base + stride_hv_head)[:, None] + dim_offsets[None, :], mask=hi_valid[:, None], other=0.0).to(V_DTYPE)
            if PREV_CHUNK_MODE == 1:
                p_own = tl.where(is_cur[None, :], probabilities, 0.0)
                p_don = tl.where(is_cur[None, :], 0.0, probabilities).to(V_DTYPE)
            else:
                p_own = tl.where(is_cur[None, :], probabilities, tl.where(is_prev[None, :], av_vec * probabilities, 0.0))
                p_don = tl.where(is_cur[None, :], 0.0, tl.where(is_prev[None, :], om_av_vec * probabilities, probabilities)).to(V_DTYPE)
            p0 = tl.where(is_h0[:, None], p_own, 0.0).to(V_DTYPE)
            p1 = tl.where(is_h0[:, None], 0.0, p_own).to(V_DTYPE)
            acc_own = tl.dot(p0, ov0, acc=acc_own * alpha[:, None])
            acc_own = tl.dot(p1, ov1, acc=acc_own)
            acc_h0 = tl.dot(p_don, vh0, acc=acc_h0 * alpha[:, None])
            acc_h1 = tl.dot(p_don, vh1, acc=acc_h1 * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    norm_own = tl.where(has_values[:, None], acc_own * inv_normalizer[:, None], 0.0)
    norm_h0 = tl.where(has_values[:, None], acc_h0 * inv_normalizer[:, None], 0.0)
    norm_h1 = tl.where(has_values[:, None], acc_h1 * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        o_kv_v = head_offsets // 8
        g_h_v = head_offsets % 8
        dst_own = (row.to(tl.int64) * NUM_QUERY_HEADS + head_offsets[:, None]) * HEAD_DIM + dim_offsets[None, :]
        dst_cat = ((o_kv_v[:, None].to(tl.int64) * num_rows + row) * 8 + g_h_v[:, None]) * (2 * HEAD_DIM) + dim_offsets[None, :]
        tl.store(out_own_ptr + dst_own, norm_own.to(out_own_ptr.dtype.element_ty))
        tl.store(out_hi_cat_ptr + dst_cat, norm_h0.to(out_hi_cat_ptr.dtype.element_ty))
        tl.store(out_hi_cat_ptr + dst_cat + HEAD_DIM, norm_h1.to(out_hi_cat_ptr.dtype.element_ty))
    else:
        partial_lse = tl.where(has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        partial_row = (split_id * num_rows + row).to(tl.int64)
        po_off = (partial_row * NUM_QUERY_HEADS + head_offsets[:, None]) * HEAD_DIM + dim_offsets[None, :]
        tl.store(part_own_ptr + po_off, norm_own)
        tl.store(part_hi0_ptr + po_off, norm_h0)
        tl.store(part_hi1_ptr + po_off, norm_h1)
        tl.store(part_lse_ptr + partial_row * NUM_QUERY_HEADS + head_offsets, partial_lse)
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


# =============================================================================
# 4. Public Paged QSA 3-Mode Entrypoints & Warmups
# =============================================================================


def qsa_lastkv_multimode_paged_attention(
    q: torch.Tensor,
    own_k_cache: torch.Tensor,
    own_v_cache: torch.Tensor,
    donor_k_cache: torch.Tensor,
    donor_v_cache: torch.Tensor,
    indices: torch.Tensor,
    own_block_table: torch.Tensor,
    donor_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    alpha_k: torch.Tensor,
    alpha_v: torch.Tensor,
    lastkv_chunk_size: int,
    use_prefill_config: bool,
    out: torch.Tensor,
    *,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    output_gate: torch.Tensor,
    sink_tokens: int = 0,
    mk_rope_a: Optional[torch.Tensor] = None,
    mk_rope_b: Optional[torch.Tensor] = None,
    mk_nope: Optional[torch.Tensor] = None,
    mv: Optional[torch.Tensor] = None,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
) -> torch.Tensor:
    if not q.shape[0]:
        return out
    mode_id = resolve_prev_chunk_mode_id(prev_chunk_mode)
    head_dim = q.shape[2]
    num_kv_heads = own_k_cache.shape[2]
    has_mkmv = (mk_rope_a is not None) and (mk_rope_b is not None) and (mk_nope is not None) and (mv is not None)
    is_fp8 = own_k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)

    q_past = _fast_qwen4_dual_q(q, mk_rope_a, mk_rope_b, mk_nope) if has_mkmv else q

    if is_fp8:
        assert k_scale is not None and v_scale is not None
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
        if own_k_cache.dtype == torch.uint8:
            q = q.view(torch.uint8)
            q_past = q_past.view(torch.uint8)
            softmax_scale *= 256.0 * 256.0
            output_scale *= 256.0
    else:
        softmax_scale = head_dim**-0.5
        output_scale = 1.0

    _, _, v_sel, v_plat = _get_vllm_qsa_helpers()
    sel_fn = v_sel if v_sel is not None else _select_config_fallback

    output_gate_view = output_gate.view_as(out)
    group_size = q.shape[1] // num_kv_heads
    block_m = triton.next_power_of_2(group_size)
    valid_counts = indices[:, -1]
    selection_width = indices.shape[1] - 1
    block_n, partial_warps, num_tiles, num_splits = sel_fn(
        q.shape[0], num_kv_heads, use_prefill_config, selection_width, is_fp8
    )

    out_donor = _get_scratch_tensor(q.device, out.dtype, "mm_out_don", tuple(out.shape)) if has_mkmv else out
    if num_splits == 1:
        part_own = out
        part_don = out_donor
        part_lse = out
    else:
        part_own = _get_scratch_tensor(q.device, torch.float32, "mm_part_own", (num_splits, *q.shape))
        part_don = _get_scratch_tensor(q.device, torch.float32, "mm_part_don", (num_splits, *q.shape)) if has_mkmv else part_own
        part_lse = _get_scratch_tensor(q.device, torch.float32, "mm_part_lse", (num_splits, q.shape[0], q.shape[1]))

    use_pdl = num_splits > 1 and (v_plat.is_arch_support_pdl() if v_plat is not None else False)
    _qsa_multimode_paged_gqa_splitk_kernel[(q.shape[0], num_kv_heads, num_splits)](
        q, q_past,
        own_k_cache, own_v_cache, donor_k_cache, donor_v_cache,
        indices, valid_counts, own_block_table, donor_block_table,
        token_to_req, logical_positions, seq_lens, query_start_loc,
        alpha_k, alpha_v,
        part_own, part_don, part_lse, out, out_donor,
        softmax_scale, output_scale, output_gate_view,
        q.stride(0), q.stride(1), q_past.stride(0), q_past.stride(1),
        own_k_cache.stride(0), own_k_cache.stride(1), own_k_cache.stride(2),
        own_v_cache.stride(0), own_v_cache.stride(1), own_v_cache.stride(2),
        donor_k_cache.stride(0), donor_k_cache.stride(1), donor_k_cache.stride(2),
        donor_v_cache.stride(0), donor_v_cache.stride(1), donor_v_cache.stride(2),
        indices.stride(0), valid_counts.stride(0),
        own_block_table.stride(0), donor_block_table.stride(0),
        out.stride(0), out.stride(1), out_donor.stride(0), out_donor.stride(1),
        output_gate_view.stride(0), output_gate_view.stride(1),
        q.shape[0], own_k_cache.shape[0], donor_k_cache.shape[0], own_block_table.shape[0],
        TOPK=selection_width, PAGE_SIZE=own_k_cache.shape[1],
        OWN_PAGE_TABLE_WIDTH=own_block_table.shape[1],
        DONOR_PAGE_TABLE_WIDTH=donor_block_table.shape[1],
        LASTKV_CHUNK=int(lastkv_chunk_size), SINK_TOKENS=int(sink_tokens),
        HAS_MKMV=has_mkmv, PREV_CHUNK_MODE=mode_id,
        DONOR_AFTER_CONSUMER=bool(donor_after_consumer),
        GROUP_SIZE=group_size, HEAD_DIM=head_dim, NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits, NUM_TILES=num_tiles,
        BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=partial_warps, num_stages=1, launch_pdl=use_pdl,
    )
    if num_splits > 1:
        if has_mkmv:
            _qsa_multimode_merge_dual_kernel[(q.shape[0], q.shape[1])](
                part_own, part_don, part_lse, out, out_donor,
                out.stride(0), out.stride(1), out_donor.stride(0), out_donor.stride(1),
                q.shape[0], HEAD_DIM=head_dim, NUM_QUERY_HEADS=q.shape[1],
                NUM_SPLITS=num_splits, BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2, num_stages=1, launch_pdl=use_pdl,
            )
        else:
            _qsa_multimode_merge_single_gated_kernel[(q.shape[0], q.shape[1])](
                part_own, part_lse, out, output_gate_view,
                out.stride(0), out.stride(1), output_gate_view.stride(0), output_gate_view.stride(1),
                q.shape[0], HEAD_DIM=head_dim, NUM_QUERY_HEADS=q.shape[1],
                NUM_SPLITS=num_splits, BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2, num_stages=1, launch_pdl=use_pdl,
            )

    if has_mkmv:
        n_tok = q.shape[0]
        od_b = out_donor.view(n_tok, num_kv_heads, group_size, head_dim).permute(1, 0, 2, 3).reshape(num_kv_heads, n_tok * group_size, head_dim)
        don_proj = (
            torch.bmm(od_b, mv.to(out_donor.dtype))
            .view(num_kv_heads, n_tok, group_size, head_dim)
            .permute(1, 0, 2, 3)
            .reshape(n_tok, q.shape[1], head_dim)
            .float()
        )
        out.copy_(((out.float() + don_proj) * torch.sigmoid(output_gate_view.float())).to(out.dtype))
    return out


def qsa_lastkv_xhdual_multimode_paged_attention(
    q: torch.Tensor,
    own_k_cache: torch.Tensor,
    own_v_cache: torch.Tensor,
    hi_k_cache: torch.Tensor,
    hi_v_cache: torch.Tensor,
    indices: torch.Tensor,
    own_block_table: torch.Tensor,
    hi_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    alpha_k: torch.Tensor,
    alpha_v: torch.Tensor,
    lastkv_chunk_size: int,
    use_prefill_config: bool,
    out: torch.Tensor,
    *,
    mk_rope_a_hi: torch.Tensor,
    mk_rope_b_hi: torch.Tensor,
    mk_nope_hi: torch.Tensor,
    mv_hi: torch.Tensor,
    lo_k_cache: Optional[torch.Tensor] = None,
    lo_v_cache: Optional[torch.Tensor] = None,
    lo_block_table: Optional[torch.Tensor] = None,
    mk_rope_a_lo: Optional[torch.Tensor] = None,
    mk_rope_b_lo: Optional[torch.Tensor] = None,
    mk_nope_lo: Optional[torch.Tensor] = None,
    mv_lo: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    output_gate: torch.Tensor,
    sink_tokens: int = 0,
    dynq_w1: Optional[torch.Tensor] = None,
    dynq_w3: Optional[torch.Tensor] = None,
    dynq_w2: Optional[torch.Tensor] = None,
    dyno_w1: Optional[torch.Tensor] = None,
    dyno_wq: Optional[torch.Tensor] = None,
    dyno_w2: Optional[torch.Tensor] = None,
    q_raw_for_dyn: Optional[torch.Tensor] = None,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
) -> torch.Tensor:
    if not q.shape[0]:
        return out
    mode_id = PREV_CHUNK_MODE_TO_ID[prev_chunk_mode]
    if not q.is_contiguous():
        q = q.contiguous()
    work_dt = (
        out.dtype
        if out.dtype in (torch.float16, torch.bfloat16)
        else (q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
    )
    if q_raw_for_dyn is None:
        q_raw_for_dyn = q if q.dtype == work_dt else q.to(work_dt)
    head_dim = q.shape[2]
    num_kv_heads = own_k_cache.shape[2]
    assert num_kv_heads == 2, f"QSA xhdual kernel requires H_kv=2 (TP=1), got {num_kv_heads}"
    has_lo = (
        (lo_k_cache is not None)
        and (lo_v_cache is not None)
        and (lo_block_table is not None)
        and (mk_rope_a_lo is not None)
        and (mk_rope_b_lo is not None)
        and (mk_nope_lo is not None)
        and (mv_lo is not None)
    )
    is_fp8 = own_k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)

    # Fast Hopper 1-KV all-16-heads-in-1-CTA (`BLOCK_M=16`) + fused 1-row Triton pre/post path!
    if (not has_lo) and q.shape[1] == 16 and head_dim == 256:
        import os as _os
        n_tok = q.shape[0]
        dev = q.device
        dt = work_dt
        half_r = mk_rope_a_hi.shape[-1]
        rope_d = half_r * 2
        nope_d = head_dim - rope_d
        block_n_nope = triton.next_power_of_2(nope_d)
        ra_o, rb_o, mkn_bmm, mv_bmm, dynq_w13, dynq_w2_c, dyno_w1_c, dyno_wq_c, dyno_w2_c, dynq_w13_wq = _pack_xhdual_1kv_weights(
            mk_rope_a_hi, mk_rope_b_hi, mk_nope_hi, mv_hi, dynq_w1, dynq_w3, dynq_w2, dyno_w1, dyno_wq, dyno_w2, dt=dt
        )
        if q_raw_for_dyn.dtype == dt and q_raw_for_dyn.is_contiguous():
            q_bf16 = q_raw_for_dyn
        else:
            q_bf16 = q_raw_for_dyn.to(dt).contiguous()
        q_hi0 = _get_scratch_tensor(dev, q.dtype, "ah_qhi0", (n_tok, 16, head_dim))
        q_hi1 = _get_scratch_tensor(dev, q.dtype, "ah_qhi1", (n_tok, 16, head_dim))
        is_fp8_q = q.dtype == torch.float8_e4m3fn
        has_dq = dynq_w13 is not None
        has_do = dyno_w2_c is not None
        use_fused_decode = (
            (not torch.cuda.is_current_stream_capturing())
            and (n_tok <= 4)
            and (half_r == 32)
            and (nope_d == 192)
            and ((not has_dq) or (dynq_w2_c.shape[1] == 64))
            and ((not has_do) or (dyno_w2_c.shape[1] == 64))
            and ((not has_do) or (dynq_w13_wq is not None))
        )
        h13_gq = None
        gq_col_off = 0
        gq_fused = None
        q_nope_u = None
        if use_fused_decode:
            w13q_src = dynq_w13_wq if dynq_w13_wq is not None else (dynq_w13 if dynq_w13 is not None else mkn_bmm)
            w2_src = dynq_w2_c if dynq_w2_c is not None else mkn_bmm
            gq_fused = _get_scratch_tensor(dev, dt, "ah_gqfused", (16, n_tok, 64))
            _mm_fused_pre_qhi_decode_kernel[(n_tok * 16,)](
                q_bf16, ra_o, rb_o, mkn_bmm, w13q_src, w2_src,
                q_hi0, q_hi1, gq_fused,
                n_tok, w13q_src.shape[-1],
                H_Q=16, D=256, HALF_R=32, NOPE_D=192, R=64,
                HAS_DQ=has_dq, HAS_WQ=(has_do and dynq_w13_wq is not None), IS_FP8_OUT=is_fp8_q,
                num_warps=4,
            )
        else:
            q_nope = _get_scratch_tensor(dev, dt, "ah_qnope", (2, n_tok * 8, nope_d))
            q_nope_u = _get_scratch_tensor(dev, dt, "ah_qnopeu", (16, n_tok, nope_d))
            _mm_extract_nope_rms_kernel[(n_tok * 16,)](
                q_bf16, q_nope, q_nope_u, n_tok,
                H_Q=16, D=head_dim, ROPE_D=rope_d, NOPE_D=nope_d, BLOCK_N=block_n_nope, num_warps=4,
            )
            qp_nope_flat = _get_scratch_tensor(dev, dt, "ah_qpnope", (2, n_tok * 8, 2 * nope_d))
            torch.bmm(q_nope, mkn_bmm, out=qp_nope_flat)
            if has_dq:
                r_dim = dynq_w2_c.shape[1]
                if dynq_w13_wq is not None:
                    h13_gq = _get_scratch_tensor(dev, dt, "ah_h13gq", (16, n_tok, dynq_w13_wq.shape[-1]))
                    torch.bmm(q_nope_u, dynq_w13_wq, out=h13_gq)
                    h13_src = h13_gq
                    gq_col_off = 2 * r_dim
                else:
                    h13_src = _get_scratch_tensor(dev, dt, "ah_h13", (16, n_tok, dynq_w13.shape[-1]))
                    torch.bmm(q_nope_u, dynq_w13, out=h13_src)
                h_act = _get_scratch_tensor(dev, dt, "ah_hact", (16, n_tok, r_dim))
                _mm_silu_mul_split_kernel[(16 * n_tok,)](
                    h13_src, h_act, h13_src.shape[-1], 16 * n_tok, R=r_dim, num_warps=2,
                )
                dq = _get_scratch_tensor(dev, dt, "ah_dq", (16, n_tok, 2 * nope_d))
                torch.bmm(h_act, dynq_w2_c, out=dq)
                _mm_pack_qhi01_kernel[(n_tok * 16,)](
                    q_bf16, ra_o, rb_o, qp_nope_flat, dq, q_hi0, q_hi1, n_tok,
                    H_Q=16, G=8, D=head_dim, HALF_R=half_r, NOPE_D=nope_d, BLOCK_N=block_n_nope,
                    HAS_DQ=True, IS_FP8_OUT=is_fp8_q, num_warps=4,
                )
            else:
                _mm_pack_qhi01_kernel[(n_tok * 16,)](
                    q_bf16, ra_o, rb_o, qp_nope_flat, qp_nope_flat, q_hi0, q_hi1, n_tok,
                    H_Q=16, G=8, D=head_dim, HALF_R=half_r, NOPE_D=nope_d, BLOCK_N=block_n_nope,
                    HAS_DQ=False, IS_FP8_OUT=is_fp8_q, num_warps=4,
                )

        q_kern, q_hi0_k, q_hi1_k = q, q_hi0, q_hi1
        if is_fp8:
            assert k_scale is not None and v_scale is not None
            softmax_scale = (head_dim**-0.5) * float(k_scale)
            output_scale = float(v_scale)
            if own_k_cache.dtype == torch.uint8:
                q_kern = q_kern.view(torch.uint8)
                q_hi0_k = q_hi0_k.view(torch.uint8)
                q_hi1_k = q_hi1_k.view(torch.uint8)
                softmax_scale *= 256.0 * 256.0
                output_scale *= 256.0
        else:
            softmax_scale = head_dim**-0.5
            output_scale = 1.0

        _, _, v_sel, v_plat = _get_vllm_qsa_helpers()
        sel_fn = v_sel if v_sel is not None else _select_config_fallback
        output_gate_view = output_gate.view_as(out)
        valid_counts = indices[:, -1]
        selection_width = indices.shape[1] - 1
        block_n, partial_warps, num_tiles, num_splits = sel_fn(
            n_tok, num_kv_heads, use_prefill_config, selection_width, is_fp8
        )
        # Only double splits at low batch (`n_tok <= 8`) where `n_tok * splits < 132` Hopper SMs;
        # at `n_tok = 16..32`, keeping base splits avoids 2x FP32 partial-buffer merge traffic!
        if n_tok <= 8 and num_splits * 2 <= num_tiles:
            num_splits = num_splits * 2
        if partial_warps < 4:
            # Hopper WGMMA (BLOCK_M=16, 3x [16,256] FP32 accumulators) requires >= 1 warpgroup (4 warps = 128 threads);
            # prevents 28.6 ms num_warps=1 register spill and beats stock vLLM prefill QSA (21.4 ms) by 4.68x (4.56 ms)!
            block_n = 32
            num_tiles = triton.cdiv(selection_width, 32)
            if num_splits > num_tiles:
                num_splits = num_tiles
            partial_warps = 4

        out_own = _get_scratch_tensor(dev, dt, "ah_oown", (n_tok, 16, head_dim))
        out_hi_cat = _get_scratch_tensor(dev, dt, "ah_ohicat", (2, n_tok * 8, 2 * head_dim))
        if num_splits == 1:
            part_own = out_own
            part_hi0 = out_hi_cat
            part_hi1 = out_hi_cat
            part_lse = out_own
        else:
            part_own = _get_scratch_tensor(dev, torch.float32, "ah_pown", (num_splits, n_tok, 16, head_dim))
            part_hi0 = _get_scratch_tensor(dev, torch.float32, "ah_phi0", (num_splits, n_tok, 16, head_dim))
            part_hi1 = _get_scratch_tensor(dev, torch.float32, "ah_phi1", (num_splits, n_tok, 16, head_dim))
            part_lse = _get_scratch_tensor(dev, torch.float32, "ah_plse", (num_splits, n_tok, 16))

        is_sm100_plus = _DEV_SM100_CACHE.get(dev)
        if is_sm100_plus is None:
            is_sm100_plus = torch.cuda.is_available() and (torch.cuda.get_device_capability(dev)[0] >= 10)
            _DEV_SM100_CACHE[dev] = is_sm100_plus
        use_pdl = num_splits > 1 and is_sm100_plus and (v_plat.is_arch_support_pdl() if v_plat is not None else False)
        use_own_if_resident = _os.environ.get("LASTKV_PIN_TOOL_SPANS", "0") == "1"
        _qsa_xhdual_allheads_multimode_splitk_kernel[(n_tok, num_splits)](
            q_kern, q_hi0_k, q_hi1_k,
            own_k_cache, own_v_cache, hi_k_cache, hi_v_cache,
            indices, valid_counts, own_block_table, hi_block_table,
            token_to_req, logical_positions, seq_lens, query_start_loc,
            alpha_k, alpha_v,
            part_own, part_hi0, part_hi1, part_lse,
            out_own, out_hi_cat,
            softmax_scale, output_scale,
            q_kern.stride(0), q_kern.stride(1),
            own_k_cache.stride(0), own_k_cache.stride(1), own_k_cache.stride(2),
            own_v_cache.stride(0), own_v_cache.stride(1), own_v_cache.stride(2),
            hi_k_cache.stride(0), hi_k_cache.stride(1), hi_k_cache.stride(2),
            hi_v_cache.stride(0), hi_v_cache.stride(1), hi_v_cache.stride(2),
            indices.stride(0), valid_counts.stride(0),
            own_block_table.stride(0), hi_block_table.stride(0),
            n_tok, own_k_cache.shape[0], hi_k_cache.shape[0], own_block_table.shape[0],
            TOPK=selection_width,
            PAGE_SIZE=own_k_cache.shape[1],
            OWN_PAGE_TABLE_WIDTH=own_block_table.shape[1],
            HI_PAGE_TABLE_WIDTH=hi_block_table.shape[1],
            LASTKV_CHUNK=int(lastkv_chunk_size),
            SINK_TOKENS=int(sink_tokens),
            PREV_CHUNK_MODE=mode_id,
            DONOR_AFTER_CONSUMER=bool(donor_after_consumer),
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=16,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=16,
            BLOCK_N=block_n,
            num_warps=partial_warps,
            num_stages=1,
            launch_pdl=use_pdl,
            USE_OWN_IF_RESIDENT=use_own_if_resident,
        )
        oh_u = None
        if num_splits > 1:
            write_oh_u = has_do and (not use_fused_decode)
            oh_u = _get_scratch_tensor(dev, dt, "ah_ohu", (16, n_tok, 2 * head_dim)) if write_oh_u else out_hi_cat
            _mm_xhdual_merge_cat_kernel[(n_tok, 16)](
                part_own, part_hi0, part_hi1, part_lse,
                out_own, out_hi_cat, oh_u,
                n_tok,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=16,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                WRITE_OH_U=write_oh_u,
                num_warps=4,
                num_stages=1,
                launch_pdl=use_pdl,
            )

        if use_fused_decode:
            dw1_src = dyno_w1_c if dyno_w1_c is not None else mv_bmm
            dw2_src = dyno_w2_c if dyno_w2_c is not None else mv_bmm
            _mm_fused_post_o_decode_kernel[(n_tok * 16,)](
                out_own, out_hi_cat, mv_bmm, dw1_src, gq_fused, dw2_src, output_gate_view, out,
                output_gate_view.stride(0), output_gate_view.stride(1),
                out.stride(0), out.stride(1),
                n_tok, H_Q=16, D=256, R=64, HAS_DO=has_do, num_warps=4,
            )
            return out

        o_lin = _get_scratch_tensor(dev, dt, "ah_olin", (2, n_tok * 8, head_dim))
        torch.bmm(out_hi_cat, mv_bmm, out=o_lin)
        if has_do:
            r_o = dyno_w2_c.shape[1]
            if oh_u is None:
                oh_u = _get_scratch_tensor(dev, dt, "ah_ohu", (16, n_tok, 2 * head_dim))
                _mm_rmsnorm_kv2_to_hq16_kernel[(n_tok * 16,)](
                    out_hi_cat, oh_u, n_tok, H_Q=16, G=8, D=2 * head_dim, BLOCK_D=2 * head_dim, num_warps=4
                )
            g1 = _get_scratch_tensor(dev, dt, "ah_g1", (16, n_tok, r_o))
            torch.bmm(oh_u, dyno_w1_c, out=g1)
            if h13_gq is not None:
                gq_src = h13_gq
                gq_stride = h13_gq.shape[-1]
                gq_off = gq_col_off
            else:
                gq_src = _get_scratch_tensor(dev, dt, "ah_gq", (16, n_tok, r_o))
                torch.bmm(q_nope_u, dyno_wq_c, out=gq_src)
                gq_stride = r_o
                gq_off = 0
            g_act = _get_scratch_tensor(dev, dt, "ah_gact", (16, n_tok, r_o))
            _mm_silu_mul_pair_kernel[(16 * n_tok,)](
                g1, gq_src, g_act, gq_stride, gq_off, 16 * n_tok, R=r_o, num_warps=2,
            )
            do = _get_scratch_tensor(dev, dt, "ah_do", (16, n_tok, head_dim))
            torch.bmm(g_act, dyno_w2_c, out=do)
            _mm_dyno_gate_epilogue_kernel[(n_tok * 16,)](
                out_own, o_lin, do, output_gate_view, out,
                output_gate_view.stride(0), output_gate_view.stride(1),
                out.stride(0), out.stride(1),
                n_tok, H_Q=16, D=head_dim, HAS_DO=True, num_warps=4,
            )
        else:
            _mm_dyno_gate_epilogue_kernel[(n_tok * 16,)](
                out_own, o_lin, out_own, output_gate_view, out,
                output_gate_view.stride(0), output_gate_view.stride(1),
                out.stride(0), out.stride(1),
                n_tok, H_Q=16, D=head_dim, HAS_DO=False, num_warps=4,
            )
        return out

    q_hi0, q_hi1 = _fast_qwen4_xh_dual_q(
        q, mk_rope_a_hi, mk_rope_b_hi, mk_nope_hi,
        dynq_w1=dynq_w1, dynq_w3=dynq_w3, dynq_w2=dynq_w2,
    )
    if has_lo:
        q_lo0, q_lo1 = _fast_qwen4_xh_dual_q(q, mk_rope_a_lo, mk_rope_b_lo, mk_nope_lo)
    else:
        q_lo0, q_lo1 = q_hi0, q_hi1
        lo_k_cache, lo_v_cache, lo_block_table = hi_k_cache, hi_v_cache, hi_block_table

    if is_fp8:
        assert k_scale is not None and v_scale is not None
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
        if own_k_cache.dtype == torch.uint8:
            q = q.view(torch.uint8)
            q_hi0 = q_hi0.view(torch.uint8)
            q_hi1 = q_hi1.view(torch.uint8)
            q_lo0 = q_lo0.view(torch.uint8)
            q_lo1 = q_lo1.view(torch.uint8)
            softmax_scale *= 256.0 * 256.0
            output_scale *= 256.0
    else:
        softmax_scale = head_dim**-0.5
        output_scale = 1.0

    _, _, v_sel, v_plat = _get_vllm_qsa_helpers()
    sel_fn = v_sel if v_sel is not None else _select_config_fallback

    group_size = q.shape[1] // num_kv_heads
    block_m = triton.next_power_of_2(group_size)
    valid_counts = indices[:, -1]
    selection_width = indices.shape[1] - 1
    block_n, partial_warps, num_tiles, num_splits = sel_fn(
        q.shape[0], num_kv_heads, use_prefill_config, selection_width, is_fp8
    )

    out_c = out if out.is_contiguous() else _get_scratch_tensor(q.device, out.dtype, "xh_out_c", tuple(out.shape))
    out_hi0 = _get_scratch_tensor(q.device, out.dtype, "xh_out_h0", tuple(out_c.shape))
    out_hi1 = _get_scratch_tensor(q.device, out.dtype, "xh_out_h1", tuple(out_c.shape))
    out_lo0 = _get_scratch_tensor(q.device, out.dtype, "xh_out_l0", tuple(out_c.shape)) if has_lo else out_hi0
    out_lo1 = _get_scratch_tensor(q.device, out.dtype, "xh_out_l1", tuple(out_c.shape)) if has_lo else out_hi1

    if num_splits == 1:
        part_own, part_hi0, part_hi1, part_lo0, part_lo1, part_lse = out_c, out_hi0, out_hi1, out_lo0, out_lo1, out_c
    else:
        pshp = (num_splits, *q.shape)
        part_own = _get_scratch_tensor(q.device, torch.float32, "xh_part_own", pshp)
        part_hi0 = _get_scratch_tensor(q.device, torch.float32, "xh_part_h0", pshp)
        part_hi1 = _get_scratch_tensor(q.device, torch.float32, "xh_part_h1", pshp)
        part_lo0 = _get_scratch_tensor(q.device, torch.float32, "xh_part_l0", pshp) if has_lo else part_hi0
        part_lo1 = _get_scratch_tensor(q.device, torch.float32, "xh_part_l1", pshp) if has_lo else part_hi1
        part_lse = _get_scratch_tensor(q.device, torch.float32, "xh_part_lse", (num_splits, q.shape[0], q.shape[1]))

    use_pdl = num_splits > 1 and (v_plat.is_arch_support_pdl() if v_plat is not None else False)
    _qsa_xhdual_multimode_paged_gqa_splitk_kernel[(q.shape[0], num_kv_heads, num_splits)](
        q, q_hi0, q_hi1, q_lo0, q_lo1,
        own_k_cache, own_v_cache, hi_k_cache, hi_v_cache, lo_k_cache, lo_v_cache,
        indices, valid_counts, own_block_table, hi_block_table, lo_block_table,
        token_to_req, logical_positions, seq_lens, query_start_loc,
        alpha_k, alpha_v,
        part_own, part_hi0, part_hi1, part_lo0, part_lo1, part_lse,
        out_c, out_hi0, out_hi1, out_lo0, out_lo1,
        softmax_scale, output_scale,
        q.stride(0), q.stride(1),
        own_k_cache.stride(0), own_k_cache.stride(1), own_k_cache.stride(2),
        own_v_cache.stride(0), own_v_cache.stride(1), own_v_cache.stride(2),
        hi_k_cache.stride(0), hi_k_cache.stride(1), hi_k_cache.stride(2),
        hi_v_cache.stride(0), hi_v_cache.stride(1), hi_v_cache.stride(2),
        lo_k_cache.stride(0), lo_k_cache.stride(1), lo_k_cache.stride(2),
        lo_v_cache.stride(0), lo_v_cache.stride(1), lo_v_cache.stride(2),
        indices.stride(0), valid_counts.stride(0),
        own_block_table.stride(0), hi_block_table.stride(0), lo_block_table.stride(0),
        out_c.stride(0), out_c.stride(1),
        q.shape[0], own_k_cache.shape[0], hi_k_cache.shape[0], lo_k_cache.shape[0], own_block_table.shape[0],
        TOPK=selection_width, PAGE_SIZE=own_k_cache.shape[1],
        OWN_PAGE_TABLE_WIDTH=own_block_table.shape[1],
        HI_PAGE_TABLE_WIDTH=hi_block_table.shape[1],
        LO_PAGE_TABLE_WIDTH=lo_block_table.shape[1],
        LASTKV_CHUNK=int(lastkv_chunk_size), SINK_TOKENS=int(sink_tokens),
        HAS_LO=has_lo, PREV_CHUNK_MODE=mode_id,
        DONOR_AFTER_CONSUMER=bool(donor_after_consumer),
        GROUP_SIZE=group_size, HEAD_DIM=head_dim, NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits, NUM_TILES=num_tiles,
        BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=partial_warps, num_stages=1, launch_pdl=use_pdl,
    )
    if num_splits > 1:
        _qsa_xhdual_multimode_merge_kernel[(q.shape[0], q.shape[1])](
            part_own, part_hi0, part_hi1, part_lo0, part_lo1, part_lse,
            out_c, out_hi0, out_hi1, out_lo0, out_lo1,
            out_c.stride(0), out_c.stride(1), q.shape[0],
            HEAD_DIM=head_dim, NUM_QUERY_HEADS=q.shape[1],
            HAS_LO=has_lo, NUM_SPLITS=num_splits, BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            num_warps=2, num_stages=1, launch_pdl=use_pdl,
        )

    return _fast_qwen4_xh_combine(
        out_c, out_hi0, out_hi1, q_raw_for_dyn, output_gate,
        mv_hi, rope_d=mk_rope_a_hi.shape[-1] * 2,
        has_lo=has_lo, out_lo0=out_lo0, out_lo1=out_lo1, mv_lo=mv_lo,
        dyno_w1=dyno_w1, dyno_wq=dyno_wq, dyno_w2=dyno_w2,
        out_dst=out,
    )


def warmup_qsa_multimode_paged_attention(
    own_kv_cache: torch.Tensor,
    donor_kv_cache: torch.Tensor,
    own_block_table: torch.Tensor,
    donor_block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
    lastkv_chunk_size: int,
    sink_tokens: int = 0,
    has_mkmv: bool = False,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
) -> Tuple[Tuple[int, ...], ...]:
    from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
    from vllm.models.qwen4_exp.nvidia.ops.qsa import _select_config
    from vllm.platforms import current_platform

    mode_id = resolve_prev_chunk_mode_id(prev_chunk_mode)
    head_dim = own_kv_cache.shape[-1] // 2
    own_k, own_v = own_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    donor_k, donor_v = donor_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    is_fp8 = own_kv_cache.dtype == torch.uint8
    fp8_dtype = torch.float8_e4m3fn if current_platform.has_device_capability(89) else torch.uint8
    cache_dtype = fp8_dtype if is_fp8 else own_k.dtype
    num_kv_heads = own_k.shape[2]
    group_size = num_query_heads // num_kv_heads
    block_m = triton.next_power_of_2(group_size)
    profiles = {
        _select_config(num_rows, num_kv_heads, use_prefill_config, selection_width, is_fp8)
        for num_rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 2048)
        for use_prefill_config in (False, True)
    }
    num_rows = 16
    num_requests = 16
    q_ptr = TritonWarmupTensor(cache_dtype if is_fp8 else torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    ok_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(own_k.shape), strides=tuple(own_k.stride()))
    ov_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(own_v.shape), strides=tuple(own_v.stride()))
    dk_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(donor_k.shape), strides=tuple(donor_k.stride()))
    dv_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(donor_v.shape), strides=tuple(donor_v.stride()))
    packed_width = selection_width + 1
    indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, packed_width))
    valid_counts_ptr = TritonWarmupTensor(
        torch.int32, aligned=selection_width * torch.int32.itemsize % 16 == 0,
        shape=(num_rows,), strides=(packed_width,),
    )
    own_bt_ptr = TritonWarmupTensor(own_block_table.dtype, shape=tuple(own_block_table.shape), strides=tuple(own_block_table.stride()))
    donor_bt_ptr = TritonWarmupTensor(donor_block_table.dtype, shape=tuple(donor_block_table.shape), strides=tuple(donor_block_table.stride()))
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    logical_positions_ptr = TritonWarmupTensor(torch.int64)
    seq_lens_ptr = TritonWarmupTensor(torch.int32, shape=(num_requests,))
    query_start_loc_ptr = TritonWarmupTensor(torch.int32, shape=(num_requests + 1,))
    alpha_k_ptr = TritonWarmupTensor(torch.float32, shape=(num_kv_heads,))
    alpha_v_ptr = TritonWarmupTensor(torch.float32, shape=(num_kv_heads,))
    output_ptr = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    output_gate_ptr = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    row_stride, head_stride = num_query_heads * head_dim, head_dim
    warmed = []
    for block_n, warps, num_tiles, num_splits in sorted(profiles):
        part_ptr = output_ptr if num_splits == 1 else TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, num_query_heads, head_dim))
        lse_ptr = output_ptr if num_splits == 1 else TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, num_query_heads))
        use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
        _qsa_multimode_paged_gqa_splitk_kernel.warmup(
            q_ptr, q_ptr, ok_ptr, ov_ptr, dk_ptr, dv_ptr,
            indices_ptr, valid_counts_ptr, own_bt_ptr, donor_bt_ptr,
            token_to_req_ptr, logical_positions_ptr, seq_lens_ptr, query_start_loc_ptr,
            alpha_k_ptr, alpha_v_ptr,
            part_ptr, part_ptr, lse_ptr, output_ptr, output_ptr,
            1.0, 1.0, output_gate_ptr,
            row_stride, head_stride, row_stride, head_stride,
            own_k.stride(0), own_k.stride(1), own_k.stride(2),
            own_v.stride(0), own_v.stride(1), own_v.stride(2),
            donor_k.stride(0), donor_k.stride(1), donor_k.stride(2),
            donor_v.stride(0), donor_v.stride(1), donor_v.stride(2),
            packed_width, packed_width,
            own_block_table.stride(0), donor_block_table.stride(0),
            row_stride, head_stride, row_stride, head_stride, row_stride, head_stride,
            num_rows, own_kv_cache.shape[0], donor_kv_cache.shape[0], num_requests,
            TOPK=selection_width, PAGE_SIZE=own_k.shape[1],
            OWN_PAGE_TABLE_WIDTH=own_block_table.shape[1],
            DONOR_PAGE_TABLE_WIDTH=donor_block_table.shape[1],
            LASTKV_CHUNK=int(lastkv_chunk_size), SINK_TOKENS=int(sink_tokens),
            HAS_MKMV=bool(has_mkmv), PREV_CHUNK_MODE=mode_id,
            DONOR_AFTER_CONSUMER=bool(donor_after_consumer),
            GROUP_SIZE=group_size, HEAD_DIM=head_dim, NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits, NUM_TILES=num_tiles,
            BLOCK_M=block_m, BLOCK_N=block_n, num_warps=warps, num_stages=1,
            launch_pdl=use_pdl, grid=(num_rows, num_kv_heads, num_splits),
        )
        warmed.append((block_n, num_splits, warps))
    return tuple(warmed)


def warmup_qsa_xhdual_multimode_paged_attention(
    own_kv_cache: torch.Tensor,
    hi_kv_cache: torch.Tensor,
    own_block_table: torch.Tensor,
    hi_block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
    lastkv_chunk_size: int,
    sink_tokens: int = 0,
    has_lo: bool = False,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
) -> Tuple[Tuple[int, ...], ...]:
    from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
    from vllm.models.qwen4_exp.nvidia.ops.qsa import _select_config
    from vllm.platforms import current_platform

    mode_id = resolve_prev_chunk_mode_id(prev_chunk_mode)
    head_dim = own_kv_cache.shape[-1] // 2
    own_k, own_v = own_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    hi_k, hi_v = hi_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    is_fp8 = own_kv_cache.dtype == torch.uint8
    fp8_dtype = torch.float8_e4m3fn if current_platform.has_device_capability(89) else torch.uint8
    cache_dtype = fp8_dtype if is_fp8 else own_k.dtype
    num_kv_heads = own_k.shape[2]
    group_size = num_query_heads // num_kv_heads
    block_m = triton.next_power_of_2(group_size)
    profiles = {
        _select_config(num_rows, num_kv_heads, use_prefill_config, selection_width, is_fp8)
        for num_rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 2048)
        for use_prefill_config in (False, True)
    }
    num_rows = 16
    num_requests = 16
    q_ptr = TritonWarmupTensor(cache_dtype if is_fp8 else torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    ok_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(own_k.shape), strides=tuple(own_k.stride()))
    ov_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(own_v.shape), strides=tuple(own_v.stride()))
    hk_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(hi_k.shape), strides=tuple(hi_k.stride()))
    hv_ptr = TritonWarmupTensor(cache_dtype, shape=tuple(hi_v.shape), strides=tuple(hi_v.stride()))
    packed_width = selection_width + 1
    indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, packed_width))
    valid_counts_ptr = TritonWarmupTensor(
        torch.int32, aligned=selection_width * torch.int32.itemsize % 16 == 0,
        shape=(num_rows,), strides=(packed_width,),
    )
    own_bt_ptr = TritonWarmupTensor(own_block_table.dtype, shape=tuple(own_block_table.shape), strides=tuple(own_block_table.stride()))
    hi_bt_ptr = TritonWarmupTensor(hi_block_table.dtype, shape=tuple(hi_block_table.shape), strides=tuple(hi_block_table.stride()))
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    logical_positions_ptr = TritonWarmupTensor(torch.int64)
    seq_lens_ptr = TritonWarmupTensor(torch.int32, shape=(num_requests,))
    query_start_loc_ptr = TritonWarmupTensor(torch.int32, shape=(num_requests + 1,))
    alpha_k_ptr = TritonWarmupTensor(torch.float32, shape=(num_kv_heads,))
    alpha_v_ptr = TritonWarmupTensor(torch.float32, shape=(num_kv_heads,))
    out_ptr = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    row_stride, head_stride = num_query_heads * head_dim, head_dim
    warmed = []
    if (not has_lo) and num_query_heads == 16 and head_dim == 256:
        out_cat_ptr = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, 2 * head_dim))
        is_sm100_plus = torch.cuda.is_available() and (torch.cuda.get_device_capability()[0] >= 10)
        expanded_profiles = set()
        for nr in (1, 2, 4, 8, 16, 32, 64, 128, 256, 2048):
            for use_pf in (False, True):
                block_n, warps, num_tiles, num_splits = _select_config(
                    nr, num_kv_heads, use_pf, selection_width, is_fp8
                )
                if nr <= 8 and num_splits * 2 <= num_tiles:
                    num_splits = num_splits * 2
                if warps < 4:
                    block_n = 32
                    num_tiles = triton.cdiv(selection_width, 32)
                    if num_splits > num_tiles:
                        num_splits = num_tiles
                    warps = 4
                expanded_profiles.add((block_n, warps, num_tiles, num_splits))
        for block_n, warps, num_tiles, num_splits in sorted(expanded_profiles):
            part_ptr = out_ptr if num_splits == 1 else TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, 16, head_dim))
            part_cat_ptr = out_cat_ptr if num_splits == 1 else part_ptr
            lse_ptr = out_ptr if num_splits == 1 else TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, 16))
            use_pdl = num_splits > 1 and is_sm100_plus and current_platform.is_arch_support_pdl()
            _qsa_xhdual_allheads_multimode_splitk_kernel.warmup(
                q_ptr, q_ptr, q_ptr,
                ok_ptr, ov_ptr, hk_ptr, hv_ptr,
                indices_ptr, valid_counts_ptr, own_bt_ptr, hi_bt_ptr,
                token_to_req_ptr, logical_positions_ptr, seq_lens_ptr, query_start_loc_ptr,
                alpha_k_ptr, alpha_v_ptr,
                part_ptr, part_cat_ptr, part_cat_ptr, lse_ptr,
                out_ptr, out_cat_ptr,
                1.0, 1.0, row_stride, head_stride,
                own_k.stride(0), own_k.stride(1), own_k.stride(2),
                own_v.stride(0), own_v.stride(1), own_v.stride(2),
                hi_k.stride(0), hi_k.stride(1), hi_k.stride(2),
                hi_v.stride(0), hi_v.stride(1), hi_v.stride(2),
                packed_width, packed_width,
                own_block_table.stride(0), hi_block_table.stride(0),
                num_rows, own_kv_cache.shape[0], hi_kv_cache.shape[0], num_requests,
                TOPK=selection_width, PAGE_SIZE=own_k.shape[1],
                OWN_PAGE_TABLE_WIDTH=own_block_table.shape[1],
                HI_PAGE_TABLE_WIDTH=hi_block_table.shape[1],
                LASTKV_CHUNK=int(lastkv_chunk_size), SINK_TOKENS=int(sink_tokens),
                PREV_CHUNK_MODE=mode_id, DONOR_AFTER_CONSUMER=bool(donor_after_consumer),
                HEAD_DIM=head_dim, NUM_QUERY_HEADS=16,
                NUM_SPLITS=num_splits, NUM_TILES=num_tiles,
                BLOCK_M=16, BLOCK_N=block_n, num_warps=warps, num_stages=1,
                launch_pdl=use_pdl, grid=(num_rows, num_splits),
            )
            warmed.append((block_n, num_splits, warps))
        return tuple(warmed)

    for block_n, warps, num_tiles, num_splits in sorted(profiles):
        part_ptr = out_ptr if num_splits == 1 else TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, num_query_heads, head_dim))
        lse_ptr = out_ptr if num_splits == 1 else TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, num_query_heads))
        use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
        _qsa_xhdual_multimode_paged_gqa_splitk_kernel.warmup(
            q_ptr, q_ptr, q_ptr, q_ptr, q_ptr,
            ok_ptr, ov_ptr, hk_ptr, hv_ptr, hk_ptr, hv_ptr,
            indices_ptr, valid_counts_ptr, own_bt_ptr, hi_bt_ptr, hi_bt_ptr,
            token_to_req_ptr, logical_positions_ptr, seq_lens_ptr, query_start_loc_ptr,
            alpha_k_ptr, alpha_v_ptr,
            part_ptr, part_ptr, part_ptr, part_ptr, part_ptr, lse_ptr,
            out_ptr, out_ptr, out_ptr, out_ptr, out_ptr,
            1.0, 1.0, row_stride, head_stride,
            own_k.stride(0), own_k.stride(1), own_k.stride(2),
            own_v.stride(0), own_v.stride(1), own_v.stride(2),
            hi_k.stride(0), hi_k.stride(1), hi_k.stride(2),
            hi_v.stride(0), hi_v.stride(1), hi_v.stride(2),
            hi_k.stride(0), hi_k.stride(1), hi_k.stride(2),
            hi_v.stride(0), hi_v.stride(1), hi_v.stride(2),
            packed_width, packed_width,
            own_block_table.stride(0), hi_block_table.stride(0), hi_block_table.stride(0),
            row_stride, head_stride,
            num_rows, own_kv_cache.shape[0], hi_kv_cache.shape[0], hi_kv_cache.shape[0], num_requests,
            TOPK=selection_width, PAGE_SIZE=own_k.shape[1],
            OWN_PAGE_TABLE_WIDTH=own_block_table.shape[1],
            HI_PAGE_TABLE_WIDTH=hi_block_table.shape[1],
            LO_PAGE_TABLE_WIDTH=hi_block_table.shape[1],
            LASTKV_CHUNK=int(lastkv_chunk_size), SINK_TOKENS=int(sink_tokens),
            HAS_LO=bool(has_lo), PREV_CHUNK_MODE=mode_id,
            DONOR_AFTER_CONSUMER=bool(donor_after_consumer),
            GROUP_SIZE=group_size, HEAD_DIM=head_dim, NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits, NUM_TILES=num_tiles,
            BLOCK_M=block_m, BLOCK_N=block_n, num_warps=warps, num_stages=1,
            launch_pdl=use_pdl, grid=(num_rows, num_kv_heads, num_splits),
        )
        warmed.append((block_n, num_splits, warps))
    return tuple(warmed)




def qsa_lastkv_sparse_paged_attention(
    *args: Any,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
    sliding_1c: Optional[bool] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Unified 3-mode QSA LastKV sparse paged attention entrypoint (blend / sliding_1c / sliding_1c_blend_1c)."""
    if sliding_1c is not None and prev_chunk_mode == "blend":
        prev_chunk_mode = "sliding_1c" if sliding_1c else "blend"
    return qsa_lastkv_multimode_paged_attention(
        *args,
        prev_chunk_mode=prev_chunk_mode,
        donor_after_consumer=donor_after_consumer,
        **kwargs,
    )


def qsa_lastkv_xhdual_sparse_paged_attention(
    *args: Any,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
    sliding_1c: Optional[bool] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Unified 3-mode Cross-Head Dual QSA LastKV sparse paged attention entrypoint."""
    if sliding_1c is not None and prev_chunk_mode == "blend":
        prev_chunk_mode = "sliding_1c" if sliding_1c else "blend"
    return qsa_lastkv_xhdual_multimode_paged_attention(
        *args,
        prev_chunk_mode=prev_chunk_mode,
        donor_after_consumer=donor_after_consumer,
        **kwargs,
    )


def warmup_qsa_lastkv_sparse_paged_attention(
    *args: Any,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
    sliding_1c: Optional[bool] = None,
    **kwargs: Any,
) -> Tuple[Tuple[int, ...], ...]:
    if sliding_1c is not None and prev_chunk_mode == "blend":
        prev_chunk_mode = "sliding_1c" if sliding_1c else "blend"
    return warmup_qsa_multimode_paged_attention(
        *args,
        prev_chunk_mode=prev_chunk_mode,
        donor_after_consumer=donor_after_consumer,
        **kwargs,
    )


def warmup_qsa_lastkv_xhdual_sparse_paged_attention(
    *args: Any,
    prev_chunk_mode: str = "blend",
    donor_after_consumer: bool = True,
    sliding_1c: Optional[bool] = None,
    **kwargs: Any,
) -> Tuple[Tuple[int, ...], ...]:
    if sliding_1c is not None and prev_chunk_mode == "blend":
        prev_chunk_mode = "sliding_1c" if sliding_1c else "blend"
    return warmup_qsa_xhdual_multimode_paged_attention(
        *args,
        prev_chunk_mode=prev_chunk_mode,
        donor_after_consumer=donor_after_consumer,
        **kwargs,
    )


__all__ = [
    "VALID_QWEN4_PREV_CHUNK_MODES",
    "PREV_CHUNK_MODE_TO_ID",
    "resolve_prev_chunk_mode_id",
    "compute_apc_safe_sliding_window",
    "clear_qwen4_vllm_scratch",
    "qsa_lastkv_multimode_paged_attention",
    "qsa_lastkv_xhdual_multimode_paged_attention",
    "warmup_qsa_multimode_paged_attention",
    "warmup_qsa_xhdual_multimode_paged_attention",
    "qsa_lastkv_sparse_paged_attention",
    "qsa_lastkv_xhdual_sparse_paged_attention",
    "warmup_qsa_lastkv_sparse_paged_attention",
    "warmup_qsa_lastkv_xhdual_sparse_paged_attention",
]
