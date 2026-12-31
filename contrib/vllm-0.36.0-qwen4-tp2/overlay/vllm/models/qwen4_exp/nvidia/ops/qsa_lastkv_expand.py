# SPDX-License-Identifier: Apache-2.0
"""Expand vLLM 0.36 QSA compressed-block selections into the token-level index
layout consumed by the LastKV kernels.

vLLM 0.36's QSA indexer returns `[rows, block_topk]` compressed block IDs
(-1 padded, valid entries first).  The LastKV kernels (ported from the LastKV
overlay) instead consume the *expanded* selection: `[rows, selection_width + 1]`
where the first `selection_width = block_topk * compress_ratio + compress_ratio
- 1` columns hold logical token positions (-1 padded) and the last column holds
the valid count.  The expansion reproduces `qsa_indexer.qsa_selected_tokens`
exactly: column c is token `c % ratio` of the `(c // ratio)`-th selected block,
followed by the open compression group's causal tail.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_EXPAND_SCRATCH: dict[tuple, torch.Tensor] = {}


@triton.jit
def _expand_qsa_block_ids_kernel(
    ids_ptr,
    pos_ptr,
    out_ptr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SEL_WIDTH: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    position = tl.load(pos_ptr + row).to(tl.int64)
    seq_len = tl.maximum(position + 1, 0).to(tl.int32)
    visible = seq_len // COMPRESS_RATIO
    n_blocks = tl.minimum(visible, BLOCK_TOPK)
    expanded = n_blocks * COMPRESS_RATIO
    tail_start = visible * COMPRESS_RATIO
    tail_count = seq_len - tail_start
    valid = tl.minimum(SEL_WIDTH, expanded + tail_count)

    for c0 in range(0, SEL_WIDTH, BLOCK_C):
        cols = c0 + tl.arange(0, BLOCK_C)
        mask = cols < SEL_WIDTH
        is_exp = cols < expanded
        blk_col = tl.minimum(cols // COMPRESS_RATIO, BLOCK_TOPK - 1)
        blk = tl.load(
            ids_ptr + row * BLOCK_TOPK + blk_col,
            mask=mask & is_exp,
            other=-1,
        ).to(tl.int32)
        tail_off = cols - expanded
        is_tail = (cols >= expanded) & (cols < expanded + tail_count)
        tok = tl.where(
            is_exp,
            blk * COMPRESS_RATIO + (cols % COMPRESS_RATIO),
            tl.where(is_tail, tail_start + tail_off, -1),
        )
        tok = tl.where(tok >= 0, tok, -1)
        tl.store(out_ptr + row * PACKED_WIDTH + cols, tok.to(tl.int32), mask=mask)

    tl.store(out_ptr + row * PACKED_WIDTH + SEL_WIDTH, valid.to(tl.int32))


def lastkv_selection_width(block_topk: int, compress_ratio: int) -> int:
    return block_topk * compress_ratio + compress_ratio - 1


def build_lastkv_token_indices(
    selected: torch.Tensor,
    logical_positions: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    """Return int32 `[rows, selection_width + 1]` LastKV token indices.

    `selected`: int32 `[rows, block_topk]` compressed block IDs.
    `logical_positions`: int64 `[rows]` per-row query token position.
    """
    if selected.ndim != 2 or selected.dtype != torch.int32:
        raise ValueError(
            f"selected must be int32 [rows, block_topk], got {selected.dtype} {tuple(selected.shape)}"
        )
    rows, block_topk = selected.shape
    if logical_positions.shape[0] != rows:
        raise ValueError(
            f"logical_positions rows {logical_positions.shape[0]} != selected rows {rows}"
        )
    if compress_ratio <= 0:
        raise ValueError(f"compress_ratio must be > 0, got {compress_ratio}")
    if not selected.is_contiguous():
        selected = selected.contiguous()
    pos = logical_positions
    if pos.dtype != torch.int64:
        pos = pos.to(torch.int64)
    if pos.device != selected.device:
        pos = pos.to(selected.device)
    if not pos.is_contiguous():
        pos = pos.contiguous()

    sel_width = lastkv_selection_width(block_topk, compress_ratio)
    packed_width = sel_width + 1
    key = (selected.device, rows, block_topk, compress_ratio)
    out = _EXPAND_SCRATCH.get(key)
    if out is None:
        out = torch.empty(
            (rows, packed_width), dtype=torch.int32, device=selected.device
        )
        _EXPAND_SCRATCH[key] = out
    _expand_qsa_block_ids_kernel[(rows,)](
        selected,
        pos,
        out,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        SEL_WIDTH=sel_width,
        PACKED_WIDTH=packed_width,
        BLOCK_C=256,
        num_warps=4,
    )
    return out
