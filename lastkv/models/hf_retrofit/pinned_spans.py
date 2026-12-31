"""Pinned full-KV span utilities for dynamic tool-schema / system-prompt retention (R01).

When new tool definitions are injected mid-conversation (e.g., BFCL multi-turn dynamic
tool updates), keeping those few hundred schema tokens pinned in every consumer layer's
own KV cache eliminates cross-layer donor compression loss on exact function/parameter
signatures while keeping KV overhead negligible (typically < 1-2% of context).
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence, Tuple, Union

Span = Tuple[int, int]
SpansInput = Union[Sequence[Span], Sequence[Sequence[Span]], None]

DEFAULT_TOOL_TAG_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<tools>", "</tools>"),
    ("<tool_definitions>", "</tool_definitions>"),
    ("<functions>", "</functions>"),
)


def normalize_pinned_spans(
    spans: Sequence[Span],
    *,
    seq_len: Optional[int] = None,
    max_pinned_tokens: Optional[int] = None,
) -> List[Span]:
    """Validate, clamp, sort, and merge overlapping ``[start, end)`` token spans."""
    cleaned: List[Span] = []
    for item in spans:
        if len(item) != 2:
            raise ValueError(f"Each pinned span must be a (start, end) tuple, got {item!r}")
        s, e = int(item[0]), int(item[1])
        if seq_len is not None:
            s = max(0, min(s, int(seq_len)))
            e = max(0, min(e, int(seq_len)))
        else:
            s = max(0, s)
            e = max(0, e)
        if e > s:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: (x[0], x[1]))
    merged: List[Span] = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    if max_pinned_tokens is not None and max_pinned_tokens >= 0:
        # Keep the most recent pinned spans first (newly added mid-turn tool schemas are highest priority)
        budget = int(max_pinned_tokens)
        kept_rev: List[Span] = []
        for s, e in reversed(merged):
            if budget <= 0:
                break
            length = e - s
            if length <= budget:
                kept_rev.append((s, e))
                budget -= length
            else:
                kept_rev.append((e - budget, e))
                budget = 0
        merged = list(reversed(kept_rev))
    return merged


def normalize_batch_pinned_spans(
    pinned_full_kv_spans: SpansInput,
    batch_size: int,
    *,
    seq_len: Optional[int] = None,
    max_pinned_tokens: Optional[int] = None,
) -> Optional[List[List[Span]]]:
    """Normalize either shared ``[(s, e), ...]`` or per-batch ``[[(s, e), ...], ...]`` spans."""
    if pinned_full_kv_spans is None:
        return None
    if len(pinned_full_kv_spans) == 0:
        return None
    first = pinned_full_kv_spans[0]
    # Distinguish shared Sequence[Tuple[int, int]] vs per-batch Sequence[Sequence[Tuple[int, int]]]
    if (
        isinstance(first, (tuple, list))
        and len(first) == 2
        and isinstance(first[0], int)
        and isinstance(first[1], int)
    ):
        shared = normalize_pinned_spans(
            pinned_full_kv_spans,  # type: ignore[arg-type]
            seq_len=seq_len,
            max_pinned_tokens=max_pinned_tokens,
        )
        return [shared for _ in range(batch_size)] if shared else None

    if len(pinned_full_kv_spans) != batch_size:
        raise ValueError(
            f"Per-batch pinned_full_kv_spans length ({len(pinned_full_kv_spans)}) != batch_size ({batch_size})"
        )
    out = [
        normalize_pinned_spans(item, seq_len=seq_len, max_pinned_tokens=max_pinned_tokens)  # type: ignore[arg-type]
        for item in pinned_full_kv_spans
    ]
    return out if any(out) else None


def pinned_spans_to_mask(
    spans: Sequence[Span],
    seq_len: int,
    device: Any = "cpu",
):
    """Build a 1D boolean tensor ``[seq_len]`` where pinned token positions are ``True``."""
    import torch

    mask = torch.zeros(int(seq_len), dtype=torch.bool, device=device)
    for s, e in spans:
        s_c = max(0, min(int(s), int(seq_len)))
        e_c = max(0, min(int(e), int(seq_len)))
        if e_c > s_c:
            mask[s_c:e_c] = True
    return mask


def detect_tool_schema_spans_in_text(
    text: str,
    tag_pairs: Sequence[Tuple[str, str]] = DEFAULT_TOOL_TAG_PAIRS,
) -> List[Span]:
    """Detect character spans ``[(char_start, char_end), ...]`` of tool definitions in raw prompt text."""
    spans: List[Span] = []
    for open_tag, close_tag in tag_pairs:
        start_idx = 0
        while True:
            pos = text.find(open_tag, start_idx)
            if pos < 0:
                break
            end_pos = text.find(close_tag, pos + len(open_tag))
            if end_pos < 0:
                spans.append((pos, len(text)))
                break
            spans.append((pos, end_pos + len(close_tag)))
            start_idx = end_pos + len(close_tag)

    # Also detect JSON function-schema arrays/blocks injected without XML tags
    for m in re.finditer(r'\{\s*"type"\s*:\s*"function"\s*,\s*"function"\s*:\s*\{', text):
        # Walk balanced braces up to a bounded window (16 KB)
        depth = 0
        end_i = m.start()
        limit = min(len(text), m.start() + 16384)
        for i in range(m.start(), limit):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_i = i + 1
                    break
        if end_i > m.start():
            spans.append((m.start(), end_i))
    return normalize_pinned_spans(spans, seq_len=len(text))


def detect_tool_schema_spans(
    token_ids: Sequence[int],
    tokenizer: Any,
    *,
    tag_pairs: Sequence[Tuple[str, str]] = DEFAULT_TOOL_TAG_PAIRS,
    max_pinned_tokens: Optional[int] = 4096,
) -> List[Span]:
    """Detect token spans ``[(tok_start, tok_end), ...]`` containing tool definitions.

    Works on both fast tokenizers (using ``return_offsets_mapping=True`` when text is available)
    and token-ID-only paths (searching tokenized open/close delimiter subsequences).
    """
    ids = [int(t) for t in token_ids]
    n = len(ids)
    if n == 0:
        return []

    spans: List[Span] = []

    # 1. Exact token-subsequence match on open/close delimiter tags
    for open_tag, close_tag in tag_pairs:
        open_ids = tokenizer.encode(open_tag, add_special_tokens=False)
        close_ids = tokenizer.encode(close_tag, add_special_tokens=False)
        if not open_ids or not close_ids:
            continue
        o_len = len(open_ids)
        c_len = len(close_ids)
        i = 0
        while i <= n - o_len:
            if ids[i : i + o_len] == open_ids:
                j = i + o_len
                found_end = None
                while j <= n - c_len:
                    if ids[j : j + c_len] == close_ids:
                        found_end = j + c_len
                        break
                    j += 1
                if found_end is not None:
                    spans.append((i, found_end))
                    i = found_end
                    continue
                else:
                    spans.append((i, n))
                    break
            i += 1

    # 2. Fallback via decode + offset_mapping for merged BPE tokens or untagged JSON tool schemas
    if not spans:
        try:
            text = tokenizer.decode(ids, skip_special_tokens=False)
            char_spans = detect_tool_schema_spans_in_text(text, tag_pairs=tag_pairs)
            if char_spans:
                enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                offsets = enc.get("offset_mapping")
                if offsets and len(offsets) == n:
                    for cs, ce in char_spans:
                        t_s = None
                        t_e = None
                        for idx, (os_i, oe_i) in enumerate(offsets):
                            if oe_i > cs and os_i < ce:
                                if t_s is None:
                                    t_s = idx
                                t_e = idx + 1
                        if t_s is not None and t_e is not None:
                            spans.append((t_s, t_e))
                elif offsets:
                    scale = n / max(len(text), 1)
                    for cs, ce in char_spans:
                        spans.append((int(cs * scale), min(n, int(ce * scale) + 1)))
        except Exception:
            pass

    return normalize_pinned_spans(spans, seq_len=n, max_pinned_tokens=max_pinned_tokens)


def pinned_block_ids_for_spans(spans: Sequence[Span], block_size: int) -> set[int]:
    """Return the set of logical KV block indices that overlap any pinned token span."""
    bs = int(block_size)
    if bs <= 0:
        return set()
    pinned_blocks: set[int] = set()
    for s, e in spans:
        if e <= s:
            continue
        first_blk = int(s) // bs
        last_blk = (int(e) - 1) // bs
        for b in range(first_blk, last_blk + 1):
            pinned_blocks.add(b)
    return pinned_blocks
