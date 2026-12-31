"""SGLang RadixAttention Single-Layer LastKV Prefix-Tree PoC (R09).

In standard SGLang RadixAttention, every cached prefix node stores physical KV-cache indices
across all ``L_full`` global attention layers (e.g., 10 layers on Qwen4 or 32 layers on Llama-3).
When evicting/offloading cold Radix subtrees to CPU/SSD or holding hundreds of concurrent agent
prefixes in HBM, all ``L_full`` layers consume HBM and PCIe bandwidth.

With **LastKV RadixTree**, historical prefix nodes strictly older than the trailing
``chunk_size`` window store ONLY the single donor layer's (``L_donor``) KV indices (plus immutable
sink tokens), cutting Radix-tree prefix HBM footprint and CPU/NVMe offload bytes by ``L_full``×
(e.g., ``10×`` on Qwen4, ``8×`` on Qwen3.5-4B) while keeping full prefix sharing and LRU eviction
semantics intact.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class RadixLastKVNode:
    """Radix tree node storing donor-only KV indices for historical segments."""

    key: Tuple[int, ...] = ()
    parent: Optional["RadixLastKVNode"] = None
    children: Dict[int, "RadixLastKVNode"] = field(default_factory=dict)
    donor_kv_indices: List[int] = field(default_factory=list)
    # Optional consumer-own indices retained ONLY for sink / active trailing tail nodes
    consumer_own_indices: Dict[int, List[int]] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_time: float = field(default_factory=time.monotonic)
    is_pinned_tool_node: bool = False

    def total_kv_slots(self) -> int:
        return len(self.donor_kv_indices) + sum(len(v) for v in self.consumer_own_indices.values())


class RadixLastKVCache:
    """Standalone RadixAttention Prefix Cache with 1-Layer Shared Historical KV Pool.

    Supports:
      - ``insert(token_ids, donor_indices, ...)`` with automatic prefix splitting
      - ``match_prefix(token_ids)`` returning matched donor indices + node handle
      - ``inc_lock_ref`` / ``dec_lock_ref`` preventing eviction of active requests
      - ``evict_lru(num_donor_tokens)`` reclaiming leaf nodes in LRU order
      - ``evict_historical_consumer_kv(chunk_size, sink_tokens)`` freeing ``(L_full - 1)``
        consumer-layer KV slots on every Radix prefix node older than the local window!
    """

    def __init__(
        self,
        num_full_layers: int = 10,
        donor_layer: int = 27,
        chunk_size: int = 2048,
        sink_tokens: int = 256,
        bytes_per_token_per_layer: int = 2048,
    ) -> None:
        self.num_full_layers = int(num_full_layers)
        self.donor_layer = int(donor_layer)
        self.chunk_size = int(chunk_size)
        self.sink_tokens = int(sink_tokens)
        self.bytes_per_token_per_layer = int(bytes_per_token_per_layer)
        self.root = RadixLastKVNode()
        self.root.lock_ref = 1  # root is never evicted
        self._total_donor_tokens = 0
        self._total_consumer_slots = 0

    def _match_len(self, a: Sequence[int], b: Sequence[int]) -> int:
        i = 0
        lim = min(len(a), len(b))
        while i < lim and a[i] == b[i]:
            i += 1
        return i

    def _split_node(self, node: RadixLastKVNode, split_pos: int) -> RadixLastKVNode:
        assert node.parent is not None
        parent = node.parent
        mid = RadixLastKVNode(
            key=node.key[:split_pos],
            parent=parent,
            donor_kv_indices=node.donor_kv_indices[:split_pos],
            consumer_own_indices={l: v[:split_pos] for l, v in node.consumer_own_indices.items()},
            lock_ref=node.lock_ref,
            last_access_time=node.last_access_time,
            is_pinned_tool_node=node.is_pinned_tool_node,
        )
        rem_key = node.key[split_pos:]
        node.key = rem_key
        node.donor_kv_indices = node.donor_kv_indices[split_pos:]
        node.consumer_own_indices = {l: v[split_pos:] for l, v in node.consumer_own_indices.items()}
        node.parent = mid
        mid.children[rem_key[0]] = node
        parent.children[mid.key[0]] = mid
        return mid

    def match_prefix(self, token_ids: Sequence[int]) -> Tuple[List[int], RadixLastKVNode]:
        """Longest prefix match returning shared 1-layer donor KV indices and terminal node."""
        node = self.root
        matched: List[int] = []
        pos = 0
        n = len(token_ids)
        now = time.monotonic()
        while pos < n:
            tok = token_ids[pos]
            child = node.children.get(tok)
            if child is None:
                break
            mlen = self._match_len(child.key, token_ids[pos:])
            if mlen == 0:
                break
            if mlen < len(child.key):
                child = self._split_node(child, mlen)
            child.last_access_time = now
            matched.extend(child.donor_kv_indices)
            pos += mlen
            node = child
        return matched, node

    def insert(
        self,
        token_ids: Sequence[int],
        donor_indices: Sequence[int],
        *,
        pin_tool_spans: Sequence[Tuple[int, int]] = (),
    ) -> RadixLastKVNode:
        """Insert a token trajectory into the Radix tree using 1-layer donor storage for history."""
        assert len(token_ids) == len(donor_indices)
        node = self.root
        pos = 0
        n = len(token_ids)
        now = time.monotonic()

        while pos < n:
            tok = token_ids[pos]
            child = node.children.get(tok)
            if child is None:
                break
            mlen = self._match_len(child.key, token_ids[pos:])
            if mlen < len(child.key):
                child = self._split_node(child, mlen)
            child.last_access_time = now
            pos += mlen
            node = child

        if pos < n:
            rem_key = tuple(int(x) for x in token_ids[pos:])
            rem_don = [int(x) for x in donor_indices[pos:]]
            # Determine if any part of this segment belongs to sink, pinned tool span, or local tail
            keep_own = pos < self.sink_tokens or (n - pos) <= self.chunk_size
            for s, e in pin_tool_spans:
                if max(pos, s) < min(n, e):
                    keep_own = True
            cons_own: Dict[int, List[int]] = {}
            if keep_own:
                # Retain bounded consumer own slots only on sink/tail/pinned nodes
                keep_len = min(len(rem_don), self.chunk_size)
                for l in range(self.num_full_layers - 1):
                    cons_own[l] = rem_don[-keep_len:]
            leaf = RadixLastKVNode(
                key=rem_key,
                parent=node,
                donor_kv_indices=rem_don,
                consumer_own_indices=cons_own,
                last_access_time=now,
                is_pinned_tool_node=any(max(pos, s) < min(n, e) for s, e in pin_tool_spans),
            )
            node.children[rem_key[0]] = leaf
            self._total_donor_tokens += len(rem_don)
            self._total_consumer_slots += sum(len(v) for v in cons_own.values())
            node = leaf

        # Evict consumer-own slots from strictly internal historical ancestors (> sink_tokens)
        self._compact_ancestors(node)
        return node

    def _compact_ancestors(self, leaf: RadixLastKVNode) -> None:
        """Drop consumer-own KV on ancestor nodes deeper than sink once they leave the active tail."""
        depth_from_leaf = len(leaf.key)
        cur = leaf.parent
        while cur is not None and cur is not self.root:
            # Compute start offset from root
            start_off = 0
            p = cur.parent
            while p is not None and p is not self.root:
                start_off += len(p.key)
                p = p.parent
            if depth_from_leaf >= self.chunk_size and start_off >= self.sink_tokens and not cur.is_pinned_tool_node:
                if cur.consumer_own_indices:
                    freed = sum(len(v) for v in cur.consumer_own_indices.values())
                    cur.consumer_own_indices.clear()
                    self._total_consumer_slots -= freed
            depth_from_leaf += len(cur.key)
            cur = cur.parent

    def inc_lock_ref(self, node: RadixLastKVNode) -> None:
        cur: Optional[RadixLastKVNode] = node
        while cur is not None and cur is not self.root:
            cur.lock_ref += 1
            cur = cur.parent

    def dec_lock_ref(self, node: RadixLastKVNode) -> None:
        cur: Optional[RadixLastKVNode] = node
        while cur is not None and cur is not self.root:
            cur.lock_ref = max(0, cur.lock_ref - 1)
            cur = cur.parent

    def evict_lru(self, target_donor_tokens: int) -> int:
        """Evict unlocked LRU leaf nodes until at least ``target_donor_tokens`` are freed."""
        freed = 0
        while freed < target_donor_tokens:
            leaves: List[RadixLastKVNode] = []

            def _collect(n: RadixLastKVNode) -> None:
                if not n.children and n is not self.root and n.lock_ref == 0:
                    leaves.append(n)
                for ch in n.children.values():
                    _collect(ch)

            _collect(self.root)
            if not leaves:
                break
            victim = min(leaves, key=lambda x: x.last_access_time)
            assert victim.parent is not None
            del victim.parent.children[victim.key[0]]
            d_cnt = len(victim.donor_kv_indices)
            c_cnt = sum(len(v) for v in victim.consumer_own_indices.values())
            self._total_donor_tokens -= d_cnt
            self._total_consumer_slots -= c_cnt
            freed += d_cnt
        return freed

    def memory_report(self) -> Dict[str, float]:
        """Compare exact Radix-tree HBM / CPU-offload bytes vs Full-KV RadixAttention."""
        full_bytes = self._total_donor_tokens * self.num_full_layers * self.bytes_per_token_per_layer
        lkv_bytes = (self._total_donor_tokens + self._total_consumer_slots) * self.bytes_per_token_per_layer
        return {
            "cached_unique_tokens": float(self._total_donor_tokens),
            "fullkv_radix_mib": round(full_bytes / (1024**2), 3),
            "lastkv_radix_mib": round(lkv_bytes / (1024**2), 3),
            "compression_x": round(full_bytes / max(lkv_bytes, 1), 2),
        }
