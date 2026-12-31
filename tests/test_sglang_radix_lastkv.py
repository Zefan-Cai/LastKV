"""Unit tests for SGLang RadixAttention 1-Layer Shared Historical KV Pool PoC (R09)."""

from __future__ import annotations

from lastkv.integrations.sglang.radix_lastkv_cache import RadixLastKVCache


def test_sglang_radix_lastkv_prefix_sharing_eviction_and_compression() -> None:
    tree = RadixLastKVCache(
        num_full_layers=10,
        donor_layer=27,
        chunk_size=64,
        sink_tokens=16,
        bytes_per_token_per_layer=2048,
    )
    # Insert 16 distinct 1024-token trajectories sharing a 512-token system+repo prefix
    shared = list(range(100, 612))
    nodes = []
    next_slot = 1
    for r in range(16):
        suffix = [10000 + r * 1000 + j for j in range(512)]
        toks = shared + suffix
        # Match existing shared prefix first
        matched, _ = tree.match_prefix(toks)
        if r == 0:
            assert len(matched) == 0
        else:
            assert len(matched) == 512
        slots = list(range(next_slot, next_slot + len(toks)))
        next_slot += len(toks)
        node = tree.insert(toks, slots)
        nodes.append(node)

    rep = tree.memory_report()
    # 512 shared + 16 * 512 unique = 8704 unique tokens; consumer slots only on tails -> >4x compression even at 1K!
    assert rep["cached_unique_tokens"] == 512 + 16 * 512
    assert rep["compression_x"] >= 4.0, rep

    # Lock half the requests, evict unlocked LRU leaves, verify locked prefixes survive
    for n in nodes[:8]:
        tree.inc_lock_ref(n)
    freed = tree.evict_lru(target_donor_tokens=4096)
    assert freed == 8 * 512
    matched_after, _ = tree.match_prefix(shared)
    assert len(matched_after) == 512

    # Unlock remaining and evict completely to zero leaks
    for n in nodes[:8]:
        tree.dec_lock_ref(n)
    freed2 = tree.evict_lru(target_donor_tokens=100000)
    assert freed2 == 512 + 8 * 512
    assert tree.memory_report()["cached_unique_tokens"] == 0.0
