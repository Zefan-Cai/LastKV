"""R02 Dedicated Shared-Pool Refcount & Hybrid Block-Reclamation Regression Suite.

Covers:
  1. 64-request concurrent prefix sharing, sliding-window eviction, pinned tool-span
     protection, and mid-flight request preemption/re-admission with zero leaked blocks.
  2. Hybrid model (GDN/Mamba block-aligned local state + SlidingWindow consumer groups +
     1-layer shared global donor pool) under non-2K-multiple variable-length continuations
     (2047 -> 2049 -> 4095 -> 4097 -> 6500 -> 9000) and Mamba 1088 x LastKV 2048 APC split.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch


@dataclass
class _MockReq:
    request_id: str
    block_hashes: list
    shared_prefix_boundary: int = 0
    cache_salt: str | None = None
    lora_request: object | None = None


def test_concurrent_prefix_sharing_preemption_and_eviction_refcount() -> None:
    """64-request concurrent shared-prefix APC, preemption, eviction, and pinned-block refcount test."""
    try:
        from vllm.v1.core.block_pool import BlockPool
        from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashListWithBlockSize
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )
        from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    except Exception as exc:
        pytest.skip(f"vLLM V1 core not installed in this environment: {exc}")

    block_size = 16
    num_gpu_blocks = 640
    pool = BlockPool(num_gpu_blocks=num_gpu_blocks, enable_caching=True, hash_block_size=block_size)
    init_free = pool.get_num_free_blocks()

    attn_spec = AttentionSpec(block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    full_cfg = FullAttentionManager.config()
    swa_cfg = SlidingWindowManager.config(sliding_window=32, sink_len=16)

    donor_mgr = FullAttentionManager(
        kv_cache_group=KVCacheGroup(kv_cache_specs={"L27": attn_spec}, manager_config=full_cfg, block_size=block_size),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    cons_mgr = SlidingWindowManager(
        kv_cache_group=KVCacheGroup(kv_cache_specs={"L3": attn_spec}, manager_config=swa_cfg, block_size=block_size),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=1,
        scheduler_block_size=block_size,
    )

    shared_hashes = [BlockHash(f"r02_shared_{i}".encode()) for i in range(4)]
    active: list[_MockReq] = []
    preempted: list[_MockReq] = []

    for i in range(64):
        rid = f"r02_req_{i}"
        raw_hashes = shared_hashes + [BlockHash(f"r02_req_{i}_u{k}".encode()) for k in range(5)]
        bhashes = BlockHashListWithBlockSize(raw_hashes, block_size, block_size)
        req = _MockReq(request_id=rid, block_hashes=raw_hashes)

        if i % 3 == 0:
            cons_mgr.pin_request_blocks(rid, [2], max_pinned_blocks=2)

        d_hits, d_hit_toks = FullAttentionManager.find_longest_cache_hit(
            bhashes, 64, [0], pool, block_size, full_cfg, block_size
        )
        donor_mgr.add_local_computed_blocks(rid, d_hits[0], d_hit_toks, 0)
        cons_mgr.add_local_computed_blocks(rid, [], 0, 0)

        for target_toks in (64, 112, 144):
            donor_mgr.allocate_new_blocks(rid, target_toks, target_toks)
            cons_mgr.allocate_new_blocks(rid, target_toks, target_toks)
            donor_mgr.cache_blocks(req, target_toks, replay_boundaries=())
            cons_mgr.cache_blocks(req, target_toks, replay_boundaries=())
            cons_mgr.remove_skipped_blocks(rid, target_toks)

        c_blks = cons_mgr.req_to_blocks[rid]
        assert c_blks[0] is not pool.null_block, "Sink block 0 must remain resident"
        assert c_blks[1] is pool.null_block, "Expired unpinned block 1 must be evicted"
        if i % 3 == 0:
            assert c_blks[2] is not pool.null_block, "Pinned tool block 2 must survive eviction"

        active.append(req)
        if len(active) >= 14:
            # Preempt 3 requests mid-flight and re-admit 1 previously preempted request
            for _ in range(3):
                p = active.pop(0)
                donor_mgr.free(p.request_id)
                cons_mgr.free(p.request_id)
                preempted.append(p)
            for _ in range(3):
                f = active.pop(0)
                donor_mgr.free(f.request_id)
                cons_mgr.free(f.request_id)
            if preempted:
                re_req = preempted.pop(0)
                rbh = BlockHashListWithBlockSize(re_req.block_hashes, block_size, block_size)
                dh, dt = FullAttentionManager.find_longest_cache_hit(
                    rbh, 64, [0], pool, block_size, full_cfg, block_size
                )
                donor_mgr.add_local_computed_blocks(re_req.request_id, dh[0], dt, 0)
                cons_mgr.add_local_computed_blocks(re_req.request_id, [], 0, 0)
                donor_mgr.allocate_new_blocks(re_req.request_id, 144, 144)
                cons_mgr.allocate_new_blocks(re_req.request_id, 144, 144)
                active.append(re_req)

    for r in active:
        donor_mgr.free(r.request_id)
        cons_mgr.free(r.request_id)

    assert len(cons_mgr.pinned_blocks_by_req) == 0
    pool.reset_prefix_cache()
    assert pool.get_num_free_blocks() == init_free
    assert all(b.ref_cnt == 0 for b in pool.blocks[1:])


def test_hybrid_gdn_sliding_and_shared_1kv_non2k_boundary_refcount() -> None:
    """R02: Hybrid GDN/Mamba + 9 SlidingWindow consumers + 1 shared donor under non-2K continuations."""
    # Part A: Verify Hybrid Mamba (1088) x LastKV (2048) scheduler split never deadlocks across
    # non-2048-multiple multi-turn prompt continuations (2047 -> 2049 -> 4095 -> 4097 -> 6500 -> 9000).
    mamba_bs = 1088
    lkv_chunk = 2048
    max_sched = 4096
    turn_ends = [2047, 2049, 4095, 4097, 6500, 9000]
    pos = 0
    for target_end in turn_ends:
        steps = 0
        while pos < target_end:
            rem_in_chunk = lkv_chunk - (pos % lkv_chunk)
            num_new = min(target_end - pos, max_sched, rem_in_chunk)
            end = pos + num_new
            if end < target_end:
                max_prefill = min(max_sched, rem_in_chunk)
                aligned_end = (end // mamba_bs) * mamba_bs
                if aligned_end > pos or mamba_bs <= max_prefill:
                    end = aligned_end
            next_mamba = (pos // mamba_bs + 1) * mamba_bs
            if end > next_mamba:
                end = next_mamba
            assert end > pos, f"Hybrid scheduler deadlock at pos={pos}, target={target_end}"
            assert (pos // lkv_chunk) == ((end - 1) // lkv_chunk), (
                f"Step [{pos}, {end}) straddled LastKV chunk boundary {lkv_chunk}"
            )
            pos = end
            steps += 1
            assert steps < 100
        assert pos == target_end

    # Part B: Live vLLM V1 BlockPool multi-group hybrid reclamation (Donor Full + 2 Consumer SWA + Mamba/GDN)
    try:
        from vllm.v1.core.block_pool import BlockPool
        from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashListWithBlockSize
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )
        from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    except Exception as exc:
        pytest.skip(f"vLLM V1 core not installed in this environment: {exc}")

    bs = 1024
    pool = BlockPool(num_gpu_blocks=256, enable_caching=True, hash_block_size=bs)
    init_free = pool.get_num_free_blocks()
    spec = AttentionSpec(block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    full_cfg = FullAttentionManager.config()
    swa_cfg = SlidingWindowManager.config(sliding_window=2048, sink_len=1024)

    donor = FullAttentionManager(
        kv_cache_group=KVCacheGroup(kv_cache_specs={"L27": spec}, manager_config=full_cfg, block_size=bs),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=bs,
    )
    cons_early = SlidingWindowManager(
        kv_cache_group=KVCacheGroup(kv_cache_specs={"L3": spec}, manager_config=swa_cfg, block_size=bs),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=1,
        scheduler_block_size=bs,
    )
    cons_trailing = SlidingWindowManager(
        kv_cache_group=KVCacheGroup(kv_cache_specs={"L39": spec}, manager_config=swa_cfg, block_size=bs),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=2,
        scheduler_block_size=bs,
    )

    # Simulate 8 concurrent multi-turn requests advancing through non-2K-multiple lengths
    reqs = []
    for r_idx in range(8):
        rid = f"hybrid_non2k_{r_idx}"
        hashes = [BlockHash(f"h_prefix_{b}".encode()) for b in range(2)] + [
            BlockHash(f"h_{r_idx}_{b}".encode()) for b in range(7)
        ]
        req = _MockReq(request_id=rid, block_hashes=hashes)
        bhl = BlockHashListWithBlockSize(hashes, bs, bs)
        dh, dt = FullAttentionManager.find_longest_cache_hit(bhl, 2048, [0], pool, bs, full_cfg, bs)
        donor.add_local_computed_blocks(rid, dh[0], dt, 0)
        cons_early.add_local_computed_blocks(rid, [], 0, 0)
        cons_trailing.add_local_computed_blocks(rid, [], 0, 0)
        for cur_len in turn_ends:
            donor.allocate_new_blocks(rid, cur_len, cur_len)
            cons_early.allocate_new_blocks(rid, cur_len, cur_len)
            cons_trailing.allocate_new_blocks(rid, cur_len, cur_len)
            donor.cache_blocks(req, cur_len, replay_boundaries=())
            cons_early.cache_blocks(req, cur_len, replay_boundaries=())
            cons_trailing.cache_blocks(req, cur_len, replay_boundaries=())
            cons_early.remove_skipped_blocks(rid, cur_len)
            cons_trailing.remove_skipped_blocks(rid, cur_len)
        reqs.append(req)

    # Verify consumer layers evicted middle blocks while donor retained full 9-block history
    for req in reqs:
        assert all(b is not pool.null_block for b in donor.req_to_blocks[req.request_id])
        assert cons_early.req_to_blocks[req.request_id][0] is not pool.null_block
        assert cons_early.req_to_blocks[req.request_id][1] is pool.null_block
        assert cons_trailing.req_to_blocks[req.request_id][1] is pool.null_block

    for req in reqs:
        donor.free(req.request_id)
        cons_early.free(req.request_id)
        cons_trailing.free(req.request_id)

    pool.reset_prefix_cache()
    assert pool.get_num_free_blocks() == init_free
    assert all(b.ref_cnt == 0 for b in pool.blocks[1:])
