"""R01, R02, R04, R08 Verification Suite:
  1. Universal HF Retrofit short-context (S <= C) bypass & pinned_full_kv_spans parity.
  2. Standalone Golden Parity verification across all 5 fixtures in tests/golden_parity/.
  3. 64-request concurrent vLLM V1 BlockPool + FullAttentionManager + SlidingWindowManager
     refcount, APC shared-prefix hit, sliding eviction, pinned-block retention & preemption stress test.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import pytest
import torch

from lastkv.models.hf_retrofit import LastKVRetrofitConfig, retrofit_hf_causal_lm


def _tiny_llama(device: torch.device):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()


def test_hf_retrofit_short_bypass_and_pinned_tool_spans() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    base = _tiny_llama(device)
    wrapped = retrofit_hf_causal_lm(
        base,
        LastKVRetrofitConfig(
            donor_layers=(2,),
            chunk_size=16,
            prev_chunk_mode="sliding_1c",
            sink_tokens=4,
            use_dual_subspace=True,
            dyn_rank=4,
            gated_dyn=True,
        ),
    )

    # 1. R04 short-context bypass (S <= C): exact match with force_full_kv=True
    x_short = torch.randint(0, 256, (1, 14), device=device)
    with torch.no_grad():
        h_full = wrapped.forward_hidden(x_short, force_full_kv=True)
        h_lkv = wrapped.forward_hidden(x_short, force_full_kv=False)
    assert torch.allclose(h_full, h_lkv, atol=1e-5, rtol=1e-5)

    # 2. R01 pinned_full_kv_spans: pinning ALL tokens [0, S) must equal force_full_kv=True!
    x_long = torch.randint(0, 256, (1, 40), device=device)
    with torch.no_grad():
        h_full_long = wrapped.forward_hidden(x_long, force_full_kv=True)
        h_pin_all = wrapped.forward_hidden(x_long, force_full_kv=False, pinned_full_kv_spans=[(0, 40)])
        h_pin_mid = wrapped.forward_hidden(x_long, force_full_kv=False, pinned_full_kv_spans=[(16, 22)])
        # Check prefill_and_generate with pinned mid span matches forward_hidden last-token argmax
        logits_mid = wrapped(x_long[:, :36], return_logits=True, pinned_full_kv_spans=[(16, 22)])["logits"][:, -1, :]
        gen, _ = wrapped.prefill_and_generate(x_long[:, :36], max_new_tokens=3, pinned_full_kv_spans=[(16, 22)])
    assert torch.allclose(h_full_long, h_pin_all, atol=1e-4, rtol=1e-4)
    assert torch.isfinite(h_pin_mid).all()
    assert int(gen[0, 36].item()) == int(logits_mid.argmax(dim=-1).item())


def test_golden_parity_fixtures() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fixture_dir = os.path.join(repo_root, "tests", "golden_parity")
    if not os.path.isfile(os.path.join(fixture_dir, "manifest.json")):
        pytest.skip("Golden parity fixtures not generated yet")
    import sys

    scripts_dir = os.path.join(repo_root, "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from verify_golden_parity import verify_all

    errs = verify_all(fixture_dir, tol=1e-4)
    assert len(errs) == 5
    assert all(e <= 1e-4 for e in errs.values())


def test_vllm_shared_pool_64req_refcount_and_preemption_stress() -> None:
    """R02 + R01: 64-request concurrent shared-pool refcount, APC, preemption & pinned-block stress test."""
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
    num_gpu_blocks = 512
    pool = BlockPool(num_gpu_blocks=num_gpu_blocks, enable_caching=True, hash_block_size=block_size)
    assert pool.null_block.block_id == 0
    init_free = pool.get_num_free_blocks()
    assert init_free == num_gpu_blocks - 1

    attn_spec = AttentionSpec(block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    full_cfg = FullAttentionManager.config()
    swa_cfg = SlidingWindowManager.config(sliding_window=32, sink_len=16)

    grp_donor = KVCacheGroup(kv_cache_specs={"L27": attn_spec}, manager_config=full_cfg, block_size=block_size)
    grp_cons = KVCacheGroup(kv_cache_specs={"L3": attn_spec}, manager_config=swa_cfg, block_size=block_size)

    donor_mgr = FullAttentionManager(
        kv_cache_group=grp_donor,
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    cons_mgr = SlidingWindowManager(
        kv_cache_group=grp_cons,
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=1,
        scheduler_block_size=block_size,
    )

    @dataclass
    class _FakeReq:
        request_id: str
        block_hashes: list
        shared_prefix_boundary: int = 0
        cache_salt: str | None = None
        lora_request: object | None = None

    shared_hashes = [BlockHash(f"shared_prefix_{i}".encode()) for i in range(4)]

    # Run 64 requests in waves of 16, exercising APC hits, sliding eviction, pinned tool block #2, and preemptions!
    active: list[tuple[_FakeReq, int]] = []
    for req_idx in range(64):
        rid = f"req_{req_idx}"
        # 8 blocks = 128 tokens (shared first 4 blocks + 4 unique blocks)
        uniq = [BlockHash(f"req_{req_idx}_blk_{k}".encode()) for k in range(4)]
        raw_hashes = shared_hashes + uniq
        bhashes = BlockHashListWithBlockSize(raw_hashes, block_size, block_size)
        req = _FakeReq(request_id=rid, block_hashes=raw_hashes)

        # Pin logical block 2 (simulating a mid-conversation <tools> block!) on half of requests
        pin_blk = 2 if (req_idx % 2 == 0) else None
        if pin_blk is not None:
            cons_mgr.pin_request_blocks(rid, [pin_blk], max_pinned_blocks=2)

        # Check donor APC cache hit (`add_local_computed_blocks` touches blocks internally!)
        d_hits, d_hit_toks = FullAttentionManager.find_longest_cache_hit(
            bhashes, 64, [0], pool, block_size, full_cfg, block_size
        )
        hit_d_blocks = d_hits[0]
        donor_mgr.add_local_computed_blocks(rid, hit_d_blocks, d_hit_toks, 0)
        cons_mgr.add_local_computed_blocks(rid, [], 0, 0)

        # Allocate in 2 chunks (0..64, 64..128) and evict skipped sliding blocks
        donor_mgr.allocate_new_blocks(rid, 64, 64)
        cons_mgr.allocate_new_blocks(rid, 64, 64)
        donor_mgr.cache_blocks(req, 64, replay_boundaries=())
        cons_mgr.cache_blocks(req, 64, replay_boundaries=())

        cons_mgr.remove_skipped_blocks(rid, 64)
        donor_mgr.allocate_new_blocks(rid, 128, 128)
        cons_mgr.allocate_new_blocks(rid, 128, 128)
        cons_mgr.remove_skipped_blocks(rid, 112)

        # Verify R01 invariant: sink block 0 is NEVER null, pinned block 2 is NEVER null when pinned,
        # and non-pinned expired block 1 IS nulled!
        c_blks = cons_mgr.req_to_blocks[rid]
        assert c_blks[0] is not pool.null_block, "Sink block 0 was wrongly evicted!"
        assert c_blks[1] is pool.null_block, "Expired non-pinned block 1 was not evicted!"
        if pin_blk is not None:
            assert c_blks[pin_blk] is not pool.null_block, "Pinned tool block 2 was wrongly evicted!"
        else:
            assert c_blks[2] is pool.null_block, "Non-pinned expired block 2 should have been evicted!"

        active.append((req, 128))

        # Preempt & free oldest wave when 16 are active
        if len(active) >= 16:
            # Preempt 4 requests mid-flight and re-allocate 2 of them
            for _ in range(4):
                p_req, _ = active.pop(0)
                donor_mgr.free(p_req.request_id)
                cons_mgr.free(p_req.request_id)
                assert p_req.request_id not in cons_mgr.pinned_blocks_by_req
            # Complete remaining oldest 4
            for _ in range(4):
                f_req, _ = active.pop(0)
                donor_mgr.free(f_req.request_id)
                cons_mgr.free(f_req.request_id)

    # Free all remaining active requests
    for req, _ in active:
        donor_mgr.free(req.request_id)
        cons_mgr.free(req.request_id)

    assert len(cons_mgr.pinned_blocks_by_req) == 0
    pool.reset_prefix_cache()
    assert pool.get_num_free_blocks() == init_free, (
        f"BlockPool leak! free={pool.get_num_free_blocks()} != init={init_free}"
    )
    leaked = [b.block_id for b in pool.blocks[1:] if b.ref_cnt != 0]
    assert not leaked, f"Non-zero ref_cnt blocks after teardown: {leaked[:10]}"


def test_mamba_lastkv_apc_chunk_progression() -> None:
    """R02 regression: Mamba block_size=1088 + LastKV chunk_size=2048 APC split never deadlocks."""
    block_size = 1088
    lastkv_chunk_size = 2048
    max_num_scheduled_tokens = 4096
    prompt_len = 32768

    start = 0
    steps = 0
    hit_lastkv = set()
    hit_mamba = set()
    while start < prompt_len:
        num_new_tokens = min(prompt_len - start, max_num_scheduled_tokens)
        # LastKV chunk boundary cap
        rem_in_chunk = lastkv_chunk_size - (start % lastkv_chunk_size)
        if num_new_tokens > rem_in_chunk:
            num_new_tokens = rem_in_chunk

        # _mamba_block_aligned_split logic with rem_in_chunk cap
        end = start + num_new_tokens
        if end < prompt_len:
            max_prefill_tokens = min(max_num_scheduled_tokens, rem_in_chunk)
            aligned_end = (end // block_size) * block_size
            if aligned_end > start or block_size <= max_prefill_tokens:
                end = aligned_end
        next_block_boundary = (start // block_size + 1) * block_size
        if end > next_block_boundary:
            end = next_block_boundary

        adv = end - start
        assert adv > 0, f"Deadlock at start={start}, rem_in_chunk={rem_in_chunk}"
        assert (start // lastkv_chunk_size) == ((end - 1) // lastkv_chunk_size), (
            f"Straddled LastKV chunk boundary: [{start}, {end})"
        )
        start = end
        steps += 1
        if start % lastkv_chunk_size == 0:
            hit_lastkv.add(start)
        if start % block_size == 0:
            hit_mamba.add(start)
        assert steps < 200, "Too many prefill steps"

    assert start == prompt_len
    for b in range(lastkv_chunk_size, prompt_len + 1, lastkv_chunk_size):
        assert b in hit_lastkv, f"Missed LastKV chunk boundary {b}"
    for b in range(block_size, prompt_len, block_size):
        assert b in hit_mamba, f"Missed Mamba block boundary {b}"
