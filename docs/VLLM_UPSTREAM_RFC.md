# Upstream RFC: Native LastKV (`L -> 1` Global KV Sharing) Support in vLLM V1 (No `--trust-remote-code`)

## Summary
This RFC outlines the minimal, decoupled changes needed to support **LastKV** natively in upstream `vllm` V1 without requiring `--trust-remote-code` or out-of-tree monkey-patching, while preserving 100% compatibility with standard Full-KV models, Prefix Caching (APC), Piecewise/Full CUDA Graphs, and Hybrid Linear/GDN architectures.

## Architectural Decomposition (4 Minimal Touchpoints)

1. **`vllm/v1/kv_cache_interface.py` & `single_type_kv_cache_manager.py`** (~60 LoC):
   - Consumer global-attention layers register as `SlidingWindowSpec(sliding_window=chunk_size, sink_len=sink_tokens)` while the single terminal donor layer registers as `FullAttentionSpec`.
   - Optional `pinned_blocks_by_req: dict[str, set[int]]` on `SlidingWindowManager` keeps explicitly pinned logical blocks (e.g., mid-conversation `<tools>` schema blocks) immune to sliding eviction and frees them cleanly on `free()` / preemption (verified under 64-request concurrent stress in `tests/test_vllm_smoke_and_refcount.py`).
2. **`vllm/v1/core/sched/scheduler.py`** (~15 LoC):
   - Enforce `num_new_tokens <= rem_in_chunk = lastkv_chunk_size - (num_computed_tokens % lastkv_chunk_size)` so prefill never straddles a `lastkv_chunk_size` boundary.
   - Inside `_mamba_block_aligned_split`, bound `max_prefill_tokens = min(max_prefill_tokens, rem_in_chunk)` so hybrid Mamba/GDN `block_size` (e.g., `1088`) and `lastkv_chunk_size` (`2048`) strictly advance at every step with zero APC deadlocks.
3. **`vllm/attention/ops/lastkv_lse_merge.py`** (~150 LoC, imported from `lastkv.ops`):
   - Short-context fast path: bypass adapter projections and LSE merge whenever `max_seq_len <= lastkv_chunk_size`.
   - Fused single-launch decode pre/post Triton kernels for eager mode, keeping cuBLAS inside CUDA-Graph capture.
4. **Model Loader Registry (`vllm/model_executor/models/`)**:
   - Read standard `lastkv_donor_layers`, `lastkv_chunk_size`, `lastkv_sink_tokens`, `lastkv_alphas_path` keys from `config.json` automatically without `--trust-remote-code`.

## Companion SGLang RadixAttention PoC
See [`lastkv/integrations/sglang/radix_lastkv_cache.py`](../lastkv/integrations/sglang/radix_lastkv_cache.py) and [`tests/test_sglang_radix_lastkv.py`](../tests/test_sglang_radix_lastkv.py) for a working SGLang Radix-tree single-layer historical KV pool demonstrating `>4×–10×` prefix-tree HBM and CPU/SSD offload savings with full LRU lock-ref safety.

## Verification Gate
```bash
pytest -q tests/test_vllm_smoke_and_refcount.py tests/test_sglang_radix_lastkv.py
python -m lastkv.integrations.vllm.smoke --model ZefanCai/LastKV-Qwen4-Preview
```
