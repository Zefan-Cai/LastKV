# Upstream RFC: Native LastKV (`L -> 1` Global KV Sharing) & `TP > 1` Support in vLLM 0.36+ (No `--trust-remote-code`)

## Summary
This RFC specifies the minimal, decoupled changes needed to support **LastKV** natively in upstream **vLLM 0.36+** (including **multi-GPU Tensor Parallelism `TP > 1`**) without requiring `--trust-remote-code` or out-of-tree monkey-patching, while preserving 100% compatibility with standard Full-KV models, Prefix Caching (APC), FP8 KV caches, runtime PEFT LoRA adapters, CUDA Graphs, and Hybrid Linear/GDN architectures.

---

## 1. Multi-GPU Tensor Parallelism (`TP > 1`) & Cross-Rank Shared Donor KV

Models using cross-head dual-subspace donor projections (`lastkv_use_cross_head_dual_donor=True`, e.g. `LastKV-Qwen4-Preview` with `total_num_kv_heads = 2`) linearly mix both donor KV heads when projecting consumer queries/values. Sharding KV heads across TP ranks would force an all-gather of donor KV pages on every step or break `num_kv_heads == total_num_kv_heads`.

### Chosen Design: Replicated QSA Attention + TP-Sharded MoE
Under `TP > 1` for LastKV checkpoints (`lastkv_chunk_size > 0`):
1. **Attention Replication (`disable_tp=True`)**: Build `QKVParallelLinear`, `RowParallelLinear` (`o_proj`), and fused `Qwen4ExpQSAQKVIndexerLinear` with `disable_tp=True`, sizing `num_heads = total_num_attention_heads` and `num_kv_heads = total_num_kv_heads` on every rank.
2. **Zero Extra TP Communication**: Because attention outputs are already full-width on every rank, **no attention TP `all_reduce`** is required, while all `20+B` MoE expert weights remain TP-sharded across GPUs.
3. **Zero Kernel Fork**: Every TP rank runs the exact same `TP=1`-geometry LastKV Triton paged-attention kernels locally over the replicated single-layer donor KV cache (`2 KiB/tok` BF16 / `1 KiB/tok` FP8).

---

## 2. vLLM `0.36.0` Compatibility & Unified `lastkv-patch-vllm`

vLLM `0.36.0` introduced three breaking internal changes relative to `0.35.x`:
- Removed `get_replayssm_block_copy_tensors` from `replayssm_utils`;
- Retained `HiSparseDeviceManager` / `HiSparseHostManager` and `ComponentSpec` / `MultiComponentSpec` in `v1/kv_cache_interface.py` and `single_type_kv_cache_manager.py`;
- Changed QSA indexer output to compressed block IDs `[rows, block_topk]`, resolved via the portable Triton expander [`qsa_lastkv_expand.py`](../contrib/vllm-0.36.0-qwen4-tp2/overlay/vllm/models/qwen4_exp/nvidia/ops/qsa_lastkv_expand.py).

`lastkv-patch-vllm --apply` (`--target auto`, default) now auto-detects `vllm-0.35` vs. `vllm-0.36` and installs the matching `TP > 1`-capable overlay with identical byte-for-byte `--revert` backups (see [`contrib/vllm-0.36.0-qwen4-tp2/README.md`](../contrib/vllm-0.36.0-qwen4-tp2/README.md) and [`TEST_REPORT.md`](../contrib/vllm-0.36.0-qwen4-tp2/TEST_REPORT.md)).

---

## 3. Minimal Upstream Touchpoints (4 Decoupled Components)

1. **`vllm/v1/kv_cache_interface.py` & `single_type_kv_cache_manager.py`** (~70 LoC):
   - Consumer global-attention layers register `SlidingWindowSpec(sliding_window=chunk_size, sink_len=sink_tokens)` while the single donor layer (`L27`) registers `FullAttentionSpec`.
   - Optional `pinned_blocks_by_req` (`LASTKV_PIN_TOOL_SPANS=1`) pins mid-conversation `<tools>` logical blocks against sliding eviction and releases them cleanly on `free()` / preemption (64-request concurrent refcount stress in `tests/test_vllm_smoke_and_refcount.py`).
2. **`vllm/v1/core/sched/scheduler.py`** (~20 LoC):
   - Enforce `num_new_tokens <= rem_in_chunk = lastkv_chunk_size - (num_computed_tokens % lastkv_chunk_size)`.
   - Inside `_mamba_block_aligned_split`, bound `max_prefill_tokens = min(max_prefill_tokens, rem_in_chunk)` so hybrid Mamba/GDN `block_size` (`1088`) and `lastkv_chunk_size` (`2048`) strictly progress under APC without deadlock.
3. **`vllm/attention/ops/lastkv_lse_merge.py` + `qsa_lastkv.py`** (imported from `lastkv.ops`):
   - Short-context fast path (`max_seq_len <= lastkv_chunk_size`) skips donor reads (with CUDA-Graph capture guard).
   - Fused single-launch eager decode kernels + vLLM 0.36 compressed-block-ID expander (`build_lastkv_token_indices`).
4. **Model Loader Registry (`vllm/model_executor/models/`)**:
   - Read standard `lastkv_donor_layers`, `lastkv_chunk_size`, `lastkv_sink_tokens`, `lastkv_alphas_path` keys from `config.json` natively without `--trust-remote-code`.

---

## 4. Verified Multi-GPU `TP = 2` & SGLang RadixAttention Results

- **vLLM `0.36.0` (`TP=2`, FP8 KV, `1M` max context, prefix caching on)** ([`contrib/vllm-0.36.0-qwen4-tp2/TEST_REPORT.md`](../contrib/vllm-0.36.0-qwen4-tp2/TEST_REPORT.md)):
  - **KV Pool Expansion**: **`47,813,273` tokens** (`45.60×` 1M-context concurrency) vs. `14,772,585` tokens (`14.09×`) Full-KV (**`3.24×`**); `42.15M` tokens (`40.20×`) with 2 runtime PEFT LoRA adapters loaded (`12/12` sanity).
  - **32-Way Concurrent 128K Needles (`4.08M` total prompt tokens)**: **`32 / 32` hits** at `30,816 tok/s` aggregate prefill throughput; single `203K`-token needle hit across ~100 chunk boundaries in `15.8 s`.
- **Live `2× H100` `TP=2` Smoke Gate ([`r09_vllm_tp2_smoke_h100.json`](../benchmarks/results/roadmap_2026/r09_vllm_tp2_smoke_h100.json))**:
  - `python -m lastkv.integrations.vllm.smoke --model ZefanCai/LastKV-Qwen4-Preview --tensor-parallel-size 2`: **`passed: true`** (`16/16` exact unaligned APC @ `pos=6500`, `8/8 = 100.0%` Mini-RULER, `24`-req shared-prefix stress `0` leaked blocks).
- **Companion SGLang RadixAttention PoC**: See [`lastkv/integrations/sglang/radix_lastkv_cache.py`](../lastkv/integrations/sglang/radix_lastkv_cache.py) and [`tests/test_sglang_radix_lastkv.py`](../tests/test_sglang_radix_lastkv.py) (`10×` lighter historical Radix-tree KV pool & CPU/SSD offload bandwidth).

## Verification Gate
```bash
lastkv-patch-vllm --apply --target auto
pytest -q tests/test_vllm_036_tp_overlay.py tests/test_vllm_smoke_and_refcount.py tests/test_sglang_radix_lastkv.py
python -m lastkv.integrations.vllm.smoke --model ZefanCai/LastKV-Qwen4-Preview --tensor-parallel-size 2
```
