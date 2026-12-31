# LastKV on vLLM 0.36.0 with TP > 1 (Qwen4 / `LastKV-Qwen4-Preview`)

This directory contains a port of the LastKV Qwen4 overlay to **vLLM 0.36.0**, with support for
**tensor parallel size > 1** (tested at TP=2, no expert parallel).

## Why a separate overlay is needed

1. **Version drift.** The upstream overlay in `lastkv/integrations/vllm/qwen4_overlay/` replaces whole
   vLLM files that come from a different vLLM build than 0.36.0. On 0.36.0 the replacement does not
   import:
   - `v1/worker/gpu/model_runner.py` (upstream overlay) imports `get_replayssm_block_copy_tensors` from
     `vllm.v1.worker.replayssm_utils`; 0.36.0 does not define it.
   - The overlay's `single_type_kv_cache_manager.py` renames `HiSparseDeviceManager` /
     `HiSparseHostManager`, which 0.36.0's `v1/hisparse/binding.py` and `coordinator.py` still import.
   - The overlay's `kv_cache_interface.py` drops `ComponentSpec` / `MultiComponentSpec`, imported by
     0.36.0's `attention/backends/flashinfer.py` and `mamba/mamba_utils.py`.
2. **TP=1 assumption.** `LastKV-Qwen4-Preview` uses the cross-head dual-subspace donor path
   (`lastkv_use_cross_head_dual_donor=True`), whose kernels require all KV heads local
   (`assert num_kv_heads == 2`). The upstream overlay therefore asserts `TP=1`.
3. **Selection format.** vLLM 0.36.0's QSA indexer returns compressed block IDs
   `[rows, block_topk]`; the LastKV kernels consume expanded token-level indices
   `[rows, selection_width + 1]` (last column = valid count). 0.36.0 expands inside the kernel
   (`qsa_selected_tokens`), the overlay expects an indexer that already returns the packed layout.

## What this overlay does

Base: vLLM 0.36.0 source files, with only the LastKV changes merged in (no whole-file replacement
of a foreign build).

| file | change vs 0.36.0 |
|---|---|
| `v1/core/sched/scheduler.py` | `lastkv_chunk_size`; prefill token cap; chunk-boundary clamping in the prefill loops |
| `v1/core/single_type_kv_cache_manager.py` | `SlidingWindowManager.Params` gains `sink_len` / `lastkv_max_in_flight_tokens`; sink-aware allocation, eviction, admission cap, prefix match and reachable mask |
| `v1/kv_cache_interface.py` | `sliding_window_reach()` returns 0 for sink-enabled groups |
| `v1/worker/gpu/model_runner.py` | optional `blend_completed_lastkv_chunks` post-forward hook |
| `models/qwen4_exp/nvidia/model.py` | donor box wiring for consumer layers |
| `models/qwen4_exp/nvidia/qsa.py` | LastKV config/alpha/adapter loading, consumer sliding-window KV spec, donor KV wiring, LastKV attend dispatch, **TP>1 replicated-attention patch**, expanded-index build |
| `models/qwen4_exp/nvidia/ops/qsa_lastkv_expand.py` | new: expands 0.36.0's compressed block-ID selection into the token-level index layout the LastKV kernels consume (mirrors `qsa_indexer.qsa_selected_tokens`) |
| `model_executor/warmup/qwen4_exp_qsa_warmup.py` | LastKV consumer warmup adapted to 0.36.0's `warmup_qsa_sparse_paged_attention(block_topk=, compress_ratio=)` signature |

`models/qwen4_exp/nvidia/ops/qsa_lastkv.py` and `ops/qsa.py` are **not** duplicated here. Copy
`lastkv/integrations/vllm/qwen4_overlay/models/qwen4_exp/nvidia/ops/qsa_lastkv.py` from this
repository into the target vLLM tree (the apply script below does it for you); 0.36.0's
`ops/qsa.py` already exports the helpers `qsa_lastkv.py` imports.

### TP>1 design: replicated QSA attention layers

The cross-head dual-space donor projection mixes both KV heads, so every TP rank needs both donor
heads. Under `TP>1` with a LastKV config, each QSA attention layer is therefore built **replicated**:

- `QKVParallelLinear` / `RowParallelLinear` use vLLM's existing `disable_tp=True`; the fused
  QKV+indexer projection gets the same `disable_tp`.
- `num_heads = total_num_attention_heads`, `num_kv_heads = total_num_kv_heads` on every rank, and the
  metadata builder sizes with the full head count.
- Attention output is already full, so no TP all-reduce is needed for it; MoE layers stay
  TP-sharded (no expert parallel is required; `--enable-expert-parallel` is not used).

This keeps the LastKV kernels unchanged in their TP=1 geometry on every rank.

## Apply

```bash
# operate on a COPY of the installed vllm package, never on the live environment
python apply_overlay.py --vllm-dir /path/to/site-packages/vllm
# undo:
python apply_overlay.py --vllm-dir /path/to/site-packages/vllm --revert
```

`apply_overlay.py` backs up every file it overwrites (`*.orig_before_lastkv`), copies the
upstream `qsa_lastkv.py`, and records a manifest so `--revert` restores the tree byte-for-byte.

## Serve (example)

Point `PYTHONPATH` at the patched vLLM copy (so the original environment stays untouched), then:

```bash
vllm serve <path/to/LastKV-Qwen4-Preview> \
  --served-model-name qwen-lastkv \
  --tensor-parallel-size 2 \
  --max-model-len 1048576 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --kv-cache-dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  [--enable-lora --max-lora-rank 16 --max-loras 4 --max-cpu-loras 4 \
   --lora-modules name=/path/to/per_expert_adapter ...]
```

## Limitations

- `LastKV` + HiSparse QSA caches raises `NotImplementedError` (not supported).
- The MTP / `topk_positions_buffer` reuse path is not adapted; serve without speculative decoding.
- KV cache CPU offloading (`--kv-offloading-size`) was not tested with LastKV.
- Expert parallel (`--enable-expert-parallel`) is orthogonal to the replicated-attention change but
  was not part of the tested configuration (TP=2 only).

See `TEST_REPORT.md` for verification results and numbers.
