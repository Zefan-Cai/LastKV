# `LastKV-Qwen4-Preview` — Model Card & Hard Facts

[`ZefanCai/LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) is a `10L → 1L` Global KV Cache retrofit of Qwen4-35B-A3B (`30` GatedDeltaNet layers + `10` QSA Full-Attention layers collapsed to **1** shared full-horizon donor layer `[L27]`, cutting global attention KV cache by **-90.0% / 10.0×**, from `20 KiB/tok` down to `2 KiB/tok` in BF16).

## Hard Facts & Scope Boundaries

- **GPU Weight Footprint vs Disk Size**: The HF checkpoint is `113.83 GB` on disk (`33` safetensors shards) because Qwen4 includes a `~41 GB` CPU-staged `ple_embedding.ngram_embedding` (`20.48B` n-gram table). GPU-resident model weights are **~70 GB BF16** (~36 GB FP8, ~20 GB W4A16).
- **Transient Consumer Scratchpad**: The `9` consumer attention layers hold only a bounded local window (`C = 2048` + `sink = 256`), using **~36 MiB/seq** active (`~72 MiB/seq` with `bs = 2048` APC-safe 2-block window), capped at **~288 MiB** for `B = 8` concurrent requests regardless of whether context is `32K` or `1M`.
- **Retrofit Budget (Not Zero-Shot)**: Produced via lightweight post-training (`<0.1%` pretraining compute) using Same-Weight `Full-KV (10L) → 1-KV (1L)` Deep-Chunk KL distillation and On-Policy Distillation (OPD-RL). At inference, the `DualSubspaceAdapter` adds **0 extra KV bytes** and keeps the shared donor KV cache 100% immutable and Automatic Prefix Caching (APC) compatible.
- **License**: LastKV library code is **MIT Licensed**; the opt-in vLLM overlay retains Apache-2.0 headers; model weights follow Qwen4's upstream license.

## Full-Set Symmetric Benchmark Summary (`LastKV-Qwen4-Preview 1L` vs `Stock Qwen4 10L`)

| Benchmark | Context | Split | LastKV (1L) | Stock Qwen4 (10L) | Delta / Retention |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RULER 32K–128K (Core-5)** | 32K–128K | Full-144 | **99.79%** | 100.00% | −0.21 pp (99.8%) |
| **RULER 32K–128K (All-6)** | 32K–128K | Full-144 | **94.3%** | 95.1% | −0.8 pp (99.2%) |
| **RULER 256K (Core-5)** | 256K | Full | **100.00%** | 100.00% | 0.00 pp (100% tie) |
| **RULER 512K (Core-5)** | 512K | Full | **98.75%** | 100.00% | −1.25 pp (98.8%) |
| **RULER 1M (All-6)** | ~956K | Full-48 | **94.79%** | 91.15% | **+3.65 pp** |
| **RULER 1M (Core-5)** | ~956K | Full-48 | **98.75%** | 99.38% | −0.63 pp (99.4%) |
| **StrongREJECT** | Std | Full-313 | **99.44%** | 99.68% | −0.24 pp (99.8%) |
| **SWE-bench-Pro** | 1M | Full-51 | **62.75%** | 64.71% | −1.96 pp (97.0%) |
| **MMMU-Pro (VLM)** | Std | Full-1,730 | **76.40%** | 76.69% | −0.29 pp (99.6%) |
| **Video-MME 64f (w/o sub)** | 64f | Full-2,700 | **67.48%** | 68.63% | −1.15 pp (98.3%) |
| **Video-MME Long-256f** | 256f | Full-900 | **60.44%** | 61.11% | −0.67 pp (98.9%) |

## Quickstart Serving (vLLM V1)

```bash
pip install -e .
lastkv-patch-vllm --apply
vllm serve ZefanCai/LastKV-Qwen4-Preview --trust-remote-code
```

For multi-turn dynamic tool-calling (where new `<tools>...</tools>` schemas are injected mid-conversation), enable pinned full-KV tool spans via `pinned_full_kv_spans` (or `detect_tool_schema_spans`) in `lastkv.models.hf_retrofit` / `lastkv.integrations.vllm`.
