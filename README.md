# LastKV

[![Latest Release](https://img.shields.io/github/v/release/Zefan-Cai/LastKV?label=release&color=orange)](https://github.com/Zefan-Cai/LastKV/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Hugging Face Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Models-LastKV-yellow)](https://huggingface.co/collections/ZefanCai/lastkv)

[Blog](https://zefancai.com/en/blog/lastkv/) ·
[Hugging Face Models](https://huggingface.co/collections/ZefanCai/lastkv) ·
[Releases](https://github.com/Zefan-Cai/LastKV/releases) ·
[Changelog](CHANGELOG.md)

**LastKV** is a unified PyTorch + Triton library for **1-layer shared KV cache** inference and training across three generative modalities:

1. **3D Novel-View Synthesis (`lastkv.models.nvs_3d`)** — `LastKV-NVS` (`24L → 1L`, `184.8M` params, **24.0× KV compression**, zero-copy CUDA-Graph inference + causal interleaved view-stream `forward_autoregressive_train` & `forward_train`)
2. **Autoregressive Video Generation (`lastkv.models.video_h3`)** — `LastKV-H3` (`50L → 1L`, `33.12B` params, **TP=1..8**, zero-allocation Triton + Hopper cuDNN inference, `sample_kv` autoregressive sampler, V-scale calibration `calibrate_h3_v_scale`, and full **Hybrid Forcing** `LastKVH3HybridForcingTrainer` with `local_prev`, `local_sink`, and chunk-wise Ulysses CP)
3. **Language & Multimodal Models (`lastkv.models.llm_base`, `lastkv.models.hf_retrofit`, `lastkv.models.qwen4`, `lastkv.integrations.vllm`)** —
   - **From-Scratch Pretraining & Inference**: `RecurrentLastKV` + `FastRecurrentLastKV` (`Split-DAG` / `Layer-Major`, packed `varlen`, `O(1)` ring-buffer decode, FSDP2 + Ulysses CP)
   - **Post-Training `N → 1L` Retrofit**: Universal HuggingFace CausalLM `retrofit_hf_causal_lm` + universal **`lastkv retrofit` CLI** (`lastkv/cli.py`, auto-detecting pure vs. Hybrid GDN/Mamba/Sliding-Window topologies) + **`LastKV-Qwen3.5-4B` (`24 GDN + 8 Full → 1L [L23]`, `-87.5%` KV)** + full `LastKV-Qwen4-Preview` (`10L → 1L` `[L27]`) Hopper SFT / Deep-Chunk KL / Same-Weight OPD-RL / White-Box Merge stack + opt-in **vLLM V1** serving plugin (`lastkv-patch-vllm`) + **SGLang RadixAttention PoC** (`lastkv.integrations.sglang`) + **Full-Model Apple Silicon MLX (`lastkv.integrations.mlx`) & Ollama / GGUF v3 Bundle Exporter (`lastkv.integrations.ollama`, [`docs/OLLAMA_AND_MLX_GUIDE.md`](docs/OLLAMA_AND_MLX_GUIDE.md))** + **Fused `FP8-K / INT4-V` Split-K Decode** + **Golden Parity `.safetensors` Suite**.

---

## What's New

- **`v0.3.1` (2027-01-02)** — **Apple Silicon MLX Full-Model, Ollama / GGUF v3, Asymmetric `FP8-K / INT4-V` H100 Kernel & Roadmap Wave-4** ([Release Notes](https://github.com/Zefan-Cai/LastKV/releases/tag/v0.3.1) · [Changelog](CHANGELOG.md)):
  - **Apple Silicon MLX & Ollama / GGUF v3 (`docs/OLLAMA_AND_MLX_GUIDE.md`)**: Full-model `LastKVMLXTransformer` + `> 2*C` rollback-safe cache + `16GB–128GB` Mac unified-memory planner (`scripts/convert_lastkv_to_mlx.py`), plus zero-dependency GGUF v3 adapter exporter & hardware-tuned Ollama `Modelfile` CLI (`scripts/export_ollama_bundle.py`).
  - **Asymmetric `FP8-K / INT4-V` GQA-Grouped Split-K Decode (`lastkv.ops.fused_fp8k_int4v_decode`)**: **`25.86×`** total global KV compression (`396 MiB` @ `512K`), **`1.034×` faster than BF16 SDPA** at `B=16 × 128K` on H100 (`1.444 ms`, `max_abs_err <= 1.5e-5`), and **flat `32K → 512K` RoPE needle retrieval** matching FP32 oracle at every length ([§4.6](benchmarks/README.md#46-asymmetric-fp8-k--int4-v-split-k-decode-r06--operating-envelope-crossover-r04)).
  - **Blackwell (`SM100/SM120`) CUDA-Graph LSE + v1.1 Retrofit Diagnostics**: CUDA-Graph-safe `merge_lse_2way`, `TP=2/TP=4` replicated-QSA tests, 3-seed LongBench-v2 failure JSONL & `perfbench kl` `suite_d` bucket auditor, adaptive chunk-size ablation, and Community Engine Integrations status matrix.
- **`v0.3.0` (2027-01-02)** — **Speedups, Real-World H100 Serving Benchmarks & Broad Hardware Support** ([Release Notes](https://github.com/Zefan-Cai/LastKV/releases/tag/v0.3.0) · [Changelog](CHANGELOG.md)):
  - **Real-world multimodal/agent serving (`ninehills/llm-perf-bench` `lite5x`, `1× & 8× H100`)**: **`2.54×–3.14×`** hybrid KV pool capacity (`274K → 861K tok/GPU`), **`2.0×` higher full-SLA concurrency** (`C=16` vs `C=8`), **`2.87×` lower P95 TTFT (`5,449 → 1,899 ms`)**, **`+12.0%` throughput under KV pressure**, and **`Top-20 KL = 0.0055` / `96.32%` Top-1 agreement** ([details](benchmarks/README.md#45-real-world-heterogeneous-vlm--agent-serving-ninehillsllm-perf-bench-lite5x-1-8-h100-80gb)).
  - **New fast kernels**: Hopper WGMMA cross-head Partial-RoPE FlashAttention (`xh_flash_attn`), recompile-free tiled LSE merge (`merge_lse_2way_tiled_diff`) & Split-DAG `sliding_1c_fullseq_attn`, and zero-copy `StaticAKVHistoryBuffer` for `LastKV-H3` video generation.
  - **Broader hardware & engine support**: Native Apple Silicon **MLX** (`mlx.core`) execution (`PR #13` `@jlacerte`, `5/5` Golden Parity), **NVIDIA Turing (`sm_75`)** & pre-Ada FP8 fallbacks (`#9`, `#10`), native **`FP16`** paged QSA serving (`#11`), and `lastkv retrofit --out-dir` tokenizer export (`#8` `@saifctl`).
- **`v0.2.0` (2027-01-01)** — **Zero-Tax Short Context (`S <= 2048`), H100 L2 Residency (`1.49×` faster `B=1` decode), `LastKV × MLA` (`27×–92.6×` KV), `vLLM 0.36.0` `TP > 1`, `pinned_full_kv_spans`, SGLang PoC & Golden Parity Suite** ([Release Notes](https://github.com/Zefan-Cai/LastKV/releases/tag/v0.2.0)).
- **`v0.1.0` (2026-12-29)** — **Initial Unified Open-Source Release** across 3D NVS (`24L → 1L`), Video `LastKV-H3` (`50L → 1L`), From-Scratch Recurrent LLM, and `LastKV-Qwen4-Preview` (`10L → 1L [L27]`, `1M` BF16 on `1× H100`) ([Release Notes](https://github.com/Zefan-Cai/LastKV/releases/tag/v0.1.0)).

---

## Hard Facts & Scope Boundaries

Quick reference addressing common architecture, licensing, memory, and evaluation questions:

| Topic | Exact Fact |
| :--- | :--- |
| **GPU Weight Footprint (`LastKV-Qwen4-Preview`)** | **~70 GB BF16 (`~66.4 GiB` in vLLM) / ~35 GB FP8 / ~20 GB INT4** GPU-resident (`35B` active MoE). The `113.83 GB` HF BF16 disk size includes Qwen4's `~41 GB` CPU-staged `ple_embedding.ngram_embedding` (`20.48B` n-gram table), which stays in host RAM during serving. |
| **Global KV vs. Hybrid Total KV Pool (`1× H100`)** | **Global Full-Attn KV** shrinks **`10.0×` (`20 → 2 KiB/tok` BF16)** and **`25.6×` (`~0.78 KiB/tok`)** with asymmetric `FP8-K + INT4-V`. On `1× H100 80GB`: in **BF16 weights** (`~66.4 GiB`, leaving `~6.8 GiB` free HBM), vLLM's total hybrid KV token pool (accounting for fixed `30` GDN recurrent-state pages + `9` local-window pages) expands **`2.54×` BF16 (`274K → 697K` tok/GPU)** and **`3.14×` FP8 KV (`861K` tok/GPU)**; with **FP8/INT4 weights (`~20–35 GiB`)**, `~35–40 GiB` remains for KV+GDN, unlocking **`30–32` concurrent `256K` streams** (`6 → 32` concurrency). |
| **Dual License Boundary (Code vs. Weights)** | **Code**: Core LastKV library (`lastkv/`, `examples/`, `benchmarks/`, `tests/`) is **MIT Licensed** ([`LICENSE`](LICENSE)); opt-in vLLM overlay files under `lastkv/integrations/vllm/qwen4_overlay/` retain upstream **Apache-2.0** headers. **Weights**: Retrofitted model checkpoints inherit their respective **upstream base-model weight licenses** (distinct from MIT code). |
| **Transient Consumer Scratchpad (Local Window)** | Consumer full-attention layers keep a bounded local window (`C = 2048` + `sink = 256`), costing **~36 MiB/seq** active (`~72 MiB/seq` with `bs = 2048` APC-safe 2-block window), **capped at ~288 MiB** at `max_batched_tokens = 16K` (`B = 8` active sequences) — strictly `O(1)` independent of context length (`128K`–`1M`). |
| **Donor/Consumer Topology & Global KV Compression** | **Qwen4 (`40` layers = `30` GDN + `10` Full Attn)**: single shared donor is **`L27`** (7th full-attention layer, 0-indexed); both earlier (`L3, L7, L11, L15, L19, L23`) and trailing (`L31, L35, L39`) full-attention layers are **consumers** (`20 → 2 KiB/tok` BF16, **`-90.0%` / `10.0×`**). **Qwen3.5-4B (`8L → 1L [L23]`)**: `32 → 4 KiB/tok` BF16 (**`-87.5%` / `8.0×`**). All `30` / `24` GDN layers keep their fixed `O(1)` recurrent state. |
| **RULER Scope & `perfbench kl` Bucket Transparency** | **RULER**: `32K–128K` (`Full-144`) Core-5 `99.79% vs 100.00%`, All-6 `94.3% vs 95.1%`; `256K` (`Core-5`) `100.00% tie`; `512K` (`Core-5`) `98.75% vs 100.00%`; `1M` (`~956K` tok, `Full-48`) All-6 **`94.79% vs 91.15% (+3.65 pp)`**, Core-5 `98.75% vs 99.38%`. **`perfbench kl` (`ea44dc3`, 13/15 valid)**: global `Top-20 KL = 0.0055 / Top-1 = 96.32%` (`reasoning k3 = 0.0032 / Top-1 = 98.73%`, `image_chat k3 = 0.0072 / Top-1 = 97.84%`, vs. `long_context k3 = 0.1865 / Top-1 = 89.83%`); stacking `FP8 KV` adds only `+0.0009` Top-20 KL (`agent_vision 0/2` due to upstream tool+image replay drift, audited in `scripts/audit_perfbench_kl_buckets.py`). |
| **Post-Training Retrofit vs Zero-Shot** | LastKV is **not** a zero-shot weightless inference plugin: retrofitting a pretrained model uses **`<0.1%` pretraining compute** (Same-Weight `Full-KV → 1-KV` Deep-Chunk KL + optional OPD-RL) to train zero-KV-overhead `DualSubspaceAdapter` projections. Released weights on Hugging Face are ready to run out of the box. |
| **Single-Stream (`B=1`) vs. Concurrent Serving** | LastKV unlocks `1M` BF16 `B=1` on `1× H100` (`117.37 tok/s`) and `6×` iso-SLO concurrency at `128K`, while `S <= 2048` short prompts bypass donor attention natively (`0%` LastKV tax). For mid-thread dynamic tool schemas, optional `pinned_full_kv_spans` pins `<tools>...</tools>` in full KV. |

---

## Released Checkpoints (Hugging Face)

| Modality | Hugging Face Repository | Architecture & Compression |
| :--- | :--- | :--- |
| **LLM / VLM** | [`ZefanCai/LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) | Post-training `10L → 1L` Global KV Retrofit (`[L27]`, `sliding_1c`, `20 → 2 KiB/tok` BF16, `-90.0%`) |
| **Video DiT** | [`ZefanCai/LastKV-H3`](https://huggingface.co/ZefanCai/LastKV-H3) | Autoregressive Causal Video DiT (`50L → 1L`, `33.12B`, up to `41.0×` KV compression) |
| **3D NVS (Scene)** | [`ZefanCai/LastKV-NVS-DL3DV`](https://huggingface.co/ZefanCai/LastKV-NVS-DL3DV) | `24L → 1L` (`512 × 512`, `184.8M`, `24.0×` KV compression, `model.pt`) |
| **3D NVS (Object)** | [`ZefanCai/LastKV-NVS-Objaverse`](https://huggingface.co/ZefanCai/LastKV-NVS-Objaverse) | `24L → 1L` (`1024 × 1024`, `184.8M`, `24.0×` KV compression, `model.pt`) |

---

## Coverage Matrix (Inference × Training)

| Modality / Track | Inference | Training / Post-Training | Runnable Example |
| :--- | :--- | :--- | :--- |
| **3D NVS** (`24L → 1L`) | `LastKVNVSModel` + `NVSTurboModel` (`TP=1..4` Triton + CUDA Graphs) + `load_manifest` | `lastkv/models/nvs_3d/trainer/` (`LastKV-NVS` 6-stage DDP + VGG19 perceptual + shared KV storage) & `forward_autoregressive_train` | [`examples/render_3d_nvs.py`](examples/render_3d_nvs.py) · [`examples/train_3d_nvs.py`](examples/train_3d_nvs.py) · [`trainer/`](lastkv/models/nvs_3d/trainer/README.md) |
| **Video `LastKV-H3`** (`50L → 1L`) | `sample_kv` + `LastKVH3Model.forward_cached(..., mode="akv_turbo" \| "akv_fast")`, `TP=1..8` + CUDA Graphs | `LastKVH3HybridForcingTrainer` + `calibrate_h3_v_scale` + Ulysses CP + `local_sink` | [`examples/train_video_h3.py`](examples/train_video_h3.py) |
| **From-Scratch LLM** | `RecurrentLastKVForCausalLM` (`shared_kv_proj=False \| True`) + `FastRecurrentLastKV` | `FastRecurrentLastKV` (`Split-DAG`, `varlen`, FSDP2+Ulysses CP, `124m` / `760m` presets) | [`examples/pretrain_llm_from_scratch.py`](examples/pretrain_llm_from_scratch.py) |
| **Post-Train LLM / VLM (`N → 1L`)** | `LastKVRetrofittedCausalLM.prefill_and_generate` + `lastkv-patch-vllm` (3-mode vLLM V1) | `retrofit_hf_causal_lm` + `lastkv.models.qwen4` + `DeepChunkKLDistillLoss` + `OPD-RL` | [`examples/posttrain_llm_retrofit.py`](examples/posttrain_llm_retrofit.py) |

---

## Core Abstracted Operators (`lastkv.ops`)

Across 3D, Video, and LLMs/VLMs, LastKV shares a single zero-approximation operator layer (zero vLLM dependency):

- **Exact Online-Softmax LSE Merge (`lastkv.ops.lse_merge`, `lastkv.ops.sliding_1c_kernels`)**:
  - `merge_lse_2way` / `merge_lse_3way` (Triton + PyTorch fallback, `v_scale`, `-inf` empty-row guards, in-place `out=`)
  - `merge_lse_2way_tiled_diff` (recompile-free multi-row tiled Triton 2-way LSE merge with analytical backward)
- **Multi-Zone Attention Forward & Analytical Backward (`lastkv.ops.multi_zone_attn`, `lastkv.ops.sliding_1c_kernels`)**:
  - `sliding_2zone_attn` / `sliding_3zone_attn` / `sliding_2zone_attn_v2` (saves only a single merged `(O_tot, L_tot)` for FlashAttention / FlexAttention backward)
  - `sliding_1c_fullseq_attn` (1-shot full-sequence Split-DAG / Layer-Major attention for trailing consumer layers)
  - `sliding_1c_varlen_attn` + `PackedSeqMetadata` (zero-leakage packed multi-document `cu_seqlens` SFT/RL attention)
  - `akv_video_attention` (`O(1)` tile-buffered zero-allocation video attention) and `dual_subspace_multi_zone_attn`
- **Zero-KV-Overhead Adapters (`lastkv.nn`)**:
  - `DualSubspaceAdapter`: Batched `torch.bmm` dual projection ($Q_{\text{past}} = Q M_k^\top$, $O_{\text{donor}} \leftarrow O_{\text{donor}} M_v$) supporting per-head, cross-head (`xhdual`), and gated SwiGLU low-rank dynamic residuals (`0` extra KV bytes, 100% APC-safe)
  - `KeyRegainAdapter` & `regain_k_rope_bhsd`: Single coalesced Triton pass applying key-norm gain + 3-axis RoPE
  - `ChunkBlendGate` & `elementwise` fused Triton ops (`fused_centered_rmsnorm`, `fused_silu_mul`, `fused_sigmoid_mul`, `quant_fp8_per_tensor_triton`)
- **3-Mode Hopper Paged QSA Kernels (`lastkv.ops.paged`)**:
  - Unified constexpr `PREV_CHUNK_MODE` (`blend` / `sliding_1c` / `sliding_1c_blend_1c`), `DONOR_AFTER_CONSUMER` causality guard, `compute_apc_safe_sliding_window`, and 16-head packed `allheads` split-K kernels.

---

## Installation

```bash
# Core PyTorch + Triton library (3D NVS, Video LastKV-H3, Native LLM, HF Retrofit — zero vLLM dependency)
pip install -e .

# With HuggingFace Transformers helpers
pip install -e ".[hf]"

# With FlashAttention training support
pip install -e ".[train]"

# With optional vLLM V1 serving plugin (into a Qwen4-enabled vLLM V1 environment)
lastkv-patch-vllm --apply
lastkv-patch-vllm --status
```

---

## Quickstarts Across All 4 Tracks

### 1. 3D Novel-View Synthesis (`LastKV-NVS`, `24L → 1L`)
```python
import torch
from lastkv.models.nvs_3d import LastKVNVSModel

model = LastKVNVSModel.from_pretrained("ZefanCai/LastKV-NVS-DL3DV", device="cuda", dtype=torch.bfloat16)

# Causal interleaved multi-view training (or context->target via model.forward_train)
out = model.forward_autoregressive_train(seq_intr, seq_c2w, seq_imgs)
out["loss"].backward()

# Zero-copy 1-KV inference (24.0x KV compression)
model.eval()
cache = model.allocate_cache(batch_size=1, max_views=33, device="cuda", dtype=torch.bfloat16)
model.encode_context_views(ctx_intr, ctx_c2w, ctx_imgs, cache=cache, fast=True)
novel_views = model.render_target_views(tgt_intr, tgt_c2w, cache=cache, fast=True)
```

### 2. Autoregressive Video Generation (`LastKV-H3`, `50L → 1L`)
```python
import torch
from lastkv.models.video_h3 import (
    H3HybridForcingConfig,
    LastKVH3HybridForcingTrainer,
    LastKVH3Model,
    sample_kv,
)

model = LastKVH3Model.from_pretrained("ZefanCai/LastKV-H3", is_akv=True, device="cuda")

# Hybrid Forcing training (clean context chunks at clean_t=0.999 + noisy target chunks)
trainer = LastKVH3HybridForcingTrainer(model, H3HybridForcingConfig(num_clean_chunks=2, timestep_shift=8.0))
train_out = trainer.compute_loss(clean_latents, prompt_embeds)
train_out["loss"].backward()

# Autoregressive KV-cached Flow-Matching sampling (akv_fast, TP=1..8)
model.eval()
latents = sample_kv(model, prompt_embeds[0], num_frames=35, steps=50, shift=5.0)
```

### 3. From-Scratch LLM Pretraining & Fast Decode (`RecurrentLastKV` + `FastRecurrentLastKV`)
```python
import torch
from lastkv.models.llm_base import FastRecurrentLastKV, RecurrentLastKVConfig, RecurrentLastKVForCausalLM

cfg = RecurrentLastKVConfig(
    hidden_size=2048, num_hidden_layers=24, num_heads=32, num_kv_heads=8,
    chunk_size=1024, v_layer_abs=17, prev_chunk_mode="sliding_1c",
)
model = RecurrentLastKVForCausalLM(cfg).cuda()
fast = FastRecurrentLastKV(model)

# Split-DAG / Layer-Major pretraining (exact same state_dict)
out = fast(tokens, labels=tokens)
out["loss"].backward()

# O(1) ring-buffer incremental generation
gen, _ = fast.fast_generate(prompt_ids, max_new_tokens=64)
```

### 4. Post-Training `N → 1L` Retrofit & `LastKV-Qwen4-Preview` Serving
```python
from transformers import AutoModelForCausalLM
from lastkv.models.hf_retrofit import retrofit_hf_causal_lm
from lastkv.train import DeepChunkKLDistillLoss

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B").cuda()
model = retrofit_hf_causal_lm(base, donor_layers=(21,), chunk_size=2048, prev_chunk_mode="sliding_1c")

# Same-weight Full-KV Teacher -> 1-KV Student Deep-Chunk KL distillation
with torch.no_grad():
    t_logits = model(input_ids, force_full_kv=True, return_logits=True)["logits"]
s_logits = model(input_ids, force_full_kv=False, return_logits=True)["logits"]
loss = DeepChunkKLDistillLoss(chunk_size=2048, deep_chunk_weight=4.0)(s_logits[:, :-1], t_logits[:, :-1], labels=input_ids[:, 1:])["loss"]
loss.backward()
model.export_lastkv_checkpoint("./my_lastkv_ckpt")
```

To serve [`ZefanCai/LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) in a Qwen4-enabled vLLM V1 environment (supports all 3 modes `blend` / `sliding_1c` / `sliding_1c_blend_1c` with APC-safe sliding windows and automatic `lastkv_alphas.safetensors` resolution):

```bash
# Auto-detects vLLM 0.35.x vs 0.36.0 and installs the matching TP>1 replicated-QSA overlay
lastkv-patch-vllm --apply --target auto
vllm serve ZefanCai/LastKV-Qwen4-Preview --trust-remote-code --tensor-parallel-size 2

# Revert byte-for-byte back to the original vLLM installation at any time
lastkv-patch-vllm --revert

# 1-command vLLM V1 long-context smoke test (supports --tensor-parallel-size 1 or 2+; includes non-2K continuation)
python -m lastkv.integrations.vllm.smoke --model ZefanCai/LastKV-Qwen4-Preview --tensor-parallel-size 2

# Dedicated long-context non-2K boundary smoke & 64-req hybrid shared-pool refcount unit suites
pytest -q tests/test_vllm_longctx_smoke.py tests/test_shared_pool_refcount.py

# Auto-detect full-attention layers & KV budget on any HF Transformer or Hybrid model
lastkv retrofit --model Qwen/Qwen3.5-4B --chunk-size 2048 --inspect
```

#### Verified vLLM Releases & Regression Gates (`R02` / `R09`)

| Verified vLLM Version / Tag | Overlay Target (`--target auto`) | Tested Parallelism & Features | 1-Line Verification Command |
| :--- | :---: | :--- | :--- |
| **`vLLM 0.35.0`** (V1 Engine) | `vllm-0.35` (`lastkv/integrations/vllm/qwen4_overlay/`) | `TP=1` & `TP=2` Replicated QSA, BF16/FP8 KV, `1M` `B=1` on `1×H100`, non-2K APC continuation (`2047/2049/4095/6500`), `LASTKV_PIN_TOOL_SPANS=1` | `python -m lastkv.integrations.vllm.smoke --model ZefanCai/LastKV-Qwen4-Preview --tensor-parallel-size 2` |
| **`vLLM 0.36.0`** (V1 Engine) | `vllm-0.36` ([`contrib/vllm-0.36.0-qwen4-tp2/`](contrib/vllm-0.36.0-qwen4-tp2/README.md)) | `TP=2+` Replicated QSA, FP8 KV (`47.8M`-tok KV pool / `45.6×` 1M concurrency), runtime PEFT LoRA, `qsa_lastkv_expand`, `R01/R02/R04` hooks | `pytest -q tests/test_vllm_036_tp_overlay.py tests/test_vllm_longctx_smoke.py tests/test_shared_pool_refcount.py` |

---

## Ecosystem, Engine Parity, Quantization & Research Docs

### Engine & Community Integrations Status Matrix (`R25`)

All official and community engine integrations share the same deterministic numerical verification kit: **[`tests/golden_parity/`](tests/golden_parity/)** (`5/5` `.safetensors` fixtures, `<= 1e-4`) and **[`docs/qwen4_vllm_v1_boundary_reference_trace.json`](docs/qwen4_vllm_v1_boundary_reference_trace.json)** (`3072/5120` cross-chunk logit traces).

| Engine / Runtime | Track | Status | Key Artifact / Notes |
| :--- | :---: | :---: | :--- |
| **vLLM V1 (`0.35.0` & `0.36.0`)** | Official | ✅ Production Verified | `lastkv-patch-vllm --apply --target auto` (`TP=1..4`, BF16/FP8 KV, `1M` `1×H100`, `pinned_full_kv_spans`, [`docs/VLLM_UPSTREAM_RFC.md`](docs/VLLM_UPSTREAM_RFC.md)) |
| **Apple Silicon MLX (`mlx.core`)** | Official + PR #13 | ✅ Full-Model + Planner | [`lastkv/integrations/mlx/`](lastkv/integrations/mlx/) · `examples/mlx_lastkv/run_mlx_full_model.py` · `scripts/convert_lastkv_to_mlx.py` (`5/5` Golden Parity) |
| **Ollama / `llama.cpp` (GGUF v3)** | Official + Community | ✅ GGUF Exporter & Ring Fix | [`lastkv/integrations/ollama/`](lastkv/integrations/ollama/) · `scripts/export_ollama_bundle.py` · [`examples/llamacpp/fix_consumer_ring_rollback.md`](examples/llamacpp/fix_consumer_ring_rollback.md) |
| **SGLang RadixAttention** | Official PoC | ✅ Verified PoC | [`lastkv/integrations/sglang/radix_lastkv_cache.py`](lastkv/integrations/sglang/radix_lastkv_cache.py) (`10×` Radix pool) |
| **ComfyUI (Video DiT)** | Official | ✅ Verified Nodes | [`lastkv/integrations/comfyui/nodes.py`](lastkv/integrations/comfyui/nodes.py) (`MAGI-2` / `Wan` / `LastKV-H3`) |
| **Community Engines (`Basalt #5659`, `Haro`, `WayraLLM`, `Strata`, `b-line`, `Tensorfold`)** | Community | 🚧 Tracking Parity Spec | Implement against [`docs/ENGINE_PARITY_SPEC.md`](docs/ENGINE_PARITY_SPEC.md) + `scripts/verify_golden_parity.py` |

| Guide / Tool | Scope | Key Artifact / Verification |
| :--- | :--- | :--- |
| **Golden Parity Suite (5 Fixtures)** | Numerical `< 1e-4` spec for third-party engines (`llama.cpp`, `MLX`, `Basalt`, `WayraLLM`, `Haro`, `Strata`, `b-line`) | [`docs/ENGINE_PARITY_SPEC.md`](docs/ENGINE_PARITY_SPEC.md) · [`scripts/verify_golden_parity.py`](scripts/verify_golden_parity.py) |
| **Apple Silicon MLX & `llama.cpp` Ring Fix** | Pure MLX/NumPy reference + rollback-safe consumer ring-buffer fix for long `--think` + `cache_prompt` | [`docs/ENGINE_INTEGRATION_SPEC.md`](docs/ENGINE_INTEGRATION_SPEC.md) · [`examples/mlx_lastkv/`](examples/mlx_lastkv/mlx_lastkv_reference.py) · [`examples/llamacpp/`](examples/llamacpp/fix_consumer_ring_rollback.md) |
| **Quantization & Hardware Fit Matrix** | `12 GB` phone → `192 GB` datacenter guide + `BF16 / FP8 / INT4` KV stacking (`0.0 pp` loss verified on H100!) | [`docs/QUANTIZATION_AND_HARDWARE_MATRIX.md`](docs/QUANTIZATION_AND_HARDWARE_MATRIX.md) · [`scripts/eval_quantized_kv_lastkv.py`](scripts/eval_quantized_kv_lastkv.py) |
| **vLLM 0.36 + `TP>1` RFC & SGLang RadixLastKV** | Auto-detected vLLM `0.35`/`0.36` `TP>1` replicated QSA (`47.8M`-tok KV pool @ `TP=2`, live `2×H100` `TP=2` `16/16` APC & `8/8` RULER) + SGLang `10×` Radix PoC | [`docs/VLLM_UPSTREAM_RFC.md`](docs/VLLM_UPSTREAM_RFC.md) · [`contrib/vllm-0.36.0-qwen4-tp2/`](contrib/vllm-0.36.0-qwen4-tp2/README.md) · [`lastkv/integrations/sglang/`](lastkv/integrations/sglang/radix_lastkv_cache.py) |
| **AMD ROCm / HIP Portability** | `MI300X` & `RX 7900 XTX` guide + automated `wave64` / non-PTX Triton AST audit | [`docs/ROCM.md`](docs/ROCM.md) · [`tests/test_triton_hip_portability.py`](tests/test_triton_hip_portability.py) |
| **1M Ulysses CP & Split-DAG Training** | Multi-GPU chunk-wise CP + 1-shot layer-major trailing FlashAttention + `O(C·V)` Deep-Chunk KL | [`docs/ULYSSES_CP_SPLIT_DAG.md`](docs/ULYSSES_CP_SPLIT_DAG.md) · [`examples/train_1m_ulysses_cp.sh`](examples/train_1m_ulysses_cp.sh) |
| **Edge Cold-Resume, Block-Sparse & Top-K Fusion** | `6.88×` smaller 4B KV snapshot (`3.24×` faster read), `26.04×` Block-Sparse 512K single-indexer reuse, `-12.23%` MSE Top-K 1-slot fusion | [`examples/edge_kv_cold_resume_bench.py`](examples/edge_kv_cold_resume_bench.py) · [`lastkv/ops/block_sparse_lastkv.py`](lastkv/ops/block_sparse_lastkv.py) · [`research/ablations/topk_kv_fusion_ablation.py`](research/ablations/topk_kv_fusion_ablation.py) |
| **LongBench-v2 & ComplexConstraints Failure Audit (`R12`)** | Root-cause breakdown + targeted v1.1 multi-hop / strict-rubric / bounded-CoT retrofit mixer | [`docs/FAILURE_ANALYSIS_LONGBENCH_COMPLEXCONSTRAINTS.md`](docs/FAILURE_ANALYSIS_LONGBENCH_COMPLEXCONSTRAINTS.md) · [`scripts/build_multihop_constraint_retrofit_mix.py`](scripts/build_multihop_constraint_retrofit_mix.py) |
| **Video DiT ComfyUI Nodes & Smart-Glasses VLM Calc (`R15`)** | Generic Video DiT (`MAGI-2`/`Wan`/`H3`) ComfyUI patcher + always-on streaming endurance (`33m → 15.55 hr` on `12 GB` INT4!) | [`docs/VIDEO_DIT_AND_COMFYUI.md`](docs/VIDEO_DIT_AND_COMFYUI.md) · [`lastkv/integrations/comfyui/nodes.py`](lastkv/integrations/comfyui/nodes.py) · [`examples/streaming_vlm_calculator.py`](examples/streaming_vlm_calculator.py) |
| **`LastKV × MLA` (`336 B/tok`) & H100 `50 MB` L2 Residency (`R17`/`R19`)** | Orthogonal `27L MLA → 1L` (`336 B/tok` INT4+FP8, `1.22×` @ `32K`) + CUDA `L2PersistingWindow` (`1.47×` @ `16K BF16`, `1.43×` @ `32K FP8`) | [`lastkv/ops/mla_lastkv.py`](lastkv/ops/mla_lastkv.py) · [`lastkv/ops/l2_persistent_lastkv.py`](lastkv/ops/l2_persistent_lastkv.py) · [`benchmarks/README.md`](benchmarks/README.md) |

---

## Full-Set Quality & Retention (`LastKV-Qwen4-Preview 1L` vs. Official `Qwen4 10L`)

Symmetric full-set evaluations comparing [`ZefanCai/LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) (`10L → 1L [L27]`, `-90.0%` global KV) against Official `Qwen4-35B-A3B` (`10L` Full-KV), reporting both high-retention benchmarks and known weaker multi-hop/agentic tasks transparently (see [`docs/HF_MODEL_CARD_QWEN4_PREVIEW.md`](docs/HF_MODEL_CARD_QWEN4_PREVIEW.md) and [`docs/FAILURE_ANALYSIS_LONGBENCH_COMPLEXCONSTRAINTS.md`](docs/FAILURE_ANALYSIS_LONGBENCH_COMPLEXCONSTRAINTS.md)):

| Benchmark | Context | Split | LastKV (1L) | Stock Qwen4 (10L) | Delta / Retention |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RULER 32K–128K (Core-5 / All-6)** | 32K–128K | Full-144 | **99.79% / 94.3%** | 100.00% / 95.1% | −0.21 / −0.8 pp (**99.8% / 99.2%**) |
| **RULER 256K / 512K (Core-5)** | 256K / 512K | Full | **100.00% / 98.75%** | 100.00% / 100.00% | 0.00 / −1.25 pp (**100% / 98.8%**) |
| **RULER 1M (All-6 / Core-5)** | ~956K | Full-48 | **94.79% / 98.75%** | 91.15% / 99.38% | **+3.65 pp** / −0.63 pp |
| **StrongREJECT (Safety)** | Std | Full-313 | **99.44%** | 99.68% | −0.24 pp (**99.8%**) |
| **MMMU-Pro (Vision VLM)** | Std | Full-1,730 | **76.40%** | 76.69% | −0.29 pp (**99.6%**) |
| **Video-MME 64f / Long-256f** | 64f / 256f | Full-2,700 / 900 | **67.48% / 60.44%** | 68.63% / 61.11% | −1.15 / −0.67 pp (**98.3% / 98.9%**) |
| **SWE-bench-Pro** | 1M | Full-51 | **62.75%** (32/51) | 64.71% (33/51) | −1.96 pp (**97.0%**) |
| **ComplexConstraints** | Std | Full | **52.5%** | 55.3% | −2.8 pp (**95.0%**) |
| **OfficeQA-Pro** *(weaker)* | 1M | Full-133 | **56.39%** (75/133) | 63.91% (85/133) | −7.52 pp (88.2%) |
| **LongBench-v2** *(weaker)* | 1M | Full-503 | **38.77%** (195/503) | 46.72% | −7.95 pp (83.0%) |
| **Terminal-Bench 2.1** *(weaker)* | 512K | Full-89 | **56.18%** (50/89) | 68.54% (61/89) | −12.36 pp (82.0%) |
| **`perfbench kl` Teacher-Forcing** | Mixed VLM/Agent | `lite` (`6,429` tok) | **`Top-20 KL = 0.0055`** | Reference (`10L`) | **`Top-1 = 96.32%`** (`98.73%` reasoning, `97.84%` image chat) |

> **Broad Hardware & Runtime Support (Not H100-Only):** Runs across **NVIDIA Turing (`sm_75`: T4 / RTX 2080 Ti)**, **Ampere (`sm_80/86`: A100 / RTX 3090)**, **Ada (`sm_89`: L4 / RTX 4090)**, **Hopper (`sm_90`: H100 / H200)**, **Blackwell (`sm_100/120`: B200 / RTX 5090)**, **AMD ROCm / HIP (`MI300X` / `RX 7900 XTX`, [`docs/ROCM.md`](docs/ROCM.md))**, **Apple Silicon MLX (`16GB–128GB` Macs)**, and **Ollama / `llama.cpp` GGUF v3** ([`docs/OLLAMA_AND_MLX_GUIDE.md`](docs/OLLAMA_AND_MLX_GUIDE.md)).

---

## Verified H100 80GB Highlights (Symmetric Zero-Approximation Hopper Kernels)

Both Standard Transformer (`Full-KV Turbo`) and `LastKV Turbo` use identical fused Triton kernels, packed projections, micro-batched zero-spike I/O, >1M-token tiled cuDNN FA, and multi-GPU CUDA Graphs. See **[`benchmarks/README.md`](benchmarks/README.md)** and [`benchmarks/results/`](benchmarks/results/) for complete per-topology throughput (`tok/s`, `RGB FPS`, `views/s`, `Mrays/s`), latency, memory, concurrency, and horizon tables + raw JSONs.

| Modality | Model | Compression vs Full-KV | Verified `1×–8× H100 80GB` Throughput, Horizon & Concurrency Highlights (vs. Optimized Full-KV) |
| :--- | :--- | :---: | :--- |
| **3D NVS** | `LastKV-NVS` (`24L → 1L`) | **24.0×** KV (`-95.8%`) | **Interactive (`2×TP4`)**: **`167.7 FPS` (`687k tok/s`)** @ `512²` & **`31.9 FPS` (`523k tok/s`)** @ `1024²` (`1.000×` CUDA-Graph parity, `24×` smaller KV) · **`1×H100` Max Context**: **`1,632` vs `66` views** (`1024²`) & **`6,528` vs `264` views** (`512²`, **`24.73×`**, `26.74M` tok) · **`8×H100` Multi-Scene**: **`1,056` vs `40` scenes (`26.4×`, `271k tok/s`)** & **`768` vs `32` objects (`24×`)** · **`2.1M`-tok Extreme (`DL3DV 512v`)**: **`96` vs `2` scenes (`48×`)** at **`6.25` vs `4.60 v/s` (`+35.9%` whole-node throughput)** |
| **Video DiT** | `LastKV-H3` (`50L → 1L`) | **Up to `41.0×`** KV (`-97.6%`) | **Whole-Node Throughput (`8×H100`)**: **`120.86 RGB FPS` (`69.3k video tok/s`, `0.99 s / 5s clip`)** @ 5s & **`17.18 s`** 50-step E2E (`1.003×` faster than `17.24 s`), up to **`+9.7%` higher 8-GPU simultaneous FPS** (`49.24` vs `44.89 FPS` @ 30s) with **`2.7×–16×` active streams** · **Max Horizon (`B=1`)**: `8×H100` **`101.54 min` (`146,217` frames)** vs `2.43 min` (**`41.8×`**); `1×H100` **`163.6 s`** vs `4.25 s` (**`38.5×`**, single GPU beats `8×H100` Full-KV `145.9 s`!) · **Max Concurrency (`TP=8`)**: **`174` vs `34`** @ 5s (`5.1×`), **`76` vs `2`** @ 60s (**`38×`**), **`58` vs `1`** @ 90s (**`58×`**), **`38` vs `0`** @ 149s (`Full-KV` OOM) |
| **LLM / VLM** | `LastKV-Qwen4-Preview` (`1-KV [L27]`) | **10.0×** Global KV reduction (`20 → 2 KiB/tok`) | **`1×H100 80GB` Full `1M` (`1,048,000` tok) `B=1`**: **`117.37 tok/s`** (`p99 ITL = 9.45 ms`, vs Full-KV physical OOM @ `254K`) · **Iso-SLO (`p99 ≤ 60 ms`)**: **`6` vs `1` (`6.0×`)** @ `128K` & **`4` vs `0`** @ `256K` · **`llm-perf-bench` `lite5x` (`1×H100`)**: **`2.0×` Max SLA concurrency (`C=16` vs `C=8`, `+12.0%` TPS, `2.87×`↓ TTFT P95)**, **`3.14×` hybrid KV cap w/ FP8**, **`Top-20 KL = 0.0055` / `Top-1 = 96.32%`** ([§4.5](benchmarks/README.md#45-real-world-heterogeneous-vlm--agent-serving-ninehillsllm-perf-bench-lite5x-1--8-h100-80gb)) · **Dynamic Tool-Calling (`R01` pinned)**: **`66.67%`** exact tie with `10L` (`+8.34 pp` exact params, `0%` refusal) · **`+ FP8 KV` (`1 KiB/tok`, `20×`)**: **`121.95 tok/s` @ `256K`** with **`0.0 pp`** Exact-ID loss · **Multi-GPU Serving**: **`833.2 tok/s`** @ `1M` (`4.49×`), **`2,470.2 tok/s`** @ `128K` (`2.17×`) |
| **Edge 4B Hybrid** | `LastKV-Qwen3.5-4B-Preview` (`8L → 1L [L23]`) | **8.0×** Global KV reduction (`32 → 4 KiB/tok`) | **`RULER 4K / 16K / 32K / 64K`**: **`100% / 100% / 100% / 100%`** (exact tie with Stock `8L`) · **Quantized KV (`BF16 / FP8 / INT4-G32`)**: **`4/4 (100%)`** across all 3 precisions (`1,024 MiB` @ `1M` INT4) · **Disk Cold-Resume (`128K`)**: **`6.88×` smaller** (`4,120 → 599 MiB` BF16, `3.24×` faster NVMe read) & **`6.33×` smaller** (`1,176 → 185.7 MiB` Q4) |

---

## Repository Structure

```text
LastKV/
├── lastkv/
│   ├── cli.py                     # Universal `lastkv retrofit` auto-topology CLI & memory estimator
│   ├── config.py                  # Unified cross-modality LastKVConfig
│   ├── nn/                        # Shared inference/training DualSubspaceAdapter, KeyRegainAdapter, ChunkBlendGate
│   ├── cache/                     # StaticLastKVCache, StaticFullKVCache, AKVWorkspace, HF cache, CacheAppend
│   ├── ops/                       # Triton/PyTorch LSE merge, RoPE+Gain, multi-zone FA, varlen, block-sparse, MLA x LastKV, L2 persistent decode, paged QSA
│   ├── models/
│   │   ├── nvs_3d/                # 3D LastKV-NVS (24L -> 1L: LastKVNVSModel, NVSTurboModel TP=1..4, 6-stage DDP trainer/)
│   │   ├── video_h3/              # Video LastKV-H3 (50L -> 1L: akv_turbo/hf_turbo Triton kernels, Hybrid Forcing trainer, Ulysses CP)
│   │   ├── llm_base/              # From-scratch RecurrentLastKV (shared_kv_proj) + FastRecurrentLastKV (Split-DAG, varlen, Ulysses CP)
│   │   ├── hf_retrofit/           # Universal HF CausalLM N -> 1L post-training retrofit, pinned_full_kv_spans & exporter
│   │   ├── qwen3_5/               # Edge 4B Hybrid Qwen3.5 (24 GDN + 8 Full -> 1L [L23]) Partial-RoPE retrofit & Deep-Chunk KL trainer
│   │   └── qwen4/                 # LastKV-Qwen4-Preview Hopper SFT, OPD-RL, FP8 U1 sync, vLLM export & nullspace merge
│   ├── integrations/
│   │   ├── vllm/                  # Opt-in vLLM V1 3-mode Qwen4 overlay, CLI & 1-command smoke test (`smoke.py`)
│   │   ├── mlx/                   # Full-model Apple Silicon MLX (`mlx.core`) Transformer, rollback-safe cache & Mac memory planner
│   │   ├── ollama/                # Dependency-free GGUF v3 adapter/metadata exporter & hardware-tuned Ollama Modelfile builder
│   │   ├── sglang/                # SGLang RadixAttention 1-layer historical KV pool PoC (`radix_lastkv_cache.py`)
│   │   └── comfyui/               # Generic Video DiT (`MAGI-2`/`Wan`/`H3`) ComfyUI custom nodes (`nodes.py`)
│   └── train/                     # Autograd ops, gate annealing, DeepChunkKLDistillLoss, OPD-RL & router policies
├── docs/                          # Engine Integration/Parity Specs, Quantization Matrix, vLLM RFC, ROCm, Ulysses CP, HF Card
├── examples/                      # 3D, Video, LLM, Apple Silicon MLX reference, llama.cpp ring fix, edge cold-resume, 1M CP launcher
├── research/ablations/            # Zero-extra-KV Top-K Layer Gated 1-Slot KV Fusion & Adaptive Chunk ablations
├── benchmarks/                    # 3D, Video, vLLM V1 ITL/Iso-SLO/1M, BFCL Dynamic Tools, Exact-ID Near-Miss, Block-Sparse, walk46
├── scripts/                       # Golden parity generator/verifier, Qwen3.5 dataset builder, KV quantizer, MRoPE calibrator
├── docker/                        # Dockerfile.pytorch & Dockerfile.vllm
└── tests/                         # Cross-modality, vLLM refcount/APC, Qwen3.5, MLX parity, CLI, SGLang, ROCm, Block-Sparse, Top-K tests
```

## License

LastKV code is released under the [MIT License](LICENSE). Files under `lastkv/integrations/vllm/qwen4_overlay/` derived from vLLM retain their original Apache-2.0 license headers.
