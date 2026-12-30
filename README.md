# LastKV

[Blog](https://zefancai.com/LastKV.github.io/) ·
[Hugging Face Models](https://huggingface.co/collections/ZefanCai/lastkv)

**LastKV** is a unified PyTorch + Triton library for **1-layer shared KV cache** inference and training across three generative modalities:

1. **3D Novel-View Synthesis (`lastkv.models.nvs_3d`)** — `LastKV-NVS` (`24L → 1L`, `184.8M` params, **24.0× KV compression**, zero-copy CUDA-Graph inference + causal interleaved view-stream `forward_autoregressive_train` & `forward_train`)
2. **Autoregressive Video Generation (`lastkv.models.video_h3`)** — `LastKV-H3` (`50L → 1L`, `33.12B` params, **TP=1..8**, zero-allocation Triton + Hopper cuDNN inference, `sample_kv` autoregressive sampler, V-scale calibration `calibrate_h3_v_scale`, and full **Hybrid Forcing** `LastKVH3HybridForcingTrainer` with `local_prev`, `local_sink`, and chunk-wise Ulysses CP)
3. **Language & Multimodal Models (`lastkv.models.llm_base`, `lastkv.models.hf_retrofit`, `lastkv.models.qwen4`, `lastkv.integrations.vllm`)** —
   - **From-Scratch Pretraining & Inference**: `RecurrentLastKV` + `FastRecurrentLastKV` (`Split-DAG` / `Layer-Major`, packed `varlen`, `O(1)` ring-buffer decode, FSDP2 + Ulysses CP)
   - **Post-Training `N → 1L` Retrofit**: Universal HuggingFace CausalLM `retrofit_hf_causal_lm` + full `LastKV-Qwen4-Preview` (`10L → 1L` `[L27]`) Hopper SFT / Deep-Chunk KL / Same-Weight OPD-RL / White-Box Merge stack + opt-in **vLLM V1** serving plugin (`lastkv-patch-vllm`).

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
lastkv-patch-vllm --apply
vllm serve ZefanCai/LastKV-Qwen4-Preview --trust-remote-code

# Revert byte-for-byte back to the original vLLM installation at any time
lastkv-patch-vllm --revert
```

---

## Verified H100 80GB Highlights (Symmetric Zero-Approximation Hopper Kernels)

Both Standard Transformer (`Full-KV Turbo`) and `LastKV Turbo` use identical fused Triton kernels, packed projections, micro-batched zero-spike I/O, >1M-token tiled cuDNN FA, and multi-GPU CUDA Graphs. See **[`benchmarks/README.md`](benchmarks/README.md)** and [`benchmarks/results/`](benchmarks/results/) for complete per-topology throughput (`tok/s`, `RGB FPS`, `views/s`, `Mrays/s`), latency, memory, concurrency, and horizon tables + raw JSONs.

| Modality | Model | Compression vs Full-KV | Verified `1×–8× H100 80GB` Throughput, Horizon & Concurrency Highlights (vs. Optimized Full-KV) |
| :--- | :--- | :---: | :--- |
| **3D NVS** | `LastKV-NVS` (`24L → 1L`) | **24.0×** KV (`-95.8%`) | **Interactive (`2×TP4`)**: **`167.7 FPS` (`687k tok/s`)** @ `512²` & **`31.9 FPS` (`523k tok/s`)** @ `1024²` (`1.000×` CUDA-Graph parity, `24×` smaller KV) · **`1×H100` Max Context**: **`1,632` vs `66` views** (`1024²`) & **`6,528` vs `264` views** (`512²`, **`24.73×`**, `26.74M` tok) · **`8×H100` Multi-Scene**: **`1,056` vs `40` scenes (`26.4×`, `271k tok/s`)** & **`768` vs `32` objects (`24×`)** · **`2.1M`-tok Extreme (`DL3DV 512v`)**: **`96` vs `2` scenes (`48×`)** at **`6.25` vs `4.60 v/s` (`+35.9%` whole-node throughput)** |
| **Video DiT** | `LastKV-H3` (`50L → 1L`) | **Up to `41.0×`** KV (`-97.6%`) | **Whole-Node Throughput (`8×H100`)**: **`120.86 RGB FPS` (`69.3k video tok/s`, `0.99 s / 5s clip`)** @ 5s & **`17.18 s`** 50-step E2E (`1.003×` faster than `17.24 s`), up to **`+9.7%` higher 8-GPU simultaneous FPS** (`49.24` vs `44.89 FPS` @ 30s) with **`2.7×–16×` active streams** · **Max Horizon (`B=1`)**: `8×H100` **`101.54 min` (`146,217` frames)** vs `2.43 min` (**`41.8×`**); `1×H100` **`163.6 s`** vs `4.25 s` (**`38.5×`**, single GPU beats `8×H100` Full-KV `145.9 s`!) · **Max Concurrency (`TP=8`)**: **`174` vs `34`** @ 5s (`5.1×`), **`76` vs `2`** @ 60s (**`38×`**), **`58` vs `1`** @ 90s (**`58×`**), **`38` vs `0`** @ 149s (`Full-KV` OOM) |
| **LLM / VLM** | `LastKV-Qwen4-Preview` (`1-KV [L27]`) | **10.0×** Global KV reduction (`20 → 2 KiB/tok`) | **`6.7×`** 1M concurrency (`11.4×` vs `1.70×` BF16 KV; up to `18.2×` / `19.12M` tok FP8 KV) · **`833.2 tok/s`** @ 1M (`B=11`, **`4.49×`** Qwen4 `185.5` wall @ `B=1`) · **`1,296.8 tok/s`** @ 512K (`B=20`, **`2.92×`** Qwen4 `444.5` wall @ `B=3`) · **`1,881.9 tok/s`** @ 256K (`B=34`, **`2.54×`** Qwen4 `739.7` wall @ `B=6`; `2,150.8` @ `B=42` FP8 KV) · **`2,470.2 tok/s`** @ 128K (`B=52`, **`2.17×`** Qwen4 `1,138.9` wall @ `B=12`) |

---

## Repository Structure

```text
LastKV/
├── lastkv/
│   ├── config.py                  # Unified cross-modality LastKVConfig
│   ├── nn/                        # Shared inference/training DualSubspaceAdapter, KeyRegainAdapter, ChunkBlendGate
│   ├── cache/                     # StaticLastKVCache, StaticFullKVCache, AKVWorkspace, HF cache, CacheAppend
│   ├── ops/                       # Triton/PyTorch LSE merge, RoPE+Gain, multi-zone FA, varlen, elementwise, paged QSA
│   ├── models/
│   │   ├── nvs_3d/                # 3D LastKV-NVS (24L -> 1L: LastKVNVSModel, NVSTurboModel TP=1..4, 6-stage DDP trainer/)
│   │   ├── video_h3/              # Video LastKV-H3 (50L -> 1L: akv_turbo/hf_turbo Triton kernels, Hybrid Forcing trainer, Ulysses CP)
│   │   ├── llm_base/              # From-scratch RecurrentLastKV (shared_kv_proj) + FastRecurrentLastKV (Split-DAG, varlen, Ulysses CP)
│   │   ├── hf_retrofit/           # Universal HF CausalLM N -> 1L post-training retrofit & exporter
│   │   └── qwen4/                 # LastKV-Qwen4-Preview Hopper SFT, OPD-RL, FP8 U1 sync, vLLM export & nullspace merge
│   ├── integrations/vllm/         # Opt-in vLLM V1 9-file 3-mode Qwen4 overlay (`qwen4_overlay/`) & CLI
│   └── train/                     # Autograd ops, gate annealing, DeepChunkKLDistillLoss, OPD-RL & router policies
├── examples/                      # Runnable training & rendering scripts for 3D, Video H3, Pretrain LLM, Post-Train LLM
├── benchmarks/                    # 3D, Video, extreme 1x-8x H100, and vLLM V1 benchmarks + README.md & raw results/ JSONs
├── docker/                        # Dockerfile.pytorch & Dockerfile.vllm
└── tests/test_lastkv_unified.py   # Cross-modality unit & integration verification suite
```

## License

LastKV code is released under the [MIT License](LICENSE). Files under `lastkv/integrations/vllm/qwen4_overlay/` derived from vLLM retain their original Apache-2.0 license headers.
