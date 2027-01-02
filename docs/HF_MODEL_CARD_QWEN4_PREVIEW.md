# `LastKV-Qwen4-Preview` — Model Card & Hard Facts (`R05`)

[`ZefanCai/LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) is a `10L → 1L` Global KV Cache retrofit of Qwen4-35B-A3B (`30` GatedDeltaNet layers + `10` QSA Full-Attention layers collapsed to **1** shared full-horizon donor layer **`L27`**, with `L3, L7, L11, L15, L19, L23` as earlier consumers and **`L31, L35, L39` as trailing consumers**, cutting global attention KV cache by **-90.0% / 10.0×**, from `20 KiB/tok` down to `2 KiB/tok` in BF16).

## Hard Facts & Scope Boundaries (Aligned Across GitHub, Blog & All 4 HF Model Cards)

| Topic | Exact Fact |
| :--- | :--- |
| **Dual License Boundary (Code vs. Weights)** | **Code**: Core LastKV library is **MIT Licensed**; opt-in vLLM overlay retains upstream **Apache-2.0** headers. **Weights**: Model checkpoints inherit their respective **upstream base-model weight licenses** (separate from MIT code). |
| **Weight Size (`GPU-Resident` vs. `HF Disk`)** | **~70 GB BF16 / ~35 GB FP8 / ~20 GB INT4** GPU-resident (`35B` active MoE). The `113.83 GB` HF BF16 repo size includes Qwen4's `~41 GB` CPU-staged `ple_embedding.ngram_embedding` (`20.48B` n-gram table), which stays in host RAM during serving. |
| **Donor vs. Consumer Layers & GDN State** | Shared global donor layer is **`L27`** (0-indexed). Earlier full-attention layers (`L3, L7, L11, L15, L19, L23`) and trailing full-attention layers (**`L31, L35, L39`**) are **consumers**. All `30` GatedDeltaNet (GDN) layers retain their fixed `O(1)` recurrent state unchanged. |
| **Global KV vs. Hybrid Total KV Pool (`1× H100`)** | **Global Full-Attn KV**: **`20 → 2 KiB/tok` BF16** (`-90.0%` / `10.0×`), **`1 KiB/tok` FP8 KV** (`20×`), **`~0.78 KiB/tok` asymmetric `FP8-K + INT4-V`** (`25.6×`), **`~0.56 KiB/tok` INT4 KV** (`~35×`). **Total `1× H100` Hybrid Pool**: in BF16 weights (`~66.4 GiB`, `~6.8 GiB` free HBM), total tokens expand **`2.54×` BF16 (`274K → 697K`)** / **`3.14×` FP8 KV (`861K`)** due to fixed `30` GDN + `9` local-window pages; with FP8/INT4 weights (`~20–35 GiB`), `~35–40 GiB` KV+GDN headroom unlocks **`30–32` concurrent `256K` streams**. |
| **`perfbench kl` Bucket Transparency (`ea44dc3`)** | Global `Top-20 KL = 0.0055 / Top-1 = 96.32%` (`13/15` valid): `reasoning k3 = 0.0032 (98.73%)`, `image_chat k3 = 0.0072 (97.84%)`, `long_context k3 = 0.1865 (89.83%)`; stacking `FP8 KV` adds only `+0.0009` Top-20 KL (`Top-1 = 96.02%`). |
| **Transient Chunk Scratchpad** | Bounded local window (`C = 2048` + `sink = 256`) on the `9` consumer layers: **~36 MiB/seq** active (`~72 MiB/seq` APC-safe 2-block window), **capped at ~288 MiB** at `max_batched_tokens = 16K` (`B = 8` active sequences), strictly `O(1)` independent of sequence length (`32K`–`1M`). |
| **Retrofit Compute (Not Zero-Shot)** | LastKV is **not** a zero-shot weightless inference switch: retrofitting a pretrained model uses **`<0.1%` pretraining compute** (Same-Weight `Full-KV → 1-KV` Deep-Chunk KL + OPD-RL) to train zero-KV-overhead `DualSubspaceAdapter` projections. Published HF weights run out of the box. |
| **RULER Scope (`32K–512K Full` vs. `1M Core-5`)** | `32K–128K` reports both **All-6** (`94.3% vs 95.1%`) and **Core-5** (`99.79% vs 100.00%`); `256K` (`100.0% tie`) and `512K` (`98.75% vs 100.0%`) report **Core-5**; **`1M` (`~956K` tok)** reports both **All-6 (`94.79% vs 91.15%, +3.65 pp`)** and **Core-5 (`98.75% vs 99.38%`)** separately so metric scopes are never conflated. |

### Released Companion Checkpoints (All 4 HF Repositories)

| HF Repository | Modality & Architecture | KV Compression | License Boundary (Code / Weights) |
| :--- | :--- | :---: | :--- |
| [`ZefanCai/LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview) | LLM / VLM (`30` GDN + `10` Full → `1L` donor `L27`, `L31/L35/L39` consumers) | **`10.0×`** (`20 → 2 KiB/tok`) | Code: MIT (vLLM overlay: Apache-2.0) / Weights: Upstream Qwen4 license |
| [`ZefanCai/LastKV-H3`](https://huggingface.co/ZefanCai/LastKV-H3) | Causal Video DiT (`50L → 1L` donor `L49`, `33.12B`, ~62 GB BF16) | **Up to `41.0×`** (`-97.6%`) | Code: MIT / Weights: LastKV-H3 release terms |
| [`ZefanCai/LastKV-NVS-DL3DV`](https://huggingface.co/ZefanCai/LastKV-NVS-DL3DV) | 3D NVS Scene (`24L → 1L` donor `L23`, `184.8M`, `512×512`) | **`24.0×`** (`-95.8%`) | Code: MIT / Weights: MIT |
| [`ZefanCai/LastKV-NVS-Objaverse`](https://huggingface.co/ZefanCai/LastKV-NVS-Objaverse) | 3D NVS Object (`24L → 1L` donor `L23`, `184.8M`, `1024×1024`) | **`24.0×`** (`-95.8%`) | Code: MIT / Weights: MIT |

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

# Verify long-context APC, mini-RULER, and 24-request refcount integrity:
python -m lastkv.integrations.vllm.smoke --model ZefanCai/LastKV-Qwen4-Preview
```

For multi-turn dynamic tool-calling (where new `<tools>...</tools>` schemas are injected mid-conversation), enable pinned full-KV tool spans via `LASTKV_PIN_TOOL_SPANS=1` (vLLM V1) or `pinned_full_kv_spans` (`lastkv.models.hf_retrofit`).
