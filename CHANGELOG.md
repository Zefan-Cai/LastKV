# Changelog

All notable changes to **LastKV** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2027-01-02

### Added — Kernels, Serving Speedups & Multimodal Benchmarks
- **Hopper WGMMA Cross-Head Partial-RoPE Flash Kernel (`lastkv.ops.xh_flash_attn`) & 2-Zone Paged vLLM V1 Overlay**: Added full-head (`1024`-dim) `CrossHeadPartialRoPEAdapter` with Hopper WGMMA Triton forward/backward kernels and 2-zone paged serving support (`lastkv.models.qwen3_5`, `lastkv.integrations.vllm`).
- **Recompile-Free Tiled LSE Merge & Split-DAG Full-Sequence Attention**: Added multi-row tiled Triton 2-way LSE merge (`merge_lse_2way_tiled_diff`) and Split-DAG `sliding_1c_fullseq_attn` with analytical backward, plus `256K` sharded-optimizer frozen-teacher two-phase annealing (`--stage attn_bus`) for `Qwen3.5` retrofitting.
- **Video `LastKV-H3` Zero-Copy History Buffer (`StaticAKVHistoryBuffer`)**: Eliminates per-chunk KV history reallocations and copies during 50-layer autoregressive video DiT generation.
- **Real-World Heterogeneous VLM & Agent Serving Benchmark (`ninehills/llm-perf-bench` `lite5x`, `1×` & `8× H100 80GB`)** (thanks `@9hills` for `perfbench`):
  - **Hybrid KV pool capacity (`~6.8 GiB` free HBM/GPU)**: **`274,059 → 697,401 tok/GPU` (`2.54×`, BF16)** and **`860,610 tok/GPU` (`3.14×`, FP8 KV)** (`7.01×–7.42×` more KV blocks).
  - **Single-GPU `1× H100` under KV pressure (`C = 16`)**: **`2.0×` higher full-SLA concurrency** (`C=16` `100%` SLA vs `10L` failing at `88.4%`), **`2.87×` lower P95 TTFT (`5,449 → 1,899 ms`)**, **`+12.0%` higher system throughput (`438.9 vs 391.8 tok/s`)**, and **`2.5×–3.7×` higher prefix-cache hit rate**. At `C = 24`, `10L` collapses (`0%` SLA) while `1L FP8 KV` sustains `+7.1%` TPS and `1.82×` lower P95 TTFT.
  - **Teacher-Forcing Logprob Divergence (`perfbench kl`, `6,429` tokens)**: **`Top-20 KL = 0.0055`**, **`Top-1 = 96.32%`** (`98.73%` reasoning, `97.84%` real-image chat); stacking FP8 KV adds only `+0.0009` Top-20 KL. Full tables in [`benchmarks/README.md`](benchmarks/README.md#45-real-world-heterogeneous-vlm--agent-serving-ninehillsllm-perf-bench-lite5x-1-8-h100-80gb).
- **Qwen4 vLLM V1 Golden Boundary Reference Traces** (`docs/qwen4_vllm_v1_boundary_reference_trace.json`) and automated tag-driven GitHub Release workflow (`.github/workflows/release.yml`, `scripts/extract_release_notes.py`).

### Added — Hardware & Engine Compatibility
- **Native Apple Silicon MLX Reference Execution (`PR #13` by `@jlacerte`)**: True `mlx.core` Metal execution for the Apple Silicon reference engine with `5/5` Golden Parity checks (`max_abs_err <= 1.06e-5`) and NaN-rejection guards.
- **NVIDIA Turing (`sm_75`: T4 / RTX 2080 Ti) & Pre-Ada FP8 Support (`Issues #9, #10` by `@saifctl`)**: Added `_cuda_has_sm80` capability checks with tiled FP32-LSE SDPA fallback across multi-zone / sliding / cross-head kernels, plus automatic exact PyTorch `float8_e4m3fn` fallback on `sm < 89` preserving in-place buffer addresses.
- **Native `torch.float16` Paged QSA Serving (`Issue #11` by `@saifctl`)**: Dynamic `float16` / `bfloat16` / `float8_e4m3fn` dispatch and dtype-keyed weight packing inside `qsa_lastkv_xhdual_multimode_paged_attention` Split-K Triton kernels.

### Fixed
- **CLI Tokenizer Export (`Issue #8` by `@saifctl`)**: `LastKVRetrofittedCausalLM.export_lastkv_checkpoint` now accepts optional `tokenizer` and writes tokenizer files cleanly for `lastkv retrofit --out-dir`.
- **HF Retrofit Donor History & Imports (`PR #2` by `@gothamdev244`, `PR #3` by `@Beey1234567`)**: Fixed truncated donor history in `sliding_1c_blend_1c` HF retrofit and cleaned up dynamic attribute/import access.

---

## [0.2.0] - 2027-01-01

### Added — Fast Paths, Hardware Speedups & Multi-Engine Ecosystem
- **Zero-Tax Short-Context Native Fast Path (`S <= 2048`)**: Bypasses donor-attention LSE merge whenever sequence length fits inside the local window (`0%` LastKV tax on short prompts).
- **H100 `50 MB` L2 Cache Residency (`L2PersistingWindow`)**: Pinning the single shared KV layer inside Hopper's L2 cache delivers **`1.47×–1.49×` faster `B=1` decode** at `16K BF16` (`405.7 → 271.6 us`), **`1.22×–1.26×`** at `32K BF16`, and **`1.43×`** at `32K FP8` (`603.2 → 421.8 us`).
- **Orthogonal `LastKV × MLA` Compression**: Stacks `27L → 1L` shared latent compression with FP8/INT4 quantization (`31,104 → 1,152 B/tok` BF16 [`27×`] → `576 B/tok` FP8 [`54×`] → `336 B/tok` INT4+FP8 [`92.6×`, `336 MiB` @ `1M` tokens]) with **`1.22×` faster `B=1` decode at `32K`**.
- **vLLM `0.36.0` + `TP > 1` Replicated QSA Attention & SGLang PoC**: Live `2× H100` `TP=2` verified serving, auto-detect `lastkv-patch-vllm` CLI, SGLang RadixAttention PoC (`lastkv.integrations.sglang`), and non-2K continuation / refcount stress tests.
- **Dynamic Tool-Schema Pinning (`pinned_full_kv_spans`)**: Optional full-KV span pinning for mid-conversation `<tools>...</tools>` definitions in multi-turn tool-calling workloads.
- **Engine Portability Spec & Golden Parity Suite**: Open `llama.cpp` (GGUF) and Apple Silicon MLX implementation specification plus deterministic `.safetensors` Golden Parity fixtures.
- **Universal `lastkv retrofit` CLI & Hard Facts Documentation**: Auto-detects pure vs. Hybrid GDN/Mamba/SWA HuggingFace models and clarifies dual MIT/base-weight licensing, GPU vs. host-RAM footprint, and RULER evaluation scopes.

---

## [0.1.0] - 2026-12-29

### Added — Initial Unified Open-Source Release
- **Unified PyTorch + Triton 1-Layer Shared KV Library (`lastkv.ops`, `lastkv.nn`, `lastkv.cache`, `lastkv.train`)**: Exact online-softmax LSE merge, multi-zone analytical backward, zero-KV-overhead `DualSubspaceAdapter`, and 3-mode Hopper paged QSA kernels.
- **3D Novel-View Synthesis (`lastkv.models.nvs_3d`)**: `LastKV-NVS` (`24L → 1L`, `24.0×` KV compression, `ZefanCai/LastKV-NVS-DL3DV` & `ZefanCai/LastKV-NVS-Objaverse`).
- **Autoregressive Video Generation (`lastkv.models.video_h3`)**: `LastKV-H3` (`50L → 1L`, `33.12B`, up to `41.0×` KV compression, `TP=1..8`, Hybrid Forcing trainer, `ZefanCai/LastKV-H3`).
- **Language & Multimodal Models (`lastkv.models.llm_base`, `lastkv.models.hf_retrofit`, `lastkv.models.qwen4`, `lastkv.integrations.vllm`)**: From-scratch `RecurrentLastKV` / `FastRecurrentLastKV` and post-training `10L → 1L [L27]` retrofit (`ZefanCai/LastKV-Qwen4-Preview`, `-90.0%` global KV, `1M` BF16 on `1× H100` @ `117.37 tok/s`, `6.0×` `128K` iso-SLO concurrency).
