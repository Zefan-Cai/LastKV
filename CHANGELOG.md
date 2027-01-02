# Changelog

All notable changes to **LastKV** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.3.1] - 2027-01-02

### Added — Apple Silicon MLX Full-Model, Ollama / GGUF v3, Asymmetric `FP8-K / INT4-V` & Roadmap Wave-4
- **Full-Model Apple Silicon MLX Integration (`lastkv.integrations.mlx`, `R07`)**:
  - End-to-end multi-layer `LastKVMLXTransformer`, rollback-safe `BoundedConsumerKVState` (`> 2*C` multi-turn `--think` exact rollback parity), `LastKVMLXSharedCache`, and `retrofit_mlx_lm_model` running natively on `mlx.core` with automatic NumPy CI fallback (`examples/mlx_lastkv/run_mlx_full_model.py`).
  - Realistic unified-memory Apple Silicon capacity planner (`plan_apple_silicon_memory` for `16GB MacBook Air` through `128GB Mac Studio`, showing `dense-9b` jumping `47K → 1M` cap on `16GB` Air with `27.5×` smaller `256K` KV snapshots) and 4-bit/8-bit `mlx_lm.convert` bundle prep (`scripts/convert_lastkv_to_mlx.py`).
- **Ollama & GGUF v3 Integration (`lastkv.integrations.ollama`, `R07` / `R23`)**:
  - Zero-dependency GGUF v3 binary adapter & canonical `<arch>.lastkv.*` metadata exporter/inspector (`lastkv/integrations/ollama/gguf_export.py`), hardware-aware Ollama `Modelfile` builder (`lastkv/integrations/ollama/modelfile.py`), one-command CLI (`scripts/export_ollama_bundle.py`), and end-to-end guide (`docs/OLLAMA_AND_MLX_GUIDE.md`) including `8 GB – 32 GB` consumer GPU tuning (`R26`).
- **GQA-Grouped Tensor-Core `FP8-K / INT4-V` Split-K Decode Kernel (`lastkv.ops.fused_fp8k_int4v_decode`, `R06`)**:
  - Compresses the shared donor KV layer `2,048 → 792 B/tok` (`2.59×` vs `1-KV BF16`, **`25.86×`** vs `10L Full-KV BF16`, `396 MiB` @ `512K`).
  - Verified on `NVIDIA H100 80GB HBM3` (`scripts/bench_fp8k_int4v_h100.py`, `benchmarks/results/roadmap_2026/r06_fp8k_int4v_h100.json`): **`1.4444 ms` vs `1.4931 ms` BF16 SDPA (`1.034×` faster)** at `B=16 × 128K` (`1,150 GB/s`, `max_abs_err <= 1.5e-5`), and **100% flat RoPE needle retrieval across `32K → 512K`** (matching FP32 oracle at every length, `cos = 0.9941–0.9950`).
- **Blackwell (`SM100/SM120`) & CUDA-Graph-Safe 2-Way LSE Merge (`lastkv.ops.lse_merge`, `R04`)**:
  - Added compute-capability-aware Triton tuning (`_select_lse_triton_meta` for `SM100/SM120`, `SM90`, `SM75–86`) and runtime `Q` (non-`tl.constexpr`) for CUDA-Graph capture/replay safety, plus the `(Context × Concurrency)` crossover decision matrix in [`benchmarks/README.md`](benchmarks/README.md#46-asymmetric-fp8-k--int4-v-split-k-decode-r06--operating-envelope-crossover-r04).
- **v1.1 Retrofit Data Mixer, Failure Audit & `TP=2/TP=4` Regression Suites (`R01`, `R09`, `R12`, `R21`, `R24`, `R25`, `R26`)**:
  - Extended `scripts/build_multihop_constraint_retrofit_mix.py` with `double_update_query_first_old`, `aba_rollback_dual_entity`, mixed timestamps, `single_unique_recall` guardrail, and `early_and_dynamic_tool_call` (Turn 0–1 + dynamic schema injection + `pinned_char_spans`).
  - Published 3-seed sanitized LongBench-v2 failure records (`benchmarks/evals/failure_cases_longbench_v2.jsonl`), combinatorial multi-label analyzer (`scripts/analyze_failure_cases_jsonl.py`), and `perfbench kl` `suite_d` bucket/gate auditor (`scripts/audit_perfbench_kl_buckets.py`), plus explicit `suite_d.gate` transparency note in `benchmarks/README.md §4.5`.
  - Added `tests/test_tp2_replicated_qsa.py` (`TP=2` & `TP=4` replicated-KV parity), `tests/test_mlx_ollama_and_roadmap_wave4.py`, `research/ablations/adaptive_chunk_size_ablation.py`, and the **Engine & Community Integrations Matrix** in `README.md`.

---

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
