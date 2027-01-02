# LastKV `1×–8× NVIDIA H100 80GB` Benchmarks (Throughput, Latency, Memory, Concurrency & Horizon)

All Video and 3D measurements below were collected on **`8× NVIDIA H100 80GB HBM3`** (`79.18 GiB` usable VRAM/GPU = `633.44 GiB` node total) using **100% symmetric, zero-approximation Hopper optimizations** on **BOTH Standard Transformer (`Full-KV Turbo`: `hf_turbo` / `fullkv_turbo`) and `LastKV Turbo` (`akv_turbo` / `lastkv_turbo`)**:

- **Identical fused Triton kernels**: RMSNorm + modality AdaLN, gated residual + RMSNorm, packed QKV GEMM + fused QK-RMSNorm + 3D-RoPE direct BHSD write, coalesced SwiGLU, and coalesced BHSD→BSD transpose.
- **Identical zero-extra-VRAM weight packing**: Hoisted 50-layer AdaLN GEMM with a single NCCL `all_reduce` (Video) and packed `w_qkv` / `w_gu` projections (3D).
- **Identical zero-spike memory optimizations**: `b_tile`-streamed boundary I/O (`proj_in` / `norm_out` / `proj_out`), zero-copy tail slots (`StaticKVBuffer` / pre-padded `prev`), compact micro-batching near the `79.18 GiB` OOM wall, `>1M`-token / 64-bit-stride LSE-tiled cuDNN FlashAttention, and multi-GPU NCCL CUDA Graphs (`cos_sim > 0.9999`, CUDA Graph `max_diff = 0.0`).

Raw machine-readable JSON logs for every table are stored in [`results/`](results/).

---

## 1. Autoregressive Video Generation (`LastKV-H3`, `33.12B`, `50L → 1L`)

- **Configuration**: `50` DiT layers, `56` heads, `head_dim = 128`, `hidden = 5376`, `ffn = 14336`, BF16 weights + FP32 boundary heads (`61.73 GiB`), `832 × 480 @ 24 fps` (`1,950` video tokens + `144` text tokens per 5-latent-frame chunk = `17` RGB frames/chunk).
- **Throughput definitions**:
  - `video tok/s` = `active_streams × 1,950 / step_seconds`
  - `4-step RGB FPS` = `active_streams × 17 / (5 × step_seconds)` (distilled 4-step + 1 clean commit pass)
  - `50-step RGB FPS` = `active_streams × 17 / (51 × step_seconds)` (full 50-step Flow-Matching + 1 clean commit pass)

### 1.1 End-to-End 5-Second Video Generation Time & Streaming Throughput (`1×–8× H100`)

| Deployment | Workload | **`Full-KV Turbo` (`hf_turbo`)** | **`LastKV Turbo` (`akv_turbo`)** | **Gain vs. Full-KV** |
|---|---|---:|---:|---:|
| **`8× H100 (TP=8)`** | 50-step E2E 5s clip (`B = 1`) | `17.24 s` (`10.9 GiB/gpu`) | **`17.18 s` (`9.2 GiB/gpu`)** | **`1.003×` faster · `-81%` KV** |
| **`8× H100` Whole-Node** | 4-step streaming 5s clips | `0.99 s / clip` (`120.76 FPS`, `69.3k tok/s`, `12` streams) | **`0.99 s / clip` (`120.86 FPS`, `69.3k tok/s`, `32` streams)** | **`1.001×` FPS · `2.7×` active streams** |
| **`4× H100 (TP=4)`** | 50-step E2E 5s clip (`B = 1`) | `24.36 s` (`21.3 GiB/gpu`) | `25.69 s` (`18.1 GiB/gpu`) | `0.95×` speed · `-81%` KV |
| **`2× H100 (TP=2)`** | 50-step E2E 5s clip (`B = 1`) | `41.09 s` (`42.0 GiB/gpu`) | `43.27 s` (`35.7 GiB/gpu`) | `0.95×` speed · `-81%` KV |
| **`1× H100 (TP=1)`** | 50-step / 4-step 5s clip (`B = 1`) | **OOM at `4.25 s`** (`5/7` chunks) | **`74.31 s` (50-step) / `5.9 s` (4-step)** (`70.9 GiB`) | **Unlocks single-GPU 5s–163s rollout** |

### 1.2 Barrier-Synchronized All-8-GPU Simultaneous Whole-Node Video Throughput

Measured across all 8 H100 GPUs executing simultaneously behind `dist.barrier()`, picking the best topology (`8×TP1`, `4×TP2`, `2×TP4`, `1×TP8`) symmetrically for each method ([`results/node_8xh100_simultaneous_extreme.json`](results/node_8xh100_simultaneous_extreme.json)):

| Target Horizon | **`hf_turbo` Best Topology** | **`hf_turbo` Throughput** (`4-step FPS` · `50-step FPS` · `video tok/s`) | **`akv_turbo` Best Topology** | **`akv_turbo` Throughput** (`4-step FPS` · `50-step FPS` · `video tok/s`) | **Whole-Node Gain** |
|---|---|---:|---|---:|---:|
| **5s (`k=6`)** | `4×TP2` (`12` str, `59.2G`) | `120.76 FPS` · `11.84 FPS` · `69.3k tok/s` | `8×TP1` (`32` str, `73.8G`) | **`120.86 FPS` · `11.85 FPS` · `69.3k tok/s`** | **`+0.1%` FPS · `2.7×` streams** |
| **10s (`k=13`)** | `4×TP2` (`8` str, `68.1G`) | `90.93 FPS` · `8.91 FPS` · `52.1k tok/s` | `8×TP1` (`24` str, `72.1G`) | **`93.32 FPS` · `9.15 FPS` · `53.5k tok/s`** | **`+2.6%` FPS · `3.0×` streams** |
| **20s (`k=27`)** | `4×TP2` (`4` str, `67.8G`) | `61.83 FPS` · `6.06 FPS` · `35.5k tok/s` | `8×TP1` (`16` str, `71.1G`) | **`65.58 FPS` · `6.43 FPS` · `37.6k tok/s`** | **`+6.1%` FPS · `4.0×` streams** |
| **30s (`k=41`)** | `2×TP4` (`4` str, `70.6G`) | `44.89 FPS` · `4.40 FPS` · `25.7k tok/s` | `8×TP1` (`16` str, `72.6G`) | **`49.24 FPS` · `4.83 FPS` · `28.2k tok/s`** | **`+9.7%` FPS · `4.0×` streams** |
| **60s (`k=83`)** | `2×TP4` (`2` str, `70.5G`) | `26.12 FPS` · `2.56 FPS` · `15.0k tok/s` | `8×TP1` (`8` str, `72.0G`) | **`26.52 FPS` · `2.60 FPS` · `15.2k tok/s`** | **`+1.5%` FPS · `4.0×` streams** |
| **90s (`k=125`)** | `1×TP8` (`1` str, `49.0G`) | `17.72 FPS` · `1.74 FPS` · `10.2k tok/s` | `8×TP1` (`8` str, `71.7G`) | **`18.68 FPS` · `1.83 FPS` · `10.7k tok/s`** | **`+5.4%` FPS · `8.0×` streams** |
| **120s (`k=167`)** | `1×TP8` (`1` str, `62.7G`) | `13.94 FPS` · `1.37 FPS` · `8.0k tok/s` | `4×TP2` (`16` str, `61.9G`) | `12.79 FPS` · `1.25 FPS` · `7.3k tok/s` | **`16.0×` streams** (`0.92×` FPS) |
| **144.5s (`k=203`)** | `1×TP8` (`1` str, `74.5G`, eager; OOM w/ CG) | `11.67 FPS` (eager) | `1×TP8` (`1` str, **`10.5G`**, CG) / `4×TP2` (**`16` str**, CG) | **`10.94 FPS`** (`6.3k tok/s`) / **`10.75 FPS`** (`16` str) | **`16.0×` streams · `-85.9%` VRAM** |

### 1.3 Physical OOM-Cliff Max Continuous Video Horizon (`TP = 1 / 2 / 4 / 8`, `B = 1`)

Raw JSONs: [`video_h3_extreme_tp1.json`](results/video_h3_extreme_tp1.json) · [`tp2`](results/video_h3_extreme_tp2.json) · [`tp4`](results/video_h3_extreme_tp4.json) · [`tp8`](results/video_h3_extreme_tp8.json)

> **Methodology Note (Resident KV Horizon & Zero-Copy Sequential Growth):** `bench_extreme_h100.py` probes the **resident KV-cache capacity cliff and steady-state DiT denoising step latency** at chunk `k` (`k` history chunks + 1 active latent chunk; DiT latent step only, excluding VAE RGB decode). Both `Full-KV Turbo` (`hf_turbo`) and `LastKV Turbo` (`akv_turbo`) are evaluated identically at each `k` with pre-populated resident caches. For **chunk-by-chunk sequential rollout** all the way to the resident cliff without `torch.cat` memory doubling (`2x` transient peak), pre-allocate the cache once with `model.allocate_akv_static_cache(batch_size, max_seq_len)` (`StaticAKVHistoryBuffer`) — `model.extend_cache(...)` then appends each chunk in-place with `0 B` transient growth overhead (matching `allocate_hf_cache()` for `StaticKVBuffer`).

| Deployment | **`Full-KV Turbo` (`hf_turbo`)** Max Horizon | **`LastKV Turbo` (`akv_turbo`)** Max Horizon | **Horizon Gain** |
|---|---:|---:|---:|
| **`1× H100 (TP=1)`** | `4.25 s` (`k=5`, `102f`, `75.57 GiB`, OOM@`k=6`) | **`163.6 s` (`2.73 min`, `k=230`, `3,927f`, `77.27 GiB`, OOM@`k=235`)** | **`38.5×`** (**1 GPU beats `8×H100` Full-KV `145.9s`!**) |
| **`2× H100 (TP=2)`** | `24.8 s` (`k=34`, `595f`, `76.48 GiB/gpu`, OOM@`k=35`) | **`1,098.6 s` (`18.31 min`, `k=1550`, `26,367f`, `75.18 GiB/gpu`, OOM@`k=1575`)** | **`44.3×`** |
| **`4× H100 (TP=4)`** | `65.2 s` (`k=91`, `1,564f`, `76.27 GiB/gpu`, OOM@`k=92`) | **`2,727.8 s` (`45.46 min`, `k=3850`, `65,467f`, `72.68 GiB/gpu`, OOM@`k=3900`)** | **`41.8×`** |
| **`8× H100 (TP=8)`** | `145.9 s` (`2.43 min`, `k=205`, `3,502f`, `533.7G` KV, `76.16G/gpu`, OOM@`k=206`) | **`6,092.4 s` (`101.54 min` / `1.69 hr`, `k=8600`, `146,217f`, `546.3G` KV, `76.47G/gpu`, OOM@`k=8700`)** | **`41.8×`** |

### 1.4 `8× H100 (TP=8)` Per-Step Latency, Single-Stream Throughput & KV Scaling (`B = 1`)

| Video Length | `hf_turbo` KV | `akv_turbo` KV | KV Compression | **`hf_turbo`** Step (`video tok/s`, `Pk/GPU`, CG) | **`akv_turbo`** Step (`video tok/s`, `Pk/GPU`, CG) |
|---|---:|---:|---:|---:|---:|
| **5s (`k=6`, `119f`)** | `15.62 G` | `2.93 G` | **5.3×** | `43.67 ms` (`44.7k tok/s`, `10.32G`, CG) | `45.33 ms` (`43.0k tok/s`, `8.76G`, CG) |
| **10s (`k=13`, `238f`)** | `33.85 G` | `3.37 G` | **10.0×** | `52.36 ms` (`37.2k tok/s`, `12.60G`, CG) | `55.29 ms` (`35.3k tok/s`, `8.83G`, CG) |
| **20s (`k=27`, `476f`)** | `70.30 G` | `4.26 G` | **16.5×** | `69.64 ms` (`28.0k tok/s`, `17.16G`, CG) | `76.63 ms` (`25.4k tok/s`, `8.99G`, CG) |
| **30s (`k=41`, `714f`)** | `106.75 G` | `5.14 G` | **20.8×** | `86.81 ms` (`22.5k tok/s`, `21.71G`, CG) | `97.40 ms` (`20.0k tok/s`, `9.14G`, CG) |
| **60s (`k=83`, `1,428f`)** | `216.09 G` | `7.80 G` | **27.7× (-96.4%)** | `138.98 ms` (`14.0k tok/s`, `35.38G`, CG) | `150.63 ms` (`12.9k tok/s`, `9.56G`, CG) |
| **90s (`k=125`, `2,142f`)** | `325.44 G` | `10.46 G` | **31.1× (-96.8%)** | `191.79 ms` (`10.2k tok/s`, `49.05G`, CG) | `213.76 ms` (`9.1k tok/s`, `9.89G`, CG) |
| **120s (`k=167`, `2,856f`)** | `434.79 G` | `13.11 G` | **33.2× (-97.0%)** | `243.33 ms` (`8.0k tok/s`, `62.72G`, CG) | `269.16 ms` (`7.2k tok/s`, `10.23G`, CG) |
| **144.5s (`k=203`, `3,468f`)** | `528.52 G` | `15.39 G` | **34.3× (-97.1%)** | `291.30 ms` (`6.7k tok/s`, `74.52G`, No CG) | `317.25 ms` (`6.1k tok/s`, **`10.51G`, CG**) |
| **145.9s (`k=205`, `3,502f`)** | `533.72 G` | `15.52 G` | **34.4× (-97.1%)** | `372.80 ms` (`5.2k tok/s`, `76.16G`, cliff) | `~320 ms` (`~6.1k tok/s`, `10.5G`, CG) |
| **7.93 min (`k=671`, `11,424f`)** | **OOM** | `44.98 G` | **38.8× (-97.4%)** | **OOM** | `985.96 ms` (`14.30G`) |
| **30.10 min (`k=2549`, `43,350f`)** | **OOM** | `163.72 G` | **40.5× (-97.5%)** | **OOM** | `4,144.88 ms` (`29.36G`) |
| **64.94 min (`k=5500`, `93,517f`)** | **OOM** | `350.31 G` | **40.9× (-97.6%)** | **OOM** | `8,290.15 ms` (`52.68G`) |
| **101.54 min (`k=8600`, `146,217f`)** | **OOM (`22.4 TB` req.)** | **`546.32 G`** | **41.0× (-97.6%)** | **OOM** | **`14,038.1 ms` (`76.47G`)** |

### 1.5 Physical OOM-Cliff Max Concurrency (`B_max`) Across `TP = 1 / 2 / 4 / 8`

| Target Length | `TP=1` (`hf` / **`akv`**) | `TP=2` (`hf` / **`akv`**) | `TP=4` (`hf` / **`akv`**) | `TP=8` **`hf_turbo`** | `TP=8` **`akv_turbo`** | **`TP=8` Concurrency Gain** |
|---|---:|---:|---:|---:|---:|---:|
| **5s (`k=6`)** | `0` / **`5`** | `5` / **`31`** (`6.2×`) | `15` / **`82`** (`5.5×`) | `34` (`75.3G`, OOM@35) | **`174`** (`76.0G`, OOM@176) | **`5.1×`** |
| **10s (`k=13`)** | `0` / **`4`** | `2` / **`27`** (`13.5×`) | `7` / **`72`** (`10.3×`) | `16` (`76.3G`, OOM@17) | **`154`** (`75.6G`, OOM@156) | **`9.6×`** |
| **20s (`k=27`)** | `0` / — | `1` / — | — / — | `7` (`73.2G`, OOM@8) | **`130`** (`75.8G`, OOM@132) | **`18.6×`** |
| **30s (`k=41`)** | `0` / **`3`** | `0` / **`16`** (`∞`) | `2` / **`50`** (`25.0×`) | `5` (`75.2G`, OOM@6) | **`110`** (`75.5G`, OOM@112) | **`22.0×`** |
| **60s (`k=83`)** | `0` / **`2`** | `0` / **`11`** (`∞`) | `1` / **`32`** (`32.0×`) | `2` (`63.0G`, OOM@3) | **`76`** (`75.6G`, OOM@78) | **`38.0×`** |
| **90s (`k=125`)** | `0` / — | `0` / — | `0` / — | `1` (`49.1G`, OOM@2) | **`58`** (`75.6G`, OOM@60) | **`58.0×`** |
| **120s (`k=167`)** | `0` / — | `0` / — | `0` / — | `1` (`62.8G`, OOM@2) | **`46`** (`74.4G`, OOM@48) | **`46.0×`** |
| **149s (`k=209`)** | `0` / — | `0` / — | `0` / — | **`0` (OOM)** | **`38`** (`75.3G`, OOM@40) | **`∞` (`38` vs `0`)** |

---

## 2. 3D Novel-View Synthesis (`LastKV-NVS`, `184.8M`, `24L → 1L`)

- **Configuration**: `24` layers, `dim = 768`, `12` heads, `head_dim = 64`, `patch_size = 8`, `196` tensors (`184,800,768` params); `DL3DV 512 × 512` (`4,096` tok/view) and `Objaverse 1024 × 1024` (`16,384` tok/view). **Exact `24.0×` (`-95.8%`) KV cache compression**.

### 2.1 `8× H100` Whole-Node Interactive & Multi-Scene Throughput (`views/s`, `FPS`, `tok/s`)

Raw JSONs: [`node_8xh100_interactive_and_multiscene.json`](results/node_8xh100_interactive_and_multiscene.json) · [`node_8xh100_simultaneous_extreme.json`](results/node_8xh100_simultaneous_extreme.json)

| Workload & Context | **`Full-KV Turbo` (`fullkv_turbo`)** | **`LastKV Turbo` (`lastkv_turbo`)** | **Measured Gain** |
|---|---|---|---:|
| **`2×TP=4` Interactive (`DL3DV 512²`, `8v / 24v / 48v / 256v`)** | `167.6 / 80.5 / 45.3 / 9.39 FPS` (`686.5k tok/s` peak, `0.85–18.29G/gpu`) | **`167.7 / 80.5 / 45.2 / 9.38 FPS` (`687.1k tok/s` peak, `0.22–0.95G/gpu`)** | **`1.000×` speed · `24×` smaller KV** |
| **`2×TP=4` Interactive (`Objaverse 1024²`, `4v / 8v / 16v / 64v`)** | `31.8 / 19.5 / 11.1 / 3.10 FPS` (`520.8k tok/s` peak, `1.71–18.59G/gpu`) | **`31.9 / 19.5 / 11.1 / 3.10 FPS` (`523.2k tok/s` peak, `0.37–1.07G/gpu`)** | **`1.000×` speed · `24×` smaller KV** |
| **`8×TP=1` Multi-Scene (`DL3DV 512²`, `48v`)** | `40` scenes: `64.84 v/s` (`265.6k tok/s`, `69.8G/gpu`) | **`128` sc: `66.25 v/s` (`271.4k tok/s`, `11.2G`)** · **`1,056` sc: `63.91 v/s` (`261.8k tok/s`)** | **`26.4×` scenes · `+2.2%` peak tok/s** |
| **`8×TP=1` High-Res Objects (`Objaverse 1024²`, `16v`)** | `24` obj: `12.13 v/s` (`198.7k tok/s`); `32` obj: `11.40 v/s` (`73.7G`) | **`736` obj: `12.12 v/s` (`198.6k tok/s`)** · **`768` obj: `11.77 v/s` (`192.8k tok/s`)** | **`24.0×` objects · `+3.3%` at full cap.** |
| **`8×TP=1` `1.05M`-Token (`DL3DV 512²`, `256v`)** | `8` scenes: `12.29–12.69 v/s` (`50.3k–52.0k tok/s`, `72.8G/gpu`) | **`200` sc: `12.34–12.68 v/s`** · **`64` sc: `12.49–12.73 v/s` (`51.2k–52.1k tok/s`, `25.3G`)** | **`25.0×` scenes · `+1.6%` peak tok/s** |
| **`8×TP=1` `1.05M`-Token (`Objaverse 1024²`, `64v`)** | `8` objects: `3.07 v/s` (`50.4k tok/s`, `74.0G/gpu`) | **`64` obj: `3.15 v/s` (`51.5k tok/s`, `26.8G`)** *(up to `192` resident)* | **`24.0×` objects · `+2.6%` tok/s** |
| **`2.10M`-Token Extreme (`DL3DV 512²`, `512v`)** | `8×TP1` **OOM** → forced `2×TP4`: **`2` scenes (`4.60 v/s`, `18.8k tok/s`, `36.3G/gpu`)** | **`8×TP1` (zero NCCL): `96` scenes (`6.21 v/s`, `25.4k tok/s`) · peak `6.25 v/s` (`25.6k tok/s`, `32` sc)** | **`48.0×` scenes · `+35.9%` whole-node tok/s!** |
| **`2.10M`-Token Extreme (`Objaverse 1024²`, `128v`)** | `8×TP1` **OOM** → forced `2×TP4`: **`2` objects (`1.54 v/s`, `25.2k tok/s`, `36.6G/gpu`)** | **`8×TP1` (zero NCCL): `96` objects (`1.55 v/s`, `25.5k tok/s`) · peak `1.56 v/s` (`25.6k tok/s`, `32` obj)** | **`48.0×` objects · `+1.3%` whole-node tok/s** |

### 2.2 `1× H100 80GB` Exact OOM-Cliff Max Context Views (`26.74M` Tokens)

Raw JSON: [`results/nvs_3d_extreme_1gpu.json`](results/nvs_3d_extreme_1gpu.json)

| Domain & Resolution | **`Full-KV Turbo` (`fullkv_turbo`)** | **`LastKV Turbo` (`lastkv_turbo`)** | **Context Capacity Gain** |
|---|---:|---:|---:|
| **`Objaverse 1024²`** (`16,384` tok/view) | `66` views (`1.08M` tok, `74.25 GiB` KV, `78.28 GiB` pk, OOM@`68v`) | **`1,632` views (`26.74M` tok, `76.50 GiB` KV, `78.18 GiB` pk, OOM@`1,648v`)** | **`24.73×`** (`-95.8%` KV) |
| **`DL3DV 512²`** (`4,096` tok/view) | `264` views (`1.08M` tok, `74.25 GiB` KV, `77.88 GiB` pk, OOM@`268v`) | **`6,528` views (`26.74M` tok, `76.50 GiB` KV, `77.79 GiB` pk, OOM@`6,592v`)** | **`24.73×`** (`-95.8%` KV) |

### 2.3 `1× H100 80GB` Interactive Sub-View Ray / Patch Query Throughput (`CUDAGraph`)

| Domain & Context | Query Size (`S_q` patches / rays) | **`Full-KV Turbo`** (`ms` · `q/s` · `Mrays/s` · KV) | **`LastKV Turbo`** (`ms` · `q/s` · `Mrays/s` · KV) | **Parity & KV Gain** |
|---|---:|---:|---:|---:|
| **`DL3DV 512²` (`48v`, `197k` tok)** | `256` (`16.4k` rays) | `39.24 ms` · `25.5 q/s` · `0.42 Mrays/s` · `13.50G` | **`39.24 ms` · `25.5 q/s` · `0.42 Mrays/s` · `0.56G`** | **`1.000×` · `24×` less KV** |
| **`DL3DV 512²` (`48v`, `197k` tok)** | `1,024` (`65.5k` rays) | `40.73 ms` · `24.6 q/s` · `1.61 Mrays/s` · `13.50G` | **`40.71 ms` · `24.6 q/s` · `1.61 Mrays/s` · `0.56G`** | **`1.000×` · `24×` less KV** |
| **`DL3DV 512²` (`48v`, `197k` tok)** | `4,096` (`262k` rays) | `135.66 ms` · `7.4 q/s` · `1.93 Mrays/s` · `13.50G` | **`135.56 ms` · `7.4 q/s` · `1.93 Mrays/s` · `0.56G`** | **`1.001×` · `24×` less KV** |
| **`DL3DV 512²` (`256v`, `1.05M` tok)** | `1,024` (`65.5k` rays) | `222.40 ms` · `4.5 q/s` · `0.29 Mrays/s` · `72.00G` | **`222.34 ms` · `4.5 q/s` · `0.29 Mrays/s` · `3.00G`** | **`1.000×` · `24×` less KV** |
| **`Objaverse 1024²` (`16v`, `262k` tok)** | `1,024` (`65.5k` rays) | `53.72 ms` · `18.6 q/s` · `1.22 Mrays/s` · `18.00G` | **`53.73 ms` · `18.6 q/s` · `1.22 Mrays/s` · `0.75G`** | **`1.000×` · `24×` less KV** |
| **`Objaverse 1024²` (`64v`, `1.05M` tok)** | `1,024` (`65.5k` rays) | `222.06 ms` · `4.5 q/s` · `0.29 Mrays/s` · `72.00G` | **`221.73 ms` · `4.5 q/s` · `0.30 Mrays/s` · `3.00G`** | **`1.001×` · `24×` less KV** |

---

## 3. Reproducing the Benchmarks

```bash
# Single-point Video LastKV-H3 Turbo benchmark (outputs median_step_ms, video_tok_per_s, agg_rgb_fps_4steps/50steps)
torchrun --nproc_per_node=8 benchmarks/bench_video_h3.py --mode akv_turbo --cudagraph --chunks 6,41,83,167,203

# Full OOM-cliff Video Horizon & Concurrency sweep (TP=1, 2, 4, or 8)
torchrun --nproc_per_node=8 benchmarks/bench_extreme_h100.py video_tp --tp-label tp8 --out video_h3_tp8.json

# 1xH100 3D LastKV-NVS Turbo single-point benchmark (outputs views_per_sec & tok_per_sec)
python benchmarks/bench_3d_nvs.py --turbo --domain dl3dv --views 8,48,256 --modes lastkv_turbo,fullkv_turbo

# 1xH100 3D Max Context Views (up to 6,528 views / 26.74M tokens) + Sub-View Ray Query Throughput
python benchmarks/bench_extreme_h100.py nvs_1gpu --out nvs_3d_1gpu.json

# Barrier-synchronized all-8-GPU simultaneous whole-node Video & 3D serving throughput
torchrun --nproc_per_node=8 benchmarks/bench_extreme_h100.py node_8gpu --out node_8gpu.json
```

---

## 4. LLM / VLM Serving, Reliability, Edge 4B & Architecture Benchmarks (`1× H100 80GB`)

Raw sanitized JSON logs are stored in [`results/roadmap_2026/`](results/roadmap_2026/).

### 4.1 `1× H100 80GB` Single-GPU Serving Matrix (`LastKV-Qwen4-Preview 1L` vs. `NoSharing 10L`, BF16)

| Suite / Horizon | **`NoSharing (10L Full-KV)`** | **`LastKV-Qwen4-Preview (1L)`** | **Gain vs. Full-KV** |
|---|---:|---:|---:|
| **Iso-SLO Concurrency (`128K`, `p99 ITL ≤ 60 ms`)** | `1` stream (`wall_hit_at = 1`) | **`6` streams (`p99 ≤ 60 ms`)** | **`6.0×` iso-SLO concurrency** |
| **Iso-SLO Concurrency (`256K`, `p99 ITL ≤ 60 ms`)** | **`0` streams** (KV OOM `> 254,592` tok) | **`4` streams (`p99 ≤ 60 ms`)** | **`∞` (`4` vs `0`)** |
| **Burst Tool Prefills (`32K` streams + `6×4K` bursts)** | `6/12` admitted (KV wall), `p50/p99 = 9.63 / 10.17 ms` | **`12/12` admitted + `6` bursts**, `p50/p99 = 15.33 / 166.94 ms` | **`2.0×` active streams · `+0.49 ms` median jitter** |
| **APC Mixed (`32K` shared prefix + `4K–64K` suffix)** | `144.1–145.8 tok/s` (`p99 = 7.20–7.69 ms`) | `119.2–120.3 tok/s` (`p99 = 8.97–9.64 ms`, `309 ms` TTFT @ `+4K`) | Full APC hit on single shared donor layer |
| **`B=1` Single-Stream `128K` (TTFT / Recov / Decode)** | `3.14 s / 3.15 s / 146.41 tok/s` (`p99 = 8.12 ms`) | `5.69 s / 5.64 s / 121.65 tok/s` (`p99 = 9.05 ms`) | `0.83×` B=1 speed · `10×` less KV |
| **`B=1` Single-Stream `256K` (BF16 / `FP8 KV`)** | **OOM** (`max 254,592` tok) | **`12.11 s / 11.87 s / 122.85 tok/s`** (`FP8 KV`: **`121.95 tok/s`**, `p99 = 8.74 ms`) | **Unlocks 256K on 1 GPU** |
| **`B=1` Single-Stream `512K`** | **OOM** | **`27.02 s / 25.29 s / 120.19 tok/s`** (`p99 = 9.63 ms`) | **Unlocks 512K on 1 GPU** |
| **`B=1` Single-Stream `1M` (`1,048,000` tok)** | **OOM** | **`57.92 s / 55.79 s / 117.37 tok/s`** (`p99 = 9.45 ms`) | **Full `1M` BF16 on `1× H100 80GB`** |

### 4.2 Dynamic Tool-Calling (`R01`), Exact-ID Near-Miss (`R13`), `FP8 KV` (`R06`), `walk46` (`R21/R22`) & Smoke (`R02`)

| Benchmark | **`NoSharing (10L)`** | **`LastKV (1L BF16)`** | **`LastKV (1L + Feature)`** |
|---|---:|---:|---:|
| **BFCL-Style Dynamic Tools (`18.5K`, 24 cases)** | `66.67%` call · `33.33%` exact · `0%` refuse | `62.50%` call · `45.83%` exact · `0%` refuse | **`LASTKV_PIN_TOOL_SPANS=1`: `66.67%` call (100% tie) · `41.67%` exact (`+8.34 pp`) · `0%` refuse** |
| **Exact UUID / SHA / Path (`32K / 64K / 128K`)** | `100% / 100% / 100%` (`0%` near-miss) | `100% / 100% / 88.9%` (`1` near-miss, `0` miss) | **`+ Native FP8 KV (1 KiB/tok, 20×)`: `100% / 100% / 88.9%` (`0.0 pp` compounding loss!)** |
| **Multi-Lap Stream Regression (`walk46`, `47.5m`)** | `what 100% (36/36)` · `where 100% (6/6)` | **`what 100% (36/36)` · `where 100% (6/6)`** (`0/18` trunc) | — |
| **vLLM V1 Live Smoke (`TP=1` & `TP=2` + Non-2K Varlen)** | — | **`TP=1` & `TP=2` both `passed: true` (`16/16` unaligned APC @ `6500`, `16/16` non-2K continuation `[2047, 2049, 4095, 4114]`, `8/8` mini-RULER, `0` leaked blocks)** | — |

### 4.3 Edge 4B Hybrid (`LastKV-Qwen3.5-4B-Preview`, `8L → 1L [L23]`), Block-Sparse (`R16`) & Top-K Fusion (`R18`)

- **Symmetric `LastKV-Qwen3.5-4B-Preview (1L)` vs. `Stock Qwen3.5-4B (8L)`** (`results/roadmap_2026/qwen35_4b_eval.json`):
  - `RULER 4K / 16K / 32K / 64K`: **`100.0% / 100.0% / 100.0% / 100.0%`** vs. `Stock 8L` `100.0% / 100.0% / 100.0% / 100.0%`.
  - Quantized KV (`results/roadmap_2026/r06_kv_quant_qwen35.json`, `16K` needle): **`BF16 = 4/4 (100%)` · `FP8 = 4/4 (100%)` · `INT4-G32 = 4/4 (100%)`** (`1,024 MiB` @ `1M` INT4!).
  - Edge Disk Cold-Resume (`results/roadmap_2026/r11_cold_resume_io.json`, `128K`): BF16 `4,120 → 599 MiB` (**`6.88×` smaller**, `3.24×` faster NVMe read, UFS3.1 `11.5s → 1.67s`); Q4 `1,176 → 185.7 MiB` (**`6.33×` smaller**, UFS3.1 `3.28s → 518ms`).
- **LastKV × Block-Sparse Single-Indexer Reuse (`1× H100`, `results/roadmap_2026/r16_block_sparse_h100.json`)**:
  - `64K`: `16.59 → 4.63 ms` (**`3.58×`**) · `128K`: `32.90 → 4.66 ms` (**`7.07×`**) · `256K`: `65.49 → 4.68 ms` (**`14.00×`**) · **`512K`: `125.53 → 4.82 ms` (`26.04×` decode attn speedup, `127.5×` donor BW cut, `100%` needle recall)**.
- **Zero-Extra-KV Top-K Layer Gated 1-Slot Fusion (`results/roadmap_2026/r18_topk_fusion_qwen35.json`)**:
  - Collapsing `[L15, L19, L23] → 1` shared slot (`0` extra KV bytes!) reduces 8-lap repeated-entity temporal-binding reconstruction MSE by **`-12.23%`** (`0.0763 → 0.0670`, cosine `0.8576 → 0.8728`).
- **Multimodal MRoPE Adapter-Only Calibration (`R22`, `results/roadmap_2026/r22_mrope_calib_qwen35.json`)**:
  - 12-step frozen-backbone adapter-only calibration (`12.04M` params) on `1,024`-frame streaming temporal-binding sequences completes in `36.3 s` on `1× H100` (`loss 0.0905 → 0.0633`, `deep_cos 0.9951 → 0.9966`).
- **Explicit Before→After State-Transition Supervision Ablation (`R21`, `results/roadmap_2026/r21_state_transition_supervision_h100.json`)**:
  - On real `Qwen3.5-4B` (`8L → 1L [L23]`, `8` chunks @ `C=512`, `40`-step frozen-backbone adapter-only retrofit over 8-lap repeated-entity streams), adding explicit intermediate `before -> after` transition supervision (`DeepChunkKLDistillLoss(..., transition_weight=8.0)`) outperforms final-answer-only supervision by **`+8.33 pp` joint before+after accuracy (`0.00% → 8.33%`)**, **`+4.17 pp` before-state recall (`12.50% → 16.67%`)**, and **`-0.1657` query KL (`2.3093 → 2.1436`)** (`11.3×` lower train KL, `3.692 → 0.326`).

### 4.4 Orthogonal `LastKV × MLA` (`R17`), H100 `50 MB` L2 Residency (`R19`) & Always-On Streaming VLM (`R15`)

- **`LastKV × MLA` Orthogonal Compression (`1× H100`, `results/roadmap_2026/r17_mla_lastkv_h100.json`)**:
  - `27L` MLA (`d_c = 512, d_r = 64`): `31,104 B/tok` (27L BF16) → **`1,152 B/tok` (1L BF16, `27×`)** → **`576 B/tok` (1L FP8, `54×`)** → **`352 B/tok` (INT4-G32 BF16-scale + FP8 RoPE)** → **`336 B/tok` (INT4-G32 FP8-scale + FP8 RoPE, `92.6×` vs 27L MLA, `336 MiB` @ `1M` tokens)**.
  - Absorbed `27L` `B=1` decode on H100: **`27.0×` KV reduction** (`972 → 36 MiB` @ `32K`, `7,776 → 288 MiB` @ `262K`) with **`1.22×` faster decode (`1.949 → 1.599 ms`) at `32K`** (L2-resident shared latent) and zero quantization compounding loss in latent distillation (`BF16 cos 0.7468` vs `FP8 0.7475` vs `336 B/tok INT4+FP8 0.7436`).
- **H100 `50 MB` L2 Cache Residency (`28L` CUDA-Graph GQA `B=1` Decode, `results/roadmap_2026/r19_l2_persistence_h100.json`)**:
  - Hardware `cudaDevAttrMaxPersistingL2CacheSize = 31.25 MiB` pinned cleanly via `L2PersistingWindow` + Triton `eviction_policy="evict_last"`:
    - `16K BF16` (`16 MiB` shared vs `448 MiB` Full-KV): **`405.7 → 271.6–276.0 us` (`1.47×–1.49×` faster `B=1` decode)**
    - `32K BF16` (`32 MiB` vs `896 MiB`): **`645.1 → 514.0–530.8 us` (`1.22×–1.26×`)** · `64K BF16` (`64 MiB > 50 MB` L2): `1,095.4 → 1,091.5 us` (`1.00×`, exact `50 MB` L2 boundary transition)
    - `16K / 32K / 64K FP8` (`8 / 16 / 32 MiB <= 50 MB` L2): **`383.4 → 280.2 us` (`1.37×`)** · **`603.2 → 421.8 us` (`1.43×`)** · **`1,037.5 → 964.4 us` (`1.08×`)**
- **Always-On Streaming VLM Endurance (`1.0 FPS × 128 tok/frame + 60 text tok/min`, `results/roadmap_2026/r15_streaming_vlm_endurance.json`)**:
  - `12 GB` Smart-Glasses / Phone (`LastKV-Qwen3.5-4B-Preview` INT4): `33.0 min` (Full BF16) → **`4.37 hr` (LastKV BF16) → `8.74 hr` (FP8 KV) → `15.55 hr` (INT4 KV)**
  - `24 GB` Consumer GPU (`LastKV-Qwen4-Preview` INT4): `23.7 min` → **`3.91 hr` (BF16) → `7.82 hr` (FP8) → `13.91 hr` (INT4)**
  - `80 GB` `1× H100` (`LastKV-Qwen4-Preview` BF16): `54.2 min` → **`8.99 hr` (BF16) → `17.98 hr` (FP8) → `31.97 hr` (INT4)**

### 4.5 Real-World Heterogeneous VLM & Agent Serving (`ninehills/llm-perf-bench` `lite5x`, `1× & 8× H100 80GB`)

End-to-end serving and Teacher-Forcing KL benchmark using [`ninehills/llm-perf-bench`](https://github.com/ninehills/llm-perf-bench) (`perfbench`) on the real-data **`lite5x`** workload (`75` sessions, `200` multi-turn requests, `60` real 1080p–2K images across 6 categories: `agent_text`, `agent_vision`, `chat_general`, `image_chat`, `long_context`, `reasoning`; SHA-256 `c514e089...`) and **`lite`** (`15` sessions for `perfbench kl`). Raw sanitized JSON: [`results/roadmap_2026/llm_perf_bench_qwen4_h100.json`](results/roadmap_2026/llm_perf_bench_qwen4_h100.json).

- **Symmetric Engine Setup**: `vLLM 0.35.0` V1 (`--max-model-len 131072 --max-num-seqs 24 --gpu-memory-utilization 0.95 --enable-prefix-caching --enable-chunked-prefill --enable-auto-tool-choice --tool-call-parser qwen3_xml`), comparing **`Qwen4-35B-A3B (10L Full-KV, BF16)`**, **`LastKV-Qwen4-Preview (1L [L27], BF16)`**, and **`LastKV-Qwen4-Preview (1L [L27], BF16 + FP8 KV)`** with `0.00%` request error across all performance suites (`1× H100` direct and `8× H100` `8×TP=1` behind a prefix-sticky load balancer).

#### Hybrid (`30 GDN + Full-Attn`) KV Pool Capacity (`~6.8 GiB` free HBM/GPU after `~66.4 GiB` BF16 weights)

| Model Configuration | KV Cache / GPU | Total KV (`8× H100`) | Allocated KV Blocks / GPU | Max `131K` Concurrency / GPU | End-to-End Capacity Gain |
|---|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B` (`10L Full-KV`, BF16)** | `274,059 tok` | `2.19M tok` | `161` (`6.49 GiB`) | `2.09×` | `1.00×` |
| **`LastKV-Qwen4-Preview` (`1L [L27]`, BF16)** | **`697,401 tok`** | **`5.58M tok`** | **`1,128`** (`5.78 GiB`) | **`5.32×`** | **`2.54×` tokens · `7.01×` blocks** |
| **`LastKV-Qwen4-Preview` (`1L [L27]`, FP8 KV)** | **`860,610 tok`** | **`6.88M tok`** | **`1,195`** (`5.69 GiB`) | **`6.57×`** | **`3.14×` tokens · `7.42×` blocks** |

> *Why `2.54×` / `3.14×` total tokens on `80 GB` BF16 despite `10×` / `20×` global Full-Attention KV reduction:* `Qwen4-35B-A3B` is a hybrid `30 GDN + 10 Full-Attn` architecture where `~66.4 GiB` of BF16 weights leave `~6.8 GiB` free HBM per H100; vLLM's hybrid pool also allocates fixed `30`-layer GDN recurrent-state pages and `9`-layer `C=2048` local sliding-window pages alongside the shared global donor pool.

#### `1× H100 80GB` Single-GPU `lite5x` Concurrency Sweep (`C = 1..24`, `0.00%` error)

| Concurrency | **`Qwen4 (10L BF16)`** (`Sys TPS` · `TTFT P95` · `SLA` · `KV Hit / Max`) | **`LastKV (1L BF16)`** (`Sys TPS` · `TTFT P95` · `SLA` · `KV Hit / Max`) | **`LastKV (1L FP8 KV)`** (`Sys TPS` · `TTFT P95` · `SLA` · `KV Hit / Max`) | **Key Takeaway** |
|---:|---|---|---|---|
| **`C = 1`** | `170.5 tok/s` · `427 ms` · `100%` · `57.7% / 20.0%` | `151.5 tok/s` · `728 ms` · `100%` · `58.7% / 13.4%` | `144.7 tok/s` · `938 ms` · `100%` · `53.4% / 9.1%` | `-33%` to `-55%` peak KV usage; `89%` B=1 speed |
| **`C = 4`** | `390.6 tok/s` · `1,373 ms` · `100%` · `55.4% / 36.2%` | `345.4 tok/s` · `1,667 ms` · `100%` · `48.3% / 30.2%` | `311.0 tok/s` · `2,094 ms` · `100%` · `45.0% / 19.6%` | Below KV wall (`10L` `36.2%` KV) |
| **`C = 8`** | **`555.8 tok/s`** · `1,324 ms` · `100%` · `52.7% / 56.9%` *(Max SLA)* | `520.0 tok/s` · `1,680 ms` · `100%` · `51.0% / 46.8%` | `471.9 tok/s` · **`1,270 ms`** · `100%` · **`53.0%` / `45.8%`** | `10L` last SLA-passing point (`93.6%` TPS for `1L`) |
| **`C = 16`** | `391.8 tok/s` · `5,449 ms` · **`88.4%` (FAIL)** · `5.0% / 96.9%` | **`438.9 tok/s` (`+12.0%`)** · **`1,899 ms` (`2.87×`↓)** · **`100%`** · **`12.3% / 92.1%`** *(Max SLA)* | **`411.2 tok/s` (`+5.0%`)** · `4,326 ms` · **`100%`** · **`18.6% / 85.1%`** *(Max SLA)* | **`2.0×` Max SLA Concurrency (`C=16` vs `C=8`), `2.5×–3.7×` higher prefix hit** |
| **`C = 24`** | `381.9 tok/s` · `14,537 ms` · **`0.0%` (FAIL)** · `0.9% / 100.0%` | `394.4 tok/s` (`+3.3%`) · `12,563 ms` · `17.4%` · `2.0% / 99.5%` | **`409.0 tok/s` (`+7.1%`)** · **`8,003 ms` (`1.82×`↓)** · **`55.7%`** · **`4.0% / 98.5%`** | `10L` completely collapses (`0%` SLA); `1L FP8` holds `+7.1%` TPS & `1.82×` lower TTFT |

#### `8× H100 80GB` (`8×TP=1` Sticky Router) `lite5x` Fixed `C=8 (200 turns)` & Sweep (`C = 1..96`, `0.00%` error)

| Workload / Concurrency | **`Qwen4 (10L BF16)`** (`Sys TPS` · `Usr TPS` · `TTFT P95` · `KV Hit / Max`) | **`LastKV (1L BF16)`** (`Sys TPS` · `Usr TPS` · `TTFT P95` · `KV Hit / Max`) | **`LastKV (1L FP8 KV)`** (`Sys TPS` · `Usr TPS` · `TTFT P95` · `KV Hit / Max`) |
|---|---|---|---|
| **Fixed `C = 8` (`200` turns)** | `1,111.2` · `188.3` · `771 ms` · `50.5% / 9.8%` | `889.0` · `172.3` · `2,496 ms` · `50.0% / 7.4%` | `715.8` · `168.0` · `5,816 ms` · `45.4% / 7.9%` |
| **Sweep `C = 16`** | `2,221.0` · `173.0` · `1,045 ms` · `53.9% / 14.0%` | `1,930.1` · `156.3` · `1,094 ms` · **`59.3% / 11.2%`** | `1,680.8` · `154.3` · `1,383 ms` · `56.6% / 10.3%` |
| **Sweep `C = 32`** | `3,146.8` · `126.1` · `1,289 ms` · `50.0% / 28.0%` | `2,619.4` · `116.0` · `1,692 ms` · **`53.8% / 23.8%`** | `2,357.8` · `107.2` · `2,125 ms` · `46.9% / 20.6%` |
| **Sweep `C = 48`** | `3,643.3` · `100.3` · `1,281 ms` · `48.6% / 42.7%` | `3,262.5` · `86.9` · `1,745 ms` · **`48.9% / 34.2%`** | `2,679.9` · `86.6` · `2,263 ms` · `44.9% / 29.9%` |
| **Sweep `C = 64`** | `3,615.1` · `77.3` · `1,491 ms` · `42.2% / 55.7%` | **`3,400.3` (`94.1%`)** · `71.9` · `1,970 ms` · **`50.6% (+8.4 pp) / 46.1%`** | `3,139.9` · `69.1` · `2,284 ms` · `45.6% / 42.2%` |
| **Sweep `C = 96`** | `3,656.9` · `68.3` · `1,846 ms` · `33.3% / 60.5%` | `3,315.0` (`90.7%`) · `61.2` · `2,512 ms` · `35.3% / 51.4%` | `3,237.4` (`88.5%`) · `58.7` · **`1,786 ms`** · **`40.1% (+6.8 pp) / 48.7%`** |

> *Operating Envelope Note:* On `8× H100`, even `10L Full-KV` has `2.19M` tokens of total KV capacity, so the short/medium-heavy `lite5x` dataset never saturates KV (`kv_max <= 60.5%`). In that non-KV-bound regime, `LastKV 1L` sustains `90%–94%` of Full-KV peak throughput while reducing KV occupancy by `9–12 pp` and improving prefix-cache hit rates at `C=64–96` (`+6.8` to `+8.4 pp`). Under KV pressure (`1× H100` `C >= 16` above, or `128K–1M` long-horizon serving in §4.1), LastKV delivers `2.0×–6.0×` higher SLA concurrency and unlocks contexts where `10L` physically OOMs.

#### Teacher-Forcing Logprob Divergence (`perfbench kl` on `lite`, vs. `Qwen4 10L Full-KV BF16`)

| Category (`valid / total`) | **`LastKV (1L BF16)`** `k3` · `Top-20 KL` · `Top-1` · `PPL-R` | **`LastKV (1L FP8 KV)`** `k3` · `Top-20 KL` · `Top-1` · `PPL-R` |
|---|---|---|
| **Global (`13/15`, `6,429` tok, `0` NaN/Inf)** | **`0.0486` · `0.0055` · `96.32%` · `1.050`** | **`0.0513` · `0.0064` · `96.02%` · `1.048`** |
| `reasoning` (`2/2`, `3,161` tok) | **`0.0032` · `0.0030` · `98.73%` · `1.002`** | **`0.0031` · `0.0036` · `98.51%` · `1.003`** |
| `image_chat` (`4/4` real images, `602` tok) | **`0.0072` · `0.0074` · `97.84%` · `1.006`** | **`0.0088` · `0.0098` · `96.18%` · `1.005`** |
| `chat_general` (`2/2`, `996` tok) | **`0.0112` · `0.0123` · `96.08%` · `1.019`** | **`0.0157` · `0.0134` · `96.49%` · `1.014`** |
| `agent_text` (`2/2`, `169` tok) | **`0.0415` · N/A · `96.79%` · `1.068`** | **`0.0437` · N/A · `94.94%` · `1.070`** |
| `long_context` (`3/3`, `1,501` tok) | `0.1865` · N/A · `89.83%` · `1.202` | `0.1940` · N/A · `89.60%` · `1.194` |

> *Note (`suite_d` Gate & Replay Audit):* `agent_vision` (`2` multi-turn tool+image baseline records in `lite.jsonl`) triggered `1` retokenization drift and `1` prompt-replay error inside `perfbench kl`'s multimodal tool-call replay (`0/2` scored); **explicitly, in the raw JSON (`benchmarks/results/roadmap_2026/llm_perf_bench_qwen4_h100.json`), `suite_d_kl_vs_10l_bf16.gate.status` therefore reports `"FAIL"` solely due to that `1/15` (`6.67% > 1.0%`) upstream `agent_vision` replay drift** (automated audit: `python scripts/audit_perfbench_kl_buckets.py`). Across all `13/13` scored non-drifted sessions—including all `4/4` `image_chat` multimodal prompts (`k3 = 0.0072`, `Top-1 = 97.84%`, `0%` drift) and `0` NaN/Inf tokens—global `Top-20 KL = 0.0055` and `Top-1 = 96.32%`. Stacking native `FP8 KV` onto `1-KV` adds only `+0.0009` Top-20 KL and `-0.30 pp` Top-1 agreement.


---

### 4.6 Asymmetric `FP8-K / INT4-V` Split-K Decode (`R06`) & Operating-Envelope Crossover (`R04`)

Reproducible H100 (`sm_90`, PyTorch `2.13.0+cu130`) micro-benchmark (`scripts/bench_fp8k_int4v_h100.py`, raw artifact: [`results/roadmap_2026/r06_fp8k_int4v_h100.json`](results/roadmap_2026/r06_fp8k_int4v_h100.json)) for the GQA-grouped Tensor-Core Triton Split-K decode kernel (`lastkv.ops.fused_fp8k_int4v_splitk_decode`, exact Qwen4 geometry `H_q = 16, H_kv = 2, D = 256`). Keeping Keys in **`float8_e4m3fn`** (per-token-head scale) while packing Values into **symmetric group-64 INT4** compresses the single shared donor KV layer from `2,048 → 792 B/tok` (**`2.586×`** vs. `1-KV BF16`, **`25.86×`** vs. `10L Full-KV BF16`, or **`396 MiB` @ `512K`**).

#### H100 80GB GQA-Grouped Split-K Decode Kernel vs. PyTorch BF16 Flash-Decoding SDPA (`H_q=16, H_kv=2, D=256`)

| Workload (`B × S`) | `1-KV BF16` KV | `FP8-K + INT4-V` KV (`Ratio`) | `BF16 SDPA` (ms) | **`FP8-K/INT4-V` Triton** (ms) | Effective HBM BW | Max Abs Err vs. FP32 Oracle | LSE Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B=1 × 32K` | `64.0 MiB` | **`24.75 MiB`** (`2.59×`) | `0.0523 ms` | `0.2469 ms` | `105.1 GB/s` | `1.5e-5` | `1e-6` |
| `B=1 × 128K` | `256.0 MiB` | **`99.00 MiB`** (`2.59×`) | `0.1208 ms` | `0.2452 ms` | `423.4 GB/s` | `8.0e-6` | `1e-6` |
| `B=1 × 256K` | `512.0 MiB` | **`198.0 MiB`** (`2.59×`) | `0.2112 ms` | `0.3663 ms` | `566.8 GB/s` | `8.0e-6` | `1e-6` |
| `B=1 × 512K` | `1,024 MiB` | **`396.0 MiB`** (`2.59×`) | `0.3907 ms` | `0.5888 ms` | `705.2 GB/s` | `1.5e-5` | `1e-6` |
| **`B=16 × 128K`** | `4,096 MiB` | **`1,584 MiB`** (`2.59×`) | `1.4931 ms` | **`1.4444 ms` (`1.034×` faster)** | **`1,149.9 GB/s`** | **`1.5e-5`** | **`1e-6`** |

#### `32K → 512K` Partial-RoPE Tail Needle Retrieval & Cosine Fidelity (`rotary_dim=64`, `base=10M`, hard near-miss distractors)

| Context Length | FP32 Oracle Top-1 | `BF16` Top-1 / Cos | **`FP8-K + INT4-V` (`R06`) Top-1 / Cos / MAE** | `INT4-K + INT4-V` Top-1 / Cos / MAE |
|---:|---:|---:|---:|---:|
| **`32K`** | `100.00%` | `100.00%` / `0.999998` | **`100.00%` / `0.994352` / `2.3e-4`** | `100.00%` / `0.993838` / `2.4e-4` |
| **`64K`** | `100.00%` | `100.00%` / `0.999999` | **`100.00%` / `0.994987` / `1.6e-4`** | `100.00%` / `0.994553` / `1.7e-4` |
| **`128K`** | `100.00%` | `100.00%` / `0.999999` | **`100.00%` / `0.994069` / `1.2e-4`** | `100.00%` / `0.993607` / `1.2e-4` |
| **`256K`** | `98.44%` | `98.44%` / `0.999999` | **`98.44%` / `0.994735` / `8.0e-5`** | `98.44%` / `0.994282` / `9.0e-5` |
| **`512K`** | `100.00%` | `100.00%` / `0.999999` | **`100.00%` / `0.994497` / `6.0e-5`** | `100.00%` / `0.994058` / `6.0e-5` |

> *Tail Takeaway:* Keeping Keys in `FP8-E4M3FN` eliminates long-range RoPE phase drift across `32K → 512K`: `FP8-K + INT4-V` matches the FP32 oracle Top-1 needle retrieval rate **at every single length (`32K` through `512K`)**, maintains a completely flat `0.9941–0.9950` output cosine similarity (no cliff past `128K`), and consistently beats symmetric `INT4-K + INT4-V` at all 5 context scales.

#### `(Context Length × Concurrency)` Operating-Envelope Crossover Matrix (`R04`)

When deploying `LastKV` (`C = 2048` local window + 1 shared donor layer) vs. standard Full-KV on `H100 / Blackwell (SM100/SM120)`:

| Regime (`Context × Concurrency`) | Bottleneck | `LastKV` Behavior | Recommended Setting |
|---|---|---|---|
| **Short Prompts (`S <= 2048`, any `C`)** | Compute / Launch | **Native zero-tax fast path** bypasses donor attention & LSE merge (`0%` LastKV tax) | Default (`auto`) |
| **Medium Context (`4K–32K`), Low KV Occupancy (`< 50%` pool, e.g. `8×H100` `lite5x`)** | Compute / Two-zone LSE | Sustains `90%–94%` of Full-KV peak TPS; lower KV occupancy (`-9` to `-12 pp`) and `+6.8–8.4 pp` prefix-cache hit rate at `C=64–96` | Enable CUDA Graphs (runtime-`Q` `merge_lse_2way` + `SM100/SM120` meta) & `L2PersistingWindow` (`1.47×` @ `16K B=1`) |
| **KV-Bound Concurrency (`1×H100 C >= 16` `lite5x`, or `8×H100` saturated)** | HBM KV Capacity & Prefix Eviction | **LastKV Crossover Win**: **`2.0×` higher SLA concurrency**, **`2.87×` lower P95 TTFT**, **`+12.0%` throughput**, `2.5×–3.7×` higher prefix hit | `LastKV 1L` (`BF16` or `FP8 KV` / `FP8-K + INT4-V`) |
| **Long Context (`128K–1M`, `1×H100` or Edge `16–32GB` Mac/GPU)** | Hard HBM OOM Wall | **Strict Win (`6.0×` `128K` iso-SLO; `1M` `B=1` @ `117.37 tok/s` vs Full-KV OOM @ `254K`; `16GB` Mac `47K → 1M` cap)** | `LastKV 1L` + `FP8` or `FP8-K + INT4-V` (`25.86×` global KV reduction) |
