# LastKV Quantization & Hardware Fit Matrix (`12 GB` Phone → `192 GB` Datacenter) (R06 / R11)

Because LastKV compresses global KV cache along the **depth axis** (`L -> 1`) while weight & KV quantization compress along the **precision axis** (`BF16 -> FP8 -> INT4`), the two multiply cleanly.

## 1. Per-Token Global KV Footprint (`1M` Context Horizon)

| Model | Global Layers (`Full -> LastKV`) | **BF16 KV (`1M`)** | **FP8 KV (`1M`)** | **INT4 KV (`1M`)** | Consumer Window (`C=2048, sink=256`) |
|---|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B (`Full-KV 10L`)** | `10L` | `20.0 GiB` | `10.0 GiB` | `5.0 GiB` | — |
| **`LastKV-Qwen4-Preview (1L [L27])`** | **`10L -> 1L`** | **`2.0 GiB`** | **`1.0 GiB`** | **`512 MiB`** | `40.5 MiB` (BF16) |
| **Qwen3.5-4B (`Full-KV 8L`)** | `8L` | `32.0 GiB` | `16.0 GiB` | `8.0 GiB` | — |
| **`LastKV-Qwen3.5-4B-Preview (1L [L23])`** | **`8L -> 1L`** | **`4.0 GiB`** | **`2.0 GiB`** | **`1.0 GiB`** | `63.0 MiB` (BF16) |

*(Note: Hybrid GDN recurrent layers hold a constant `O(1)` state independent of sequence length: `~24 MiB` BF16 on Qwen3.5-4B and `~48 MiB` BF16 on Qwen4.)*

---

## 2. Consumer, Workstation & Datacenter Concurrency Quick-Reference

| Hardware Tier | Usable VRAM / Unified RAM | Recommended Model & Weight Precision | KV Precision | Max Single-Stream Context | Max Concurrent Streams @ `128K` |
|---|---:|---|---|---:|---:|
| **12 GB Smartphone / Edge** | `~9 GB` app budget | **`LastKV-Qwen3.5-4B`** (`Q4_K_M`, `~2.7 GB`) | `INT4` / `FP8` | `256K–512K` (`128–256 MiB` @ `128K`) | `4–8` (disk cold-resume `~6–7×` faster!) |
| **16 GB GPU (4060 Ti / 4080)** | `15 GB` | **`LastKV-Qwen3.5-4B`** (`BF16`, `~8.5 GB` or `FP8`, `~4.6 GB`) | `BF16` / `FP8` | `1M` | `8–20` |
| **24 GB GPU (3090 / 4090 / 7900 XTX)** | `23 GB` | **`LastKV-Qwen4-Preview`** (`INT4-AWQ/Q4`, `~19.5 GB`) | `FP8` / `INT4` | `512K–1M` | `8–16` |
| **48 GB GPU (L40S / RTX 6000 Ada)** | `46 GB` | **`LastKV-Qwen4-Preview`** (`FP8`, `~35 GB`) | `BF16` / `FP8` | `1M` | `28–56` |
| **80 GB GPU (`1× H100`)** | `75 GB` (`0.95` util) | **`LastKV-Qwen4-Preview`** (`BF16`, `~68 GB`) | `BF16` / `FP8` | **`1M`** (vs `Full-KV` OOM) | **`24–32`** (vs `1–6` Full-KV) |
| **128 GB Apple Silicon (M3/M4 Max)** | `96 GB` wired | **`LastKV-Qwen4-Preview`** (`Q4/Q8`, `20–36 GB`) | `FP16` / `Q8` | **`1M`** | `64+` |
| **141 GB–192 GB (`H200 / MI300X`)** | `135–185 GB` | **`LastKV-Qwen4-Preview`** (`BF16`, `~68 GB`) | `BF16` | **`1M`** | **`128+`** |

---

## 3. Important Note on Uncalibrated vs. Calibrated 4-Bit Quantization
Our symmetric `8× H100` BF16 vs. 4-bit ablations on long-stream multimodal memory (`walk46`, `47.5 min` / `1,425` frames) demonstrated that **naive uncalibrated 4-bit quantization degrades long-stream visual localization (`where`) by `-10` to `-25 pp` compared to BF16** (`28m`: `57.9% -> 73.7%`, `32m`: `45.0% -> 70.0%`, text `47.5m`: `83.9% -> 90.3%`). Always keep the tiny `lastkv_alphas.safetensors` Dual-Subspace Adapter weights (`< 15 MB`) in **`BF16` / `FP16`** when quantizing the backbone to `FP8` or `INT4-AWQ/GGUF`, and use calibration data spanning long contexts (`>= 16K`).

## 4. Reproducing the KV Quantization Sweep

```bash
python scripts/eval_quantized_kv_lastkv.py \
  --model-path ./exports/LastKV-Qwen3.5-4B-Preview \
  --ctx-len 16384 \
  --n-needles 4 \
  --out-json benchmarks/results/r06_kv_quant_matrix.json
```
