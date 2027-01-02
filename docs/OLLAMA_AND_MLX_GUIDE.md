# Apple Silicon MLX & Ollama / GGUF Integration Guide

This guide covers running and packaging **LastKV (`N -> 1L` shared global KV cache)** on **Apple Silicon (16GB MacBook Air through 128GB Mac Studio)** via native **MLX (`mlx.core`)** and **Ollama / `llama.cpp` (GGUF v3)**.

---

## 1. Why LastKV Unlocks 16GB–32GB Macs

On unified-memory Macs, macOS reserves `~3.5–5.0 GiB` for the OS and GUI, leaving tight KV headroom after model weights load. By collapsing global full-attention KV across `N` layers down to **1 shared donor layer** (`8×–36×` reduction) while keeping a fixed `O(1)` local consumer window (`C = 2048`, `sink = 256`), LastKV expands sustainable local context length by **8×–36×** and shrinks saved KV cold-resume files on SSD by an order of magnitude.

Run the live planner locally anytime:

```bash
python examples/mlx_lastkv/run_mlx_full_model.py --plan-mac
```

### Apple Silicon Unified-Memory Capacity Matrix (Realistic macOS Reserve Included)

| Apple Silicon Tier | Model | Weights / KV | Free KV RAM | Full-KV Max Ctx | **LastKV Max Ctx** | `256K` KV (`Full -> LastKV`) | Cold-Resume I/O |
|---|---|---|---:|---:|---:|---|---:|
| 16GB MacBook Air | `qwen3.5-4b` (`8L -> 1L`) | `Q4` (2.1 GiB) / `FP8` | `9.54 GiB` | 610K | **1M (cap)** | `4,096 -> 575 MiB` | **`7.1x`** |
| 16GB MacBook Air | `qwen3.5-4b` (`8L -> 1L`) | `Q4` (2.1 GiB) / `FP8K_INT4V` | `9.54 GiB` | 781K | **1M (cap)** | `3,200 -> 463 MiB` | **`6.9x`** |
| 16GB MacBook Air | `qwen3.5-9b` (`8L -> 1L`) | `Q4` (4.7 GiB) / `BF16` | `6.90 GiB` | 220K | **1M (cap)** | `8,192 -> 1,087 MiB` | **`7.5x`** |
| 16GB MacBook Air | `qwen3.5-9b` (`8L -> 1L`) | `Q4` (4.7 GiB) / `FP8` | `6.90 GiB` | 441K | **1M (cap)** | `4,096 -> 575 MiB` | **`7.1x`** |
| 16GB MacBook Air | `dense-9b` (`36L -> 1L`) | `Q4` (4.7 GiB) / `BF16` | `6.75 GiB` | 47K | **1M (cap)** | `36,864 -> 1,339 MiB` | **`27.5x`** |
| 16GB MacBook Air | `dense-9b` (`36L -> 1L`) | `Q4` (4.7 GiB) / `FP8` | `6.75 GiB` | 95K | **1M (cap)** | `18,432 -> 827 MiB` | **`22.3x`** |
| 24GB MacBook Pro/Air | `dense-9b` (`36L -> 1L`) | `Q4` (4.7 GiB) / `BF16` | `13.75 GiB` | 97K | **1M (cap)** | `36,864 -> 1,339 MiB` | **`27.5x`** |
| 32GB MacBook Pro / Studio | `qwen4-35b-a3b` (`10L -> 1L`) | `Q4` (18.2 GiB) / `BF16` | `7.77 GiB` | 397K | **1M (cap)** | `5,120 -> 552 MiB` | **`9.3x`** |
| 32GB MacBook Pro / Studio | `qwen4-35b-a3b` (`10L -> 1L`) | `Q4` (18.2 GiB) / `FP8K_INT4V` | `7.77 GiB` | 1018K | **1M (cap)** | `2,000 -> 240 MiB` | **`8.3x`** |
| 64GB Mac Studio | `qwen4-35b-a3b` (`10L -> 1L`) | `Q8` (34.5 GiB) / `BF16` | `22.47 GiB` | 1M (cap) | **1M (cap)** | `5,120 -> 552 MiB` | **`9.3x`** |
| 128GB Mac Studio | `qwen4-35b-a3b` (`10L -> 1L`) | `BF16` (65.2 GiB) / `BF16` | `53.83 GiB` | 1M (cap) | **1M (cap)** | `5,120 -> 552 MiB` | **`9.3x`** |

*(For `dense-9b` on a 16GB MacBook Air: Full-KV hits the memory wall at ~47K BF16 / ~95K FP8, whereas LastKV holds `256K` in `~0.8–1.3 GiB` total KV while leaving gigabytes free for macOS and local tools.)*

---

## 2. Full-Model Apple Silicon MLX Usage (`lastkv.integrations.mlx`)

`lastkv.integrations.mlx` provides:
- **`LastKVMLXTransformer` & `LastKVMLXSharedCache`**: End-to-end multi-layer `N -> 1L` Transformer running natively on Apple Silicon Metal (`mlx.core`) with automatic `numpy` fallback for Linux CI.
- **Zero-overhead short-context fast path (`S <= chunk_size`)**: Bypasses donor projection and LSE merge when the sequence fits in the local window.
- **Rollback-safe `BoundedConsumerKVState`**: Snapshots the trailing `C` prompt rows on `commit_prompt()` so multi-turn `--think` generations (`> 2 * C` tokens) can roll back cleanly without overwriting cached prompt tails.
- **`retrofit_mlx_lm_model(mlx_model, config)`**: Drop-in hook attaching `LastKVMLXSharedCache` and donor/consumer tags onto `mlx_lm`-style Qwen / Llama layer stacks.

```bash
# 1. Verify 5/5 Golden Parity on Apple Silicon Metal (or NumPy fallback on Linux)
python examples/mlx_lastkv/mlx_lastkv_reference.py --fixture-dir tests/golden_parity --backend auto

# 2. Run full multi-layer prefill + decode + >2*C rollback verification & Mac memory table
python examples/mlx_lastkv/run_mlx_full_model.py --demo-generate --plan-mac --backend auto
```

```python
from lastkv.integrations.mlx import LastKVMLXConfig, LastKVMLXTransformer

cfg = LastKVMLXConfig(
    num_layers=8,
    donor_layer=5,
    chunk_size=2048,
    sink_tokens=256,
)
model = LastKVMLXTransformer(cfg, backend="auto")
out_ids, cache = model.generate(prompt_ids, max_new_tokens=64, pinned_spans=[(8, 64)])
```

### 2.1 Preparing 4-bit / 8-bit `mlx-lm` Bundles (`scripts/convert_lastkv_to_mlx.py`)

To prepare an Apple Silicon `mlx-lm` bundle (preserving `lastkv` topology metadata, extracting `lastkv_adapters.safetensors` from `lastkv_alphas.safetensors` / checkpoint shards, and emitting the exact `mlx_lm.convert` command plus a unified-memory headroom report):

```bash
python scripts/convert_lastkv_to_mlx.py \
  --preset dense-9b \
  --q-bits 4 \
  --mac-ram-gb 16 \
  --out-dir ./mlx_lastkv_9b_4bit
```

---

## 3. Ollama & GGUF v3 Export (`lastkv.integrations.ollama`)

Ollama runs on top of `llama.cpp` (GGUF v3). `lastkv.integrations.ollama` provides a zero-dependency **GGUF v3 adapter & metadata exporter** (`lastkv/integrations/ollama/gguf_export.py`) plus a **hardware-aware `Modelfile` generator** (`lastkv/integrations/ollama/modelfile.py`):

```bash
# Export GGUF v3 adapter sidecar + verified manifest + 16GB Mac Ollama Modelfile
python scripts/export_ollama_bundle.py \
  --preset qwen3.5-4b \
  --hardware 16gb-mac \
  --out-dir ./ollama_lastkv_4b

# Or export directly from a real LastKV Hugging Face checkpoint directory
python scripts/export_ollama_bundle.py \
  --checkpoint-dir /path/to/LastKV-Qwen4-Preview \
  --preset qwen4-35b-a3b \
  --hardware 32gb-mac \
  --out-dir ./ollama_lastkv_qwen4
```

This generates:
1. `lastkv-adapters.gguf` — standards-compliant **GGUF v3** binary containing all canonical `<arch>.lastkv.*` metadata keys (`donor_layer`, `chunk_size`, `sink_tokens`, `prev_chunk_mode`, `rotary_dim`, `dyn_rank`, `consumer_layers`) and `blk.<il>.lastkv.*` adapter weights.
2. `lastkv_gguf_manifest.json` — human-readable tensor shapes, byte offsets, and metadata digest.
3. `Modelfile` — tuned with swap-safe `PARAMETER num_ctx`, `PARAMETER num_batch 2048`, and recommended `OLLAMA_KV_CACHE_TYPE`.

### 3.1 Wiring Into `llama.cpp` (`convert_hf_to_gguf.py`) & Ollama Boundary Verification
1. Apply the community `llama.cpp` LastKV patch (`2e-4` parity) together with our rollback-safe consumer ring-buffer fix in [`examples/llamacpp/fix_consumer_ring_rollback.md`](../examples/llamacpp/fix_consumer_ring_rollback.md) so `cache_prompt: true` + long `--think` (`> 2 * C`) rollbacks never overwrite the prompt tail.
2. Verify cross-chunk logit alignment across `3072` and `5120` token boundaries using both [`tests/golden_parity/`](../tests/golden_parity/) (`5/5` fixtures, `max_abs_err <= 1e-4`) and [`docs/qwen4_vllm_v1_boundary_reference_trace.json`](qwen4_vllm_v1_boundary_reference_trace.json).
3. Create and launch the Ollama model:
   ```bash
   OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
     ollama create lastkv-qwen3.5-4b -f ./ollama_lastkv_4b/Modelfile
   ollama run lastkv-qwen3.5-4b
   ```

---

## 4. Consumer Desktop & Workstation GPUs (`8 GB – 24 GB` VRAM Tuning)

For Linux/Windows NVIDIA (`RTX 4060`, `RTX 4080`, `L4`, `RTX 4090`, `RTX 5090`) and AMD ROCm (`RX 7900 XTX`) cards running LastKV with quantized weights + FP8 / `FP8-K + INT4-V` donor KV:

| GPU Tier | Recommended Model & Weights | Recommended Donor KV | Free KV Budget | Typical Safe Context (Single Stream) | Key Flag / Kernel Note |
|---|---|---|---:|---:|---|
| **`8 GB`** (`RTX 4060`) | `Qwen3.5-4B` (`Q4`, ~2.1 GiB) | `FP8` / `FP8-K + INT4-V` | `~4.8 GiB` | `128K – 256K` | `num_batch=1024`, `C=2048` (`~575 MiB` @ `256K` FP8) |
| **`16 GB`** (`RTX 4060 Ti / 4080`) | `Dense-9B` (`Q4`, ~4.7 GiB) or `Qwen3.5-4B` (`Q8`) | `FP8-K + INT4-V` | `~9.8 GiB` | `256K – 512K` | `22.3x–27.5x` smaller KV than 36L Full-KV |
| **`22 GB`** (`NVIDIA L4`, Ada `SM89`) | `Qwen4-35B-A3B` (`INT4-AWQ`, ~18.5 GiB) | `FP8` / `FP8-K + INT4-V` | `~2.2 GiB` | `128K – 256K` | Native `SM89` FP8-K + INT4-V (`~240 MiB` @ `256K`) |
| **`24 GB`** (`RTX 4090 / RX 7900 XTX`) | `Qwen4-35B-A3B` (`INT4-AWQ`, ~18.5 GiB) | `FP8` / `FP8-K + INT4-V` | `~4.2 GiB` | `256K – 512K` | `4090`: native `SM89` FP8; `7900 XTX`: see [`docs/ROCM.md`](ROCM.md) |
| **`32 GB`** (`RTX 5090`, Blackwell `SM120`) | `Qwen4-35B-A3B` (`INT4-AWQ`, ~18.5 GiB) | `FP8` / `FP8-K + INT4-V` | `~12.0 GiB` | `1M` / `4–8× 256K` | Auto-tuned `SM120` Triton LSE + CUDA-Graph safe |
