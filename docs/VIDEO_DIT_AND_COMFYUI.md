# Video DiT Generic Adaptation (MAGI-2 / Wan / LastKV-H3) & ComfyUI Integration (`R15`)

Chunk-autoregressive Video DiTs (such as **LastKV-H3**, **MAGI-2**, and causal **Wan / HunyuanVideo** variants) generate video in temporal chunks of `C` latent tokens (`e.g. 5 latent frames = 17 RGB frames ≈ 1,950 tokens` at `832×480`). Under standard Full-KV caching, all `L` transformer blocks store separate history KV tensors, causing memory to scale as `O(L · T)` (`~2.6 GiB/chunk` on a 50-layer 33B DiT).

**LastKV** replaces all `L` committed history KV caches with a **single terminal donor KV cache** (`L_s = L - 1`) backed by [`StaticLastKVCache`](../lastkv/cache/static_cache.py), cutting long-horizon Video DiT KV memory by **20×–41×** (`4.25s → 163.6s` on `1× H100`, `2.43 min → 101.5 min` on `8× H100`).

---

## 1. ComfyUI Custom Node Setup

`lastkv/integrations/comfyui/` exports standard ComfyUI `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` with zero hard dependency on `comfy` internals:

- **`LastKVStreamingKVCacheConfig`** (`LastKV Video DiT KV Config`): configures `chunk_tokens`, `donor_layer` (default `-1`, i.e. final DiT block), `max_history_chunks`, `num_kv_heads`, `head_dim`, and `kv_dtype` (`bfloat16` / `float16` / `float8_e4m3fn`).
- **`LastKVVideoDiTPatcher`** (`LastKV Video DiT Patcher (1-Layer Shared KV)`): discovers the DiT block list (`blocks`, `transformer_blocks`, `layers`, or `double_blocks`), tags blocks `0 .. L-2` as `"consumer"` and block `L-1` as `"donor"`, attaches a shared `LastKVDiTSharedState`, and returns the exact memory reduction summary.

### Installing into ComfyUI

```bash
# Symlink or pip-install LastKV inside your ComfyUI Python environment
pip install -e /path/to/LastKV

# Minimal ComfyUI custom_nodes/comfyui_lastkv/__init__.py
from lastkv.integrations.comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
```

---

## 2. Adapting MAGI-2 / Causal Wan Video DiTs

To retrofit any chunk-autoregressive Video DiT:

1. **Identify the temporal self-attention block list** (`discover_dit_blocks(model)`).
2. **During each chunk commit pass** (clean latent chunk `c` after denoising steps finish):
   - Every consumer block `l < L_s` attends over `[committed_donor_KV, current_chunk_KV_l]` via two-zone online-softmax merge (`lastkv.ops.lse_merge.merge_lse_2way`) and discards its temporary `current_chunk_KV_l` once the chunk advances.
   - Only the terminal donor block `L_s = L - 1` commits `(K_{L_s}, V_{L_s})` into the single shared `StaticLastKVCache` (`state.allocate_donor_buffer(...)`).
3. **Retrofit training**: Freeze the VAE and text encoder, keep chunk-forcing denoising losses, and distill `L`-layer Full-KV teacher attention outputs into the `1`-layer LastKV DiT (`lastkv/models/video_h3/hybrid_forcing.py`) using `<0.1%` of pretraining compute.

---

## 3. Always-On Streaming VLM Endurance Calculator (Smart Glasses & Edge GPUs)

For continuous first-person video streams (smart glasses, robotics, always-on screen assistants), run [`examples/streaming_vlm_calculator.py`](../examples/streaming_vlm_calculator.py) to compute exact continuous memory endurance under `Full-KV` vs. `LastKV` (`BF16`, `FP8 KV`, and `INT4 KV`):

```bash
python examples/streaming_vlm_calculator.py --fps 1.0 --tokens-per-frame 128
```
