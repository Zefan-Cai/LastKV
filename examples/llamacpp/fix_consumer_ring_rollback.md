# Fixing the `llama.cpp` Consumer Ring-Buffer Rollback Bug (`--think` + `cache_prompt: true`) (R07)

## Problem Diagnosis
In community `llama.cpp` integrations of LastKV (such as `lastkv-llama.cpp.patch`), each consumer global-attention layer allocates a compact ring buffer:

```cpp
// src/llama-hparams.h
uint32_t lastkv_ring() const { return 2 * lastkv_chunk; } // 4096 rows for C=2048
// src/llama-kv-cache.cpp
const uint32_t kv_rows = lastkv_ring ? hparams.lastkv_sink + hparams.lastkv_ring() : kv_size;
```

During long reasoning (`--think`) turns with `cache_prompt: true`:
1. Suppose a long prompt (e.g., `160K` tokens) finishes at cell `P = 160,000`.
2. Reasoning generates `> 4,096` thinking tokens at cells `160,000 .. 166,000`.
3. Because consumer rows wrap modulo `lastkv_ring() = 4096`, tokens `164,096 .. 166,000` **overwrite the cached prompt tail `[157,952 .. 160,000)` in-place**.
4. When the next query invokes `llama_memory_seq_rm(mem, seq_id, P, -1)` to reuse the cached `160K` prompt prefix, the donor layer (`L27`, full `kv_size`) is undamaged, **but all 9 consumer layers now hold stale thinking-token K/V in their tail window `[P - 2048, P)`**, causing silent corruption and elevated reasoning truncation (`19/38 -> 29/38` on `walk46 47.5m`).

---

## Minimal Surgical Fix for `src/llama-kv-cache.{h,cpp}`

Store a tiny `C`-row (`2048`-row) **prompt-tail snapshot** (`~36 MiB` total across all 9 Qwen4 consumer layers in F16, or `~9 MiB` in Q4_0) whenever a cached prompt boundary is checkpointed, and track the high-water mark `lastkv_max_written_cell` so unsafe rollbacks either restore the snapshot or force a fast `C`-token (`< 40 ms`) tail re-prefill instead of returning corrupted KV.

```diff
--- a/src/llama-kv-cache.h
+++ b/src/llama-kv-cache.h
@@ -181,6 +181,13 @@ public:
     std::vector<uint32_t> get_layer_ids() const;
     ggml_tensor * get_k_storage(int32_t il) const;
     ggml_tensor * get_v_storage(int32_t il) const;
+
+    // LastKV rollback safety: snapshot the trailing `lastkv_chunk` consumer ring rows
+    // at a reusable prompt boundary `p_prompt`, and restore them on `seq_rm(seq_id, p_prompt, -1)`.
+    void lastkv_snapshot_prompt_tail(uint32_t p_prompt);
+    bool lastkv_restore_prompt_tail(uint32_t p_target);
+    uint32_t lastkv_prompt_ckpt_pos = 0;
+    uint32_t lastkv_max_written_pos = 0;
```

```cpp
// In llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1):
if (hparams.lastkv_donor >= 0 && p0 >= (llama_pos) hparams.lastkv_sink && p1 < 0) {
    const uint32_t ring = hparams.lastkv_ring();
    const uint32_t chunk = hparams.lastkv_chunk;
    const bool tail_overwritten =
        (lastkv_max_written_pos > (uint32_t) p0) &&
        (lastkv_max_written_pos - (uint32_t) p0 > ring - chunk);

    if (tail_overwritten) {
        if ((uint32_t) p0 == lastkv_prompt_ckpt_pos && lastkv_restore_prompt_tail((uint32_t) p0)) {
            // Restored exact [p0 - C, p0) consumer ring rows cleanly from snapshot!
            lastkv_max_written_pos = (uint32_t) p0;
        } else {
            // No snapshot at p0: clamp seq_rm back by `chunk` tokens so caller re-prefills
            // only the trailing C=2048 tokens instead of reading overwritten ring slots!
            p0 = std::max<llama_pos>((llama_pos) hparams.lastkv_sink, p0 - (llama_pos) chunk);
            lastkv_max_written_pos = (uint32_t) p0;
        }
    }
}
```

## Verified Reference Implementation
The exact rollback-safe state machine (`BoundedConsumerKVState.commit_prompt` / `append_decode_step` / `rollback_to_prompt`) is implemented and regression-tested against `> 3 * C` thinking-token rollbacks in:
- [`examples/mlx_lastkv/mlx_lastkv_reference.py`](../mlx_lastkv/mlx_lastkv_reference.py)
- [`tests/test_mlx_reference_parity.py`](../../tests/test_mlx_reference_parity.py)
