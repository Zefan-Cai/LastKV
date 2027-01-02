# LastKV Engine Integration Spec (`llama.cpp` / GGUF, Apple Silicon MLX & Third-Party Engines)

This specification defines the canonical metadata schema, attention partitioning rules, dual-subspace adapter equations, and **rollback-safe consumer ring-buffer layout** so third-party inference engines (`llama.cpp`, Apple Silicon `MLX`, `Basalt`, `WayraLLM`, `Haro Engine`, `Strata`, `b-line`, `Tensorfold`) achieve `< 1e-4` numerical parity with PyTorch and vLLM.

All equations below are validated automatically against the 5 safetensors fixtures in [`tests/golden_parity/`](../tests/golden_parity/) via:

```bash
python scripts/verify_golden_parity.py --fixture-dir tests/golden_parity
python examples/mlx_lastkv/mlx_lastkv_reference.py --fixture-dir tests/golden_parity
```

---

## 1. Canonical GGUF / Engine Metadata Keys

| Metadata Key | Type | Example (`Qwen4-Preview`) | Example (`Qwen3.5-4B`) | Meaning |
|---|---|---:|---:|---|
| `<arch>.lastkv.donor_layer` | `uint32` | `27` | `23` | Terminal global full-attention layer whose full-horizon KV is shared |
| `<arch>.lastkv.chunk_size` | `uint32` | `2048` | `2048` | Local own-attention causal window width `C` |
| `<arch>.lastkv.sink_tokens` | `uint32` | `256` | `256` | Leading immutable sink tokens kept in every consumer layer's own KV |
| `<arch>.lastkv.prev_chunk_mode` | `string` | `"sliding_1c"` | `"sliding_1c"` | Zone boundary rule (see §2) |
| `<arch>.lastkv.rotary_dim` | `uint32` | `64` | `64` | Partial-RoPE head dimensions (`[0 : rotary_dim]`); NoPE is `[rotary_dim : D]` |
| `<arch>.lastkv.dyn_rank` | `uint32` | `64` | `64` | Low-rank SwiGLU dynamic adapter width (`0` if disabled) |

### Adapter Tensor Naming (Per Consumer Global Layer `il`)

```text
blk.<il>.lastkv.mk_rope_a   # [rotary_dim/2, H_donor, H_q_group] or [H_kv, rotary_dim/2]
blk.<il>.lastkv.mk_rope_b   # complex rotation off-diagonal (RoPE-equivariant)
blk.<il>.lastkv.mk_nope     # NoPE linear query projection
blk.<il>.lastkv.mv          # Donor value-to-consumer output linear projection
blk.<il>.lastkv.dynq_w1     # Query SwiGLU gate projection (optional)
blk.<il>.lastkv.dynq_w2     # Query SwiGLU down projection (optional)
blk.<il>.lastkv.dynq_w3     # Query SwiGLU up projection (optional)
blk.<il>.lastkv.dyno_w1     # Output SwiGLU value gate (optional)
blk.<il>.lastkv.dyno_wq     # Output SwiGLU query gate (optional)
blk.<il>.lastkv.dyno_w2     # Output SwiGLU down projection (optional)
```

---

## 2. Two-Zone Attention Partition & Exact `LSE` Merge

For any query at absolute position `q` (`0 <= q < S`) and causal key position `k <= q`, define the disjoint partition (with optional `pinned_full_kv_spans` for mid-conversation tool schemas):

- **Own Zone** (`k_own`, `v_own` of layer `il`):
  $$\text{own}(q, k) \iff (q - k < C) \lor (k < \text{sink}) \lor (k \in \text{pinned\_spans})$$
- **Shared Donor Zone** (`k_don`, `v_don` of layer `donor_layer`):
  $$\text{donor}(q, k) \iff (k \le q) \land \neg \text{own}(q, k)$$

The two zones are **strictly disjoint** (zero double-counting). When `S <= C`, `donor(q, k)` is empty everywhere and engines MUST take the zero-overhead native FlashAttention fast path (bypassing adapter GEMMs and LSE merge).

Otherwise, compute exact natural-log LSE outputs `(O_own, L_own)` and `(O_don, L_don)`, project `O_don_proj = ProjectO(O_don, Q)`, and merge:

$$m = \max(L_{\text{own}}, L_{\text{don}}), \quad w_1 = e^{L_{\text{own}} - m}, \quad w_2 = e^{L_{\text{don}} - m}$$
$$O_{\text{tot}} = \frac{w_1 \cdot O_{\text{own}} + w_2 \cdot O_{\text{don,proj}}}{w_1 + w_2}$$

---

## 3. Fixing the `llama.cpp` Consumer Ring-Buffer Rollback Bug (`--think` + `cache_prompt: true`)

### Root Cause
In early community `llama.cpp` ports, each consumer layer allocates an in-place ring buffer of `sink + 2 * C` rows (`256 + 4096 = 4352` rows). When `cache_prompt: true` caches a long prompt ending at cell `P` and a subsequent reasoning (`--think`) turn generates `> 4096` tokens before the next request rolls `kv_cache` back via `seq_rm(seq_id, P, -1)`:
1. Generation tokens at cells `P + 0 .. P + 4096+` wrap modulo `2 * C` and **overwrite the cached prompt tail `[P - C, P)` in-place**.
2. `llama_kv_cache::seq_rm(seq_id, P, -1)` clears metadata cell positions `>= P`, leaving `P` as the cached prefix length — **without restoring the overwritten consumer tail rows `[P - C, P)`**!
3. Every subsequent request reusing `cache_prompt` reads stale/corrupted thinking-token KV for the prompt's trailing `C` tokens.

### Required Engine Fix (Implemented in `examples/mlx_lastkv/mlx_lastkv_reference.py` & `examples/llamacpp/`)
Maintain a lightweight **`C`-row prompt-tail checkpoint** (only `C * 2 * H_kv * D * 2 B` = `4 MiB/layer` = `36 MiB` total for Qwen4's 9 consumer layers!) or prevent ring writes past `P` from aliasing `[P - C, P)`:

1. **Snapshot on Prompt Commit / Checkpoint**: Whenever `cache_prompt` commits a reusable prompt boundary `P`, copy the `min(P - sink, C)` consumer ring rows `[P - C, P)` into `k_tail_ckpt[il], v_tail_ckpt[il]` (`~36 MiB` total in GPU or pinned host RAM).
2. **Restore on `seq_rm(seq_id, p0, -1)`**: If `p0 == P` and the ring has advanced past `p0 + C`, restore `k_tail_ckpt[il], v_tail_ckpt[il]` back into the ring slots `(p0 - C .. p0 - 1) mod ring_size`.
3. **Fallback when `p0 != P`**: If a rollback targets an uncheckpointed position `p0` whose ring slots were already overwritten (`max_written_pos - p0 >= ring_size - C`), clamp the reusable prefix length to `max(sink, p0 - C)` and re-prefill only the last `C` tokens (`2048` tok, `< 40 ms`) instead of serving silently corrupted KV!

---

## 4. Apple Silicon MLX Reference Implementation

Run the self-contained MLX (with NumPy fallback for CI) reference implementation directly:

```bash
python examples/mlx_lastkv/mlx_lastkv_reference.py --fixture-dir tests/golden_parity
```

The functions follow the type of their inputs (`mx.array` or `np.ndarray`). `--backend mlx` requires MLX and runs all five fixtures with MLX arrays; `--backend numpy` forces NumPy; the default `auto` uses MLX when it is installed.

See [`examples/mlx_lastkv/mlx_lastkv_reference.py`](../examples/mlx_lastkv/mlx_lastkv_reference.py) for `lse_merge_two_zone`, `partial_rope_project_q`, `partial_rope_project_o`, and rollback-safe `BoundedConsumerKVState`.

For full multi-layer Apple Silicon MLX execution (`lastkv.integrations.mlx`), 16GB–128GB Mac unified-memory context planning, and **Ollama / GGUF v3 adapter bundle export** (`lastkv.integrations.ollama`, `scripts/export_ollama_bundle.py`), see [`docs/OLLAMA_AND_MLX_GUIDE.md`](OLLAMA_AND_MLX_GUIDE.md).
