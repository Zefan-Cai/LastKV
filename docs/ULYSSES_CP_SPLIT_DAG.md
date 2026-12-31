# Scaling LastKV to 128K–1M Training: Chunk-Wise Ulysses CP & Split-DAG

A frequent question from pretraining teams is whether chunk-recursive reliance on the donor layer's KV cache breaks Context Parallelism (CP) at `128K–1M` sequence lengths. **It does not.** LastKV eliminates the CP bottleneck via two complementary techniques implemented in `lastkv/models/`:

## 1. Split-DAG Execution Topology

```mermaid
flowchart LR
    A["Input Chunk c (2048 tok)"] --> B["Chunk-Major Prefix (L0 .. L_donor)\nUlysses CP All-to-All per Chunk"]
    B --> C["Commit Donor KV[L_donor] for Chunk c\n(Append to Shared Full-Horizon Donor Pool)"]
    C -->|"Next Chunk c+1"| B
    C -->|"After All Chunks Complete"| D["Layer-Major Trailing Layers (L_donor+1 .. L_N-1)\n1-Shot O(S) FlashAttention over Full Sequence"]
```

- **Prefix + Donor Layers (`0 .. L_donor`)**: Executed chunk-by-chunk (`C = 2048`). Because `C = 2048` is already large enough to saturate Hopper Tensor Cores when sharded over heads (`Ulysses CP=4` gives `512` local tokens × full head compute per GPU), donor KV chunks are committed cleanly at chunk boundaries with `O(C)` peak consumer activation memory.
- **Trailing Layers (`L_donor + 1 .. N - 1`, e.g. `L24..L31` on Qwen3.5-4B or `L28..L39` on Qwen4)**: Once all chunks finish `L_donor`, the full shared donor KV tensor `K_don, V_don` is complete! Every trailing layer executes **layer-major in a single pass** using `O(S)` FlashAttention (`window_size=(C-1, 0)` for own zone + full causal donor attention + exact `LSE` merge), achieving full FlashAttention MFU without chunk-loop overhead.

## 2. Memory-Bounded Logits & Deep-Chunk KL
- Standard `lm_head(hidden)` at `65,536` tokens × `248,320` vocab allocates **`30.3 GiB`** in BF16 (`60.6 GiB` in FP32).
- `lastkv/train/losses_and_opd.py` (`chunked_linear_ce_and_logprobs` & `extract_topk_teacher_logprobs_chunked`) computes exact cross-entropy and `(K+1)`-bucket forward KL in `2048`-token tiles (`< 1.0 GiB` peak), enabling full `64K–256K` training directly on `8× H100 80GB` / `8× H200 141GB`.

## 3. Quick Start
See [`examples/train_1m_ulysses_cp.sh`](../examples/train_1m_ulysses_cp.sh) for a ready-to-run `torchrun` launcher.
