# LastKV Inference Engine Parity Specification (R08)

This document specifies the **exact mathematical contract** and **Golden Parity test vectors** for third-party inference engines implementing LastKV (`sliding_1c`, `PartialRoPEDualSubspaceAdapter`, `xhdual`, `pinned_full_kv_spans`, and unaligned APC/chunked prefill) — including **Basalt (`#5659`)**, **WayraLLM**, **Haro Engine**, **Strata**, **b-line**, **Tensorfold**, **llama.cpp (GGUF)**, and **MLX**.

---

## 1. Key-Token Partitioning (`sliding_1c` + `sink` + `pinned_full_kv_spans`)

For any consumer layer $\ell \notin \mathcal{D}$ with assigned donor layer $d = \text{donor}(\ell)$, chunk size $C$ (default `2048`), sink length $S_{\text{sink}}$ (default `256` or `0`), and optional disjoint pinned spans $\mathcal{P} = \bigcup_m [s_m, e_m)$:

For every query token at absolute position $i \in [0, S)$ and every causal key position $j \in [0, i]$, **every key $j$ belongs to EXACTLY ONE zone** (zero overlap, zero dropped tokens):

1. **Zone 1a — Local Own KV (Shift-Invariant Sliding Window)**:
   $$j \in [\max(0,\, i - C + 1),\, i] \implies \text{use layer } \ell\text{'s own } (K^{(\ell)}_j, V^{(\ell)}_j)$$
2. **Zone 1b — Own Sink + Pinned Full-KV Spans** (strictly older than Zone 1a):
   $$j \le i - C \;\wedge\; (j < S_{\text{sink}} \;\vee\; j \in \mathcal{P}) \implies \text{use layer } \ell\text{'s own } (K^{(\ell)}_j, V^{(\ell)}_j)$$
3. **Zone 2 — Immutable Shared Donor KV**:
   $$j \le i - C \;\wedge\; j \ge S_{\text{sink}} \;\wedge\; j \notin \mathcal{P} \implies \text{use donor layer } d\text{'s } (K^{(d)}_j, V^{(d)}_j)$$

### Critical Edge Rules (Common Engine Implementation Pitfalls)

- **Exact Window Length ($C$, NOT $C+1$!)**: At position $i = C$, Zone 1a covers $[1, C]$ (length $C$), and position $j = 0$ moves to Zone 1b (if $S_{\text{sink}} > 0$) or Zone 2 (if $S_{\text{sink}} = 0$). Off-by-one (`i - C` included in own KV) causes a `~0.08` logit spike at every chunk boundary.
- **Short-Context Bypass ($i < C$)**: When $i < C$, Zone 1b and Zone 2 are strictly **empty** — output must equal standard causal attention over layer $\ell$'s own KV.
- **Chunked Prefill Causality Guard (`DONOR_AFTER_CONSUMER`)**:
  - If $d > \ell$ (donor runs AFTER consumer $\ell$ in layer order), during a chunked prefill batch covering $[\text{batch\_start}, \text{batch\_end})$, the donor KV for positions $\ge \text{batch\_start}$ has **not been computed yet**! Therefore any key $j \ge \text{batch\_start}$ MUST read own KV, and prefill chunks for $d > \ell$ MUST keep `chunk_len <= C` (or split at `C`) so no token inside a batch tries to read uncomputed donor positions $j \le i - C$.
  - If $d < \ell$ (donor runs BEFORE consumer $\ell$, e.g. `L31, L35, L39` consuming `L27`), donor KV for the current batch IS already computed — do **NOT** falsely clamp $j \ge \text{batch\_start}$ to own KV!
- **Consumer Local Window Retention During Decode**: Retain at least $C - 1$ past own tokens (plus sink and pinned blocks) so the next decoded token at $i$ sees all $C$ own tokens $[i - C + 1, i]$ including itself. Under paged KV with block size $B$, retain `sliding_window = C + max(B, C)` tokens (APC-safe) plus any blocks overlapping `[0, S_sink)` or $\mathcal{P}$.

---

## 2. Zero-KV-Overhead Adapters (`DualSubspaceAdapter` / `PartialRoPEDualSubspaceAdapter` / `xhdual`)

Donor KV tensors $(K^{(d)}, V^{(d)})$ are **NEVER mutated or duplicated**. All projections operate on queries pre-attention and donor attention outputs post-attention, then combine with Own attention via exact online-softmax LogSumExp (LSE) merge.

### 2.1 Per-KV-Head Partial-RoPE Adapter (`LastKV-Qwen3.5-4B`)

Let $D$ be `head_dim` (`256`), $D_r$ be `rotary_dim` (`64`, `half_r = 32`), $D_n = D - D_r$ (`192`):
- **Pre-attention query transform** ($Q \to Q_{\text{past}}$ for KV head $h = q // G$):
  - RoPE half-pairs ($q_0 = Q_{:D_r/2},\; q_1 = Q_{D_r/2:D_r}$):
    $$q'_0 = a_h \odot q_0 + b_h \odot q_1,\qquad q'_1 = -b_h \odot q_0 + a_h \odot q_1$$
  - NoPE linear subspace ($q_n = Q_{D_r:D}$):
    $$q'_n = q_n M_{k,\text{nope},h}^\top$$
  - Optional bounded gated SwiGLU `dynq` (per Q head, input $\hat{q}_n = \text{RMSNorm}(q_n)$):
    $$\Delta q = (\text{SiLU}(\hat{q}_n W_{1}) \odot (\hat{q}_n W_{3})) W_{2},\qquad q'_n \leftarrow q'_n + \tanh(\Delta q) \cdot \text{RMS}(q'_n)$$
- **Donor attention**: $(O_{\text{don}}, L_{\text{don}}) = \text{Attn}(Q_{\text{past}}, K^{(d)}_{\text{zone2}}, V^{(d)}_{\text{zone2}})$ using natural-log LSE (`logsumexp`, or base-2 consistently across both zones!).
- **Post-attention output transform** ($O_{\text{don}} \to \tilde{O}_{\text{don}}$):
  $$\tilde{O}_{\text{don}} = O_{\text{don}} M_{v,h} + \tanh\!\Big((\text{SiLU}(\text{RMSNorm}(O_{\text{don}}) W_{o1}) \odot (\text{RMSNorm}(q_n) W_{oq})) W_{o2}\Big) \cdot \text{RMS}(O_{\text{don}} M_{v,h})$$
- **Exact Online-Softmax LSE Merge** (with Own zone $(O_{\text{own}}, L_{\text{own}})$):
  $$m = \max(L_{\text{own}}, L_{\text{don}}),\quad w_1 = e^{L_{\text{own}} - m},\quad w_2 = e^{L_{\text{don}} - m},\quad O_{\text{tot}} = \frac{w_1 O_{\text{own}} + w_2 \tilde{O}_{\text{don}}}{w_1 + w_2}$$
  *(Guard $-\infty$ rows: if $L_{\text{don}} = -\infty$, $w_2 = 0$ and $O_{\text{tot}} = O_{\text{own}}$ with zero NaN!)*
- **Output Gate** (Qwen3.5 / Qwen4): $O_{\text{final}} = O_{\text{tot}} \odot \sigma(\text{gate})$.

### 2.2 Cross-Head Dual Donor (`xhdual`, `LastKV-Qwen4-Preview`, $H_{kv}=2$)

Each query head $q$ produces **two** donor queries $(Q_{\text{hi},0}, Q_{\text{hi},1})$ targeting donor KV heads `0` and `1` simultaneously:
$$\text{score}_{\text{don}}(q, j) = \frac{Q_{\text{hi},0} \cdot K^{(d)}_{j,0} + Q_{\text{hi},1} \cdot K^{(d)}_{j,1}}{\sqrt{D}}$$
Both donor values $(V^{(d)}_{j,0}, V^{(d)}_{j,1})$ are accumulated with the same softmax probabilities into $(O_{\text{hi},0}, O_{\text{hi},1}) \in \mathbb{R}^{2D}$, projected by $M_{v} \in \mathbb{R}^{2D \times D}$ (per consumer KV head) + optional bounded `dyno`, and summed with the softmax-weighted Own output $O_{\text{own}}$ before $\sigma(\text{gate})$.

---

## 3. Running & Verifying Golden Parity Fixtures

```bash
# Regenerate fixtures (deterministic seed=20261231, total < 1 MB in tests/golden_parity/)
python scripts/generate_golden_parity.py --out-dir tests/golden_parity

# Verify all 5 golden parity cases (standalone PyTorch + safetensors, zero vLLM dependency)
python scripts/verify_golden_parity.py --fixture-dir tests/golden_parity
```

### Target Numerical Tolerances for Third-Party Engines

| Precision | Max Abs Error vs FP32 Golden | Cosine Similarity |
| :--- | :---: | :---: |
| **FP32 Reference** | `<= 1e-5` | `>= 0.999999` |
| **BF16 / FP16** | `<= 2.5e-2` | `>= 0.9995` |
| **FP8 E4M3 KV** | `<= 8.0e-2` | `>= 0.995` |
