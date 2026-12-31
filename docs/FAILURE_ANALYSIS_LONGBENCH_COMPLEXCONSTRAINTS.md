# LongBench-v2 & ComplexConstraints Failure-Case Analysis and v1.1 Retrofit Recipe (`R12`)

Across our 16-benchmark full-set suite, **`LastKV-Qwen4-Preview` (`10L → 1L`, `-90%` global KV, retrofitted with `<0.1%` pretraining compute)** retains **95.5%** of `Stock Qwen4 (10L Full-KV)` average score—including **98.8%–100.0%** on RULER `32K–1M`, **97.0%** on SWE-bench-Pro Full-51, and **100.0%** on StrongREJECT.

However, two benchmarks account for the largest remaining accuracy gaps:
- **`LongBench-v2 Full-503` (`1M`, strict ALL)**: `38.77%` (`195/503`) vs. `46.72%` (`-7.95 pp`, `83.0%` retention)
- **`ComplexConstraints`**: `52.5%` vs. `55.3%` (`95.0%` retention on standard rubric) / `47.98%` vs. `56.82%` (`84.4%` retention on strict full-set rubric)

This document breaks down the exact root causes observed in full-set evaluation logs and provides the reproducible data-mixing recipe ([`scripts/build_multihop_constraint_retrofit_mix.py`](../scripts/build_multihop_constraint_retrofit_mix.py)) for v1.1 post-training.

---

## 1. LongBench-v2 Full-503 (`38.77%` vs. `46.72%`) Root-Cause Decomposition

| Component | `Stock Qwen4 (10L)` | `LastKV-Qwen4-Preview (1L)` | Contribution to `-7.95 pp` Gap | Root Cause |
|---|---:|---:|---:|---|
| **Strict ALL Accuracy (`503` items)** | `46.72%` | `38.77%` (`195/503`) | `-7.95 pp` total | Combined effect below |
| **Scored-Only Accuracy (`470/503` completed)** | `~46.7%` | `41.49%` (`195/470`) | `-5.23 pp` real accuracy gap | Multi-hop & dense-table compositional bottleneck |
| **Unscored / CoT Truncation (`33/503 = 6.56%`)** | `<1%` | `6.56%` (`33/503`) | `-2.72 pp` truncation penalty | Extended-thinking self-verification loop exhausts `max_tokens` at `512K–1M` |

### Failure Taxonomy Across Community-Audited Categories

| Failure Mode | `Stock Qwen4 (10L)` Behavior | `LastKV-Qwen4-Preview (1L)` Behavior | Why It Happens Under `10L → 1L` Compression |
|---|---|---|---|
| **1. Cross-Document Multi-Hop QA (3+ hops)** | Intermediate full-attention layers (`L3, L7, L11, L15, L19, L23`) progressively bind hop-1 → hop-2 → hop-3 entities into distinct per-layer KV caches. | Single-hop facts are recalled (`98.8%–100%` on RULER), but chaining 3+ distant facts across separate documents occasionally retrieves the wrong sibling entity. | A single shared donor KV cache (`[L27]`, with `L31/L35/L39` as trailing consumers) encodes one consolidated layer representation rather than 10 per-layer scratchpads; `<0.1%`-compute retrofit under-trained 3+-hop chaining. |
| **2. Long Table Numerical Aggregation** | Preserves separate row/column key projections across middle and late attention layers when comparing 10+ numeric entries. | Accurately locates the table header and nearby rows, but can swap adjacent column numbers when summing across `>64K` tokens of tabular text. | High-frequency numerical keys across many nearly identical rows compete inside a single shared `2 KiB/tok` donor slot. |
| **3. Cross-File Code Symbol Tracing** | Tracks multi-file call graphs (`file_a -> interface -> file_b -> impl`) across layers; scores `64.71%` on SWE-bench-Pro. | Retains `97.0%` (`62.75%`) on agentic SWE-bench-Pro (where tool turns refresh `1C` local context), but drops on single-turn static repo-QA where 4+ indirect imports must be resolved without re-reading. | In single-turn static code QA, indirect imports sit far outside the `C = 2048` local full-KV window and share one donor KV representation. |
| **4. Extended-Thinking CoT Overrun (`33/503`)** | Terminates reasoning trace after locating evidence and commits a final multiple-choice answer. | Re-verifies ambiguous long passages linearly (`chunk 1 -> chunk 2 -> ...`), exhausting the generation token budget before emitting the final option letter (`-2.72 pp` strict penalty). | Same linear enumeration pathology observed in `R21` (`walk46` `--think` mode); fixable directly via bounded-budget & binary-jump CoT supervision. |

---

## 2. ComplexConstraints Criterion-Level Decomposition

Auditing individual rubric criteria on the full multi-document workplace instruction-following and constraint-satisfaction suite reveals a sharp split between **factual recall** and **structural formatting / backtracking**:

| Diagnostic Slice | `Stock Qwen4 (10L)` | `LastKV-Qwen4-Preview (1L)` | Takeaway |
|---|---:|---:|---|
| **Multi-Doc Workplace Rubric (`33` criteria, `3.9K` prompt)** | `96.97%` (`32/33`) | **`84.85%` (`28/33`)** | **100% factual accuracy** (all `4/4` threshold-meeting IDs, phone numbers, call-time shifts `9am→12pm`, and privacy redactions exact). |
| **Lost Criteria on Multi-Doc Rubric (`4/33`)** | `1/33` | `5/33` (`+4` extra misses) | **All 4 extra misses are global structure/negative-exclusion clauses**: (a) opening with a summary table before the required opening memo (`c000`), (b) appending an extra "below-threshold" list forbidden by a negative clause (`c007`), and (c) wording softening ("goal" vs. "believe", `c005`). |
| **Combinatorial Shift-CSP Prompt (`65,536`-tok CoT cap)** | `truncated = True` (`65,536` reasoning tok, empty answer) | `truncated = True` (`65,536` reasoning tok, empty answer) | **Symmetric CoT exhaustion on both `10L` and `1L`**—neither model exited backtracking before the 64K token limit, dragging the 2-task mean equally (`47.98%` vs. `56.82%`). |

**Key Insight**: `LastKV` is **not** hallucinating facts or losing entities in `ComplexConstraints`—it preserves 100% of the quantitative threshold math—but when a long prompt mixes 30+ global structural rules and negative exclusions (`"do NOT include X"`, `"section 1 MUST be Y"`), compressing the prompt header into the shared donor layer slightly weakens adherence to low-salience negative/ordering clauses unless explicitly pinned or reinforced during retrofit.

---

## 3. Actionable v1.1 Retrofit Recipe & Inference Mitigations

### 3.1 Immediate Zero-Retraining Inference Mitigations (Available Today)
1. **Pin Rubric / System Constraint Headers (`R01`)**: Enable `pinned_full_kv_spans` (`LASTKV_PIN_TOOL_SPANS=1` or explicit span offsets) on system instructions, tool schemas, and rubric headers (typically `200–800` tokens -> `<16 MiB` total full KV across all `10` layers) so global ordering and negative constraints bypass donor compression completely.
2. **Bounded Reasoning Budget**: Cap thinking budgets (`max_thinking_tokens` / medium effort) on multiple-choice long-context tasks so the model commits an explicit answer rather than exhausting `max_tokens` (`+2.72 pp` immediate recovery headroom on `LongBench-v2`).

### 3.2 v1.1 Retrofit Post-Training Data Mix (`scripts/build_multihop_constraint_retrofit_mix.py`)

Target **90%+ retention** on both `LongBench-v2` and `ComplexConstraints` by augmenting the `<0.1%`-compute retrofit mixture with four targeted synthetic/distilled families:

| Mixture Slice | Share | Target Failure Mode | Verification Gate |
|---|---:|---|---|
| **Cross-Document 3-Hop & Dense Table Aggregation** | `35%` | `LongBench-v2` multi-hop & numerical table swaps | 3-hop synthetic QA & financial table delta at `32K–256K` |
| **Strict Section-Order & Negative-Exclusion Rubrics** | `25%` | `ComplexConstraints` ordering & `"do NOT include"` drift | Automated rubric checker verifying section order + zero forbidden mentions |
| **Bounded-Budget CoT Early-Commit & Binary-Jump Search** | `20%` | `LongBench-v2` `33/503` truncations & `ComplexConstraints` CSP loops | `0%` truncation rate under `8K–16K` thinking cap |
| **Dynamic Tool Schemas (`R01`) + Repeated-Entity Temporal Binding (`R21`)** | `20%` | Mid-thread tool updates & multi-lap temporal disambiguation | `BFCL` dynamic tools (`≥67%`) & `walk46` (`≥85%`) |

Optional architectural boost at **zero extra KV bytes**: enable **Top-3 Deep-Layer Gated 1-Slot Fusion** (`research/ablations/topk_kv_fusion_ablation.py`, `R18`), which fuses the last 3 full-attention layers into the single shared `2 KiB/tok` slot (`-12.23%` reconstruction MSE on repeated-entity temporal binding).

### Generate a v1.1 Targeted Mix Locally

```bash
python scripts/build_multihop_constraint_retrofit_mix.py \
  --out-jsonl /tmp/lastkv_v1_1_targeted_mix.jsonl \
  --num-samples 600 \
  --seed 42
```
