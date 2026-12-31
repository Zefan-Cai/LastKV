# Verification Report — LastKV on vLLM 0.36.0, TP = 2

Hardware in this report is intentionally generic: a **2-GPU node, tensor parallel size 2 (no
expert parallel)**, vLLM 0.36.0, `--kv-cache-dtype fp8`, `--gpu-memory-utilization 0.90`,
`--max-num-seqs 64`, `--max-num-batched-tokens 8192`, `--max-model-len 1048576`, prefix caching on.
Model: `ZefanCai/LastKV-Qwen4-Preview` (BF16).

## 1. Build / import checks

| check | result |
|---|---|
| `tests/import_smoke.py` (CPU, `CUDA_VISIBLE_DEVICES=""`, patched vLLM copy via `PYTHONPATH`) | 11/11 modules import OK; `SlidingWindowManager.Params` has `sink_len`/`lastkv_max_in_flight_tokens`; overrides and LastKV dispatch parameters present |
| `tests/expand_test.py` (GPU): compressed block-ID → token-index expansion kernel vs a pure-torch reference | token columns identical and valid-count bound holds on 6 rows |
| `tests/xhdual_smoke.py` (GPU): xhdual LastKV kernel with Preview geometry (sliding_1c, sink=1024, dyn adapter on) | Triton compile + launch OK, finite output |

## 2. Service bring-up (TP = 2, no EP)

| item | result |
|---|---|
| startup | health 200; engine init 209.6 s; `/v1/models` → `qwen-lastkv`, `max_model_len = 1048576` |
| basic chat | `Say OK only.` → `OK` in 0.2–0.5 s |
| 203,462-token needle (needle at mid-context, ~100 chunk boundaries crossed) | **HIT** (`ALPHA-7391-BRAVO`), 15.8 s |
| KV cache pool (Donor 1-layer KV + 9 consumer sliding windows + GDN state) | **47,813,273 tokens**, 1M-context max concurrency **45.60×** (base-only) |
| KV cache pool with two runtime LoRA adapters loaded | 42,152,755 tokens, 40.20× |

### KV expansion vs. same-config Qwen4-35B-A3B baseline

| config (same flags: TP=2, fp8 KV, 0.90 util, max_num_seqs 64) | KV pool tokens | 1M-ctx concurrency | vs. baseline |
|---|---:|---:|---:|
| Qwen4-35B-A3B bf16 (full 10-layer KV) | 14,772,585 | 14.09× | 1.00× |
| **LastKV-Qwen4-Preview** | **47,813,273** | **45.60×** | **3.24×** |
| LastKV-Qwen4-Preview + 2 LoRA adapters | 42,152,755 | 40.20× | 2.85× |

## 3. LoRA compatibility with adapters trained on the pre-existing (original) weights

Two runtime per-expert PEFT LoRA adapters (r=16, trained on the original Qwen4-35B-A3B weights
for math and Lean/Gln domains) were loaded on the LastKV Preview server
(`--enable-lora --max-lora-rank 16 --max-loras 4 --max-cpu-loras 4`, aliases `sicm` and
`leancheck`). Both adapters load and serve:

| model alias | math sanity (12 questions, temp 0) |
|---|---|
| `qwen-lastkv` (base Preview) | **12 / 12** |
| `sicm` (math adapter, pre-LastKV weights) | **12 / 12** |
| `leancheck` (Lean/Gln adapter, pre-LastKV weights) | **12 / 12** |

All three also answer short chat correctly (`Say OK only.` → `OK` in ~0.2 s). The adapters were
trained on pre-LastKV weights; this checks that they load and produce coherent, equal-accuracy
responses on the LastKV base, not that they were re-trained for the LastKV attention path.

## 4. Concurrency test

32 concurrent requests, each a ~127,387-token prompt with a **unique** needle in the middle,
`max_tokens=32`, `temperature=0`, model `qwen-lastkv` (all 32 in flight together):

| metric | value |
|---|---|
| requests | 32 concurrent |
| prompt tokens per request | 127,386–127,387 |
| total prompt tokens | 4,076,362 |
| wall time (prefill + decode) | 132.3 s |
| aggregate prompt throughput | 30,816 tok/s |
| per-request latency | min 52.85 s / median 110.97 s / max 132.18 s |
| correct needles | **32 / 32** (28 matched at `max_tokens=32`; the other 4 had the final character of the code cut off by the 32-token cap and matched after retest with `max_tokens=160`: 4/4) |

## 5. Notes / limitations

- HiSparse QSA caches + LastKV raise `NotImplementedError`.
- MTP / `topk_positions_buffer` reuse path is not adapted; serve without speculative decoding.
- KV CPU offload (`--kv-offloading-size`) was not tested with LastKV.
- Expert parallel is orthogonal to the replicated-attention change but was not part of the tested
  configuration (TP=2 only).
- The 4 concurrency mismatches at `max_tokens=32` were output-token truncation, verified by retest.
