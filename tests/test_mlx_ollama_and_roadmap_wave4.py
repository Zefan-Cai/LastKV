"""Regression & Parity Tests for Apple Silicon MLX, Ollama/GGUF v3, FP8-K/INT4-V Split-K, CUDA-Graph LSE & Roadmap Wave 4."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lastkv.integrations.mlx import (
    LastKVMLXConfig,
    LastKVMLXTransformer,
    format_mac_memory_table,
    plan_apple_silicon_memory,
    retrofit_mlx_lm_model,
)
from lastkv.integrations.ollama import (
    LastKVGGUFConfig,
    build_ollama_modelfile,
    export_lastkv_gguf,
    inspect_gguf_file,
    recommend_ollama_num_ctx,
)
from lastkv.ops.fused_fp8k_int4v_decode import (
    dequantize_fp8k_int4v,
    fused_fp8k_int4v_splitk_decode,
    quantize_fp8k_int4v,
)
from lastkv.ops.lse_merge import _select_lse_triton_meta, merge_lse_2way

ROOT = Path(__file__).resolve().parents[1]


def test_mlx_full_model_fastpath_twozone_and_rollback():
    cfg = LastKVMLXConfig(
        num_layers=5,
        donor_layer=3,
        hidden_size=64,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        rotary_dim=8,
        vocab_size=128,
        chunk_size=12,
        sink_tokens=2,
    )
    model = LastKVMLXTransformer(cfg, backend="numpy", seed=123)
    rng = np.random.default_rng(1)

    # 1. Short prompt S <= C triggers fastpath only
    short_p = rng.integers(0, 128, size=(1, 8), dtype=np.int64)
    _, sc = model.generate(short_p, max_new_tokens=3)
    assert sc.short_fastpath_hits > 0 and sc.two_zone_hits == 0

    # 2. Long prompt S > C + > 2*C thinking decode rollback matches fresh prefill identically
    long_p = rng.integers(0, 128, size=(1, 32), dtype=np.int64)
    _, lc = model.generate(long_p, max_new_tokens=30, pinned_spans=[(4, 8)])
    assert lc.two_zone_hits > 0
    lc.rollback_to_prompt()

    fresh_out, _ = model.generate(long_p, max_new_tokens=5, pinned_spans=[(4, 8)])
    cur = fresh_out[:, 32:33]
    got = [cur]
    for _ in range(4):
        lg = model.decode_step(cur, lc)
        cur = np.argmax(lg[:, -1, :], axis=-1, keepdims=True).astype(np.int64)
        got.append(cur)
    assert np.array_equal(np.concatenate(got, axis=1), fresh_out[:, 32:37])


def test_mlx_retrofit_hook_and_16gb_macbook_air_planner():
    cfg = LastKVMLXConfig(num_layers=4, donor_layer=2)
    fake_mlx_model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace()) for _ in range(4)])
    )
    cache = retrofit_mlx_lm_model(fake_mlx_model, cfg)
    assert fake_mlx_model.lastkv_cache is cache
    assert fake_mlx_model.model.layers[2].self_attn.lastkv_is_donor is True
    assert fake_mlx_model.model.layers[0].self_attn.lastkv_is_donor is False

    # 16GB MacBook Air 9B Q4 + BF16 KV: Full-KV capped near ~48K, LastKV unlocks >= 256K
    plan = plan_apple_silicon_memory("16GB MacBook Air", "dense-9b", weight_quant="q4", kv_quant="bf16")
    assert plan.fits_model
    assert plan.lastkv_max_ctx_tokens >= 262_144
    assert plan.lastkv_max_ctx_tokens > plan.full_kv_max_ctx_tokens * 5
    table = format_mac_memory_table([plan])
    assert "16GB MacBook Air" in table and "dense-9b" in table


def test_gguf_v3_roundtrip_and_ollama_bundle_cli():
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "export_ollama_bundle.py"),
                "--preset",
                "qwen3.5-4b",
                "--hardware",
                "16gb-mac",
                "--out-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Exported GGUF v3 adapter" in proc.stdout
        gguf_p = out_dir / "lastkv-adapters.gguf"
        mf_p = out_dir / "Modelfile"
        assert gguf_p.is_file() and mf_p.is_file()

        parsed = inspect_gguf_file(gguf_p, load_tensors=True)
        assert parsed["version"] == 3
        assert parsed["metadata"]["qwen3_5.lastkv.donor_layer"] == 23
        assert parsed["metadata"]["qwen3_5.lastkv.chunk_size"] == 2048
        assert parsed["metadata"]["qwen3_5.lastkv.sink_tokens"] == 256
        assert "blk.3.lastkv.mk_rope_a" in parsed["arrays"]
        assert parsed["arrays"]["blk.3.lastkv.mk_rope_a"].dtype == np.float16

        mf_txt = mf_p.read_text(encoding="utf-8")
        assert "ADAPTER ./lastkv-adapters.gguf" in mf_txt
        assert "PARAMETER num_ctx" in mf_txt

        # Verify direct API round-trip with F32 exact equality
        cfg = LastKVGGUFConfig(arch="qwen4", donor_layer=27, consumer_layers=(3, 39))
        arr = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)
        direct_p = out_dir / "direct.gguf"
        export_lastkv_gguf(direct_p, cfg, {"blk.3.lastkv.mk_rope_a": arr}, dtype="f32")
        p2 = inspect_gguf_file(direct_p, load_tensors=True)
        assert np.allclose(p2["arrays"]["blk.3.lastkv.mk_rope_a"], arr, atol=1e-6)
        spec = recommend_ollama_num_ctx("dense-9b", "16gb-mac")
        assert spec.num_ctx >= 131_072
        assert "FROM ./dense-9b-lastkv-q4_k_m.gguf" in build_ollama_modelfile(spec)


def test_fused_fp8k_int4v_splitk_decode_parity_and_compression():
    torch.manual_seed(2027)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    B, Hq, Hkv, S, D = 2, 16, 2, 2048, 256

    q = torch.randn(B, Hq, 1, D, device=device, dtype=dtype) * 0.2
    k = torch.randn(B, Hkv, S, D, device=device, dtype=dtype)
    v = torch.randn(B, Hkv, S, D, device=device, dtype=dtype)

    cache = quantize_fp8k_int4v(k, v, group_size=64)
    bf16_bytes = (k.numel() + v.numel()) * 2
    comp_ratio = bf16_bytes / cache.nbytes()
    assert comp_ratio >= 2.45, f"Expected >=2.45x compression vs BF16, got {comp_ratio:.2f}x"

    # Compare fused Triton Split-K output against exact FP32 oracle over dequantized K/V
    out_fused, lse_fused = fused_fp8k_int4v_splitk_decode(q, cache, num_splits=8, return_lse=True)
    kd, vd = dequantize_fp8k_int4v(cache, dtype=torch.float32)
    ke = kd.repeat_interleave(Hq // Hkv, dim=1)
    ve = vd.repeat_interleave(Hq // Hkv, dim=1)
    logits = torch.matmul(q.float(), ke.transpose(-1, -2)) * (D ** -0.5)
    lse_ref = torch.logsumexp(logits, dim=-1)
    out_ref = torch.matmul(torch.softmax(logits, dim=-1), ve)

    max_err_o = (out_fused.float() - out_ref).abs().max().item()
    max_err_lse = (lse_fused.float() - lse_ref).abs().max().item()
    tol_o = 5e-3 if dtype == torch.bfloat16 else 1e-4
    assert max_err_o <= tol_o, f"FP8-K/INT4-V output max_err={max_err_o}"
    assert max_err_lse <= 2e-3, f"FP8-K/INT4-V LSE max_err={max_err_lse}"


def test_lse_merge_cudagraph_capture_and_blackwell_meta():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    br, nw, ns = _select_lse_triton_meta(device, 256, 32)
    assert br in (4, 8, 16) and nw in (2, 4, 8) and ns >= 2

    B, H, Q, D = 2, 16, 1, 256
    o1 = torch.randn(B, H, Q, D, device=device, dtype=torch.bfloat16)
    o2 = torch.randn(B, H, Q, D, device=device, dtype=torch.bfloat16)
    l1 = torch.randn(B, H, Q, device=device, dtype=torch.float32)
    l2 = torch.randn(B, H, Q, device=device, dtype=torch.float32)
    out_buf = torch.empty_like(o1)
    lse_buf = torch.empty_like(l1)

    # Warmup before CUDA Graph capture
    for _ in range(3):
        merge_lse_2way(o1, l1, o2, l2, layout="bhsd", out=(out_buf, lse_buf))
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        merge_lse_2way(o1, l1, o2, l2, layout="bhsd", out=(out_buf, lse_buf))
    g.replay()
    torch.cuda.synchronize()

    ref_o, ref_l = merge_lse_2way(o1, l1, o2, l2, layout="bhsd", use_triton=False)
    assert (out_buf.float() - ref_o.float()).abs().max().item() <= 2e-3
    assert (lse_buf.float() - ref_l.float()).abs().max().item() <= 1e-4


def test_r21_r01_retrofit_mixer_and_r12_analyzers():
    # 1. Verify R21 + R01 expanded mixer categories & anti-recency probes
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_multihop_constraint_retrofit_mix as mixer
    import analyze_failure_cases_jsonl as fc_analyzer
    import audit_perfbench_kl_buckets as kl_audit

    samples = mixer.build_targeted_mix(num_samples=60, seed=7, distractor_paras=2)
    cats = {s["category"] for s in samples}
    assert {
        "multihop_table_qa",
        "strict_rubric_constraints",
        "bounded_cot_csp",
        "repeated_entity_state_transitions",
        "single_unique_recall",
        "early_and_dynamic_tool_call",
    }.issubset(cats)
    probes = {s.get("sub_probe") for s in samples if s["category"] == "repeated_entity_state_transitions"}
    assert {"double_update_query_first_old", "aba_rollback_dual_entity", "before_after_transition"}.issubset(probes)
    tool_rows = [s for s in samples if s["category"] == "early_and_dynamic_tool_call"]
    assert all(len(r["checks"]["pinned_char_spans"]) == 2 for r in tool_rows)

    # 2. Verify R12 combinatorial failure analyzer
    summary = fc_analyzer.analyze_failure_jsonl(ROOT / "benchmarks" / "evals" / "failure_cases_longbench_v2.jsonl")
    assert summary["n_cases"] == 24
    assert "retrieval+reasoning_joint" in summary["combinatorial_buckets"]
    assert "retrieval_only" in summary["combinatorial_buckets"]
    assert "reasoning_only" in summary["combinatorial_buckets"]
    assert summary["unstable_across_seeds_count"] > 0

    # 3. Verify R12 perfbench kl suite_d auditor
    rep = kl_audit.audit_perfbench_json(
        ROOT / "benchmarks" / "results" / "roadmap_2026" / "llm_perf_bench_qwen4_h100.json"
    )
    assert len(rep["models"]) >= 1
    assert json.dumps(rep)


def test_qwen35_9b_macbook_air_planner_and_zero_align_think_close():
    from lastkv.integrations.mlx import plan_apple_silicon_memory

    p_bf16 = plan_apple_silicon_memory("16GB MacBook Air", "qwen3.5-9b", weight_quant="q4", kv_quant="bf16")
    p_fp8 = plan_apple_silicon_memory("16GB MacBook Air", "qwen3.5-9b", weight_quant="q4", kv_quant="fp8")
    assert p_bf16.fits_model and p_fp8.fits_model
    assert p_bf16.kv_compression_x == 8.0
    assert p_bf16.lastkv_max_ctx_tokens >= 524_288
    assert p_fp8.lastkv_max_ctx_tokens == 1_048_576
    assert p_bf16.cold_resume_io_speedup_x >= 6.0

    # Verify think-close transition boost & zero-alignment trailing mask logic on token weighting
    from lastkv.models.qwen3_5.train_qwen3_5_lastkv import MultiSourceLongDataStreamer

    st = object.__new__(MultiSourceLongDataStreamer)
    st._im_start_id = 10
    st._im_end_id = 11
    st._asst_id = 12
    st._think_start_id = 13
    st._think_end_id = 14
    st.eos_id = 2
    st.seq_len = 128
    st.arrow_files = []
    st._jsonl_index = [("dummy", 0)]
    st.rng = __import__("random").Random(7)

    # user turn + assistant turn with 40 think body tokens (>=32 assistant tokens) + </think> + 4 answer tokens
    ids = [10, 99, 100, 101, 11, 10, 12, 13] + [50] * 40 + [14, 60, 61, 62, 11]
    w_next, ce_next = st._assistant_token_weights_and_ce(
        ids,
        ctx_weight=1.0,
        asst_weight=4.0,
        think_boost_tokens=4,
        think_boost_weight=6.0,
        think_close_tokens=5,
        think_close_weight=14.0,
        answer_boost_weight=12.0,
        onpolicy_answer_ce=True,
    )
    end_idx = ids.index(14)  # position of </think> in ids -> position end_idx-1 in w_next
    # Last 5 reasoning tokens leading into </think> must be boosted to 14.0
    assert all(w_next[j - 1] >= 14.0 for j in range(end_idx - 5, end_idx + 1))
    # Answer tokens after </think> get CE mask = 1.0, while <think> body gets CE = 0.0
    assert ce_next[end_idx - 1] == 1.0
    assert ce_next[end_idx - 3] == 0.0

    # Verify align_agt_at_zero places ids at position 0 and zero-masks all trailing filler tokens
    st._read_jsonl_record = lambda: (list(ids), None)
    st._fill_general_ids = lambda n: [77] * n
    x_t, kl_w_t, ce_w_t, tag = st.sample(
        device=torch.device("cpu"),
        sink_tokens=8,
        chunk_size=16,
        recall_mix_ratio=0.0,
        agentic_ratio=1.0,
        ctx_weight=1.0,
        asst_think_weight=4.0,
        think_boost_tokens=4,
        think_boost_weight=6.0,
        think_close_tokens=5,
        think_close_weight=14.0,
        answer_boost_weight=12.0,
        onpolicy_answer_ce=True,
        align_agt_at_zero=True,
    )
    assert tag == "AGT"
    assert x_t[0, : len(ids)].tolist() == ids
    assert x_t[0, len(ids)].item() == 2  # eos separator right after valid trajectory
    assert float(kl_w_t[0, len(ids) - 1 :].abs().max().item()) == 0.0
    assert float(ce_w_t[0, len(ids) - 1 :].abs().max().item()) == 0.0
    assert float(kl_w_t[0, end_idx - 1].item()) >= 14.0
