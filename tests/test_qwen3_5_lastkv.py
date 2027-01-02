"""Unit tests for Qwen3.5 Hybrid GDN + Full-Attention ``N -> 1L`` LastKV Retrofit & Pinned Spans."""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

from lastkv.models.hf_retrofit.pinned_spans import (
    detect_tool_schema_spans_in_text,
    normalize_pinned_spans,
    pinned_block_ids_for_spans,
)
from lastkv.models.qwen3_5 import (
    CrossHeadPartialRoPEAdapter,
    LastKVQwen3_5Config,
    PartialRoPEDualSubspaceAdapter,
    load_lastkv_qwen3_5,
    retrofit_qwen3_5,
)
from lastkv.ops.xh_flash_attn import xh4_causal_attn_with_lse, xh4_causal_attn_with_lse_ref


def _tiny_qwen3_5_model(device: torch.device):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        use_cache=True,
    )
    return Qwen3_5ForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()


def test_partial_rope_adapter_identity_init() -> None:
    ad = PartialRoPEDualSubspaceAdapter(num_kv_heads=4, num_q_heads=16, head_dim=64, rotary_dim=16, dyn_rank=16)
    q = torch.randn(2, 16, 12, 64)
    o = torch.randn(2, 16, 12, 64)
    assert torch.allclose(ad.project_query(q), q, atol=1e-5)
    assert torch.allclose(ad.project_donor_output(o, q_raw_bhsd=q), o, atol=1e-5)


def test_pinned_spans_normalization_and_detection() -> None:
    assert normalize_pinned_spans([(10, 20), (15, 25), (2, 5)], seq_len=22) == [(2, 5), (10, 22)]
    assert normalize_pinned_spans([(0, 10), (20, 30)], max_pinned_tokens=12) == [(8, 10), (20, 30)]
    assert pinned_block_ids_for_spans([(16, 35)], block_size=16) == {1, 2}

    txt = 'System intro. <tools>{"name": "get_weather"}</tools> User query. <tools>{"name": "book_flight"}</tools>'
    spans = detect_tool_schema_spans_in_text(txt)
    assert len(spans) == 2
    assert txt[spans[0][0] : spans[0][1]] == '<tools>{"name": "get_weather"}</tools>'
    assert txt[spans[1][0] : spans[1][1]] == '<tools>{"name": "book_flight"}</tools>'


def test_qwen3_5_short_bypass_parity_and_full_pipeline() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    base = _tiny_qwen3_5_model(device)
    wrapped = retrofit_qwen3_5(
        base,
        LastKVQwen3_5Config(
            donor_layers=(3,),
            chunk_size=16,
            sink_tokens=4,
            dyn_rank=8,
            gated_dyn=True,
            use_fla_gdn=False,
        ),
    )

    # 1. Short-context bypass (S <= C): bit-exact parity with force_full_kv=True
    x_short = torch.randint(0, 256, (1, 12), device=device)
    with torch.no_grad():
        h_full = wrapped.forward_hidden(x_short, force_full_kv=True)
        h_lkv = wrapped.forward_hidden(x_short, force_full_kv=False)
    assert torch.allclose(h_full, h_lkv, atol=1e-4, rtol=1e-4)

    # 2. Long-context forward + backward across chunk-streaming (0..3) AND trailing Split-DAG (4..7)
    x_long = torch.randint(0, 256, (1, 40), device=device)
    wrapped.train()
    out = wrapped(x_long, labels=x_long, pinned_full_kv_spans=[(6, 12)])
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert wrapped.adapters["7"].mv.grad is not None and wrapped.adapters["7"].mv.grad.abs().sum() > 0

    # 3. Prefill + autoregressive generation parity with forward_hidden (no pinned spans)
    wrapped.eval()
    with torch.no_grad():
        logits_fwd = wrapped(x_long[:, :36], return_logits=True)["logits"][:, -1, :]
        seq, rep = wrapped.prefill_and_generate(x_long[:, :36], max_new_tokens=4)
    assert seq.shape == (1, 40)
    assert int(seq[0, 36].item()) == int(logits_fwd.argmax(dim=-1).item())
    assert rep["asymptotic_kv_compression"] == pytest.approx(2.0)

    # 4. Export + reload round-trip parity
    with tempfile.TemporaryDirectory() as tmpdir:
        wrapped.export_lastkv_checkpoint(tmpdir)
        assert os.path.isfile(os.path.join(tmpdir, "lastkv_alphas.safetensors"))
        reloaded = load_lastkv_qwen3_5(tmpdir, device=device, dtype=torch.float32)
        reloaded.retrofit_config.use_fla_gdn = False
        reloaded.eval()
        with torch.no_grad():
            h1 = wrapped.forward_hidden(x_long)
            h2 = reloaded.forward_hidden(x_long)
        assert torch.allclose(h1, h2, atol=1e-4, rtol=1e-4)


def test_qwen3_5_anneal_attn_loss_and_fp32_master_adamw() -> None:
    from lastkv.models.qwen3_5.train_qwen3_5_lastkv import FP32MasterAdamW, _configure_param_groups

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    base = _tiny_qwen3_5_model(device)
    teacher = retrofit_qwen3_5(
        base,
        LastKVQwen3_5Config(
            donor_layers=(3,), chunk_size=16, sink_tokens=4, dyn_rank=0, gated_dyn=False, use_dual_subspace=False, use_fla_gdn=False
        ),
    )
    student = retrofit_qwen3_5(
        _tiny_qwen3_5_model(device),
        LastKVQwen3_5Config(
            donor_layers=(3,), chunk_size=16, sink_tokens=4, dyn_rank=8, gated_dyn=True, use_fla_gdn=False
        ),
    )
    x = torch.randint(0, 256, (1, 48), device=device)

    # Teacher full-KV attn capture
    t_aux = {"collect_attn_out": True}
    with torch.no_grad():
        teacher.forward_hidden(x, force_full_kv=True, aux_collector=t_aux)
    assert 7 in t_aux["attn_out"]
    assert t_aux["attn_out"][7].shape == (1, 4, 48 - 20, 32)

    # Anneal lam=0.0 touches adapter params cleanly (DDP find_unused_parameters=False safe)
    groups, counts, _, _ = _configure_param_groups(
        student,
        stage="joint",
        lr=1e-4,
        mkmv_lr=5e-4,
        dyn_lr=2e-4,
        donor_write_lr=2e-4,
        gdn_lr=5e-5,
        unfreeze_mlp=True,
        mlp_lr=3e-5,
    )
    assert counts["mkmv"] > 0 and counts["donor_write_bus"] > 0 and counts["gdn_attn"] > 0 and counts["mlp"] > 0
    opt = FP32MasterAdamW(groups)

    student.train()
    h_p1 = student.forward_hidden(x, anneal_lambda_map={7: 0.0}, teacher_aux=t_aux)
    h_p1.pow(2).mean().backward()
    assert student.adapters["7"].mv.grad is not None
    opt.zero_grad()

    # Anneal lam=0.5 produces finite attn_losses with non-zero grad
    t_aux["attn_losses"] = []
    h_p2 = student.forward_hidden(x, anneal_lambda_map={7: 0.5}, teacher_aux=t_aux)
    assert len(t_aux["attn_losses"]) == 1
    loss = h_p2.pow(2).mean() + t_aux["attn_losses"][0]
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    assert student.adapters["7"].mv.isfinite().all()


def test_qwen3_5_chunked_kl_with_agentic_ce_weights() -> None:
    from lastkv.models.qwen3_5.train_qwen3_5_lastkv import _chunked_deep_topk_kl_and_ce

    torch.manual_seed(11)
    B, S, D, V, K = 1, 32, 32, 64, 16
    s_h = torch.randn(B, S, D, requires_grad=True)
    t_h = torch.randn(B, S, D)
    lm_w = torch.randn(V, D)
    ids = torch.randint(0, V, (B, S))
    with torch.no_grad():
        t_lp = torch.log_softmax(torch.nn.functional.linear(t_h, lm_w).float(), dim=-1)
        t_top_lp, t_top_idx = torch.topk(t_lp, k=K, dim=-1)
    ce_mask = torch.zeros(B, S, dtype=torch.float32)
    ce_mask[:, 20:] = 1.0

    out0 = _chunked_deep_topk_kl_and_ce(
        s_h, lm_w, ids, t_top_idx, t_top_lp, chunk_size=8, ce_weight=0.0, ce_token_weights=None
    )
    assert out0["ce_loss"].item() == 0.0
    out1 = _chunked_deep_topk_kl_and_ce(
        s_h, lm_w, ids, t_top_idx, t_top_lp, chunk_size=8, ce_weight=0.35, ce_token_weights=ce_mask
    )
    assert torch.isfinite(out1["loss"]) and out1["ce_loss"].item() > 0.0
    assert torch.allclose(out0["kl_loss"], out1["kl_loss"], atol=1e-5)
    out1["loss"].backward()
    assert s_h.grad is not None and torch.isfinite(s_h.grad).all()


def test_qwen3_5_long_tiled_split_dag_parity_and_grad() -> None:
    """Per-tile checkpointed Split-DAG (used at 131K/256K) must match untiled forward & backward gradients."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(23)
    base_ref = _tiny_qwen3_5_model(device)
    base_tiled = _tiny_qwen3_5_model(device)
    base_tiled.load_state_dict(base_ref.state_dict())

    m_ref = retrofit_qwen3_5(
        base_ref,
        LastKVQwen3_5Config(
            donor_layers=(3,), chunk_size=16, sink_tokens=4, dyn_rank=8, gated_dyn=True, use_fla_gdn=False, gradient_checkpointing=False
        ),
    )
    m_tiled = retrofit_qwen3_5(
        base_tiled,
        LastKVQwen3_5Config(
            donor_layers=(3,), chunk_size=16, sink_tokens=4, dyn_rank=8, gated_dyn=True, use_fla_gdn=False, gradient_checkpointing=True
        ),
    )
    m_tiled.adapters.load_state_dict(m_ref.adapters.state_dict())
    # Force all sub-tile checkpoint paths (incl. segmented trailing GDN) at small S=64
    m_tiled._proj_tile = 16
    m_tiled._finish_tile = 16
    m_tiled._attn_query_tile = 16
    m_tiled._gdn_split_dag_tile = 16
    m_tiled._split_dag_subckpt_min_s = 32

    x = torch.randint(0, 256, (1, 64), device=device)
    m_ref.train()
    m_tiled.train()
    h_ref = m_ref.forward_hidden(x)
    h_tiled = m_tiled.forward_hidden(x)
    assert torch.allclose(h_ref, h_tiled, atol=1e-5, rtol=1e-5)

    h_ref.pow(2).mean().backward()
    h_tiled.pow(2).mean().backward()
    assert torch.allclose(m_ref.adapters["7"].mv.grad, m_tiled.adapters["7"].mv.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(m_ref.adapters["7"].dyno_w2.grad, m_tiled.adapters["7"].dyno_w2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        m_ref.text_model.layers[3].self_attn.k_proj.weight.grad,
        m_tiled.text_model.layers[3].self_attn.k_proj.weight.grad,
        atol=1e-4,
        rtol=1e-4,
    )
    assert torch.allclose(
        m_ref.text_model.layers[4].linear_attn.out_proj.weight.grad,
        m_tiled.text_model.layers[4].linear_attn.out_proj.weight.grad,
        atol=1e-4,
        rtol=1e-4,
    )
    assert torch.allclose(
        m_ref.text_model.layers[7].mlp.down_proj.weight.grad,
        m_tiled.text_model.layers[7].mlp.down_proj.weight.grad,
        atol=1e-4,
        rtol=1e-4,
    )


def test_cross_head_adapter_identity_bus_only_and_roundtrip() -> None:
    from lastkv.models.qwen3_5.train_qwen3_5_lastkv import _configure_param_groups

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(31)

    # 1. Exact identity init on real Qwen3.5-4B head geometry
    ad = CrossHeadPartialRoPEAdapter(
        num_kv_heads=4, num_q_heads=16, head_dim=256, rotary_dim=64, dyn_rank=32
    ).to(device)
    q = torch.randn(2, 16, 8, 256, device=device)
    q_xh = ad.project_query_xh(q)
    assert q_xh.shape == (2, 16, 8, 4, 256)
    for o in range(4):
        for h in range(4):
            sl = q_xh[:, o * 4 : (o + 1) * 4, :, h, :]
            if h == o:
                assert torch.allclose(sl, q[:, o * 4 : (o + 1) * 4], atol=1e-5)
            else:
                assert torch.allclose(sl, torch.zeros_like(sl), atol=1e-6)
    o_xh = torch.randn(2, 16, 8, 4, 256, device=device)
    o_out = ad.project_donor_output_xh(o_xh, q_raw_bhsd=q)
    for o in range(4):
        assert torch.allclose(o_out[:, o * 4 : (o + 1) * 4], o_xh[:, o * 4 : (o + 1) * 4, :, o, :], atol=1e-5)

    # 2. Tiny model forward, bus_only param freeze, backward, prefill_and_generate, and export/reload
    base = _tiny_qwen3_5_model(device)
    wrapped = retrofit_qwen3_5(
        base,
        LastKVQwen3_5Config(
            donor_layers=(3,),
            chunk_size=16,
            sink_tokens=4,
            use_cross_head=True,
            dyn_rank=8,
            gated_dyn=True,
            use_fla_gdn=False,
        ),
    )
    groups, counts, _, _ = _configure_param_groups(
        wrapped, stage="bus_only", mkmv_lr=4e-4, dyn_lr=2.5e-4, donor_write_lr=1.5e-5, unfreeze_mlp=True
    )
    assert set(counts.keys()) == {"mkmv", "dyn_adapter", "donor_write_bus"}
    for g in groups:
        if g["name"] == "dyn_adapter":
            assert g["weight_decay"] == pytest.approx(0.01)
        else:
            assert g["weight_decay"] == pytest.approx(0.0)
    # MLP, GDN, and consumer self_attn must be 100% frozen!
    for l_idx, layer in enumerate(wrapped.text_model.layers):
        assert not any(p.requires_grad for p in layer.mlp.parameters())
        if wrapped.layer_types[l_idx] == "linear_attention":
            assert not any(p.requires_grad for p in layer.linear_attn.parameters())
        elif l_idx not in wrapped.donor_set:
            assert not any(p.requires_grad for p in layer.self_attn.parameters())

    x_long = torch.randint(0, 256, (1, 44), device=device)
    wrapped.train()
    out = wrapped(x_long, labels=x_long)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert wrapped.adapters["7"].xh_mv.grad is not None and wrapped.adapters["7"].xh_mv.grad.abs().sum() > 0
    assert wrapped.adapters["7"].xh_rope_a.grad is not None and wrapped.adapters["7"].xh_rope_a.grad.abs().sum() > 0
    assert wrapped.text_model.layers[3].self_attn.k_proj.weight.grad is not None

    wrapped.eval()
    with torch.no_grad():
        logits_fwd = wrapped(x_long[:, :36], return_logits=True)["logits"][:, -1, :]
        seq, _ = wrapped.prefill_and_generate(x_long[:, :36], max_new_tokens=4)
    assert int(seq[0, 36].item()) == int(logits_fwd.argmax(dim=-1).item())

    with tempfile.TemporaryDirectory() as tmpdir:
        wrapped.export_lastkv_checkpoint(tmpdir)
        reloaded = load_lastkv_qwen3_5(tmpdir, device=device, dtype=torch.float32)
        assert reloaded.retrofit_config.use_cross_head is True
        reloaded.retrofit_config.use_fla_gdn = False
        reloaded.eval()
        with torch.no_grad():
            assert torch.allclose(wrapped.forward_hidden(x_long), reloaded.forward_hidden(x_long), atol=1e-4, rtol=1e-4)


def test_xh4_causal_attn_triton_fwd_and_bwd_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton xh4 kernel test")
    device = torch.device("cuda")
    torch.manual_seed(42)
    B, H_q, H_kv, D = 1, 16, 4, 256
    C, sink = 64, 32

    for c_start, Q, S_don in [(64, 80, 144), (160, 96, 200)]:
        q0 = (torch.randn(B, H_q, Q, H_kv, D, device=device, dtype=torch.bfloat16) * 0.25).detach()
        k0 = (torch.randn(B, H_kv, S_don, D, device=device, dtype=torch.bfloat16) * 0.25).detach()
        v0 = (torch.randn(B, H_kv, S_don, D, device=device, dtype=torch.bfloat16) * 0.25).detach()

        q_tri = q0.clone().requires_grad_(True)
        k_tri = k0.clone().requires_grad_(True)
        v_tri = v0.clone().requires_grad_(True)
        o_tri, lse_tri = xh4_causal_attn_with_lse(
            q_tri, k_tri, v_tri, c_start=c_start, chunk_size=C, sink_tokens=sink, softmax_scale=D**-0.5
        )

        q_ref = q0.clone().requires_grad_(True)
        k_ref = k0.clone().requires_grad_(True)
        v_ref = v0.clone().requires_grad_(True)
        o_ref, lse_ref = xh4_causal_attn_with_lse_ref(
            q_ref, k_ref, v_ref, c_start=c_start, chunk_size=C, sink_tokens=sink, softmax_scale=D**-0.5
        )

        o_err = (o_tri.float() - o_ref.float()).abs().max().item()
        fin = torch.isfinite(lse_ref)
        assert torch.equal(torch.isfinite(lse_tri), fin)
        lse_err = (lse_tri[fin] - lse_ref[fin]).abs().max().item() if fin.any() else 0.0
        assert o_err < 1.5e-2, f"o_err={o_err} (c_start={c_start})"
        assert lse_err < 2.5e-2, f"lse_err={lse_err} (c_start={c_start})"

        # Test backward through BOTH o_xh AND lse (matching 2-way LSE merge!)
        go = torch.randn_like(o_tri) * 0.25
        gl = torch.randn_like(lse_tri) * 0.1
        loss_tri = (o_tri.float() * go.float()).sum() + (torch.where(fin, lse_tri, 0.0) * gl).sum()
        loss_ref = (o_ref.float() * go.float()).sum() + (torch.where(fin, lse_ref, 0.0) * gl).sum()
        loss_tri.backward()
        loss_ref.backward()

        dq_err = (q_tri.grad.float() - q_ref.grad.float()).abs().max().item()
        dk_err = (k_tri.grad.float() - k_ref.grad.float()).abs().max().item()
        dv_err = (v_tri.grad.float() - v_ref.grad.float()).abs().max().item()
        dv_rel = dv_err / max(v_ref.grad.float().abs().max().item(), 1e-6)
        dk_rel = dk_err / max(k_ref.grad.float().abs().max().item(), 1e-6)
        dq_rel = dq_err / max(q_ref.grad.float().abs().max().item(), 1e-6)
        print(
            f"[XH4-GRAD c_start={c_start}] o={o_err:.5f} lse={lse_err:.5f} "
            f"dq={dq_err:.5f}(rel={dq_rel:.4f}) dk={dk_err:.5f}(rel={dk_rel:.4f}) dv={dv_err:.5f}(rel={dv_rel:.4f})",
            flush=True,
        )
        assert dq_err < 2.5e-2 and dq_rel < 2e-2, f"dq_err={dq_err}, rel={dq_rel} (c_start={c_start})"
        assert dk_err < 2.5e-2 and dk_rel < 2e-2, f"dk_err={dk_err}, rel={dk_rel} (c_start={c_start})"
        assert dv_err < 2.5e-2 and dv_rel < 2e-2, f"dv_err={dv_err}, rel={dv_rel} (c_start={c_start})"
