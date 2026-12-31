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
    LastKVQwen3_5Config,
    PartialRoPEDualSubspaceAdapter,
    load_lastkv_qwen3_5,
    retrofit_qwen3_5,
)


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
