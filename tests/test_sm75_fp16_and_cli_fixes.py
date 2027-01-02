"""Regression tests for GitHub Issues #8, #9, #10, and #11 (CLI export, sm_75 Turing compat, FP8 gate, FP16 paged QSA)."""

from __future__ import annotations

import os

import pytest
import torch


def test_issue8_cli_retrofit_out_dir_exports_tokenizer_and_reloads(tmp_path) -> None:
    """Issue #8: `lastkv retrofit --out-dir` must pass & persist tokenizer cleanly on non-Qwen3.5 HF models."""
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from lastkv.cli import main
    from lastkv.models.hf_retrofit import load_lastkv_retrofitted

    src_dir = tmp_path / "tiny_llama_src"
    out_dir = tmp_path / "tiny_llama_out"
    src_dir.mkdir()

    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = transformers.LlamaForCausalLM(cfg)
    model.save_pretrained(str(src_dir), safe_serialization=True)

    vocab = {f"tok{i}": i for i in range(64)}
    vocab["<unk>"] = 0
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tok_backend, unk_token="<unk>")
    tok.save_pretrained(str(src_dir))

    rc = main(
        [
            "retrofit",
            "--model",
            str(src_dir),
            "--out-dir",
            str(out_dir),
            "--chunk-size",
            "8",
            "--sink-tokens",
            "4",
            "--dyn-rank",
            "4",
            "--cpu",
        ]
    )
    assert rc == 0
    assert (out_dir / "lastkv_alphas.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer.json").is_file() or (out_dir / "tokenizer_config.json").is_file()

    reloaded = load_lastkv_retrofitted(str(out_dir), device=torch.device("cpu"), dtype=torch.float32)
    ids = torch.randint(0, 64, (1, 20))
    out = reloaded(ids)
    logits = out["logits"] if isinstance(out, dict) else out.logits
    assert logits.shape == (1, 20, 64)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_issue9_sm75_turing_gate_sliding_1c_and_qwen35(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    """Issue #9: sliding_1c kernels & Qwen3.5 CUDA S>=16 path must gate FlashAttention on sm_80+ and run on sm_75."""
    from lastkv.ops.sliding_1c_kernels import (
        dispatch_single_zone_causal_attn,
        sliding_1c_fullseq_attn,
        sliding_2zone_attn_v2,
    )
    from lastkv.ops.xh_flash_attn import xh4_causal_attn_with_lse

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        dtype = torch.float32

    torch.manual_seed(17)
    B, S, Hq, Hkv, D = 1, 64, 4, 2, 32
    C = 16
    q = torch.randn(B, S, Hq, D, device=device, dtype=dtype, requires_grad=True)
    ko = torch.randn(B, S, Hkv, D, device=device, dtype=dtype, requires_grad=True)
    vo = torch.randn(B, S, Hkv, D, device=device, dtype=dtype, requires_grad=True)
    kd = torch.randn(B, S, Hkv, D, device=device, dtype=dtype, requires_grad=True)
    vd = torch.randn(B, S, Hkv, D, device=device, dtype=dtype, requires_grad=True)

    # Native reference output before simulating sm_75
    with torch.no_grad():
        ref_1z = dispatch_single_zone_causal_attn(q, ko, vo, window_size=C)
        ref_2z = sliding_2zone_attn_v2(q[:, C:], ko, vo, kd[:, : S - C], vd[:, : S - C], window_size=C)
        ref_fs = sliding_1c_fullseq_attn(q, ko, vo, kd, vd, window_size=C)

    if device.type == "cuda":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (7, 5))

        def _forbid_fa(*args, **kwargs):
            raise RuntimeError("FlashAttention only supports Ampere GPUs or newer.")

        monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention", _forbid_fa)

    # Forward + backward under emulated Turing sm_75 (S=64 >= 16!)
    o_1z = dispatch_single_zone_causal_attn(q, ko, vo, window_size=C)
    o_2z = sliding_2zone_attn_v2(q[:, C:], ko, vo, kd[:, : S - C], vd[:, : S - C], window_size=C)
    o_fs = sliding_1c_fullseq_attn(q, ko, vo, kd, vd, window_size=C)
    (o_1z.float().pow(2).mean() + o_2z.float().pow(2).mean() + o_fs.float().pow(2).mean()).backward()

    tol = 3e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
    assert torch.isfinite(o_1z).all() and (o_1z.float() - ref_1z.float()).abs().max().item() < tol
    assert torch.isfinite(o_2z).all() and (o_2z.float() - ref_2z.float()).abs().max().item() < tol
    assert torch.isfinite(o_fs).all() and (o_fs.float() - ref_fs.float()).abs().max().item() < tol
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert kd.grad is not None and torch.isfinite(kd.grad).all()

    # Cross-head donor op under sm_75
    q_xh = torch.randn(1, 4, 24, 4, 256, device=device, dtype=dtype, requires_grad=True)
    k_don = torch.randn(1, 4, 48, 256, device=device, dtype=dtype, requires_grad=True)
    v_don = torch.randn(1, 4, 48, 256, device=device, dtype=dtype, requires_grad=True)
    o_xh, lse_xh = xh4_causal_attn_with_lse(q_xh, k_don, v_don, c_start=24, chunk_size=16, sink_tokens=4)
    (o_xh.float().pow(2).mean() + lse_xh.mean() * 0.01).backward()
    assert torch.isfinite(o_xh).all() and q_xh.grad is not None and torch.isfinite(q_xh.grad).all()

    # Tiny Qwen3.5 model forward + backward with S=48 >= 16 under emulated sm_75
    transformers = pytest.importorskip("transformers")
    if hasattr(transformers, "Qwen3_5ForCausalLM"):
        from lastkv.models.qwen3_5 import LastKVQwen3_5Config, retrofit_qwen3_5

        qcfg = transformers.Qwen3_5TextConfig(
            vocab_size=128,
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
        )
        base = transformers.Qwen3_5ForCausalLM(qcfg).to(device=device, dtype=dtype)
        wrapped = retrofit_qwen3_5(
            base,
            LastKVQwen3_5Config(
                donor_layers=(7,),
                chunk_size=16,
                sink_tokens=4,
                dyn_rank=8,
                use_fla_gdn=False,
            ),
        )
        ids = torch.randint(0, 128, (1, 48), device=device)
        out = wrapped(ids)
        logits = out["logits"] if isinstance(out, dict) else out.logits
        assert logits.shape == (1, 48, 128)
        assert torch.isfinite(logits).all()
        logits.float().pow(2).mean().backward()


@pytest.mark.parametrize("cap", [(7, 5), (8, 0), (8, 9)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_issue10_quant_fp8_per_tensor_sm89_gate(
    monkeypatch: pytest.MonkeyPatch, cap: tuple[int, int], dtype: torch.dtype
) -> None:
    """Issue #10: quant_fp8_per_tensor_triton must fall back cleanly to PyTorch E4M3FN on sm < 89."""
    from lastkv.ops.elementwise import quant_fp8_per_tensor_triton

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and cap == (8, 9) and torch.cuda.get_device_capability(device) < (8, 9):
        pytest.skip("Current GPU does not natively support sm_89 Triton fp8e4nv")
    if device.type == "cuda":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: cap)

    torch.manual_seed(42)
    w = torch.randn(128, 128, device=device, dtype=dtype)
    q, sc = quant_fp8_per_tensor_triton(w)
    assert q.dtype == torch.float8_e4m3fn
    assert sc.shape == (1,) and torch.isfinite(sc).all() and sc.item() > 0.0
    deq = q.float() * sc.float()
    assert torch.isfinite(deq).all()
    assert (deq - w.float()).abs().max().item() < 0.25

    # Verify in-place data_ptr() invariance on both fallback (<8,9) and native (>=8,9) paths
    out_q = torch.empty_like(q)
    out_sc = torch.empty_like(sc)
    ptr_q, ptr_sc = out_q.data_ptr(), out_sc.data_ptr()
    q2, sc2 = quant_fp8_per_tensor_triton(w, out_q=out_q, out_scale=out_sc)
    assert q2.data_ptr() == ptr_q and sc2.data_ptr() == ptr_sc
    assert torch.equal(q2.view(torch.uint8), q.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton paged QSA kernels")
@pytest.mark.parametrize("n_tok", [2, 8])
def test_issue11_paged_qsa_fp16_kv_cache_and_xhdual_packing(n_tok: int) -> None:
    """Issue #11: paged QSA Triton kernels must not treat float16 KV caches as FP8 or hardcode bf16."""
    from lastkv.ops.paged.qwen4_qsa_triton import (
        qsa_lastkv_multimode_paged_attention,
        qsa_lastkv_xhdual_multimode_paged_attention,
    )

    device = torch.device("cuda")
    torch.manual_seed(123)
    H_q, H_kv, D, page_size = 16, 2, 256, 16
    half_r, nope_d = 32, 192
    num_blocks = 8
    seq_len = 64
    topk = 32

    def _run_pair(dt: torch.dtype):
        torch.manual_seed(999)
        q = (torch.randn(n_tok, H_q, D, device=device, dtype=torch.float32) * 0.2).to(dt)
        own_k = (torch.randn(num_blocks, page_size, H_kv, D, device=device, dtype=torch.float32) * 0.2).to(dt)
        own_v = (torch.randn(num_blocks, page_size, H_kv, D, device=device, dtype=torch.float32) * 0.2).to(dt)
        hi_k = (torch.randn(num_blocks, page_size, H_kv, D, device=device, dtype=torch.float32) * 0.2).to(dt)
        hi_v = (torch.randn(num_blocks, page_size, H_kv, D, device=device, dtype=torch.float32) * 0.2).to(dt)
        gate = torch.randn(n_tok, H_q, D, device=device, dtype=torch.float32).to(dt)

        idx = torch.zeros(n_tok, topk + 1, device=device, dtype=torch.int32)
        for r in range(n_tok):
            idx[r, :topk] = torch.arange(topk, device=device, dtype=torch.int32)
            idx[r, -1] = topk
        bt = torch.arange(4, device=device, dtype=torch.int32).unsqueeze(0)
        tok2req = torch.zeros(n_tok, device=device, dtype=torch.int32)
        lpos = torch.arange(seq_len - n_tok, seq_len, device=device, dtype=torch.int64)
        slens = torch.tensor([seq_len], device=device, dtype=torch.int32)
        qsl = torch.tensor([0, n_tok], device=device, dtype=torch.int32)
        ak = torch.full((H_kv,), 0.5, device=device, dtype=torch.float32)
        av = torch.full((H_kv,), 0.5, device=device, dtype=torch.float32)

        # 1. Standard multimode paged attention (k_scale=None, v_scale=None!)
        out_mm = torch.empty(n_tok, H_q, D, device=device, dtype=dt)
        qsa_lastkv_multimode_paged_attention(
            q, own_k, own_v, hi_k, hi_v, idx, bt, bt, tok2req, lpos, slens, qsl,
            ak, av, lastkv_chunk_size=16, use_prefill_config=(n_tok > 4), out=out_mm,
            output_gate=gate, sink_tokens=4, prev_chunk_mode="sliding_1c",
        )

        # 2. Cross-head 1-KV multimode paged attention with DynQ/DynO (k_scale=None, v_scale=None!)
        ra = torch.eye(H_kv, device=device, dtype=torch.float32).unsqueeze(-1).expand(H_kv, H_kv, half_r).contiguous()
        rb = torch.zeros(H_kv, H_kv, half_r, device=device, dtype=torch.float32)
        mkn = torch.eye(H_kv * nope_d, device=device, dtype=torch.float32)
        mv = torch.eye(H_kv * D, device=device, dtype=torch.float32)
        dq1 = torch.randn(H_q, nope_d, 64, device=device, dtype=torch.float32) * 0.02
        dq3 = torch.randn(H_q, nope_d, 64, device=device, dtype=torch.float32) * 0.02
        dq2 = torch.randn(H_q, 64, H_kv * nope_d, device=device, dtype=torch.float32) * 0.02
        do1 = torch.randn(H_q, H_kv * D, 64, device=device, dtype=torch.float32) * 0.02
        doq = torch.randn(H_q, nope_d, 64, device=device, dtype=torch.float32) * 0.02
        do2 = torch.randn(H_q, 64, D, device=device, dtype=torch.float32) * 0.02

        out_xh = torch.empty(n_tok, H_q, D, device=device, dtype=dt)
        qsa_lastkv_xhdual_multimode_paged_attention(
            q, own_k, own_v, hi_k, hi_v, idx, bt, bt, tok2req, lpos, slens, qsl,
            ak, av, lastkv_chunk_size=16, use_prefill_config=(n_tok > 4), out=out_xh,
            mk_rope_a_hi=ra, mk_rope_b_hi=rb, mk_nope_hi=mkn, mv_hi=mv,
            output_gate=gate, sink_tokens=4,
            dynq_w1=dq1, dynq_w3=dq3, dynq_w2=dq2,
            dyno_w1=do1, dyno_wq=doq, dyno_w2=do2,
            prev_chunk_mode="sliding_1c",
        )
        return out_mm, out_xh

    mm_fp16, xh_fp16 = _run_pair(torch.float16)
    mm_bf16, xh_bf16 = _run_pair(torch.bfloat16)
    assert mm_fp16.dtype == torch.float16 and torch.isfinite(mm_fp16).all()
    assert xh_fp16.dtype == torch.float16 and torch.isfinite(xh_fp16).all()
    assert (mm_fp16.float() - mm_bf16.float()).abs().max().item() < 2e-2
    assert (xh_fp16.float() - xh_bf16.float()).abs().max().item() < 2e-2
