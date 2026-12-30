"""Unit and CUDA-Graph equivalence tests for LastKV-H3 Turbo (``akv_turbo`` & ``hf_turbo``)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from lastkv.models.video_h3 import (
    AKVHistory,
    LastKVH3Model,
    StaticKVBuffer,
    make_chunk_inputs,
)

TINY_H3_CFG = {
    "num_attention_heads": 2,
    "attention_head_dim": 128,
    "hidden_size": 256,
    "num_layers": 4,
    "num_refiner_layers": 1,
    "ffn_dim": 512,
    "in_channels": 4,
    "audio_in_channels": 8,
    "patch_size": [1, 2, 2],
    "text_dim": 128,
    "freq_dim": 64,
    "time_embed_hidden_dim": 256,
    "time_embed_dim": 128,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "qk_norm_eps": 1e-5,
    "final_norm_eps": 1e-5,
}


def _make_tiny_inputs(batch_size: int, chunk_idx: int, text_embeds: torch.Tensor, device: torch.device, dtype: torch.dtype):
    return make_chunk_inputs(
        batch_size=batch_size,
        chunk_idx=chunk_idx,
        num_frame_per_block=2,
        latent_height=4,
        latent_width=4,
        in_channels=TINY_H3_CFG["in_channels"],
        text_len=8,
        text_embeds=text_embeds,
        sigma_val=0.4,
        device=device,
        dtype=dtype,
    )


def _devices_and_dtypes():
    cases = [(torch.device("cpu"), torch.float32)]
    if torch.cuda.is_available():
        cases.append((torch.device("cuda:0"), torch.bfloat16))
    return cases


@pytest.mark.parametrize("device,dtype", _devices_and_dtypes())
def test_akv_turbo_matches_ref_and_fast(device: torch.device, dtype: torch.dtype):
    torch.manual_seed(123)
    model = LastKVH3Model.build_fast_on_device(device=device, is_akv=True, config=TINY_H3_CFG, dtype=dtype, seed=11)
    B = 4
    text_len = 8
    rpc = 2 * 2 * 2  # 8 video tokens/chunk
    keep_rows = slice(text_len, text_len + rpc)

    te = model.encode_text(torch.randn((B, text_len, TINY_H3_CFG["text_dim"]), device=device, dtype=dtype) * 0.05)

    # Multi-chunk rollout comparing akv_ref vs akv_fast vs akv_turbo (b_tile=1 and b_tile=4, padded and unpadded)
    cache_ref = None
    cache_fast = None
    cache_turbo = None

    for chunk_idx in range(3):
        inp = _make_tiny_inputs(B, chunk_idx, te, device, dtype)
        out_ref, kept_ref = model.forward_cached(**inp, kv_cache=cache_ref, keep_rows=keep_rows, mode="akv_ref")
        out_fast, kept_fast = model.forward_cached(**inp, kv_cache=cache_fast, keep_rows=keep_rows, mode="akv_fast")
        out_t4, kept_t4 = model.forward_cached(
            **inp, kv_cache=cache_turbo, keep_rows=keep_rows, mode="akv_turbo", b_tile=4, tile_s=8
        )
        out_t1 = model.forward_cached(
            **inp, kv_cache=cache_turbo, keep_rows=None, mode="akv_turbo", b_tile=1, tile_s=4
        )

        cs_ref = float(F.cosine_similarity(out_ref.float().flatten(), out_t4.float().flatten(), dim=0).item())
        cs_fast = float(F.cosine_similarity(out_fast.float().flatten(), out_t4.float().flatten(), dim=0).item())
        cs_bt = float(F.cosine_similarity(out_t4.float().flatten(), out_t1.float().flatten(), dim=0).item())
        thresh = 0.9995 if dtype == torch.bfloat16 else 0.999995
        assert cs_ref > thresh, f"chunk {chunk_idx}: akv_turbo vs akv_ref cos_sim={cs_ref}"
        assert cs_fast > thresh, f"chunk {chunk_idx}: akv_turbo vs akv_fast cos_sim={cs_fast}"
        assert cs_bt > thresh, f"chunk {chunk_idx}: b_tile=1 vs b_tile=4 cos_sim={cs_bt}"

        # Also test zero-copy pre-padded 3-tuple prev slot when cache_turbo is non-None
        if cache_turbo is not None:
            hist_t, prev_t = cache_turbo
            s_curr = text_len + rpc
            padded_prev = []
            for kp, vp in prev_t:
                kp_pad = torch.zeros((B, kp.shape[1], kp.shape[2] + s_curr, kp.shape[3]), device=device, dtype=kp.dtype)
                vp_pad = torch.zeros_like(kp_pad)
                kp_pad[:, :, : kp.shape[2], :].copy_(kp)
                vp_pad[:, :, : vp.shape[2], :].copy_(vp)
                padded_prev.append((kp_pad, vp_pad, kp.shape[2]))
            out_pad = model.forward_cached(
                **inp, kv_cache=[hist_t, padded_prev], keep_rows=None, mode="akv_turbo", b_tile=2, tile_s=8
            )
            diff_pad = float((out_t4.float() - out_pad.float()).abs().max().item())
            assert diff_pad < (2e-2 if dtype == torch.bfloat16 else 1e-5), f"padded prev diff={diff_pad}"

            # Test CUDA Graph replay bit-exactness on CUDA
            if device.type == "cuda":
                out_cg1 = model.forward_cached(
                    **inp, kv_cache=[hist_t, padded_prev], keep_rows=None, mode="akv_turbo", b_tile=4, tile_s=8, cudagraph=True
                )
                out_cg2 = model.forward_cached(
                    **inp, kv_cache=[hist_t, padded_prev], keep_rows=None, mode="akv_turbo", b_tile=4, tile_s=8, cudagraph=True
                )
                assert float((out_cg1 - out_cg2).abs().max().item()) == 0.0
                cs_cg = float(F.cosine_similarity(out_pad.float().flatten(), out_cg1.float().flatten(), dim=0).item())
                assert cs_cg > 0.9999

        cache_ref = kept_ref if cache_ref is None else model.extend_cache(cache_ref, kept_ref, mode="akv_ref")
        cache_fast = kept_fast if cache_fast is None else model.extend_cache(cache_fast, kept_fast, mode="akv_fast")
        cache_turbo = kept_t4 if cache_turbo is None else model.extend_cache(cache_turbo, kept_t4, mode="akv_turbo")


@pytest.mark.parametrize("device,dtype", _devices_and_dtypes())
def test_hf_turbo_matches_ref_and_fast(device: torch.device, dtype: torch.dtype):
    torch.manual_seed(456)
    model = LastKVH3Model.build_fast_on_device(device=device, is_akv=False, config=TINY_H3_CFG, dtype=dtype, seed=22)
    B = 4
    text_len = 8
    rpc = 8
    keep_rows = slice(text_len, text_len + rpc)

    te = model.encode_text(torch.randn((B, text_len, TINY_H3_CFG["text_dim"]), device=device, dtype=dtype) * 0.05)

    cache_ref = None
    cache_static = model.allocate_hf_cache(B, max_seq_len=3 * rpc + text_len + rpc, device=device, dtype=dtype)
    cache_compact = None

    for chunk_idx in range(3):
        inp = _make_tiny_inputs(B, chunk_idx, te, device, dtype)
        out_ref, kept_ref = model.forward_cached(**inp, kv_cache=cache_ref, keep_rows=keep_rows, mode="hf_ref")
        out_fast = model.forward_cached(
            **inp, kv_cache=(None if chunk_idx == 0 else cache_static), keep_rows=None, mode="hf_fast"
        )
        out_ts, kept_ts = model.forward_cached(
            **inp, kv_cache=(None if chunk_idx == 0 else cache_static), keep_rows=keep_rows, mode="hf_turbo", b_tile=4
        )
        out_tc, kept_tc = model.forward_cached(
            **inp, kv_cache=cache_compact, keep_rows=keep_rows, mode="hf_turbo", b_tile=1
        )

        thresh = 0.9995 if dtype == torch.bfloat16 else 0.999995
        assert float(F.cosine_similarity(out_ref.float().flatten(), out_ts.float().flatten(), dim=0).item()) > thresh
        assert float(F.cosine_similarity(out_fast.float().flatten(), out_ts.float().flatten(), dim=0).item()) > thresh
        assert float(F.cosine_similarity(out_ts.float().flatten(), out_tc.float().flatten(), dim=0).item()) > thresh

        if device.type == "cuda" and chunk_idx > 0:
            out_cg1 = model.forward_cached(
                **inp, kv_cache=cache_static, keep_rows=None, mode="hf_turbo", b_tile=4, cudagraph=True
            )
            out_cg2 = model.forward_cached(
                **inp, kv_cache=cache_static, keep_rows=None, mode="hf_turbo", b_tile=4, cudagraph=True
            )
            assert float((out_cg1 - out_cg2).abs().max().item()) == 0.0
            assert float(F.cosine_similarity(out_ts.float().flatten(), out_cg1.float().flatten(), dim=0).item()) > 0.9999

        cache_ref = kept_ref if cache_ref is None else model.extend_cache(cache_ref, kept_ref, mode="hf_ref")
        model.extend_cache(cache_static, kept_ts, mode="hf_turbo")
        cache_compact = kept_tc if cache_compact is None else model.extend_cache(cache_compact, kept_tc, mode="hf_turbo")


@pytest.mark.parametrize("device,dtype", _devices_and_dtypes())
def test_prepare_turbo_unprepare_and_train_backward(device: torch.device, dtype: torch.dtype):
    torch.manual_seed(789)
    model = LastKVH3Model.build_fast_on_device(device=device, is_akv=True, config=TINY_H3_CFG, dtype=dtype, seed=33)
    B = 2
    text_len = 8
    te = model.encode_text(torch.randn((B, text_len, TINY_H3_CFG["text_dim"]), device=device, dtype=dtype) * 0.05)
    inp = _make_tiny_inputs(B, 0, te, device, dtype)

    # 1. Turbo eval inference packs QKV and AdaLN weights
    model.prepare_turbo()
    assert model._turbo_prepared is True
    out_eval = model.forward_cached(**inp, kv_cache=None, keep_rows=None, mode="akv_turbo")
    assert torch.isfinite(out_eval).all()

    # 2. Switching to train() automatically calls unprepare_turbo() and restores trainable parameters
    model.train()
    assert model._turbo_prepared is False
    assert model._all_adaln_w is None
    for blk in model.transformer_blocks:
        assert blk.attn.to_q.weight.requires_grad
        assert blk.attn.to_k.weight.requires_grad
        assert blk.attn.to_v.weight.requires_grad
        assert blk.adaln_proj.linear.weight.requires_grad

    # 3. End-to-end autograd backward through akv_ref after unprepare_turbo()
    te_tr = model.encode_text(torch.randn((B, text_len, TINY_H3_CFG["text_dim"]), device=device, dtype=dtype) * 0.05)
    inp0 = _make_tiny_inputs(B, 0, te_tr, device, dtype)
    inp1 = _make_tiny_inputs(B, 1, te_tr, device, dtype)
    out0, kept0 = model.forward_cached(**inp0, kv_cache=None, keep_rows=slice(text_len, text_len + 8), mode="akv_ref")
    out1 = model.forward_cached(**inp1, kv_cache=kept0, keep_rows=None, mode="akv_ref")
    loss = (out0.float().square().mean() + out1.float().square().mean())
    loss.backward()

    for blk in model.transformer_blocks:
        assert blk.attn.to_q.weight.grad is not None and torch.isfinite(blk.attn.to_q.weight.grad).all()
        assert blk.adaln_proj.linear.weight.grad is not None and torch.isfinite(blk.adaln_proj.linear.weight.grad).all()


def test_nvs_decode_patches_and_benchmark_scripts_import():
    import importlib.util
    from pathlib import Path
    from lastkv.models.nvs_3d import NVSConfig, NVSTurboModel

    cfg = NVSConfig(image_size=32, patch_size=8, dim=64, layers=2, head_dim=32, inter_multi=2)
    m = NVSTurboModel(cfg, tp_size=1).eval().prepare_turbo()
    tok = torch.randn((2, 4, cfg.dim), dtype=torch.float32)
    patches = m.decode_patches_turbo(tok)
    assert patches.shape == (2, 4, cfg.patch_size * cfg.patch_size * 3)
    assert float(patches.min().item()) >= 0.0 and float(patches.max().item()) <= 1.0

    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("benchmarks/bench_video_h3.py", "benchmarks/bench_3d_nvs.py", "benchmarks/bench_extreme_h100.py"):
        spec = importlib.util.spec_from_file_location(rel.replace("/", "_").replace(".py", ""), repo_root / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "main")
