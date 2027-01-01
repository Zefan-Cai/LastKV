"""Unified cross-modality verification suite for LastKV (3D, Video, LLM, ops, training, and vLLM CLI).

Runs completely on CPU (with CUDA fast paths exercised automatically when GPUs are present)
and verifies mathematical exactness, parameter counts, autograd flow, and reversible vLLM patching.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from lastkv import LastKVConfig
from lastkv.cache import AKVWorkspace, StaticFullKVCache, StaticLastKVCache
from lastkv.integrations.vllm import (
    apply_vllm_patch,
    list_overlay_files,
    revert_vllm_patch,
    vllm_patch_status,
)
from lastkv.models.llm_base import RecurrentLastKVConfig, RecurrentLastKVForCausalLM
from lastkv.models.nvs_3d import LastKVNVSModel, NVSConfig
from lastkv.models.video_h3 import AKVHistory, LastKVH3Model
from lastkv.models.video_h3.modeling_h3 import _apply_rotary_emb, make_chunk_inputs
from lastkv.nn import ChunkBlendGate, DualSubspaceAdapter
from lastkv.ops import (
    akv_video_attention,
    dual_subspace_multi_zone_attn,
    merge_lse_2way,
    merge_lse_3way,
    regain_k_rope_bhsd,
    sdpa_with_lse,
)
from lastkv.ops.rope_gain import (
    fused_adaln_rmsnorm,
    fused_gated_residual_add,
    fused_swiglu_chunk2,
)
from lastkv.train import ProgressiveGateScheduler, SubspaceDistillLoss


def test_lse_merge_and_dual_adapter_exactness() -> None:
    """Verify exactness of 2-way/3-way LSE merge, v_scale, -inf guards, and DualSubspaceAdapter."""
    torch.manual_seed(0)
    B, H_q, H_kv, S_q, S1, S2, S3, D = 2, 8, 2, 5, 7, 6, 4, 16
    scale = 1.0 / math.sqrt(D)

    q = torch.randn(B, H_q, S_q, D)
    k1, v1 = torch.randn(B, H_kv, S1, D), torch.randn(B, H_kv, S1, D)
    k2, v2 = torch.randn(B, H_kv, S2, D), torch.randn(B, H_kv, S2, D)
    k3, v3 = torch.randn(B, H_kv, S3, D), torch.randn(B, H_kv, S3, D)
    v_scale = torch.linspace(0.7, 1.4, H_q)

    # 1. Exact 2-way LSE merge with per-head v_scale on Zone 1
    o1, lse1 = sdpa_with_lse(q, k1, v1)
    o2, lse2 = sdpa_with_lse(q, k2, v2)
    o_merged, lse_merged = merge_lse_2way(o1, lse1, o2, lse2, v_scale=v_scale, layout="bhsd")

    groups = H_q // H_kv
    k1_e = k1.repeat_interleave(groups, dim=1)
    v1_e = v1.repeat_interleave(groups, dim=1) * v_scale.view(1, H_q, 1, 1)
    k2_e = k2.repeat_interleave(groups, dim=1)
    v2_e = v2.repeat_interleave(groups, dim=1)
    k_all = torch.cat([k1_e, k2_e], dim=2)
    v_all = torch.cat([v1_e, v2_e], dim=2)
    scores_all = torch.matmul(q, k_all.transpose(-2, -1)) * scale
    ref_lse = torch.logsumexp(scores_all, dim=-1)
    ref_out = torch.matmul(torch.softmax(scores_all, dim=-1), v_all)

    assert (o_merged - ref_out).abs().max().item() < 1e-5
    assert (lse_merged - ref_lse).abs().max().item() < 1e-5

    # 1b. In-place out=(o_buf, lse_buf) merge parity (aliasing o1/lse1)
    o_ip = o1.clone()
    lse_ip = lse1.clone()
    o_ip_ret, lse_ip_ret = merge_lse_2way(o_ip, lse_ip, o2, lse2, v_scale=v_scale, layout="bhsd", out=(o_ip, lse_ip))
    assert o_ip_ret.data_ptr() == o_ip.data_ptr() and lse_ip_ret.data_ptr() == lse_ip.data_ptr()
    assert (o_ip - ref_out).abs().max().item() < 1e-5
    assert (lse_ip - ref_lse).abs().max().item() < 1e-5

    # 2. Exact 3-way LSE merge (both BHSD and BSHD layouts)
    o3, lse3 = sdpa_with_lse(q, k3, v3)
    o_3_bhsd, _ = merge_lse_3way(o1, lse1, o2, lse2, o3, lse3, layout="bhsd")
    o_3_bshd, _ = merge_lse_3way(
        o1.transpose(1, 2),
        lse1,
        o2.transpose(1, 2),
        lse2,
        o3.transpose(1, 2),
        lse3,
        layout="bshd",
    )
    k3_e = k3.repeat_interleave(groups, dim=1)
    v3_e = v3.repeat_interleave(groups, dim=1)
    k_123 = torch.cat([k1_e, k2_e, k3_e], dim=2)
    v_123 = torch.cat([v1.repeat_interleave(groups, dim=1), v2_e, v3_e], dim=2)
    ref_3 = torch.matmul(torch.softmax(torch.matmul(q, k_123.transpose(-2, -1)) * scale, dim=-1), v_123)

    assert (o_3_bhsd - ref_3).abs().max().item() < 1e-5
    assert (o_3_bshd.transpose(1, 2) - ref_3).abs().max().item() < 1e-5

    # 3. Empty-row (-inf LSE with NaN payload) guard
    o_nan = o1.clone()
    o_nan[:, :, 0, :] = float("nan")
    lse_inf = lse1.clone()
    lse_inf[:, :, 0] = float("-inf")
    o_guarded, _ = merge_lse_2way(o_nan, lse_inf, o2, lse2, layout="bhsd")
    assert torch.isfinite(o_guarded).all()
    assert (o_guarded[:, :, 0, :] - o2[:, :, 0, :]).abs().max().item() < 1e-6

    # 4. DualSubspaceAdapter exactness: Q @ M_k^T and O_donor @ M_v == materialized (K @ M_k, V @ M_v)
    adapter = DualSubspaceAdapter(num_kv_heads=H_kv, num_q_heads=H_q, head_dim=D, cross_head=False)
    with torch.no_grad():
        adapter.m_k.normal_(0.0, 0.3)
        adapter.m_v.normal_(0.0, 0.3)

    out_dual = dual_subspace_multi_zone_attn(q, k2, v2, k1, v1, adapter=adapter, is_causal_own=False)
    k_don_mat = torch.einsum("bhsd,hde->bhse", k1, adapter.m_k).repeat_interleave(groups, dim=1)
    v_don_mat = torch.einsum("bhsd,hde->bhse", v1, adapter.m_v).repeat_interleave(groups, dim=1)
    k_mat_all = torch.cat([k_don_mat, k2_e], dim=2)
    v_mat_all = torch.cat([v_don_mat, v2_e], dim=2)
    out_mat = torch.matmul(torch.softmax(torch.matmul(q, k_mat_all.transpose(-2, -1)) * scale, dim=-1), v_mat_all)
    assert (out_dual - out_mat).abs().max().item() < 1e-5

    # Verify autograd flows cleanly through DualSubspaceAdapter + LSE merge
    out_dual.sum().backward()
    assert adapter.m_k.grad is not None and torch.isfinite(adapter.m_k.grad).all() and adapter.m_k.grad.abs().sum() > 0
    assert adapter.m_v.grad is not None and torch.isfinite(adapter.m_v.grad).all() and adapter.m_v.grad.abs().sum() > 0


def test_3d_nvs_exact_architecture_and_zero_copy_parity() -> None:
    """Verify exact 196-tensor / 184,800,768-param LastKV-NVS spec, 24x KV compression, and zero-copy parity."""
    full_cfg = NVSConfig.for_domain("dl3dv")
    with torch.device("meta"):
        full_model = LastKVNVSModel(full_cfg)
    assert len(full_model.state_dict()) == 196
    assert sum(p.numel() for p in full_model.parameters()) == 184_800_768

    # Check exact 24.0x StaticLastKVCache compression ratio vs 24-layer Full-KV
    cache_meta = StaticLastKVCache(batch_size=1, num_kv_heads=12, max_seq_len=64, head_dim=64, dtype=torch.bfloat16)
    assert math.isclose(cache_meta.compression_ratio(full_cfg.layers), 24.0, rel_tol=1e-9)

    # Exact forward parity on a miniature 4-layer 32x32 NVS model (fast on CPU)
    torch.manual_seed(7)
    mini_cfg = NVSConfig(image_size=32, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=2)
    model = LastKVNVSModel(mini_cfg).eval()
    b, v_ctx, v_tgt = 1, 3, 2
    s_view = mini_cfg.tokens_per_view

    intr_ctx = torch.tensor([32.0, 32.0, 16.0, 16.0]).view(1, 1, 4).expand(b, v_ctx, 4).contiguous()
    c2w_ctx = torch.eye(4).view(1, 1, 4, 4).repeat(b, v_ctx, 1, 1)
    c2w_ctx[:, :, 0, 3] = torch.linspace(-0.2, 0.2, v_ctx)
    c2w_ctx[:, :, 2, 3] = -2.0
    imgs_ctx = torch.rand(b, v_ctx, 3, mini_cfg.image_size, mini_cfg.image_size)

    intr_tgt = torch.tensor([32.0, 32.0, 16.0, 16.0]).view(1, 1, 4).expand(b, v_tgt, 4).contiguous()
    c2w_tgt = torch.eye(4).view(1, 1, 4, 4).repeat(b, v_tgt, 1, 1)
    c2w_tgt[:, :, 1, 3] = torch.tensor([0.1, -0.1])
    c2w_tgt[:, :, 2, 3] = -2.0

    with torch.no_grad():
        ref_cache = model.encode_context_views(intr_ctx, c2w_ctx, imgs_ctx, fast=False)
        out_ref = model.render_target_views(intr_tgt, c2w_tgt, ref_cache, fast=False)

        static_cache = model.allocate_cache(b, v_ctx + 1, device="cpu", dtype=torch.float32)
        model.encode_context_views(intr_ctx, c2w_ctx, imgs_ctx, cache=static_cache, fast=True)
        assert static_cache.seq_len == v_ctx * s_view
        ctx_k_before = static_cache.k_buf[:, :, : static_cache.seq_len, :].clone()

        out_fast = model.render_target_views(intr_tgt, c2w_tgt, static_cache, fast=True)
        assert static_cache.seq_len == v_ctx * s_view
        assert torch.equal(ctx_k_before, static_cache.k_buf[:, :, : static_cache.seq_len, :])
        assert (out_ref - out_fast).abs().max().item() < 1e-5

        # Symmetric Full-KV static cache parity & exact 4.0x memory ratio on 4-layer miniature
        fk_ref_cache = model.encode_context_views_fullkv(intr_ctx, c2w_ctx, imgs_ctx, fast=False)
        fk_out_ref = model.render_target_views_fullkv(intr_tgt, c2w_tgt, fk_ref_cache, fast=False)

        fk_static_cache = model.allocate_fullkv_cache(b, v_ctx + 1, device="cpu", dtype=torch.float32)
        assert isinstance(fk_static_cache, StaticFullKVCache)
        assert fk_static_cache.memory_bytes() == static_cache.fullkv_memory_bytes(mini_cfg.layers)
        model.encode_context_views(intr_ctx, c2w_ctx, imgs_ctx, cache=fk_static_cache, fast=True)
        assert fk_static_cache.seq_len == v_ctx * s_view
        fk_ctx_k0_before = fk_static_cache.k_bufs[0][:, :, : fk_static_cache.seq_len, :].clone()

        fk_out_fast = model.render_target_views(intr_tgt, c2w_tgt, fk_static_cache, fast=True)
        assert fk_static_cache.seq_len == v_ctx * s_view
        assert torch.equal(fk_ctx_k0_before, fk_static_cache.k_bufs[0][:, :, : fk_static_cache.seq_len, :])
        assert (fk_out_ref - fk_out_fast).abs().max().item() < 1e-5


def test_3d_nvs_from_pretrained_pt_and_safetensors(tmp_path: Path) -> None:
    """Verify LastKVNVSModel.from_pretrained loads HF model.pt + checkpoint_info.json and model.safetensors."""
    torch.manual_seed(11)
    mini_cfg = NVSConfig(image_size=32, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=2)
    model = LastKVNVSModel(mini_cfg).eval()

    # 1. Exact HuggingFace LastKV-NVS layout: model.pt dict {"model": sd, ...} + checkpoint_info.json
    pt_dir = tmp_path / "nvs_pt"
    pt_dir.mkdir()
    torch.save(
        {
            "model": model.state_dict(),
            "fwdbwd_pass_step": 6950,
            "param_update_step": 6950,
        },
        pt_dir / "model.pt",
    )
    (pt_dir / "checkpoint_info.json").write_text(
        json.dumps(
            {
                "filename": "model.pt",
                "image_resolution": 32,
                "num_layers": 4,
                "hidden_size": 64,
                "head_dim": 16,
                "inter_multi": 2,
                "patch_size": 8,
            }
        ),
        encoding="utf-8",
    )
    loaded_pt = LastKVNVSModel.from_pretrained(str(pt_dir), device="cpu", dtype=torch.float32)
    assert loaded_pt.config == mini_cfg
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded_pt.state_dict()[k])

    # 2. Safetensors + config.json layout
    st_dir = tmp_path / "nvs_st"
    st_dir.mkdir()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(st_dir / "model.safetensors"))
    (st_dir / "config.json").write_text(json.dumps(mini_cfg.__dict__), encoding="utf-8")
    loaded_st = LastKVNVSModel.from_pretrained(str(st_dir), device="cpu", dtype=torch.float32)
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded_st.state_dict()[k])


def test_video_h3_kernel_and_block_equivalence(tmp_path: Path) -> None:
    """Verify Video H3 regain_k_rope, tiled akv_video_attention, and 4-layer LastKVH3Model akv_fast == akv_ref."""
    torch.manual_seed(13)
    B, H, S_old, S_prev, S_curr, D = 1, 2, 20, 6, 6, 128

    # 1. regain_k_rope_bhsd exact parity against _apply_rotary_emb(k_dir * gain, cos, sin)
    k_dir = torch.randn(B, H, S_old, D)
    gain = torch.randn(D) * 0.2 + 1.0
    ang = torch.randn(S_old, 48)
    cos_96 = torch.cat([ang, ang], dim=-1).cos()
    sin_96 = torch.cat([ang, ang], dim=-1).sin()

    k_regained = regain_k_rope_bhsd(k_dir, cos_96, sin_96, gain)
    k_ref = _apply_rotary_emb(k_dir.transpose(1, 2) * gain, cos_96, sin_96).transpose(1, 2)
    assert (k_regained - k_ref).abs().max().item() < 1e-5

    # 1b. Fused AdaLN-RMSNorm, Gated Residual Add, and SwiGLU parity
    x_blk = torch.randn(2, 11, 256)
    res_blk = torch.randn(2, 11, 256)
    w_norm = torch.randn(256) * 0.1 + 1.0
    adaln_tbl = torch.randn(3, 6 * 256)
    sh, sc, gt = adaln_tbl.chunk(6, dim=-1)[:3]
    idx_s = torch.randint(0, 3, (11,), dtype=torch.long)
    y_adaln = fused_adaln_rmsnorm(x_blk, w_norm, sc, sh, idx_s, eps=1e-5)
    y_adaln_ref = F.rms_norm(x_blk, (256,), w_norm, eps=1e-5) * (1.0 + sc.index_select(0, idx_s)) + sh.index_select(0, idx_s)
    assert (y_adaln - y_adaln_ref).abs().max().item() < 1e-5
    y_res = fused_gated_residual_add(res_blk, x_blk, gt, idx_s)
    assert (y_res - (res_blk + gt.index_select(0, idx_s) * x_blk)).abs().max().item() < 1e-5
    proj_sw = torch.randn(2, 11, 512)
    x1, x2 = proj_sw.chunk(2, dim=-1)
    assert (fused_swiglu_chunk2(proj_sw) - (x1 * F.silu(x2))).abs().max().item() < 1e-5

    # 2. Multi-tile akv_video_attention exact parity
    q = torch.randn(B, H, S_curr, D)
    k_curr, v_curr = torch.randn(B, H, S_curr, D), torch.randn(B, H, S_curr, D)
    k_prev, v_prev = torch.randn(B, H, S_prev, D), torch.randn(B, H, S_prev, D)
    v_old = torch.randn(B, H, S_old, D)
    v_scale = torch.tensor([0.85, 1.25])

    out_tiled = akv_video_attention(
        q,
        k_curr,
        v_curr,
        k_old_bhsd=k_dir,
        v_old_bhsd=v_old,
        cos_old=cos_96,
        sin_old=sin_96,
        gain=gain,
        v_scale=v_scale,
        k_prev_bhsd=k_prev,
        v_prev_bhsd=v_prev,
        workspace=AKVWorkspace(tile_s=8),
    )
    k_all = torch.cat([k_ref, k_prev, k_curr], dim=2)
    v_all = torch.cat([v_old * v_scale.view(1, H, 1, 1), v_prev, v_curr], dim=2)
    out_eager = F.scaled_dot_product_attention(q, k_all, v_all)
    assert (out_tiled - out_eager).abs().max().item() < 1e-5

    # 3. End-to-end 3-chunk 4-layer LastKVH3Model (Chunk 0=older, Chunk 1=prev, Chunk 2=curr)
    mini_h3_cfg = {
        "num_attention_heads": 2,
        "attention_head_dim": 128,
        "hidden_size": 256,
        "num_layers": 4,
        "num_refiner_layers": 1,
        "ffn_dim": 512,
        "in_channels": 8,
        "audio_in_channels": 8,
        "patch_size": [1, 2, 2],
        "text_dim": 128,
        "freq_dim": 64,
        "time_embed_hidden_dim": 256,
        "time_embed_dim": 128,
        "rope_freq_dim": 16,
        "rope_theta": 10000.0,
    }
    model = LastKVH3Model.build_fast_on_device(
        device="cpu", is_akv=True, config=mini_h3_cfg, seed=123, dtype=torch.float32
    )
    model.akv_workspace = AKVWorkspace(tile_s=6)

    # 3b. Verify LastKVH3Model.from_pretrained supports diffusers transformer/ subdirectory layout
    h3_root = tmp_path / "lastkv_h3_hf"
    (h3_root / "transformer").mkdir(parents=True)
    (h3_root / "transformer" / "config.json").write_text(json.dumps(mini_h3_cfg), encoding="utf-8")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(h3_root / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    reloaded = LastKVH3Model.from_pretrained(str(h3_root), is_akv=True, device="cpu", dtype=torch.float32)
    for k, v in model.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k])

    text_embeds = model.encode_text(torch.randn(1, 4, 128))
    cache_ref = None
    cache_fast = None
    out_ref = None
    out_fast = None

    for chunk_idx in range(3):
        inp = make_chunk_inputs(
            batch_size=1,
            chunk_idx=chunk_idx,
            num_frame_per_block=1,
            latent_height=4,
            latent_width=4,
            in_channels=8,
            text_len=4,
            text_embeds=text_embeds,
            sigma_val=0.25,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        keep_rows = inp["video_indices"]
        out_ref, kept_ref = model.forward_cached(**inp, kv_cache=cache_ref, keep_rows=keep_rows, mode="akv_ref")
        out_fast, kept_fast = model.forward_cached(**inp, kv_cache=cache_fast, keep_rows=keep_rows, mode="akv_fast")
        cache_ref = kept_ref if cache_ref is None else model.extend_cache(cache_ref, kept_ref, mode="akv_ref")
        cache_fast = kept_fast if cache_fast is None else model.extend_cache(cache_fast, kept_fast, mode="akv_fast")

    assert out_ref is not None and out_fast is not None
    assert (out_ref - out_fast).abs().max().item() < 1e-4

    # 4. Symmetric 3-chunk 4-layer Full-KV LastKVH3Model (hf_fast == hf_ref)
    hf_model = LastKVH3Model.build_fast_on_device(
        device="cpu", is_akv=False, config=mini_h3_cfg, seed=123, dtype=torch.float32
    )
    hf_text = hf_model.encode_text(torch.randn(1, 4, 128))
    hf_cache_ref = None
    hf_cache_fast = hf_model.allocate_hf_cache(batch_size=1, max_seq_len=32, device="cpu", dtype=torch.float32)
    hf_out_ref = None
    hf_out_fast = None
    for chunk_idx in range(3):
        inp = make_chunk_inputs(
            batch_size=1,
            chunk_idx=chunk_idx,
            num_frame_per_block=1,
            latent_height=4,
            latent_width=4,
            in_channels=8,
            text_len=4,
            text_embeds=hf_text,
            sigma_val=0.25,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        keep_rows = inp["video_indices"]
        hf_out_ref, hf_kept_ref = hf_model.forward_cached(**inp, kv_cache=hf_cache_ref, keep_rows=keep_rows, mode="hf_ref")
        hf_out_fast, hf_kept_fast = hf_model.forward_cached(**inp, kv_cache=hf_cache_fast, keep_rows=keep_rows, mode="hf_fast")
        hf_cache_ref = hf_kept_ref if hf_cache_ref is None else hf_model.extend_cache(hf_cache_ref, hf_kept_ref, mode="hf_ref")
        hf_cache_fast = hf_model.extend_cache(hf_cache_fast, hf_kept_fast, mode="hf_fast")

    assert hf_out_ref is not None and hf_out_fast is not None
    assert (hf_out_ref - hf_out_fast).abs().max().item() < 1e-4


@pytest.mark.parametrize("mode", ["blend", "replace_source", "sliding_1c", "sliding_1c_blend_1c"])
def test_llm_base_inference_and_training_autograd(mode: str) -> None:
    """Verify native RecurrentLastKVForCausalLM inference and end-to-end autograd across all 4 modes."""
    torch.manual_seed(21)
    cfg = RecurrentLastKVConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=128,
        vocab_size=128,
        chunk_size=8,
        v_layer_abs=3,
        prev_chunk_mode=mode,
        use_gradient_checkpointing=False,
        fuse_norm=False,
        fuse_swiglu=False,
        fuse_cross_entropy=False,
    )
    model = RecurrentLastKVForCausalLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 24))  # 3 chunks -> exercises all zones

    # 1. Inference pass
    model.eval()
    with torch.no_grad():
        eval_out = model(input_ids=input_ids)
    assert eval_out.logits is not None
    assert eval_out.logits.shape == (2, 24, cfg.vocab_size)
    assert torch.isfinite(eval_out.logits).all()

    # 2. Training forward + backward pass on exact same state_dict
    model.train()
    model.zero_grad(set_to_none=True)
    train_out = model(input_ids=input_ids, labels=input_ids)
    assert train_out.loss is not None and torch.isfinite(train_out.loss)
    train_out.loss.backward()

    attn0 = model.model.layers[0].attn
    for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
        grad = getattr(attn0, pname).weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0

    if mode in ("blend", "sliding_1c_blend_1c"):
        alpha_grad = attn0.prev_chunk_alpha.grad
        assert alpha_grad is not None and torch.isfinite(alpha_grad).all() and alpha_grad.abs().sum() > 0

    # 3. Verify training scheduler & distillation loss hooks + unified LastKVConfig conversion
    sched = ProgressiveGateScheduler(warmup_steps=10)
    gate = ChunkBlendGate(num_heads=2)
    assert sched.current_alpha(0) == 0.0
    assert sched.current_alpha(10) is None
    assert sched.apply_to_model(gate, step=5, temperature=2.0) is not None
    assert gate.temperature == 2.0

    distill = SubspaceDistillLoss(temperature=2.0, kl_weight=1.0, ce_weight=0.5)
    s_logits = torch.randn(2, 6, 16, requires_grad=True)
    t_logits = torch.randn(2, 6, 16)
    labels = torch.randint(0, 16, (2, 6))
    d_loss = distill(s_logits, t_logits, labels=labels)
    d_loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    unified = LastKVConfig.from_hf_config(cfg)
    assert unified.donor_layer_ids == (3,)
    assert unified.chunk_size == 8


def test_vllm_patch_cli_apply_and_revert(tmp_path: Path) -> None:
    """Verify idempotent apply, status checksums, and byte-for-byte revert on a mock vLLM V1 tree."""
    overlay_files = list_overlay_files()
    n_total = len(overlay_files)
    assert n_total >= 9

    # Seed mock vLLM package with 6 pre-existing baseline files (leaving newly added overlay files absent)
    preexisting = [
        "model_executor/warmup/qwen4_exp_qsa_warmup.py",
        "models/qwen4_exp/nvidia/model.py",
        "models/qwen4_exp/nvidia/ops/qsa.py",
        "models/qwen4_exp/nvidia/qsa.py",
        "v1/core/sched/scheduler.py",
        "v1/worker/gpu/model_runner.py",
    ]
    n_created = n_total - len(preexisting)
    mock_vllm = tmp_path / "vllm"
    orig_hashes: dict[str, str] = {}
    for rel in preexisting:
        p = mock_vllm / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        content = f"# original baseline {rel}\n".encode("utf-8")
        p.write_bytes(content)
        orig_hashes[rel] = hashlib.sha256(content).hexdigest()

    # Before patch: status reports not installed
    st_before = vllm_patch_status(mock_vllm)
    assert st_before["installed"] is False

    # Apply patch (and verify second apply is idempotent and preserves original backups!)
    res1 = apply_vllm_patch(mock_vllm)
    assert res1["num_files"] == n_total
    assert len(res1["patched_files"]) == len(preexisting)
    assert len(res1["created_files"]) == n_created

    res2 = apply_vllm_patch(mock_vllm)
    assert res2["patched_files"] == res1["patched_files"]
    assert res2["created_files"] == res1["created_files"]

    st_after = vllm_patch_status(mock_vllm)
    assert st_after["installed"] is True
    assert st_after["matching_files"] == n_total
    assert not st_after["mismatched_files"]
    assert not st_after["missing_files"]

    # Confirm Qwen4 LastKV Triton QSA kernel file is installed by the overlay
    assert (mock_vllm / "models/qwen4_exp/nvidia/ops/qsa_lastkv.py").is_file()

    # Revert patch and confirm byte-for-byte restoration + zero leftover files
    rev = revert_vllm_patch(mock_vllm)
    assert rev["reverted"] is True
    assert len(rev["restored_files"]) == len(preexisting)
    assert len(rev["removed_files"]) == n_created

    remaining = sorted(p.relative_to(mock_vllm).as_posix() for p in mock_vllm.rglob("*") if p.is_file())
    assert remaining == sorted(preexisting)
    for rel, expected_sha in orig_hashes.items():
        actual_sha = hashlib.sha256((mock_vllm / rel).read_bytes()).hexdigest()
        assert actual_sha == expected_sha
    assert vllm_patch_status(mock_vllm)["installed"] is False


def test_3d_nvs_training_backward_and_grad_ckpt() -> None:
    """Verify LastKVNVSModel.forward_train differentiates cleanly with and without gradient checkpointing."""
    torch.manual_seed(31)
    mini_cfg = NVSConfig(image_size=32, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=2)
    model = LastKVNVSModel(mini_cfg).train()
    intr = torch.tensor([32.0, 32.0, 16.0, 16.0]).view(1, 1, 4).expand(1, 2, 4).contiguous()
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    c2w[:, :, 2, 3] = -2.0
    ctx_imgs = torch.rand(1, 2, 3, 32, 32)
    tgt_imgs = torch.rand(1, 1, 3, 32, 32)

    model.gradient_checkpointing_enable()
    out = model.forward_train(intr, c2w, ctx_imgs, intr[:, :1], c2w[:, :1], tgt_imgs)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads_ok = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    assert grads_ok == sum(1 for _ in model.parameters())


def test_video_h3_export_checkpoint_and_ema_overlay(tmp_path: Path) -> None:
    """Verify export_h3_checkpoint handles EMA overlay, FP32/BF16 casting, multi-shard split, and reload."""
    from lastkv.models.video_h3 import export_h3_checkpoint

    torch.manual_seed(37)
    mini_h3_cfg = {
        "num_attention_heads": 2,
        "attention_head_dim": 128,
        "hidden_size": 128,
        "num_layers": 3,
        "num_refiner_layers": 1,
        "ffn_dim": 256,
        "in_channels": 8,
        "audio_in_channels": 8,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "freq_dim": 64,
        "time_embed_hidden_dim": 128,
        "time_embed_dim": 64,
        "rope_freq_dim": 16,
        "rope_theta": 10000.0,
    }
    model = LastKVH3Model.build_fast_on_device(device="cpu", is_akv=True, config=mini_h3_cfg, seed=7, dtype=torch.float32)
    ema_sd = {
        "transformer_blocks.0.attn.hist_v_log_scale": torch.tensor([0.25, -0.5], dtype=torch.float32),
        "proj_out.bias": torch.full_like(model.proj_out.bias, 0.125),
    }
    out_dir = tmp_path / "h3_exported"
    summary = export_h3_checkpoint(model, str(out_dir), mini_h3_cfg, ema_state_dict=ema_sd, max_shard_gb=0.001)
    assert summary["used_ema"] is True and summary["ema_overlaid"] == 2
    assert summary["num_shards"] >= 2

    idx_payload = json.loads((out_dir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "source_dcp" not in idx_payload["metadata"]

    reloaded = LastKVH3Model.from_pretrained(str(out_dir), is_akv=True, device="cpu", dtype=torch.bfloat16)
    assert torch.allclose(
        reloaded.transformer_blocks[0].attn.hist_v_log_scale.float(),
        torch.tensor([0.25, -0.5]),
        atol=1e-2,
    )
    assert reloaded.proj_out.bias.dtype == torch.float32
    assert torch.allclose(reloaded.proj_out.bias, torch.full_like(reloaded.proj_out.bias, 0.125), atol=1e-6)


def test_fast_recurrent_lastkv_split_dag_varlen_and_decode() -> None:
    """Verify FastRecurrentLastKV Split-DAG parity, packed varlen zero-leak, and O(1) decode."""
    from lastkv.models.llm_base import FastRecurrentLastKV

    torch.manual_seed(41)
    cfg = RecurrentLastKVConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=128,
        vocab_size=128,
        chunk_size=8,
        v_layer_abs=2,
        prev_chunk_mode="sliding_1c",
        use_gradient_checkpointing=False,
        fuse_norm=False,
        fuse_swiglu=False,
        fuse_cross_entropy=False,
    )
    model = RecurrentLastKVForCausalLM(cfg)
    fast = FastRecurrentLastKV(model, use_checkpointing=False, ce_chunk_tokens=16)
    tokens = torch.randint(0, cfg.vocab_size, (2, 24))

    model.eval()
    with torch.no_grad():
        ref_out = model(input_ids=tokens, labels=tokens)
        fast_out = fast(tokens, labels=tokens)
    assert torch.isfinite(fast_out["loss"])
    assert abs(float(ref_out.loss.item()) - float(fast_out["loss"].item())) < 1e-4

    # Packed varlen backward
    model.train()
    model.zero_grad(set_to_none=True)
    packed = tokens.reshape(1, -1)
    cu = torch.tensor([0, 24, 48], dtype=torch.int32)
    out_v = fast(packed, labels=packed, cu_seqlens=cu)
    out_v["loss"].backward()
    assert model.model.layers[0].attn.q_proj.weight.grad is not None

    # O(1) ring-buffer decode
    model.eval()
    gen, _ = fast.fast_generate(tokens[:1, :10], max_new_tokens=4)
    assert gen.shape == (1, 14)


def test_hf_retrofit_posttrain_kl_opd_export_and_qwen4_imports(tmp_path: Path) -> None:
    """Verify universal HF N->1L retrofit (Split-DAG, KL, OPD-RL, export/reload, 1-KV gen) & Qwen4 imports."""
    from transformers import LlamaConfig, LlamaForCausalLM

    from lastkv.models.hf_retrofit import LastKVRetrofitConfig, load_lastkv_retrofitted, retrofit_hf_causal_lm
    from lastkv.models.qwen4 import (
        FastQwen4LastKVConfig,
        export_qwen4_lastkv_checkpoint,
        merge_lastkv_state_dicts,
        nullspace_orthogonal_graft,
    )
    from lastkv.ops.paged import compute_apc_safe_sliding_window
    from lastkv.train import DeepChunkKLDistillLoss, same_weight_fullkv_to_lastkv_opd_rl_step

    # 1. Verify 3-mode APC-safe window math & Qwen4 post-train imports
    assert compute_apc_safe_sliding_window("sliding_1c", 2048, 2048) == 4096
    assert compute_apc_safe_sliding_window("blend", 2048, 2048) == 6144
    assert compute_apc_safe_sliding_window("sliding_1c_blend_1c", 2048, 2048) == 6144
    assert FastQwen4LastKVConfig().prev_chunk_mode in ("blend", "sliding_1c", "sliding_1c_blend_1c")
    assert callable(export_qwen4_lastkv_checkpoint)

    # 2. Verify nullspace orthogonal grafting & merge_lastkv_state_dicts
    torch.manual_seed(5)
    w0 = torch.randn(16, 16)
    w1 = w0 + 0.1 * torch.randn(16, 16)
    w2 = w0 + 0.1 * torch.randn(16, 16)
    wm = nullspace_orthogonal_graft(w0, w1, w2, rank_k=4)
    assert wm.shape == w0.shape and torch.isfinite(wm).all()
    msd = merge_lastkv_state_dicts({"proj.weight": w0, "blend_params.a": torch.ones(2)}, {"proj.weight": w1, "blend_params.a": torch.ones(2)}, {"proj.weight": w2, "blend_params.a": torch.zeros(2)})
    assert torch.allclose(msd["blend_params.a"], torch.full((2,), 0.75))

    # 3. End-to-end HF LlamaForCausalLM retrofit (4L -> 1L [L2], Split-DAG sliding_1c)
    torch.manual_seed(43)
    lcfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    base = LlamaForCausalLM(lcfg)
    rcfg = LastKVRetrofitConfig(
        donor_layers=(2,),
        chunk_size=8,
        prev_chunk_mode="sliding_1c",
        use_dual_subspace=True,
        dyn_rank=8,
        gated_dyn=True,
        execution_mode="auto",
        ce_chunk_tokens=16,
    )
    wrapped = retrofit_hf_causal_lm(base, rcfg)
    x = torch.randint(0, 128, (2, 24))

    # SFT + Deep-Chunk KL distillation
    wrapped.train()
    with torch.no_grad():
        t_logits = wrapped(x, force_full_kv=True, return_logits=True)["logits"]
    s_logits = wrapped(x, force_full_kv=False, return_logits=True)["logits"]
    kl_res = DeepChunkKLDistillLoss(chunk_size=8, deep_chunk_weight=4.0, ce_weight=0.2)(
        s_logits[:, :-1], t_logits[:, :-1], labels=x[:, 1:]
    )
    kl_res["loss"].backward()
    assert wrapped.adapters["0"].m_k.grad is not None and wrapped.adapters["0"].m_k.grad.abs().sum() > 0

    # Zero-extra-VRAM Same-Weight Full-KV -> 1-KV OPD-RL step
    wrapped.zero_grad(set_to_none=True)
    y = x[:, 1:].contiguous()
    opd = same_weight_fullkv_to_lastkv_opd_rl_step(
        forward_hidden_fn=lambda fk: wrapped.forward_hidden(x, force_full_kv=fk)[:, :-1, :].contiguous(),
        lm_head_weight=wrapped.lm_head.weight,
        target_ids=y,
        old_logprobs=torch.full_like(y, -2.0, dtype=torch.float32),
        advantages=torch.ones_like(y, dtype=torch.float32),
        top_k=16,
        beta_opd=0.25,
        chunk_tokens=16,
    )
    opd["loss"].backward()
    assert torch.isfinite(opd["loss"])

    # Export (relative lastkv_alphas_path), reload, and run 1-KV generation
    out_dir = tmp_path / "retro_ckpt"
    wrapped.export_lastkv_checkpoint(str(out_dir))
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["lastkv_alphas_path"] == "lastkv_alphas.safetensors"
    reloaded = load_lastkv_retrofitted(str(out_dir), base_model_cls=LlamaForCausalLM)
    reloaded.eval()
    gen_ids, report = reloaded.prefill_and_generate(x[:1, :16], max_new_tokens=4)
    assert gen_ids.shape == (1, 20)
    assert report["compression_ratio"] > 1.5


def _tiny_retrofit(num_layers: int, **retrofit_kwargs):
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM

    from lastkv.models.hf_retrofit import retrofit_hf_causal_lm

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return retrofit_hf_causal_lm(LlamaForCausalLM(cfg), chunk_size=8, **retrofit_kwargs).eval()


@torch.no_grad()
@pytest.mark.parametrize("donor", [2, 3])
@pytest.mark.parametrize("prompt_len", [5, 8, 20, 48])
@pytest.mark.parametrize("sink_tokens", [0, 4])
def test_hf_retrofit_sliding_1c_generation_matches_forward(donor: int, prompt_len: int, sink_tokens: int) -> None:
    """Cached greedy decode must pick the same tokens as the full forward pass (with or without sink_tokens)."""
    model = _tiny_retrofit(4, donor_layers=(donor,), prev_chunk_mode="sliding_1c", sink_tokens=sink_tokens)
    seq, _ = model.prefill_and_generate(torch.randint(0, 128, (2, prompt_len)), max_new_tokens=24)
    logits = model(seq)["logits"][:, prompt_len - 1 : -1]
    chosen = logits.gather(-1, seq[:, prompt_len:, None]).squeeze(-1)
    torch.testing.assert_close(chosen, logits.amax(-1), atol=1e-5, rtol=0)


@torch.no_grad()
def test_hf_retrofit_sliding_1c_blend_1c_keeps_t1_pure_own_and_blends_t2() -> None:
    """sliding_1c_blend_1c must keep chunk t-1 pure own while blending chunk t-2 via ChunkBlendGate."""
    x = torch.randint(0, 128, (1, 32))  # 4 chunks of C=8
    m_blend = _tiny_retrofit(2, donor_layers=(0,), prev_chunk_mode="blend", execution_mode="chunk_major")
    m_s1b1 = _tiny_retrofit(2, donor_layers=(0,), prev_chunk_mode="sliding_1c_blend_1c", execution_mode="chunk_major")
    # Set alpha_k/v strongly toward donor (sigmoid(+8) ~ 0.9997) so own vs blended is sharply distinct
    for m in (m_blend, m_s1b1):
        m.blend_gates["1"].alpha_k_logit.fill_(8.0)
        m.blend_gates["1"].alpha_v_logit.fill_(8.0)

    out_full = m_s1b1(x, force_full_kv=True)["logits"]
    out_blend = m_blend(x)["logits"]
    out_s1b1 = m_s1b1(x)["logits"]

    # Chunk 1 (tokens 8..15): t-1 is chunk 0 -> pure own under sliding_1c_blend_1c (exact Full-KV match!),
    # whereas "blend" already blends chunk 0 with donor.
    torch.testing.assert_close(out_s1b1[:, 8:16], out_full[:, 8:16], atol=1e-5, rtol=0)
    assert (out_blend[:, 8:16] - out_full[:, 8:16]).abs().max().item() > 1e-3

    # Chunk 2 (tokens 16..23): sliding_1c_blend_1c blends t-2 (chunk 0) with donor, so it differs from Full-KV
    # AND differs from "blend" (which keeps t-1 blended too).
    assert (out_s1b1[:, 16:24] - out_full[:, 16:24]).abs().max().item() > 1e-3
    assert (out_s1b1[:, 16:24] - out_blend[:, 16:24]).abs().max().item() > 1e-3


@torch.no_grad()
@pytest.mark.parametrize("mode", ["sliding_1c", "blend", "sliding_1c_blend_1c"])
def test_hf_retrofit_matches_full_kv_when_donor_kv_equals_own_kv(mode: str) -> None:
    """If donor and consumer KV are identical, sharing the donor KV must not change the output."""
    model = _tiny_retrofit(2, donor_layers=(0,), prev_chunk_mode=mode, execution_mode="chunk_major")
    donor, consumer = model.backbone.layers
    consumer.load_state_dict(donor.state_dict())
    # Make the donor layer an identity map so both layers project the same hidden states
    donor.self_attn.o_proj.weight.zero_()
    donor.mlp.down_proj.weight.zero_()
    x = torch.randint(0, 128, (2, 44))
    torch.testing.assert_close(model(x)["logits"], model(x, force_full_kv=True)["logits"], atol=1e-5, rtol=0)


def test_3d_nvs_autoregressive_view_stream_training() -> None:
    """Verify causal interleaved multi-view NVS training computes finite L2/PSNR and full grads."""
    torch.manual_seed(53)
    mini_cfg = NVSConfig(image_size=32, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=2)
    model = LastKVNVSModel(mini_cfg).train()
    intr = torch.tensor([32.0, 32.0, 16.0, 16.0]).view(1, 1, 4).expand(1, 4, 4).contiguous()
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, 4, 1, 1)
    c2w[:, :, 0, 3] = torch.linspace(-0.2, 0.2, 4)
    c2w[:, :, 2, 3] = -2.0
    imgs = torch.rand(1, 4, 3, 32, 32)

    out = model.forward_autoregressive_train(intr, c2w, imgs, l1_weight=0.1)
    assert out["pred_views"].shape == (1, 3, 3, 32, 32)
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["psnr"])
    out["loss"].backward()
    grads_ok = sum(
        1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    )
    assert grads_ok == sum(1 for _ in model.parameters())


@pytest.mark.parametrize("local_sink", [False, True])
def test_video_h3_hybrid_forcing_calib_trainer_and_sampler_parity(tmp_path: Path, local_sink: bool) -> None:
    """Verify V-scale calibration, Hybrid Forcing trainer (with/without local_sink), and sample_kv == sample_naive."""
    from lastkv.models.video_h3 import (
        H3HybridForcingConfig,
        LastKVH3HybridForcingTrainer,
        calibrate_h3_v_scale,
        load_v_scale_calibration,
        sample_kv,
        sample_naive,
        save_v_scale_calibration,
    )

    torch.manual_seed(59)
    mini_h3_cfg = {
        "num_attention_heads": 2,
        "attention_head_dim": 128,
        "hidden_size": 128,
        "num_layers": 4,
        "num_refiner_layers": 1,
        "ffn_dim": 256,
        "in_channels": 8,
        "audio_in_channels": 8,
        "patch_size": [1, 2, 2],
        "text_dim": 64,
        "freq_dim": 64,
        "time_embed_hidden_dim": 128,
        "time_embed_dim": 64,
        "rope_freq_dim": 16,
        "rope_theta": 10000.0,
    }
    num_frames = 3  # 3 chunks of 1 frame/block so k=0,1,2 exercises local_sink on k>=2
    clips = [
        (torch.randn(num_frames, 8, 4, 4), torch.randn(4, 64))
        for _ in range(2)
    ]

    # 1. Full-KV base model V-scale calibration + JSON round-trip + SHA256 verification
    fullkv = LastKVH3Model.build_fast_on_device(
        device="cpu", is_akv=False, config=mini_h3_cfg, seed=11, dtype=torch.float32
    )
    calib = calibrate_h3_v_scale(
        fullkv, clips, num_frame_per_block=1, num_clean_chunks=1, clean_t=0.999, shift=8.0
    )
    assert calib["log_scale"].shape == (4, 2)
    assert torch.allclose(calib["log_scale"][3], torch.zeros(2, dtype=torch.float64), atol=1e-12)
    calib_path = str(tmp_path / f"v_scale_sink{int(local_sink)}.json")
    sha = save_v_scale_calibration(calib, calib_path)
    loaded_calib = load_v_scale_calibration(calib_path, expected_sha256=sha, num_layers=4, num_heads=2)
    assert torch.allclose(loaded_calib, calib["log_scale"], atol=1e-10)

    # 2. Initialize LastKV-H3 from Full-KV base weights + calibrated V-scale and run Hybrid Forcing training
    akv = LastKVH3Model.build_fast_on_device(
        device="cpu",
        is_akv=True,
        config=mini_h3_cfg,
        seed=11,
        dtype=torch.float32,
        local_prev=True,
        local_sink=local_sink,
    )
    akv.load_state_dict(fullkv.state_dict(), strict=False)
    akv.attach_v_scale(loaded_calib)
    akv.train()
    akv.gradient_checkpointing_enable()

    hf_cfg = H3HybridForcingConfig(
        num_train_timesteps=1000,
        timestep_shift=8.0,
        min_step=20,
        max_step=980,
        num_frame_per_block=1,
        clean_mode="random",
        num_clean_chunks=1,
        clean_t=0.999,
    )
    trainer = LastKVH3HybridForcingTrainer(akv, config=hf_cfg)
    clean_latents = torch.stack([c[0] for c in clips], dim=0)
    prompt_embeds = torch.stack([c[1] for c in clips], dim=0)

    res = trainer.compute_loss(clean_latents, prompt_embeds, clip_seeds=[101, 102])
    assert torch.isfinite(res["loss"])
    assert res["x0_pred"].shape == clean_latents.shape
    assert int(res["clean_chunk_masks"][0].sum().item()) == 1
    res["loss"].backward()

    for name, p in akv.named_parameters():
        if any(tag in name for tag in ("hist_v_log_scale", "hist_prev_alpha_logit")):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, (
                f"Expected nonzero grad on {name}"
            )
    assert akv.transformer_blocks[0].attn.norm_k.weight.grad is not None
    assert akv.transformer_blocks[0].attn.norm_k.weight.grad.abs().sum() > 0

    val = trainer.validation_loss(clean_latents[:1], prompt_embeds[:1], eval_timesteps=(150, 600), seed=42)
    assert torch.isfinite(torch.tensor(val["mean_loss"]))

    # 3. Exact parity: sample_kv vs sample_naive for BOTH AKV (akv_ref) and Full-KV (hf_ref)
    akv.eval()
    akv.gradient_checkpointing_disable()
    pe0 = prompt_embeds[0]
    lat_akv_kv = sample_kv(
        akv, pe0, num_frames=num_frames, latent_height=4, latent_width=4, in_channels=8,
        num_frame_per_block=1, steps=2, shift=5.0, clean_t=0.999, seed=77,
        device="cpu", dtype=torch.float32, mode="akv_ref",
    )
    lat_akv_naive = sample_naive(
        akv, pe0, num_frames=num_frames, latent_height=4, latent_width=4, in_channels=8,
        num_frame_per_block=1, steps=2, shift=5.0, clean_t=0.999, seed=77,
        device="cpu", dtype=torch.float32,
    )
    assert (lat_akv_kv - lat_akv_naive).abs().max().item() < 1e-4

    if not local_sink:
        fullkv.eval()
        lat_hf_kv = sample_kv(
            fullkv, pe0, num_frames=num_frames, latent_height=4, latent_width=4, in_channels=8,
            num_frame_per_block=1, steps=2, shift=5.0, clean_t=0.999, seed=77,
            device="cpu", dtype=torch.float32, mode="hf_ref",
        )
        lat_hf_naive = sample_naive(
            fullkv, pe0, num_frames=num_frames, latent_height=4, latent_width=4, in_channels=8,
            num_frame_per_block=1, steps=2, shift=5.0, clean_t=0.999, seed=77,
            device="cpu", dtype=torch.float32,
        )
        assert (lat_hf_kv - lat_hf_naive).abs().max().item() < 1e-4


def test_nvs_3d_trainer_parity_and_backward() -> None:
    """Verify lastkv/models/nvs_3d/trainer LastKV-NVS trainer matches LastKVNVSModel's 196 state_dict keys, forward, and backward."""
    import sys

    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    nvs_train_root = str(repo_root / "lastkv" / "models" / "nvs_3d" / "trainer")
    added = nvs_train_root not in sys.path
    if added:
        sys.path.insert(0, nvs_train_root)
    try:
        from model.lvsm_nvs import Images2latent3D, edict

        # 1. Exact 196-key state_dict & shape match for full 24L d=768 DL3DV-512 stage config on meta device
        with open(repo_root / "lastkv" / "models" / "nvs_3d" / "trainer" / "configs" / "lastkv_nvs_dl3dv_512.yaml", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        cfg_full = edict(raw_cfg)
        cfg_full.training.perceptual_loss_weight = 0.0
        with torch.device("meta"):
            train_full = Images2latent3D(cfg_full)
            infer_full = LastKVNVSModel(NVSConfig.for_domain("dl3dv"))
        train_sd = train_full.state_dict()
        infer_sd = infer_full.state_dict()
        assert len(train_sd) == 196
        assert set(train_sd.keys()) == set(infer_sd.keys())
        for k in infer_sd:
            assert train_sd[k].shape == infer_sd[k].shape, f"Shape mismatch on {k}"

        # 2. Tiny CPU FP32 numerical parity (shared_kv_storage ON) + backward gradients
        torch.manual_seed(67)
        cfg_tiny = edict(
            {
                "model": {
                    "class_name": "model.lvsm_nvs.Images2latent3D",
                    "image_size": 16,
                    "patch_size": 8,
                    "act_ckpt": False,
                    "dim": 64,
                    "layers": 4,
                    "block_config": {
                        "type": "model.blocks.transformer_diffkvcache.MemoryModel",
                        "params": {
                            "attn_head_dim": 16,
                            "inter_multi": 3,
                            "v_gap": 95,
                            "transformer_version": "v0",
                            "vi_rms_norm": True,
                            "pre_vi_source": "xi_memory_in",
                            "use_separate_last_to_kv": False,
                        },
                    },
                },
                "training": {
                    "lpips_loss_weight": 0.0,
                    "perceptual_loss_weight": 0.0,
                },
            }
        )
        train_tiny = Images2latent3D(cfg_tiny).train()
        assert train_tiny.transformer_blocks._kv_share_src == 3

        infer_tiny = LastKVNVSModel(
            NVSConfig(image_size=16, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=3)
        ).train()
        infer_tiny.load_state_dict(train_tiny.state_dict(), strict=True)

        intr = torch.tensor([16.0, 16.0, 8.0, 8.0]).view(1, 1, 4).expand(1, 4, 4).contiguous()
        c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, 4, 1, 1)
        c2w[:, :, 0, 3] = torch.linspace(-0.2, 0.2, 4)
        c2w[:, :, 2, 3] = -2.0
        imgs = torch.rand(1, 4, 3, 16, 16)

        batch = {"image": imgs, "fxfycxcy": intr, "c2w": c2w}
        train_res = train_tiny(batch)
        infer_res = infer_tiny.forward_autoregressive_train(intr, c2w, imgs)
        assert (train_res["rendering"] - infer_res["pred_views"]).abs().max().item() < 1e-5
        assert abs(float(train_res["loss_metrics"]["l2_loss"].detach().item()) - float(infer_res["l2_loss"].detach().item())) < 1e-5

        train_res["loss_metrics"]["loss"].backward()
        grads_ok = sum(
            1
            for p in train_tiny.parameters()
            if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        )
        assert grads_ok == sum(1 for _ in train_tiny.parameters())
    finally:
        if added and nvs_train_root in sys.path:
            sys.path.remove(nvs_train_root)


def test_nvs_manifest_loader_and_demo(tmp_path: Path) -> None:
    """Verify resize_and_crop and load_manifest round-trip on a local scene directory."""
    import importlib.util

    pytest.importorskip("PIL")
    from lastkv.models.nvs_3d import load_manifest

    script_path = Path(__file__).resolve().parents[1] / "examples" / "render_3d_nvs.py"
    spec = importlib.util.spec_from_file_location("render_3d_nvs", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    manifest = mod.create_demo_scene(tmp_path / "demo_scene", image_size=16, context_size=24)
    batch = load_manifest(manifest, image_size=16)
    assert batch["context_images"].shape == (1, 1, 3, 16, 16)
    assert batch["context_intrinsics"].shape == (1, 1, 4)
    assert batch["target_c2w"].shape == (1, 2, 4, 4)
    assert torch.isfinite(batch["context_images"]).all()


def test_nvs_turbo_parity_and_tp_sharding() -> None:
    """Verify NVSTurboModel (tokens_target_turbo, lastkv_turbo, fullkv_turbo, compact_scratch, unprepare_turbo)."""
    from lastkv.models.nvs_3d import NVSTurboModel

    torch.manual_seed(71)
    cfg = NVSConfig(image_size=16, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=3)
    base = LastKVNVSModel(cfg).eval()
    turbo = NVSTurboModel.from_nvs_model(base, tp_size=1).prepare_turbo()
    assert turbo._turbo_prepared is True

    sv = cfg.tokens_per_view
    v_ctx = 3
    sh = v_ctx * sv
    H = cfg.num_heads
    D = cfg.head_dim

    intr = torch.tensor([16.0, 16.0, 8.0, 8.0]).view(1, 1, 4)
    c2w = torch.eye(4).view(1, 1, 4, 4).clone()
    c2w[:, :, 2, 3] = -2.0

    tok_ref = turbo.tokens_ref(intr, c2w)
    tok_fast = turbo.tokens_target_turbo(intr, c2w)
    assert (tok_ref - tok_fast).abs().max().item() < 1e-5

    kb = torch.randn((1, H, sh + sv, D)) * 0.05
    vb = torch.randn((1, H, sh + sv, D)) * 0.05
    kc, vc = kb[:, :, :sh, :].contiguous(), vb[:, :, :sh, :].contiguous()

    out_ref = turbo.image_token_decoder(turbo.forward_lastkv_ref(tok_ref, (kc, vc)))
    out_turbo = turbo.image_token_decoder(turbo.forward_lastkv_turbo(tok_fast, kb, vb, pos=sh))
    assert (out_ref - out_turbo).abs().max().item() < 1e-5

    k_bufs = [torch.randn((1, H, sh + sv, D)) * 0.05 for _ in range(cfg.layers)]
    v_bufs = [torch.randn((1, H, sh + sv, D)) * 0.05 for _ in range(cfg.layers)]
    caches_ref = [(ki[:, :, :sh, :].contiguous(), vi[:, :, :sh, :].contiguous()) for ki, vi in zip(k_bufs, v_bufs)]
    k_pers = [c[0] for c in caches_ref]
    v_pers = [c[1] for c in caches_ref]

    out_fref = turbo.image_token_decoder(turbo.forward_fullkv_ref(tok_ref, caches_ref))
    out_fturbo = turbo.image_token_decoder(turbo.forward_fullkv_turbo(tok_fast, k_bufs, v_bufs, pos=sh))
    out_fcomp = turbo.image_token_decoder(
        turbo.forward_fullkv_turbo(tok_fast, k_pers, v_pers, pos=sh, compact_scratch=True)
    )
    assert (out_fref - out_fturbo).abs().max().item() < 1e-5
    assert (out_fref - out_fcomp).abs().max().item() < 1e-5

    # Verify TP=2 rank weight sharding shapes & unprepare_turbo
    turbo_tp2 = NVSTurboModel.from_nvs_model(base, tp_size=2, tp_rank=1)
    assert turbo_tp2.blocks[0].heads == H // 2
    assert turbo_tp2.blocks[0].to_out.weight.shape == (cfg.dim, cfg.dim // 2)
    turbo.unprepare_turbo()
    assert turbo._turbo_prepared is False
    assert turbo.blocks[0].to_q.weight.requires_grad


def test_llm_shared_kv_proj_with_fast_recurrent_lastkv() -> None:
    """Verify RecurrentLastKVForCausalLM(shared_kv_proj=True) with FastRecurrentLastKV."""
    from lastkv.models.llm_base import FastRecurrentLastKV

    # Verify 124m/760m presets default to sliding_1c + shared_kv_proj=True
    p760 = RecurrentLastKVConfig.from_preset("760m")
    assert p760.hidden_size == 1536 and p760.num_hidden_layers == 24
    assert p760.prev_chunk_mode == "sliding_1c" and p760.shared_kv_proj is True
    p124 = RecurrentLastKVConfig.from_preset("124m")
    assert p124.hidden_size == 768 and p124.num_hidden_layers == 12
    assert p124.prev_chunk_mode == "sliding_1c" and p124.shared_kv_proj is True

    for prev_mode in ("sliding_1c", "blend"):
        torch.manual_seed(73)
        scfg = RecurrentLastKVConfig.from_preset(
            "760m",
            hidden_size=64,
            num_hidden_layers=4,
            num_heads=4,
            num_kv_heads=2,
            intermediate_size=128,
            vocab_size=128,
            chunk_size=8,
            max_position_embeddings=64,
            prev_chunk_mode=prev_mode,
            use_gradient_checkpointing=False,
            fuse_norm=False,
            fuse_swiglu=False,
            fuse_cross_entropy=False,
            fuse_linear_cross_entropy=False,
        )
        assert scfg.shared_kv_proj is True
        smodel = RecurrentLastKVForCausalLM(scfg)
        assert hasattr(smodel.model, "deep_kv_norm") and hasattr(smodel.model, "deep_kv_proj")

        tokens = torch.randint(0, scfg.vocab_size, (2, 24))
        if prev_mode == "sliding_1c":
            smodel.eval()
            fast = FastRecurrentLastKV(smodel, use_checkpointing=False, ce_chunk_tokens=16)
            assert fast.shared_kv_proj is True
            with torch.no_grad():
                ref_out = smodel(input_ids=tokens, labels=tokens)
                fast_out = fast(tokens, labels=tokens)
            assert abs(float(ref_out.loss.item()) - float(fast_out["loss"].item())) < 1e-4

            # Verify backward reaches deep_kv_norm and deep_kv_proj + packed varlen + fast_generate
            smodel.train()
            smodel.zero_grad(set_to_none=True)
            out_tr = smodel(input_ids=tokens, labels=tokens)
            out_tr.loss.backward()
            assert smodel.model.deep_kv_proj.weight.grad is not None
            assert smodel.model.deep_kv_proj.weight.grad.abs().sum() > 0
            assert smodel.model.deep_kv_norm.weight.grad is not None

            smodel.zero_grad(set_to_none=True)
            packed = tokens.reshape(1, -1)
            cu = torch.tensor([0, 24, 48], dtype=torch.int32)
            out_v = fast(packed, labels=packed, cu_seqlens=cu)
            out_v["loss"].backward()
            assert smodel.model.deep_kv_proj.weight.grad is not None

            smodel.eval()
            gen, _ = fast.fast_generate(tokens[:1, :10], max_new_tokens=4)
            assert gen.shape == (1, 14)
        else:
            smodel.train()
            out_tr = smodel(input_ids=tokens, labels=tokens)
            assert torch.isfinite(out_tr.loss)
            out_tr.loss.backward()
            assert smodel.model.deep_kv_proj.weight.grad is not None
            assert smodel.model.deep_kv_proj.weight.grad.abs().sum() > 0


