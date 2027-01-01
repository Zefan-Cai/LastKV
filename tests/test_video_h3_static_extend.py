"""Regression tests for zero-copy ``StaticAKVHistoryBuffer`` in ``LastKVH3Model``."""

from __future__ import annotations

import pytest
import torch

from lastkv.models.video_h3 import LastKVH3Model, StaticAKVHistoryBuffer, make_chunk_inputs


def _mini_h3_cfg() -> dict:
    return {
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
        "norm_eps": 1e-5,
        "qk_norm_eps": 1e-5,
        "final_norm_eps": 1e-5,
    }


@torch.no_grad()
@pytest.mark.parametrize("bhsd", [False, True])
def test_static_akv_history_buffer_matches_dynamic_extend_cache(bhsd: bool) -> None:
    """Sequential rollout with StaticAKVHistoryBuffer must match dynamic torch.cat extend_cache."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    torch.manual_seed(17)
    model = LastKVH3Model(
        _mini_h3_cfg(),
        is_akv=True,
        history_align="regain_k_scale_v",
        local_prev=True,
        prev_mode="blend",
    ).to(device=device, dtype=dtype).eval()

    mode = "akv_fast" if (bhsd and device.type == "cuda") else "akv_ref"
    n_chunks = 4
    n_vid = 6  # 1 frame * (4//2) * (6//2)
    n_txt = 4
    text_embeds = torch.randn(1, n_txt, 128, device=device, dtype=dtype)

    dyn_cache = None
    stat_cache = model.allocate_akv_static_cache(
        batch_size=1,
        max_seq_len=n_chunks * n_vid,
        bhsd=(mode == "akv_fast"),
        device=device,
        dtype=dtype,
    )
    buf0 = stat_cache[0]
    assert isinstance(buf0, StaticAKVHistoryBuffer)
    k_ptr0 = buf0.k_buf.data_ptr()
    v_ptr0 = buf0.v_buf.data_ptr()

    for c in range(n_chunks):
        inp = make_chunk_inputs(
            batch_size=1,
            chunk_idx=c,
            num_frame_per_block=1,
            latent_height=4,
            latent_width=6,
            in_channels=8,
            text_len=n_txt,
            text_embeds=text_embeds,
            sigma_val=0.5,
            device=device,
            dtype=dtype,
        )
        out_dyn, kept_dyn = model.forward_cached(
            inp["video_states"],
            inp["text_embeds"],
            inp["timestep"],
            inp["timestep_indices"],
            inp["token_tags"],
            inp["position_ids"],
            inp["video_indices"],
            inp["text_indices"],
            kv_cache=dyn_cache,
            keep_rows=inp["video_indices"],
            mode=mode,
        )
        out_stat, kept_stat = model.forward_cached(
            inp["video_states"],
            inp["text_embeds"],
            inp["timestep"],
            inp["timestep_indices"],
            inp["token_tags"],
            inp["position_ids"],
            inp["video_indices"],
            inp["text_indices"],
            kv_cache=stat_cache,
            keep_rows=inp["video_indices"],
            mode=mode,
        )
        torch.testing.assert_close(out_stat, out_dyn, atol=1e-5, rtol=1e-5)
        dyn_cache = model.extend_cache(dyn_cache, kept_dyn, mode=mode)
        stat_cache = model.extend_cache(stat_cache, kept_stat, mode=mode)
        assert stat_cache[0] is buf0
        assert buf0.k_buf.data_ptr() == k_ptr0
        assert buf0.v_buf.data_ptr() == v_ptr0
        assert buf0.length == (c + 1) * n_vid


def test_static_akv_history_buffer_overflow_raises() -> None:
    from lastkv.models.video_h3 import AKVHistory

    buf = StaticAKVHistoryBuffer(
        k_buf=torch.empty(1, 2, 8, 4),
        v_buf=torch.empty(1, 2, 8, 4),
        length=0,
        bhsd=True,
    )
    chunk = AKVHistory(k=torch.ones(1, 2, 5, 4), v=torch.ones(1, 2, 5, 4), bhsd=True)
    buf.append(chunk)
    assert buf.length == 5
    with pytest.raises(ValueError, match="overflow"):
        buf.append(chunk)
