#!/usr/bin/env python3
"""Generate deterministic Golden Parity `.safetensors` fixtures for third-party inference engines (R08).

Creates 5 compact (< 1 MB total) reference test cases in `tests/golden_parity/`:
  1. `case1_sliding_1c_basic.safetensors`      — unaligned S=52, C=16, sink=4, pure 2-zone LSE merge
  2. `case2_partial_rope_adapter.safetensors`  — Qwen3.5-style PartialRoPE + NoPE + gated dynq/dyno + output gate
  3. `case3_xhdual_qwen4_1kv.safetensors`      — Qwen4-style H_kv=2 cross-head dual donor (xhdual) + dynq/dyno + gate
  4. `case4_pinned_tool_spans.safetensors`     — R01 mid-sequence pinned full-KV tool span (zero double-counting)
  5. `case5_unaligned_apc_decode.safetensors`  — prefill S=38 + 4 incremental decode steps (exact full-seq parity)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from lastkv.models.qwen3_5.retrofit_qwen3_5 import PartialRoPEDualSubspaceAdapter


def _sdpa_masked_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64-accumulated reference SDPA returning (O [B,Hq,Q,D] fp32, LSE [B,Hq,Q] fp32)."""
    Hq, Hkv = q.size(1), k.size(1)
    g = Hq // Hkv
    ke = k.repeat_interleave(g, dim=1).double()
    ve = v.repeat_interleave(g, dim=1).double()
    qd = q.double()
    sc = torch.matmul(qd, ke.transpose(-2, -1)) * float(scale)
    sc = sc.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(sc, dim=-1)
    fin = torch.isfinite(lse)
    safe_lse = torch.where(fin, lse, torch.zeros_like(lse))
    probs = torch.where(fin.unsqueeze(-1), torch.exp(sc - safe_lse.unsqueeze(-1)), torch.zeros_like(sc))
    out = torch.matmul(probs, ve)
    return out.float(), lse.float()


def _merge_lse_ref(
    o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    l1, l2 = lse1.double(), lse2.double()
    m = torch.maximum(l1, l2)
    fin = torch.isfinite(m)
    sm = torch.where(fin, m, torch.zeros_like(m))
    w1 = torch.where(torch.isfinite(l1), torch.exp(l1 - sm), torch.zeros_like(l1))
    w2 = torch.where(torch.isfinite(l2), torch.exp(l2 - sm), torch.zeros_like(l2))
    denom = w1 + w2
    lse_tot = torch.where(denom > 0, sm + torch.log(denom.clamp_min(1e-30)), torch.full_like(sm, float("-inf")))
    a1 = torch.where(denom > 0, w1 / denom.clamp_min(1e-30), torch.zeros_like(w1))
    a2 = torch.where(denom > 0, w2 / denom.clamp_min(1e-30), torch.zeros_like(w2))
    out = a1.unsqueeze(-1) * o1.double() + a2.unsqueeze(-1) * o2.double()
    return out.float(), lse_tot.float()


def _build_zone_masks(S: int, C: int, sink: int, pinned: Tuple[Tuple[int, int], ...] = ()) -> Tuple[torch.Tensor, torch.Tensor]:
    qi = torch.arange(S).unsqueeze(1)
    kj = torch.arange(S).unsqueeze(0)
    causal = kj <= qi
    is_win = causal & (qi - kj < C)
    is_sink = causal & (kj < sink)
    is_pin = torch.zeros((1, S), dtype=torch.bool)
    for s, e in pinned:
        is_pin[:, s:e] = True
    is_pin = causal & is_pin
    own_mask = is_win | is_sink | is_pin
    don_mask = causal & (~own_mask)
    assert not (own_mask & don_mask).any(), "Own and donor masks must be strictly disjoint!"
    assert torch.equal(own_mask | don_mask, causal), "Own U Donor must cover exact causal triangle!"
    return own_mask, don_mask


def generate_all(out_dir: str) -> Dict[str, Dict[str, object]]:
    os.makedirs(out_dir, exist_ok=True)
    gen = torch.Generator().manual_seed(20261231)
    manifest: Dict[str, Dict[str, object]] = {}

    # ------------------------------------------------------------------
    # Case 1: Basic sliding_1c (unaligned S=52, C=16, sink=4, no adapter)
    # ------------------------------------------------------------------
    B, Hq, Hkv, S, D, C, sink = 1, 8, 2, 52, 32, 16, 4
    scale = D ** -0.5
    q = torch.randn(B, Hq, S, D, generator=gen) * 0.5
    k_own = torch.randn(B, Hkv, S, D, generator=gen) * 0.5
    v_own = torch.randn(B, Hkv, S, D, generator=gen) * 0.5
    k_don = torch.randn(B, Hkv, S, D, generator=gen) * 0.5
    v_don = torch.randn(B, Hkv, S, D, generator=gen) * 0.5
    own_m, don_m = _build_zone_masks(S, C, sink)
    o_own, lse_own = _sdpa_masked_lse(q, k_own, v_own, own_m, scale)
    o_don, lse_don = _sdpa_masked_lse(q, k_don, v_don, don_m, scale)
    o_tot, lse_tot = _merge_lse_ref(o_own, lse_own, o_don, lse_don)
    f1 = os.path.join(out_dir, "case1_sliding_1c_basic.safetensors")
    save_file(
        {
            "q": q, "k_own": k_own, "v_own": v_own, "k_don": k_don, "v_don": v_don,
            "o_own": o_own, "lse_own": lse_own, "o_don": o_don, "lse_don": lse_don,
            "o_tot": o_tot, "lse_tot": lse_tot,
        },
        f1,
    )
    manifest["case1_sliding_1c_basic"] = {"file": os.path.basename(f1), "S": S, "C": C, "sink": sink, "Hq": Hq, "Hkv": Hkv, "D": D}

    # ------------------------------------------------------------------
    # Case 2: PartialRoPEDualSubspaceAdapter (Qwen3.5-style + output gate)
    # ------------------------------------------------------------------
    rot_d = 8
    ad = PartialRoPEDualSubspaceAdapter(Hkv, Hq, D, rot_d, dyn_rank=8, gated_dyn=True)
    with torch.no_grad():
        ad.mk_rope_a.add_(torch.randn_like(ad.mk_rope_a) * 0.1)
        ad.mk_rope_b.add_(torch.randn_like(ad.mk_rope_b) * 0.1)
        ad.mk_nope.add_(torch.randn_like(ad.mk_nope) * 0.05)
        ad.mv.add_(torch.randn_like(ad.mv) * 0.05)
        ad.dynq_w2.copy_(torch.randn_like(ad.dynq_w2) * 0.05)
        ad.dyno_w2.copy_(torch.randn_like(ad.dyno_w2) * 0.05)
    gate = torch.randn(B, Hq, S, D, generator=gen) * 0.5
    q_past = ad.project_query(q)
    o_don_raw, lse_don_2 = _sdpa_masked_lse(q_past, k_don, v_don, don_m, scale)
    o_don_proj = ad.project_donor_output(o_don_raw, q_raw_bhsd=q)
    o_tot_2, lse_tot_2 = _merge_lse_ref(o_own, lse_own, o_don_proj, lse_don_2)
    o_gated_2 = o_tot_2 * torch.sigmoid(gate)
    t2 = {
        "q": q, "k_own": k_own, "v_own": v_own, "k_don": k_don, "v_don": v_don, "gate": gate,
        "q_past": q_past, "o_own": o_own, "lse_own": lse_own,
        "o_don_raw": o_don_raw, "lse_don": lse_don_2, "o_don_proj": o_don_proj,
        "o_tot": o_tot_2, "lse_tot": lse_tot_2, "o_gated": o_gated_2,
    }
    for k, v in ad.export_state(prefix="adapter").items():
        t2[k] = v.float()
    f2 = os.path.join(out_dir, "case2_partial_rope_adapter.safetensors")
    save_file(t2, f2)
    manifest["case2_partial_rope_adapter"] = {
        "file": os.path.basename(f2), "S": S, "C": C, "sink": sink, "Hq": Hq, "Hkv": Hkv, "D": D, "rotary_dim": rot_d, "dyn_rank": 8
    }

    # ------------------------------------------------------------------
    # Case 3: Cross-head dual donor (Qwen4 xhdual, Hkv=2, Hq=8, D=32, rot=8)
    # ------------------------------------------------------------------
    half_r = rot_d // 2
    nope_d = D - rot_d
    mk_ra = torch.eye(2).unsqueeze(-1).expand(2, 2, half_r).clone() + torch.randn(2, 2, half_r, generator=gen) * 0.08
    mk_rb = torch.randn(2, 2, half_r, generator=gen) * 0.08
    mk_nope = torch.eye(2 * nope_d) + torch.randn(2 * nope_d, 2 * nope_d, generator=gen) * 0.03
    mv = torch.eye(2 * D) + torch.randn(2 * D, 2 * D, generator=gen) * 0.03

    # Build q_hi0, q_hi1 [B, Hq, S, D]
    G = Hq // 2
    q_kv = q.view(B, 2, G, S, D)
    q0_r = q_kv[..., :half_r]
    q1_r = q_kv[..., half_r:rot_d]
    q_hi0_list, q_hi1_list = [], []
    # mk_ra[d, o, r]: donor head d in {0,1}, own kv head o in {0,1}
    for d_h in (0, 1):
        ra = mk_ra[d_h].view(1, 2, 1, 1, half_r)
        rb = mk_rb[d_h].view(1, 2, 1, 1, half_r)
        r0 = ra * q0_r + rb * q1_r
        r1 = -rb * q0_r + ra * q1_r
        # NoPE: [2*nope_d, 2*nope_d] -> slice [d_h*nope_d:(d_h+1)*nope_d, o*nope_d:(o+1)*nope_d]
        qn_parts = []
        for o_h in (0, 1):
            w_block = mk_nope[d_h * nope_d : (d_h + 1) * nope_d, o_h * nope_d : (o_h + 1) * nope_d]
            qn_parts.append(torch.matmul(q_kv[:, o_h, :, :, rot_d:], w_block.t()))
        qn_d = torch.stack(qn_parts, dim=1)  # [B, 2, G, S, nope_d]
        q_dh = torch.cat([r0, r1, qn_d], dim=-1).reshape(B, Hq, S, D)
        if d_h == 0:
            q_hi0_list.append(q_dh)
        else:
            q_hi1_list.append(q_dh)
    q_hi0, q_hi1 = q_hi0_list[0], q_hi1_list[0]

    # Exact joint softmax over Own + Cross-Head Donor
    ke_own = k_own.repeat_interleave(G, dim=1).double()
    ve_own = v_own.repeat_interleave(G, dim=1).double()
    s_own = torch.matmul(q.double(), ke_own.transpose(-2, -1)) * scale
    s_don = (
        torch.matmul(q_hi0.double(), k_don[:, 0:1].expand(-1, Hq, -1, -1).double().transpose(-2, -1))
        + torch.matmul(q_hi1.double(), k_don[:, 1:2].expand(-1, Hq, -1, -1).double().transpose(-2, -1))
    ) * scale
    scores = torch.where(own_m.unsqueeze(0).unsqueeze(0), s_own, s_don)
    scores = scores.masked_fill(~(own_m | don_m).unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    p_own = probs * own_m.unsqueeze(0).unsqueeze(0).double()
    p_don = probs * don_m.unsqueeze(0).unsqueeze(0).double()
    o_own_3 = torch.matmul(p_own, ve_own).float()
    o_h0 = torch.matmul(p_don, v_don[:, 0:1].expand(-1, Hq, -1, -1).double()).float()
    o_h1 = torch.matmul(p_don, v_don[:, 1:2].expand(-1, Hq, -1, -1).double()).float()
    o_cat = torch.cat([o_h0, o_h1], dim=-1).view(B, 2, G, S, 2 * D)
    o_don_3_parts = []
    for o_h in (0, 1):
        w_v = mv[:, o_h * D : (o_h + 1) * D]  # [2*D, D]
        o_don_3_parts.append(torch.matmul(o_cat[:, o_h], w_v))
    o_don_3 = torch.stack(o_don_3_parts, dim=1).reshape(B, Hq, S, D)
    o_gated_3 = (o_own_3 + o_don_3) * torch.sigmoid(gate)

    f3 = os.path.join(out_dir, "case3_xhdual_qwen4_1kv.safetensors")
    save_file(
        {
            "q": q, "k_own": k_own, "v_own": v_own, "k_don": k_don, "v_don": v_don, "gate": gate,
            "mk_rope_a_hi": mk_ra, "mk_rope_b_hi": mk_rb, "mk_nope_hi": mk_nope, "mv_hi": mv,
            "q_hi0": q_hi0, "q_hi1": q_hi1, "o_own": o_own_3, "o_don_proj": o_don_3, "o_gated": o_gated_3,
        },
        f3,
    )
    manifest["case3_xhdual_qwen4_1kv"] = {
        "file": os.path.basename(f3), "S": S, "C": C, "sink": sink, "Hq": Hq, "Hkv": 2, "D": D, "rotary_dim": rot_d
    }

    # ------------------------------------------------------------------
    # Case 4: Pinned Full-KV Tool Span (R01, pinned=[(18, 24)], zero overlap)
    # ------------------------------------------------------------------
    pinned = ((18, 24),)
    own_m4, don_m4 = _build_zone_masks(S, C, sink, pinned=pinned)
    o_own_4, lse_own_4 = _sdpa_masked_lse(q, k_own, v_own, own_m4, scale)
    o_don_4, lse_don_4 = _sdpa_masked_lse(q_past, k_don, v_don, don_m4, scale)
    o_don_4p = ad.project_donor_output(o_don_4, q_raw_bhsd=q)
    o_tot_4, lse_tot_4 = _merge_lse_ref(o_own_4, lse_own_4, o_don_4p, lse_don_4)
    f4 = os.path.join(out_dir, "case4_pinned_tool_spans.safetensors")
    save_file(
        {
            "q": q, "q_past": q_past, "k_own": k_own, "v_own": v_own, "k_don": k_don, "v_don": v_don,
            "o_own": o_own_4, "lse_own": lse_own_4, "o_don_raw": o_don_4, "lse_don": lse_don_4,
            "o_don_proj": o_don_4p, "o_tot": o_tot_4, "lse_tot": lse_tot_4,
        },
        f4,
    )
    manifest["case4_pinned_tool_spans"] = {
        "file": os.path.basename(f4), "S": S, "C": C, "sink": sink, "pinned_spans": [[18, 24]], "Hq": Hq, "Hkv": Hkv, "D": D
    }

    # ------------------------------------------------------------------
    # Case 5: Unaligned APC Prefill (0..37) + 4 Incremental Decode Steps (38..41)
    # ------------------------------------------------------------------
    S5 = 42
    prefill_len = 38
    own_m5, don_m5 = _build_zone_masks(S5, C, sink)
    o_own_5, lse_own_5 = _sdpa_masked_lse(q[:, :, :S5], k_own[:, :, :S5], v_own[:, :, :S5], own_m5, scale)
    o_don_5, lse_don_5 = _sdpa_masked_lse(q_past[:, :, :S5], k_don[:, :, :S5], v_don[:, :, :S5], don_m5, scale)
    o_don_5p = ad.project_donor_output(o_don_5, q_raw_bhsd=q[:, :, :S5])
    o_tot_5, lse_tot_5 = _merge_lse_ref(o_own_5, lse_own_5, o_don_5p, lse_don_5)
    f5 = os.path.join(out_dir, "case5_unaligned_apc_decode.safetensors")
    save_file(
        {
            "q": q[:, :, :S5].contiguous(),
            "q_past": q_past[:, :, :S5].contiguous(),
            "k_own": k_own[:, :, :S5].contiguous(),
            "v_own": v_own[:, :, :S5].contiguous(),
            "k_don": k_don[:, :, :S5].contiguous(),
            "v_don": v_don[:, :, :S5].contiguous(),
            "o_tot_full": o_tot_5,
            "o_tot_decode_tail": o_tot_5[:, :, prefill_len:].contiguous(),
            "lse_tot_full": lse_tot_5,
        },
        f5,
    )
    manifest["case5_unaligned_apc_decode"] = {
        "file": os.path.basename(f5), "S": S5, "prefill_len": prefill_len, "decode_steps": S5 - prefill_len, "C": C, "sink": sink
    }

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate LastKV Golden Parity fixtures for 3rd-party engines")
    ap.add_argument("--out-dir", type=str, default="tests/golden_parity")
    args = ap.parse_args()
    manifest = generate_all(args.out_dir)
    total_kb = sum(
        os.path.getsize(os.path.join(args.out_dir, fn))
        for fn in os.listdir(args.out_dir)
        if fn.endswith((".safetensors", ".json"))
    ) / 1024.0
    print(f"Generated {len(manifest)} Golden Parity fixtures in {args.out_dir} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
