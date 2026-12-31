#!/usr/bin/env python3
"""Standalone Golden Parity Verifier for Third-Party LastKV Inference Engines (R08).

Zero dependency on vLLM or internal LastKV CUDA kernels — requires only PyTorch + safetensors.
Third-party engine teams (Basalt, WayraLLM, Haro Engine, Strata, b-line, Tensorfold, llama.cpp, MLX)
can run this directly to validate their reference or FFI bindings against `tests/golden_parity/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Tuple

import torch
from safetensors.torch import load_file


def _sdpa_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    g = q.size(1) // k.size(1)
    ke = k.repeat_interleave(g, dim=1).float()
    ve = v.repeat_interleave(g, dim=1).float()
    sc = torch.matmul(q.float(), ke.transpose(-2, -1)) * scale
    sc = sc.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(sc, dim=-1)
    fin = torch.isfinite(lse)
    sl = torch.where(fin, lse, torch.zeros_like(lse))
    p = torch.where(fin.unsqueeze(-1), torch.exp(sc - sl.unsqueeze(-1)), torch.zeros_like(sc))
    return torch.matmul(p, ve), lse


def _lse_merge(o1: torch.Tensor, l1: torch.Tensor, o2: torch.Tensor, l2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    m = torch.maximum(l1, l2)
    sm = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w1 = torch.where(torch.isfinite(l1), torch.exp(l1 - sm), torch.zeros_like(l1))
    w2 = torch.where(torch.isfinite(l2), torch.exp(l2 - sm), torch.zeros_like(l2))
    d = (w1 + w2).clamp_min(1e-30)
    out = (w1 / d).unsqueeze(-1) * o1 + (w2 / d).unsqueeze(-1) * o2
    lse = torch.where((w1 + w2) > 0, sm + torch.log(d), torch.full_like(sm, float("-inf")))
    return out, lse


def _masks(S: int, C: int, sink: int, pinned=()):
    qi = torch.arange(S).unsqueeze(1)
    kj = torch.arange(S).unsqueeze(0)
    causal = kj <= qi
    own = causal & ((qi - kj < C) | (kj < sink))
    for s, e in pinned:
        own = own | (causal & (kj >= s) & (kj < e))
    return own, causal & (~own)


def verify_all(fixture_dir: str, tol: float = 1e-4) -> Dict[str, float]:
    with open(os.path.join(fixture_dir, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    errors: Dict[str, float] = {}

    # Case 1
    m1 = manifest["case1_sliding_1c_basic"]
    t1 = load_file(os.path.join(fixture_dir, m1["file"]))
    own_m, don_m = _masks(m1["S"], m1["C"], m1["sink"])
    sc = m1["D"] ** -0.5
    oo, lo = _sdpa_lse(t1["q"], t1["k_own"], t1["v_own"], own_m, sc)
    od, ld = _sdpa_lse(t1["q"], t1["k_don"], t1["v_don"], don_m, sc)
    ot, _ = _lse_merge(oo, lo, od, ld)
    errors["case1_sliding_1c_basic"] = float((ot - t1["o_tot"]).abs().max().item())

    # Case 2: verify PartialRoPE adapter formula independently (zero LastKV imports!)
    m2 = manifest["case2_partial_rope_adapter"]
    t2 = load_file(os.path.join(fixture_dir, m2["file"]))
    q = t2["q"]
    B, Hq, S, D = q.shape
    Hkv = m2["Hkv"]
    G = Hq // Hkv
    rot_d = m2["rotary_dim"]
    half_r = rot_d // 2
    nope_d = D - rot_d
    a = t2["adapter.mk_rope_a"].repeat_interleave(G, dim=0).view(1, Hq, 1, half_r)
    b = t2["adapter.mk_rope_b"].repeat_interleave(G, dim=0).view(1, Hq, 1, half_r)
    q0, q1, qn = q[..., :half_r], q[..., half_r:rot_d], q[..., rot_d:]
    r0 = a * q0 + b * q1
    r1 = -b * q0 + a * q1
    qn_h = qn.view(B, Hkv, G, S, nope_d).permute(1, 0, 2, 3, 4).reshape(Hkv, B * G * S, nope_d)
    qp_n = torch.bmm(qn_h, t2["adapter.mk_nope"].transpose(-1, -2)).view(Hkv, B, G, S, nope_d).permute(1, 0, 2, 3, 4).reshape(B, Hq, S, nope_d)
    qn_u = (qn * torch.rsqrt(qn.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).permute(1, 0, 2, 3).reshape(Hq, B * S, nope_d)
    dq = torch.bmm(torch.nn.functional.silu(torch.bmm(qn_u, t2["adapter.dynq_w1"])) * torch.bmm(qn_u, t2["adapter.dynq_w3"]), t2["adapter.dynq_w2"])
    dq = dq.view(Hq, B, S, nope_d).permute(1, 0, 2, 3)
    qp_n = qp_n + torch.tanh(dq) * torch.sqrt(qp_n.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    q_past_chk = torch.cat([r0, r1, qp_n], dim=-1)
    oo2, lo2 = _sdpa_lse(q, t2["k_own"], t2["v_own"], own_m, D ** -0.5)
    od2, ld2 = _sdpa_lse(q_past_chk, t2["k_don"], t2["v_don"], don_m, D ** -0.5)
    od_h = od2.view(B, Hkv, G, S, D).permute(1, 0, 2, 3, 4).reshape(Hkv, B * G * S, D)
    od_lin = torch.bmm(od_h, t2["adapter.mv"]).view(Hkv, B, G, S, D).permute(1, 0, 2, 3, 4).reshape(B, Hq, S, D)
    on_u = (od2 * torch.rsqrt(od2.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).permute(1, 0, 2, 3).reshape(Hq, B * S, D)
    do = torch.bmm(torch.nn.functional.silu(torch.bmm(on_u, t2["adapter.dyno_w1"])) * torch.bmm(qn_u, t2["adapter.dyno_wq"]), t2["adapter.dyno_w2"])
    do = do.view(Hq, B, S, D).permute(1, 0, 2, 3)
    od_proj = od_lin + torch.tanh(do) * torch.sqrt(od_lin.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ot2, _ = _lse_merge(oo2, lo2, od_proj, ld2)
    og2 = ot2 * torch.sigmoid(t2["gate"])
    errors["case2_partial_rope_adapter"] = max(
        float((q_past_chk - t2["q_past"]).abs().max().item()),
        float((og2 - t2["o_gated"]).abs().max().item()),
    )

    # Case 3: Cross-head dual donor (Qwen4 xhdual)
    m3 = manifest["case3_xhdual_qwen4_1kv"]
    t3 = load_file(os.path.join(fixture_dir, m3["file"]))
    ke_own = t3["k_own"].repeat_interleave(G, dim=1)
    ve_own = t3["v_own"].repeat_interleave(G, dim=1)
    s_o = torch.matmul(t3["q"], ke_own.transpose(-2, -1)) * (D ** -0.5)
    s_d = (
        torch.matmul(t3["q_hi0"], t3["k_don"][:, 0:1].expand(-1, Hq, -1, -1).transpose(-2, -1))
        + torch.matmul(t3["q_hi1"], t3["k_don"][:, 1:2].expand(-1, Hq, -1, -1).transpose(-2, -1))
    ) * (D ** -0.5)
    sc3 = torch.where(own_m.unsqueeze(0).unsqueeze(0), s_o, s_d).masked_fill(~(own_m | don_m).unsqueeze(0).unsqueeze(0), float("-inf"))
    pr3 = torch.softmax(sc3, dim=-1)
    oo3 = torch.matmul(pr3 * own_m.unsqueeze(0).unsqueeze(0).float(), ve_own)
    oh0 = torch.matmul(pr3 * don_m.unsqueeze(0).unsqueeze(0).float(), t3["v_don"][:, 0:1].expand(-1, Hq, -1, -1))
    oh1 = torch.matmul(pr3 * don_m.unsqueeze(0).unsqueeze(0).float(), t3["v_don"][:, 1:2].expand(-1, Hq, -1, -1))
    ocat = torch.cat([oh0, oh1], dim=-1).view(B, 2, G, S, 2 * D)
    od3 = torch.stack([torch.matmul(ocat[:, oh], t3["mv_hi"][:, oh * D : (oh + 1) * D]) for oh in (0, 1)], dim=1).reshape(B, Hq, S, D)
    og3 = (oo3 + od3) * torch.sigmoid(t3["gate"])
    errors["case3_xhdual_qwen4_1kv"] = float((og3 - t3["o_gated"]).abs().max().item())

    # Case 4: Pinned tool spans (zero double-counting)
    m4 = manifest["case4_pinned_tool_spans"]
    t4 = load_file(os.path.join(fixture_dir, m4["file"]))
    own_m4, don_m4 = _masks(m4["S"], m4["C"], m4["sink"], pinned=m4["pinned_spans"])
    oo4, lo4 = _sdpa_lse(t4["q"], t4["k_own"], t4["v_own"], own_m4, D ** -0.5)
    od4, ld4 = _sdpa_lse(t4["q_past"], t4["k_don"], t4["v_don"], don_m4, D ** -0.5)
    ot4, _ = _lse_merge(oo4, lo4, t4["o_don_proj"], ld4)
    errors["case4_pinned_tool_spans"] = max(
        float((od4 - t4["o_don_raw"]).abs().max().item()),
        float((ot4 - t4["o_tot"]).abs().max().item()),
    )

    # Case 5: Unaligned APC prefill + 4 incremental decode steps (ring window C-1 + sink)
    m5 = manifest["case5_unaligned_apc_decode"]
    t5 = load_file(os.path.join(fixture_dir, m5["file"]))
    C5, sink5, pre_len, S5 = m5["C"], m5["sink"], m5["prefill_len"], m5["S"]
    # Simulate incremental decode for positions pos in [pre_len .. S5-1] using bounded consumer cache!
    # Consumer retains: sink [0:sink5] + last C-1 own tokens [pos-(C-1) : pos] + current token [pos]
    # Donor retains: [sink5 : pos - C + 1]
    dec_outs = []
    for pos in range(pre_len, S5):
        own_idx = list(range(0, sink5)) + list(range(max(sink5, pos - C5 + 1), pos + 1))
        don_idx = list(range(sink5, max(sink5, pos - C5 + 1)))
        k_o = t5["k_own"][:, :, own_idx]
        v_o = t5["v_own"][:, :, own_idx]
        m_o = torch.ones((1, len(own_idx)), dtype=torch.bool)
        oo_s, lo_s = _sdpa_lse(t5["q"][:, :, pos : pos + 1], k_o, v_o, m_o, D ** -0.5)
        k_d = t5["k_don"][:, :, don_idx]
        v_d = t5["v_don"][:, :, don_idx]
        m_d = torch.ones((1, len(don_idx)), dtype=torch.bool)
        od_s, ld_s = _sdpa_lse(t5["q_past"][:, :, pos : pos + 1], k_d, v_d, m_d, D ** -0.5)
        # Re-use golden adapter projection on single step by checking against o_tot_full via same adapter weights from case 2
        od_h_s = od_s.view(B, Hkv, G, 1, D).permute(1, 0, 2, 3, 4).reshape(Hkv, B * G, D)
        od_lin_s = torch.bmm(od_h_s, t2["adapter.mv"]).view(Hkv, B, G, 1, D).permute(1, 0, 2, 3, 4).reshape(B, Hq, 1, D)
        on_u_s = (od_s * torch.rsqrt(od_s.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).permute(1, 0, 2, 3).reshape(Hq, B, D)
        qn_s = t5["q"][:, :, pos : pos + 1, rot_d:]
        qn_u_s = (qn_s * torch.rsqrt(qn_s.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).permute(1, 0, 2, 3).reshape(Hq, B, nope_d)
        do_s = torch.bmm(torch.nn.functional.silu(torch.bmm(on_u_s, t2["adapter.dyno_w1"])) * torch.bmm(qn_u_s, t2["adapter.dyno_wq"]), t2["adapter.dyno_w2"]).view(Hq, B, 1, D).permute(1, 0, 2, 3)
        od_p_s = od_lin_s + torch.tanh(do_s) * torch.sqrt(od_lin_s.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ot_s, _ = _lse_merge(oo_s, lo_s, od_p_s, ld_s)
        dec_outs.append(ot_s)
    dec_cat = torch.cat(dec_outs, dim=2)
    errors["case5_unaligned_apc_decode"] = float((dec_cat - t5["o_tot_decode_tail"]).abs().max().item())

    all_ok = True
    for name, err in errors.items():
        status = "PASS" if err <= tol else "FAIL"
        if err > tol:
            all_ok = False
        print(f"[{status}] {name:30s} max_abs_err={err:.3e} (tol={tol:.1e})")
    if not all_ok:
        sys.exit(1)
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify LastKV Golden Parity fixtures")
    ap.add_argument("--fixture-dir", type=str, default="tests/golden_parity")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()
    verify_all(args.fixture_dir, tol=args.tol)


if __name__ == "__main__":
    main()
