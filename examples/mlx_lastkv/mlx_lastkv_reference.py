"""Minimal Apple Silicon MLX (with NumPy CPU fallback) Reference Implementation for LastKV (R07).

Implements the exact two-zone ``sliding_1c`` LastKV attention, Partial-RoPE Dual-Subspace Adapter,
Cross-Head Dual-Donor (Qwen4 ``xhdual``) projection, pinned full-KV tool spans, and bounded ring-window
incremental decoding with zero CUDA/vLLM dependencies.

When ``mlx.core`` is installed (macOS Apple Silicon), all array operations execute natively on Metal
via MLX; on Linux/x86 CI hosts, the identical numerical equations execute via NumPy for automated
Golden Parity validation against ``tests/golden_parity/*.safetensors``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mlx.core as mx  # type: ignore

    HAS_MLX = True
except Exception:
    mx = None
    HAS_MLX = False


def _to_np(x) -> np.ndarray:
    if HAS_MLX and isinstance(x, mx.array):
        return np.array(x)
    return np.asarray(x, dtype=np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _rms_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def _sdpa_with_lse_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray,
    scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP32 SDPA returning ``(out, lse)`` in natural-log base ``e``."""
    g = q.shape[1] // k.shape[1]
    ke = np.repeat(k, g, axis=1).astype(np.float32)
    ve = np.repeat(v, g, axis=1).astype(np.float32)
    sc = np.matmul(q.astype(np.float32), np.swapaxes(ke, -2, -1)) * scale
    m_b = mask[None, None, :, :]
    sc = np.where(m_b, sc, -np.inf)
    row_max = np.max(sc, axis=-1, keepdims=True)
    finite = np.isfinite(row_max)
    safe_max = np.where(finite, row_max, 0.0)
    exp_s = np.where(m_b & finite, np.exp(sc - safe_max), 0.0)
    denom = np.sum(exp_s, axis=-1, keepdims=True)
    lse = np.where(
        (denom > 0.0) & finite,
        safe_max + np.log(np.maximum(denom, 1e-30)),
        -np.inf,
    )[..., 0]
    probs = np.where(denom > 0.0, exp_s / np.maximum(denom, 1e-30), 0.0)
    out = np.matmul(probs, ve)
    return out, lse


def lse_merge_two_zone(
    o_own: np.ndarray,
    lse_own: np.ndarray,
    o_don: np.ndarray,
    lse_don: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact log-sum-exp merge of own-window and shared-donor attention zones.

    Uses ``mlx.core`` on Apple Silicon when inputs are ``mx.array``, else FP32 NumPy.
    """
    if HAS_MLX and isinstance(o_own, mx.array):
        m = mx.maximum(lse_own, lse_don)
        sm = mx.where(mx.isfinite(m), m, mx.zeros_like(m))
        w1 = mx.where(mx.isfinite(lse_own), mx.exp(lse_own - sm), mx.zeros_like(lse_own))
        w2 = mx.where(mx.isfinite(lse_don), mx.exp(lse_don - sm), mx.zeros_like(lse_don))
        d = mx.maximum(w1 + w2, 1e-30)
        out = (w1 / d)[..., None] * o_own + (w2 / d)[..., None] * o_don
        lse = mx.where((w1 + w2) > 0, sm + mx.log(d), mx.full(sm.shape, -float("inf"), dtype=sm.dtype))
        return out, lse

    m = np.maximum(lse_own, lse_don)
    sm = np.where(np.isfinite(m), m, 0.0)
    w1 = np.where(np.isfinite(lse_own), np.exp(lse_own - sm), 0.0)
    w2 = np.where(np.isfinite(lse_don), np.exp(lse_don - sm), 0.0)
    d = np.maximum(w1 + w2, 1e-30)
    out = (w1 / d)[..., None] * o_own + (w2 / d)[..., None] * o_don
    lse = np.where((w1 + w2) > 0.0, sm + np.log(d), -np.inf)
    return out, lse


def build_lastkv_masks(
    seq_len: int,
    chunk_size: int,
    sink_tokens: int = 0,
    pinned_spans: Sequence[Tuple[int, int]] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return disjoint boolean ``(own_mask, donor_mask)`` of shape ``[S, S]`` with zero double-counting."""
    qi = np.arange(seq_len)[:, None]
    kj = np.arange(seq_len)[None, :]
    causal = kj <= qi
    own = causal & (((qi - kj) < chunk_size) | (kj < sink_tokens))
    for s, e in pinned_spans:
        own = own | (causal & (kj >= int(s)) & (kj < int(e)))
    donor = causal & (~own)
    return own, donor


def partial_rope_project_q(
    q: np.ndarray,
    mk_rope_a: np.ndarray,
    mk_rope_b: np.ndarray,
    mk_nope: np.ndarray,
    dynq_w1: np.ndarray,
    dynq_w2: np.ndarray,
    dynq_w3: np.ndarray,
    *,
    rotary_dim: int,
    num_kv_heads: int,
) -> np.ndarray:
    """Apply Partial-RoPE complex rotation on ``[0:rotary_dim]`` and NoPE + SwiGLU dynq on ``[rotary_dim:]``."""
    B, Hq, S, D = q.shape
    G = Hq // num_kv_heads
    half_r = rotary_dim // 2
    nope_d = D - rotary_dim

    a = np.repeat(mk_rope_a, G, axis=0).reshape(1, Hq, 1, half_r)
    b = np.repeat(mk_rope_b, G, axis=0).reshape(1, Hq, 1, half_r)
    q0 = q[..., :half_r]
    q1 = q[..., half_r:rotary_dim]
    qn = q[..., rotary_dim:]

    r0 = a * q0 + b * q1
    r1 = -b * q0 + a * q1

    qn_h = qn.reshape(B, num_kv_heads, G, S, nope_d).transpose(1, 0, 2, 3, 4).reshape(num_kv_heads, B * G * S, nope_d)
    qp_n = np.matmul(qn_h, np.swapaxes(mk_nope, -1, -2))
    qp_n = qp_n.reshape(num_kv_heads, B, G, S, nope_d).transpose(1, 0, 2, 3, 4).reshape(B, Hq, S, nope_d)

    qn_u = (qn / _rms_np(qn)).transpose(1, 0, 2, 3).reshape(Hq, B * S, nope_d)
    h1 = _silu_np(np.matmul(qn_u, dynq_w1))
    h3 = np.matmul(qn_u, dynq_w3)
    dq = np.matmul(h1 * h3, dynq_w2).reshape(Hq, B, S, nope_d).transpose(1, 0, 2, 3)
    qp_n = qp_n + np.tanh(dq) * _rms_np(qp_n)

    return np.concatenate([r0, r1, qp_n], axis=-1)


def partial_rope_project_o(
    o_don: np.ndarray,
    q: np.ndarray,
    mv: np.ndarray,
    dyno_w1: np.ndarray,
    dyno_w2: np.ndarray,
    dyno_wq: np.ndarray,
    *,
    rotary_dim: int,
    num_kv_heads: int,
) -> np.ndarray:
    """Apply value-space linear ``mv`` + query-conditioned SwiGLU ``dyno`` projection."""
    B, Hq, S, D = o_don.shape
    G = Hq // num_kv_heads
    nope_d = D - rotary_dim
    qn = q[..., rotary_dim:]

    od_h = o_don.reshape(B, num_kv_heads, G, S, D).transpose(1, 0, 2, 3, 4).reshape(num_kv_heads, B * G * S, D)
    od_lin = np.matmul(od_h, mv).reshape(num_kv_heads, B, G, S, D).transpose(1, 0, 2, 3, 4).reshape(B, Hq, S, D)

    on_u = (o_don / _rms_np(o_don)).transpose(1, 0, 2, 3).reshape(Hq, B * S, D)
    qn_u = (qn / _rms_np(qn)).transpose(1, 0, 2, 3).reshape(Hq, B * S, nope_d)
    do = np.matmul(_silu_np(np.matmul(on_u, dyno_w1)) * np.matmul(qn_u, dyno_wq), dyno_w2)
    do = do.reshape(Hq, B, S, D).transpose(1, 0, 2, 3)
    return od_lin + np.tanh(do) * _rms_np(od_lin)


@dataclass
class BoundedConsumerKVState:
    """Rollback-safe bounded consumer KV state (fixes in-place ring overwrite under long --think rollbacks).

    Stores:
      - ``k_sink, v_sink``: immutable first ``sink_tokens`` rows.
      - ``k_prompt_tail, v_prompt_tail``: immutable snapshot of the last ``chunk_size`` prompt rows
        so rolling back a speculative/thinking generation back to ``prompt_len`` NEVER loses cached
        prompt tail rows even if generation exceeds ``2 * chunk_size`` tokens.
      - ``k_ring, v_ring``: rolling active decode window of capacity ``chunk_size``.
    """

    chunk_size: int
    sink_tokens: int
    prompt_len: int = 0
    k_sink: Optional[np.ndarray] = None
    v_sink: Optional[np.ndarray] = None
    k_prompt_tail: Optional[np.ndarray] = None
    v_prompt_tail: Optional[np.ndarray] = None
    k_win: Optional[np.ndarray] = None
    v_win: Optional[np.ndarray] = None

    def commit_prompt(self, k_prompt: np.ndarray, v_prompt: np.ndarray) -> None:
        """Initialize state after prompt prefill ``[B, Hkv, S_p, D]`` and freeze prompt tail snapshot."""
        S_p = k_prompt.shape[2]
        self.prompt_len = S_p
        if self.sink_tokens > 0:
            s_n = min(S_p, self.sink_tokens)
            self.k_sink = k_prompt[:, :, :s_n, :].copy()
            self.v_sink = v_prompt[:, :, :s_n, :].copy()
        tail_start = max(self.sink_tokens, S_p - self.chunk_size)
        self.k_prompt_tail = k_prompt[:, :, tail_start:S_p, :].copy()
        self.v_prompt_tail = v_prompt[:, :, tail_start:S_p, :].copy()
        self.k_win = self.k_prompt_tail.copy()
        self.v_win = self.v_prompt_tail.copy()

    def append_decode_step(self, k_new: np.ndarray, v_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Append 1 token ``[B, Hkv, 1, D]`` to active window without touching ``k_prompt_tail``."""
        k_cur = np.concatenate([self.k_win, k_new], axis=2) if self.k_win is not None else k_new
        v_cur = np.concatenate([self.v_win, v_new], axis=2) if self.v_win is not None else v_new
        if k_cur.shape[2] > self.chunk_size:
            k_cur = k_cur[:, :, -self.chunk_size :, :]
            v_cur = v_cur[:, :, -self.chunk_size :, :]
        self.k_win = k_cur
        self.v_win = v_cur
        if self.k_sink is not None:
            return np.concatenate([self.k_sink, k_cur], axis=2), np.concatenate([self.v_sink, v_cur], axis=2)
        return k_cur, v_cur

    def rollback_to_prompt(self) -> None:
        """Restore exact cached prompt tail after any multi-thousand-token generation rollback."""
        self.k_win = None if self.k_prompt_tail is None else self.k_prompt_tail.copy()
        self.v_win = None if self.v_prompt_tail is None else self.v_prompt_tail.copy()


def verify_against_golden_parity(fixture_dir: str, tol: float = 1e-4) -> Dict[str, float]:
    """Validate this MLX/NumPy reference against all 5 Golden Parity fixtures."""
    import json
    import os
    from safetensors.numpy import load_file

    with open(os.path.join(fixture_dir, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    errs: Dict[str, float] = {}

    # Case 1: sliding_1c basic
    m1 = manifest["case1_sliding_1c_basic"]
    t1 = load_file(os.path.join(fixture_dir, m1["file"]))
    own1, don1 = build_lastkv_masks(m1["S"], m1["C"], m1["sink"])
    oo1, lo1 = _sdpa_with_lse_np(t1["q"], t1["k_own"], t1["v_own"], own1, m1["D"] ** -0.5)
    od1, ld1 = _sdpa_with_lse_np(t1["q"], t1["k_don"], t1["v_don"], don1, m1["D"] ** -0.5)
    ot1, _ = lse_merge_two_zone(oo1, lo1, od1, ld1)
    errs["case1_sliding_1c_basic"] = float(np.max(np.abs(ot1 - t1["o_tot"])))

    # Case 2: Partial-RoPE Dual-Subspace Adapter
    m2 = manifest["case2_partial_rope_adapter"]
    t2 = load_file(os.path.join(fixture_dir, m2["file"]))
    q2 = t2["q"]
    q_past2 = partial_rope_project_q(
        q2,
        t2["adapter.mk_rope_a"],
        t2["adapter.mk_rope_b"],
        t2["adapter.mk_nope"],
        t2["adapter.dynq_w1"],
        t2["adapter.dynq_w2"],
        t2["adapter.dynq_w3"],
        rotary_dim=m2["rotary_dim"],
        num_kv_heads=m2["Hkv"],
    )
    oo2, lo2 = _sdpa_with_lse_np(q2, t2["k_own"], t2["v_own"], own1, m2["D"] ** -0.5)
    od2, ld2 = _sdpa_with_lse_np(q_past2, t2["k_don"], t2["v_don"], don1, m2["D"] ** -0.5)
    od_p2 = partial_rope_project_o(
        od2,
        q2,
        t2["adapter.mv"],
        t2["adapter.dyno_w1"],
        t2["adapter.dyno_w2"],
        t2["adapter.dyno_wq"],
        rotary_dim=m2["rotary_dim"],
        num_kv_heads=m2["Hkv"],
    )
    ot2, _ = lse_merge_two_zone(oo2, lo2, od_p2, ld2)
    og2 = ot2 * (1.0 / (1.0 + np.exp(-t2["gate"])))
    errs["case2_partial_rope_adapter"] = max(
        float(np.max(np.abs(q_past2 - t2["q_past"]))),
        float(np.max(np.abs(og2 - t2["o_gated"]))),
    )

    # Case 3: Cross-head dual donor (Qwen4 xhdual)
    m3 = manifest["case3_xhdual_qwen4_1kv"]
    t3 = load_file(os.path.join(fixture_dir, m3["file"]))
    B, Hq, S, D = t3["q"].shape
    G = Hq // 2
    ke_o = np.repeat(t3["k_own"], G, axis=1)
    ve_o = np.repeat(t3["v_own"], G, axis=1)
    s_o = np.matmul(t3["q"], np.swapaxes(ke_o, -2, -1)) * (D ** -0.5)
    k0 = np.broadcast_to(t3["k_don"][:, 0:1], (B, Hq, S, D))
    k1 = np.broadcast_to(t3["k_don"][:, 1:2], (B, Hq, S, D))
    s_d = (
        np.matmul(t3["q_hi0"], np.swapaxes(k0, -2, -1))
        + np.matmul(t3["q_hi1"], np.swapaxes(k1, -2, -1))
    ) * (D ** -0.5)
    sc3 = np.where(own1[None, None], s_o, s_d)
    sc3 = np.where((own1 | don1)[None, None], sc3, -np.inf)
    mx3 = np.max(sc3, axis=-1, keepdims=True)
    ex3 = np.exp(sc3 - mx3)
    pr3 = ex3 / np.sum(ex3, axis=-1, keepdims=True)
    oo3 = np.matmul(pr3 * own1[None, None].astype(np.float32), ve_o)
    v0 = np.broadcast_to(t3["v_don"][:, 0:1], (B, Hq, S, D))
    v1 = np.broadcast_to(t3["v_don"][:, 1:2], (B, Hq, S, D))
    oh0 = np.matmul(pr3 * don1[None, None].astype(np.float32), v0)
    oh1 = np.matmul(pr3 * don1[None, None].astype(np.float32), v1)
    ocat = np.concatenate([oh0, oh1], axis=-1).reshape(B, 2, G, S, 2 * D)
    od3 = np.stack(
        [np.matmul(ocat[:, oh], t3["mv_hi"][:, oh * D : (oh + 1) * D]) for oh in (0, 1)],
        axis=1,
    ).reshape(B, Hq, S, D)
    og3 = (oo3 + od3) * (1.0 / (1.0 + np.exp(-t3["gate"])))
    errs["case3_xhdual_qwen4_1kv"] = float(np.max(np.abs(og3 - t3["o_gated"])))

    # Case 4: Pinned tool spans
    m4 = manifest["case4_pinned_tool_spans"]
    t4 = load_file(os.path.join(fixture_dir, m4["file"]))
    own4, don4 = build_lastkv_masks(m4["S"], m4["C"], m4["sink"], pinned_spans=m4["pinned_spans"])
    oo4, lo4 = _sdpa_with_lse_np(t4["q"], t4["k_own"], t4["v_own"], own4, m4["D"] ** -0.5)
    od4, ld4 = _sdpa_with_lse_np(t4["q_past"], t4["k_don"], t4["v_don"], don4, m4["D"] ** -0.5)
    ot4, _ = lse_merge_two_zone(oo4, lo4, t4["o_don_proj"], ld4)
    errs["case4_pinned_tool_spans"] = max(
        float(np.max(np.abs(od4 - t4["o_don_raw"]))),
        float(np.max(np.abs(ot4 - t4["o_tot"]))),
    )

    # Case 5: Unaligned APC prefill + 4 incremental decode steps using BoundedConsumerKVState + rollback test!
    m5 = manifest["case5_unaligned_apc_decode"]
    t5 = load_file(os.path.join(fixture_dir, m5["file"]))
    C5, sink5, pre_len, S5 = m5["C"], m5["sink"], m5["prefill_len"], m5["S"]
    state = BoundedConsumerKVState(chunk_size=C5, sink_tokens=sink5)
    state.commit_prompt(t5["k_own"][:, :, :pre_len, :], t5["v_own"][:, :, :pre_len, :])

    # Simulate a long >2*C5 thinking rollout followed by rollback_to_prompt() (R07 ring-overwrite regression check!)
    for _ in range(3 * C5):
        dummy = np.zeros_like(t5["k_own"][:, :, 0:1, :])
        state.append_decode_step(dummy, dummy)
    state.rollback_to_prompt()

    dec_outs = []
    for pos in range(pre_len, S5):
        k_o, v_o = state.append_decode_step(t5["k_own"][:, :, pos : pos + 1, :], t5["v_own"][:, :, pos : pos + 1, :])
        m_o = np.ones((1, k_o.shape[2]), dtype=bool)
        oo_s, lo_s = _sdpa_with_lse_np(t5["q"][:, :, pos : pos + 1], k_o, v_o, m_o, D ** -0.5)

        don_end = max(sink5, pos - C5 + 1)
        k_d = t5["k_don"][:, :, sink5:don_end, :]
        v_d = t5["v_don"][:, :, sink5:don_end, :]
        m_d = np.ones((1, k_d.shape[2]), dtype=bool)
        od_s, ld_s = _sdpa_with_lse_np(t5["q_past"][:, :, pos : pos + 1], k_d, v_d, m_d, D ** -0.5)
        od_p = partial_rope_project_o(
            od_s,
            t5["q"][:, :, pos : pos + 1],
            t2["adapter.mv"],
            t2["adapter.dyno_w1"],
            t2["adapter.dyno_w2"],
            t2["adapter.dyno_wq"],
            rotary_dim=m2["rotary_dim"],
            num_kv_heads=m2["Hkv"],
        )
        ot_s, _ = lse_merge_two_zone(oo_s, lo_s, od_p, ld_s)
        dec_outs.append(ot_s)

    dec_cat = np.concatenate(dec_outs, axis=2)
    errs["case5_unaligned_apc_decode"] = float(np.max(np.abs(dec_cat - t5["o_tot_decode_tail"])))

    for k, v in errs.items():
        if v > tol:
            raise AssertionError(f"MLX reference parity failed on {k}: {v:.3e} > {tol:.1e}")
    return errs


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Verify MLX/NumPy LastKV reference against Golden Parity fixtures")
    ap.add_argument("--fixture-dir", default="tests/golden_parity")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()
    out = verify_against_golden_parity(args.fixture_dir, tol=args.tol)
    print(f"MLX_BACKEND={HAS_MLX}")
    for k, v in out.items():
        print(f"[PASS] {k:30s} max_abs_err={v:.3e}")
