"""Minimal Apple Silicon MLX (with NumPy CPU fallback) Reference Implementation for LastKV (R07).

Implements the exact two-zone ``sliding_1c`` LastKV attention, Partial-RoPE Dual-Subspace Adapter,
Cross-Head Dual-Donor (Qwen4 ``xhdual``) projection, pinned full-KV tool spans, and bounded ring-window
incremental decoding with zero CUDA/vLLM dependencies.

The attention and adapter functions follow the type of their inputs: ``mx.array`` inputs run on MLX (Metal by default
on macOS Apple Silicon), ``np.ndarray`` inputs run on NumPy. Both backends share the same equations and
are validated against ``tests/golden_parity/*.safetensors``; Linux/x86 CI hosts use NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import mlx.core as mx  # type: ignore

    HAS_MLX = True
except Exception:
    mx = None
    HAS_MLX = False


Array = Any  # ``np.ndarray`` or ``mx.array``


def _xp(x: Array):
    """Return the array module (``mlx.core`` or ``numpy``) that owns ``x``."""
    return mx if HAS_MLX and isinstance(x, mx.array) else np


def _to_np(x: Array) -> np.ndarray:
    return np.array(x) if _xp(x) is not np else np.asarray(x)


def _snapshot(x: Array) -> Array:
    """Copy ``x`` so that it neither aliases nor keeps alive the (longer) array it was sliced from."""
    if _xp(x) is np:
        return x.copy()
    y = mx.contiguous(x)
    mx.eval(y)
    return y


def _silu(x: Array) -> Array:
    return x / (1.0 + _xp(x).exp(-x))


def _rms(x: Array, eps: float = 1e-6) -> Array:
    xp = _xp(x)
    return xp.sqrt(xp.mean(x * x, axis=-1, keepdims=True) + eps)


def _sdpa_with_lse(
    q: Array,
    k: Array,
    v: Array,
    mask: Array,
    scale: float,
) -> Tuple[Array, Array]:
    """Exact FP32 SDPA returning ``(out, lse)`` in natural-log base ``e``."""
    xp = _xp(q)
    g = q.shape[1] // k.shape[1]
    ke = xp.repeat(k, g, axis=1).astype(xp.float32)
    ve = xp.repeat(v, g, axis=1).astype(xp.float32)
    sc = xp.matmul(q.astype(xp.float32), xp.swapaxes(ke, -2, -1)) * scale
    m_b = mask[None, None, :, :]
    sc = xp.where(m_b, sc, -float("inf"))
    row_max = xp.max(sc, axis=-1, keepdims=True)
    finite = xp.isfinite(row_max)
    safe_max = xp.where(finite, row_max, 0.0)
    exp_s = xp.where(m_b & finite, xp.exp(sc - safe_max), 0.0)
    denom = xp.sum(exp_s, axis=-1, keepdims=True)
    lse = xp.where(
        (denom > 0.0) & finite,
        safe_max + xp.log(xp.maximum(denom, 1e-30)),
        -float("inf"),
    )[..., 0]
    probs = xp.where(denom > 0.0, exp_s / xp.maximum(denom, 1e-30), 0.0)
    out = xp.matmul(probs, ve)
    return out, lse


def lse_merge_two_zone(
    o_own: Array,
    lse_own: Array,
    o_don: Array,
    lse_don: Array,
) -> Tuple[Array, Array]:
    """Exact log-sum-exp merge of own-window and shared-donor attention zones."""
    xp = _xp(o_own)
    m = xp.maximum(lse_own, lse_don)
    sm = xp.where(xp.isfinite(m), m, 0.0)
    w1 = xp.where(xp.isfinite(lse_own), xp.exp(lse_own - sm), 0.0)
    w2 = xp.where(xp.isfinite(lse_don), xp.exp(lse_don - sm), 0.0)
    d = xp.maximum(w1 + w2, 1e-30)
    out = (w1 / d)[..., None] * o_own + (w2 / d)[..., None] * o_don
    lse = xp.where((w1 + w2) > 0.0, sm + xp.log(d), -float("inf"))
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
    q: Array,
    mk_rope_a: Array,
    mk_rope_b: Array,
    mk_nope: Array,
    dynq_w1: Array,
    dynq_w2: Array,
    dynq_w3: Array,
    *,
    rotary_dim: int,
    num_kv_heads: int,
) -> Array:
    """Apply Partial-RoPE complex rotation on ``[0:rotary_dim]`` and NoPE + SwiGLU dynq on ``[rotary_dim:]``."""
    xp = _xp(q)
    B, Hq, S, D = q.shape
    G = Hq // num_kv_heads
    half_r = rotary_dim // 2
    nope_d = D - rotary_dim

    a = xp.repeat(mk_rope_a, G, axis=0).reshape(1, Hq, 1, half_r)
    b = xp.repeat(mk_rope_b, G, axis=0).reshape(1, Hq, 1, half_r)
    q0 = q[..., :half_r]
    q1 = q[..., half_r:rotary_dim]
    qn = q[..., rotary_dim:]

    r0 = a * q0 + b * q1
    r1 = -b * q0 + a * q1

    qn_h = qn.reshape(B, num_kv_heads, G, S, nope_d).transpose(1, 0, 2, 3, 4).reshape(num_kv_heads, B * G * S, nope_d)
    qp_n = xp.matmul(qn_h, xp.swapaxes(mk_nope, -1, -2))
    qp_n = qp_n.reshape(num_kv_heads, B, G, S, nope_d).transpose(1, 0, 2, 3, 4).reshape(B, Hq, S, nope_d)

    qn_u = (qn / _rms(qn)).transpose(1, 0, 2, 3).reshape(Hq, B * S, nope_d)
    h1 = _silu(xp.matmul(qn_u, dynq_w1))
    h3 = xp.matmul(qn_u, dynq_w3)
    dq = xp.matmul(h1 * h3, dynq_w2).reshape(Hq, B, S, nope_d).transpose(1, 0, 2, 3)
    qp_n = qp_n + xp.tanh(dq) * _rms(qp_n)

    return xp.concatenate([r0, r1, qp_n], axis=-1)


def partial_rope_project_o(
    o_don: Array,
    q: Array,
    mv: Array,
    dyno_w1: Array,
    dyno_w2: Array,
    dyno_wq: Array,
    *,
    rotary_dim: int,
    num_kv_heads: int,
) -> Array:
    """Apply value-space linear ``mv`` + query-conditioned SwiGLU ``dyno`` projection."""
    xp = _xp(o_don)
    B, Hq, S, D = o_don.shape
    G = Hq // num_kv_heads
    nope_d = D - rotary_dim
    qn = q[..., rotary_dim:]

    od_h = o_don.reshape(B, num_kv_heads, G, S, D).transpose(1, 0, 2, 3, 4).reshape(num_kv_heads, B * G * S, D)
    od_lin = xp.matmul(od_h, mv).reshape(num_kv_heads, B, G, S, D).transpose(1, 0, 2, 3, 4).reshape(B, Hq, S, D)

    on_u = (o_don / _rms(o_don)).transpose(1, 0, 2, 3).reshape(Hq, B * S, D)
    qn_u = (qn / _rms(qn)).transpose(1, 0, 2, 3).reshape(Hq, B * S, nope_d)
    do = xp.matmul(_silu(xp.matmul(on_u, dyno_w1)) * xp.matmul(qn_u, dyno_wq), dyno_w2)
    do = do.reshape(Hq, B, S, D).transpose(1, 0, 2, 3)
    return od_lin + xp.tanh(do) * _rms(od_lin)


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
    k_sink: Optional[Array] = None
    v_sink: Optional[Array] = None
    k_prompt_tail: Optional[Array] = None
    v_prompt_tail: Optional[Array] = None
    k_win: Optional[Array] = None
    v_win: Optional[Array] = None

    def commit_prompt(self, k_prompt: Array, v_prompt: Array) -> None:
        """Initialize state after prompt prefill ``[B, Hkv, S_p, D]`` and freeze prompt tail snapshot."""
        S_p = k_prompt.shape[2]
        self.prompt_len = S_p
        if self.sink_tokens > 0:
            s_n = min(S_p, self.sink_tokens)
            self.k_sink = _snapshot(k_prompt[:, :, :s_n, :])
            self.v_sink = _snapshot(v_prompt[:, :, :s_n, :])
        tail_start = max(self.sink_tokens, S_p - self.chunk_size)
        self.k_prompt_tail = _snapshot(k_prompt[:, :, tail_start:S_p, :])
        self.v_prompt_tail = _snapshot(v_prompt[:, :, tail_start:S_p, :])
        self.k_win = _snapshot(self.k_prompt_tail)
        self.v_win = _snapshot(self.v_prompt_tail)

    def append_decode_step(self, k_new: Array, v_new: Array) -> Tuple[Array, Array]:
        """Append 1 token ``[B, Hkv, 1, D]`` to active window without touching ``k_prompt_tail``."""
        xp = _xp(k_new)
        k_cur = xp.concatenate([self.k_win, k_new], axis=2) if self.k_win is not None else k_new
        v_cur = xp.concatenate([self.v_win, v_new], axis=2) if self.v_win is not None else v_new
        if k_cur.shape[2] > self.chunk_size:
            k_cur = k_cur[:, :, -self.chunk_size :, :]
            v_cur = v_cur[:, :, -self.chunk_size :, :]
        self.k_win = k_cur
        self.v_win = v_cur
        if self.k_sink is not None:
            return xp.concatenate([self.k_sink, k_cur], axis=2), xp.concatenate([self.v_sink, v_cur], axis=2)
        return k_cur, v_cur

    def rollback_to_prompt(self) -> None:
        """Restore exact cached prompt tail after any multi-thousand-token generation rollback."""
        self.k_win = None if self.k_prompt_tail is None else _snapshot(self.k_prompt_tail)
        self.v_win = None if self.v_prompt_tail is None else _snapshot(self.v_prompt_tail)


def verify_against_golden_parity(fixture_dir: str, tol: float = 1e-4, backend: str = "auto") -> Dict[str, float]:
    """Validate this reference against all 5 Golden Parity fixtures.

    ``backend`` is ``"mlx"``, ``"numpy"``, or ``"auto"`` (MLX when installed, else NumPy).
    """
    import json
    import os
    from safetensors.numpy import load_file as load_np

    if backend not in ("auto", "mlx", "numpy"):
        raise ValueError(f"Unknown backend: {backend!r}")
    if backend == "mlx" and not HAS_MLX:
        raise RuntimeError("backend='mlx' requires mlx.core (pip install mlx on Apple Silicon)")
    use_mlx = HAS_MLX if backend == "auto" else backend == "mlx"
    xp = mx if use_mlx else np

    def load_file(path: str) -> Dict[str, Array]:
        return {name: xp.array(x) for name, x in load_np(path).items()}

    def masks(*args, **kwargs) -> Tuple[Array, Array]:
        own, don = build_lastkv_masks(*args, **kwargs)
        return xp.array(own), xp.array(don)

    def max_err(got: Array, want: Array) -> float:
        if use_mlx and not isinstance(got, mx.array):
            raise TypeError("MLX backend requested but the result is not an mx.array")
        return float(np.max(np.abs(_to_np(got) - _to_np(want))))


    with open(os.path.join(fixture_dir, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    errs: Dict[str, float] = {}

    # Case 1: sliding_1c basic
    m1 = manifest["case1_sliding_1c_basic"]
    t1 = load_file(os.path.join(fixture_dir, m1["file"]))
    own1, don1 = masks(m1["S"], m1["C"], m1["sink"])
    oo1, lo1 = _sdpa_with_lse(t1["q"], t1["k_own"], t1["v_own"], own1, m1["D"] ** -0.5)
    od1, ld1 = _sdpa_with_lse(t1["q"], t1["k_don"], t1["v_don"], don1, m1["D"] ** -0.5)
    ot1, _ = lse_merge_two_zone(oo1, lo1, od1, ld1)
    errs["case1_sliding_1c_basic"] = max_err(ot1, t1["o_tot"])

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
    oo2, lo2 = _sdpa_with_lse(q2, t2["k_own"], t2["v_own"], own1, m2["D"] ** -0.5)
    od2, ld2 = _sdpa_with_lse(q_past2, t2["k_don"], t2["v_don"], don1, m2["D"] ** -0.5)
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
    og2 = ot2 * (1.0 / (1.0 + xp.exp(-t2["gate"])))
    errs["case2_partial_rope_adapter"] = max(
        max_err(q_past2, t2["q_past"]),
        max_err(og2, t2["o_gated"]),
    )

    # Case 3: Cross-head dual donor (Qwen4 xhdual)
    m3 = manifest["case3_xhdual_qwen4_1kv"]
    t3 = load_file(os.path.join(fixture_dir, m3["file"]))
    B, Hq, S, D = t3["q"].shape
    G = Hq // 2
    ke_o = xp.repeat(t3["k_own"], G, axis=1)
    ve_o = xp.repeat(t3["v_own"], G, axis=1)
    s_o = xp.matmul(t3["q"], xp.swapaxes(ke_o, -2, -1)) * (D ** -0.5)
    k0 = xp.broadcast_to(t3["k_don"][:, 0:1], (B, Hq, S, D))
    k1 = xp.broadcast_to(t3["k_don"][:, 1:2], (B, Hq, S, D))
    s_d = (
        xp.matmul(t3["q_hi0"], xp.swapaxes(k0, -2, -1))
        + xp.matmul(t3["q_hi1"], xp.swapaxes(k1, -2, -1))
    ) * (D ** -0.5)
    sc3 = xp.where(own1[None, None], s_o, s_d)
    sc3 = xp.where((own1 | don1)[None, None], sc3, -float("inf"))
    mx3 = xp.max(sc3, axis=-1, keepdims=True)
    ex3 = xp.exp(sc3 - mx3)
    pr3 = ex3 / xp.sum(ex3, axis=-1, keepdims=True)
    oo3 = xp.matmul(pr3 * own1[None, None].astype(xp.float32), ve_o)
    v0 = xp.broadcast_to(t3["v_don"][:, 0:1], (B, Hq, S, D))
    v1 = xp.broadcast_to(t3["v_don"][:, 1:2], (B, Hq, S, D))
    oh0 = xp.matmul(pr3 * don1[None, None].astype(xp.float32), v0)
    oh1 = xp.matmul(pr3 * don1[None, None].astype(xp.float32), v1)
    ocat = xp.concatenate([oh0, oh1], axis=-1).reshape(B, 2, G, S, 2 * D)
    od3 = xp.stack(
        [xp.matmul(ocat[:, oh], t3["mv_hi"][:, oh * D : (oh + 1) * D]) for oh in (0, 1)],
        axis=1,
    ).reshape(B, Hq, S, D)
    og3 = (oo3 + od3) * (1.0 / (1.0 + xp.exp(-t3["gate"])))
    errs["case3_xhdual_qwen4_1kv"] = max_err(og3, t3["o_gated"])

    # Case 4: Pinned tool spans
    m4 = manifest["case4_pinned_tool_spans"]
    t4 = load_file(os.path.join(fixture_dir, m4["file"]))
    own4, don4 = masks(m4["S"], m4["C"], m4["sink"], pinned_spans=m4["pinned_spans"])
    oo4, lo4 = _sdpa_with_lse(t4["q"], t4["k_own"], t4["v_own"], own4, m4["D"] ** -0.5)
    od4, ld4 = _sdpa_with_lse(t4["q_past"], t4["k_don"], t4["v_don"], don4, m4["D"] ** -0.5)
    ot4, _ = lse_merge_two_zone(oo4, lo4, t4["o_don_proj"], ld4)
    errs["case4_pinned_tool_spans"] = max(
        max_err(od4, t4["o_don_raw"]),
        max_err(ot4, t4["o_tot"]),
    )

    # Case 5: Unaligned APC prefill + 4 incremental decode steps using BoundedConsumerKVState + rollback test!
    m5 = manifest["case5_unaligned_apc_decode"]
    t5 = load_file(os.path.join(fixture_dir, m5["file"]))
    C5, sink5, pre_len, S5 = m5["C"], m5["sink"], m5["prefill_len"], m5["S"]
    state = BoundedConsumerKVState(chunk_size=C5, sink_tokens=sink5)
    state.commit_prompt(t5["k_own"][:, :, :pre_len, :], t5["v_own"][:, :, :pre_len, :])

    # Simulate a long >2*C5 thinking rollout followed by rollback_to_prompt() (R07 ring-overwrite regression check!)
    for _ in range(3 * C5):
        dummy = xp.zeros_like(t5["k_own"][:, :, 0:1, :])
        state.append_decode_step(dummy, dummy)
    state.rollback_to_prompt()

    dec_outs = []
    for pos in range(pre_len, S5):
        k_o, v_o = state.append_decode_step(t5["k_own"][:, :, pos : pos + 1, :], t5["v_own"][:, :, pos : pos + 1, :])
        m_o = xp.ones((1, k_o.shape[2]), dtype=xp.bool_)
        oo_s, lo_s = _sdpa_with_lse(t5["q"][:, :, pos : pos + 1], k_o, v_o, m_o, D ** -0.5)

        don_end = max(sink5, pos - C5 + 1)
        k_d = t5["k_don"][:, :, sink5:don_end, :]
        v_d = t5["v_don"][:, :, sink5:don_end, :]
        m_d = xp.ones((1, k_d.shape[2]), dtype=xp.bool_)
        od_s, ld_s = _sdpa_with_lse(t5["q_past"][:, :, pos : pos + 1], k_d, v_d, m_d, D ** -0.5)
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

    dec_cat = xp.concatenate(dec_outs, axis=2)
    errs["case5_unaligned_apc_decode"] = max_err(dec_cat, t5["o_tot_decode_tail"])

    for k, v in errs.items():
        if not v <= tol:  # also rejects NaN
            raise AssertionError(f"{xp.__name__} reference parity failed on {k}: {v:.3e} > {tol:.1e}")
    return errs


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Verify MLX/NumPy LastKV reference against Golden Parity fixtures")
    ap.add_argument("--fixture-dir", default="tests/golden_parity")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--backend", choices=("auto", "mlx", "numpy"), default="auto")
    args = ap.parse_args()
    out = verify_against_golden_parity(args.fixture_dir, tol=args.tol, backend=args.backend)
    on_mlx = HAS_MLX and args.backend != "numpy"
    print(f"MLX_BACKEND={on_mlx}" + (f" device={mx.default_device()}" if on_mlx else ""))
    for k, v in out.items():
        print(f"[PASS] {k:30s} max_abs_err={v:.3e}")
