"""R07 Golden Parity & Ring-Buffer Rollback Tests for the Apple Silicon MLX Reference."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLX_DIR = os.path.join(REPO_ROOT, "examples", "mlx_lastkv")
if MLX_DIR not in sys.path:
    sys.path.insert(0, MLX_DIR)

import mlx_lastkv_reference as ref  # noqa: E402

needs_mlx = pytest.mark.skipif(not ref.HAS_MLX, reason="mlx.core is not installed")
BACKENDS = ["numpy", pytest.param("mlx", marks=needs_mlx)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_mlx_reference_golden_parity_and_rollback(backend: str) -> None:
    xp = ref.mx if backend == "mlx" else np

    # 1. Verify exact numerical parity against all 5 Golden Parity fixtures (incl. >3*C thinking rollback!)
    fixture_dir = os.path.join(REPO_ROOT, "tests", "golden_parity")
    errs = ref.verify_against_golden_parity(fixture_dir, tol=1e-4, backend=backend)
    assert len(errs) == 5
    assert all(e <= 1e-4 for e in errs.values()), errs

    # 2. Explicit R07 regression: >4096 decode tokens must NEVER corrupt cached prompt tail after rollback
    rng = np.random.default_rng(7)
    k_prompt = xp.array(rng.standard_normal((1, 2, 128, 16), dtype=np.float32))
    v_prompt = xp.array(rng.standard_normal((1, 2, 128, 16), dtype=np.float32))
    st = ref.BoundedConsumerKVState(chunk_size=16, sink_tokens=4)
    st.commit_prompt(k_prompt, v_prompt)
    assert isinstance(st.k_win, type(k_prompt))
    expected_tail = np.array(st.k_win)

    # Overwrite active window by 5x chunk_size (> 4096-equivalent thinking rollout)
    for step in range(80):
        noise = xp.full((1, 2, 1, 16), float(step + 100), dtype=xp.float32)
        st.append_decode_step(noise, noise)
    assert not np.allclose(np.array(st.k_win), expected_tail)

    st.rollback_to_prompt()
    assert np.array_equal(np.array(st.k_win), expected_tail), "Prompt tail corrupted after rollback!"
    assert np.array_equal(np.array(st.k_sink), np.array(k_prompt[:, :, :4, :]))


@needs_mlx
def test_mlx_inputs_stay_on_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    """MLX inputs must never fall back to NumPy math (every equation runs on the MLX device)."""
    mx = ref.mx
    rng = np.random.default_rng(11)
    B, Hq, Hkv, S, D, R = 1, 8, 2, 24, 32, 8
    N = D - R

    def arr(*shape: int):
        return mx.array(rng.standard_normal(shape, dtype=np.float32))

    own, don = (mx.array(m) for m in ref.build_lastkv_masks(S, 8, 2))

    class NoNumPy:
        def __getattr__(self, name: str):
            raise AssertionError(f"np.{name} called for MLX inputs")

    monkeypatch.setattr(ref, "np", NoNumPy())
    q = arr(B, Hq, S, D)
    q_past = ref.partial_rope_project_q(
        q, arr(Hkv, R // 2), arr(Hkv, R // 2), arr(Hkv, N, N), arr(Hq, N, 8), arr(Hq, 8, N), arr(Hq, N, 8),
        rotary_dim=R, num_kv_heads=Hkv,
    )
    o_own, l_own = ref._sdpa_with_lse(q, arr(B, Hkv, S, D), arr(B, Hkv, S, D), own, D ** -0.5)
    o_don, l_don = ref._sdpa_with_lse(q_past, arr(B, Hkv, S, D), arr(B, Hkv, S, D), don, D ** -0.5)
    o_don = ref.partial_rope_project_o(
        o_don, q, arr(Hkv, D, D), arr(Hq, D, 8), arr(Hq, 8, D), arr(Hq, N, 8), rotary_dim=R, num_kv_heads=Hkv,
    )
    out, lse = ref.lse_merge_two_zone(o_own, l_own, o_don, l_don)
    assert isinstance(out, mx.array) and isinstance(lse, mx.array)
    assert bool(mx.all(mx.isfinite(out))) and bool(mx.all(mx.isfinite(lse)))


def test_parity_check_rejects_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ref, "lse_merge_two_zone", lambda o, l, *_: (o * float("nan"), l))
    with pytest.raises(AssertionError, match="parity failed"):
        ref.verify_against_golden_parity(os.path.join(REPO_ROOT, "tests", "golden_parity"), backend="numpy")
