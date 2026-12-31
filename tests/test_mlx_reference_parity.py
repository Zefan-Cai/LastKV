"""R07 Golden Parity & Ring-Buffer Rollback Tests for the Apple Silicon MLX Reference."""

from __future__ import annotations

import os
import sys

import numpy as np


def test_mlx_reference_golden_parity_and_rollback() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mlx_dir = os.path.join(repo_root, "examples", "mlx_lastkv")
    if mlx_dir not in sys.path:
        sys.path.insert(0, mlx_dir)
    from mlx_lastkv_reference import BoundedConsumerKVState, verify_against_golden_parity

    # 1. Verify exact numerical parity against all 5 Golden Parity fixtures (incl. >3*C thinking rollback!)
    fixture_dir = os.path.join(repo_root, "tests", "golden_parity")
    errs = verify_against_golden_parity(fixture_dir, tol=1e-4)
    assert len(errs) == 5
    assert all(e <= 1e-4 for e in errs.values()), errs

    # 2. Explicit R07 regression: >4096 decode tokens must NEVER corrupt cached prompt tail after rollback
    rng = np.random.default_rng(7)
    k_prompt = rng.standard_normal((1, 2, 128, 16), dtype=np.float32)
    v_prompt = rng.standard_normal((1, 2, 128, 16), dtype=np.float32)
    st = BoundedConsumerKVState(chunk_size=16, sink_tokens=4)
    st.commit_prompt(k_prompt, v_prompt)
    expected_tail = st.k_win.copy()

    # Overwrite active window by 5x chunk_size (> 4096-equivalent thinking rollout)
    for step in range(80):
        noise = np.full((1, 2, 1, 16), float(step + 100), dtype=np.float32)
        st.append_decode_step(noise, noise)
    assert not np.allclose(st.k_win, expected_tail)

    st.rollback_to_prompt()
    assert np.array_equal(st.k_win, expected_tail), "Prompt tail corrupted after rollback!"
    assert np.array_equal(st.k_sink, k_prompt[:, :, :4, :])
