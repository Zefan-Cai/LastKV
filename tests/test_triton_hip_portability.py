"""R10 Automated ROCm / HIP Portability Audit for LastKV Triton Kernels."""

from __future__ import annotations

import ast
import os
import re


def test_triton_kernels_rocm_hip_portability() -> None:
    """Verify Triton kernels under lastkv/ops/ avoid CUDA-only pitfalls on AMD ROCm/HIP."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ops_dir = os.path.join(repo_root, "lastkv", "ops")
    checked_files = 0
    triton_kernels = 0

    for dp, _, fns in os.walk(ops_dir):
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dp, fn)
            src = open(path, "r", encoding="utf-8").read()
            tree = ast.parse(src, filename=path)
            checked_files += 1

            # Ensure no hardcoded NVIDIA-only PTX inline asm in portable ops
            assert "tl.inline_asm_elementwise" not in src, f"CUDA PTX inline asm found in {path}"
            # Ensure no `tl.libdevice.` CUDA-only calls (must use portable `tl.math.*`)
            assert "tl.libdevice." not in src, f"CUDA-only tl.libdevice found in {path}"

            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    decs = [ast.unparse(d) for d in node.decorator_list]
                    if any("triton.jit" in d or "triton.autotune" in d for d in decs):
                        triton_kernels += 1
                        fn_src = ast.get_source_segment(src, node) or ""
                        # Flag unsafe hardcoded warp_size == 32 assumptions (ROCm CDNA uses wave64!)
                        assert not re.search(r"WARP_SIZE\s*==\s*32", fn_src), (
                            f"Hardcoded WARP_SIZE==32 breaks ROCm wave64 in {path}:{node.name}"
                        )

    assert checked_files >= 5
    assert triton_kernels >= 5, f"Expected >=5 Triton kernels audited, found {triton_kernels}"
