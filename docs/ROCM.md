# Running LastKV on AMD ROCm / HIP (`MI300X` & `RX 7900 XTX`)

LastKV avoids custom NVIDIA PTX/CUTLASS assembly in its core two-zone attention and LSE merge kernels (`lastkv/ops/`). All portable kernels use standard PyTorch SDPA / FlashAttention plus lightweight Triton kernels audited for ROCm/HIP compatibility.

## 1. Portability Guarantees (Automated CI Check)
Every Triton kernel under `lastkv/ops/` is checked by `tests/test_triton_hip_portability.py`:
- Zero CUDA-only `tl.inline_asm_elementwise` PTX instructions.
- Zero NVIDIA-only `tl.libdevice.*` calls (uses portable `tl.math.exp2` / `tl.math.log` / `tl.math.rsqrt`).
- Zero hardcoded `WARP_SIZE == 32` assumptions (safe on AMD CDNA `wave64` and RDNA `wave32`).

## 2. Recommended Environment (ROCm 6.2+ / PyTorch 2.5+)

```bash
# Install PyTorch with ROCm wheels + LastKV
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
pip install -e ".[hf,dev]"

# Recommended environment flags on MI300X (gfx942) / 7900 XTX (gfx1100)
export TRITON_HIP_USE_ASYNC_COPY=1
export HSA_ENABLE_SDMA=1
```

### Hardware Fit Quick Reference (AMD)
| GPU | VRAM | Recommended Model | Practical Single-GPU Long-Context |
|---|---:|---|---|
| **RX 7900 XTX** | `24 GB` | `LastKV-Qwen3.5-4B-Preview` (BF16 `~8.5 GB`) or `LastKV-Qwen4-Preview` (`INT4 ~20 GB`) | `128K–512K` (`4B BF16`) / `128K–256K` (`35B-A3B INT4`) |
| **MI250X (1 GCD)** | `64 GB` | `LastKV-Qwen4-Preview` (`FP8 ~35 GB`) | `512K–1M`, high concurrency |
| **MI300X** | `192 GB` | `LastKV-Qwen4-Preview` (`BF16 ~70 GB`) | **`1M` native BF16 + `64+` concurrent long-context streams** |

## 3. Verification Command

```bash
pytest -q tests/test_triton_hip_portability.py tests/test_lastkv_unified.py tests/test_qwen3_5_lastkv.py
python scripts/verify_golden_parity.py --fixture-dir tests/golden_parity
```
