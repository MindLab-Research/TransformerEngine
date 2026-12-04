# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Regression tests for MXFP4 (E8M0, 32-element block) quantization and dequantization.

Covers both the TMA-optimized `quantize_transpose_tuned_1D<fp8e8m0, 32>` path
(`bf16`, `rows % 32 == 0`, `cols % 32 == 0`, `rowwise=True`) and the general
`quantize_transpose_vector_blockwise_fp4` fallback path (unaligned `rows`/`cols`,
`columnwise`-only, and non-BF16 inputs), plus swizzled scales and dequantization.
"""

import math
import pytest
import torch
import transformer_engine.pytorch as te
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

_E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def _e8m0_to_float(scale_bytes: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, scale_bytes.to(torch.int32) - 127).to(torch.float32)


def _reference_e8m0_bytes(x_2d: torch.Tensor) -> torch.Tensor:
    """Compute exact 2^ceil(log2(amax_32 / 6)) E8M0 scale bytes along dim=-1."""
    rows, cols = x_2d.shape
    pad = (32 - (cols % 32)) % 32
    x_pad = torch.nn.functional.pad(x_2d.float(), (0, pad)) if pad else x_2d.float()
    blocks = x_pad.view(rows, -1, 32)
    amax = blocks.abs().amax(dim=-1)
    decode_scale = amax / 6.0
    out = torch.zeros_like(decode_scale, dtype=torch.uint8)
    nz = decode_scale > 0.0
    if nz.any():
        exp = torch.ceil(torch.log2(decode_scale[nz])).to(torch.int32)
        out[nz] = (exp + 127).clamp(0, 254).to(torch.uint8)
    return out


def _unpack_and_dequant_mxfp4(
    packed: torch.Tensor, scale_bytes: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    lut = _E2M1_LUT.to(packed.device)
    u8 = packed.view(torch.uint8).reshape(rows, cols // 2)
    lo = lut[(u8 & 0x0F).to(torch.int64)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(rows, cols)
    n_blocks = math.ceil(cols / 32)
    scales = _e8m0_to_float(scale_bytes[:rows, :n_blocks])
    scales_expanded = scales.repeat_interleave(32, dim=-1)[:, :cols]
    return vals * scales_expanded


def _relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def _require_fp4_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cc = torch.cuda.get_device_capability()
    if cc[0] < 10:
        pytest.skip(f"FP4 requires Blackwell (SM100+), got SM{cc[0]}{cc[1]}")


@pytest.mark.parametrize(
    "rows",
    [1, 2, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 73, 127, 128, 256],
)
@pytest.mark.parametrize("cols", [32, 48, 5120])
def test_mxfp4_e8m0_rowwise_all_row_counts(rows: int, cols: int):
    _require_fp4_gpu()
    torch.manual_seed(1234 + rows * 17 + cols)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
    q = NVFP4Quantizer(rowwise=True, columnwise=False, scale_dtype=DType.kFloat8E8M0)
    qt = q.quantize(x)

    n_blocks = math.ceil(cols / 32)
    ref_scales = _reference_e8m0_bytes(x)
    got_scales = qt._rowwise_scale_inv[:rows, :n_blocks]
    assert torch.equal(got_scales, ref_scales), (
        f"rowwise E8M0 scale mismatch for ({rows}, {cols}): "
        f"{(got_scales == ref_scales).float().mean().item():.4f} match"
    )

    dq_manual = _unpack_and_dequant_mxfp4(qt._rowwise_data, qt._rowwise_scale_inv, rows, cols)
    err = _relerr(dq_manual, x)
    assert err < 0.16, f"rowwise MXFP4 relerr too high for ({rows}, {cols}): {err:.4f}"

    if cols % 16 == 0:
        dq_te = qt.dequantize(dtype=torch.float32)
        assert _relerr(dq_te, dq_manual) < 1e-6


@pytest.mark.parametrize("rows", [2, 16, 32, 48, 64, 74, 128, 2304])
def test_mxfp4_e8m0_rowwise_and_colwise(rows: int):
    _require_fp4_gpu()
    cols = 5120 if rows <= 128 else 2560
    torch.manual_seed(4321 + rows)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
    q = NVFP4Quantizer(rowwise=True, columnwise=True, scale_dtype=DType.kFloat8E8M0)
    qt = q.quantize(x)

    n_row_blocks = math.ceil(cols / 32)
    ref_row = _reference_e8m0_bytes(x)
    assert torch.equal(qt._rowwise_scale_inv[:rows, :n_row_blocks], ref_row)

    n_col_blocks = math.ceil(rows / 32)
    ref_col = _reference_e8m0_bytes(x.t().contiguous())
    got_col = qt._columnwise_scale_inv[:cols, :n_col_blocks]
    assert torch.equal(got_col, ref_col), (
        f"colwise E8M0 scale mismatch for ({rows}, {cols}): "
        f"{(got_col == ref_col).float().mean().item():.4f} match"
    )

    dq_col = _unpack_and_dequant_mxfp4(
        qt._columnwise_data, qt._columnwise_scale_inv, cols, rows
    )
    err_col = _relerr(dq_col, x.t())
    assert err_col < 0.16, f"colwise MXFP4 relerr too high for ({rows}, {cols}): {err_col:.4f}"


@pytest.mark.parametrize("rows", [32, 64, 74])
def test_mxfp4_e8m0_colwise_only(rows: int):
    _require_fp4_gpu()
    cols = 256
    torch.manual_seed(777 + rows)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
    q = NVFP4Quantizer(rowwise=False, columnwise=True, scale_dtype=DType.kFloat8E8M0)
    qt = q.quantize(x)

    n_col_blocks = math.ceil(rows / 32)
    ref_col = _reference_e8m0_bytes(x.t().contiguous())
    assert torch.equal(qt._columnwise_scale_inv[:cols, :n_col_blocks], ref_col)

    dq_col = _unpack_and_dequant_mxfp4(
        qt._columnwise_data, qt._columnwise_scale_inv, cols, rows
    )
    assert _relerr(dq_col, x.t()) < 0.16


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("rows", [64, 73])
def test_mxfp4_e8m0_non_bf16_fallback(dtype: torch.dtype, rows: int):
    _require_fp4_gpu()
    cols = 256
    torch.manual_seed(999 + rows)
    x = torch.randn(rows, cols, device="cuda", dtype=dtype) * 0.5
    q = NVFP4Quantizer(rowwise=True, columnwise=False, scale_dtype=DType.kFloat8E8M0)
    qt = q.quantize(x)

    ref_row = _reference_e8m0_bytes(x)
    assert torch.equal(qt._rowwise_scale_inv[:rows, : cols // 32], ref_row)
    dq = qt.dequantize(dtype=torch.float32)
    assert _relerr(dq, x) < 0.16


@pytest.mark.parametrize("rows", [64, 73, 128])
def test_mxfp4_e8m0_swizzled_dequantize(rows: int):
    _require_fp4_gpu()
    cols = 256
    torch.manual_seed(555 + rows)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
    q_compact = NVFP4Quantizer(rowwise=True, columnwise=False, scale_dtype=DType.kFloat8E8M0)
    q_swizzled = NVFP4Quantizer(rowwise=True, columnwise=False, scale_dtype=DType.kFloat8E8M0)
    q_swizzled.set_usage(rowwise=True, columnwise=False)
    q_swizzled.optimize_for_gemm = True

    dq_compact = q_compact.quantize(x).dequantize(dtype=torch.float32)
    dq_swizzled = q_swizzled.quantize(x).dequantize(dtype=torch.float32)
    assert torch.equal(dq_compact, dq_swizzled)


@pytest.mark.parametrize("rows", [64, 73])
def test_nvfp4_e4m3_regression(rows: int):
    _require_fp4_gpu()
    cols = 512
    torch.manual_seed(2026 + rows)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
    q = NVFP4Quantizer(rowwise=True, columnwise=False, scale_dtype=DType.kFloat8E4M3)
    dq = q.quantize(x).dequantize(dtype=torch.float32)
    assert _relerr(dq, x) < 0.13
