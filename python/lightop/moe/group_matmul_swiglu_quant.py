# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""ND grouped projection, SwiGLU and per-token INT8 quantization."""

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice as hip_libdevice

from .group_matmul import group_matmul


@triton.jit
def _swiglu_quant_kernel(
    projected, codes, output_scale, row_expert, smooth,
    stride_row, stride_col, stride_expert_smooth, stride_channel_smooth,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, HAS_SMOOTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    valid = c < WIDTH
    ptr = projected + row * stride_row + c * stride_col
    gate = tl.load(ptr, mask=valid, other=0).to(tl.float32)
    up = tl.load(ptr + WIDTH * stride_col, mask=valid, other=0).to(tl.float32)
    values = gate * tl.sigmoid(gate) * up
    if HAS_SMOOTH:
        expert = tl.load(row_expert + row).to(tl.int64)
        factor = tl.load(
            smooth + expert * stride_expert_smooth + c * stride_channel_smooth,
            mask=valid, other=0,
        )
        values *= factor
    step = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-12) / 127.0
    q = hip_libdevice.rint(values / step)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(codes + row * WIDTH + c, q.to(tl.int8), mask=valid)
    tl.store(output_scale + row, step)


def _swiglu_quant_epilogue(projected, counts, smooth):
    rows, width = projected.shape[0], projected.shape[1] // 2
    codes = torch.empty((rows, width), dtype=torch.int8, device=projected.device)
    scales = torch.empty(rows, dtype=torch.float32, device=projected.device)
    if not rows:
        return codes, scales

    row_expert, smooth_ptr = counts, projected
    stride_expert_smooth = stride_channel_smooth = 0
    if smooth is not None:
        row_expert = torch.repeat_interleave(
            torch.arange(counts.numel(), device=counts.device, dtype=torch.int32),
            counts.long(), output_size=rows,
        )
        smooth_ptr = smooth
        stride_expert_smooth = smooth.stride(0)
        if smooth.ndim == 2:
            stride_channel_smooth = smooth.stride(1)
    _swiglu_quant_kernel[(rows,)](
        projected, codes, scales, row_expert, smooth_ptr,
        projected.stride(0), projected.stride(1), stride_expert_smooth, stride_channel_smooth,
        WIDTH=width, BLOCK=triton.next_power_of_2(width), HAS_SMOOTH=smooth is not None,
        num_warps=4,
    )
    return codes, scales


def _w8a8_gemm_tile(x, weight):
    experts, k, n = weight.shape
    # Target the large, aligned ND workloads measured on BW1100.
    if (x.ndim != 2 or not x.is_cuda or experts == 0 or x.shape[0] < experts * 4096
            or k != 4096 or n not in (2048, 2560, 3072, 4096, 8192)):
        return None
    arch = getattr(torch.cuda.get_device_properties(x.device), "gcnArchName", "")
    if arch.split(":", 1)[0] != "gfx938":
        return None
    # (M tile, N tile, K tile, warps, stages)
    if n <= 3072:
        return (256, 256, 64, 8, 2)
    return (128, 256, 64, 8, 1)


def _project_group_matmul_swiglu(
    x, weight, group_list, *, fmt, bias, x_scale, weight_scale,
):
    tile = _w8a8_gemm_tile(x, weight) if fmt == "w8a8" else None
    return group_matmul(
        x, weight, group_list, fmt=fmt, bias=bias, x_scale=x_scale, weight_scale=weight_scale,
        _quantized_tile=tile,
    )


def group_matmul_swiglu_quant(
    x, weight, group_list, *, fmt="bf16", bias=None, smooth=None,
    x_scale=None, weight_scale=None,
):
    """Project ND [M,K] and [E,K,N] to INT8 [M,N/2] and FP32 [M].

    BF16 weights may be a sequence of [K, N] tensors with a common shape.
    N is the pre-gate width. Compute SiLU on the first half, multiply
    by the second half, apply optional expert smooth, then quantize.
    BF16, INT8 W8A8 and packed signed INT4 W4A4 share a BF16 projection.
    For W4A4, the logical pre-gate width is twice the stored weight dimension.
    """
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("SwiGLU expects one ND activation tensor [M, K]")
    if isinstance(weight, (tuple, list)):
        if fmt != "bf16" or not weight or weight[0].ndim != 2:
            raise ValueError("SwiGLU TensorList requires nonempty BF16 [K, N] weights")
        first = weight[0]
        if any(item.shape != first.shape for item in weight):
            raise ValueError("SwiGLU TensorList weights must share K and N")
        experts, n, weight_device = len(weight), first.shape[1], first.device
    else:
        if weight.ndim != 3:
            raise ValueError("SwiGLU expects ND weight [E, K, N]")
        experts, _, n = weight.shape
        if fmt == "w4a4":
            n *= 2
        weight_device = weight.device
    if n <= 0 or n % 2:
        raise ValueError("SwiGLU expects a positive even N for the GEMM width")
    if smooth is not None and (
        smooth.shape not in ((experts,), (experts, n // 2))
        or smooth.device != weight_device or smooth.dtype != torch.float32
    ):
        raise ValueError("smooth must be device FP32 [E] or [E, N/2]")
    projected = _project_group_matmul_swiglu(
        x, weight, group_list, fmt=fmt, bias=bias, x_scale=x_scale, weight_scale=weight_scale
    )
    return _swiglu_quant_epilogue(projected, group_list, smooth)


__all__ = ["group_matmul_swiglu_quant"]
