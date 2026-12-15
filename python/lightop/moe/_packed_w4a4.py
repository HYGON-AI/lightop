# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Packed signed INT4 grouped projection on BW1100."""

import torch

from .group_matmul import _read_counts
from .group_matmul_gelu_quant import _build_tile_table


def packed_group_matmul_w4a4(x, weight, group_list, x_scale, weight_scale, *, raw=False):
    """Project [M, K/2] and [E, K, N/2] byte tensors to [M, N].

    Low nibble holds the earlier logical element in each pair. The logical
    weights are ND [E, K, N]. FP32 scales are one value per token and one
    value per expert output channel. Return BF16 or the validation accumulator.
    """
    if x.ndim != 2 or weight.ndim != 3 or weight.shape[1] != x.shape[1] * 2:
        raise ValueError("W4A4 expects packed x [M,K/2] and weight [E,K,N/2]")
    experts, k, packed_n = weight.shape
    rows, n = x.shape[0], packed_n * 2
    if experts < 1 or k < 1 or n < 1:
        raise ValueError("W4A4 requires positive E, K and N")
    if not x.is_cuda or weight.device != x.device:
        raise ValueError("W4A4 inputs must be on the same accelerator")
    if any(t.dtype != torch.uint8 or not t.is_contiguous() for t in (x, weight)):
        raise ValueError("W4A4 requires contiguous packed uint8 storage")
    arch = getattr(torch.cuda.get_device_properties(x.device), "gcnArchName", "")
    if arch.split(":", 1)[0] != "gfx938":
        raise RuntimeError("native W4A4 requires the BW1100 gfx938 implementation")
    _read_counts(group_list, experts, rows, x.device)
    for scale, shape in ((x_scale, (rows,)), (weight_scale, (experts, n))):
        if (
            scale is None
            or scale.shape != shape or scale.device != x.device or scale.dtype != torch.float32
        ):
            raise ValueError("W4A4 scales must be device FP32 [M] and [E,N]")

    from .. import op

    expert, start, end, _ = _build_tile_table(group_list, rows, 32)
    return op._group_matmul_w4a4(
        x, weight, x_scale.contiguous(), weight_scale.contiguous(), expert, start, end, raw,
    )
