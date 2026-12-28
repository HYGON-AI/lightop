# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 router and INT8 shared expert Gate+Up projection."""

import torch

from .. import op
from ..utils import check_gfx938_device


def router_shared_gateup(x, xq, router, shared, partials):
    """Write four FP32 router splits followed by four INT32 Gate+Up splits.

    The caller supplies packed weights and an INT32 workspace. Each split
    pads M to a multiple of 16. Only the first M rows of each split are valid.
    """
    if x.ndim != 2 or x.shape != xq.shape or x.size(1) != 4096 or not 1 <= x.size(0) <= 64:
        raise ValueError("x and xq must have shape [M, 4096] with 1 <= M <= 64")
    if router.shape != (4096, 352) or shared.shape != (3072, 4096):
        raise ValueError("Expected packed router [4096, 352] and shared [3072, 4096] weights")
    if x.dtype != torch.bfloat16 or router.dtype != torch.bfloat16:
        raise ValueError("x and router must be BF16")
    if xq.dtype != torch.int8 or shared.dtype != torch.int8:
        raise ValueError("xq and shared must be INT8")

    padded = (x.size(0) + 15) // 16 * 16
    required = 4 * padded * (352 + 3072)
    if partials.dtype != torch.int32 or partials.numel() < required:
        raise ValueError(f"partials must have space for at least {required} INT32 values")
    args = (x, xq, router, shared, partials)
    if any(not t.is_contiguous() or t.data_ptr() % 16 for t in args):
        raise ValueError("All tensors must be contiguous and 16-byte aligned")

    check_gfx938_device(*args)
    op.router_shared_gateup(*args)
    return partials
