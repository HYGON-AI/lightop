# SPDX-License-Identifier: Apache-2.0
"""Packed BF16 router and INT8 shared expert projection for Step5."""

import torch

from . import op
from .utils import check_step5_device


def step5_router_shared_gateup(x, xq, router, shared, partials):
    """Write four FP32 Router and four INT32 Gate+Up splits into INT32 storage.

    Weights must already be packed for the replicated Step5 shared expert.
    The caller consumes only the first M rows of each 16-row-padded split.
    """
    m = x.size(0)
    padded = (m + 15) // 16 * 16
    args = (x, xq, router, shared, partials)
    if not (1 <= m <= 64 and x.shape == xq.shape == (m, 4096)
            and router.shape == (4096, 352) and shared.shape == (3072, 4096)
            and x.dtype == router.dtype == torch.bfloat16
            and xq.dtype == shared.dtype == torch.int8
            and partials.dtype == torch.int32 and partials.numel() >= padded * 4 * (352 + 3072)
            and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in args)):
        raise ValueError("invalid Step5 packed Router + Gate+Up inputs or workspace")
    check_step5_device(*args)
    op.step5_router_shared_gateup(*args)
    return partials
