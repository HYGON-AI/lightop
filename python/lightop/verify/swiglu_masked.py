# SPDX-License-Identifier: Apache-2.0
"""DeepEP masked expert activation."""

from functools import cache

import torch

from ._jit import INT, PTR, SRC, bind, gfx938, launch, library, tensor


@cache
def _module():
    lib = library(SRC / "swiglu_masked.hip", (SRC / "swiglu.cuh",))
    return bind(lib, "lightop_swiglu_masked", [PTR] * 4 + [INT] * 4)


@cache
def _grid_size(device):
    # One block per expert for scale padding, two blocks per CU for live rows.
    return max(64, 2 * torch.cuda.get_device_properties(device).multi_processor_count)


def prepare():
    _module()
    return swiglu_quant_masked


def swiglu_quant_masked(x, counts, *, nan_column):
    """Soft cap 10. Only live Q rows and scales up to the next 16 rows are defined.

    nan_column is the caller's reference reduction winner for all-NaN rows.
    """
    if not gfx938(x) or x.ndim != 3:
        return None
    e, capacity, _ = x.shape
    if not (
        # One wave scans all expert counts. Element offsets are signed int32.
        1 <= e <= 64
        and 0 < x.numel() < 2**31
        and tensor(x, x.device, torch.bfloat16, (e, capacity, 6144), 16)
        and tensor(counts, x.device, torch.int32, (e,), 4)
        and type(nan_column) is int
        and 0 <= nan_column < 3072
    ):
        return None
    with torch.cuda.device(x.device):
        q = x.new_empty((e, capacity, 3072), dtype=torch.int8)
        scale = x.new_empty((e, capacity, 1), dtype=torch.float32)
        launch(
            _module(),
            x.data_ptr(),
            q.data_ptr(),
            scale.data_ptr(),
            counts.data_ptr(),
            e,
            capacity,
            nan_column,
            _grid_size(x.device),
        )
    return q, scale
