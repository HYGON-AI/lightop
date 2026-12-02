# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from .. import op as lightop_native


def _reduce_extreme(x, out, *, largest):
    try_native = getattr(lightop_native, "try_reduce_minmax_gfx936", None)
    if try_native is not None:
        outputs = (None, None) if out is None else out
        values, indices = try_native(x, largest, *outputs)
        if values is not None:
            return values, indices
    reduce = torch.max if largest else torch.min
    if out is None:
        return reduce(x, dim=-1)
    return reduce(x, dim=-1, out=out)


def reduce_max(x, *, out=None):
    """Return the last-dimension maximum and its first index in each row.

    Provide ``out=(values, indices)`` to reuse outputs. Indices are int64.
    On gfx936, aligned contiguous FP32 input of shape (1024, 16384) can
    use the native path. Other inputs use :func:`torch.max`.
    """
    return _reduce_extreme(x, out, largest=True)


def reduce_min(x, *, out=None):
    """Return the last-dimension minimum and its first index in each row.

    The output buffers and native input requirements are the same as for
    :func:`reduce_max`. Other inputs use :func:`torch.min`.
    """
    return _reduce_extreme(x, out, largest=False)
