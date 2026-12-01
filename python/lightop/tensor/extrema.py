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
    """Return the last-dimension maximum and its first index in each row."""
    return _reduce_extreme(x, out, largest=True)


def reduce_min(x, *, out=None):
    """Return the last-dimension minimum and its first index in each row."""
    return _reduce_extreme(x, out, largest=False)
