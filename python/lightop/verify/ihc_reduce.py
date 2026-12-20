# SPDX-License-Identifier: Apache-2.0
"""Gate projection with residual update for six verify rows."""

from functools import cache

import torch

from ._jit import PTR, SRC, bind, gfx938, launch, library, tensor


@cache
def _reduce():
    lib = library(SRC / "ihc_reduce.hip", (SRC / "ihc_math.cuh",))
    return bind(lib, "lightop_ihc_reduce", [PTR] * 8)


def post_reduce(hidden, residual, post, weight, shared=None, alpha=1.0):
    """Apply the 50000 soft cap and start the next gate projection at six rows."""
    if not gfx938(hidden):
        return None
    d = hidden.device
    if not (
        tensor(hidden, d, torch.bfloat16, (6, 7168), 8)
        and tensor(residual, d, torch.bfloat16, (6, 28672), 8)
        and tensor(post, d, torch.float32, (6, 4))
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.size(0) >= 8
        and tensor(weight, d, torch.float32, (weight.size(0), 28672), 16)
        and type(alpha) in (float, int)
        and (
            shared is None
            or (alpha == 2.0 and tensor(shared, d, torch.bfloat16, hidden.shape, 8))
        )
    ):
        return None
    with torch.cuda.device(d):
        updated = torch.empty_like(residual)
        partial = post.new_empty((6, 28, 8))
        squares = post.new_empty((6, 28))
        tensors = hidden, residual, post, weight, shared, updated, partial, squares
        ptrs = (None if t is None else t.data_ptr() for t in tensors)
        launch(_reduce(), *ptrs)
    return updated, partial, squares


def prepare():
    _reduce()
    return post_reduce
