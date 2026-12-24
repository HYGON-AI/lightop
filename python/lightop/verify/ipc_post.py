# SPDX-License-Identifier: Apache-2.0
"""TP4 ReduceScatter from the registered O projection buffer, followed by iHC."""

from functools import cache, partial

import torch

from ._aiter import ipc_library
from ._jit import INT, PTR, bind, gfx938, launch, tensor


@cache
def _module():
    return bind(
        ipc_library("ipc_post.hip"), "lightop_ihc_ipc_post_rows", [PTR] * 8 + [INT, INT]
    )


def ipc_post(comm_ptr, hidden, residual, post, weight, *, wide=False):
    """Collectively consume a registered [TP * M,7168] BF16 buffer on all four ranks.

    comm_ptr must be a live AITER IPC communicator. All ranks must use the
    same stream order and matching metadata, including the pool registration.
    """
    if not comm_ptr or not gfx938(hidden):
        raise ValueError("Expected a live AITER IPC communicator and gfx938 tensor")
    if hidden.ndim != 2 or hidden.size(0) % 4 or not 0 < hidden.numel() < 2**31:
        raise ValueError("Expected equal, nonempty TP4 shards")
    rows = hidden.size(0) // 4
    d = hidden.device
    if not (
        tensor(hidden, d, torch.bfloat16, (4 * rows, 7168), 16)
        and tensor(residual, d, torch.bfloat16, (rows, 28672), 8)
        and tensor(post, d, torch.float32, (rows, 4))
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.size(0) >= 8
        and tensor(weight, d, torch.float32, (weight.size(0), 28672), 16)
    ):
        raise ValueError("Invalid TP4 iHC projection or residual layout")
    with torch.cuda.device(d):
        updated = torch.empty_like(residual)
        partial = post.new_empty((rows, 28, 8))
        squares = post.new_empty((rows, 28))
        args = hidden, residual, post, weight, updated, partial, squares
        launch(_module(), comm_ptr, *(t.data_ptr() for t in args), rows, int(wide))
    return updated, partial, squares


def prepare():
    _module()
    return ipc_post


ipc_post.supports_variable_rows = True


# Up to nine row lanes, each with seven stripes. An integration must
# establish that every peer has room for this polling grid before use.
ipc_post.wide_grid = partial(ipc_post, wide=True)
ipc_post.wide_grid.supports_variable_rows = True
ipc_post.wide_grid.required_cus = 63
