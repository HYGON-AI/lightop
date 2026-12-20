# SPDX-License-Identifier: Apache-2.0
"""TP4 ReduceScatter from the registered O projection buffer, followed by iHC."""

from functools import cache

import torch

from ._aiter import ipc_library
from ._jit import PTR, bind, gfx938, launch, tensor


@cache
def _module():
    return bind(ipc_library("ipc_post.hip"), "lightop_ihc_ipc_post", [PTR] * 8)


def ipc_post(comm_ptr, hidden, residual, post, weight):
    """Collectively consume a registered [24,7168] BF16 buffer on all four ranks.

    comm_ptr must be a live AITER IPC communicator. All ranks must use the
    same stream order and matching metadata, including the pool registration.
    """
    if not comm_ptr or not gfx938(hidden):
        raise ValueError("Expected a live AITER IPC communicator and gfx938 tensor")
    d = hidden.device
    if not (
        tensor(hidden, d, torch.bfloat16, (24, 7168), 16)
        and tensor(residual, d, torch.bfloat16, (6, 28672), 8)
        and tensor(post, d, torch.float32, (6, 4))
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.size(0) >= 8
        and tensor(weight, d, torch.float32, (weight.size(0), 28672), 16)
    ):
        raise ValueError("Invalid TP4 iHC projection or residual layout")
    with torch.cuda.device(d):
        updated = torch.empty_like(residual)
        partial = post.new_empty((6, 28, 8))
        squares = post.new_empty((6, 28))
        args = hidden, residual, post, weight, updated, partial, squares
        launch(_module(), comm_ptr, *(t.data_ptr() for t in args))
    return updated, partial, squares


def prepare():
    _module()
    return ipc_post
