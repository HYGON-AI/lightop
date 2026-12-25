# SPDX-License-Identifier: Apache-2.0
"""TP4 ReduceScatter from the registered O projection buffer, followed by iHC."""

from functools import cache, partial

import torch

from ._aiter import ipc_library
from ._jit import INT, PTR, bind, gfx938, launch, tensor

_WIDE_CUS = 72


@cache
def _module():
    return bind(
        ipc_library("ipc_post.hip"), "lightop_ihc_ipc_post_rows", [PTR] * 8 + [INT, INT]
    )


@cache
def _max_blocks():
    # Compiled against the same AITER headers as the actual launch.
    return ipc_library("ipc_post.hip").lightop_ihc_ipc_post_max_blocks()


def _can_widen(device):
    return (
        torch.cuda.get_device_properties(device).multi_processor_count >= _WIDE_CUS
        and _max_blocks() >= 63
    )


def negotiate(comm, *, wide=True):
    """Select a TP4 binding on the AITER CPU group once, before graph capture."""
    import torch.distributed as dist

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Negotiate IPC post before graph capture")
    if dist.get_world_size(comm.group) != 4:
        raise ValueError("IPC post requires the communicator's TP4 group")
    peers = [None] * 4
    usable = not comm.disabled and comm.transport == "ipc" and bool(comm._ptr)
    local = (_max_blocks(), wide and _can_widen(comm.device)) if usable else None
    dist.all_gather_object(peers, local, group=comm.group)
    if None in peers or len({p[0] for p in peers}) != 1:
        raise RuntimeError("Incompatible TP4 IPC communicators or AITER signal capacities")
    return ipc_post.wide_grid if all(p[1] for p in peers) else ipc_post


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
        # Also guard the legacy explicit entry point on smaller devices.
        wide = wide and _can_widen(d)
        launch(_module(), comm_ptr, *(t.data_ptr() for t in args), rows, int(wide))
    return updated, partial, squares


def prepare():
    _module()
    _max_blocks()
    return ipc_post


ipc_post.supports_variable_rows = True
ipc_post.negotiate = negotiate
# Experimental entry for integrations that already negotiate on their TP group.
# Leave headroom above the 63 polling blocks. Use a single ordered stream.
ipc_post.wide_grid = partial(ipc_post, wide=True)
ipc_post.wide_grid.supports_variable_rows = True
ipc_post.wide_grid.required_cus = _WIDE_CUS
