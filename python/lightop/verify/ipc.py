# SPDX-License-Identifier: Apache-2.0
"""AITER registered IPC kernels. The caller owns mappings across graph replay."""

from functools import cache
from typing import NamedTuple

from ._aiter import ipc_library
from ._jit import INT, PTR, bind
from .ihc_finish import finish_gather


class IpcKernels(NamedTuple):
    gather_quant: object
    gather_ring: object
    peers: object
    gather_rows: object


@cache
def ipc_kernels():
    """Low-level AITER ABI. Requires the headers matching the loaded runtime."""
    lib = ipc_library("ihc_ipc.hip")
    return IpcKernels(
        bind(lib, "lightop_ihc_ipc_gather_quant", [PTR] * 5 + [INT]),
        bind(lib, "lightop_ihc_ipc_gather_ring", [PTR] * 6 + [INT]),
        bind(lib, "lightop_ihc_ipc_peers", [PTR] * 3 + [INT]),
        bind(lib, "lightop_ihc_ipc_gather_rows", [PTR] * 5 + [INT]),
    )


def prepare():
    return ipc_kernels(), finish_gather
