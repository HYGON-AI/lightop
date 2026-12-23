# SPDX-License-Identifier: Apache-2.0
"""Joint small-batch router and shared GateUp."""

from functools import cache

import torch

from ._jit import INT, PTR, SRC, bind, gfx938, launch, library, tensor


@cache
def _module():
    lib = library(
        SRC / "router_gate_up.hip",
        (SRC / "router_mm.cuh",),
        ("-mllvm", "-support-768-vgprs=true"),
    )
    return bind(lib, "lightop_router_gate_up", [PTR] * 8 + [INT])


def prepare():
    _module()
    return router_gate_up


def router_gate_up(x, weight, q, sx, gate, sw):
    """BF16 router partials (FP32 accumulation) and N32 INT8 GateUp in one grid."""
    if not gfx938(x) or x.ndim != 2 or not 0 < x.size(0) <= (2**31 - 1) // (14 * 576):
        return None
    m, d = x.size(0), x.device
    if not (
        tensor(x, d, torch.bfloat16, (m, 7168), 16)
        and tensor(weight, d, torch.bfloat16, (576, 7168), 16)
        and tensor(q, d, torch.int8, x.shape, 16)
        and tensor(gate, d, torch.int32, (112, 192, 2, 64, 4), 16)
        and all(
            tensor(t, d, torch.float32, (n,)) or tensor(t, d, torch.float32, (n, 1))
            for t, n in ((sx, m), (sw, 6144))
        )
    ):
        return None
    with torch.cuda.device(d):
        partials = x.new_empty((14, m, 576), dtype=torch.float32)
        gate_up = x.new_empty((m, 6144))
        args = x, weight, partials, q, gate, sx, sw, gate_up
        launch(_module(), *(t.data_ptr() for t in args), m)
    return partials, gate_up
