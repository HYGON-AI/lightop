# SPDX-License-Identifier: Apache-2.0
"""Padded Top8 and shared SwiGLU quantization."""

import ctypes as ct
from functools import cache

import torch

from ._jit import INT, PTR, SRC, bind, gfx938, launch, library, tensor


@cache
def _module():
    lib = library(SRC / "router_topk8.hip", (SRC / "swiglu.cuh",))
    return bind(lib, "lightop_topk8", [PTR] * 9 + [INT] * 3 + [ct.c_float])


def prepare():
    _module()
    return router_topk8_swiglu_


def router_topk8_swiglu_(
    partials, bias, logits, valid, gate_up, pad_id, renormalize, factor
):
    """Write logits. Return route weights, INT64 padded IDs, shared INT8 rows and scales."""
    if not gfx938(partials) or partials.ndim != 3:
        return None
    m, d = partials.size(1), partials.device
    if not (
        0 < m <= (2**31 - 1) // (14 * 576)
        and tensor(partials, d, torch.float32, (14, m, 576), 16)
        and tensor(bias, d, torch.float32, (576,))
        and tensor(logits, d, torch.float32, (m, 576), 16)
        and (tensor(valid, d, torch.int32, ()) or tensor(valid, d, torch.int32, (1,)))
        and tensor(gate_up, d, torch.bfloat16, (m, 6144), 16)
        and type(pad_id) is int
        and -(2**31) <= pad_id < 2**31
        and type(renormalize) is bool
        and type(factor) in (float, int)
        and abs(factor) <= torch.finfo(torch.float32).max
    ):
        return None
    for t in (partials, bias, valid, gate_up):
        if (
            logits.data_ptr() < t.data_ptr() + t.nbytes
            and t.data_ptr() < logits.data_ptr() + logits.nbytes
        ):
            return None
    with torch.cuda.device(d):
        weights = partials.new_empty((m, 8))
        ids = partials.new_empty((m, 8), dtype=torch.int64)
        q = partials.new_empty((m, 3072), dtype=torch.int8)
        scales = partials.new_empty((m, 1))
        args = partials, bias, logits, weights, ids, valid, gate_up, q, scales
        launch(_module(), *(t.data_ptr() for t in args), m, pad_id, renormalize, factor)
    return weights, ids, q, scales
