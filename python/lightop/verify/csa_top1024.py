# SPDX-License-Identifier: Apache-2.0
"""Score paired FP8 queries and select exact Top1024 without exposing padding."""

import ctypes as ct
from functools import cache

import torch

from ._jit import INT, PTR, SRC, bind, gfx938, launch, library, tensor


class _Args(ct.Structure):
    _fields_ = [
        ("tensors", PTR * 6),
        ("page_stride", ct.c_int64),
        ("table_stride", ct.c_int64),
        ("columns", INT),
        ("table_width", INT),
        ("pages", INT),
        ("rows", INT),
        ("steps", INT),
    ]


@cache
def _module():
    lib = library(SRC / "csa_top1024.hip", (SRC / "csa_pair_hist.cuh",))
    return bind(lib, "csa_top1024", [ct.POINTER(_Args), PTR, PTR, INT])


def csa_top1024(query, cache, weights, counts, table, width, *, out=None):
    """Even chains with one page-table row per request. Return ascending INT32 positions or None before launch.

    Each page contains 32 FP8 rows then 32 FP32 scales. Only the live prefix
    of each score row and its histogram are defined; consume them together.
    Optional out is a disjoint aligned INT32 [rows, 1024] destination, e.g.
    the local rank's registered all-gather input. Return it by identity.
    """
    # Match the scorer's grid-Y span. Live counts may change on graph replay.
    if not gfx938(query) or type(width) is not int:
        return None
    span = 2048 if width > 65535 else 1024
    if not 1024 <= width <= 65535 * span:
        return None
    if query.ndim != 3 or not 0 < query.size(0) <= (2**31 - 1) // width:
        return None
    rows, d = query.size(0), query.device
    if not isinstance(table, torch.Tensor) or table.ndim != 2 or not table.size(0):
        return None
    steps, tail = divmod(rows, table.size(0))
    if not (
        tail == 0
        and steps > 0
        and steps % 2 == 0
        and width % 4 == 0
        and tensor(query, d, torch.float8_e4m3fn, (rows, 64, 128), 16)
        and tensor(weights, d, torch.float32, (rows, 64), 16)
        and tensor(counts, d, torch.int32, (rows,))
        and isinstance(cache, torch.Tensor)
        and cache.ndim == 4
        and 0 < cache.size(0) < 2**31
        and tensor(cache, d, torch.uint8, (cache.size(0), 32, 1, 132), 16, dense=False)
        and cache.stride()[1:] == (132, 132, 1)
        and cache.stride(0) >= 4224
        and cache.stride(0) % 16 == 0
        and (width + 31) // 32 <= table.size(1) < 2**31
        and tensor(table, d, torch.int32, (table.size(0), table.size(1)), dense=False)
        and table.stride(1) == 1
    ):
        return None
    if out is not None and not (
        tensor(out, d, torch.int32, (rows, 1024), 16)
        and not any(
            torch._C._overlaps(out, src)
            for src in (query, cache, weights, counts, table)
        )
    ):
        raise ValueError("Expected disjoint aligned INT32 [rows, 1024] output")
    staged = out is not None
    with torch.cuda.device(d):
        scores = weights.new_empty((rows, width))
        hist = counts.new_empty((rows // 2, (width + span - 1) // span, 256))
        if out is None:
            out = counts.new_empty((rows, 1024))
        tensors = query, cache, weights, counts, table, scores
        args = _Args(
            (PTR * 6)(*(t.data_ptr() for t in tensors)),
            cache.stride(0),
            table.stride(0),
            width,
            table.size(1),
            cache.size(0),
            rows,
            steps,
        )
        launch(_module(), ct.byref(args), hist.data_ptr(), out.data_ptr(), staged)
    return out


csa_top1024.supports_out = True


def prepare():
    _module()
    return csa_top1024
