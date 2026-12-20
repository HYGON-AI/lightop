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
    ]


@cache
def _module():
    lib = library(SRC / "csa_top1024.hip", (SRC / "csa_pair_hist.cuh",))
    return bind(lib, "csa_top1024", [ct.POINTER(_Args), PTR, PTR])


def csa_top1024(query, cache, weights, counts, table, width):
    """Six-token chains. Return ascending INT32 positions or None before launch.

    Each page contains 32 FP8 rows then 32 FP32 scales. Only the live prefix
    of each score row and its histogram are defined; consume them together.
    """
    if not gfx938(query) or type(width) is not int or not 12288 <= width <= 51200:
        return None
    if query.ndim != 3 or not 0 < query.size(0) <= (2**31 - 1) // width:
        return None
    rows, d = query.size(0), query.device
    if not (
        rows % 6 == 0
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
        and isinstance(table, torch.Tensor)
        and table.ndim == 2
        and 0 < table.size(1) < 2**31
        and tensor(table, d, torch.int32, (rows // 6, table.size(1)), dense=False)
        and table.stride(1) == 1
    ):
        return None
    with torch.cuda.device(d):
        scores = weights.new_empty((rows, width))
        hist = counts.new_empty((rows // 2, (width + 1023) // 1024, 256))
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
        )
        launch(_module(), ct.byref(args), hist.data_ptr(), out.data_ptr())
    return out


def prepare():
    _module()
    return csa_top1024
