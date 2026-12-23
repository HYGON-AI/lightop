# SPDX-License-Identifier: Apache-2.0
"""TP4 verify convolution and F/G projections on gfx938."""

import ctypes as ct
import functools
from pathlib import Path

import torch

from ..verify._jit import INT, PTR, bind, gfx938, library, tensor


class _Conv(ct.Structure):
    _fields_ = [
        ("tensors", PTR * 6),
        ("strides", ct.c_int64 * 4),
        ("slots", ct.c_int64),
        ("windows", ct.c_int64),
    ]


@functools.cache
def _module():
    lib = library(Path(__file__).with_suffix(".hip"))
    args = [ct.POINTER(_Conv), PTR, ct.POINTER(PTR * 4), INT, INT, INT]
    return bind(lib, "launch_kda_conv_fg", args)


@functools.cache
def _compute_units(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _disjoint(inputs, outputs):
    # Conservative spans include padding between state slots. No device reads.
    def span(t):
        size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        return t.data_ptr(), t.data_ptr() + size * t.element_size()

    occupied = list(map(span, inputs))
    for t in outputs:
        lo, hi = span(t)
        if any(lo < end and start < hi for start, end in occupied):
            return False
        occupied.append((lo, hi))
    return True


def supports_kda_conv_fg(
    qkv, weights, conv, scratch, scratch_ids, ids, bfg, fg_weight, beta, fg
):
    """Check metadata only. Index validity is a caller precondition."""
    if not gfx938(qkv) or not all(
        isinstance(t, torch.Tensor) and t.layout == torch.strided and not t.is_nested
        for t in (ids, scratch, conv)
    ):
        return False
    if ids.ndim != 1 or scratch.ndim != 4 or conv.ndim != 3:
        return False
    rows, steps = ids.numel(), scratch.size(1)
    m = rows * steps
    channels = 9216
    if steps <= 0 or not 0 < m <= (2**31 - 1) // channels:
        return False
    bf = torch.bfloat16
    dense = (
        (qkv, (m, channels), bf, 4),
        (weights, (channels, 4), torch.float32, 16),
        (scratch_ids, (rows,), torch.int32, 4),
        (ids, (rows,), torch.int32, 4),
        (bfg, (m, 280), bf, 8),
        (fg_weight, (2, 3072, 128), bf, 8),
        (beta, (m, 24), bf, 8),
        (fg, (2, m, 3072), bf, 8),
    )
    if not all(
        tensor(t, qkv.device, dtype, shape, align) for t, shape, dtype, align in dense
    ):
        return False
    return (
        conv.size(0) > 0
        and conv.shape[1:] == (3, channels)
        and scratch.size(0) >= rows
        and scratch.shape[2:] == (3, channels)
        and all(
            tensor(t, qkv.device, bf, t.shape, 4, dense=False)
            and t.stride()[-2:] == (channels, 1)
            and t.stride(0) % 2 == 0
            for t in (conv, scratch)
        )
        and conv.stride(0) >= 3 * channels
        and scratch.stride(1) >= 3 * channels
        and scratch.stride(1) % 2 == 0
        and scratch.stride(0) >= steps * scratch.stride(1)
        and _disjoint(
            (qkv, weights, ids, scratch_ids, bfg, fg_weight), (conv, scratch, beta, fg)
        )
    )


def kda_conv_fg_(
    qkv, weights, conv, scratch, scratch_ids, ids, bfg, fg_weight, beta, fg
):
    """Return convolved QKV; write conv, scratch, beta and fg in place.

    For M = rows * steps, use BF16 QKV [M,9216], BFG [M,280], weights
    [2,3072,128] for the gates and FP32 convolution weights [9216,4].
    Supply disjoint buffers: conv [slots,3,9216], scratch [slots,steps,3,9216],
    beta [M,24], fg [2,M,3072]. Active ids and scratch_ids must each be
    unique and in range. Negative ids zero QKV without touching state.
    Gate projections include padded rows. Warm up outside graph capture.
    """
    if not supports_kda_conv_fg(
        qkv, weights, conv, scratch, scratch_ids, ids, bfg, fg_weight, beta, fg
    ):
        raise ValueError("Unsupported KDA verify layout or device")
    args = _Conv(slots=conv.size(0), windows=scratch.size(0))
    args.tensors[:] = [
        t.data_ptr() for t in (qkv, weights, conv, scratch, scratch_ids, ids)
    ]
    args.strides[:] = [
        conv.stride(0),
        scratch.stride(0),
        scratch.stride(1),
        qkv.stride(0),
    ]
    gates = (ct.c_void_p * 4)(*(t.data_ptr() for t in (bfg, fg_weight, beta, fg)))
    with torch.cuda.device(qkv.device):
        out = torch.empty_like(qkv)
        status = _module()(
            ct.byref(args),
            out.data_ptr(),
            ct.byref(gates),
            ids.numel(),
            scratch.size(1),
            _compute_units(qkv.device),
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"HIP KDA convolution and gates failed ({status})")
    return out
