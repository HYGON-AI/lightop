# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exact FP32 ragged logical TopK HIP op for gfx938.

Selects the ``k`` highest-scoring column IDs from each row's visible prefix
``[0, min(max(0, ends[row]), width))`` using exact IEEE-754 bit order
(including ``-0.0``, ``+/-Inf``, and NaN payloads) with smallest-logical-ID
tie-breaking and ``-1`` padding when fewer than ``k`` columns are visible.
Output IDs within each row form the exact TopK set (unordered; callers that
require ascending ID order sort the compact ``[rows, k]`` output).

Call ``prepare_exact_logical_topk()`` before CUDA graph capture.
"""

import ctypes as ct
import functools
import hashlib
from pathlib import Path
from typing import Optional

import torch

_MAX_INT32 = 2**31 - 1


@functools.cache
def _is_gfx938_device(device_index: int) -> bool:
    if not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


def _resolve_device_index(device=None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"Expected a CUDA/HIP device, got {device!r}")
    return torch.cuda.current_device() if dev.index is None else dev.index


def _tensor_byte_span(t: torch.Tensor):
    if t.numel() == 0:
        return None
    elem = t.element_size()
    base = t.data_ptr()
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride()):
        span = (size - 1) * stride
        if span < 0:
            min_off += span
        else:
            max_off += span
    return base + min_off * elem, base + (max_off + 1) * elem


def _byte_ranges_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_exact_logical_topk_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("exact_logical_topk requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("exact_logical_topk requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_exact_logical_topk() "
            "before CUDA graph capture"
        )

    from torch.utils.cpp_extension import load

    options = [
        "-O3",
        "-fno-fast-math",
        "-ffp-contract=off",
        "--offload-arch=gfx938",
    ]
    digest = hashlib.sha256(repr((options, torch.version.hip)).encode())
    digest.update(source.read_bytes())
    binary = load(
        name=f"lightop_exact_logical_topk_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_exact_logical_topk
    fn.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_exact_logical_topk_prepared() -> bool:
    """Return True once the HIP library has been compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_exact_logical_topk(device=None) -> None:
    """Compile and load the exact logical TopK HIP library before capture."""
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("exact_logical_topk requires a HIP device")
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()


def can_use_exact_logical_topk(
    logits: torch.Tensor,
    ends: torch.Tensor,
    k: int,
    *,
    out: Optional[torch.Tensor] = None,
) -> bool:
    if not (
        isinstance(logits, torch.Tensor)
        and logits.layout == torch.strided
        and not logits.is_nested
        and not logits.is_neg()
        and logits.is_cuda
        and _is_gfx938_device(logits.device.index)
        and logits.ndim == 2
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and type(k) is int
        and 0 < k <= _MAX_INT32
    ):
        return False
    rows, width = logits.shape
    stride0 = logits.stride(0)
    if not (
        0 <= rows <= _MAX_INT32
        and 0 < width <= stride0 <= _MAX_INT32
        and logits.data_ptr() % 4 == 0
    ):
        return False
    dev = logits.device
    if not (
        isinstance(ends, torch.Tensor)
        and ends.layout == torch.strided
        and not ends.is_nested
        and not ends.is_neg()
        and ends.is_cuda
        and ends.device == dev
        and ends.dtype == torch.int32
        and ends.shape == (rows,)
        and ends.is_contiguous()
        and ends.data_ptr() % 4 == 0
    ):
        return False
    if out is not None:
        if not (
            isinstance(out, torch.Tensor)
            and out.layout == torch.strided
            and not out.is_nested
            and not out.is_neg()
            and out.is_cuda
            and out.device == dev
            and out.dtype == torch.int32
            and out.shape == (rows, k)
            and out.is_contiguous()
            and out.data_ptr() % 4 == 0
            and not _byte_ranges_overlap(out, logits)
            and not _byte_ranges_overlap(out, ends)
        ):
            return False
    if torch.is_grad_enabled():
        if logits.requires_grad or ends.requires_grad or (
            out is not None and out.requires_grad
        ):
            return False
    return True


def exact_logical_topk(
    logits: torch.Tensor,
    ends: torch.Tensor,
    k: int,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return INT32 ``[rows, k]`` exact logical TopK IDs (unordered set)."""
    if not can_use_exact_logical_topk(logits, ends, k, out=out):
        raise ValueError(
            "exact_logical_topk requires gfx938 fp32 [rows, width] logits "
            "(stride(1)==1, width<=stride(0)<2^31), contiguous int32 ends "
            "[rows], positive int k, and optional non-overlapping int32 out"
        )
    rows, width = logits.shape
    if out is None:
        out = torch.empty((rows, k), device=logits.device, dtype=torch.int32)
    if rows:
        with torch.cuda.device(logits.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(logits.device).cuda_stream
            status = fn(
                logits.data_ptr(),
                logits.stride(0),
                width,
                ends.data_ptr(),
                out.data_ptr(),
                rows,
                k,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_exact_logical_topk failed with HIP status {status}"
                )
    return out
