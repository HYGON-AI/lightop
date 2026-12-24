# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""128-thread tree-reduction HIP kernel for 4-stream iHC post-reduce on gfx938.

Fuses 4-stream BF16 residual write-back (with optional shared-branch add and
optional ``limit * tanh(x / limit)`` soft clamp) together with the 28-split
FP32 gate projection and squared-norm reductions needed by the next iHC read.

Call ``prepare_ihc_post_reduce()`` once before CUDA graph capture so JIT
compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path
from typing import Optional, Tuple

import torch

IHC_POST_REDUCE_HIDDEN_DIM = 7168
IHC_POST_REDUCE_STREAMS = 4
IHC_POST_REDUCE_WIDTH = IHC_POST_REDUCE_STREAMS * IHC_POST_REDUCE_HIDDEN_DIM
IHC_POST_REDUCE_SPLITS = IHC_POST_REDUCE_WIDTH // 1024
IHC_POST_REDUCE_FAST_CAP_LIMIT = 50000.0

_MAX_LINEAR_INDEX = 2**31 - 1
_FP32_MAX = 3.4028234663852886e38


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


def _valid_finite_scalar(value, *, positive: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    val = float(value)
    if not math.isfinite(val) or abs(val) > _FP32_MAX:
        return False
    f32 = ct.c_float(val).value
    if not math.isfinite(f32):
        return False
    if positive:
        return f32 > 0.0 and math.isfinite(1.0 / f32) and (1.0 / f32) <= _FP32_MAX
    return True


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_ihc_post_reduce_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ihc_post_reduce requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("ihc_post_reduce requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_ihc_post_reduce() "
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
        name=f"lightop_ihc_post_reduce_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_ihc_post_reduce
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_float,
        ct.c_float,
        ct.c_int,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_ihc_post_reduce_prepared() -> bool:
    """Return True once the HIP library has been compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_ihc_post_reduce(device=None) -> None:
    """Compile and load the iHC post-reduce HIP library before graph capture."""
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ihc_post_reduce requires a HIP device")
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()


def _valid_tensor_base(t, device: torch.device, dtype: torch.dtype, align: int) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
        and t.is_cuda
        and t.device == device
        and t.dtype == dtype
        and t.is_contiguous()
        and t.data_ptr() % align == 0
    )


def can_use_ihc_post_reduce(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    weight: torch.Tensor,
    *,
    soft_clamp_limit: Optional[float] = None,
    shared: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
) -> bool:
    if not (
        isinstance(hidden, torch.Tensor)
        and hidden.is_cuda
        and _is_gfx938_device(hidden.device.index)
    ):
        return False
    dev = hidden.device
    if not (
        _valid_tensor_base(hidden, dev, torch.bfloat16, 8)
        and _valid_tensor_base(residual, dev, torch.bfloat16, 8)
        and _valid_tensor_base(post, dev, torch.float32, 4)
        and _valid_tensor_base(weight, dev, torch.float32, 16)
        and hidden.ndim == 2
        and residual.ndim == 2
        and post.ndim == 2
        and weight.ndim == 2
        and hidden.shape[1] == IHC_POST_REDUCE_HIDDEN_DIM
        and residual.shape == (hidden.shape[0], IHC_POST_REDUCE_WIDTH)
        and residual.numel() <= _MAX_LINEAR_INDEX
        and post.shape == (hidden.shape[0], IHC_POST_REDUCE_STREAMS)
        and weight.shape[0] >= 8
        and weight.shape[1] == IHC_POST_REDUCE_WIDTH
        and _valid_finite_scalar(alpha, positive=False)
        and (
            soft_clamp_limit is None
            or _valid_finite_scalar(soft_clamp_limit, positive=True)
        )
    ):
        return False
    if shared is not None and not (
        _valid_tensor_base(shared, dev, torch.bfloat16, 8)
        and shared.shape == hidden.shape
    ):
        return False
    if torch.is_grad_enabled():
        tensors = (hidden, residual, post, weight) + (
            (shared,) if shared is not None else ()
        )
        if any(t.requires_grad for t in tensors):
            return False
    return True


def ihc_post_reduce(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    weight: torch.Tensor,
    *,
    soft_clamp_limit: Optional[float] = None,
    shared: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(updated [rows, 28672] bf16, partial [rows, 28, 8] fp32, squares [rows, 28] fp32)``.

    Bit-exact against the 1024-column split Triton reference reduction tree on
    gfx938 across all combinations of ``shared`` and ``soft_clamp_limit``.
    """
    if not can_use_ihc_post_reduce(
        hidden,
        residual,
        post,
        weight,
        soft_clamp_limit=soft_clamp_limit,
        shared=shared,
        alpha=alpha,
    ):
        raise ValueError(
            "ihc_post_reduce requires contiguous aligned tensors on one gfx938 "
            f"device with hidden [rows, {IHC_POST_REDUCE_HIDDEN_DIM}] bf16, "
            f"residual [rows, {IHC_POST_REDUCE_WIDTH}] bf16 (numel <= 2^31-1), "
            f"post [rows, {IHC_POST_REDUCE_STREAMS}] fp32, "
            f"weight [>=8, {IHC_POST_REDUCE_WIDTH}] fp32 (16B aligned), "
            "optional matching bf16 shared tensor, finite alpha, and optional "
            "finite positive soft_clamp_limit"
        )

    rows = hidden.shape[0]
    updated = torch.empty_like(residual)
    partial = post.new_empty((rows, IHC_POST_REDUCE_SPLITS, 8))
    squares = post.new_empty((rows, IHC_POST_REDUCE_SPLITS))
    if rows:
        if soft_clamp_limit is None:
            cap_mode = 0
            limit_val = 0.0
        else:
            limit_val = float(soft_clamp_limit)
            cap_mode = 1 if limit_val == IHC_POST_REDUCE_FAST_CAP_LIMIT else 2
        with torch.cuda.device(hidden.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(hidden.device).cuda_stream
            status = fn(
                hidden.data_ptr(),
                residual.data_ptr(),
                post.data_ptr(),
                weight.data_ptr(),
                0 if shared is None else shared.data_ptr(),
                updated.data_ptr(),
                partial.data_ptr(),
                squares.data_ptr(),
                rows,
                float(alpha),
                limit_val,
                cap_mode,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_ihc_post_reduce failed with HIP status {status}"
                )
    return updated, partial, squares
