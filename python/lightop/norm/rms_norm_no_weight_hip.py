# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized unweighted BF16 RMSNorm HIP op for small hidden dims on gfx938.

Supports ``D in (128, 256, 512)`` and matches ``lightop.op.rms_norm_opt`` with
unit gamma bit-for-bit while avoiding the gamma read and saturating HBM
bandwidth via 16B loads/stores and ``v_cvt_pk_bf16_f32``.

Call ``prepare_rms_norm_no_weight_hip()`` once before CUDA graph capture so JIT
compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path
from typing import Optional

import torch

_SUPPORTED_DIMS = (128, 256, 512)
_MAX_ROWS = 2**31 - 1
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


def _valid_positive_eps(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    val = float(value)
    if not math.isfinite(val) or abs(val) > _FP32_MAX:
        return False
    f32 = ct.c_float(val).value
    return math.isfinite(f32) and f32 > 0.0


def _valid_bf16_tensor(t, device: torch.device) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
        and t.is_cuda
        and t.device == device
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def _has_partial_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if a and b overlap partially (exact same buffer is allowed)."""
    a_bytes = a.numel() * a.element_size()
    b_bytes = b.numel() * b.element_size()
    if a_bytes == 0 or b_bytes == 0:
        return False
    a0 = a.data_ptr()
    b0 = b.data_ptr()
    if a0 == b0 and a_bytes == b_bytes:
        return False
    return a0 < b0 + b_bytes and b0 < a0 + a_bytes


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_rms_norm_no_weight_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("rms_norm_no_weight_hip requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("rms_norm_no_weight_hip requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_rms_norm_no_weight_hip() "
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
        name=f"lightop_rms_norm_no_weight_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_rms_norm_no_weight_small
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_int,
        ct.c_float,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_rms_norm_no_weight_hip_prepared() -> bool:
    """Return True once the HIP library has been compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_rms_norm_no_weight_hip(device=None) -> None:
    """Compile and load the unweighted RMSNorm HIP library before capture."""
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("rms_norm_no_weight_hip requires a HIP device")
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()


def can_use_rms_norm_no_weight_hip(
    x: torch.Tensor,
    eps: float = 1e-6,
    *,
    out: Optional[torch.Tensor] = None,
) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and _is_gfx938_device(x.device.index)
    ):
        return False
    dev = x.device
    if not (
        _valid_bf16_tensor(x, dev)
        and x.ndim >= 2
        and x.shape[-1] in _SUPPORTED_DIMS
        and _valid_positive_eps(eps)
    ):
        return False
    rows = x.numel() // x.shape[-1]
    if rows > _MAX_ROWS:
        return False
    if out is not None:
        if not (
            _valid_bf16_tensor(out, dev)
            and out.shape == x.shape
            and not _has_partial_overlap(x, out)
        ):
            return False
    if torch.is_grad_enabled():
        if x.requires_grad or (out is not None and out.requires_grad):
            return False
    return True


def rms_norm_no_weight_hip(
    x: torch.Tensor,
    eps: float = 1e-6,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply unweighted RMSNorm along the last dim ``D in (128, 256, 512)``."""
    if not can_use_rms_norm_no_weight_hip(x, eps=eps, out=out):
        raise ValueError(
            "rms_norm_no_weight_hip requires contiguous 16B-aligned bf16 "
            "tensor [..., D] with D in (128, 256, 512) on gfx938, positive "
            "finite eps, and optional non-partially-overlapping matching out"
        )
    if out is None:
        out = torch.empty_like(x)
    hidden_size = x.shape[-1]
    rows = x.numel() // hidden_size
    if rows:
        with torch.cuda.device(x.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(x.device).cuda_stream
            status = fn(
                x.data_ptr(),
                out.data_ptr(),
                rows,
                hidden_size,
                float(eps),
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_rms_norm_no_weight_small failed with HIP status {status}"
                )
    return out
