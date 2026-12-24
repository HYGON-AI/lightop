# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused 4-stream iHC finish + RMSNorm + per-token INT8 quant HIP op on gfx938.

Consumes the 4-stream BF16 residual together with the per-split gate partials
and squared-norm partials produced by ``ihc_post_reduce``, and computes:
  - next ``post`` gates ``[rows, 4]`` FP32
  - RMSNorm output ``out_bf16`` ``[rows, D]`` BF16
  - per-token symmetric INT8 ``(out_q [rows, D] int8, out_s [rows, 1] fp32)``

Supports any ``D`` that is a multiple of 1024 up to 16384 (with a dedicated
128-thread register-resident single-pass fast path for ``D = 7168``), optional
``round_mode="away"`` (ties-away-from-zero, default matching Triton
``libdevice.round``) or ``"even"`` (ties-to-even), and optional preallocated
``out_bf16``.

Call ``prepare_ihc_finish_rms_quant_int8()`` once before CUDA graph capture so
JIT compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path
from typing import Optional, Tuple

import torch

_MAX_LINEAR_INDEX = 2**31 - 1
_FP32_MAX = 3.4028234663852886e38
_VALID_ROUND_MODES = ("away", "even")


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


def _valid_finite_scalar(
    value, *, positive: bool = False, non_negative: bool = False
) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    val = float(value)
    if not math.isfinite(val) or abs(val) > _FP32_MAX:
        return False
    # Validate after FP32 conversion so tiny values like 1e-50 that flush to
    # 0.0 at the ct.c_float ABI boundary are rejected for positive epsilons.
    f32 = ct.c_float(val).value
    if not math.isfinite(f32):
        return False
    if positive:
        return f32 > 0.0
    if non_negative:
        return f32 >= 0.0
    return True


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_ihc_finish_rms_quant_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ihc_finish_rms_quant_int8 requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("ihc_finish_rms_quant_int8 requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_ihc_finish_rms_quant_int8() "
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
        name=f"lightop_ihc_finish_rms_quant_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_ihc_finish_rms_quant_int8
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_int,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_ihc_finish_rms_quant_int8_prepared() -> bool:
    """Return True once the HIP library has been compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_ihc_finish_rms_quant_int8(device=None) -> None:
    """Compile and load the iHC finish+RMSNorm+INT8 HIP library before capture."""
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ihc_finish_rms_quant_int8 requires a HIP device")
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


def _byte_ranges_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two contiguous tensors share any byte in device memory."""
    a_bytes = a.numel() * a.element_size()
    b_bytes = b.numel() * b.element_size()
    if a_bytes == 0 or b_bytes == 0:
        return False
    a0 = a.data_ptr()
    b0 = b.data_ptr()
    return a0 < b0 + b_bytes and b0 < a0 + a_bytes


def can_use_ihc_finish_rms_quant_int8(
    residual: torch.Tensor,
    partial: torch.Tensor,
    squares: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    rms_norm_eps: float,
    *,
    out_bf16: Optional[torch.Tensor] = None,
    round_mode: str = "away",
) -> bool:
    if not (
        isinstance(residual, torch.Tensor)
        and residual.is_cuda
        and _is_gfx938_device(residual.device.index)
    ):
        return False
    dev = residual.device
    if not (
        _valid_tensor_base(residual, dev, torch.bfloat16, 16)
        and residual.ndim == 2
        and residual.shape[1] > 0
        and residual.shape[1] % 4096 == 0
        and residual.shape[1] <= 4 * 16384
        and residual.numel() <= _MAX_LINEAR_INDEX
    ):
        return False
    rows, width = residual.shape
    dim = width // 4
    splits = width // 1024
    if not (
        1 <= splits <= 64
        and _valid_tensor_base(partial, dev, torch.float32, 4)
        and _valid_tensor_base(squares, dev, torch.float32, 4)
        and _valid_tensor_base(scale, dev, torch.float32, 4)
        and _valid_tensor_base(base, dev, torch.float32, 4)
        and _valid_tensor_base(rms_weight, dev, torch.bfloat16, 16)
        and partial.shape == (rows, splits, 8)
        and squares.shape == (rows, splits)
        and scale.ndim == 1
        and scale.numel() >= 2
        and base.ndim == 1
        and base.numel() >= 8
        and rms_weight.shape == (dim,)
        and _valid_finite_scalar(rms_eps, positive=True)
        and _valid_finite_scalar(hc_eps, non_negative=True)
        and _valid_finite_scalar(magnitude, non_negative=True)
        and _valid_finite_scalar(rms_norm_eps, positive=True)
        and round_mode in _VALID_ROUND_MODES
    ):
        return False
    if out_bf16 is not None:
        if not (
            _valid_tensor_base(out_bf16, dev, torch.bfloat16, 16)
            and out_bf16.shape == (rows, dim)
        ):
            return False
        for inp in (residual, partial, squares, scale, base, rms_weight):
            if _byte_ranges_overlap(out_bf16, inp):
                return False
    if torch.is_grad_enabled():
        tensors = (residual, partial, squares, scale, base, rms_weight) + (
            (out_bf16,) if out_bf16 is not None else ()
        )
        if any(t.requires_grad for t in tensors):
            return False
    return True


def ihc_finish_rms_quant_int8(
    residual: torch.Tensor,
    partial: torch.Tensor,
    squares: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    rms_norm_eps: float,
    *,
    out_bf16: Optional[torch.Tensor] = None,
    round_mode: str = "away",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(out_bf16 [rows, D] bf16, post [rows, 4] fp32, out_q [rows, D] int8, out_s [rows, 1] fp32)``."""
    if not can_use_ihc_finish_rms_quant_int8(
        residual,
        partial,
        squares,
        scale,
        base,
        rms_weight,
        rms_eps,
        hc_eps,
        magnitude,
        rms_norm_eps,
        out_bf16=out_bf16,
        round_mode=round_mode,
    ):
        raise ValueError(
            "ihc_finish_rms_quant_int8 requires contiguous aligned tensors on one "
            "gfx938 device with residual [rows, 4*D] bf16 (D multiple of 1024, "
            "D <= 16384, numel <= 2^31-1, 16B aligned), matching fp32 partial / "
            "squares / scale / base, 16B-aligned bf16 rms_weight [D], valid "
            "finite eps/magnitude scalars, optional 16B-aligned out_bf16 [rows, D], "
            "and round_mode in ('away', 'even')"
        )

    rows, width = residual.shape
    dim = width // 4
    splits = width // 1024
    if out_bf16 is None:
        out_bf16 = residual.new_empty((rows, dim), dtype=torch.bfloat16)
    post = residual.new_empty((rows, 4), dtype=torch.float32)
    out_q = residual.new_empty((rows, dim), dtype=torch.int8)
    out_s = residual.new_empty((rows, 1), dtype=torch.float32)

    if rows:
        round_away = 1 if round_mode == "away" else 0
        with torch.cuda.device(residual.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(residual.device).cuda_stream
            status = fn(
                residual.data_ptr(),
                partial.data_ptr(),
                squares.data_ptr(),
                scale.data_ptr(),
                base.data_ptr(),
                rms_weight.data_ptr(),
                out_bf16.data_ptr(),
                out_q.data_ptr(),
                out_s.data_ptr(),
                post.data_ptr(),
                rows,
                dim,
                splits,
                float(rms_eps),
                float(hc_eps),
                float(magnitude),
                float(rms_norm_eps),
                round_away,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_ihc_finish_rms_quant_int8 failed with HIP status {status}"
                )
    return out_bf16, post, out_q, out_s
