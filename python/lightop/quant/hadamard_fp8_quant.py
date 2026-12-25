# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused Walsh-Hadamard (D=128) + per-row OCP FP8 E4M3FN dynamic quant on gfx938.

Performs an orthonormal 128-wide Walsh-Hadamard rotation (rounded back to BF16)
followed by per-row dynamic FP8 E4M3FN quantization:
  - Unweighted mode (``weights is None``): ``scale = max(absmax, 1e-4) / 448.0``,
    ``q = fp8_e4m3fn(clamp(x_rot * (1 / scale), -448, 448))``.
  - Weighted query mode (``weights is not None``): power-of-2 scale
    ``scale = 2^ceil(log2(max(absmax, 1e-4) / 448.0))``,
    ``q = fp8_e4m3fn(clamp(x_rot / scale, -448, 448))``, and combined row scale
    ``cast_to_weight_dtype(weights * score_scale) * scale``.

Call ``prepare_hadamard_fp8_quant()`` once before CUDA graph capture so JIT
compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path
from typing import Optional, Tuple

import torch

_HADAMARD_DIM = 128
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


def _valid_finite_scalar(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    val = float(value)
    if not math.isfinite(val) or abs(val) > _FP32_MAX:
        return False
    return math.isfinite(ct.c_float(val).value)


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_hadamard_fp8_quant_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("hadamard_fp8_quant requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("hadamard_fp8_quant requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_hadamard_fp8_quant() "
            "before CUDA graph capture"
        )

    from torch.utils.cpp_extension import load

    options = [
        "-O3",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fhip-fp32-correctly-rounded-divide-sqrt",
        "--offload-arch=gfx938",
    ]
    digest = hashlib.sha256(repr((options, torch.version.hip)).encode())
    digest.update(source.read_bytes())
    binary = load(
        name=f"lightop_hadamard_fp8_quant_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_hadamard_fp8_quant_d128
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_hadamard_fp8_quant_prepared() -> bool:
    """Return True once the HIP library has been compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_hadamard_fp8_quant(device=None) -> None:
    """Compile and load the Hadamard+FP8 HIP library before graph capture."""
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("hadamard_fp8_quant requires a HIP device")
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()


def _valid_tensor_base(
    t, device: torch.device, dtypes: Tuple[torch.dtype, ...], align: int
) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
        and t.is_cuda
        and t.device == device
        and t.dtype in dtypes
        and t.is_contiguous()
        and t.data_ptr() % align == 0
    )


def can_use_hadamard_fp8_quant(
    rows: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    score_scale: float = 1.0,
) -> bool:
    if not (
        isinstance(rows, torch.Tensor)
        and rows.is_cuda
        and _is_gfx938_device(rows.device.index)
    ):
        return False
    dev = rows.device
    if not (
        _valid_tensor_base(rows, dev, (torch.bfloat16,), 16)
        and rows.ndim >= 2
        and rows.shape[-1] == _HADAMARD_DIM
        and _valid_finite_scalar(score_scale)
    ):
        return False
    total_rows = rows.numel() // _HADAMARD_DIM
    if total_rows > _MAX_ROWS:
        return False
    if weights is not None:
        if not (
            _valid_tensor_base(weights, dev, (torch.bfloat16, torch.float32), 2)
            and weights.shape == rows.shape[:-1]
        ):
            return False
        if weights.dtype == torch.float32 and weights.data_ptr() % 4 != 0:
            return False
    if torch.is_grad_enabled():
        if rows.requires_grad or (weights is not None and weights.requires_grad):
            return False
    return True


def hadamard_fp8_quant(
    rows: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    score_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(quantized [..., 128] float8_e4m3fn, scales [...] float32)``."""
    if not can_use_hadamard_fp8_quant(rows, weights=weights, score_scale=score_scale):
        raise ValueError(
            "hadamard_fp8_quant requires contiguous 16B-aligned bf16 rows "
            "[..., 128] on gfx938 (<= 2^31-1 rows), optional matching "
            "contiguous bf16/fp32 weights, and a finite score_scale"
        )

    output = torch.empty_like(rows, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows.shape[:-1], device=rows.device, dtype=torch.float32)
    total_rows = rows.numel() // _HADAMARD_DIM
    if total_rows:
        is_query = 1 if weights is not None else 0
        weight_is_f32 = 1 if (weights is not None and weights.dtype == torch.float32) else 0
        w_ptr = weights.data_ptr() if weights is not None else 0
        with torch.cuda.device(rows.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(rows.device).cuda_stream
            status = fn(
                rows.data_ptr(),
                w_ptr,
                output.data_ptr(),
                scales.data_ptr(),
                total_rows,
                is_query,
                weight_is_f32,
                float(score_scale),
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_hadamard_fp8_quant_d128 failed with HIP status {status}"
                )
    return output, scales
