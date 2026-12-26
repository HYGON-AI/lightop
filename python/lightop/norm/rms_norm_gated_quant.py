# SPDX-License-Identifier: Apache-2.0
"""Fused KDA RMSNorm(head_dim=128) + sigmoid gate + per-token INT8 quant on gfx938.

Call ``prepare_rms_norm_gated_sigmoid_quant_int8()`` once before CUDA graph capture
so JIT compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path
from typing import Optional

import torch

SUPPORTED_KDA_HEADS = frozenset((12, 24, 48, 96))


@functools.cache
def _is_gfx938_device(device_index: int) -> bool:
    if not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


@functools.cache
def _load_lib():
    source = Path(__file__).with_name("_rms_norm_gated_quant_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError(
            "rms_norm_gated_sigmoid_quant_int8 requires a HIP device"
        )
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("rms_norm_gated_sigmoid_quant_int8 requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_rms_norm_gated_sigmoid_quant_int8() "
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
        name=f"lightop_rms_norm_gated_quant_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    return ct.CDLL(binary)


@functools.cache
def _launch_fn():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Warm up _rms_norm_gated_quant_hip.hip via "
            "prepare_rms_norm_gated_sigmoid_quant_int8() before CUDA graph capture"
        )
    lib = _load_lib()
    fn = lib.launch_rms_norm_gated_sigmoid_quant_int8
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


@functools.cache
def _launch_cp_rank_major_fn():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Warm up _rms_norm_gated_quant_hip.hip via "
            "prepare_rms_norm_gated_sigmoid_quant_int8() before CUDA graph capture"
        )
    lib = _load_lib()
    fn = lib.launch_rms_norm_gated_sigmoid_quant_int8_cp_rank_major
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def prepare_rms_norm_gated_sigmoid_quant_int8() -> None:
    """Compile and load the KDA fused RMSNorm+sigmoid+INT8 HIP library before graph capture."""
    _launch_fn()
    _launch_cp_rank_major_fn()


def _resolve_cp_padded_rows(
    rows: int, cp_size: int, padded_rows: Optional[int]
) -> Optional[int]:
    if not (isinstance(cp_size, int) and not isinstance(cp_size, bool) and cp_size >= 1):
        return None
    if padded_rows is None:
        if cp_size == 1:
            return rows
        return ((rows + cp_size - 1) // cp_size) * cp_size
    if not (
        isinstance(padded_rows, int)
        and not isinstance(padded_rows, bool)
        and padded_rows >= rows
        and padded_rows % cp_size == 0
        and 0 <= padded_rows <= 2**31 - 1
    ):
        return None
    return padded_rows


def can_use_rms_norm_gated_sigmoid_quant_int8(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    mode: int = 1,
    cp_size: int = 1,
    padded_rows: Optional[int] = None,
) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and x.layout == torch.strided
        and gate.layout == torch.strided
        and weight.layout == torch.strided
        and not x.is_nested
        and not gate.is_nested
        and not weight.is_nested
        and not x.is_neg()
        and not gate.is_neg()
        and not weight.is_neg()
        and x.is_cuda
        and _is_gfx938_device(x.device.index)
        and gate.device == x.device
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and gate.is_contiguous()
        and weight.is_contiguous()
        and x.ndim in (3, 4)
        and x.shape[-1] == 128
        and x.shape[-2] in SUPPORTED_KDA_HEADS
        and gate.shape[-2:] == x.shape[-2:]
        and gate.numel() == x.numel()
        and weight.shape == (128,)
        and isinstance(eps, (float, int))
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0
        and isinstance(mode, int)
        and not isinstance(mode, bool)
        and (mode in (0, 1) or (mode in (2, 4) and x.shape[-2] == 12))
        and x.data_ptr() % 16 == 0
        and gate.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or gate.requires_grad or weight.requires_grad)
        )
    ):
        return False
    rows = x.numel() // (x.shape[-2] * 128)
    if not (0 <= rows <= 2**31 - 1):
        return False
    resolved = _resolve_cp_padded_rows(rows, cp_size, padded_rows)
    return resolved is not None and 0 <= resolved <= 2**31 - 1


def rms_norm_gated_sigmoid_quant_int8(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    mode: int = 1,
    cp_size: int = 1,
    padded_rows: Optional[int] = None,
):
    """Return (x_q [out_rows, heads*128] int8, scales [out_rows, 1] float32).

    When ``cp_size > 1`` (or ``padded_rows > rows``), rows are written directly
    in interleave-CP rank-major order ``dst = (s % cp_size) * (padded_rows // cp_size) + (s // cp_size)``
    with padding rows ``s in [rows, padded_rows)`` zeroed in both ``x_q`` and ``scales``.
    """
    if not can_use_rms_norm_gated_sigmoid_quant_int8(
        x,
        gate,
        weight,
        eps,
        mode=mode,
        cp_size=cp_size,
        padded_rows=padded_rows,
    ):
        raise ValueError(
            "rms_norm_gated_sigmoid_quant_int8 requires contiguous 16-byte-aligned "
            "bfloat16 tensors on one gfx938 device with x.ndim in (3, 4), "
            f"x.shape[-2] in {sorted(SUPPORTED_KDA_HEADS)}, x.shape[-1] == 128, "
            "matching gate shape/numel, weight.shape == (128,), finite eps > 0, "
            "mode in (0, 1) (or 2, 4 when heads == 12), cp_size >= 1, and "
            "padded_rows >= rows divisible by cp_size"
        )
    heads = x.shape[-2]
    width = heads * 128
    rows = x.numel() // width
    out_rows = _resolve_cp_padded_rows(rows, cp_size, padded_rows)
    assert out_rows is not None
    use_cp_rank_major = cp_size > 1 or out_rows != rows
    x_q = torch.empty((out_rows, width), device=x.device, dtype=torch.int8)
    scales = torch.empty((out_rows, 1), device=x.device, dtype=torch.float32)
    if out_rows:
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device).cuda_stream
            if use_cp_rank_major:
                fn = _launch_cp_rank_major_fn()
                status = fn(
                    x.data_ptr(),
                    gate.data_ptr(),
                    weight.data_ptr(),
                    x_q.data_ptr(),
                    scales.data_ptr(),
                    rows,
                    out_rows,
                    cp_size,
                    heads,
                    mode,
                    float(eps),
                    stream,
                )
            else:
                fn = _launch_fn()
                status = fn(
                    x.data_ptr(),
                    gate.data_ptr(),
                    weight.data_ptr(),
                    x_q.data_ptr(),
                    scales.data_ptr(),
                    rows,
                    heads,
                    mode,
                    float(eps),
                    stream,
                )
            if status != 0:
                raise RuntimeError(
                    f"launch_rms_norm_gated_sigmoid_quant_int8 failed with HIP status {status}"
                )
    return x_q, scales
