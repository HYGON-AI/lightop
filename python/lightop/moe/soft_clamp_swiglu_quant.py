# SPDX-License-Identifier: Apache-2.0
"""Fused 6144-wide soft-clamp SwiGLU (limit=10.0) + per-token INT8 quant on gfx938.

Call ``prepare_soft_clamp_swiglu_quant_int8()`` once before CUDA graph capture
so JIT compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
from pathlib import Path

import torch


@functools.cache
def _is_gfx938_device(device_index: int) -> bool:
    if not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


@functools.cache
def _launch_fn():
    source = Path(__file__).with_name("_soft_clamp_swiglu_quant_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("soft_clamp_swiglu_quant_int8 requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("soft_clamp_swiglu_quant_int8 requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_soft_clamp_swiglu_quant_int8() "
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
        name=f"lightop_soft_clamp_swiglu_quant_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_soft_clamp_swiglu_quant_int8
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def is_soft_clamp_swiglu_quant_int8_prepared() -> bool:
    """Return True when the HIP library is already compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_soft_clamp_swiglu_quant_int8() -> None:
    """Compile and load the soft-clamp SwiGLU+INT8 HIP library before graph capture."""
    _launch_fn()


def can_use_soft_clamp_swiglu_quant_int8(
    gate_up: torch.Tensor,
    limit: float = 10.0,
) -> bool:
    if not (
        isinstance(gate_up, torch.Tensor)
        and gate_up.layout == torch.strided
        and not gate_up.is_nested
        and not gate_up.is_neg()
        and gate_up.ndim == 2
        and gate_up.shape[1] == 6144
        and gate_up.is_cuda
        and _is_gfx938_device(gate_up.device.index)
        and gate_up.dtype == torch.bfloat16
        and gate_up.is_contiguous()
        and gate_up.data_ptr() % 16 == 0
        and isinstance(limit, (float, int))
        and not isinstance(limit, bool)
        and float(limit) == 10.0
        and not (torch.is_grad_enabled() and gate_up.requires_grad)
    ):
        return False
    return 0 <= gate_up.shape[0] <= 2**31 - 1


def soft_clamp_swiglu_quant_int8(
    gate_up: torch.Tensor,
    limit: float = 10.0,
):
    """Return (x_q [rows, 3072] int8, scales [rows, 1] float32)."""
    if not can_use_soft_clamp_swiglu_quant_int8(gate_up, limit):
        raise ValueError(
            "soft_clamp_swiglu_quant_int8 requires a contiguous 16-byte-aligned "
            "2D bfloat16 tensor on gfx938 with shape [rows, 6144] and limit == 10.0"
        )
    rows = gate_up.shape[0]
    x_q = torch.empty((rows, 3072), device=gate_up.device, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=gate_up.device, dtype=torch.float32)
    if rows:
        with torch.cuda.device(gate_up.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(gate_up.device).cuda_stream
            status = fn(
                gate_up.data_ptr(),
                x_q.data_ptr(),
                scales.data_ptr(),
                rows,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_soft_clamp_swiglu_quant_int8 failed with HIP status {status}"
                )
    return x_q, scales
