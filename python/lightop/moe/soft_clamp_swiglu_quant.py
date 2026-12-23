# SPDX-License-Identifier: Apache-2.0
"""Fused soft-clamp SwiGLU (limit * tanh(x / limit)) + per-token INT8 quant on gfx938.

Supports 16 common MLP / shared-expert / MoE input widths (768..43008, output
widths 384..21504) and arbitrary finite positive ``limit``.

Call ``prepare_soft_clamp_swiglu_quant_int8()`` once before CUDA graph capture
so JIT compilation and library loading happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path

import torch

_FP32_MAX = 3.4028234663852886e38

SUPPORTED_SOFT_CLAMP_SWIGLU_OUTPUT_WIDTHS = frozenset(
    (
        384,
        768,
        1024,
        1344,
        1536,
        2048,
        2688,
        3072,
        4096,
        5376,
        6144,
        8192,
        10752,
        14336,
        16384,
        21504,
    )
)
SUPPORTED_SOFT_CLAMP_SWIGLU_INPUT_WIDTHS = frozenset(
    2 * w for w in SUPPORTED_SOFT_CLAMP_SWIGLU_OUTPUT_WIDTHS
)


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
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_float,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_soft_clamp_swiglu_quant_int8_prepared() -> bool:
    """Return True when the HIP library is already compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_soft_clamp_swiglu_quant_int8() -> None:
    """Compile and load the soft-clamp SwiGLU+INT8 HIP library before graph capture."""
    _launch_fn()


def _valid_limit(limit: float) -> bool:
    if isinstance(limit, bool) or not isinstance(limit, (float, int)):
        return False
    val = float(limit)
    return (
        math.isfinite(val)
        and 0.0 < val <= _FP32_MAX
        and math.isfinite(1.0 / val)
        and (1.0 / val) <= _FP32_MAX
    )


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
        and gate_up.shape[1] in SUPPORTED_SOFT_CLAMP_SWIGLU_INPUT_WIDTHS
        and gate_up.is_cuda
        and _is_gfx938_device(gate_up.device.index)
        and gate_up.dtype == torch.bfloat16
        and gate_up.is_contiguous()
        and gate_up.data_ptr() % 16 == 0
        and _valid_limit(limit)
        and not (torch.is_grad_enabled() and gate_up.requires_grad)
    ):
        return False
    return 0 <= gate_up.shape[0] <= 2**31 - 1


def soft_clamp_swiglu_quant_int8(
    gate_up: torch.Tensor,
    limit: float = 10.0,
):
    """Return (x_q [rows, width//2] int8, scales [rows, 1] float32)."""
    if not can_use_soft_clamp_swiglu_quant_int8(gate_up, limit):
        raise ValueError(
            "soft_clamp_swiglu_quant_int8 requires a contiguous 16-byte-aligned "
            "2D bfloat16 tensor on gfx938 with a supported input width "
            f"{sorted(SUPPORTED_SOFT_CLAMP_SWIGLU_INPUT_WIDTHS)} and finite positive limit"
        )
    rows = gate_up.shape[0]
    out_width = gate_up.shape[1] // 2
    lim = float(limit)
    inv_lim = 1.0 / lim
    x_q = torch.empty((rows, out_width), device=gate_up.device, dtype=torch.int8)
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
                out_width,
                lim,
                inv_lim,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_soft_clamp_swiglu_quant_int8 failed with HIP status {status}"
                )
    return x_q, scales
