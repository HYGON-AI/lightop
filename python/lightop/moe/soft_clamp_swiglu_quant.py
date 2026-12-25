# SPDX-License-Identifier: Apache-2.0
"""Bit-exact BF16 LUT soft-clamp SwiGLU (limit * tanh(x / limit)) + per-token INT8 quant on gfx938.

Supports 16 common MLP / shared-expert / MoE input widths (768..43008, output
widths 384..21504), arbitrary finite positive ``limit``, optional ``round_mode``
(``"even"`` ties-to-even default, or ``"away"`` ties-away-from-zero), and
optional caller-supplied ``luts=(gate_lut, up_lut)`` FP32 ``[65536]`` tables.

Call ``prepare_soft_clamp_swiglu_quant_int8(limit=10.0, device=...)`` once
before CUDA graph capture so JIT compilation, library loading, and LUT
materialization happen outside capture.
"""

import ctypes as ct
import functools
import hashlib
import math
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_FP32_MAX = 3.4028234663852886e38
_VALID_ROUND_MODES = ("even", "away")
_VALID_ACTIVATION_MODES = ("tanh", "w4a8_triton")
_LUT_CACHE: dict[tuple[int, float], tuple[torch.Tensor, torch.Tensor]] = {}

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


def _resolve_device_index(device=None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"Expected a CUDA/HIP device, got {device!r}")
    return torch.cuda.current_device() if dev.index is None else dev.index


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


def _valid_luts(luts, device: torch.device) -> bool:
    if luts is None:
        return True
    if not isinstance(luts, tuple) or len(luts) != 2:
        return False
    for t in luts:
        if not (
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and not t.is_nested
            and not t.is_neg()
            and t.shape == (65536,)
            and t.dtype == torch.float32
            and t.device == device
            and t.is_contiguous()
            and not (torch.is_grad_enabled() and t.requires_grad)
        ):
            return False
    return True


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
    lib = ct.CDLL(binary)
    fn_lut = lib.launch_soft_clamp_swiglu_quant_int8
    fn_lut.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    fn_lut.restype = ct.c_int

    fn_w4a8 = lib.launch_soft_clamp_swiglu_quant_int8_w4a8
    fn_w4a8.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_float,
        ct.c_int,
        ct.c_void_p,
    ]
    fn_w4a8.restype = ct.c_int
    return fn_lut, fn_w4a8


def _get_luts(device_index: int, lim: float) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device_index, lim)
    tables = _LUT_CACHE.get(key)
    if tables is not None:
        return tables
    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Warm up soft_clamp_swiglu_quant_int8 LUT for limit={lim} on "
                f"cuda:{device_index} via prepare_soft_clamp_swiglu_quant_int8("
                f"limit={lim}, device=...) before CUDA graph capture"
            )
        with torch.no_grad():
            bits = torch.arange(
                65536, device=f"cuda:{device_index}", dtype=torch.int32
            ).to(torch.uint16)
            raw = bits.view(torch.bfloat16).float()
            up_lut = (lim * torch.tanh(raw / lim)).contiguous()
            gate_lut = F.silu(up_lut).contiguous()
            torch.cuda.current_stream(device_index).synchronize()
    tables = (gate_lut, up_lut)
    _LUT_CACHE[key] = tables
    return tables


def is_soft_clamp_swiglu_quant_int8_prepared(
    limit: float = 10.0,
    device=None,
    *,
    activation_mode: str = "tanh",
) -> bool:
    """Return True when the HIP library (and LUT if needed) are ready."""
    if (
        _launch_fn.cache_info().currsize <= 0
        or not _valid_limit(limit)
        or activation_mode not in _VALID_ACTIVATION_MODES
    ):
        return False
    if not (torch.version.hip and torch.cuda.is_available()):
        return False
    try:
        dev_idx = _resolve_device_index(device)
    except ValueError:
        return False
    if activation_mode == "w4a8_triton":
        return True
    return (dev_idx, float(limit)) in _LUT_CACHE


def prepare_soft_clamp_swiglu_quant_int8(
    limit: float = 10.0,
    device=None,
    *,
    activation_mode: str = "tanh",
) -> None:
    """Compile/load the HIP library (and materialize BF16 LUT for 'tanh') before capture."""
    if not _valid_limit(limit):
        raise ValueError(f"limit must be a finite positive float, got {limit!r}")
    if activation_mode not in _VALID_ACTIVATION_MODES:
        raise ValueError(
            f"activation_mode must be in {_VALID_ACTIVATION_MODES}, got {activation_mode!r}"
        )
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _launch_fn()
        if activation_mode == "tanh":
            _get_luts(dev_idx, float(limit))


def can_use_soft_clamp_swiglu_quant_int8(
    gate_up: torch.Tensor,
    limit: float = 10.0,
    *,
    round_mode: str = "even",
    luts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    activation_mode: str = "tanh",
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
        and round_mode in _VALID_ROUND_MODES
        and activation_mode in _VALID_ACTIVATION_MODES
        and (luts is None if activation_mode == "w4a8_triton" else _valid_luts(luts, gate_up.device))
        and not (torch.is_grad_enabled() and gate_up.requires_grad)
    ):
        return False
    return 0 <= gate_up.shape[0] <= 2**31 - 1


def soft_clamp_swiglu_quant_int8(
    gate_up: torch.Tensor,
    limit: float = 10.0,
    *,
    round_mode: str = "even",
    luts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    activation_mode: str = "tanh",
):
    """Return (x_q [rows, width//2] int8, scales [rows, 1] float32)."""
    if not can_use_soft_clamp_swiglu_quant_int8(
        gate_up,
        limit,
        round_mode=round_mode,
        luts=luts,
        activation_mode=activation_mode,
    ):
        raise ValueError(
            "soft_clamp_swiglu_quant_int8 requires a contiguous 16-byte-aligned "
            "2D bfloat16 tensor on gfx938 with a supported input width "
            f"{sorted(SUPPORTED_SOFT_CLAMP_SWIGLU_INPUT_WIDTHS)}, finite positive "
            "limit, round_mode in ('even', 'away'), activation_mode in "
            "('tanh', 'w4a8_triton'), and optional fp32 [65536] luts (tanh only)"
        )
    rows = gate_up.shape[0]
    out_width = gate_up.shape[1] // 2
    lim = float(limit)
    round_away = 1 if round_mode == "away" else 0
    x_q = torch.empty((rows, out_width), device=gate_up.device, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=gate_up.device, dtype=torch.float32)
    if rows:
        with torch.cuda.device(gate_up.device):
            fn_lut, fn_w4a8 = _launch_fn()
            stream = torch.cuda.current_stream(gate_up.device).cuda_stream
            if activation_mode == "w4a8_triton":
                status = fn_w4a8(
                    gate_up.data_ptr(),
                    x_q.data_ptr(),
                    scales.data_ptr(),
                    rows,
                    out_width,
                    lim,
                    1.0 / lim,
                    round_away,
                    stream,
                )
            else:
                gate_lut, up_lut = (
                    luts if luts is not None else _get_luts(gate_up.device.index, lim)
                )
                status = fn_lut(
                    gate_up.data_ptr(),
                    gate_lut.data_ptr(),
                    up_lut.data_ptr(),
                    x_q.data_ptr(),
                    scales.data_ptr(),
                    rows,
                    out_width,
                    round_away,
                    stream,
                )
            if status != 0:
                raise RuntimeError(
                    f"launch_soft_clamp_swiglu_quant_int8 failed with HIP status {status}"
                )
    return x_q, scales
