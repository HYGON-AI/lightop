# SPDX-License-Identifier: Apache-2.0
"""Self-contained JIT HIP launcher for wide BF16 per-token INT8 quantization on gfx938."""

import ctypes as ct
import functools
import hashlib
from pathlib import Path

import torch

SUPPORTED_WIDE_BF16_WIDTHS = frozenset(
    (
        1280,
        1536,
        1792,
        2048,
        2688,
        3072,
        4096,
        4608,
        5376,
        6144,
        7168,
        12288,
        14336,
        16384,
    )
)


@functools.cache
def _is_gfx938_device(device_index: int) -> bool:
    if not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


def is_gfx938(t: torch.Tensor) -> bool:
    return isinstance(t, torch.Tensor) and t.is_cuda and _is_gfx938_device(t.device.index)


@functools.cache
def _launch_fn():
    source = Path(__file__).with_suffix(".hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Wide BF16 per-token INT8 HIP kernel requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("Wide BF16 per-token INT8 HIP kernel requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_per_token_quant_int8_wide_hip() "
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
        name=f"lightop_per_token_int8_wide_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    lib = ct.CDLL(binary)
    fn = lib.launch_per_token_quant_int8_bf16_wide
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_wide_hip_int8_prepared() -> bool:
    """Return True when the wide BF16 per-token INT8 HIP library is already loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_per_token_quant_int8_wide_hip() -> None:
    """Compile and load the wide BF16 per-token INT8 HIP library before graph capture."""
    _launch_fn()


def can_use_wide_hip_int8(x: torch.Tensor) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and x.layout == torch.strided
        and not x.is_nested
        and not x.is_neg()
        and x.ndim >= 2
        and is_gfx938(x)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[-1] in SUPPORTED_WIDE_BF16_WIDTHS
        and x.data_ptr() % 16 == 0
        and not (torch.is_grad_enabled() and x.requires_grad)
    ):
        return False
    rows = x.numel() // x.shape[-1]
    return 0 <= rows <= 2**31 - 1


def per_token_quant_int8_wide_hip(x: torch.Tensor):
    if not can_use_wide_hip_int8(x):
        raise ValueError(
            "per_token_quant_int8_wide_hip requires a contiguous 16-byte-aligned "
            "bfloat16 tensor on gfx938 with ndim >= 2 and last dim in "
            f"{sorted(SUPPORTED_WIDE_BF16_WIDTHS)}"
        )
    width = x.shape[-1]
    rows = x.numel() // width
    x_q = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(x.shape[:-1] + (1,), device=x.device, dtype=torch.float32)
    if rows:
        with torch.cuda.device(x.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(x.device).cuda_stream
            status = fn(
                x.data_ptr(),
                x_q.data_ptr(),
                scales.data_ptr(),
                rows,
                width,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_per_token_quant_int8_bf16_wide failed with HIP status {status}"
                )
    return x_q, scales
