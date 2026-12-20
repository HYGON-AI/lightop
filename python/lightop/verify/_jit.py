# SPDX-License-Identifier: Apache-2.0
"""Shared metadata checks and lazy HIP loading for gfx938 inference."""

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch

SRC = Path(__file__).with_name("csrc")
PTR = ct.c_void_p
INT = ct.c_int


def gfx938(t):
    if not (torch.version.hip and isinstance(t, torch.Tensor) and t.is_cuda):
        return False
    props = torch.cuda.get_device_properties(t.device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"


def tensor(t, device, dtype, shape, align=1, *, dense=True):
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_nested
        and t.device == device
        and t.dtype == dtype
        and t.shape == shape
        and not t.is_neg()
        and (not dense or t.is_contiguous())
        and t.data_ptr() % align == 0
    )


@cache
def library(source, headers=(), flags=()):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("LightOp verification requires a HIP device")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        raise RuntimeError("LightOp verification requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"Warm up {source.name} before graph capture")
    from torch.utils.cpp_extension import load

    options = [
        "-O3",
        "-fno-fast-math",
        "-ffp-contract=off",
        "--offload-arch=gfx938",
        *flags,
    ]
    digest = hashlib.sha256(repr((options, torch.version.hip)).encode())
    for path in (source, *headers):
        digest.update(path.read_bytes())
    binary = load(
        name=f"lightop_{source.stem}_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    return ct.CDLL(binary)


def bind(lib, symbol, args):
    launch = getattr(lib, symbol)
    launch.argtypes = [*args, PTR]  # hipStream_t
    launch.restype = INT
    return launch


def launch(fn, *args):
    status = fn(*args, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"{fn.__name__} failed with HIP status {status}")
