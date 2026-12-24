# SPDX-License-Identifier: Apache-2.0
"""FP32 sigmoid + bias + stable TopK (E=576, K=8) + optional renormalize on gfx938.

Parity guarantees against ``torch.sort(logits.float().sigmoid() + bias, dim=-1,
descending=True, stable=True)``:
- Expert IDs and unnormalized weights (``renormalize=False``) are bit-exact
  across BF16/FP16/FP32 inputs, ties, NaN-first ordering, and ``+/-Inf``.
- With ``renormalize=True``, selected weights are summed sequentially in TopK
  order (``sel=0..7``) rather than ``torch.sum``'s reduction tree, verified
  within ``rtol=1e-6, atol=1e-7`` against ``torch.sum``.

Call ``prepare_stable_sigmoid_topk()`` once before CUDA graph capture so JIT
compilation and library loading happen outside capture.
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
    source = Path(__file__).with_name("_stable_sigmoid_topk_hip.hip")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("stable_sigmoid_topk requires a HIP device")
    if not _is_gfx938_device(torch.cuda.current_device()):
        raise RuntimeError("stable_sigmoid_topk requires gfx938")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up {source.name} via prepare_stable_sigmoid_topk() "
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
        name=f"lightop_stable_sigmoid_topk_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_include_paths=[str(source.parent)],
        extra_cuda_cflags=options,
        with_cuda=True,
        is_python_module=False,
    )
    fn = ct.CDLL(binary).launch_stable_sigmoid_topk
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def is_stable_sigmoid_topk_prepared() -> bool:
    """Return True when the HIP library is already compiled and loaded."""
    return _launch_fn.cache_info().currsize > 0


def prepare_stable_sigmoid_topk() -> None:
    """Compile and load the stable sigmoid TopK HIP library before graph capture."""
    _launch_fn()


def can_use_stable_sigmoid_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 8,
) -> bool:
    if not (
        isinstance(logits, torch.Tensor)
        and isinstance(bias, torch.Tensor)
        and logits.layout == torch.strided
        and bias.layout == torch.strided
        and not logits.is_nested
        and not bias.is_nested
        and not logits.is_neg()
        and not bias.is_neg()
        and logits.ndim == 2
        and logits.shape[1] == 576
        and isinstance(topk, int)
        and not isinstance(topk, bool)
        and topk == 8
        and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and logits.is_cuda
        and _is_gfx938_device(logits.device.index)
        and logits.is_contiguous()
        and bias.shape == (576,)
        and bias.dtype == torch.float32
        and bias.device == logits.device
        and bias.is_contiguous()
        and not (
            torch.is_grad_enabled() and (logits.requires_grad or bias.requires_grad)
        )
    ):
        return False
    return 0 <= logits.shape[0] <= 2**31 - 1


def stable_sigmoid_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 8,
    *,
    renormalize: bool = False,
):
    """Return (weights [rows, 8] float32, ids [rows, 8] int32)."""
    if not can_use_stable_sigmoid_topk(logits, bias, topk):
        raise ValueError(
            "stable_sigmoid_topk requires contiguous 2D bf16/fp16/fp32 "
            "logits [rows, 576] and contiguous fp32 bias [576] on one gfx938 "
            "device with topk == 8"
        )
    rows = logits.shape[0]
    dtype_code = (
        0
        if logits.dtype == torch.bfloat16
        else (1 if logits.dtype == torch.float16 else 2)
    )
    weights = torch.empty((rows, topk), device=logits.device, dtype=torch.float32)
    ids = torch.empty((rows, topk), device=logits.device, dtype=torch.int32)
    if rows:
        with torch.cuda.device(logits.device):
            fn = _launch_fn()
            stream = torch.cuda.current_stream(logits.device).cuda_stream
            status = fn(
                logits.data_ptr(),
                bias.data_ptr(),
                weights.data_ptr(),
                ids.data_ptr(),
                rows,
                dtype_code,
                1 if renormalize else 0,
                stream,
            )
            if status != 0:
                raise RuntimeError(
                    f"launch_stable_sigmoid_topk failed with HIP status {status}"
                )
    return weights, ids
