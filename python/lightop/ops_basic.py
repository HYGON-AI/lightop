"""Standalone elementwise activation and natural-log wrappers.

GELU and SiLU do not add new device math: they call the ``gelu_kernel``,
``gelu_tanh_kernel`` and ``silu_kernel`` functors already used by the gated
``gelu_and_mul_opt``, ``gelu_tanh_and_mul_opt`` and ``silu_and_mul_opt``
operators in ``csrc/kernels/activation_kernels_opt.cu``.

``log`` is a genuinely new operator. LightOp previously had no elementwise
natural-log entry: ``mqa_logits`` is an attention kernel and
``fuse_logsoftmax`` is a softmax epilogue, so neither is a general
``torch.log`` implementation. The CUDA fast path is implemented in
``csrc/kernels/log_opt.cu``; other devices/dtypes fall back to ``torch.log``.
"""

from __future__ import annotations

from typing import Optional

import torch

from . import op

__all__ = [
    "gelu",
    "gelu_out",
    "silu",
    "silu_out",
    "log",
    "log_out",
    "embedding",
    "gather",
    "scatter",
]

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _can_use_fast_out(x: torch.Tensor, out: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and out.is_cuda
        and out.is_contiguous()
        and x.device == out.device
        and x.dtype == out.dtype
        and x.shape == out.shape
        and x.dtype in _FAST_DTYPES
    )


def gelu(
    x: torch.Tensor,
    approximate: str = "none",
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is not None:
        if _can_use_fast_out(x, out) and approximate in ("none", "tanh"):
            return op.gelu_opt_out(x.contiguous(), out, approximate)
        return torch.ops.aten.gelu.out(x, approximate=approximate, out=out)
    x = x.contiguous()
    if x.is_cuda and x.dtype in _FAST_DTYPES:
        return op.gelu_opt(x, approximate)
    return torch.nn.functional.gelu(x, approximate=approximate)


def gelu_out(
    x: torch.Tensor, out: torch.Tensor, approximate: str = "none"
) -> torch.Tensor:
    x = x.contiguous()
    return op.gelu_opt_out(x, out, approximate)


def silu(
    x: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is not None:
        if _can_use_fast_out(x, out):
            return op.silu_opt_out(x.contiguous(), out)
        return torch.ops.aten.silu.out(x, out=out)
    x = x.contiguous()
    if x.is_cuda and x.dtype in _FAST_DTYPES:
        return op.silu_opt(x)
    return torch.nn.functional.silu(x)


def silu_out(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    return op.silu_opt_out(x, out)


def log(
    x: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is not None:
        if _can_use_fast_out(x, out):
            return op.log_opt_out(x.contiguous(), out)
        return torch.log(x, out=out)
    x = x.contiguous()
    if x.is_cuda and x.dtype in _FAST_DTYPES:
        return op.log_opt(x)
    return torch.log(x)


def log_out(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    return op.log_opt_out(x, out)


def embedding(dst: torch.Tensor, index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Gather rows: dst[i] = weight[index[i]]. Writes into preallocated dst."""
    return op.embedding_opt(dst, index.contiguous(), weight)


def gather(
    dst: torch.Tensor, index: torch.Tensor, src: torch.Tensor, special: bool = False
) -> torch.Tensor:
    """dst[r,c] = src[index[r,c], c] (or row-broadcast when special=True)."""
    return op.gather_opt(dst, index, src, special)


def scatter(
    dst: torch.Tensor, index: torch.Tensor, src: torch.Tensor, special: bool = False
) -> torch.Tensor:
    return op.scatter_opt(dst, index, src, special)
