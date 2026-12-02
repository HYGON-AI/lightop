"""Index / reduce helpers ported from custom_ops."""

from __future__ import annotations

from typing import Optional

import torch

from . import op

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def reduce_max(
    x: torch.Tensor,
    *,
    out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
):
    """Row-wise argmax for contiguous 2D CUDA tensors; else torch.max(dim=-1)."""
    if out is not None:
        values, indices = out
        if (
            x.is_cuda
            and x.dim() == 2
            and x.size(1) > 0
            and x.dtype in _FAST_DTYPES
            and values.is_cuda
            and indices.is_cuda
            and values.is_contiguous()
            and indices.is_contiguous()
            and values.device == x.device
            and indices.device == x.device
            and values.dtype == x.dtype
            and indices.dtype == torch.int64
            and values.shape == (x.size(0),)
            and indices.shape == (x.size(0),)
        ):
            op.reduce_max_opt_out(x.contiguous(), values, indices)
            return values, indices
        return torch.max(x, dim=-1, out=out)
    x = x.contiguous()
    if x.is_cuda and x.dim() == 2 and x.size(1) > 0 and x.dtype in _FAST_DTYPES:
        return op.reduce_max_opt(x)
    return torch.max(x, dim=-1)


def reduce_max_out(x: torch.Tensor, values: torch.Tensor, indices: torch.Tensor):
    x = x.contiguous()
    return op.reduce_max_opt_out(x, values, indices)


def reduce_min(
    x: torch.Tensor,
    *,
    out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
):
    if out is not None:
        values, indices = out
        if (
            x.is_cuda
            and x.dim() == 2
            and x.size(1) > 0
            and x.dtype in _FAST_DTYPES
            and values.is_cuda
            and indices.is_cuda
            and values.is_contiguous()
            and indices.is_contiguous()
            and values.device == x.device
            and indices.device == x.device
            and values.dtype == x.dtype
            and indices.dtype == torch.int64
            and values.shape == (x.size(0),)
            and indices.shape == (x.size(0),)
        ):
            op.reduce_min_opt_out(x.contiguous(), values, indices)
            return values, indices
        return torch.min(x, dim=-1, out=out)
    x = x.contiguous()
    if x.is_cuda and x.dim() == 2 and x.size(1) > 0 and x.dtype in _FAST_DTYPES:
        return op.reduce_min_opt(x)
    return torch.min(x, dim=-1)


def reduce_min_out(x: torch.Tensor, values: torch.Tensor, indices: torch.Tensor):
    x = x.contiguous()
    return op.reduce_min_opt_out(x, values, indices)


def index_select(
    src: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    assume_valid: bool = False,
) -> torch.Tensor:
    del assume_valid
    if out is not None:
        if (
            src.is_cuda
            and index.is_cuda
            and out.is_cuda
            and dim == 0
            and src.dim() == 2
            and index.dim() == 1
            and out.dim() == 2
            and out.is_contiguous()
            and src.device == index.device == out.device
            and index.dtype == torch.int64
            and src.dtype == out.dtype
            and src.dtype in _FAST_DTYPES
            and out.shape == (index.size(0), src.size(1))
        ):
            return op.index_select_opt_out(
                src.contiguous(), dim, index.contiguous(), out
            )
        return torch.index_select(src, dim, index, out=out)
    src = src.contiguous()
    index = index.contiguous()
    if (
        src.is_cuda
        and dim == 0
        and src.dim() == 2
        and index.dim() == 1
        and src.dtype in _FAST_DTYPES
    ):
        return op.index_select_opt(src, dim, index)
    return torch.index_select(src, dim, index)


def index_select_out(
    src: torch.Tensor, dim: int, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    return op.index_select_opt_out(src.contiguous(), dim, index.contiguous(), out)


def index_add(
    dst: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    assume_unique: bool = False,
) -> torch.Tensor:
    dst = dst.contiguous()
    src = src.contiguous()
    index = index.contiguous()
    if (
        dst.is_cuda
        and dim == 0
        and dst.dim() == 2
        and src.dim() == 2
        and dst.dtype in _FAST_DTYPES
    ):
        return op.index_add_opt(dst, dim, index, src, assume_unique)
    return dst.index_add(dim, index, src)


def index_add_out(
    dst: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    assume_unique: bool = False,
) -> torch.Tensor:
    return op.index_add_opt_out(
        dst, dim, index.contiguous(), src.contiguous(), assume_unique
    )
