# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from .. import op as lightop_native


def index_select(x, dim, index, *, out=None, assume_valid=False):
    """Select rows. Set ``assume_valid`` for known in-range indices.

    The native gfx936 path applies to aligned contiguous BF16 input along
    axis 0, with width 1024 and 1024 int64 indices. Other calls use PyTorch.
    """
    native = getattr(lightop_native, "tensor_index_select", None)
    if (native is not None and type(x) is torch.Tensor and type(index) is torch.Tensor
            and isinstance(dim, int) and (out is None or type(out) is torch.Tensor)):
        return native(x, dim, index, out, assume_valid)
    return torch.index_select(x, dim, index, out=out)


def embedding(dst, index, weight):
    """Copy embedding rows into ``dst`` using 1D in-range indices.

    On gfx936 the native path applies to aligned FP16 weight and destination
    tensors with width 1024 and 4096 int64 indices. Other calls use PyTorch.
    """
    native = getattr(lightop_native, "tensor_embedding", None)
    if native is not None and type(dst) is torch.Tensor and type(index) is torch.Tensor and type(weight) is torch.Tensor:
        return native(dst, index, weight)
    return torch.index_select(weight, 0, index, out=dst)


def gather_rows(dst, index, src):
    """Gather whole rows into ``dst`` using 1D in-range indices."""
    native = getattr(lightop_native, "tensor_gather_rows_out", None)
    if native is not None and type(dst) is torch.Tensor and type(index) is torch.Tensor and type(src) is torch.Tensor:
        return native(dst, index, src)
    return torch.index_select(src, 0, index, out=dst)
