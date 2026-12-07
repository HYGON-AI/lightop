# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .. import op as lightop_native


def index_add_(dst, dim, index, src, *, alpha=1, assume_unique=False):
    """Add indexed source rows into ``dst`` in place.

    Set ``assume_unique=True`` when all destination indices are distinct and
    in range. On gfx936 the native path uses aligned contiguous FP32,
    FP16, or BF16 tensors of width 1024 along axis 0, with int64 indices
    and alpha=1. The default uses PyTorch and accepts repeated indices.
    """
    if assume_unique and alpha == 1 and dst.ndim == 2 and dim in (0, -2):
        native = getattr(lightop_native, "try_index_add_unique_gfx936", None)
        if native is not None and native(dst, index, src):
            return dst
    return dst.index_add_(dim, index, src, alpha=alpha)
