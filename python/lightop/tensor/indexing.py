# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from .. import op as lightop_native


def scatter_rows(dst: torch.Tensor, index: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy src rows to dst in place using a 1D int64 destination index.

    ``dst`` and ``src`` are contiguous 2D floating tensors with the same width
    and dtype. All tensors are on the same GPU. Indices outside the destination
    rows are ignored. Duplicate destinations have no defined write order.
    This is an inference operation and the source and destination may not
    overlap.
    """
    return lightop_native.tensor_scatter_rows(dst, index, src)
