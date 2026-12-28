# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""RMS normalization for index projections, with FP32 reduction order from PyTorch."""

import torch
from lightop import op


def index_rms(x, eps):
    native = getattr(op, "exact_rms_norm", None)
    if native is not None:
        return native(x, eps)
    values = x.float()
    mean = values.square().mean(dim=-1, keepdim=True)
    inverse = (1.0 / torch.sqrt((mean + eps).double())).float()
    return (values * inverse).to(x.dtype)
