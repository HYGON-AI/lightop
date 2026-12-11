"""RMS normalization for X3 index projections, with FP32 reduction order from PyTorch."""

import torch
from lightop import op


def index_rms(x, eps):
    native = getattr(op, "x3_index_rms", None)
    if native is not None:
        return native(x, eps)
    values = x.float()
    mean = values.square().mean(dim=-1, keepdim=True)
    inverse = (1.0 / torch.sqrt((mean + eps).double())).float()
    return (values * inverse).to(x.dtype)
