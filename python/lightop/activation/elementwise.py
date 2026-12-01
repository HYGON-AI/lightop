# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from .. import op as lightop_native


def gelu(x, approximate="none", *, out=None):
    """Apply elementwise GELU, optionally writing into ``out``.

    On gfx936 the native path applies to aligned contiguous FP32, FP16, and
    BF16 input and output buffers with 8192 to 131072 elements, using
    ``approximate="none"``. Other calls use PyTorch GELU.
    """
    native = getattr(lightop_native, "activation_gelu", None)
    if native is not None and type(x) is torch.Tensor and (out is None or type(out) is torch.Tensor):
        return native(x, approximate, out)
    if out is None:
        return torch.nn.functional.gelu(x, approximate=approximate)
    return torch.ops.aten.gelu.out(x, approximate=approximate, out=out)


def silu(x, *, out=None):
    """Apply elementwise SiLU, optionally writing into ``out``.

    On gfx936 the native path applies to aligned contiguous FP32, FP16, and
    BF16 input and output buffers with 8192 to 131072 elements. Other calls
    use PyTorch SiLU.
    """
    native = getattr(lightop_native, "activation_silu", None)
    if native is not None and type(x) is torch.Tensor and (out is None or type(out) is torch.Tensor):
        return native(x, out)
    if out is None:
        return torch.nn.functional.silu(x)
    return torch.ops.aten.silu.out(x, out=out)
