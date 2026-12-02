# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from .. import op as lightop_native


def log(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Elementwise natural logarithm, optionally writing into ``out``.

    Contiguous, aligned BF16 inference tensors on gfx936 use a native path
    between 8192 and 524288 elements. A supplied output must be aligned
    and contiguous with the same shape, dtype, and device for this path.
    Other calls use :func:`torch.log`.
    """
    native_log = getattr(lightop_native, "tensor_log", None)
    if native_log is not None and type(x) is torch.Tensor and (out is None or type(out) is torch.Tensor):
        return native_log(x, out)
    return torch.log(x, out=out)
