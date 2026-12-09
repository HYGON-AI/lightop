# SPDX-License-Identifier: Apache-2.0
"""Finite-only Top1024 selection with deterministic ties and explicit padding."""

import torch

from .. import op
from ..norm.glm_xt_ihc import _gfx938


def glm_xt_top1024(scores, lengths, *, native=False):
    """Return INT32 [rows,1024], descending score then ascending logical ID.

    Nonfinite scores are excluded; IDs outside each clamped causal length are
    excluded; fewer than 1024 finite candidates are padded with -1. Native HIP
    is opt-in, gfx938-only, with physical row strides 51264/65600/66048. A 66048
    row has 65536 logical columns, so its padding is never selectable.
    """
    if scores.ndim != 2 or scores.dtype != torch.float32:
        raise ValueError("scores must be FP32 [rows,width]")
    rows, columns = scores.shape
    if lengths.shape != (rows,) or lengths.dtype != torch.int32:
        raise ValueError("lengths must be INT32 [rows]")
    if scores.device != lengths.device:
        raise ValueError("scores and lengths must share one device")
    if not rows:
        return lengths.new_empty((0, 1024))
    width = scores.stride(0)
    layout = scores.stride(1) == 1 and (
        (width in (51264, 65600) and columns == width)
        or (width == 66048 and columns in (65536, 66048))
    )
    if (
        native
        and layout
        and scores.is_cuda
        and rows <= 32767
        and rows * width <= 2147483647
        and scores.data_ptr() % 32 == 0
        and lengths.is_contiguous()
        and not (torch.is_grad_enabled() and scores.requires_grad)
        and _gfx938(scores.device)
    ):
        fn = getattr(op, "glm_xt_top1024", None)
        if fn is None:
            raise RuntimeError("rebuild LightOp to enable GLM-XT native Top1024")
        return fn(scores, lengths)
    # Padding is part of the score format, not of the current memory strides.
    # Expanding/transposing a padded row must not make its scratch columns valid.
    logical = 65536 if columns == 66048 else columns
    visible = scores[:, :logical]
    valid = torch.isfinite(visible) & (
        torch.arange(logical, device=scores.device)[None] < lengths[:, None]
    )
    order = visible.masked_fill(~valid, -float("inf")).argsort(
        dim=-1, descending=True, stable=True
    )[:, :1024]
    ids = order.to(torch.int32).masked_fill(~valid.gather(1, order), -1)
    if logical < 1024:
        ids = torch.nn.functional.pad(ids, (0, 1024 - logical), value=-1)
    return ids
