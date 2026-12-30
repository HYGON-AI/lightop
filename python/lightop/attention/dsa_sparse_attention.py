# SPDX-License-Identifier: Apache-2.0
"""Sparse attention over packed FP8 KV regions."""

import torch

from .. import op
from ..utils import check_gfx938_device


def dsa_sparse_attention(q, k, v, ids, counts, lens, splits, softmax_scale):
    """Attend to 8-token regions and return BF16 output and FP32 log-sum-exp.

    The caller supplies valid region IDs, counts and lengths. K and V are
    views of interleaved FP8 storage with shape [regions, 2, 3072].
    """
    if q.ndim != 3 or q.shape[1:] != (16, 192) or q.dtype != torch.bfloat16:
        raise ValueError("q must be BF16 with shape [M, 16, 192]")
    m = q.size(0)
    if not 8 <= m < 1024:
        raise ValueError("Sparse attention requires 8 <= M < 1024")
    if ids.shape != (m, 513) or ids.dtype != torch.int64:
        raise ValueError("ids must be INT64 with shape [M, 513]")
    if any(t.numel() != m or t.dtype != torch.int32 for t in (counts, lens)):
        raise ValueError("counts and lens must each contain M INT32 values")
    if (
        k.shape != v.shape
        or not k.numel()
        or k.shape[1:] != (3072,)
        or any(t.dtype != torch.float8_e4m3fn or t.stride() != (6144, 1) for t in (k, v))
    ):
        raise ValueError("k and v must be FP8 E4M3FN [regions, 3072] with strides (6144, 1)")
    if splits not in (2, 4, 8, 32, 64, 128):
        raise ValueError("splits must be one of 2, 4, 8, 32, 64 or 128")

    check_gfx938_device(q, k, v, ids, counts, lens)
    q, ids, counts, lens = (t.contiguous() for t in (q, ids, counts, lens))
    parts = q.new_empty((splits, *q.shape), dtype=torch.float32)
    scores = parts.new_empty(parts.shape[:-1])
    out = torch.empty_like(q)
    lse = scores.new_empty((m, 16))
    op.dsa_sparse_attention(q, k, v, ids, counts, lens, parts, scores, out, lse, softmax_scale)
    return out, lse
