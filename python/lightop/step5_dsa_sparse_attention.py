# SPDX-License-Identifier: Apache-2.0
"""Step5 sparse attention over packed FP8 KV regions. The caller supplies valid region IDs and counts."""

import torch

from . import op
from .utils import check_step5_device

_FP8 = torch.float8_e4m3fn


def step5_dsa_sparse_attention(q, k, v, ids, counts, lens, splits, softmax_scale):
    """Run sparse split and merge on 8-token regions. Return BF16 output and FP32 LSE."""
    m = q.size(0)
    if not (8 <= m < 1024 and q.shape == (m, 16, 192) and q.dtype == torch.bfloat16
            and ids.shape == (m, 513) and ids.dtype == torch.int64
            and counts.numel() == lens.numel() == m and counts.dtype == lens.dtype == torch.int32
            and k.shape == v.shape and k.numel() and k.shape[1:] == (3072,)
            and all(t.dtype == _FP8 and t.stride() == (6144, 1) for t in (k, v))
            and splits in (2, 4, 8, 32, 64, 128)):
        raise ValueError("invalid Step5 packed DSA inputs or split count")
    check_step5_device(q, k, v, ids, counts, lens)
    q, ids, counts, lens = (t.contiguous() for t in (q, ids, counts, lens))
    parts = q.new_empty((splits, *q.shape), dtype=torch.float32)
    scores = parts.new_empty(parts.shape[:-1])
    out = torch.empty_like(q)
    lse = scores.new_empty((m, 16))
    op.step5_dsa_sparse_attention(q, k, v, ids, counts, lens, parts, scores, out, lse, softmax_scale)
    return out, lse
