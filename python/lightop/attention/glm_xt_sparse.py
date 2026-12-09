# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA with three raw slots, 1024 selected slots and a zero-value sink."""

import torch

from .. import op
from ..norm.glm_xt_ihc import _native_ready


def glm_xt_sparse_mla(q, kv, indices, sink, *, native=False):
    """Return same-dtype [B,Q,H,512] attention against selected KV rows.

    Finite Q/KV are BF16 or FP32; indices [B,Q,K] INT32 use per-request
    logical IDs. IDs outside [0,slots) are masked; repeated IDs remain repeated.
    sink [H] FP32 is one extra logit with value zero, included in the softmax
    denominator. Native gfx938 is opt-in at B=8,Q=6,H=16,K=1027, BF16.
    The first three positions are raw and the last 1024 use tiled MMAC.
    Empty selected rows return zero, including when the sink is -inf.
    """
    if q.ndim != 4 or q.shape[-1] != 512 or kv.ndim != 3 or kv.shape[-1] != 512:
        raise ValueError("Sparse MLA requires Q [B,Q,H,512], KV [B,slots,512]")
    b, queries, h, d = q.shape
    slots = kv.shape[1]
    if (
        q.dtype not in (torch.bfloat16, torch.float32)
        or kv.dtype != q.dtype
        or kv.shape[0] != b
    ):
        raise ValueError("Sparse MLA Q/KV batch/dtype mismatch")
    if (
        indices.ndim != 3
        or indices.shape[:2] != (b, queries)
        or indices.dtype != torch.int32
        or sink.shape != (h,)
        or sink.dtype != torch.float32
    ):
        raise ValueError("Sparse MLA indices/sink metadata mismatch")
    if any(x.device != q.device for x in (kv, indices, sink)):
        raise ValueError("Sparse MLA tensors must share one device")
    if not slots or not indices.shape[-1] or not b or not queries:
        return q * 0
    if (
        native
        and q.dtype == torch.bfloat16
        and (b, queries, h, indices.shape[-1]) == (8, 6, 16, 1027)
        and kv.numel() * 2 <= 2147483647
        and _native_ready(q, kv, indices, sink)
    ):
        fn = getattr(op, "glm_xt_sparse_mla", None)
        if fn is None:
            raise RuntimeError("rebuild LightOp to enable GLM-XT native Sparse MLA")
        return fn(q, kv, indices, sink)
    values = []
    # One query at a time bounds the gathered [B,K,512] workspace.
    for row in range(queries):
        ids = indices[:, row].long()
        valid = (ids >= 0) & (ids < slots)
        selected = kv[
            torch.arange(b, device=q.device)[:, None], ids.clamp(0, slots - 1)
        ].float()
        selected = selected.masked_fill(~valid[:, :, None], 0)
        logits = torch.einsum("bhd,bkd->bhk", q[:, row].float(), selected) * d**-0.5
        logits = logits.masked_fill(~valid[:, None, :], -float("inf"))
        maximum = torch.maximum(logits.amax(-1, keepdim=True), sink[None, :, None])
        safe = torch.where(torch.isfinite(maximum), maximum, 0.0)
        weights = torch.exp(logits - safe)
        denominator = weights.sum(-1, keepdim=True) + torch.exp(
            sink[None, :, None] - safe
        )
        result = torch.einsum(
            "bhk,bkd->bhd", weights, selected
        ) / denominator.clamp_min(torch.finfo(torch.float32).tiny)
        result = torch.where((maximum == float("inf")).expand_as(result), 0.0, result)
        values.append(result)
    return torch.stack(values, 1).to(q.dtype)
