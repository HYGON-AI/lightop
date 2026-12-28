# SPDX-License-Identifier: Apache-2.0
"""Sliding-window attention over interleaved FP8 KV pages."""

import torch

from .. import op
from ..utils import check_gfx938_device

_FP8 = torch.float8_e4m3fn


def _check_metadata(rows, cu, lens, table):
    n = cu.numel() - 1
    if rows <= 0 or cu.ndim != 1 or lens.ndim != 1 or not 0 < n <= lens.numel():
        raise ValueError("Expected positive rows, 1D prefix offsets and a length per sequence")
    if table.ndim != 2 or table.size(0) < n or table.size(1) == 0:
        raise ValueError("table must have a nonempty page row per sequence")
    if any(t.dtype != torch.int32 or t.stride(-1) != 1 for t in (cu, lens, table)):
        raise ValueError("cu, lens and table must be INT32 with unit last stride")


def _check_pages(k, v):
    if k.shape != v.shape or not k.numel() or k.shape[1:] != (64, 1, 192):
        raise ValueError("k and v must have shape [pages, 64, 1, 192] with at least one page")
    for t in (k, v):
        if t.dtype != _FP8 or t.stride(0) != 24576 or t.stride(1) != 192 or t.stride(-1) != 1:
            raise ValueError("Expected interleaved FP8 E4M3FN [pages, 2, 64, 1, 192] KV storage")


def swa_window_ranges(rows, cu, lens, table):
    """Build nine ranges per query for a 512-token sliding window.

    The caller supplies valid prefix offsets, sequence lengths and page indices.
    """
    _check_metadata(rows, cu, lens, table)
    check_gfx938_device(cu, lens, table)
    plan = cu.new_empty((rows, 9, 4))
    op.swa_window_ranges(cu, lens, table, plan)
    return plan


def swa_attention_gate_quant(q, k, v, cu, lens, table, scale, gate, out, xs, plan):
    """Apply FP8 window attention and gating, writing INT8 rows and FP32 scales.

    Use the plan from swa_window_ranges for the same sequence metadata.
    """
    if q.ndim != 3 or q.shape[1:] != (16, 192) or q.dtype != _FP8:
        raise ValueError("q must be FP8 E4M3FN with shape [M, 16, 192]")
    rows = q.size(0)
    _check_metadata(rows, cu, lens, table)
    _check_pages(k, v)
    if (
        gate.ndim != 2
        or gate.size(0) < rows
        or gate.size(1) != 16
        or gate.stride(1) != 1
        or gate.dtype != torch.bfloat16
    ):
        raise ValueError("gate must supply M BF16 rows of 16 values with unit last stride")
    if out.dtype != torch.int8 or out.numel() < rows * 3072:
        raise ValueError("out must hold at least M * 3072 INT8 values")
    if xs.dtype != torch.float32 or xs.numel() < rows:
        raise ValueError("xs must hold at least M FP32 scales")
    if plan.shape != (rows, 9, 4) or plan.dtype != torch.int32:
        raise ValueError("plan must be INT32 with shape [M, 9, 4]")
    if any(not t.is_contiguous() for t in (q, out, xs, plan)):
        raise ValueError("q, out, xs and plan must be contiguous")

    args = (q, k, v, cu, lens, table, gate, out, xs)
    check_gfx938_device(*args, plan)
    op.swa_attention_gate_quant(*args, plan, scale)
    return out, xs


def swa_qk_norm_rope_cache(qkv, pos, qw, kw, cs, eps, slots, q, k, v):
    """Apply QK normalization and RoPE, writing packed FP8 Q and the KV cache.

    The caller supplies valid positions and cache slots.
    """
    if qkv.ndim != 2 or not 0 < qkv.size(0) < 1024 or qkv.size(1) < 3456:
        raise ValueError("qkv must have shape [M, N] with 0 < M < 1024 and N >= 3456")
    rows = qkv.size(0)
    _check_pages(k, v)
    if qkv.dtype != torch.bfloat16 or qkv.stride(1) != 1:
        raise ValueError("qkv must be BF16 with unit last stride")
    if cs.dtype != torch.bfloat16 or cs.ndim != 2 or cs.size(1) != 192:
        raise ValueError("cs must be BF16 with shape [positions, 192]")
    if any(t.dtype != torch.float32 or t.numel() != 192 for t in (qw, kw)):
        raise ValueError("qw and kw must each contain 192 FP32 values")
    if pos.dtype != torch.int64 or pos.numel() < rows:
        raise ValueError("pos must contain at least M INT64 positions")
    if slots.dtype != torch.int64 or slots.ndim != 1:
        raise ValueError("slots must be a 1D INT64 tensor")
    if q.dtype != _FP8 or q.numel() != rows * 3072:
        raise ValueError("q must contain M * 3072 FP8 E4M3FN values")
    if eps != 1e-5:
        raise ValueError("QK normalization requires eps=1e-5")
    if any(not t.is_contiguous() for t in (cs, qw, kw, pos, slots, q)):
        raise ValueError("cs, qw, kw, pos, slots and q must be contiguous")

    check_gfx938_device(qkv, pos, qw, kw, cs, slots, q, k, v)
    op.swa_qk_norm_rope_cache(qkv, pos, qw, kw, cs, eps, slots, q, k, v)
    return q
