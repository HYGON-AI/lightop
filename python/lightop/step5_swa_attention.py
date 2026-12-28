# SPDX-License-Identifier: Apache-2.0
"""Step5 sliding-window attention. The caller supplies valid page indices, offsets, positions and slots."""

import torch

from . import op
from .utils import check_step5_device

_FP8 = torch.float8_e4m3fn


def _swa_metadata(rows, cu, lens, table):
    n = cu.numel() - 1
    if not (rows > 0 and cu.ndim == lens.ndim == 1 and 0 < n <= lens.numel()
            and table.ndim == 2 and table.size(0) >= n and table.size(1) > 0
            and all(t.dtype == torch.int32 and t.stride(-1) == 1 for t in (cu, lens, table))):
        raise ValueError("invalid Step5 SWA sequence metadata")
    return n


def _swa_pages(k, v):
    if not (k.shape == v.shape and k.numel() and all(
            t.dtype == _FP8 and t.shape[1:] == (64, 1, 192)
            and t.stride(0) == 24576 and t.stride(1) == 192 and t.stride(-1) == 1
            for t in (k, v))):
        raise ValueError("Step5 SWA requires interleaved [pages,2,64,1,192] FP8 storage")


def step5_swa_window_ranges(rows, cu, lens, table):
    """Build the nine window ranges per query for the 512-token SWA window."""
    _swa_metadata(rows, cu, lens, table)
    check_step5_device(cu, lens, table)
    plan = cu.new_empty((rows, 9, 4))
    op.step5_swa_window_ranges(cu, lens, table, plan)
    return plan


def step5_swa_attention_gate_quant(q, k, v, cu, lens, table, scale, gate, out, xs, plan):
    """Use packed FP8 Q/K/V and a matching range plan. Write INT8 rows and FP32 scales."""
    rows = q.size(0)
    _swa_metadata(rows, cu, lens, table)
    _swa_pages(k, v)
    if not (q.shape[1:] == (16, 192) and q.dtype == _FP8
            and gate.ndim == 2 and gate.size(0) >= rows and gate.size(1) == 16
            and gate.stride(1) == 1 and gate.dtype == torch.bfloat16
            and out.dtype == torch.int8 and out.numel() >= rows * 3072
            and xs.dtype == torch.float32 and xs.numel() >= rows
            and plan.shape == (rows, 9, 4) and plan.dtype == torch.int32
            and all(t.is_contiguous() for t in (q, out, xs, plan))):
        raise ValueError("invalid Step5 SWA attention inputs or outputs")
    args = (q, k, v, cu, lens, table, gate, out, xs)
    check_step5_device(*args, plan)
    op.step5_swa_attention_gate_quant(*args, plan, scale)
    return out, xs


def step5_swa_qk_norm_rope_cache(qkv, pos, qw, kw, cs, eps, slots, q, k, v):
    """Apply QK normalization and RoPE, writing packed Q and the FP8 KV cache in place."""
    rows = qkv.size(0)
    _swa_pages(k, v)
    if not (0 < rows < 1024 and qkv.ndim == 2 and qkv.size(1) >= 3456
            and qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1
            and cs.dtype == torch.bfloat16 and cs.ndim == 2 and cs.size(1) == 192
            and qw.dtype == kw.dtype == torch.float32 and qw.numel() == kw.numel() == 192
            and pos.dtype == slots.dtype == torch.int64 and pos.numel() >= rows
            and slots.ndim == 1 and q.dtype == _FP8 and q.numel() == rows * 3072
            and eps == 1e-5 and all(t.is_contiguous() for t in (cs, qw, kw, pos, slots, q))):
        raise ValueError("invalid Step5 SWA QK normalization or cache inputs")
    check_step5_device(qkv, pos, qw, kw, cs, slots, q, k, v)
    op.step5_swa_qk_norm_rope_cache(qkv, pos, qw, kw, cs, eps, slots, q, k, v)
    return q
