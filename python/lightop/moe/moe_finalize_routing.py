# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fused MoE finalize: gather expert outputs, dequantize, and weighted-sum
by routing weight, writing the result back in original token order.

For token t with top-k experts, this computes:
    out[t] = residual[t] + residual2[t] + sum_k topk_weights[t, k] * (
        dequant(data[src_to_dst[t*topk+k]]) + bias[expert_ids[t, k]])

The residuals and expert bias are optional. The Triton kernel does the gather,
dequantization, and the weighted top-k reduction in one launch, with no
intermediate tensor written to device memory; this op is memory-bound
(roughly 0.5 FLOP/byte), so avoiding that extra traffic is the whole
optimization.

Falls back to a plain-torch reference path for inputs that don't satisfy
the kernel's layout assumptions (unit column stride). That fallback is
ordinary dispatch, not error handling: an actual Triton launch/compile
failure is raised rather than silently degraded to the slow path, because
this op is meant to run close to peak memory bandwidth and a silent
fallback would hide that kind of regression from the caller.
"""

import torch
import triton
import triton.language as tl


_BLOCK_H_BF16, _NUM_WARPS_BF16 = 512, 4
_BLOCK_H_FP8, _NUM_WARPS_FP8 = 2048, 2

_FMT_BF16 = 0
_FMT_FP8 = 1

_TOK_CHUNK = 1024


@triton.jit
def _finalize_kernel(
    data_ptr,
    scale_ptr,
    weights_ptr,
    src_to_dst_ptr,
    expert_ids_ptr,
    bias_ptr,
    residual_ptr,
    residual2_ptr,
    out_ptr,
    H,
    stride_d,
    local_experts,
    TOPK: tl.constexpr,
    FMT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_RESIDUAL2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program owns one token and one contiguous hidden-dim tile."""
    token = tl.program_id(0).to(tl.int64)
    cols = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for k in range(TOPK):
        # src_to_dst is loaded as int64: at the largest benchmark shape,
        # row * stride_d exceeds the signed 32-bit range.
        row = tl.load(src_to_dst_ptr + token * TOPK + k).to(tl.int64)
        weight = tl.load(weights_ptr + token * TOPK + k).to(tl.float32)
        value = tl.load(
            data_ptr + row * stride_d + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if FMT == 1:
            value *= tl.load(scale_ptr + row).to(tl.float32)
        if HAS_BIAS:
            expert = tl.load(expert_ids_ptr + token * TOPK + k).to(tl.int64)
            expert_mask = mask & (expert >= 0) & (expert < local_experts)
            value += tl.load(
                bias_ptr + expert * H + cols, mask=expert_mask, other=0
            ).to(tl.float32)
        acc += weight * value

    if HAS_RESIDUAL:
        acc += tl.load(residual_ptr + token * H + cols, mask=mask, other=0).to(tl.float32)
    if HAS_RESIDUAL2:
        acc += tl.load(residual2_ptr + token * H + cols, mask=mask, other=0).to(tl.float32)
    tl.store(out_ptr + token * H + cols, acc.to(tl.bfloat16), mask=mask)


def _finalize_fallback(
    fmt, data, scale, topk_weights, src_to_dst, bias, expert_ids, residual, residual2,
):
    """Plain-torch reference path, chunked over tokens to bound peak memory
    at large shapes (each token's output only depends on its own rows)."""
    seq, topk = topk_weights.shape
    hidden = data.shape[1]
    s2d = src_to_dst.reshape(seq, topk)
    w = topk_weights.float()
    out = torch.empty((seq, hidden), dtype=torch.bfloat16, device=data.device)
    for t0 in range(0, seq, _TOK_CHUNK):
        t1 = min(t0 + _TOK_CHUNK, seq)
        idx = s2d[t0:t1].reshape(-1)
        rows = data.index_select(0, idx).float()
        if fmt == "fp8":
            rows = rows * scale.index_select(0, idx)[:, None]
        if bias is not None:
            rows += bias.index_select(0, expert_ids[t0:t1].reshape(-1)).float()
        combined = torch.bmm(w[t0:t1].unsqueeze(1), rows.reshape(t1 - t0, topk, hidden)).squeeze(1)
        if residual is not None:
            combined += residual[t0:t1].float()
        if residual2 is not None:
            combined += residual2[t0:t1].float()
        out[t0:t1] = combined
    return out


def build_src_to_dst(topk_ids: torch.Tensor) -> torch.Tensor:
    """[seq, topk] expert ids -> [seq*topk] int64 inverse permutation.

    Uses the same stable-sort-by-expert-id convention as moe_init_routing,
    which produced the grouped expert outputs this op reads from.
    """
    flat = topk_ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    s2d = torch.empty_like(order)
    s2d[order] = torch.arange(order.numel(), device=order.device)
    return s2d


def moe_finalize_routing(
    fmt, data, scale, topk_weights, src_to_dst, *, bias=None, expert_ids=None, residual=None, residual2=None
):
    """Fused MoE finalize, returning ``[seq, hidden]`` bf16.

    fmt: "bf16" or "fp8". data: [M, H] bf16, or [M, H] float8_e4m3fn, rows
    in grouped-expert order. scale: None for bf16, [M] fp32 for fp8.
    topk_weights: [seq, topk] fp32 routing weights. src_to_dst: [seq*topk]
    int, from build_src_to_dst.
    bias: [local_experts, hidden] optional expert bias, applied before weighting.
    expert_ids: [seq, topk] local expert indices into bias, required with bias.
    residual and residual2: optional [seq, hidden] tensors added after reduction.
    """
    if fmt not in ("bf16", "fp8"):
        raise ValueError(fmt)

    if data.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError("expected grouped data [rows, hidden] and routing weights [seq, topk]")
    seq, topk = topk_weights.shape
    hidden = data.shape[1]
    if src_to_dst.ndim != 1 or src_to_dst.numel() != seq * topk:
        raise ValueError("src_to_dst must contain one index per routing weight")
    if src_to_dst.dtype not in (torch.int32, torch.int64):
        raise TypeError("src_to_dst must contain integer row indices")
    if fmt == "fp8" and (scale is None or scale.shape != (data.shape[0],)):
        raise ValueError("FP8 input requires one scale per grouped row")
    if any(t.device != data.device for t in (topk_weights, src_to_dst)):
        raise ValueError("routing weights and indices must be on the data device")
    if scale is not None and scale.device != data.device:
        raise ValueError("scale must be on the data device")
    if (bias is None) != (expert_ids is None):
        raise ValueError("bias and expert_ids must be supplied together")
    if bias is not None:
        if bias.ndim != 2 or not bias.shape[0] or bias.shape[1] != hidden:
            raise ValueError("bias must have shape [local_experts, hidden]")
        if expert_ids.shape != (seq, topk) or expert_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("expert_ids must be an integer tensor of shape [seq, topk]")
    for tensor in (residual, residual2):
        if tensor is not None and tensor.shape != (seq, hidden):
            raise ValueError("residuals must have shape [seq, hidden]")
    optional_inputs = (expert_ids, bias, residual, residual2)
    if any(tensor is not None and tensor.device != data.device for tensor in optional_inputs):
        raise ValueError("bias, expert_ids and residuals must be on the same device as data")

    layout_supported = (
        data.is_cuda and topk > 0 and seq > 0
        and data.stride(1) == 1 and topk_weights.stride(1) == 1
        and all(tensor is None or tensor.is_contiguous() for tensor in optional_inputs)
    )
    if not layout_supported:
        return _finalize_fallback(
            fmt, data, scale, topk_weights, src_to_dst, bias, expert_ids, residual, residual2,
        )

    weights = topk_weights.float().contiguous()
    s2d = src_to_dst.to(torch.int64).contiguous()
    if scale is not None:
        scale = scale.contiguous()
    out = torch.empty((seq, hidden), dtype=torch.bfloat16, device=data.device)

    if fmt == "fp8":
        block_h, num_warps = _BLOCK_H_FP8, _NUM_WARPS_FP8
    else:
        block_h, num_warps = _BLOCK_H_BF16, _NUM_WARPS_BF16

    grid = (seq, triton.cdiv(hidden, block_h))
    _finalize_kernel[grid](
        data,
        out if scale is None else scale,  # dummy valid pointer when unused
        weights,
        s2d,
        *(out if tensor is None else tensor for tensor in optional_inputs),
        out,
        hidden,
        data.stride(0),
        0 if bias is None else bias.shape[0],
        TOPK=topk,
        FMT=_FMT_FP8 if fmt == "fp8" else _FMT_BF16,
        HAS_BIAS=bias is not None,
        HAS_RESIDUAL=residual is not None,
        HAS_RESIDUAL2=residual2 is not None,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out


__all__ = ["build_src_to_dst", "moe_finalize_routing"]
