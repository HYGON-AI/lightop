# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Prefill mHC projection with fused RMS statistics (``lightop.gemm_ops``).

One Triton kernel replaces the three-part BF16 GEMM plus the row-square
reduction of :func:`lightop.hc_mix_stats_sinkhorn_bf16x3` for prefill-sized M.
The activation is read once: the three weight parts are accumulated in FP32 in
registers and the row sum of squares rides the same load, so the 80 partial
projections and their reduction disappear. Sinkhorn then runs on the single
``[M, 24]`` mix matrix.
"""

from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from .utils import gfx

_HC = 4
_MIX = (2 + _HC) * _HC  # 24
_BM = 64
_BK = 128
_BN = 32
_SUPPORTED_ARCHS = ("gfx938",)

@triton.jit
def _project(
    X,
    WH,
    WM,
    WL,
    MIX_OUT,
    SQ,
    M,
    K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < 24
    hi = tl.zeros((BM, BN), tl.float32)
    mid = tl.zeros((BM, BN), tl.float32)
    lo = tl.zeros((BM, BN), tl.float32)
    sq = tl.zeros((BM,), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + ks[None, :], row_mask[:, None], 0)
        offs = cols[None, :] * K + ks[:, None]
        wh = tl.load(WH + offs, col_mask[None, :], 0)
        wm = tl.load(WM + offs, col_mask[None, :], 0)
        wl = tl.load(WL + offs, col_mask[None, :], 0)
        hi = tl.dot(x, wh, hi)
        mid = tl.dot(x, wm, mid)
        lo = tl.dot(x, wl, lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, 1)
    tl.store(
        MIX_OUT + rows[:, None] * 24 + cols[None, :],
        (hi + mid) + lo,
        row_mask[:, None] & col_mask[None, :],
    )
    tl.store(SQ + rows, sq, row_mask)

@triton.jit
def _sinkhorn(
    MIX_OUT,
    SQ,
    SCALE,
    BASE,
    PRE,
    POST,
    COMB,
    M,
    inv_k,
    rms_eps,
    HC: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    j = tl.arange(0, HC)
    jj = j[:, None]
    kk = j[None, :]
    rsqrt = 1.0 / tl.sqrt(tl.load(SQ + row) * inv_k + rms_eps)
    off = row * ((2 + HC) * HC)
    s0 = tl.load(SCALE + 0)
    s1 = tl.load(SCALE + 1)
    s2 = tl.load(SCALE + 2)
    pre = tl.sigmoid(tl.load(MIX_OUT + off + j) * rsqrt * s0 + tl.load(BASE + j)) + EPS
    post = 2.0 * tl.sigmoid(
        tl.load(MIX_OUT + off + HC + j) * rsqrt * s1 + tl.load(BASE + HC + j)
    )
    tl.store(PRE + row * HC + j, pre)
    tl.store(POST + row * HC + j, post)
    comb = tl.load(MIX_OUT + off + 2 * HC + jj * HC + kk) * rsqrt * s2 + tl.load(
        BASE + 2 * HC + jj * HC + kk
    )
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    tl.store(COMB + row * HC * HC + jj * HC + kk, comb)

def _check_weight_parts(weight_parts, k: int) -> None:
    if not isinstance(weight_parts, (tuple, list)) or len(weight_parts) != 3:
        raise ValueError("weight_parts must be the three tensors from split_bf16_hc_weight")
    for part in weight_parts:
        if part.dtype != torch.bfloat16 or part.ndim != 2:
            raise ValueError("weight parts must be 2-D BF16 tensors")
        if part.shape != (_MIX, k):
            raise ValueError(
                f"weight parts must be [{_MIX}, {k}], got {tuple(part.shape)}"
            )
        if not part.is_contiguous():
            raise ValueError("weight parts must be contiguous")
        if part.is_neg():
            raise ValueError("weight parts must have resolved view bits")

def supports(
    x: Tensor,
    weight_parts: Sequence[Tensor],
    scale: Tensor,
    base: Tensor,
    hc_mult: int = 4,
) -> bool:
    """Whether the current device can take :func:`hc_parts_project` for this input."""
    if hc_mult != _HC or gfx not in _SUPPORTED_ARCHS:
        return False
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2 or x.is_neg():
        return False
    if not x.is_contiguous():
        return False
    if x.shape[1] % _BK or x.shape[1] == 0:
        return False
    if scale.dtype != torch.float32 or base.dtype != torch.float32:
        return False
    if scale.numel() != 3 or base.numel() != _MIX:
        return False
    if not scale.is_contiguous() or not base.is_contiguous():
        return False
    if not isinstance(weight_parts, (tuple, list)) or len(weight_parts) != 3:
        return False
    return all(
        p.dtype == torch.bfloat16
        and p.is_contiguous()
        and p.shape == (_MIX, x.shape[1])
        for p in weight_parts
    )

@torch.no_grad()
def hc_parts_project(
    x: Tensor,
    weight_parts: Sequence[Tensor],
    scale: Tensor,
    base: Tensor,
    sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    hc_mult: int = 4,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Compensated BF16 projection, RMS scaling and Sinkhorn in one prefill pass.

    Drop-in replacement for :func:`lightop.hc_mix_stats_sinkhorn_bf16x3` at
    prefill-sized M.

    Args:
        x: Contiguous BF16 ``[M, K]`` with ``K % 128 == 0`` and M >= 0.
        weight_parts: The three contiguous BF16 ``[24, K]`` tensors returned by
            :func:`lightop.split_bf16_hc_weight`.
        scale: Contiguous FP32 ``[3]``, the HC mix scale.
        base: Contiguous FP32 ``[24]``, the HC mix bias.
        sinkhorn_iters: Positive Sinkhorn iterations.
        rms_eps: Positive finite FP32 epsilon for the RMS term.
        hc_eps: Positive finite FP32 epsilon added after each normalisation.
        hc_mult: Must be 4.

    Returns:
        New FP32 ``pre[M, 4]``, ``post[M, 4]`` and ``comb[M, 4, 4]`` tensors.
        The three outputs follow the same equations as
        ``hc_mix_stats_sinkhorn_bf16x3``; the reduction order differs, so the
        values agree with it to roughly 1e-4 rather than bit-exactly.
        Returns ``None`` when the device is not a supported HCU architecture.

    Raises:
        ValueError: Invalid dtype, shape, layout, hc_mult or epsilon metadata.
        RuntimeError: Allocation or kernel launch failures.

    Notes:
        Inference-only, no backward and no graph-capture support: the scratch
        tensors are allocated per call, so keep it on the eager prefill path.
        The tile (BM=64, BK=128, BN=32, 4 warps, 2 stages) is tuned for gfx938
        and for M >= 4096, where it replaces the split-K LightOp kernel; below
        that the caller should keep the existing entry point.
    """
    if hc_mult != _HC:
        raise ValueError(f"hc_mult {hc_mult} is not supported, expected {_HC}")
    if not isinstance(sinkhorn_iters, int) or sinkhorn_iters < 1:
        raise ValueError("sinkhorn_iters must be a positive integer")
    if not (rms_eps > 0) or not (hc_eps > 0):
        raise ValueError("rms_eps and hc_eps must be positive")
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2:
        raise ValueError("x must be a 2-D BF16 CUDA tensor")
    if x.is_neg():
        raise ValueError("x must have resolved view bits")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous: the kernel indexes rows by K")
    if x.shape[1] == 0 or x.shape[1] % _BK:
        raise ValueError(f"K must be a positive multiple of {_BK}, got {x.shape[1]}")
    if gfx not in _SUPPORTED_ARCHS:
        return None
    m, k = x.shape
    _check_weight_parts(weight_parts, k)
    if scale.dtype != torch.float32 or scale.numel() != 3 or not scale.is_contiguous():
        raise ValueError("scale must be a contiguous FP32 tensor of 3 elements")
    if base.dtype != torch.float32 or base.numel() != _MIX or not base.is_contiguous():
        raise ValueError("base must be a contiguous FP32 tensor of 24 elements")
    for t in (scale, base, *weight_parts):
        if t.device != x.device:
            raise ValueError("all tensors must live on the same device")

    dev = x.device
    pre = torch.empty((m, _HC), device=dev, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((m, _HC, _HC), device=dev, dtype=torch.float32)
    if m == 0:
        return pre, post, comb
    mix_out = torch.empty((m, _MIX), device=dev, dtype=torch.float32)
    sq = torch.empty((m,), device=dev, dtype=torch.float32)
    _project[(triton.cdiv(m, _BM),)](
        x,
        weight_parts[0],
        weight_parts[1],
        weight_parts[2],
        mix_out,
        sq,
        m,
        k,
        BM=_BM,
        BK=_BK,
        BN=_BN,
        num_warps=4,
        num_stages=2,
    )
    _sinkhorn[(m,)](
        mix_out,
        sq,
        scale,
        base,
        pre,
        post,
        comb,
        m,
        1.0 / k,
        rms_eps,
        HC=_HC,
        ITERS=sinkhorn_iters,
        EPS=hc_eps,
        num_warps=1,
    )
    return pre, post, comb
