# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Grouped matmul + GELU + dynamic int8 quantization for MoE expert FFNs.

Computes, for tokens already grouped by expert (see moe_init_routing):
    y = gelu(x @ w[expert])
    q, scale = per_row_dynamic_int8_quant(y)

BF16 dispatches each expert's row slice to torch.mm (rocBLAS), which is
faster across this op's benchmark shapes than a single torch._grouped_mm
call. FP8 uses a Triton grouped-GEMM kernel: this ROCm/DTK build has no
grouped FP8 GEMM API (torch._scaled_grouped_mm), and looping torch._scaled_mm
per expert (hipBLASLt) is dominated by per-call launch overhead at these
shapes, so a single Triton launch covering every expert is faster.

GELU activation and per-row int8 quantization are fused into one Triton
kernel so the GEMM output is read once and no fp32 intermediate is
materialized between activation and quantization.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice as hip_libdevice


# ---------------------------------------------------------------------------
# Fused GELU + per-row dynamic int8 quantization epilogue
# ---------------------------------------------------------------------------

@triton.jit
def _gelu_quant_kernel(
    y_ptr,
    q_ptr,
    scale_ptr,
    N: tl.constexpr,
    stride_ym,
    stride_yn,
    stride_qm,
    stride_qn,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    values = tl.load(
        y_ptr + row * stride_ym + cols * stride_yn,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    act = 0.5 * values * (1.0 + tl.erf(values * 0.7071067811865476))
    amax = tl.max(tl.abs(act), axis=0)
    scale = tl.maximum(amax, 1.0e-12) / 127.0
    quant = hip_libdevice.rint(act / scale)
    quant = tl.minimum(tl.maximum(quant, -127.0), 127.0)

    tl.store(
        q_ptr + row * stride_qm + cols * stride_qn,
        quant.to(tl.int8),
        mask=mask,
    )
    tl.store(scale_ptr + row, scale)


def _validate_gelu_columns(cols: int) -> None:
    if not 1 <= cols <= 4096:
        raise ValueError(f"supported column count is 1..4096, got {cols}")


def _gelu_quant_epilogue(y: torch.Tensor, num_warps: int):
    rows, cols = y.shape
    q = torch.empty((rows, cols), dtype=torch.int8, device=y.device)
    scale = torch.empty(rows, dtype=torch.float32, device=y.device)
    if rows == 0:
        return q, scale

    block_n = triton.next_power_of_2(cols)
    _gelu_quant_kernel[(rows,)](
        y,
        q,
        scale,
        N=cols,
        stride_ym=y.stride(0),
        stride_yn=y.stride(1),
        stride_qm=q.stride(0),
        stride_qn=q.stride(1),
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return q, scale


# ---------------------------------------------------------------------------
# FP8 and INT8 grouped matmul (Triton)
# ---------------------------------------------------------------------------

_BM, _BN, _BK = 64, 128, 64


@triton.jit
def _grouped_mm_quantized_kernel(
    x_ptr, w_ptr, y_ptr, xs_ptr, ws_ptr, bias_ptr,
    tile_expert_ptr, tile_row_start_ptr, tile_row_end_ptr,
    M, K,
    stride_xm, stride_xk, stride_we, stride_wk, stride_wn,
    stride_ym, stride_yn, stride_xs, stride_wse, stride_wsn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, INT8: tl.constexpr,
    BIAS_KIND: tl.constexpr, BIAS_STRIDE: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)

    e = tl.load(tile_expert_ptr + pid_t)
    if e < 0:
        return
    e64 = e.to(tl.int64)
    row_start = tl.load(tile_row_start_ptr + pid_t)
    row_end = tl.load(tile_row_end_ptr + pid_t)

    # Row/expert offsets are int64: at the largest benchmark shape
    # (M*K ~ 1e10, E*K*N ~ 2e10) both exceed the signed 32-bit range.
    rm = (row_start + tl.arange(0, BM)).to(tl.int64)
    m_mask = (rm >= 0) & (rm < tl.minimum(row_end, M))
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_ptrs = x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    w_ptrs = w_ptr + e64 * stride_we + rk[:, None] * stride_wk + rn[None, :] * stride_wn

    acc = tl.zeros((BM, BN), dtype=tl.int32 if INT8 else tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0 if INT8 else 0.0)
        b = tl.load(w_ptrs)
        if INT8:
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        else:
            acc += tl.dot(a, b)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    xs = tl.load(xs_ptr + rm * stride_xs, mask=m_mask, other=0.0)
    ws = tl.load(ws_ptr + e64 * stride_wse + rn * stride_wsn)
    if BIAS_KIND != 0:
        bias = tl.load(bias_ptr + e64 * BIAS_STRIDE + rn)
        if BIAS_KIND == 1:
            acc += bias[None, :]
    scaled = acc.to(tl.float32) * xs[:, None] * ws[None, :]
    if BIAS_KIND == 2:
        scaled += bias[None, :].to(tl.float32)

    y_ptrs = y_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yn
    tl.store(y_ptrs, scaled.to(tl.bfloat16), mask=m_mask[:, None])


def _build_tile_table(group_list: torch.Tensor, m: int, block_m: int = _BM):
    """Tile -> (expert, row range) table, built on-device (no host sync).

    Sized to an upper bound of cdiv(m, BM) + num_experts; padding entries
    are marked expert=-1 and the kernel exits early for them.
    """
    e_num = group_list.shape[0]
    t_max = triton.cdiv(m, block_m) + e_num
    cnt = group_list.to(torch.int64)
    tiles = (cnt + block_m - 1) // block_m
    cum_tiles = torch.cumsum(tiles, 0)
    row_end_e = torch.cumsum(cnt, 0)
    row_start_e = row_end_e - cnt

    t = torch.arange(t_max, device=group_list.device)
    e = torch.searchsorted(cum_tiles, t, right=True)
    valid = e < e_num
    e_c = e.clamp(max=e_num - 1)
    tile_in_e = t - (cum_tiles[e_c] - tiles[e_c])

    tile_expert = torch.where(valid, e_c, -1).to(torch.int32)
    tile_row_start = (row_start_e[e_c] + tile_in_e * block_m).to(torch.int64)
    tile_row_end = row_end_e[e_c].to(torch.int64)
    return tile_expert, tile_row_start, tile_row_end, t_max


def _grouped_mm_quantized(x, w, group_list, x_scale, w_scale, *, bias=None, tile=None):
    m, k = x.shape
    _, k2, n = w.shape
    block_m, block_n, block_k = (_BM, _BN, _BK) if tile is None else tile[:3]
    if k != k2:
        raise ValueError(f"x and w must have the same K, got {k} and {k2}")
    if k % block_k != 0:
        raise ValueError(f"K must be a multiple of {block_k}, got {k}")
    if n % block_n != 0:
        raise ValueError(f"N must be a multiple of {block_n}, got {n}")

    experts = w.shape[0]
    if experts == 0 or group_list.shape != (experts,) or group_list.dtype not in (torch.int32, torch.int64):
        raise ValueError("group_list must contain one integer row count per expert")
    if x_scale.shape != (m,) or w_scale.shape != (experts, n):
        raise ValueError("expected one scale per input row and one per expert output channel")
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise TypeError("quantized GEMM requires FP32 scales")
    if not x.is_cuda or any(t.device != x.device for t in (w, group_list, x_scale, w_scale)):
        raise ValueError("all grouped GEMM inputs must be on the same accelerator")

    y = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    tile_expert, tile_row_start, tile_row_end, t_max = _build_tile_table(group_list, m, block_m)

    grid = (t_max, n // block_n)
    launch_options = {} if tile is None else dict(num_warps=tile[3], num_stages=tile[4])
    bias_kind = 0 if bias is None else (1 if bias.dtype == torch.int32 else 2)
    bias_arg = w_scale if bias is None else bias.contiguous()
    _grouped_mm_quantized_kernel[grid](
        x, w, y, x_scale, w_scale, bias_arg,
        tile_expert, tile_row_start, tile_row_end,
        m, k,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1), w.stride(2),
        y.stride(0), y.stride(1), x_scale.stride(0), w_scale.stride(0), w_scale.stride(1),
        BM=block_m, BN=block_n, BK=block_k, INT8=x.dtype == torch.int8,
        BIAS_KIND=bias_kind, BIAS_STRIDE=bias_arg.stride(0),
        **launch_options,
    )
    return y


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def group_matmul_gelu_quant(
    x: torch.Tensor,
    w: torch.Tensor,
    group_list: torch.Tensor,
    num_warps: int = 4,
):
    """BF16 grouped matmul + GELU + per-row int8 quantization.

    x: [M, K] bf16, rows grouped by expert (see moe_init_routing). w:
    [E, K, N] bf16. group_list: [E] int, row count per expert, sums to M.
    N must be in the range 1..4096.
    Returns (q, scale): q is [M, N] int8, scale is [M] fp32.
    """
    _validate_gelu_columns(w.shape[2])
    if not x.is_cuda or w.device != x.device or group_list.device != x.device:
        raise ValueError("all grouped GEMM inputs must be on the same accelerator")
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("BF16 grouped GEMM requires BF16 activations and weights")
    if x.ndim != 2 or w.ndim != 3 or x.shape[1] != w.shape[1]:
        raise ValueError("expected grouped activations [M,K] and weights [E,K,N]")
    if group_list.shape != (w.shape[0],) or group_list.dtype not in (torch.int32, torch.int64):
        raise ValueError("group_list must contain one integer row count per expert")
    counts = group_list.tolist()
    if any(count < 0 for count in counts) or sum(counts) != x.shape[0]:
        raise ValueError("expert row counts must be nonnegative and sum to M")
    y = torch.empty((x.shape[0], w.shape[2]), dtype=torch.bfloat16, device=x.device)
    start = 0
    for expert, count in enumerate(counts):
        if count:
            torch.mm(x[start:start + count], w[expert], out=y[start:start + count])
        start += count
    return _gelu_quant_epilogue(y, num_warps)


def group_matmul_gelu_quant_fp8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    group_list: torch.Tensor,
    num_warps: int = 4,
):
    """FP8 grouped matmul + GELU + per-row int8 quantization.

    x_q: [M, K] float8_e4m3fn, rows grouped by expert. x_scale: [M] fp32
    per-token scale. w_q: [E, K, N] float8_e4m3fn. w_scale: [E, N] fp32
    per-output-channel scale. group_list: [E] int, row count per expert.
    K must match between inputs and be a multiple of 64. N must be a
    multiple of 128 in the range 1..4096.
    Returns (q, scale): q is [M, N] int8, scale is [M] fp32.
    """
    _validate_gelu_columns(w_q.shape[2])
    assert x_q.dtype == torch.float8_e4m3fn and w_q.dtype == torch.float8_e4m3fn

    y = _grouped_mm_quantized(x_q, w_q, group_list, x_scale, w_scale)
    return _gelu_quant_epilogue(y, num_warps)


def group_matmul_gelu_quant_int8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    group_list: torch.Tensor,
    num_warps: int = 4,
):
    """W8A8 grouped matmul + GELU + per-row int8 quantization.

    x_q: [M, K] int8, rows grouped by expert. x_scale: [M] fp32
    per-token scale. w_q: [E, K, N] int8. w_scale: [E, N] fp32
    per-output-channel scale. group_list: [E] int, row count per expert.
    K must match between inputs and be a multiple of 64. N must be a
    multiple of 128 in the range 1..4096.
    Returns (q, scale): q is [M, N] int8, scale is [M] fp32.
    """
    _validate_gelu_columns(w_q.shape[2])
    assert x_q.dtype == torch.int8 and w_q.dtype == torch.int8
    y = _grouped_mm_quantized(x_q, w_q, group_list, x_scale, w_scale)
    return _gelu_quant_epilogue(y, num_warps)


__all__ = [
    "group_matmul_gelu_quant",
    "group_matmul_gelu_quant_fp8",
    "group_matmul_gelu_quant_int8",
]
