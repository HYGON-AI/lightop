# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from typing import Optional, Tuple

import torch

from . import op


def fuse_situ_mul_quant_contiguous(
    input: torch.Tensor,
    situ_beta: float,
    situ_linear_beta: float,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiTU (SoftCap-GLU) + per-token INT8 quant for contiguous layout.

    Matches ``fuse_situ_mul_quant_contiguous`` from
    sglang-das/python/sglang/srt/layers/moe/ep_moe/layer.py.
    """
    if input.dim() != 2 or input.shape[-1] % 2 != 0:
        raise ValueError("input must have shape [tokens, 2 * hidden]")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if situ_beta <= 0 or situ_linear_beta <= 0:
        raise ValueError("SiTU beta and linear_beta must be positive")

    tokens, doubled_hidden = input.shape
    hidden = doubled_hidden // 2

    if output is None:
        output = torch.empty((tokens, hidden), dtype=torch.int8, device=input.device)
    if scales is None:
        scales = torch.empty((tokens, 1), dtype=torch.float32, device=input.device)

    op.fuse_situ_mul_quant_contiguous(
        input, output, scales, float(situ_beta), float(situ_linear_beta)
    )
    return output, scales


def fuse_situ_mul_quant_ep(
    input: torch.Tensor,
    masked_m: torch.Tensor,
    situ_beta: float,
    situ_linear_beta: float,
    expect_m: int = -1,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiTU (SoftCap-GLU) + per-token INT8 quant for the EP layout.

    Matches ``fuse_situ_mul_quant_ep`` from
    sglang-das/python/sglang/srt/layers/moe/ep_moe/layer.py.

    Args:
        input: Contiguous ``[experts, tokens, 2 * hidden]``, fp32/fp16/bf16.
        masked_m: ``[experts]`` int32; ``masked_m[e]`` is the valid-token
            count for expert ``e``.
        situ_beta, situ_linear_beta: Positive SoftCap-GLU betas.
        expect_m: Scheduling hint, not a bound on valid tokens. On ROCm,
            BF16 inputs with E=28 and hidden=3072 use packed scheduling for
            hints 1..4 and a tuned per-expert reduction for hints 5..19.
            LIGHTOP_SITU_EP_PACKED=0 restores legacy scheduling;
            LIGHTOP_SITU_EP_TUNED=0 keeps only the earlier packed path.
            Both switches default on and are read once on the first call.
            Other cases retain the original grid-stride scheduling: a
            positive hint clamps the grid to min(expect_m, tokens per
            expert); otherwise the grid covers the full token capacity.
            Every path processes the actual masked_m counts, including
            counts greater than the hint.

    Returns:
        (output, scales) where output is ``[experts, tokens, hidden]`` int8
        and scales is ``[experts, tokens, 1]`` fp32. Rows with
        ``t >= masked_m[e]`` are never written by the kernel; they retain
        the buffer's initial contents. The downstream masked GEMM
        (``m_grouped_w4a8_gemm_nt_masked_hipc``) reads only valid rows, so
        the padding output is a genuine don't-care. Padding scales are
        prefilled with 1.0 so that any consumer that scans the whole tensor
        sees a finite value.
    """
    if input.dim() != 3 or input.shape[-1] % 2 != 0:
        raise ValueError("input must have shape [experts, tokens, 2 * hidden]")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if masked_m.dim() != 1 or masked_m.shape[0] != input.shape[0]:
        raise ValueError(
            f"masked_m must have shape ({input.shape[0]},), got {tuple(masked_m.shape)}"
        )
    if masked_m.dtype != torch.int32:
        raise ValueError("masked_m must be int32")
    if situ_beta <= 0 or situ_linear_beta <= 0:
        raise ValueError("SiTU beta and linear_beta must be positive")

    experts, tokens, doubled_hidden = input.shape
    hidden = doubled_hidden // 2

    if output is None:
        output = torch.empty(
            (experts, tokens, hidden), dtype=torch.int8, device=input.device
        )
    if scales is None:
        # Prefill 1.0 so padding rows have a safe finite scale. This is
        # required because the kernel now leaves padding rows untouched.
        scales = torch.full(
            (experts, tokens, 1),
            1.0,
            dtype=torch.float32,
            device=input.device,
        )

    op.fuse_situ_mul_quant_ep(
        input,
        output,
        scales,
        masked_m,
        float(situ_beta),
        float(situ_linear_beta),
        int(expect_m),
    )
    return output, scales


def _validate_situ_fp8_args(input, fp8type, situ_beta, situ_linear_beta, limit):
    if input.dim() not in (2, 3):
        raise ValueError(
            f"input must have shape [tokens, 2 * hidden] or [experts, tokens, 2 * hidden], got {tuple(input.shape)}"
        )
    if input.shape[-1] % 2 != 0:
        raise ValueError("input last dimension must be even")
    if (input.shape[-1] // 2) % 64 != 0:
        raise ValueError("hidden (input last dimension / 2) must be a multiple of 64")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if fp8type not in (0, 1):
        raise ValueError(f"fp8type must be 0 (float8_e4m3fn) or 1 (float8_e5m2), got {fp8type}")
    if situ_beta <= 0 or situ_linear_beta <= 0:
        raise ValueError("SiTU beta and linear_beta must be positive")
    if limit is not None and float(limit) != -1.0 and limit <= 0:
        raise ValueError(f"limit must be disabled (None or -1) or positive, got {limit}")


def _fp8_output_dtype(fp8type):
    return torch.float8_e4m3fn if fp8type == 0 else torch.float8_e5m2


def _fp8_limit(limit):
    return -1.0 if limit is None else float(limit)


def fuse_situ_mul_fp8_quant(
    input: torch.Tensor,
    fp8type: int = 0,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    limit: Optional[float] = -1.0,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiTU (SoftCap-GLU) + per-token FP8 quant for the contiguous layout.

    Matches the SiLU FP8 quant contract: ``output`` is ``float8_e4m3fn``
    (``fp8type=0``) or ``float8_e5m2`` (``fp8type=1``) and ``scales`` is
    float32 ``[tokens, 1]`` with ``scale = max(amax / fp8_max, 1 / (fp8_max * 512))``.
    A positive ``limit`` clamps gate/up to ``[-limit, limit]`` before activation.
    """
    _validate_situ_fp8_args(input, fp8type, situ_beta, situ_linear_beta, limit)
    if input.dim() != 2:
        raise ValueError("fuse_situ_mul_fp8_quant expects a 2-D input")

    tokens, doubled_hidden = input.shape
    hidden = doubled_hidden // 2

    if output is not None:
        if output.shape != (tokens, hidden):
            raise ValueError(f"output must have shape {(tokens, hidden)}, got {tuple(output.shape)}")
        if output.dtype != _fp8_output_dtype(fp8type):
            raise ValueError(f"output dtype must be {_fp8_output_dtype(fp8type)}, got {output.dtype}")
    if scales is not None:
        if scales.shape != (tokens, 1):
            raise ValueError(f"scales must have shape {(tokens, 1)}, got {tuple(scales.shape)}")
        if scales.dtype != torch.float32:
            raise ValueError(f"scales dtype must be float32, got {scales.dtype}")
    if output is None:
        output = torch.empty((tokens, hidden), dtype=_fp8_output_dtype(fp8type), device=input.device)
    if scales is None:
        scales = torch.empty((tokens, 1), dtype=torch.float32, device=input.device)

    op.fuse_situ_mul_fp8_quant(
        input,
        output.view(torch.uint8),
        scales,
        int(fp8type),
        float(situ_beta),
        float(situ_linear_beta),
        _fp8_limit(limit),
    )
    return output, scales


def fuse_situ_mul_fp8_quant_ep(
    input: torch.Tensor,
    fp8type: int = 0,
    tokens_per_expert: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    limit: Optional[float] = None,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    expect_m: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiTU (SoftCap-GLU) + per-token FP8 quant for the EP masked layout.

    ``input`` is ``[experts, tokens, 2 * hidden]`` and ``tokens_per_expert`` is
    int32 ``[experts]`` giving the valid token count of each expert (the same
    tensor as ``masked_m`` in the INT8 SiTU API). Only rows
    ``row < masked_m[e]`` are written; padding rows keep the caller's buffer
    contents. Like the INT8 EP wrapper, the default ``scales`` allocation is
    prefilled with 1.0 so padding rows always hold a finite scale for any
    consumer that scans the whole tensor; padding ``output`` rows are
    untouched. ``expect_m`` is accepted for interface parity with the SiLU FP8
    EP path; the current implementation derives the worklist from the device
    counts and does not need the hint.
    """
    _validate_situ_fp8_args(input, fp8type, situ_beta, situ_linear_beta, limit)
    if input.dim() != 3:
        raise ValueError("fuse_situ_mul_fp8_quant_ep expects a 3-D input")
    if tokens_per_expert is None:
        raise ValueError("tokens_per_expert (masked_m) is required for the EP path")
    if tokens_per_expert.dim() != 1 or tokens_per_expert.shape[0] != input.shape[0]:
        raise ValueError(
            f"tokens_per_expert must have shape ({input.shape[0]},), got {tuple(tokens_per_expert.shape)}"
        )
    if tokens_per_expert.dtype != torch.int32:
        raise ValueError("tokens_per_expert must be int32")

    experts, tokens, doubled_hidden = input.shape
    hidden = doubled_hidden // 2

    if output is not None:
        if output.shape != (experts, tokens, hidden):
            raise ValueError(
                f"output must have shape {(experts, tokens, hidden)}, got {tuple(output.shape)}"
            )
        if output.dtype != _fp8_output_dtype(fp8type):
            raise ValueError(f"output dtype must be {_fp8_output_dtype(fp8type)}, got {output.dtype}")
    if scales is not None:
        if scales.shape != (experts, tokens, 1):
            raise ValueError(
                f"scales must have shape {(experts, tokens, 1)}, got {tuple(scales.shape)}"
            )
        if scales.dtype != torch.float32:
            raise ValueError(f"scales dtype must be float32, got {scales.dtype}")
    if output is None:
        output = torch.empty(
            (experts, tokens, hidden), dtype=_fp8_output_dtype(fp8type), device=input.device
        )
    if scales is None:
        # Padding rows are never written; prefill 1.0 so a consumer that scans
        # the whole tensor sees a finite scale (same convention as the INT8 EP
        # wrapper).
        scales = torch.full((experts, tokens, 1), 1.0, dtype=torch.float32, device=input.device)

    op.fuse_situ_mul_fp8_quant_ep(
        input,
        output.view(torch.uint8),
        scales,
        int(fp8type),
        tokens_per_expert,
        float(situ_beta),
        float(situ_linear_beta),
        _fp8_limit(limit),
        int(expect_m),
    )
    return output, scales
