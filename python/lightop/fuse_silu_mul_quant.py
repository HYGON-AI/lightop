# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import enum
import torch.nn as nn
##from lightop import op
from . import op
from typing import Optional, Tuple


def _normalize_fp8_limit(limit: Optional[float]) -> float:
    if limit is None:
        return -1.0

    normalized_limit = float(limit)
    if normalized_limit != -1.0 and normalized_limit <= 0:
        raise ValueError(
            f"limit must be -1.0 (disabled) or positive, but got {limit}"
        )
    return normalized_limit


def fuse_silu_and_mul_ep(input: torch.Tensor,
                         output: torch.Tensor,
                         mask_m: torch.Tensor,
                         expect_m: int = -1) -> None:
    """Run masked EP SiLU-and-mul.

    mask_m contains one valid-token count per expert.
    expect_m controls the expected number of launched blocks per expert.
    """
    op.fuse_silu_and_mul_ep(input, output, mask_m, expect_m)

def fuse_silu_and_mul(input: torch.Tensor,
                      output: torch.Tensor,
                      mask_m: Optional[torch.Tensor] = None,
                      expect_m: int = -1) -> None:
    if mask_m is not None:
        fuse_silu_and_mul_ep(input, output, mask_m, expect_m)
        return
    op.fuse_silu_and_mul(input, output)

def fuse_silu_mul_quant(input: torch.Tensor, 
                        num_local_tokens_tensor: Optional[torch.Tensor] = None,
                        topk:int=1,
                        expect_m:int=-1,
                        output: Optional[torch.Tensor] = None,
                        scales: Optional[torch.Tensor] = None,
                        expert_ids: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    leading, d2 = input.shape          # d2 == 2*d
    d = d2 // 2

    if output is None:
        output = torch.empty(leading, d, dtype=torch.int8, device=input.device)
    if scales is None:
        scales = torch.empty((leading, 1),
                            device=input.device,
                            dtype=torch.float32)

    op.fuse_silu_mul_quant(input, output, scales, num_local_tokens_tensor, topk, expect_m, expert_ids)
    return output, scales


def _validate_clamp_quant_smooth_scale(
    input: torch.Tensor,
    smooth_scale: Optional[torch.Tensor],
    hidden: int,
) -> None:
    if smooth_scale is None:
        return
    if smooth_scale.shape != (hidden,):
        raise ValueError(
            f"smooth_scale must have shape ({hidden},), got {smooth_scale.shape}"
        )
    if smooth_scale.dtype != torch.float32:
        raise ValueError("smooth_scale must have torch.float32 dtype")
    if smooth_scale.device != input.device:
        raise ValueError("input and smooth_scale must be on the same device")
    if not smooth_scale.is_contiguous():
        raise ValueError("smooth_scale must be contiguous")


def is_silu_clamp_product_rounding_available() -> bool:
    """Whether the installed native operator supports rounding only the product."""
    return getattr(op, "SILU_CLAMP_QUANT_ROUNDING_VERSION", 0) >= 2


def _run_clamp_quant(operation, args, *, round_silu):
    if round_silu:
        # Omit the new argument so existing native packages retain their ABI.
        return operation(*args)
    if not is_silu_clamp_product_rounding_available():
        raise RuntimeError("native clamp quantization lacks product-only rounding")
    return operation(*args, round_silu=False)


def fuse_silu_mul_clamp_quant(
    input: torch.Tensor,
    limit: float,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    mask_m: Optional[torch.Tensor] = None,
    expect_m: int = -1,
    use_gelu: bool = False,
    smooth_scale: Optional[torch.Tensor] = None,
    num_local_tokens_tensor: Optional[torch.Tensor] = None,
    round_silu: bool = True,
    *,
    prefill_fast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused clamp + SiLU/GELU + mul + per-token INT8 quant.

    When ``use_gelu`` is True, use GELU-compatible ordering:
    GELU -> multiply -> clamp -> optional smooth -> INT8 quant. The default
    SiLU path keeps the original ordering: clamp gate/up -> SiLU -> multiply
    -> optional smooth -> INT8 quant. Smooth scaling is rounded in the input
    dtype before dynamic quantization. With round_silu=False, keep SiLU in
    FP32 through multiplication and round the product once to the input dtype.

    For 2D input, ``num_local_tokens_tensor`` gives the valid row count on
    device. With this count, a positive ``expect_m`` caps the grid size.
    Set ``prefill_fast=True`` to opt into the gfx938 W4A8 prefill kernel for
    aligned BF16 input of shape ``[tokens, 4608]``, a single device count,
    limit 10, and default SiLU and grid options. This kernel treats NaN
    products as zero before computing the row scale. Warm up before graph
    capture to use the lookup table. Other inputs keep the regular dispatch.

    With ``mask_m``, input uses the EP layout ``[experts, tokens, 2 * hidden]``.
    ``mask_m[e]`` gives the valid token count for expert ``e`` and ``expect_m``
    controls the number of blocks per expert. The 2D prefill flag does not
    change EP dispatch.
    """
    if mask_m is not None or (expect_m != -1 and num_local_tokens_tensor is None):
        # EP path; num_local_tokens_tensor instead selects the 2D path,
        # where expect_m is a grid bound.
        if mask_m is None:
            raise ValueError(
                "mask_m is required when expect_m != -1 "
                "(pass num_local_tokens_tensor for the 2D contiguous path)"
            )
        return fuse_silu_mul_clamp_quant_ep(
            input,
            limit,
            mask_m,
            expect_m,
            output,
            scales,
            use_gelu=use_gelu,
            smooth_scale=smooth_scale,
            round_silu=round_silu,
        )

    if input.dim() != 2 or input.shape[-1] % 2 != 0:
        raise ValueError(
            "input must have shape [tokens, 2 * hidden]"
        )
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if limit <= 0:
        raise ValueError("limit must be positive")

    doubled_hidden = input.shape[-1]
    hidden = doubled_hidden // 2
    _validate_clamp_quant_smooth_scale(input, smooth_scale, hidden)
    leading_shape = input.shape[:-1]
    if output is None:
        output = torch.empty(
            (*leading_shape, hidden), dtype=torch.int8, device=input.device
        )
    if scales is None:
        scales = torch.empty(
            (*leading_shape, 1), dtype=torch.float32, device=input.device
        )
    if (
        prefill_fast
        and num_local_tokens_tensor is not None
        and expect_m == -1
        and round_silu
        and not use_gelu
        and smooth_scale is None
    ):
        op._fuse_silu_mul_clamp_quant_prefill(
            input, output, scales, float(limit), num_local_tokens_tensor
        )
        return output, scales
    _run_clamp_quant(
        op.fuse_silu_mul_clamp_quant,
        (
            input,
            output,
            scales,
            float(limit),
            use_gelu,
            smooth_scale,
            num_local_tokens_tensor,
            int(expect_m),
        ),
        round_silu=round_silu,
    )
    return output, scales


def fuse_silu_mul_clamp_quant_ep(
    input: torch.Tensor,
    limit: float,
    mask_m: torch.Tensor,
    expect_m: int = -1,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    use_gelu: bool = False,
    smooth_scale: Optional[torch.Tensor] = None,
    round_silu: bool = True,
    *,
    prefill_fast: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run masked EP clamp, activation, optional smoothing and INT8 quant.

    By default, preallocated flat workspaces with at least 8192 rows and
    expect_m >= 8192 can use the gfx936 BF16 lookup kernel. Set prefill_fast
    to True to allow smaller workspaces, or False to force the regular path.
    Other layouts and graph capture use the regular path. Supplied output
    and scales are filled in place for valid rows only.
    """
    if input.dim() != 3 or input.shape[-1] % 2 != 0:
        raise ValueError(
            "input must have shape [experts, tokens, 2 * hidden]"
        )
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if limit <= 0:
        raise ValueError("limit must be positive")

    experts, tokens, doubled_hidden = input.shape
    hidden = doubled_hidden // 2
    _validate_clamp_quant_smooth_scale(input, smooth_scale, hidden)
    if prefill_fast is None:
        # The flat Prefill workspace is supplied by the caller. Decode passes
        # a small grid hint and lets the wrapper allocate its per-expert output.
        prefill_fast = (
            expect_m >= 8192
            and tokens >= 8192
            and output is not None
            and scales is not None
        )
    if output is None:
        output = torch.empty(
            (experts, tokens, hidden),
            dtype=torch.int8,
            device=input.device,
        )
    if scales is None:
        scales = torch.empty(
            (experts, tokens, 1),
            dtype=torch.float32,
            device=input.device,
        )
    args = (input, output, scales, float(limit), mask_m, expect_m, use_gelu, smooth_scale)
    if (
        prefill_fast
        and experts == 1
        and hidden == 2304
        and round_silu
        and not use_gelu
        and smooth_scale is None
        and input.is_cuda
        and input.device.index == torch.cuda.current_device()
        and not torch.cuda.is_current_stream_capturing()
    ):
        op.fuse_silu_mul_clamp_quant_ep(*args, prefill_fast=True)
    else:
        _run_clamp_quant(op.fuse_silu_mul_clamp_quant_ep, args, round_silu=round_silu)
    return output, scales


def fuse_silu_mul_quant_ep(input: torch.Tensor, 
                        tokens_per_expert: Optional[torch.Tensor] = None,
                        num_local_tokens_tensor: Optional[torch.Tensor] = None,
                        topk:int=1,
                        expect_m:int=-1) -> tuple[torch.Tensor, torch.Tensor]:
    if input.dim() != 3:
        raise ValueError(f"Input tensor must be 3-dimensional [E, T, H], but got shape {input.shape}")

    E, T, H = input.shape
    d = H // 2

    output = torch.empty(E, T, d, dtype=torch.int8, device=input.device)
    scales = torch.empty((E, T, 1),
                        device=input.device,
                        dtype=torch.float32)

    op.fuse_silu_mul_quant_ep(input, output, scales, tokens_per_expert, num_local_tokens_tensor, topk, expect_m)
    return output, scales

def fuse_silu_mul_fp8_quant(input: torch.Tensor, 
                        fp8type:int=0, #floate4m3 = 0, floate5m2 = 1 
                        num_local_tokens_tensor: Optional[torch.Tensor] = None,
                        topk:int=1,
                        expect_m:int=-1,
                        output: Optional[torch.Tensor] = None,
                        scales: Optional[torch.Tensor] = None,
                        expert_ids: Optional[torch.Tensor] = None,
                        limit: Optional[float] = -1.0,
                        per_token_scale: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SwiGLU followed by per-token FP8 quantization.

    A positive ``limit`` applies the DeepSeek V4 clamp in the input dtype
    before activation: ``gate <= limit`` and ``-limit <= up <= limit``.
    The default ``-1.0`` disables the clamp. ``None`` remains accepted for
    backward compatibility and also disables the clamp.
    ``per_token_scale=True`` matches separate BF16 SiLU-and-mul followed by
    per-token E4M3 quantization, including zero/tiny rows without a scale floor.
    It supports unmasked, no-limit BF16 input of shape ``[M, 4096]``.
    """
    normalized_limit = _normalize_fp8_limit(limit)

    leading, d2 = input.shape          # d2 == 2*d
    d = d2 // 2

    if output is None:
        if fp8type==0:
            output = torch.empty(leading, d, dtype=torch.float8_e4m3fn, device=input.device)
        else:
            output = torch.empty(leading, d, dtype=torch.float8_e5m2, device=input.device)
    if scales is None:
        scales = torch.empty((leading, 1),
                            device=input.device,
                            dtype=torch.float32)

    kernel_options = {"per_token_scale": True} if per_token_scale else {}
    op.fuse_silu_mul_fp8_quant(
        input,
        output.view(torch.uint8),
        scales,
        fp8type,
        num_local_tokens_tensor,
        topk,
        expect_m,
        expert_ids,
        normalized_limit,
        **kernel_options,
    )
    return output, scales

def fuse_silu_mul_fp8_quant_ep(input: torch.Tensor,
                        fp8type:int=0, #floate4m3 = 0, floate5m2 = 1 
                        tokens_per_expert: Optional[torch.Tensor] = None,
                        num_local_tokens_tensor: Optional[torch.Tensor] = None,
                        topk:int=1,
                        expect_m:int=-1,
                        limit: Optional[float] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Run EP SwiGLU followed by per-token FP8 quantization.

    When ``limit`` is provided, apply the DeepSeek V4 clamp in the input
    dtype before activation: ``gate <= limit`` and ``-limit <= up <= limit``.
    Leaving it as ``None`` preserves the original unclamped behavior.
    """
    if input.dim() != 3:
        raise ValueError(f"Input tensor must be 3-dimensional [E, T, H], but got shape {input.shape}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when provided, but got {limit}")

    E, T, H = input.shape
    d = H // 2

    if fp8type==0:
        output = torch.empty(E, T, d, dtype=torch.float8_e4m3fn, device=input.device)
    else:
        output = torch.empty(E, T, d, dtype=torch.float8_e5m2, device=input.device)
    scales = torch.empty((E, T, 1),
                        device=input.device,
                        dtype=torch.float32)

    op.fuse_silu_mul_fp8_quant_ep(
        input,
        output.view(torch.uint8),
        scales,
        fp8type,
        tokens_per_expert,
        num_local_tokens_tensor,
        topk,
        expect_m,
        -1.0 if limit is None else limit,
    )
    return output, scales

#通用接口
def fuse_silu_mul_per_token_quant(input: torch.Tensor, 
                        dtype: torch.dtype = torch.int8,
                        num_local_tokens_tensor: Optional[torch.Tensor] = None,
                        topk: int = 1,
                        expect_m: int = -1,
                        output: Optional[torch.Tensor] = None,
                        scales: Optional[torch.Tensor] = None,
                        expert_ids: Optional[torch.Tensor] = None,
                        limit: Optional[float] = -1.0) -> Tuple[torch.Tensor, torch.Tensor]:

    leading, d2 = input.shape          
    d = d2 // 2

    actual_dtype = output.dtype if output is not None else dtype
    normalized_limit = _normalize_fp8_limit(limit)

    if output is None:
        output = torch.empty(leading, d, dtype=actual_dtype, device=input.device)
        
    if scales is None:
        scales = torch.empty((leading, 1),
                             device=input.device,
                             dtype=torch.float32)

    if actual_dtype == torch.int8:
        if normalized_limit != -1.0:
            raise ValueError("limit is only supported for FP8 output")
        op.fuse_silu_mul_quant(input, output, scales, num_local_tokens_tensor, topk, expect_m, expert_ids)
    elif actual_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        # fp8type: floate4m3 = 0, floate5m2 = 1 
        fp8type = 0 if actual_dtype == torch.float8_e4m3fn else 1
        op.fuse_silu_mul_fp8_quant(
            input,
            output.view(torch.uint8),
            scales,
            fp8type,
            num_local_tokens_tensor,
            topk,
            expect_m,
            expert_ids,
            normalized_limit,
        )
    else:
        raise ValueError(f"Unsupported dtype: {actual_dtype}. Supported dtypes are torch.int8, torch.float8_e4m3fn, torch.float8_e5m2")

    return output, scales

def moe_swiglu_dynamic_quant(
    scatter_tokens: torch.Tensor, 
    smooth: torch.Tensor, 
    experts_tokens_count: torch.Tensor,
    experts_tokens_start: torch.Tensor,
    beta: float = 1.0  
):
    
    leading, d2 = scatter_tokens.shape 
    d = d2 // 2
    
    output = torch.empty((leading, d), dtype=torch.int8, device=scatter_tokens.device)
    scales = torch.empty((leading, 1), dtype=torch.float32, device=scatter_tokens.device)
    
    op.moe_swiglu_dynamic_quant(
        scatter_tokens, 
        smooth, 
        experts_tokens_count, 
        experts_tokens_start, 
        output, 
        scales,
        beta  
    )
    
    return output, scales

def relu2(input: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(input)
    
    op.relu2_opt(output, input)
    return output
