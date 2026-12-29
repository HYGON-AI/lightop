# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native expert-parallel data movement APIs."""

from __future__ import annotations

import os
from typing import Optional

import torch

from .. import op as lightop_native

ep_build_m_indices = lightop_native.ep_build_m_indices
ep_gather = lightop_native.ep_gather
ep_scatter = lightop_native.ep_scatter

# ep_gather instantiates one kernel per supported top-k bucket.
_MOE_GATHER_MAX_TOPK = 16


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "") == "1"


def _is_provided(tensor: Optional[torch.Tensor]) -> bool:
    return isinstance(tensor, torch.Tensor) and tensor.numel() > 0


def moe_gather_sp_res_range(
    num_tokens: int,
    sp_size: int = 1,
    sp_rank: int = 0,
) -> tuple[int, int, int]:
    if sp_size > 1:
        num_res_tokens_per_rank = (num_tokens + sp_size - 1) // sp_size
        res_token_start = sp_rank * num_res_tokens_per_rank
        res_token_end = min(res_token_start + num_res_tokens_per_rank, num_tokens)
    else:
        num_res_tokens_per_rank = 1
        res_token_start = 0
        res_token_end = num_tokens
    return res_token_start, res_token_end, num_res_tokens_per_rank


def moe_gather_should_apply_residual(
    residual_tokens: Optional[torch.Tensor],
    res_token_start: int,
    res_token_end: int,
    res_scale: float,
) -> bool:
    if residual_tokens is None:
        return False
    if not isinstance(residual_tokens, torch.Tensor):
        return False
    if residual_tokens.numel() == 0:
        return False
    if res_token_end <= res_token_start:
        return False
    if res_scale == 0.0:
        return False
    return True


def _build_inv_perm_from_scatter_token_id(
    scatter_token_id: torch.Tensor,
    num_tokens: int,
    topk: int,
) -> torch.Tensor:
    """Build ``[num_tokens, topk]`` row indices without host synchronization.

    ``ep_gather`` already implements weighted gather from an ``inv_perm`` table;
    this helper only adapts the dense ``scatter_token_id`` layout to that table.
    Rows are assigned in ascending scatter-row order, matching the Python
    fallback that shipped with the original wrapper.
    """
    device = scatter_token_id.device
    inv_perm = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=device)
    if topk <= 0 or num_tokens <= 0 or scatter_token_id.numel() == 0:
        return inv_perm

    ids = scatter_token_id.to(torch.int64).reshape(-1)
    rows = torch.arange(ids.numel(), dtype=torch.int64, device=device)
    valid = (ids >= 0) & (ids < num_tokens)
    ids = ids[valid]
    rows = rows[valid]
    if ids.numel() == 0:
        return inv_perm

    # Pack (token_id, row) into one unique int64 key so the ordering is
    # deterministic even if the backend sort is not stable.
    row_shift = 1 << 32
    packed = ids * row_shift + rows
    order = torch.argsort(packed)
    sorted_ids = ids[order]
    sorted_rows = rows[order]
    counts = torch.bincount(sorted_ids, minlength=num_tokens)
    starts = torch.cumsum(counts, dim=0) - counts
    rank = torch.arange(sorted_ids.numel(), dtype=torch.int64, device=device)
    rank = rank - starts[sorted_ids]
    keep = rank < topk
    inv_perm[sorted_ids[keep], rank[keep]] = sorted_rows[keep].to(torch.int32)
    return inv_perm


def moe_gather_build_inv_perm(
    scatter_token_id: torch.Tensor,
    num_tokens: int,
    topk: int,
) -> torch.Tensor:
    """Build the dense ``[num_tokens, topk]`` gather index used by ``ep_gather``."""
    if not isinstance(scatter_token_id, torch.Tensor):
        raise TypeError("scatter_token_id must be a torch.Tensor")
    if scatter_token_id.dtype != torch.int32:
        raise TypeError("scatter_token_id must be int32")
    if not scatter_token_id.is_contiguous():
        raise ValueError("scatter_token_id must be contiguous")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if topk <= 0 or topk > _MOE_GATHER_MAX_TOPK:
        raise ValueError(f"topk must be in (0, {_MOE_GATHER_MAX_TOPK}]")
    if scatter_token_id.numel() != num_tokens * topk:
        raise ValueError("scatter_token_id length must be num_tokens * topk")
    return _build_inv_perm_from_scatter_token_id(scatter_token_id, num_tokens, topk)


def _validate_moe_gather_inputs(
    scatter_tokens: torch.Tensor,
    scatter_token_id: torch.Tensor,
    scatter_token_weight: torch.Tensor,
    convergent_tokens: Optional[torch.Tensor],
    residual_tokens: Optional[torch.Tensor],
    num_tokens: int,
) -> None:
    if scatter_tokens.dim() != 2:
        raise ValueError("scatter_tokens must be 2-D [dispatch_tokens, hidden_size]")
    if not scatter_tokens.is_cuda:
        raise ValueError("scatter_tokens must be a CUDA/HIP tensor")
    if scatter_tokens.dtype != torch.bfloat16:
        raise TypeError("scatter_tokens must be bfloat16")
    if not scatter_tokens.is_contiguous():
        raise ValueError("scatter_tokens must be contiguous")
    if scatter_token_id.dtype != torch.int32:
        raise TypeError("scatter_token_id must be int32")
    if not scatter_token_id.is_contiguous():
        raise ValueError("scatter_token_id must be contiguous")
    if scatter_token_weight.dtype != torch.float32:
        raise TypeError("scatter_token_weight must be float32")
    if not scatter_token_weight.is_contiguous():
        raise ValueError("scatter_token_weight must be contiguous")

    dispatch_tokens = scatter_tokens.size(0)
    if scatter_token_id.dim() != 1 or scatter_token_id.size(0) != dispatch_tokens:
        raise ValueError("scatter_token_id shape must be [dispatch_tokens]")
    if scatter_token_weight.dim() != 1 or scatter_token_weight.size(0) != dispatch_tokens:
        raise ValueError("scatter_token_weight shape must be [dispatch_tokens]")
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if scatter_token_id.device != scatter_tokens.device:
        raise ValueError("scatter_token_id must be on the scatter_tokens device")
    if scatter_token_weight.device != scatter_tokens.device:
        raise ValueError("scatter_token_weight must be on the scatter_tokens device")

    hidden_size = scatter_tokens.size(1)
    if _is_provided(convergent_tokens):
        if convergent_tokens.dtype != torch.bfloat16:
            raise TypeError("convergent_tokens must be bfloat16")
        if tuple(convergent_tokens.shape) != (num_tokens, hidden_size):
            raise ValueError("convergent_tokens shape must be [num_tokens, hidden_size]")
        if not convergent_tokens.is_contiguous():
            raise ValueError("convergent_tokens must be contiguous")
        if convergent_tokens.device != scatter_tokens.device:
            raise ValueError("convergent_tokens must be on the scatter_tokens device")
    if _is_provided(residual_tokens):
        if residual_tokens.dim() != 2 or residual_tokens.size(1) != hidden_size:
            raise ValueError(
                "residual_tokens shape must be [res_rows, hidden_size] or [1, hidden_size]"
            )
        if residual_tokens.dtype != torch.bfloat16:
            raise TypeError("residual_tokens must be bfloat16")
        if residual_tokens.device != scatter_tokens.device:
            raise ValueError("residual_tokens must be on the scatter_tokens device")


def moe_gather(
    scatter_tokens: torch.Tensor,
    scatter_token_id: torch.Tensor,
    scatter_token_weight: torch.Tensor,
    num_tokens: int,
    convergent_tokens: Optional[torch.Tensor] = None,
    residual_tokens: Optional[torch.Tensor] = None,
    res_token_start: Optional[int] = None,
    res_token_end: Optional[int] = None,
    res_scale: float = 1.0,
    sp_size: int = 1,
    sp_rank: int = 0,
    inv_perm: Optional[torch.Tensor] = None,
    *,
    expert_out: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather expert outputs back to tokens (custom_ops-compatible API).

    Reuses the existing ``ep_gather`` HIP kernel for the weighted gather. This
    wrapper only adapts the dense ``scatter_token_id`` / ``scatter_token_weight``
    layout to ``inv_perm`` and optionally folds in a residual slice. The result
    is an accumulator when ``convergent_tokens`` is supplied, so callers can
    keep the historical "add into an existing output" behaviour. ``residual_tokens``
    is the SP-local slice of ``res_token_end - res_token_start`` rows (or one
    broadcast row); it is added starting at ``res_token_start``. Dropped and
    out-of-range ids are skipped, and an internally allocated output is fully
    initialized even when no dispatch row contributes.
    """
    if expert_out is not None:
        scatter_tokens = expert_out
    if output is not None:
        convergent_tokens = output

    if res_token_start is None or res_token_end is None:
        res_token_start, res_token_end, _ = moe_gather_sp_res_range(
            num_tokens, sp_size=sp_size, sp_rank=sp_rank
        )
    if not 0 <= res_token_start <= res_token_end <= num_tokens:
        raise ValueError("residual token range must satisfy 0 <= start <= end <= num_tokens")

    _validate_moe_gather_inputs(
        scatter_tokens,
        scatter_token_id,
        scatter_token_weight,
        convergent_tokens,
        residual_tokens,
        num_tokens,
    )

    dispatch_tokens = scatter_tokens.size(0)
    hidden_size = scatter_tokens.size(1)
    device = scatter_tokens.device

    if _env_flag("MOE_GATHER_CHECK_TOKEN_ID") and dispatch_tokens > 0:
        token_id_min = int(scatter_token_id.amin().item())
        token_id_max = int(scatter_token_id.amax().item())
        if token_id_min < 0 or token_id_max >= num_tokens:
            raise ValueError(
                "scatter_token_id out of range: "
                f"min={token_id_min} max={token_id_max} num_tokens={num_tokens}"
            )

    output_provided = _is_provided(convergent_tokens)
    apply_residual = moe_gather_should_apply_residual(
        residual_tokens, res_token_start, res_token_end, res_scale
    )
    if apply_residual:
        res_rows = res_token_end - res_token_start
        if residual_tokens.size(0) not in (1, res_rows):
            raise ValueError(
                "residual_tokens must be the SP-local slice with "
                f"res_rows={res_rows} rows (or one broadcast row)"
            )
    use_aten_fallback = hidden_size % 8 != 0 or _env_flag("MOE_GATHER_USE_ATEN")

    if output_provided:
        output_tensor = convergent_tokens
    elif (
        dispatch_tokens == 0
        or hidden_size == 0
        or apply_residual
        or use_aten_fallback
    ):
        # Paths that skip rows or add into a prior value need an initialized
        # buffer; the vectorized assign path below overwrites every row.
        output_tensor = torch.zeros(
            (num_tokens, hidden_size), dtype=scatter_tokens.dtype, device=device
        )
    else:
        output_tensor = torch.empty(
            (num_tokens, hidden_size), dtype=scatter_tokens.dtype, device=device
        )

    if apply_residual:
        output_tensor[res_token_start:res_token_end].add_(
            residual_tokens[:res_rows], alpha=float(res_scale)
        )

    if dispatch_tokens == 0 or hidden_size == 0:
        return output_tensor

    def _aten_accumulate() -> torch.Tensor:
        if not (output_provided or apply_residual):
            output_tensor.zero_()
        weighted = (
            scatter_tokens.float() * scatter_token_weight.float().unsqueeze(1)
        ).to(torch.bfloat16)
        ids = scatter_token_id.to(torch.int64)
        valid = (ids >= 0) & (ids < num_tokens)
        output_tensor.index_add_(0, ids[valid], weighted[valid])
        return output_tensor

    # ep_gather requires hidden_size to be a multiple of its bf16 vector width.
    # Keep the historical aten fallback for other shapes, but skip dropped /
    # out-of-range rows just like the ep_gather index path does.
    if use_aten_fallback:
        return _aten_accumulate()

    if _is_provided(inv_perm):
        if inv_perm.dtype != torch.int32:
            raise TypeError("inv_perm must be int32")
        if inv_perm.dim() != 2 or inv_perm.size(0) != num_tokens:
            raise ValueError("inv_perm shape must be [num_tokens, topk]")
        if inv_perm.device != scatter_tokens.device:
            raise ValueError("inv_perm must be on the scatter_tokens device")
        inv_perm_tensor = inv_perm.contiguous()
        topk = inv_perm_tensor.size(1)
        if topk <= 0 or topk > _MOE_GATHER_MAX_TOPK:
            raise ValueError(f"topk must be in (0, {_MOE_GATHER_MAX_TOPK}]")
    else:
        ids = scatter_token_id.to(torch.int64).reshape(-1)
        valid_ids = ids[(ids >= 0) & (ids < num_tokens)]
        if valid_ids.numel() == 0:
            if not (output_provided or apply_residual):
                output_tensor.zero_()
            return output_tensor
        max_multiplicity = int(
            torch.bincount(valid_ids, minlength=num_tokens).max().item()
        )
        if max_multiplicity > _MOE_GATHER_MAX_TOPK:
            return _aten_accumulate()
        topk = max_multiplicity
        inv_perm_tensor = _build_inv_perm_from_scatter_token_id(
            scatter_token_id, num_tokens, topk
        )

    valid = inv_perm_tensor >= 0
    safe_rows = inv_perm_tensor.to(torch.int64).clamp_min(0)
    gather_weights = scatter_token_weight.index_select(0, safe_rows.reshape(-1))
    gather_weights = gather_weights.reshape(num_tokens, topk)
    gather_weights = torch.where(
        valid, gather_weights, torch.zeros_like(gather_weights)
    )

    ep_gather(
        scatter_tokens,
        inv_perm_tensor,
        gather_weights,
        inv_perm_tensor,
        None,
        output_tensor,
        False,
        output_provided or apply_residual,
    )
    return output_tensor


__all__ = [
    "shared_gateup_int8_epilogue",
    "ep_permute_int8_small",
    "ep_build_m_indices",
    "ep_gather",
    "ep_scatter",
    "moe_gather",
    "moe_gather_build_inv_perm",
    "moe_gather_sp_res_range",
    "moe_gather_should_apply_residual",
]


def ep_permute_int8_small(
    input, scales, topk_ids, expert_map, local_experts, alignment=128, output=None
):
    """Gather INT8 rows and FP32 scales in stable expert order on wave64.

    ``input`` must be contiguous with shape [M, K] and K divisible by 16.
    ``topk_ids`` can contain at most 2048 routes for up to 64 local experts.
    Each expert's rows are padded to a multiple of ``alignment`` (64 or 128).
    For R routes, E local experts and alignment A, the workspace reserves
    ``R + min(R, E) * (A - 1)`` rows rounded up to a multiple of A. A supplied
    ``output`` must match this capacity exactly and must not overlap any input.
    Both INT8 buffers require 16-byte alignment.

    Return ``(payload, scales, expert_ids, inverse)``. Negative or unmapped
    routes have an inverse index of -1. Padding rows have an expert ID of -1
    and unspecified payload and scale values.
    """
    if not hasattr(lightop_native, "ep_permute_int8_small"):
        raise RuntimeError("ep_permute_int8_small requires a rebuilt LightOp extension")
    return tuple(
        lightop_native.ep_permute_int8_small(
            input, scales, topk_ids, expert_map, local_experts, alignment, output
        )
    )


def shared_gateup_int8_epilogue(
    partials,
    xscale=None,
    wscale=None,
    router_columns=352,
    limit=7.0,
    output=None,
    output_scales=None,
):
    """Apply the shared expert's gated activation and quantize each row on wave64.

    BF16 ``partials[M, 768]`` are already scaled and require both scales to be
    omitted. An INT32 workspace requires FP32 token scales ``xscale[M, 1]``
    and 768 FP32 channel scales in ``wscale``. Each of the four split-K
    partitions stores the router tiles before six pairs of 32 x 64 gate
    and up tiles per row block.

    The kernel scales INT32 sums by ``xscale * wscale`` and rounds to BF16.
    The kernel rounds ``min(SiLU(gate), limit) * clamp(up, -limit, limit)``
    to BF16 before symmetric quantization across all 384 channels.
    Return INT8 values [M, 384] and FP32 scales [M, 1].

    The input and channel scales require 16-byte alignment. The INT8 output
    requires 4-byte alignment. Outputs must not overlap each other or inputs.
    """
    if not hasattr(lightop_native, "shared_gateup_int8_epilogue"):
        raise RuntimeError(
            "shared_gateup_int8_epilogue requires a rebuilt LightOp extension"
        )
    return tuple(
        lightop_native.shared_gateup_int8_epilogue(
            partials, xscale, wscale, router_columns, limit, output, output_scales
        )
    )
