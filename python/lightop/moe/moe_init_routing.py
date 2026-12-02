# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""MoE routing: sort tokens by assigned expert and gather rows into expert-
contiguous groups, feeding group_matmul_gelu_quant.

The same-dtype path sorts, gathers and counts rows with Torch. The FP8
output path also applies dynamic per-token quantization before gathering.
"""

import torch


def moe_init_routing(
    x: torch.Tensor, topk_ids: torch.Tensor, expert_num: int, *, quantize_fp8: bool = False
):
    """Group tokens by expert.

    x: [seq, hidden]. topk_ids: [seq, topk] expert assignment per token slot.
    Returns (expanded_x, expanded_row_idx, group_list, sorted_expert_ids):
    expanded_x: [seq*topk, hidden] rows reordered into expert-contiguous
    blocks. expanded_row_idx: [seq*topk] original row index per output row.
    group_list: [expert_num] row count per expert. sorted_expert_ids:
    [seq*topk] expert id per output row (non-decreasing).
    With quantize_fp8, x must be BF16 and expanded_x is E4M3FN. A fifth
    result contains one FP32 dequantization scale per expanded row.
    """
    assert x.is_cuda and topk_ids.is_cuda

    seq, hidden = x.shape
    topk = topk_ids.shape[1]

    flat_expert_ids = topk_ids.reshape(-1)
    flat_row_idx = torch.arange(seq, device=x.device).repeat_interleave(topk)

    sort_order = torch.argsort(flat_expert_ids, stable=True)
    sorted_expert_ids = flat_expert_ids[sort_order]
    expanded_row_idx = flat_row_idx[sort_order]

    group_list = torch.bincount(sorted_expert_ids, minlength=expert_num)

    if quantize_fp8:
        if x.dtype != torch.bfloat16 or hidden <= 0:
            raise ValueError("FP8 output requires BF16 input with positive hidden size")
        from lightop.quant.fp8 import per_token_quant_fp8

        # Scales are token-local, so repeated rows can reuse the same encoding.
        if seq:
            quantized, scale = per_token_quant_fp8(x.contiguous())
        else:
            quantized = x.to(torch.float8_e4m3fn)
            scale = torch.empty((0, 1), device=x.device, dtype=torch.float32)
        expanded_x = quantized.view(torch.uint8).index_select(0, expanded_row_idx)
        expanded_scale = scale.squeeze(-1).index_select(0, expanded_row_idx)
        return (
            expanded_x.view(torch.float8_e4m3fn), expanded_row_idx,
            group_list, sorted_expert_ids, expanded_scale,
        )

    expanded_x = x.index_select(0, expanded_row_idx)
    return expanded_x, expanded_row_idx, group_list, sorted_expert_ids


__all__ = ["moe_init_routing"]
