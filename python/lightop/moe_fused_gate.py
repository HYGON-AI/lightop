# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch
import enum
import torch.nn as nn
#from lightop import op
from . import op

def moe_fused_gate(
    x,
    bias,
    num_expert_group,
    topk_group,
    topk,
    n_share_experts_fusion,
    routed_scaling_factor,
    apply_routed_scaling_factor_on_output=True,
    output_indices_int64=False,
):
    return op.moe_fused_gate(
        x,
        bias,
        num_expert_group,
        topk_group,
        topk,
        n_share_experts_fusion,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
        output_indices_int64,
    )


def kimi_k2_moe_fused_gate(
    x,
    bias,
    topk,
    renormalize=True,
    routed_scaling_factor=1.0,
    apply_routed_scaling_factor_on_output=False,
):
    return op.kimi_k2_moe_fused_gate(
        x,
        bias,
        topk,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )


def moe_fused_gate_sqrtsoftplus(
    x,
    bias,
    topk,
    num_fused_shared_experts=0,
    renormalize=True,
    routed_scaling_factor=1.0,
    apply_routed_scaling_factor_on_output=False,
):
    return op.moe_fused_gate_sqrtsoftplus(
        x,
        bias,
        topk,
        num_fused_shared_experts,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )


def moe_fused_gate_sqrtsoftplus_v41_hcu(
    x,
    bias,
    topk,
    num_fused_shared_experts=0,
    renormalize=True,
    routed_scaling_factor=1.0,
    apply_routed_scaling_factor_on_output=False,
):
    return op.moe_fused_gate_sqrtsoftplus_v41_hcu(
        x,
        bias,
        topk,
        num_fused_shared_experts,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )


def moe_fused_gate_sqrtsoftplus_v41_hcu_fused(
    x,
    bias,
    topk,
    num_fused_shared_experts=0,
    renormalize=True,
    routed_scaling_factor=1.0,
    apply_routed_scaling_factor_on_output=False,
    num_token_non_padded=None,
    *,
    int32_ids=False,
    logical_to_physical_map=None,
    padding_id=0,
):
    """Route experts with zeroed padding. On gfx936, 512 experts support Top6.

    Supports FP32/BF16 logits, optional logical_to_physical_map, and custom padding_id.
    """
    return op.moe_fused_gate_sqrtsoftplus_v41_hcu_fused(
        x, bias, topk, num_fused_shared_experts, renormalize,
        routed_scaling_factor, apply_routed_scaling_factor_on_output,
        num_token_non_padded,
        int32_ids,
        logical_to_physical_map,
        padding_id,
    )


def moe_fused_gate_sqrtsoftplus_v41_hcu_deepep(
    x,
    bias,
    topk,
    num_fused_shared_experts=0,
    renormalize=True,
    routed_scaling_factor=1.0,
    apply_routed_scaling_factor_on_output=False,
    num_token_non_padded=None,
):
    """V4.1 routing with final DeepEP int64 IDs (-1) and zero padding weights.

    The valid row count stays on device and can change between graph replays."""
    return op.moe_fused_gate_sqrtsoftplus_v41_hcu_deepep(
        x, bias, topk, num_fused_shared_experts, renormalize,
        routed_scaling_factor, apply_routed_scaling_factor_on_output,
        num_token_non_padded,
    )
