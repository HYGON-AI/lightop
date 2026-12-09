# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from .. import op


def csa2_store_token_index_int8(values, data, scales, slots, valid):
    """Quantize BF16 token keys [M, 128] to per-token INT8 + FP32 scale at physical slots."""
    op.csa2_store_token_index_int8(values, data, scales, slots, valid)


def csa2_fused_candidate_logits_int8(
    q_int8, k_int8, k_scales, weights, blocks, requests, table, ratio
):
    """Fused CSA2 candidate resolution and INT8 MMAC logits on HCU (gfx936/gfx938)."""
    return op.csa2_fused_candidate_logits_int8(
        q_int8, k_int8, k_scales, weights, blocks, requests, table, int(ratio)
    )


def csa2_gather_logical_ids(blocks, pos, ratio):
    """Map selected candidate positions [Q, K] directly to logical token IDs from coarse blocks."""
    return op.csa2_gather_logical_ids(blocks, pos, int(ratio))


__all__ = [
    "csa2_store_token_index_int8",
    "csa2_fused_candidate_logits_int8",
    "csa2_gather_logical_ids",
]
