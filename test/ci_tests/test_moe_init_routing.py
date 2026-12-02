# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Correctness checks for moe_init_routing."""

import pytest
import torch

from lightop.moe.group_matmul_gelu_quant import (
    group_matmul_gelu_quant,
    group_matmul_gelu_quant_fp8,
)
from lightop.moe.moe_init_routing import moe_init_routing


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("seq,topk,expert_num,hidden", [
    (1, 1, 4, 16),
    (37, 3, 8, 64),
    (256, 4, 16, 128),
])
def test_matches_reference(seq, topk, expert_num, hidden):
    torch.manual_seed(0)
    x = torch.randn(seq, hidden, dtype=torch.bfloat16, device="cuda")
    topk_ids = torch.randint(0, expert_num, (seq, topk), dtype=torch.int64, device="cuda")

    expanded_x, expanded_row_idx, group_list, sorted_expert_ids = moe_init_routing(
        x, topk_ids, expert_num
    )

    # Each output row must be exactly the source row it claims to come from.
    assert torch.equal(expanded_x, x.index_select(0, expanded_row_idx))

    # Output rows must be grouped by expert, non-decreasing expert id.
    assert torch.all(sorted_expert_ids[1:] >= sorted_expert_ids[:-1])

    # group_list must match the per-expert row counts actually emitted.
    assert torch.equal(group_list, torch.bincount(sorted_expert_ids, minlength=expert_num))

    # Each input token must appear topk times in the output.
    assert expanded_row_idx.numel() == seq * topk
    counts_per_token = torch.bincount(expanded_row_idx, minlength=seq)
    assert torch.equal(counts_per_token, torch.full((seq,), topk, device="cuda"))

    # Compare all (token, expert) assignments, preserving repeated pairs.
    assert torch.all((sorted_expert_ids >= 0) & (sorted_expert_ids < expert_num))
    token_ids = torch.arange(seq, device=topk_ids.device)[:, None]
    expected_pairs = (token_ids * expert_num + topk_ids).flatten()
    actual_pairs = expanded_row_idx * expert_num + sorted_expert_ids
    torch.testing.assert_close(actual_pairs.sort().values, expected_pairs.sort().values)


def test_empty_input():
    x = torch.randn(0, 8, dtype=torch.bfloat16, device="cuda")
    topk_ids = torch.zeros(0, 2, dtype=torch.int64, device="cuda")
    expanded_x, expanded_row_idx, group_list, sorted_expert_ids = moe_init_routing(x, topk_ids, 4)
    assert expanded_x.shape == (0, 8)
    assert expanded_row_idx.numel() == 0
    assert torch.equal(group_list, torch.zeros(4, dtype=group_list.dtype, device="cuda"))
    assert sorted_expert_ids.numel() == 0


@pytest.mark.parametrize("quantize_fp8", [False, True])
def test_uneven_routing_feeds_grouped_matmul(quantize_fp8):
    x = torch.arange(128, device="cuda", dtype=torch.float32).remainder(8).to(torch.bfloat16)
    x = x[None, :] * torch.tensor([0, 1, -2, 4], device="cuda", dtype=torch.bfloat16)[:, None]
    ids = torch.tensor([[2, 0], [2, 1], [0, 2], [2, 0]], device="cuda")
    result = moe_init_routing(x, ids, 4, quantize_fp8=quantize_fp8)
    expanded, row_ids, counts, sorted_experts = result[:4]
    torch.testing.assert_close(row_ids, torch.tensor([0, 2, 3, 1, 0, 1, 2, 3], device="cuda"))
    torch.testing.assert_close(counts, torch.tensor([3, 1, 4, 0], device="cuda"))
    torch.testing.assert_close(
        sorted_experts, torch.tensor([0, 0, 0, 1, 2, 2, 2, 2], device="cuda"),
    )
    source = x.index_select(0, row_ids)
    weight = torch.ones((4, 128, 128), device="cuda", dtype=torch.bfloat16) / 128
    expected, expected_scale = group_matmul_gelu_quant(source, weight, counts)

    if quantize_fp8:
        scale = result[4]
        assert expanded.dtype == torch.float8_e4m3fn
        torch.testing.assert_close(scale, source.float().abs().amax(dim=1) / 448.0)
        torch.testing.assert_close(expanded.float() * scale[:, None], source.float(), rtol=0.04, atol=0)
        actual, actual_scale = group_matmul_gelu_quant_fp8(
            expanded, scale, weight.to(torch.float8_e4m3fn),
            torch.ones((4, 128), device="cuda"), counts,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=1)
        torch.testing.assert_close(actual_scale, expected_scale, rtol=0.07, atol=1e-6)
    else:
        torch.testing.assert_close(expanded, source)
        actual, actual_scale = group_matmul_gelu_quant(expanded, weight, counts)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_scale, expected_scale)
