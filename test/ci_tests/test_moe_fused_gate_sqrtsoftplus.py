# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
from lightop.moe import moe_fused_gate_sqrtsoftplus_v41_hcu_fused
import torch

from lightop.moe import moe_fused_gate_sqrtsoftplus


def reference_moe_fused_gate_sqrtsoftplus(
    input,
    bias,
    topk,
    num_fused_shared_experts=0,
    renormalize=True,
    routed_scaling_factor=1.0,
    apply_routed_scaling_factor_on_output=False,
):
    scores = torch.sqrt(torch.log1p(torch.exp(input.float())))
    selection_scores = scores + bias.float()
    num_rows, num_experts = input.shape
    topk_routed = topk - num_fused_shared_experts

    _, topk_ids = torch.topk(selection_scores, k=topk_routed, dim=-1)
    topk_weights = torch.gather(scores, dim=1, index=topk_ids)
    routed_sum = topk_weights.sum(dim=-1, keepdim=True)

    if num_fused_shared_experts > 0:
        shared_ids = torch.arange(
            num_experts,
            num_experts + num_fused_shared_experts,
            device=input.device,
            dtype=torch.int64,
        )
        shared_ids = shared_ids.unsqueeze(0).expand(num_rows, -1)
        shared_weights = routed_sum / routed_scaling_factor
        shared_weights = shared_weights.expand(num_rows, num_fused_shared_experts)
        topk_ids = torch.cat([topk_ids, shared_ids], dim=-1)
        topk_weights = torch.cat([topk_weights, shared_weights], dim=-1)

    norm = routed_sum if renormalize else 1.0
    topk_weights = topk_weights / norm
    if apply_routed_scaling_factor_on_output:
        topk_weights = topk_weights * routed_scaling_factor

    return topk_weights.float(), topk_ids.int()


def check_case(
    num_rows,
    topk,
    num_fused_shared_experts,
    renormalize=True,
    routed_scaling_factor=2.5,
    apply_routed_scaling_factor_on_output=False,
):
    torch.manual_seed(0)
    input = torch.randn(num_rows, 256, device="cuda", dtype=torch.float32)
    bias = torch.randn(256, device="cuda", dtype=torch.float32)

    ref_weights, ref_ids = reference_moe_fused_gate_sqrtsoftplus(
        input,
        bias,
        topk,
        num_fused_shared_experts,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )
    opt_weights, opt_ids = moe_fused_gate_sqrtsoftplus(
        input,
        bias,
        topk,
        num_fused_shared_experts,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    )

    assert torch.equal(ref_ids, opt_ids), (ref_ids, opt_ids)
    assert torch.allclose(ref_weights, opt_weights, rtol=1e-5, atol=1e-5), (
        ref_weights,
        opt_weights,
    )


def test_moe_fused_gate_sqrtsoftplus():
    assert torch.cuda.is_available(), "CUDA/ROCm is required"
    for num_rows in [1, 16, 256, 513]:
        check_case(num_rows, topk=6, num_fused_shared_experts=0)
        check_case(num_rows, topk=6, num_fused_shared_experts=1)
        check_case(
            num_rows,
            topk=6,
            num_fused_shared_experts=1,
            apply_routed_scaling_factor_on_output=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx936', reason='X3 HCU gate requires gfx936')
@pytest.mark.parametrize("count_dtype", [torch.int32, torch.int64])
def test_sixth_expert_tie_and_padding(count_dtype):
    logits = torch.zeros((3, 512), device="cuda")
    bias = torch.full((512,), -4.0, device="cuda")
    bias[:5] = 8
    bias[5:7] = 4
    valid = torch.tensor([2], device="cuda", dtype=count_dtype)
    step = torch.nextafter(bias[5], bias[0])
    # At this bias, adding sqrt(log(2)) rounds the first adjacent input to a
    # tie; the second adjacent bias crosses the sixth/seventh rank boundary.
    for sixth, selected in [(4.0, 5), (step, 5), (torch.nextafter(step, bias[0]), 6)]:
        bias[6] = sixth
        w, ids = moe_fused_gate_sqrtsoftplus_v41_hcu_fused(logits, bias, 6, 0, True, 1.5, False, valid, int32_ids=True)
        assert ids.dtype == torch.int32 and w.dtype == torch.float32
        assert ids[:2].tolist() == [[0, 1, 2, 3, 4, selected]] * 2
        torch.testing.assert_close(w[:2], torch.full_like(w[:2], 1 / 6), rtol=1e-6, atol=0)
        assert torch.count_nonzero(ids[2]) == 0 and torch.count_nonzero(w[2]) == 0


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx936', reason='X3 HCU gate requires gfx936')
def test_special_logits_and_bias_free_weights():
    x = torch.full((2, 512), -100.0, device="cuda")
    x[0, :8] = torch.tensor([4., 3., 2., 1., 0., -1., -2., float('nan')], device="cuda")
    x[1] = float('-inf')
    bias = torch.zeros((512,), device='cuda')
    bias[6] = 20.
    w, ids = moe_fused_gate_sqrtsoftplus_v41_hcu_fused(x, bias, 6, 0, True, 1.5, True)
    assert ids[0].tolist() == [6, 0, 1, 2, 3, 4]
    assert ids[1].tolist() == [6, 0, 1, 2, 3, 4]
    raw = torch.sqrt(torch.nn.functional.softplus(x[0, ids[0].long()]))
    torch.testing.assert_close(w[0], raw / raw.sum() * 1.5, rtol=4e-6, atol=1e-7)
    assert torch.count_nonzero(w[1]) == 0


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx936', reason='X3 HCU gate requires gfx936')
def test_empty_batch():
    logits = torch.empty((0, 512), device='cuda')
    w, ids = moe_fused_gate_sqrtsoftplus_v41_hcu_fused(logits, logits.new_zeros(512), 6)
    assert w.shape == ids.shape == (0, 6)

if __name__ == "__main__":
    test_moe_fused_gate_sqrtsoftplus()
    print("moe_fused_gate_sqrtsoftplus passed")
