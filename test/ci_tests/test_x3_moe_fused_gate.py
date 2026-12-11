# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""X3 group-1 gate chooses six experts by biased score and returns bias-free FP32 weights."""
import pytest
import torch

from lightop.moe import moe_fused_gate_sqrtsoftplus_x3_hcu

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936",
    reason="X3 HCU gate requires gfx936",
)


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
        w, ids = moe_fused_gate_sqrtsoftplus_x3_hcu(logits, bias, True, 1.5, False, valid)
        assert ids.dtype == torch.int32 and w.dtype == torch.float32
        assert ids[:2].tolist() == [[0, 1, 2, 3, 4, selected]] * 2
        torch.testing.assert_close(w[:2], torch.full_like(w[:2], 1 / 6), rtol=1e-6, atol=0)
        assert torch.count_nonzero(ids[2]) == 0 and torch.count_nonzero(w[2]) == 0


def test_special_logits_and_bias_free_weights():
    x = torch.full((2, 512), -100.0, device="cuda")
    x[0, :8] = torch.tensor([4., 3., 2., 1., 0., -1., -2., float('nan')], device="cuda")
    x[1] = float('-inf')
    bias = torch.zeros((512,), device='cuda')
    bias[6] = 20.
    w, ids = moe_fused_gate_sqrtsoftplus_x3_hcu(x, bias, True, 1.5, True, None)
    assert ids[0].tolist() == [6, 0, 1, 2, 3, 4]
    assert ids[1].tolist() == [6, 0, 1, 2, 3, 4]
    raw = torch.sqrt(torch.nn.functional.softplus(x[0, ids[0].long()]))
    torch.testing.assert_close(w[0], raw / raw.sum() * 1.5, rtol=4e-6, atol=1e-7)
    assert torch.count_nonzero(w[1]) == 0


def test_empty_batch():
    logits = torch.empty((0, 512), device='cuda')
    w, ids = moe_fused_gate_sqrtsoftplus_x3_hcu(logits, logits.new_zeros(512))
    assert w.shape == ids.shape == (0, 6)
