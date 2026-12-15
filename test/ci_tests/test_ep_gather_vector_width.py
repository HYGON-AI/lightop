# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.moe import ep_gather


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None, reason="HIP required"
)


@pytest.mark.parametrize(
    "dtype,hidden,tokens,topk,specialize_k8",
    [
        pytest.param(torch.float32, 12, 1, 4, False, id="fp32-narrow-row"),
        pytest.param(torch.float64, 6, 1, 4, False, id="fp64-narrow-row"),
        pytest.param(torch.float32, 4096, 256, 4, False, id="fp32-tuned-grid"),
        pytest.param(torch.float16, 128, 3, 4, False, id="fp16"),
        pytest.param(torch.bfloat16, 4096, 256, 4, False, id="bf16-tuned-grid"),
        pytest.param(torch.bfloat16, 128, 3, 8, True, id="bf16-specialized-top8"),
    ],
)
def test_ep_gather_vector_width(dtype, hidden, tokens, topk, specialize_k8):
    device = "cuda"
    rows = min(tokens, 5)
    # Keep the last vector inside allocated storage even on a buggy build.
    # Values after the logical output must stay untouched.
    padding = 8
    input_storage = torch.zeros(rows * hidden + padding, device=device, dtype=dtype)
    inputs = input_storage[: rows * hidden].view(rows, hidden)
    values = torch.arange(rows * hidden, device=device, dtype=torch.float32)
    inputs.copy_(values.remainder(17).sub(8).view_as(inputs))

    experts = torch.arange(topk, device=device, dtype=torch.int32)
    topk_ids = experts.expand(tokens, topk).contiguous()
    weights = ((experts.float() + 1) / 8).expand(tokens, topk).contiguous()
    inv_perm = torch.arange(tokens * topk, device=device, dtype=torch.int32)
    inv_perm = inv_perm.remainder(rows).view(tokens, topk)

    guard_value = 128
    storage = torch.full((tokens * hidden + padding,), guard_value, device=device, dtype=dtype)
    output = storage[: tokens * hidden].view(tokens, hidden)
    guard = storage[tokens * hidden :]
    ep_gather(inputs, topk_ids, weights, inv_perm, None, output, specialize_k8)

    gathered = inputs[inv_perm.long()].float()
    expected = (gathered * weights.unsqueeze(-1)).sum(dim=1).to(dtype)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    torch.testing.assert_close(guard, torch.full_like(guard, guard_value), atol=0, rtol=0)
