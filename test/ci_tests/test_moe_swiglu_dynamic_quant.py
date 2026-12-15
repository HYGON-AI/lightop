# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop import moe_swiglu_dynamic_quant


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None, reason="HIP required"
)


@pytest.mark.parametrize(
    "tokens,hidden,dtype",
    [
        (16383, 4096, torch.bfloat16),
        (16384, 4096, torch.bfloat16),
        (16385, 4096, torch.bfloat16),
        (16384, 4096, torch.float16),
        (16384, 3072, torch.bfloat16),
    ],
)
def test_moe_swiglu_dynamic_quant_expert_routing(tokens, hidden, dtype):
    device = "cuda"
    # Repeated offsets exercise leading, interior and trailing empty experts.
    counts = [0, 1, 0, 117, 3, 257, 511, 1023, 0, 17, 53, 767, 73, 5, 0, 0]
    counts[-2] = tokens - sum(counts)
    counts = torch.tensor(counts, device=device, dtype=torch.int32)
    starts = counts.cumsum(dim=0, dtype=torch.int32) - counts
    experts = torch.arange(counts.numel(), device=device)
    row_experts = experts.repeat_interleave(counts, output_size=tokens)

    even_columns = (torch.arange(hidden, device=device) % 2) == 0
    multiplier = (experts + 1).float().unsqueeze(1)
    smooth = torch.where(even_columns, multiplier, multiplier / (multiplier + 4))
    up = torch.where(even_columns, 1.0, -1.0)
    scatter = torch.ones((tokens, 2 * hidden), device=device, dtype=dtype)
    scatter[:, hidden:] = up
    scatter[::257, hidden:] = 0

    output, scales = moe_swiglu_dynamic_quant(scatter, smooth, counts, starts)

    # Use a PyTorch reference per expert. The constant gate avoids differences
    # at INT8 rounding ties while the smooth values identify the routed expert.
    gate = torch.nn.functional.silu(torch.ones((), device=device)).to(dtype).float()
    values = gate * up * smooth
    absmax = values.abs().amax(dim=1, keepdim=True)
    expected = (values * (127 / absmax)).round().to(torch.int8)[row_experts]
    expected_scales = (absmax / 127)[row_experts]
    expected[::257] = 0
    expected_scales[::257] = 0

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=1e-6, atol=1e-8)
