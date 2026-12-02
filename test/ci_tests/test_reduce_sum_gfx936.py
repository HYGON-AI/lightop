# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop import mean as lightop_mean
from lightop import sum as lightop_sum


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None, reason="HIP required"
)


@pytest.mark.parametrize(
    "rows,cols",
    [
        (17, 4096),
        (17, 8192),
        (17, 16384),
        (4095, 4096),
        (4096, 4096),
        (1023, 8192),
        (1024, 8192),
        (1023, 16384),
        (1024, 16384),
    ],
)
def test_fp32_reduce_sum_last_dim(rows, cols):
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((rows, cols), device="cuda", generator=generator)
    result = lightop_sum(x, keepdim=True)
    torch.testing.assert_close(result, torch.sum(x, dim=-1, keepdim=True), rtol=2e-5, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_reduce_sum(dtype):
    x = torch.arange(5 * 8192, device="cuda", dtype=torch.int32)
    x = x.remainder(17).sub(8).to(dtype).reshape(5, 8192)
    torch.testing.assert_close(lightop_sum(x), torch.sum(x, dim=-1), rtol=0, atol=0)


@pytest.mark.parametrize("cols", [2048, 8200])
def test_neighboring_fp32_widths(cols):
    generator = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn((17, cols), device="cuda", generator=generator)
    torch.testing.assert_close(lightop_sum(x), torch.sum(x, dim=-1), rtol=2e-5, atol=2e-3)


def test_other_reductions():
    generator = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn((17, 4096), device="cuda", generator=generator)
    torch.testing.assert_close(lightop_sum(x, dim=0), torch.sum(x, dim=0), rtol=2e-5, atol=2e-3)
    torch.testing.assert_close(lightop_mean(x), torch.mean(x, dim=-1), rtol=2e-5, atol=1e-6)
