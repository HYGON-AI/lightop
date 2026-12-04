# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.norm import gemma_rmsnorm, rms_norm


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.mark.parametrize(
    "rows,width,dtype,limit,gemma,inplace",
    [
        (511, 4096, torch.bfloat16, -1.0, False, False),
        (512, 4096, torch.bfloat16, -1.0, False, False),
        (512, 4096, torch.bfloat16, -1.0, False, True),
        (513, 4096, torch.bfloat16, -1.0, False, False),
        (1024, 4096, torch.bfloat16, -1.0, False, False),
        (1024, 4096, torch.bfloat16, -1.0, False, True),
        (288, 4096, torch.bfloat16, -1.0, False, False),
        (17, 4080, torch.bfloat16, -1.0, False, False),
        (17, 4096, torch.float16, -1.0, False, False),
        (17, 4096, torch.bfloat16, 0.3, False, False),
        (17, 4096, torch.bfloat16, -1.0, True, False),
    ],
)
def test_rms_norm_reference(rows, width, dtype, limit, gemma, inplace):
    rng = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((rows, width), device="cuda", dtype=dtype, generator=rng)
    weight = torch.randn(width, device="cuda", dtype=dtype, generator=rng)
    eps = 1e-5
    xf = x.float()
    ref = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    ref *= weight.float() + int(gemma)
    if limit >= 0:
        ref.clamp_(-limit, limit)
    out = None if inplace else torch.empty_like(x)

    result = gemma_rmsnorm(x, weight, eps, out) if gemma else rms_norm(x, weight, eps, out, limit)

    assert result is (x if inplace else out)
    torch.testing.assert_close(result, ref.to(dtype), rtol=2e-2, atol=2e-2)
