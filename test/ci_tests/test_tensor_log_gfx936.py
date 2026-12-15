# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.tensor import log


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("count", [8191, 8192, 8193, 65536, 524288, 524289, 1048576])
@pytest.mark.parametrize("out_mode", ["allocate", "out", "inplace"])
def test_log_bf16(count, out_mode):
    rng = torch.Generator(device="cuda").manual_seed(7)
    x = torch.rand(count, device="cuda", dtype=torch.bfloat16, generator=rng).mul_(4)
    x[:8] = torch.tensor([0.0, -0.0, -1.0, float("nan"), float("inf"),
                          -float("inf"), 2.0 ** -130, 1.0], dtype=x.dtype, device=x.device)
    expected = torch.log(x)
    out = None if out_mode == "allocate" else x if out_mode == "inplace" else torch.empty_like(x)

    result = log(x, out=out)

    if out is not None:
        assert result is out
    torch.testing.assert_close(result, expected, rtol=8e-3, atol=1e-4, equal_nan=True)


def test_log_pytorch_fallback_and_gradient():
    x = torch.rand((8, 24), dtype=torch.float64).add_(0.1).T.requires_grad_()
    result = log(x)
    torch.testing.assert_close(result, torch.log(x))
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x)[0], x.detach().reciprocal())
