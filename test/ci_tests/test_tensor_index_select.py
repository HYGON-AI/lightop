# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.tensor import index_select


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("count", [1023, 1024, 4096])
@pytest.mark.parametrize("preallocated", [False, True])
def test_index_select_gpu(count, preallocated):
    rng = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((2048, 1024), device="cuda", dtype=torch.bfloat16, generator=rng)
    index = torch.randint(x.size(0), (count * 2,), device=x.device, generator=rng)[::2]
    expected = torch.index_select(x, 0, index)
    out = torch.empty_like(expected) if preallocated else None
    actual = index_select(x, 0, index, out=out, assume_valid=True)
    if preallocated:
        assert actual is out
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_index_select_default_gradient_and_indices():
    x = torch.arange(24, dtype=torch.float64).reshape(4, 6).requires_grad_()
    index = torch.tensor([0, 2, 2])
    result = index_select(x, -2, index)
    torch.testing.assert_close(result, torch.index_select(x, -2, index))
    assert torch.autograd.grad(result.sum(), x)[0].sum().item() == 18
