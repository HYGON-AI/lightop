# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.tensor import reduce_max, reduce_min


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("rows,width", [(17, 16383), (17, 16384), (1024, 16384), (17, 32768)])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("out_mode", [True, False])
def test_reduce_extreme(rows, width, largest, out_mode):
    rng = torch.Generator(device="cuda").manual_seed(7)
    x = torch.rand((rows, width), device="cuda", dtype=torch.float32, generator=rng)
    x[0, 7] = x[0, 1309] = float("nan")
    x[1].fill_(float("inf") if largest else -float("inf"))
    x[2].fill_(0)
    x[2, 0] = -0.0
    x[3, 5] = x[3, width - 7] = 100.0 if largest else -100.0
    expected = (torch.max if largest else torch.min)(x, dim=-1)
    out = None if not out_mode else (torch.empty_like(expected.values), torch.empty_like(expected.indices))
    run = reduce_max if largest else reduce_min

    values, indices = run(x, out=out)

    torch.testing.assert_close(values, expected.values, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(values[2]), torch.signbit(expected.values[2]))
    assert torch.equal(indices, expected.indices)
    if out is not None:
        assert values is out[0] and indices is out[1]


def test_reduce_extreme_cpu_autograd():
    x = torch.arange(24, dtype=torch.float64).reshape(4, 6).requires_grad_()
    for run, ref in [(reduce_max, torch.max), (reduce_min, torch.min)]:
        values, indices = run(x)
        expected = ref(x, dim=-1)
        torch.testing.assert_close(values, expected.values)
        torch.testing.assert_close(indices, expected.indices)
        assert torch.autograd.grad(values.sum(), x)[0].sum().item() == 4
