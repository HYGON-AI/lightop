# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.activation import gelu, silu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", ["gelu", "silu"])
@pytest.mark.parametrize("out_mode", ["allocate", "preallocated", "inplace"])
def test_elementwise_activation(dtype, name, out_mode):
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(16385, device="cuda", dtype=dtype, generator=generator).mul_(2)
    x[:5] = torch.tensor([0.0, -0.0, float("nan"), float("inf"), -float("inf")], device=x.device, dtype=dtype)
    expected = getattr(torch.nn.functional, name)(x)
    call = gelu if name == "gelu" else silu
    out = None if out_mode == "allocate" else x if out_mode == "inplace" else torch.empty_like(x)
    result = call(x, out=out)
    if out is not None:
        assert result is out
    torch.testing.assert_close(result, expected, rtol=2e-2, atol=1e-4, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("count", [8191, 8192, 131072, 131073])
@pytest.mark.parametrize("name", ["gelu", "silu"])
def test_activation_out_boundaries(name, count):
    x = torch.linspace(-5, 5, count, device="cuda", dtype=torch.float32)
    op = gelu if name == "gelu" else silu
    out = torch.empty_like(x)
    assert op(x, out=out) is out
    torch.testing.assert_close(out, getattr(torch.nn.functional, name)(x), rtol=2e-5, atol=1e-6)


def test_activation_cpu_fallback():
    x = torch.randn((4, 17), dtype=torch.float64).T.requires_grad_()
    torch.testing.assert_close(gelu(x, "tanh"), torch.nn.functional.gelu(x, approximate="tanh"))
    torch.testing.assert_close(silu(x), torch.nn.functional.silu(x))
    torch.autograd.grad((gelu(x).sum() + silu(x).sum()), x)
