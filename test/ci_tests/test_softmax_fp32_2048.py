# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.attention.softmax import FuseSoftmax


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None, reason="HIP required"
)


@pytest.mark.parametrize(
    "dtype,rows,cols",
    [
        (torch.float32, 17, 2048),
        (torch.float32, 1023, 2048),
        (torch.float32, 1024, 2048),
        (torch.float32, 1025, 2048),
        (torch.float32, 3072, 2048),
        (torch.float32, 3073, 2048),
        (torch.float32, 17, 2040),
        (torch.float32, 17, 2056),
        (torch.float16, 17, 2048),
        (torch.bfloat16, 17, 2048),
    ],
)
def test_softmax_last_dim(dtype, rows, cols):
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((rows, cols), dtype=dtype, device="cuda", generator=generator)
    result = FuseSoftmax(dim=-1).eval()(x)
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(result, torch.softmax(x, dim=-1), rtol=rtol, atol=1e-6)


@pytest.mark.parametrize("dim,rows", [(-1, 1024), (0, 17)])
def test_softmax_noncontiguous_input(dim, rows):
    generator = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn((2048, rows), device="cuda", generator=generator).t()
    result = FuseSoftmax(dim=dim).eval()(x)
    torch.testing.assert_close(result, torch.softmax(x, dim=dim), rtol=1e-4, atol=1e-6)


def test_softmax_training_path():
    generator = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn((17, 2048), device="cuda", generator=generator, requires_grad=True)
    weight = torch.randn(x.shape, device="cuda", generator=generator)
    result = FuseSoftmax(dim=-1).train()(x)
    expected = torch.softmax(x, dim=-1)
    grad = torch.autograd.grad(result, x, grad_outputs=weight)[0]
    expected_grad = torch.autograd.grad(expected, x, grad_outputs=weight)[0]
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-4, atol=2e-6)
