# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import inspect

import pytest
import torch

from lightop import gemm_ops
from lightop._lmslim_native.quantize import quant_ops


def test_hipblaslt_w8a8_channelwise_gemm_is_direct_public_binding():
    assert (
        gemm_ops.hipblaslt_w8a8_channelwise_gemm
        is quant_ops.hipblaslt_w8a8_channelwise_gemm
    )
    assert list(
        inspect.signature(gemm_ops.hipblaslt_w8a8_channelwise_gemm).parameters
    ) == [
        "a", "b", "scale_a", "scale_b", "m", "n", "k",
        "transpose_flag", "out_dtype", "bias"
    ]


@pytest.mark.parametrize(
    "in_dtype,out_dtype,with_bias",
    [
        (torch.int8, torch.float16, True),
        (torch.int8, torch.bfloat16, True),
        (torch.float8_e4m3fn, torch.bfloat16, False),
    ],
)
def test_hipblaslt_w8a8_channelwise_gemm_matches_torch(in_dtype, out_dtype, with_bias):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")
    if in_dtype == torch.float8_e4m3fn:
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        if not arch.startswith("gfx938"):
            pytest.skip("requires gfx938 FP8 channelwise GEMM")

    torch.manual_seed(17)
    m, n, k = 128, 256, 512
    a = torch.randint(-8, 8, (1, m, k), device="cuda", dtype=torch.int8).to(in_dtype)
    b = torch.randint(-8, 8, (1, n, k), device="cuda", dtype=torch.int8).to(in_dtype)
    scale_a = torch.rand((1, m, 1), device="cuda", dtype=torch.float32) * 0.05
    scale_b = torch.rand((1, n, 1), device="cuda", dtype=torch.float32) * 0.05
    bias = torch.randn((1, n), device="cuda", dtype=out_dtype) if with_bias else None

    ok, actual = gemm_ops.hipblaslt_w8a8_channelwise_gemm(
        a, b, scale_a, scale_b, m, n, k, "NT", out_dtype, bias
    )
    expected = torch.matmul(
        a.float() * scale_a, (b.float() * scale_b).transpose(-1, -2)
    )
    if bias is not None:
        expected = expected + bias.float().unsqueeze(1)
    expected = expected.to(out_dtype)
    torch.cuda.synchronize()

    assert ok
    torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.02)
