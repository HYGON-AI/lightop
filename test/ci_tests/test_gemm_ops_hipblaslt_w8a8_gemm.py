# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import gc
import inspect

import pytest
import torch

from lightop import gemm_ops
from lightop._lmslim_native.quantize import quant_ops


def test_hipblaslt_w8a8_gemm_is_direct_public_binding():
    assert gemm_ops.hipblaslt_w8a8_gemm is quant_ops.hipblaslt_w8a8_gemm
    assert list(inspect.signature(gemm_ops.hipblaslt_w8a8_gemm).parameters) == [
        "a",
        "b",
        "scale_a",
        "scale_b",
        "m",
        "n",
        "k",
        "transpose_flag",
        "out_dtype",
        "bias",
    ]


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_hipblaslt_w8a8_gemm_matches_torch(out_dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")

    torch.manual_seed(7)
    m, n, k = 128, 256, 512
    a = torch.randint(-8, 8, (1, m, k), device="cuda", dtype=torch.int8)
    b = torch.randint(-8, 8, (1, n, k), device="cuda", dtype=torch.int8)
    scale_a = torch.rand((1, m, 1), device="cuda", dtype=torch.float32) * 0.05
    scale_b = torch.rand((1, n, 1), device="cuda", dtype=torch.float32) * 0.05
    bias = torch.randn((1, n), device="cuda", dtype=out_dtype)

    ok, actual = gemm_ops.hipblaslt_w8a8_gemm(
        a, b, scale_a, scale_b, m, n, k, "NT", out_dtype, bias
    )
    torch.cuda.synchronize()

    expected = torch.matmul(
        a.float() * scale_a, (b.float() * scale_b).transpose(-1, -2)
    ).squeeze(0)
    expected = (expected + bias.float().squeeze(0)).to(out_dtype)

    assert ok
    torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.02)


@pytest.mark.parametrize(
    ("first_dtype", "second_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_hipblaslt_w8a8_gemm_no_bias_after_bias_does_not_leak_state(
    first_dtype, second_dtype
):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")

    def _run_case(m, n, k, out_dtype, use_bias):
        a_cpu = torch.randint(-16, 17, (m, k), dtype=torch.int8)
        b_cpu = torch.randint(-16, 17, (n, k), dtype=torch.int8)
        bias_cpu = torch.randn(n, dtype=torch.float32) if use_bias else None

        a = a_cpu.to("cuda")
        b = b_cpu.to("cuda")
        scale_a = torch.full((m, 1), 0.01, device="cuda", dtype=torch.float32)
        scale_b = torch.full((n, 1), 0.01, device="cuda", dtype=torch.float32)
        bias = (
            bias_cpu.to(device="cuda", dtype=out_dtype)
            if bias_cpu is not None
            else None
        )

        ok, out = gemm_ops.hipblaslt_w8a8_gemm(
            a, b, scale_a, scale_b, m, n, k, "NT", out_dtype, bias=bias
        )
        torch.cuda.synchronize()

        expected = (a_cpu.float() @ b_cpu.float().T) * 0.0001
        if bias_cpu is not None:
            expected = expected + bias_cpu
        expected = expected.to(out_dtype)

        actual = out.cpu()
        assert ok
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.02)

    torch.manual_seed(4)
    _run_case(m=32, n=136, k=320, out_dtype=first_dtype, use_bias=True)
    gc.collect()
    torch.cuda.empty_cache()
    _run_case(m=32, n=512, k=1024, out_dtype=second_dtype, use_bias=False)


@pytest.mark.parametrize("channelwise", [False, True])
def test_descriptor_refreshes_bias_and_scales_across_streams(channelwise):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")

    from lightop import op

    # Use pybind directly: a fallback must not hide stale descriptor state.
    # Keep every buffer alive, so stale pointers produce a deterministic mismatch.
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    inputs, results = [], []
    for i, has_bias in enumerate((True, True, False, False, True, False, True, True)):
        dtype = torch.bfloat16 if i % 2 else torch.float16
        name = "bf16" if i % 2 else "fp16"
        m, n, k = (32, 136, 320) if i % 3 else (128, 256, 512)
        with torch.cuda.stream(streams[i % 2]):
            a = torch.ones((m, k), device="cuda", dtype=torch.int8)
            b = torch.ones((n, k), device="cuda", dtype=torch.int8)
            sa = torch.full((m, 1), (i + 1) / 64, device="cuda", dtype=torch.float32)
            sb = torch.full((n, 1), (i + 2) / 128, device="cuda", dtype=torch.float32)
            bias = torch.full((n,), i + 1, dtype=dtype, device="cuda") if has_bias else None
            out = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
            alpha = torch.tensor(1, dtype=torch.int32, device="cpu")
            beta = torch.tensor(0, dtype=torch.int32, device="cpu")
            inputs.append((a, b, sa, sb, bias))
            try:
                if channelwise:
                    out = op._lmslimquant_hipblaslt_gemm_channelwise(
                        b, a, sb, sa, dtype, n, m, k, 1, "TN", alpha, beta, bias,
                    )
                else:
                    getattr(op, f"_lmslimquant_blaslt_w8a8_{name}_gemm")(
                        b, a, sb, sa, out, m, n, k, 1, "TN", alpha, beta, bias,
                    )
            except op.HipBlasLtUnavailableError as exc:
                pytest.skip(f"requires native INT8 support: {exc}")
            expected = k * (i + 1) * (i + 2) / 8192 + (i + 1 if has_bias else 0)
            results.append((out, expected))
    for stream in streams:
        stream.synchronize()
    for actual, expected in results:
        torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=0, atol=0)
