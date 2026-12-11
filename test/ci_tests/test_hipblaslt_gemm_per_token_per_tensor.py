# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FP8 GEMM: FP32 per-token/scalar scaling and optional bias before BF16 cast.

Run with pytest -q test/ci_tests/test_hipblaslt_gemm_per_token_per_tensor.py.
The oracle retains the FP32 intermediate used by the existing Linear fallback.
"""

import pytest
import torch

from lightop.gemm_ops import hipblaslt_gemm_per_token_per_tensor


def test_public_binding_uses_native_gemm_family():
    from lightop._lmslim_native.quantize.quant_ops import hipblaslt_gemm_per_token_per_tensor as native

    assert hipblaslt_gemm_per_token_per_tensor is native


@pytest.fixture(scope="module")
def hcu():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires an HCU device")
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        hipblaslt_gemm_per_token_per_tensor(*_inputs(device, 128, 128, 128, bias=False))
    except RuntimeError as exc:
        if "No FP8 per-token/per-tensor BLASLt algorithm" not in str(exc):
            raise
        pytest.skip("requires per-token/per-tensor E4M3FN GEMM support")
    return device


def _inputs(device, m=17, n=64, k=128, bias=True, scalar=True):
    torch.manual_seed(17)
    a = torch.randn((m, k), device=device).to(torch.float8_e4m3fn)
    w = torch.randn((n, k), device=device).to(torch.float8_e4m3fn).t()
    sa = torch.rand((m, 1), device=device) * 0.2 + 0.01
    sw = torch.tensor(0.07, device=device)
    if not scalar:
        sw = sw.reshape(1)
    b = torch.randn((n,), device=device, dtype=torch.bfloat16) if bias else None
    return a, w, sa, sw, b


def _reference(a, w, sa, sw, bias):
    one = torch.ones((1,), device=a.device, dtype=torch.float32)
    raw = torch._scaled_mm(a, w, scale_a=one, scale_b=one, out_dtype=torch.float32)
    out = (raw * sa) * sw
    if bias is not None:
        out = out + bias
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("shape", [(1, 16, 32), (17, 64, 128), (129, 128, 256)])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_matches_fp32_fallback(hcu, shape, bias, scalar):
    args = _inputs(hcu, *shape, bias=bias, scalar=scalar)
    actual = hipblaslt_gemm_per_token_per_tensor(*args)
    expected = _reference(*args)
    assert actual.shape == expected.shape and actual.is_contiguous()
    assert actual.dtype == torch.bfloat16 and actual.device == args[0].device
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.015625)


def test_scale_and_bias_axes_exact(hcu):
    m, n, k = 17, 64, 32
    a = torch.ones((m, k), device=hcu).to(torch.float8_e4m3fn)
    w = torch.ones((n, k), device=hcu).to(torch.float8_e4m3fn).t()
    sa = torch.arange(1, m + 1, device=hcu, dtype=torch.float32).reshape(m, 1) / 128
    sw = torch.tensor(0.125, device=hcu)
    bias = torch.arange(n, device=hcu, dtype=torch.bfloat16) / 16
    actual = hipblaslt_gemm_per_token_per_tensor(a, w, sa, sw, bias)
    expected = ((k * sa) * sw + bias).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_plan_refreshes_pointers_on_nondefault_stream(hcu):
    first = _inputs(hcu)
    hipblaslt_gemm_per_token_per_tensor(*first)
    args = _inputs(hcu)
    args[2].mul_(2)
    args[3].mul_(0.5)
    args[4].add_(1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = hipblaslt_gemm_per_token_per_tensor(*args)
        expected = _reference(*args)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.015625)


def test_graph_replay_reads_updated_scales(hcu):
    args = _inputs(hcu)
    hipblaslt_gemm_per_token_per_tensor(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = hipblaslt_gemm_per_token_per_tensor(*args)
    args[2].mul_(2)
    args[3].mul_(0.5)
    args[4].add_(1)
    graph.replay()
    torch.testing.assert_close(output, _reference(*args), rtol=0.016, atol=0.015625)


@pytest.mark.parametrize("invalid", ["weight_layout", "activation_scale", "weight_scale", "bias", "output"])
def test_rejects_invalid_contract(hcu, invalid):
    args = list(_inputs(hcu))
    kwargs = {}
    if invalid == "weight_layout":
        args[1] = args[1].contiguous()
    elif invalid == "activation_scale":
        args[2] = args[2].flatten()
    elif invalid == "weight_scale":
        args[3] = args[3].repeat(args[1].shape[1])
    elif invalid == "bias":
        args[4] = args[4].float()
    else:
        kwargs["out_dtype"] = torch.float32
    with pytest.raises((RuntimeError, ValueError)):
        hipblaslt_gemm_per_token_per_tensor(*args, **kwargs)


def test_fake_tensor_output_contract():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        a = torch.empty((17, 128), dtype=torch.float8_e4m3fn)
        w = torch.empty((64, 128), dtype=torch.float8_e4m3fn).t()
        result = hipblaslt_gemm_per_token_per_tensor(a, w, torch.empty((17, 1)), torch.empty(()))
        assert result.shape == (17, 64) and result.dtype == torch.bfloat16
