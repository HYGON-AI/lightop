# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic W8A8 failure paths, independent of the installed algorithm set."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightop import gemm_ops, op
from lightop._lmslim_native.quantize import quant_ops


@pytest.fixture
def host_ops(monkeypatch):
    # Execute the real CUDA custom-op wrappers on small CPU tensors. Only the
    # pybind calls are stubbed; no CPU dispatch kernels are installed globally.
    for name in (
        "blaslt_w8a8_fp16_gemm", "blaslt_w8a8_bf16_gemm",
        "hipblaslt_gemm_channelwise", "hipblaslt_gemm_channelwise_kme",
        "hipblaslt_gemm_blockwise",
    ):
        monkeypatch.setattr(torch.ops.lmslim, name, getattr(quant_ops, name + "_wrapper"))
    props = SimpleNamespace(gcnArchName="gfx938:sramecc+")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    return props


def _mock_native(monkeypatch, name, **kwargs):
    native = Mock(**kwargs)
    monkeypatch.setattr(op, "_lmslimquant_" + name, native)
    return native


@pytest.mark.parametrize("dtype,name", [(torch.float16, "fp16"), (torch.bfloat16, "bf16")])
@pytest.mark.parametrize("route", ["legacy", "channelwise", "torch"])
def test_legacy_output_on_success_or_fallback(monkeypatch, host_ops, dtype, name, route):
    m, n, k = 1, 3, 2
    a = torch.tensor([[1, 2]], dtype=torch.int8)
    b = torch.tensor([[2, 3], [1, -1], [4, 1]], dtype=torch.int8)
    sa, sb = torch.tensor([[0.5]]), torch.tensor([[1.0], [2.0], [0.5]])
    bias = torch.tensor([1, -1, 2], dtype=dtype)
    expected = ((a.float() @ b.float().T) * sa * sb.T + bias).to(dtype)

    def legacy(*args):
        if route == "legacy":
            args[4].copy_(expected)
        else:
            args[4].fill_(float("nan"))
            raise op.HipBlasLtUnavailableError("no algorithm")

    first = _mock_native(monkeypatch, f"blaslt_w8a8_{name}_gemm", side_effect=legacy)
    second = _mock_native(monkeypatch, "hipblaslt_gemm_channelwise", return_value=expected[None])
    if route == "torch":
        second.side_effect = op.HipBlasLtUnavailableError("HIPBLAS_STATUS_NOT_SUPPORTED")
    reference = Mock(wraps=quant_ops._channelwise_gemm_torch)
    monkeypatch.setattr(quant_ops, "_channelwise_gemm_torch", reference)
    with pytest.warns(RuntimeWarning, match="m=1, n=3, k=2") if route != "legacy" else nullcontext():
        ok, result = gemm_ops.hipblaslt_w8a8_gemm(a, b, sa, sb, m, n, k, "NT", dtype, bias)
    assert ok and result.shape == (m, n)
    torch.testing.assert_close(result, expected)
    first.assert_called_once()
    assert second.call_count == int(route != "legacy")
    assert reference.call_count == int(route == "torch")
    if second.called:
        assert second.call_args.args[4:10] == (dtype, n, m, k, 1, "TN")


@pytest.mark.parametrize("kme", [False, True])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_channelwise_batched_fallback(monkeypatch, host_ops, kme, dtype):
    host_ops.gcnArchName = "gfx928"
    suffix = "_kme" if kme else ""
    native = _mock_native(monkeypatch, "hipblaslt_gemm_channelwise" + suffix,
                          side_effect=op.HipBlasLtUnavailableError("no algorithm"))
    a = torch.arange(12).reshape(2, 2, 3).to(dtype)
    b = torch.arange(24).reshape(2, 4, 3).to(dtype)
    sa = torch.arange(1, 5).float().reshape(2, 2, 1) / 8
    sb = torch.arange(1, 9).float().reshape(2, 4, 1) / 16
    bias = torch.arange(8).reshape(2, 4).bfloat16()
    api = getattr(gemm_ops, "hipblaslt_w8a8_channelwise_gemm" + suffix)
    with pytest.warns(RuntimeWarning, match=r"channelwise.*falling back to Torch"):
        ok, result = api(a, b, sa, sb, 2, 4, 3, "NT", torch.bfloat16, bias)
    native.assert_called_once()
    expected = (torch.bmm(a.float(), b.float().mT) * sa * sb.mT + bias[:, None]).bfloat16()
    assert ok and result.shape == (2, 2, 4)
    torch.testing.assert_close(result, expected)


def test_non_gfx928_kme_keeps_2d_torch_route(monkeypatch, host_ops):
    native = _mock_native(monkeypatch, "hipblaslt_gemm_channelwise_kme")
    a = torch.ones(2, 4, dtype=torch.int8)
    b = torch.ones(3, 4, dtype=torch.int8)
    ok, result = gemm_ops.hipblaslt_w8a8_channelwise_gemm_kme(
        a, b, torch.ones(2, 1), torch.ones(3, 1), 2, 3, 4, "NT", torch.float16,
    )
    native.assert_not_called()
    assert ok
    torch.testing.assert_close(result, torch.full((2, 3), 4, dtype=torch.float16))


@pytest.mark.parametrize("width,mode", [(64, 2), (128, 1)])
@pytest.mark.parametrize("route", ["gfx936", "native", "fallback"])
def test_blockwise_route_shape_and_tail_blocks(monkeypatch, host_ops, width, mode, route):
    m, n, k = 2, width + 3, width + 1
    a = torch.ones(m, k).to(torch.float8_e4m3fn)
    b = torch.ones(k, n).to(torch.float8_e4m3fn)
    sa = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    sb = torch.tensor([[1.0, 3.0], [2.0, 4.0]])
    bias = torch.arange(n, dtype=torch.float16)
    expected = ((sa * torch.tensor([width, 1])) @ sb).repeat_interleave(width, dim=1)[:, :n]
    expected = (expected + bias).half()
    native = _mock_native(monkeypatch, "hipblaslt_gemm_blockwise", return_value=expected[None])
    if route == "gfx936":
        host_ops.gcnArchName = "gfx936"
    elif route == "fallback":
        native.side_effect = op.HipBlasLtUnavailableError("no algorithm")
    reference = Mock(wraps=quant_ops._blockwise_gemm_torch)
    monkeypatch.setattr(quant_ops, "_blockwise_gemm_torch", reference)
    with pytest.warns(RuntimeWarning, match="blockwise") if route == "fallback" else nullcontext():
        ok, result = gemm_ops.hipblaslt_w8a8_blockwise_gemm(
            a, b, sa, sb, m, n, k, "NN", torch.float16, gemm_ops.BlockSize(mode), bias,
        )
    assert ok
    torch.testing.assert_close(result, expected if route == "gfx936" else expected[None])
    assert reference.call_count == int(route != "native")
    assert native.call_count == int(route != "gfx936")
    if native.called:
        assert native.call_args.args[4:11] == (torch.float16, n, m, k, 1, "NN", mode)


@pytest.mark.parametrize("error", [torch.OutOfMemoryError("OOM"), RuntimeError("execution failed"),
                                   ValueError("invalid input"), RuntimeError("no algorithm")])
def test_unrelated_errors_are_not_retried(monkeypatch, host_ops, error):
    legacy = _mock_native(monkeypatch, "blaslt_w8a8_fp16_gemm", side_effect=error)
    channel = _mock_native(monkeypatch, "hipblaslt_gemm_channelwise", side_effect=error)
    block = _mock_native(monkeypatch, "hipblaslt_gemm_blockwise", side_effect=error)
    a = torch.ones(2, 2, dtype=torch.int8)
    s = torch.ones(2, 1)
    args = (a, a, s, s, 2, 2, 2, "NT", torch.float16)
    with pytest.raises(type(error)) as exc:
        gemm_ops.hipblaslt_w8a8_gemm(*args)
    assert exc.value is error
    legacy.assert_called_once()
    channel.assert_not_called()
    with pytest.raises(type(error)) as exc:
        gemm_ops.hipblaslt_w8a8_channelwise_gemm(*args)
    assert exc.value is error
    channel.assert_called_once()
    fp8 = a.to(torch.float8_e4m3fn)
    with pytest.raises(type(error)) as exc:
        gemm_ops.hipblaslt_w8a8_blockwise_gemm(fp8, fp8, s, s[:1], 2, 2, 2, "NN", torch.float16, 1)
    assert exc.value is error
    block.assert_called_once()


def test_legacy_rejects_batch_before_allocating_2d_output():
    a = torch.ones(2, 3, 4, dtype=torch.int8)
    s = torch.ones(2, 3, 1)
    with pytest.raises(ValueError, match="batch=1"):
        gemm_ops.hipblaslt_w8a8_gemm(a, a, s, s, 3, 3, 4, "NT", torch.float16)


@pytest.mark.parametrize("batch,flags,mode,match", [
    (2, "NN", 1, "batch=1"), (1, "NT", 1, "requires NN"),
    (1, "NN", 0, "block mode"), (1, "", 1, "transpose flags"),
])
def test_direct_pybind_rejects_invalid_blockwise_before_launch(batch, flags, mode, match):
    x = torch.ones(2, 2).to(torch.float8_e4m3fn)
    s = torch.ones(2, 1)
    for _ in range(3):
        with pytest.raises(RuntimeError, match=match) as exc:
            op._lmslimquant_hipblaslt_gemm_blockwise(
                x, x, s[:1], s, torch.float16, 2, 2, 2, batch, flags, mode,
                torch.tensor(1.0), torch.tensor(0.0), None,
            )
        assert not isinstance(exc.value, op.HipBlasLtUnavailableError)


def test_direct_pybind_unsupported_dtype_is_an_exception_not_exit():
    x = torch.zeros(2, 2, dtype=torch.bool)
    s = torch.ones(2, 1)
    with pytest.raises(RuntimeError, match="matching INT8 or FP8"):
        op._lmslimquant_hipblaslt_gemm_channelwise(
            x, x, s, s, torch.float16, 2, 2, 2, 1, "TN", torch.tensor(1), torch.tensor(0), None,
        )


@pytest.mark.parametrize("compiled", [False, True])
def test_dispatcher_fallback_and_execution_error_on_hcu(monkeypatch, compiled):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")
    # Do not patch torch.ops here: even in a compiled graph the runtime wrapper
    # must write the caller's original output and propagate a failed launch.
    legacy = _mock_native(monkeypatch, "blaslt_w8a8_bf16_gemm",
                          side_effect=op.HipBlasLtUnavailableError("no algorithm"))
    channel = _mock_native(monkeypatch, "hipblaslt_gemm_channelwise",
                           side_effect=op.HipBlasLtUnavailableError("HIPBLAS_STATUS_NOT_SUPPORTED"))
    a = torch.ones(2, 16, dtype=torch.int8, device="cuda")
    b = torch.ones(3, 16, dtype=torch.int8, device="cuda")
    sa = torch.full((2, 1), 0.5, device="cuda")
    sb = torch.full((3, 1), 0.25, device="cuda")
    args = (a, b, sa, sb, 2, 3, 16, "NT", torch.bfloat16)
    gemm = gemm_ops.hipblaslt_w8a8_gemm
    if compiled:
        gemm = torch.compile(gemm, backend="eager", fullgraph=True)
    with pytest.warns(RuntimeWarning, match="falling back") as caught:
        ok, output = gemm(*args)
    assert ok
    # torch.compile may also emit unrelated deprecation warnings.
    targets = [
        str(w.message).split("falling back to ", 1)[1]
        for w in caught
        if issubclass(w.category, RuntimeWarning) and "falling back to " in str(w.message)
    ]
    assert targets == ["channelwise", "Torch"]
    torch.testing.assert_close(output, torch.full((2, 3), 2, device="cuda", dtype=torch.bfloat16))
    legacy.side_effect = RuntimeError("hipblasLtMatmul failed")
    with pytest.raises(RuntimeError, match="hipblasLtMatmul failed"):
        gemm(*args)
    assert legacy.call_count == 2
    channel.assert_called_once()


def test_unchecked_extension_is_rejected_before_launch(monkeypatch, host_ops):
    legacy = _mock_native(monkeypatch, "blaslt_w8a8_fp16_gemm")
    monkeypatch.delattr(op, "HipBlasLtUnavailableError")
    a = torch.ones(2, 2, dtype=torch.int8)
    s = torch.ones(2, 1)
    with pytest.raises(RuntimeError, match="Incompatible LightOp extension"):
        gemm_ops.hipblaslt_w8a8_gemm(a, a, s, s, 2, 2, 2, "NT", torch.float16)
    legacy.assert_not_called()


@pytest.mark.parametrize("dtype,value", [
    (torch.int32, 1), (torch.int32, -1), (torch.float32, 0.25),
    (torch.float32, float("nan")), (torch.float32, float("inf")), (torch.int64, 0),
])
def test_direct_pybind_rejects_invalid_beta_before_device_check(dtype, value):
    # CPU matrices deliberately stop even an incorrectly accepted scalar before launch.
    x = torch.ones((2, 2), dtype=torch.int8)
    scale = torch.ones((2, 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="beta=0") as error:
        op._lmslimquant_hipblaslt_gemm_channelwise(
            x, x, scale, scale, torch.float16, 2, 2, 2, 1, "TN",
            torch.tensor(1, dtype=dtype), torch.tensor(value, dtype=dtype), None,
        )
    assert not isinstance(error.value, op.HipBlasLtUnavailableError)
