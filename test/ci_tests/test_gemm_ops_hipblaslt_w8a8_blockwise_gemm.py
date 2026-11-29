# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Migration test for LMSlim blockwise hipBLASLt GEMM.

为什么除了"数值对照"还要测"走了哪条路"：
    blockwise 在 gfx936 / gfx946 上原本被 Python 层的 arch 门禁挡掉、直接走 fp32 反量化
    （torch 实现）。改造后（参考 0174e8c 对 channelwise 的写法）变成：

        任何 arch → 参数预检查 → hipBLASLt → 失败则 warning + _blockwise_gemm_torch 兜底

    但**两条路的数值结果是一样的**，所以只做数值对照的话，一旦有人把 arch 门禁加回去，
    用例依然会绿，938/946 静默退回慢路径（decode 单步会慢 ~20×）不会被发现。
    因此这里额外用 spy 断言"确实调用了 hipBLASLt"，并把 arch 分别伪造成 gfx946/gfx936
    跑一遍——门禁一旦回归，这两个参数化会立刻失败。

覆盖清单：
    * 导出 / 签名一致性；
    * 支持形状的数值（对照 fp32 反量化参考，3 个形状）；
    * 不同 arch 下都必须真的进 hipBLASLt（spy 计数 == 1）；
    * hipBLASLt 不可用（抛异常）时：warning + 回退 + 数值仍然正确。

int8 / batch>1 这类"参数预检查"由 ``test_gfx946_compatibility.py::test_gfx946_scaled_gemm_paths``
覆盖（int8 + batch 1/2，且 assert_close 会校验 dtype），此处不重复。

注意：数值正确性依赖 C++ 侧带 TORCH_CHECK（0174e8c 之后）。更早的 wheel 在"无可用算法"时
只打印日志后继续、返回未初始化内存，那种 wheel 上本用例会（正确地）失败。
"""

from __future__ import annotations

import inspect
import logging
import math
from types import SimpleNamespace

import pytest
import torch

from lightop._lmslim_native.quantize.quant_ops import (
    hipblaslt_w8a8_blockwise_gemm as native_api,
)
from lightop.gemm_ops import BlockSize, hipblaslt_w8a8_blockwise_gemm

BLOCK = 128


def _make_inputs(m: int, n: int, k: int, seed: int = 10):
    """fp8-e4m3 的 a/b + 每 128 分块的 scale（a:[m,k], b:[k,n]）。"""
    torch.manual_seed(seed)
    a = torch.randn((m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((k, n), device="cuda").to(torch.float8_e4m3fn)
    scale_a = torch.rand((m, k // BLOCK), device="cuda", dtype=torch.float32) * 0.1
    scale_b = torch.rand((k // BLOCK, n // BLOCK), device="cuda", dtype=torch.float32) * 0.1
    return a, b, scale_a, scale_b


def _ref_fp8(a, b, scale_a, scale_b, m: int, n: int) -> torch.Tensor:
    k = a.shape[-1]
    k_blocks = torch.arange(k, device=a.device) // BLOCK
    n_blocks = torch.arange(n, device=a.device) // BLOCK
    return (a.float() * scale_a[:, k_blocks]) @ (b.float() * scale_b[k_blocks][:, n_blocks])


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    """bf16 输出的判据：Frobenius 相对误差 + 相对最大绝对误差（按量级缩放）。"""
    actual32, expected32 = actual.float(), expected.float()
    diff = (actual32 - expected32).abs()
    rel = float(diff.pow(2).sum().sqrt()
                / expected32.pow(2).sum().sqrt().clamp_min(1e-30))
    assert rel <= 5e-3, f"{label}: 相对误差 {rel:.2e} > 5e-3"
    magnitude = float(expected32.abs().max().clamp_min(1e-6))
    assert float(diff.max()) <= 2e-2 * magnitude, (
        f"{label}: 最大绝对误差 {float(diff.max()):.3e} 超过量级 {magnitude:.3e} 的 2%")


class _Spy:
    """统计 torch.ops.lmslim.hipblaslt_gemm_blockwise 被调用了几次。"""

    def __init__(self) -> None:
        self.count = 0
        self._original = None

    def __enter__(self) -> "_Spy":
        self._original = torch.ops.lmslim.hipblaslt_gemm_blockwise

        def spy(*args, **kwargs):
            self.count += 1
            return self._original(*args, **kwargs)

        torch.ops.lmslim.hipblaslt_gemm_blockwise = spy
        return self

    def __exit__(self, *exc) -> None:
        torch.ops.lmslim.hipblaslt_gemm_blockwise = self._original


class _Raiser:
    """模拟 hipBLASLt 不可用（没有可用算法 / C++ 抛异常）。"""

    def __enter__(self) -> "_Raiser":
        self._original = torch.ops.lmslim.hipblaslt_gemm_blockwise

        def boom(*args, **kwargs):
            raise RuntimeError("simulated hipBLASLt failure")

        torch.ops.lmslim.hipblaslt_gemm_blockwise = boom
        return self

    def __exit__(self, *exc) -> None:
        torch.ops.lmslim.hipblaslt_gemm_blockwise = self._original


def test_hipblaslt_w8a8_blockwise_gemm_export() -> None:
    assert hipblaslt_w8a8_blockwise_gemm is native_api
    assert inspect.signature(hipblaslt_w8a8_blockwise_gemm) == inspect.signature(native_api)


@pytest.mark.parametrize("m,n,k", [(256, 128, 512), (8, 256, 512), (64, 384, 256)])
def test_hipblaslt_w8a8_blockwise_gemm_matches_torch_reference(m, n, k) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")
    a, b, scale_a, scale_b = _make_inputs(m, n, k)
    status, actual = hipblaslt_w8a8_blockwise_gemm(
        a, b, scale_a, scale_b, m, n, k, "NN", torch.bfloat16,
        BlockSize.block_128x128,
    )
    torch.cuda.synchronize()

    assert status is True
    out = actual.view(m, n)
    assert out.dtype is torch.bfloat16, f"out_dtype 未按入参返回: {out.dtype}"
    _assert_close(out, _ref_fp8(a, b, scale_a, scale_b, m, n), f"{m}x{n}x{k}")


@pytest.mark.parametrize("arch", [None, "gfx946", "gfx936"])
def test_hipblaslt_w8a8_blockwise_gemm_uses_hipblaslt_on_every_arch(
        monkeypatch, arch) -> None:
    """任何 arch（含曾经被门禁挡掉的 gfx946 / gfx936）都必须真的进 hipBLASLt。

    数值对照区分不了两条路（结果相同），所以这里用 spy 计数；
    arch 门禁一旦回归，gfx946 / gfx936 两档会直接失败。
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")
    if arch is not None:
        props = SimpleNamespace(gcnArchName=f"{arch}:sramecc+", name="BW1100",
                                multi_processor_count=64, total_memory=128 << 30)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)

    m, n, k = 8, 256, 512
    a, b, scale_a, scale_b = _make_inputs(m, n, k)
    with _Spy() as spy:
        status, actual = hipblaslt_w8a8_blockwise_gemm(
            a, b, scale_a, scale_b, m, n, k, "NN", torch.bfloat16,
            BlockSize.block_128x128, None,
        )
    torch.cuda.synchronize()

    assert status is True
    assert spy.count == 1, (
        f"arch={arch}: hipBLASLt 被调用 {spy.count} 次，期望 1 次"
        "（0 次说明又走了 arch 门禁 / torch 回退，938/946 会慢 ~20×）")
    _assert_close(actual.view(m, n), _ref_fp8(a, b, scale_a, scale_b, m, n), f"arch={arch}")


def test_hipblaslt_w8a8_blockwise_gemm_falls_back_without_hipblaslt(caplog) -> None:
    """hipBLASLt 抛异常时必须 warning + 回退到 torch，结果仍正确、异常不外溢。"""
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm device")
    m, n, k = 8, 256, 512
    a, b, scale_a, scale_b = _make_inputs(m, n, k, seed=7)
    expected = _ref_fp8(a, b, scale_a, scale_b, m, n)

    caplog.set_level(logging.WARNING)
    with _Raiser():
        status, actual = hipblaslt_w8a8_blockwise_gemm(
            a, b, scale_a, scale_b, m, n, k, "NN", torch.bfloat16,
            BlockSize.block_128x128, None,
        )
    torch.cuda.synchronize()

    assert status is True
    assert tuple(actual.shape) == (1, m, n), f"回退输出 shape={tuple(actual.shape)}"
    _assert_close(actual.view(m, n), expected, "fallback")
    assert "hipBLASLt" in caplog.text and "回退" in caplog.text, (
        "回退时应当打 WARNING 说明原因，避免静默走慢路径")
