# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU CI tests for lightop.norm.rms_norm_no_weight_hip on gfx938."""

import pytest
import torch

from lightop import op as lo_op
from lightop.norm import (
    can_use_rms_norm_no_weight_hip,
    is_rms_norm_no_weight_hip_prepared,
    prepare_rms_norm_no_weight_hip,
    rms_norm_no_weight_hip,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


@pytest.mark.parametrize("dim", [128, 256, 512])
@pytest.mark.parametrize("rows", [0, 1, 7, 65, 2048, 8192])
@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test_rms_norm_no_weight_hip_bit_exact_vs_rms_norm_opt(
    dim: int, rows: int, eps: float
) -> None:
    _require_gfx938()
    torch.manual_seed(5500 + dim + rows)
    x = torch.randn((rows, dim), device="cuda", dtype=torch.bfloat16) * 3.0
    if rows >= 6:
        x[0].zero_()
        x[1].fill_(1e-5)
        x[2].fill_(1000.0)
        x[3, 5] = float("nan")
        x[4].fill_(float("inf"))
        x[5].fill_(-1e-4)

    w_ones = torch.ones((dim,), device="cuda", dtype=torch.bfloat16)
    ref = torch.empty_like(x)
    if rows > 0:
        lo_op.rms_norm_opt(ref, x, w_ones, eps)

    assert can_use_rms_norm_no_weight_hip(x, eps)
    out = rms_norm_no_weight_hip(x, eps)
    # In-place must produce identical bits via single-pointer kernel
    x_ip = x.clone()
    assert can_use_rms_norm_no_weight_hip(x_ip, eps, out=x_ip)
    out_ip = rms_norm_no_weight_hip(x_ip, eps, out=x_ip)
    torch.cuda.synchronize()

    assert out_ip is x_ip
    if rows > 0:
        both_nan = torch.isnan(out) & torch.isnan(ref)
        diff = (out.view(torch.uint16) != ref.view(torch.uint16)) & ~both_nan
        assert int(diff.sum().item()) == 0
        both_nan_ip = torch.isnan(out_ip) & torch.isnan(ref)
        diff_ip = (out_ip.view(torch.uint16) != ref.view(torch.uint16)) & ~both_nan_ip
        assert int(diff_ip.sum().item()) == 0


def test_rms_norm_no_weight_hip_validation_and_graph() -> None:
    _require_gfx938()
    prepare_rms_norm_no_weight_hip()
    assert is_rms_norm_no_weight_hip_prepared()

    x = torch.randn((32, 512), device="cuda", dtype=torch.bfloat16)
    assert can_use_rms_norm_no_weight_hip(x, 1e-6)
    # Unsupported dim, dtype, non-contiguous, bad eps, partial overlap, requires_grad
    assert not can_use_rms_norm_no_weight_hip(torch.randn((32, 384), device="cuda", dtype=torch.bfloat16))
    assert not can_use_rms_norm_no_weight_hip(x.float())
    assert not can_use_rms_norm_no_weight_hip(x.t().contiguous().t())
    assert not can_use_rms_norm_no_weight_hip(x, 0.0)
    assert not can_use_rms_norm_no_weight_hip(x, -1e-6)
    assert not can_use_rms_norm_no_weight_hip(x, 1e-50)
    assert not can_use_rms_norm_no_weight_hip(x, float("nan"))
    assert not can_use_rms_norm_no_weight_hip(x, True)
    assert not can_use_rms_norm_no_weight_hip(x.clone().requires_grad_(True))
    # Partial overlap must be rejected while exact in-place is allowed
    buf = torch.randn((33, 512), device="cuda", dtype=torch.bfloat16)
    assert not can_use_rms_norm_no_weight_hip(buf[:32], 1e-6, out=buf[1:])
    assert can_use_rms_norm_no_weight_hip(buf[:32], 1e-6, out=buf[:32])

    # CUDA Graph capture & replay
    ref = rms_norm_no_weight_hip(x, 1e-6)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = rms_norm_no_weight_hip(x, 1e-6)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_g, ref, rtol=0, atol=0)

    x.mul_(0.5).add_(1.0)
    ref2 = rms_norm_no_weight_hip(x, 1e-6)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_g, ref2, rtol=0, atol=0)
