# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU CI tests for lightop.quant.hadamard_fp8_quant on gfx938."""

import math

import pytest
import torch

from lightop.quant import (
    can_use_hadamard_fp8_quant,
    hadamard_fp8_quant,
    is_hadamard_fp8_quant_prepared,
    prepare_hadamard_fp8_quant,
)


def _require_gfx938() -> None:
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.skip("HIP GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("gfx938 GPU required")


def _ref_hadamard_fp8_quant(
    rows: torch.Tensor,
    weights: torch.Tensor | None = None,
    score_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU IEEE-754 FP32 reference matching Walsh-Hadamard + BF16 + FP8 E4M3FN.

    Runs on CPU so ``/`` uses exact IEEE-754 round-to-nearest-even division
    (matching ``tl.div_rn`` and ``-fhip-fp32-correctly-rounded-divide-sqrt``)
    rather than ROCm ATen's approximate GPU ``DivKernel``.
    """
    orig_shape = rows.shape
    dev = rows.device
    x = rows.detach().cpu().reshape(-1, 128).float()
    # Exact 7-stage iterative Walsh-Hadamard in the same butterfly order
    for stage in range(7):
        step = 1 << stage
        x = x.view(-1, 128 // (2 * step), 2, step)
        a = x[:, :, 0, :]
        b = x[:, :, 1, :]
        x = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
    values = (x * (128.0**-0.5)).to(torch.bfloat16).float()
    has_nan = torch.isnan(values).any(dim=-1, keepdim=True)
    # Use nan_to_num for max, then re-inject NaN so NaNs never vanish
    abs_clean = torch.where(torch.isnan(values), torch.zeros_like(values), values.abs())
    maximum = abs_clean.amax(dim=-1, keepdim=True).clamp_min(1e-4)
    maximum = torch.where(has_nan, torch.full_like(maximum, float("nan")), maximum)

    if weights is not None:
        ratio = maximum * (1.0 / 448.0)
        # Exact power-of-2 ceiling via float32 exponent bits
        ru = ratio.view(torch.int32)
        exp_bits = ru & 0x7F800000
        has_mant = (ru & 0x007FFFFF) != 0
        exp_bits = torch.where(has_mant, exp_bits + 0x00800000, exp_bits)
        scale = exp_bits.view(torch.float32)
        scale = torch.where(
            torch.isnan(ratio) | torch.isinf(ratio), ratio, scale
        )
        result = values / scale
        w_flat = weights.detach().cpu().reshape(-1, 1)
        vote = (w_flat.float() * float(score_scale)).to(w_flat.dtype).float() * scale
        out_scales = vote.reshape(orig_shape[:-1])
    else:
        scale = maximum / 448.0
        result = values * (1.0 / scale)
        out_scales = scale.reshape(orig_shape[:-1])

    clipped = result.clamp(-448.0, 448.0)
    result = torch.where(torch.isnan(result), torch.full_like(result, float("nan")), clipped)
    out_q = result.to(torch.float8_e4m3fn).reshape(orig_shape)
    return out_q.to(dev), out_scales.to(dev)


def _assert_fp8_and_scales_bit_exact(
    q: torch.Tensor,
    s: torch.Tensor,
    q_ref: torch.Tensor,
    s_ref: torch.Tensor,
) -> None:
    qu = q.view(torch.uint8)
    qu_ref = q_ref.view(torch.uint8)
    both_nan = ((qu & 0x7F) == 0x7F) & ((qu_ref & 0x7F) == 0x7F)
    diff_mask = (qu != qu_ref) & ~both_nan
    assert int(diff_mask.sum().item()) == 0, f"FP8 bit diffs: {int(diff_mask.sum().item())}"
    s_both_nan = torch.isnan(s) & torch.isnan(s_ref)
    s_diff = (s.view(torch.int32) != s_ref.view(torch.int32)) & ~s_both_nan
    assert int(s_diff.sum().item()) == 0, f"Scale bit diffs: {int(s_diff.sum().item())}"


@pytest.mark.parametrize("shape", [(0, 128), (1, 128), (7, 128), (63, 128), (64, 128), (65, 128), (131, 128), (32, 64, 128)])
@pytest.mark.parametrize("weight_dtype", [None, torch.bfloat16, torch.float32])
def test_hadamard_fp8_quant_bit_exact_shapes_and_edges(
    shape: tuple[int, ...], weight_dtype: torch.dtype | None
) -> None:
    _require_gfx938()
    torch.manual_seed(1234 + len(shape) * 17)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 2.5
    if x.numel() >= 10 * 128:
        flat = x.reshape(-1, 128)
        flat[0].zero_()
        flat[1].fill_(1e-5)
        flat[2].fill_(500.0)
        flat[3, 7] = float("nan")
        flat[4].fill_(1.0)  # power-of-2 boundary
        flat[5] = torch.linspace(-0.02, 0.02, 128, device="cuda", dtype=torch.bfloat16)
        flat[6].fill_(float("inf"))
        flat[7].fill_(float("-inf"))
        flat[8].zero_()
        flat[8, 0] = float("inf")
        flat[9].fill_(float("nan"))

    weights = None
    score_scale = 1.0
    if weight_dtype is not None:
        weights = torch.randn(shape[:-1], device="cuda", dtype=weight_dtype)
        score_scale = 0.08838834764831845

    assert can_use_hadamard_fp8_quant(x, weights=weights, score_scale=score_scale)
    q, s = hadamard_fp8_quant(x, weights=weights, score_scale=score_scale)
    q_ref, s_ref = _ref_hadamard_fp8_quant(x, weights=weights, score_scale=score_scale)
    torch.cuda.synchronize()

    assert q.shape == shape and q.dtype == torch.float8_e4m3fn
    assert s.shape == shape[:-1] and s.dtype == torch.float32
    _assert_fp8_and_scales_bit_exact(q, s, q_ref, s_ref)


def test_hadamard_fp8_quant_can_use_validation() -> None:
    _require_gfx938()
    x = torch.randn((16, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((16,), device="cuda", dtype=torch.bfloat16)
    assert can_use_hadamard_fp8_quant(x)
    assert can_use_hadamard_fp8_quant(x, w, 0.5)
    # Wrong dim, dtype, non-contiguous, bad weight shape, bad scalar, requires_grad
    assert not can_use_hadamard_fp8_quant(torch.randn((16, 64), device="cuda", dtype=torch.bfloat16))
    assert not can_use_hadamard_fp8_quant(x.float())
    assert not can_use_hadamard_fp8_quant(x.t().contiguous().t())
    assert not can_use_hadamard_fp8_quant(x, torch.randn((8,), device="cuda", dtype=torch.bfloat16))
    assert not can_use_hadamard_fp8_quant(x, w, float("nan"))
    assert not can_use_hadamard_fp8_quant(x, w, float("inf"))
    assert not can_use_hadamard_fp8_quant(x, w, True)
    assert not can_use_hadamard_fp8_quant(x.clone().requires_grad_(True))
    assert not can_use_hadamard_fp8_quant(x.cpu())
    with pytest.raises(ValueError):
        hadamard_fp8_quant(x.float())


def test_hadamard_fp8_quant_cuda_graph_capture_and_replay() -> None:
    _require_gfx938()
    prepare_hadamard_fp8_quant()
    assert is_hadamard_fp8_quant_prepared()

    torch.manual_seed(99)
    x = torch.randn((64, 64, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((64, 64), device="cuda", dtype=torch.bfloat16)
    q_ref, s_ref = hadamard_fp8_quant(x, w, 0.08838834764831845)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_g, s_g = hadamard_fp8_quant(x, w, 0.08838834764831845)
    g.replay()
    torch.cuda.synchronize()
    _assert_fp8_and_scales_bit_exact(q_g, s_g, q_ref, s_ref)

    # Mutate input in place and replay to confirm graph actually executes kernel
    x.mul_(1.5)
    q_ref2, s_ref2 = hadamard_fp8_quant(x, w, 0.08838834764831845)
    g.replay()
    torch.cuda.synchronize()
    _assert_fp8_and_scales_bit_exact(q_g, s_g, q_ref2, s_ref2)


def test_hadamard_fp8_quant_model_default_score_scale() -> None:
    """Cover realistic attention indexer score_scale = 1 / sqrt(128 * 64)."""
    _require_gfx938()
    torch.manual_seed(2026)
    x = torch.randn((32, 64, 128), device="cuda", dtype=torch.bfloat16) * 2.0
    w = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16)
    score_scale = 1.0 / math.sqrt(128 * 64)
    q, s = hadamard_fp8_quant(x, weights=w, score_scale=score_scale)
    q_ref, s_ref = _ref_hadamard_fp8_quant(x, weights=w, score_scale=score_scale)
    torch.cuda.synchronize()
    _assert_fp8_and_scales_bit_exact(q, s, q_ref, s_ref)
