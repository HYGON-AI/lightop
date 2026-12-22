# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for SiTU (SoftCap-GLU) + per-token FP8 quant ops."""

import pytest
import torch

from lightop.activation import (
    fuse_situ_mul_fp8_quant,
    fuse_situ_mul_fp8_quant_ep,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")

_FP8_MAX = {0: 448.0, 1: 57344.0}


def _fp8_dtype(fp8type):
    return torch.float8_e4m3fn if fp8type == 0 else torch.float8_e5m2


def _reference_activation(x, situ_beta, situ_linear_beta, limit):
    xf = x.to(torch.float32)
    hidden = xf.shape[-1] // 2
    gate = xf[..., :hidden]
    up = xf[..., hidden:]
    if limit is not None and limit > 0:
        gate = gate.clamp(-limit, limit)
        up = up.clamp(-limit, limit)
    gate_act = situ_beta * torch.tanh(gate / situ_beta) * torch.sigmoid(gate)
    up_act = situ_linear_beta * torch.tanh(up / situ_linear_beta)
    return gate_act * up_act


def _expected_fp8(y, fp8type):
    maxv = _FP8_MAX[fp8type]
    amax = y.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax / maxv, min=1.0 / (maxv * 512.0))
    q = (y / scale).to(_fp8_dtype(fp8type)).float() * scale
    return q, scale


def _assert_matches(out, scales, y, fp8type, label):
    ref_q, ref_scale = _expected_fp8(y, fp8type)
    assert torch.allclose(scales, ref_scale, rtol=1e-4, atol=1e-7), (
        f"{label}: scale mismatch, max diff {(scales - ref_scale).abs().max().item()}"
    )
    # One FP8 quantization step is 2^-3 (e4m3) / 2^-2 (e5m2) of the value.
    # Fast-math exp/rcp can move a value by one code, and very small inputs may
    # round to zero through the tanh-via-sigmoid cancellation; both are bounded
    # by one code step plus two scales of absolute headroom.
    deq = out.float() * scales
    step = 0.125 if fp8type == 0 else 0.25
    tol = ref_scale * 2.0 + ref_q.abs() * step
    bad = (deq - ref_q).abs() > tol
    assert not bad.any(), (
        f"{label}: {int(bad.sum())} elements outside one-FP8-step tolerance, "
        f"max diff {(deq - ref_q).abs().max().item()}"
    )


def _make_counts(experts, tokens, pattern, device):
    if pattern == "decode":
        counts = torch.randint(0, 5, (experts,), device=device, dtype=torch.int32)
    elif pattern == "full":
        counts = torch.full((experts,), tokens, device=device, dtype=torch.int32)
    elif pattern == "sparse":
        counts = torch.randint(0, tokens + 1, (experts,), device=device, dtype=torch.int32)
    else:
        raise ValueError(pattern)
    return counts


@pytest.mark.parametrize("fp8type", [0, 1])
@pytest.mark.parametrize("pattern", ["decode", "full", "sparse"])
def test_ep_masked_matches_reference(fp8type, pattern):
    torch.manual_seed(0)
    experts, tokens = 28, 128
    x = (torch.randn(experts, tokens, 6144, device="cuda", dtype=torch.bfloat16) * 0.6)
    counts = _make_counts(experts, tokens, pattern, x.device)

    out, scales = fuse_situ_mul_fp8_quant_ep(
        x, fp8type=fp8type, tokens_per_expert=counts, situ_beta=4.0, situ_linear_beta=25.0
    )

    y = _reference_activation(x, 4.0, 25.0, None)
    tok = torch.arange(tokens, device=x.device).view(1, tokens, 1)
    valid = (tok < counts.view(experts, 1, 1)).squeeze(-1)
    _assert_matches(out[valid], scales[valid], y[valid], fp8type, f"ep/{pattern}/{fp8type}")


@pytest.mark.parametrize("fp8type", [0, 1])
def test_ep_padding_rows_untouched(fp8type):
    torch.manual_seed(1)
    experts, tokens = 28, 64
    x = torch.randn(experts, tokens, 6144, device="cuda", dtype=torch.bfloat16)
    counts = torch.randint(0, 4, (experts,), device="cuda", dtype=torch.int32)

    out = torch.empty((experts, tokens, 3072), dtype=_fp8_dtype(fp8type), device="cuda")
    out.view(torch.uint8).fill_(165)
    scales = torch.full((experts, tokens, 1), -123.0, device="cuda", dtype=torch.float32)

    fuse_situ_mul_fp8_quant_ep(
        x, fp8type=fp8type, tokens_per_expert=counts, output=out, scales=scales,
        situ_beta=4.0, situ_linear_beta=25.0,
    )

    for expert in range(experts):
        count = int(counts[expert])
        assert (out.view(torch.uint8)[expert, count:] == 165).all(), f"expert {expert}: padding output modified"
        assert (scales[expert, count:] == -123.0).all(), f"expert {expert}: padding scale modified"


@pytest.mark.parametrize("fp8type", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_contiguous_matches_reference(fp8type, dtype):
    torch.manual_seed(2)
    tokens = 96
    x = torch.randn(tokens, 6144, device="cuda", dtype=dtype)

    out, scales = fuse_situ_mul_fp8_quant(x, fp8type=fp8type, situ_beta=4.0, situ_linear_beta=25.0)

    y = _reference_activation(x, 4.0, 25.0, None)
    _assert_matches(out, scales, y, fp8type, f"contiguous/{fp8type}/{dtype}")


def test_limit_and_generic_hidden():
    torch.manual_seed(3)
    experts, tokens, hidden = 4, 32, 512
    x = torch.randn(experts, tokens, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 2.0
    counts = torch.full((experts,), tokens, device="cuda", dtype=torch.int32)

    out, scales = fuse_situ_mul_fp8_quant_ep(
        x, fp8type=0, tokens_per_expert=counts, limit=10.0,
        situ_beta=4.0, situ_linear_beta=25.0,
    )

    y = _reference_activation(x, 4.0, 25.0, 10.0)
    _assert_matches(out, scales, y, 0, "generic/hidden512/limit10")


def test_invalid_arguments_raise():
    x = torch.randn(2, 8, 6144, device="cuda", dtype=torch.bfloat16)
    counts = torch.zeros(2, device="cuda", dtype=torch.int32)
    with pytest.raises(Exception):
        fuse_situ_mul_fp8_quant_ep(x, fp8type=2, tokens_per_expert=counts)
    with pytest.raises(Exception):
        fuse_situ_mul_fp8_quant_ep(x, fp8type=0, tokens_per_expert=counts.long())
    with pytest.raises(Exception):
        fuse_situ_mul_fp8_quant_ep(x, fp8type=0, tokens_per_expert=None)

    # hidden must be a multiple of 64
    with pytest.raises(ValueError):
        fuse_situ_mul_fp8_quant(torch.randn(4, 200, device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        fuse_situ_mul_fp8_quant_ep(
            torch.randn(2, 4, 200, device="cuda", dtype=torch.bfloat16),
            fp8type=0, tokens_per_expert=counts,
        )

    # output / scales shape or dtype mismatch
    x2 = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        fuse_situ_mul_fp8_quant(
            x2, output=torch.empty((8, 16), device="cuda", dtype=torch.float8_e4m3fn)
        )
    with pytest.raises(ValueError):
        fuse_situ_mul_fp8_quant(x2, scales=torch.empty((8, 2), device="cuda", dtype=torch.float32))
    with pytest.raises(ValueError):
        fuse_situ_mul_fp8_quant_ep(
            x, fp8type=0, tokens_per_expert=counts,
            scales=torch.empty((2, 8), device="cuda", dtype=torch.float32),
        )


def test_ep_default_scales_padding_is_one():
    torch.manual_seed(7)
    experts, tokens = 4, 16
    x = torch.randn(experts, tokens, 6144, device="cuda", dtype=torch.bfloat16)
    counts = torch.randint(0, 4, (experts,), device="cuda", dtype=torch.int32)

    _, scales = fuse_situ_mul_fp8_quant_ep(x, fp8type=0, tokens_per_expert=counts)

    assert torch.isfinite(scales).all()
    for expert in range(experts):
        count = int(counts[expert])
        if count < tokens:
            assert (scales[expert, count:] == 1.0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_ep_float16_float32(dtype):
    torch.manual_seed(4)
    experts, tokens = 8, 64
    x = torch.randn(experts, tokens, 6144, device="cuda", dtype=dtype) * 0.6
    counts = torch.randint(0, 8, (experts,), device="cuda", dtype=torch.int32)

    out, scales = fuse_situ_mul_fp8_quant_ep(x, fp8type=0, tokens_per_expert=counts)

    y = _reference_activation(x, 4.0, 25.0, None)
    valid = torch.arange(tokens, device=x.device).view(1, tokens) < counts.view(experts, 1)
    _assert_matches(out[valid], scales[valid], y[valid], 0, f"ep/dtype={dtype}")


def test_default_and_explicit_disabled_limit():
    x = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)
    out_default, _ = fuse_situ_mul_fp8_quant(x)  # limit defaults to -1.0
    out_neg1, _ = fuse_situ_mul_fp8_quant(x, limit=-1.0)
    out_none, _ = fuse_situ_mul_fp8_quant(x, limit=None)
    assert torch.equal(out_default.view(torch.uint8), out_neg1.view(torch.uint8))
    assert torch.equal(out_default.view(torch.uint8), out_none.view(torch.uint8))
    with pytest.raises(ValueError):
        fuse_situ_mul_fp8_quant(x, limit=-2.0)


def test_strong_negative_inputs_saturate():
    torch.manual_seed(5)
    experts, tokens, hidden = 4, 16, 3072
    x = torch.randn(experts, tokens, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 0.6
    x[..., :hidden] = -400.0  # exp(-2g/beta) overflows float32; must saturate, not NaN
    x[..., hidden:] = -400.0
    counts = torch.full((experts,), tokens, device="cuda", dtype=torch.int32)

    out, scales = fuse_situ_mul_fp8_quant_ep(x, fp8type=0, tokens_per_expert=counts)

    assert torch.isfinite(out.float()).all()
    assert torch.isfinite(scales).all()
    y = _reference_activation(x, 4.0, 25.0, None)
    _assert_matches(out, scales, y, 0, "saturating/negative")


def test_contiguous_limit_and_generic_hidden():
    torch.manual_seed(6)
    tokens, hidden = 40, 512
    x = torch.randn(tokens, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 2.0

    out, scales = fuse_situ_mul_fp8_quant(
        x, fp8type=1, limit=10.0, situ_beta=4.0, situ_linear_beta=25.0
    )

    y = _reference_activation(x, 4.0, 25.0, 10.0)
    _assert_matches(out, scales, y, 1, "contiguous/generic/limit10")


def test_public_api_exports():
    import lightop
    import lightop.activation as activation

    for name in ("fuse_situ_mul_fp8_quant", "fuse_situ_mul_fp8_quant_ep"):
        assert name in activation.__all__
        assert getattr(activation, name) is getattr(lightop, name)
