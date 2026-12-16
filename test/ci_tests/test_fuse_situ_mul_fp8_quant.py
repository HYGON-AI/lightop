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
    deq = out.float() * scales
    diff = (deq - ref_q).abs()
    tol = ref_scale * 1.5 + 1e-6
    bad = diff > tol
    assert not bad.any(), (
        f"{label}: {int(bad.sum())} elements outside 1.5*scale tolerance, "
        f"max diff {diff.max().item()}"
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
def test_contiguous_matches_reference(fp8type):
    torch.manual_seed(2)
    tokens = 96
    x = torch.randn(tokens, 6144, device="cuda", dtype=torch.bfloat16)

    out, scales = fuse_situ_mul_fp8_quant(x, fp8type=fp8type, situ_beta=4.0, situ_linear_beta=25.0)

    y = _reference_activation(x, 4.0, 25.0, None)
    _assert_matches(out, scales, y, fp8type, f"contiguous/{fp8type}")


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
