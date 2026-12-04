# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the Triton prefill mHC projection.

pytest -v test/ci_tests/test_hc_parts_project.py
Requires gfx938; other architectures skip. The Triton entry point is compared
against the existing split-K LightOp kernel, which computes the same
compensated-BF16 projection, RMS scaling and Sinkhorn.
"""

import pytest
import torch
import torch.nn.functional as F

import lightop
from lightop.hc_parts_project import hc_parts_project, supports

SUPPORTED_ARCHS = ("gfx938",)
HC, K, N = 4, 20480, 24
MIX = (2 + HC) * HC
ITERS, RMS_EPS, HC_EPS = 20, 1e-6, 1e-6

pytestmark = pytest.mark.skipif(
    lightop.gfx not in SUPPORTED_ARCHS,
    reason=f"hc_parts_project is tuned for {SUPPORTED_ARCHS}, got {lightop.gfx}",
)


def _inputs(m, seed=0):
    torch.manual_seed(seed)
    weight = torch.randn(N, K, device="cuda", dtype=torch.float32) / (K**0.5)
    parts = lightop.split_bf16_hc_weight(weight)
    scale = torch.tensor([0.3, 0.3, 0.3], device="cuda", dtype=torch.float32)
    base = torch.randn(N, device="cuda", dtype=torch.float32) * 0.1
    x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
    return x, parts, scale, base


def _reference(x, parts, scale, base):
    return lightop.hc_mix_stats_sinkhorn_bf16x3(
        x, parts, scale, base, ITERS, RMS_EPS, HC_EPS
    )


@pytest.mark.parametrize("m", [4096, 4197])
def test_matches_split_k_kernel(m):
    x, parts, scale, base = _inputs(m)
    ref = _reference(x, parts, scale, base)
    got = hc_parts_project(x, parts, scale, base, ITERS, RMS_EPS, HC_EPS)

    assert got is not None
    for name, a, b in zip(("pre", "post", "comb"), got, ref):
        assert a.shape == b.shape, (name, a.shape, b.shape)
        assert a.dtype == torch.float32
        diff = (a.double() - b.double()).abs().max().item()
        assert diff < 5e-4, (name, m, diff)


@pytest.mark.parametrize("m", [4096])
def test_output_structure(m):
    x, parts, scale, base = _inputs(m)
    pre, post, comb = hc_parts_project(x, parts, scale, base, ITERS, RMS_EPS, HC_EPS)

    assert torch.isfinite(pre).all() and torch.isfinite(post).all()
    assert torch.isfinite(comb).all()
    assert (pre > 0).all() and (pre <= 1 + HC_EPS).all()
    assert (post > 0).all() and (post < 2).all()
    # Sinkhorn leaves every column normalised.
    col = comb.sum(dim=1)
    assert torch.allclose(col, torch.ones_like(col), atol=1e-2), col


def test_empty_m():
    x, parts, scale, base = _inputs(0)
    out = hc_parts_project(x, parts, scale, base, ITERS, RMS_EPS, HC_EPS)
    assert out is not None
    assert [t.shape for t in out] == [(0, HC), (0, HC), (0, HC, HC)]


def test_supports_predicate():
    x, parts, scale, base = _inputs(4096)
    assert supports(x, parts, scale, base)
    assert not supports(x, parts, scale, base, hc_mult=2)
    assert not supports(x.float(), parts, scale, base)
    assert not supports(x, parts[:2], scale, base)
    assert not supports(x, parts, scale[:2], base)


def test_non_contiguous_x_rejected():
    # A K-wide slice of a wider buffer has row stride > K; the kernel addresses
    # rows as row * K, so this must be rejected rather than read out of bounds.
    x, parts, scale, base = _inputs(4096)
    wide = torch.randn(4096, K + 128, device="cuda", dtype=torch.bfloat16)
    view = wide[:, :K]
    assert not view.is_contiguous()
    assert not supports(view, parts, scale, base)
    with pytest.raises(ValueError, match="contiguous"):
        hc_parts_project(view, parts, scale, base, ITERS, RMS_EPS, HC_EPS)


def test_invalid_metadata_raises():
    x, parts, scale, base = _inputs(4096)
    bad_k = torch.randn(4096, K - 64, device="cuda", dtype=torch.bfloat16)
    assert bad_k.is_contiguous()
    with pytest.raises(ValueError, match="multiple of 128"):
        hc_parts_project(bad_k, parts, scale, base, ITERS, RMS_EPS, HC_EPS)
    with pytest.raises(ValueError, match="hc_mult"):
        hc_parts_project(x, parts, scale, base, ITERS, RMS_EPS, HC_EPS, hc_mult=2)
    with pytest.raises(ValueError, match="sinkhorn_iters"):
        hc_parts_project(x, parts, scale, base, 0, RMS_EPS, HC_EPS)
    with pytest.raises(ValueError, match="BF16"):
        hc_parts_project(
            x, (parts[0].float(), parts[1], parts[2]), scale, base, ITERS, RMS_EPS, HC_EPS
        )
    with pytest.raises(ValueError, match="3 elements"):
        hc_parts_project(x, parts, scale[:2], base, ITERS, RMS_EPS, HC_EPS)
