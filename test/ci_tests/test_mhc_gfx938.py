# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Independent PyTorch references for the gfx938 mHC output-buffer APIs."""

import pytest
import torch

import lightop
from lightop.gemm_ops import hc_boundary_partial_wave4_out
from lightop.norm import rmsnorm_int8_sinkhorn_out

H, S = 5120, 80
EPS = 1e-6
gfx938 = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available()
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"),
    reason="requires gfx938",
)


def test_public_exports():
    assert lightop.hc_boundary_partial_wave4_out is hc_boundary_partial_wave4_out
    assert lightop.rmsnorm_int8_sinkhorn_out is rmsnorm_int8_sinkhorn_out


@gfx938
@pytest.mark.parametrize("m", [6, 96, 192])
def test_boundary(m):
    gen = torch.Generator().manual_seed(261)
    # Small integers make projection and square sums exactly representable.
    res = torch.randint(-2, 3, (m, 4, H), generator=gen).float()
    w = torch.randint(-2, 3, (24, 4, H), generator=gen).float()
    mix = torch.empty(S, m, 24, device="cuda")
    sq = torch.empty(S, m, device="cuda")
    y = torch.empty(m, H, device="cuda", dtype=torch.bfloat16)
    pre = torch.full((m, 4), 0.25, device="cuda")
    args = (None, res.bfloat16().cuda(), None, None, pre, w.flatten(1).cuda(), None, y)
    assert hc_boundary_partial_wave4_out(*args, mix, sq)
    expected = torch.einsum("misk,nisk->smn", res.view(m, 4, S, 64), w.view(24, 4, S, 64))
    assert torch.equal(mix.cpu(), expected)
    assert torch.equal(sq.cpu(), res.square().view(m, 4, S, 64).sum((1, 3)).T)
    assert torch.equal(y.cpu(), res.mean(1).bfloat16())
    mix.fill_(42)
    assert not hc_boundary_partial_wave4_out(*args, mix, sq[:-1])
    assert (mix == 42).all()


@gfx938
@pytest.mark.parametrize("m", [6, 96, 192])
def test_rmsnorm_int8_sinkhorn(m):
    gen = torch.Generator().manual_seed(261)
    x = torch.randint(-3, 4, (m, H), generator=gen).bfloat16()
    w = torch.ones(H, dtype=torch.bfloat16)
    mix = torch.randn(S, m, 24, generator=gen)
    sq = torch.full((S, m), 256.0)
    scale = torch.tensor([0.05, 0.1, 0.15])
    base = torch.randn(24, generator=gen)
    inputs = [t.cuda() for t in (x, w, mix, sq, scale, base)]
    norm = torch.empty_like(inputs[0])
    q = torch.empty_like(norm, dtype=torch.int8)
    dequant, pre, post, comb = [
        torch.empty(m, *shape, device="cuda") for shape in [(1,), (4,), (4,), (4, 4)]
    ]
    outputs = (norm, q, dequant, pre, post, comb)
    assert rmsnorm_int8_sinkhorn_out(*inputs, *outputs, EPS, EPS, EPS)
    ref = (x.float() / (x.float().square().mean(1, keepdim=True) + EPS).sqrt()).bfloat16()
    peak = ref.float().abs().amax(1, keepdim=True)
    assert torch.equal(norm.cpu(), ref)
    assert torch.equal(q.cpu(), (ref.float() * (127 / peak)).round().to(torch.int8))
    torch.testing.assert_close(dequant.cpu(), peak / 127)

    logits = mix.sum(0) / (sq.sum(0)[:, None] / (4 * H) + EPS).sqrt()
    logits = logits * scale.repeat_interleave(torch.tensor([4, 4, 16])) + base
    torch.testing.assert_close(pre.cpu(), logits[:, :4].sigmoid() + EPS)
    torch.testing.assert_close(post.cpu(), 2 * logits[:, 4:8].sigmoid())
    mat = logits[:, 8:].reshape(m, 4, 4).softmax(-1) + EPS
    for i in range(20):
        if i:
            mat = mat / (mat.sum(-1, keepdim=True) + EPS)
        mat = mat / (mat.sum(-2, keepdim=True) + EPS)
    torch.testing.assert_close(comb.cpu(), mat)
    q.fill_(-128)
    assert not rmsnorm_int8_sinkhorn_out(*inputs, *outputs, -1, EPS, EPS)
    assert (q == -128).all()
