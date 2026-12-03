# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Shifted mHC on gfx936, including non-tiled token counts and packed weights."""

import pytest
import torch


@pytest.fixture(scope="module")
def fuse():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires gfx936")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    from lightop.attention import fuse_mhc
    return fuse_mhc


def inputs(t, h):
    g = torch.Generator(device="cuda").manual_seed(314)
    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=g)
    bf = torch.bfloat16
    return (rand(t, h, dtype=bf), rand(t, 4, h, dtype=bf),
            rand(t, 4), rand(t, 4, 1), rand(t, 4, 4), rand(24, 4*h) / (4*h)**0.5,
            rand(3), rand(24), rand(h, dtype=bf))


def pack(fn):
    hi = fn.to(torch.bfloat16)
    lo = (fn - hi.float()).to(torch.bfloat16)
    return torch.stack((hi.reshape(-1, 4), lo.reshape(-1, 4)), dim=1).flatten()


@pytest.mark.parametrize("t,h", [(0, 4096), (1, 5120), (17, 4096), (65, 5120)])
def test_shifted_boundary(fuse, t, h):
    x, r, pre, post, comb, fn, scales, bases, weight = inputs(t, h)
    args = x, r, pre, post, comb
    kwargs = dict(num_sinkhorn_iters=3)
    actual = fuse(*args, fn, scales, bases, weight, **kwargs)
    from lightop.attention import prepare_fuse_mhc_weight
    prepared = fuse(*args, prepare_fuse_mhc_weight(fn), scales, bases, weight, **kwargs)
    legacy = fuse(*args, pack(fn), scales, bases, weight, **kwargs)
    for a, b in zip(actual, legacy):
        assert torch.equal(a, b)
    for index, (got, packed, like) in enumerate(zip(actual, prepared, (r, x, pre, post, comb))):
        assert got.shape == like.shape and got.dtype == like.dtype
        if index == 0:
            assert torch.equal(got, packed)
        elif index == 1:
            torch.testing.assert_close(got, packed, rtol=0.008, atol=1e-6)
        else:
            torch.testing.assert_close(got, packed, rtol=5e-5, atol=1e-5)
    if not t:
        return
    expected = reference(x, r, pre, post, comb, fn, scales, bases, weight, iters=3)
    assert_close_outputs(actual, expected)


def reference(x, r, pre, post, comb, fn, scales, bases, weight, *, iters):
    z = torch.addcmul(comb[:, 0, :, None] * r[:, 0:1, :].float(), post, x[:, None, :].float())
    for i in range(1, 4):
        z = torch.addcmul(z, comb[:, i, :, None], r[:, i:i+1, :].float())
    z = z.bfloat16()
    u = pre[:, 0:1] * z[:, 0].float()
    for j in range(1, 4):
        u = u + pre[:, j:j+1] * z[:, j].float()
    u = u.bfloat16().float()
    y = (u * torch.rsqrt(u.square().mean(1, keepdim=True) + 1e-6)
         * weight.float()).bfloat16()
    zz = z.flatten(1).float()
    # An explicit FP64 oracle avoids backend-specific FP32 GEMM precision.
    logits = (zz.double() @ fn.double().T).float()
    logits *= torch.rsqrt(zz.square().mean(1, keepdim=True) + 1e-6)
    logits = logits * scales.repeat_interleave(torch.tensor([4, 4, 16], device=x.device)) + bases
    a, b, c = logits.split([4, 4, 16], dim=-1)
    gates = c.view(-1, 4, 4).softmax(-1) + 1e-6
    gates /= gates.sum(-2, keepdim=True) + 1e-6
    for _ in range(iters - 1):
        gates /= gates.sum(-1, keepdim=True) + 1e-6
        gates /= gates.sum(-2, keepdim=True) + 1e-6
    return z, y, a.sigmoid() + 1e-6, (2 * b.sigmoid()).unsqueeze(-1), gates


def assert_close_outputs(actual, expected):
    assert torch.equal(actual[0], expected[0])
    # A different square-sum order can cross a BF16 midpoint.
    torch.testing.assert_close(actual[1], expected[1], atol=1e-6, rtol=0.008)
    for got, want in zip(actual[2:], expected[2:]):
        torch.testing.assert_close(got, want, rtol=5e-5, atol=8e-6)


@pytest.mark.parametrize("hidden", [4096, 5120])
def test_every_verify_row_count(fuse, hidden):
    from lightop.attention import prepare_fuse_mhc_weight
    x, r, pre, post, comb, fn, scales, bases, weight = inputs(40, hidden)
    expected = reference(x, r, pre, post, comb, fn, scales, bases, weight, iters=20)
    packed = prepare_fuse_mhc_weight(fn)
    for rows in range(1, 41):
        got = fuse(x[:rows], r[:rows], pre[:rows], post[:rows], comb[:rows],
                   packed, scales, bases, weight)
        assert_close_outputs(got, tuple(v[:rows] for v in expected))


def test_wrong_shape(fuse):
    args = list(inputs(1, 4096))
    args[4] = args[4].reshape(1, 16)
    with pytest.raises(RuntimeError, match="invalid fuse_mhc tensor"):
        fuse(*args)


def test_large_prepared_projection(fuse):
    from lightop.attention import prepare_fuse_mhc_weight
    args = list(inputs(2048, 5120))
    reference = fuse(*args)
    args[5] = prepare_fuse_mhc_weight(args[5])
    prepared = fuse(*args)
    for i, (a, b) in enumerate(zip(reference, prepared)):
        if i < 2:
            assert torch.equal(a, b)
        else:
            torch.testing.assert_close(a, b, rtol=5e-5, atol=1e-5)


def test_decode_combine_rounding_boundary(fuse):
    """These four terms put the fragmented and DeepGEMM sums on opposite sides of a BF16 tie."""
    x, r, pre, post, comb, fn, scales, bases, weight = inputs(20, 4096)
    x.zero_()
    post.zero_()
    comb.copy_(torch.eye(4, device=x.device))
    pre.copy_(torch.tensor([.7324997782707214, .6030504703521729,
                            .9182608723640442, .5212705135345459], device=x.device))
    r.fill_(1.25)
    vals = r.new_tensor([2.546875, 3.578125, 1.40625, 3.203125])
    r[:, :, :256] = vals[None, :, None]
    weight[:256] = torch.linspace(.6, 1.4, 256, device=x.device)
    from lightop.attention import prepare_fuse_mhc_weight
    packed = prepare_fuse_mhc_weight(fn)
    observed, expected = [], []
    for contract in (False, True):
        got = fuse(x, r, pre, post, comb, packed, scales, bases, weight, combine_fma=contract)
        u = torch.zeros_like(x, dtype=torch.float32)
        for route in range(4):
            coeff = pre[:, route:route + 1]
            stream = r[:, route].float()
            u = torch.addcmul(u, coeff, stream) if contract else u + coeff * stream
        u = u.bfloat16().float()
        assert u[0, 0].item() == (6.96875 if contract else 7.0)
        y = ((u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)) * weight).bfloat16()
        torch.testing.assert_close(got[1], y, rtol=.008, atol=1e-6)
        observed.append(got[1][0, :256])
        expected.append(y[0, :256])
    differs = expected[0] != expected[1]
    assert differs.any()
    assert ((observed[0] == expected[0]) & (observed[1] == expected[1]) & differs).any()
