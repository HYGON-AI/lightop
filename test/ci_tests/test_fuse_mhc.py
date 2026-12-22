# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Shifted mHC on wave64 HCUs.

Prepared weights automatically use packed projection partials for H=4096,
20 Sinkhorn steps and 30..80 rows in increments of 5.
"""

import json

import pytest
import torch


@pytest.fixture(scope="module")
def fuse():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HIP")
    props = torch.cuda.get_device_properties(0)
    if props.warp_size != 64:
        pytest.skip("requires wave64")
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


def _fma_reference(acc, a, b):
    # FP32 addcmul may round the product separately on some HIP builds.
    # Match the kernel's fmaf by rounding to FP32 after each multiply-add.
    return (acc.double() + a.double() * b.double()).float()


def reference(x, r, pre, post, comb, fn, scales, bases, weight, *, iters):
    z = _fma_reference(comb[:, 0, :, None] * r[:, 0:1, :].float(), post, x[:, None, :].float())
    for i in range(1, 4):
        z = _fma_reference(z, comb[:, i, :, None], r[:, i:i+1, :].float())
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
            u = _fma_reference(u, coeff, stream) if contract else u + coeff * stream
        u = u.bfloat16().float()
        assert u[0, 0].item() == (6.96875 if contract else 7.0)
        y = ((u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)) * weight).bfloat16()
        torch.testing.assert_close(got[1], y, rtol=.008, atol=1e-6)
        observed.append(got[1][0, :256])
        expected.append(y[0, :256])
    differs = expected[0] != expected[1]
    assert differs.any()
    assert ((observed[0] == expected[0]) & (observed[1] == expected[1]) & differs).any()


def _assert_bitwise_same(outputs, expected):
    assert len(outputs) == len(expected) == 5
    for got, ref in zip(outputs, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize(
    "rows,projection,gate",
    [
        (39, "mhc_linear", "mhc_gate_reduce_sinkhorn"),
        (40, "mhc_project_lds", "mhc_gate_rms_tiles"),
        (45, "mhc_project_lds", "mhc_gate_packed"),
        (80, "mhc_project_tiles", "mhc_gate_packed"),
        (81, "mhc_linear", "mhc_gate_reduce_sinkhorn"),
    ],
)
def test_packed_projection_dispatch(fuse, tmp_path, rows, projection, gate):
    """Assert both automatic dispatch and fallback independently of parity."""
    from lightop.attention import prepare_fuse_mhc_weight

    args = list(inputs(rows, 4096))
    args[5] = prepare_fuse_mhc_weight(args[5])
    fuse(*args)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fuse(*args)
        torch.cuda.synchronize()
    trace = tmp_path / "packed_mhc.json"
    prof.export_chrome_trace(str(trace))
    names = [
        event["name"]
        for event in json.loads(trace.read_text())["traceEvents"]
        if event.get("cat") == "kernel"
    ]
    for kernel in (projection, gate):
        assert any(kernel in name for name in names), names


@pytest.mark.parametrize("rows", range(30, 81, 5))
@pytest.mark.parametrize("combine_fma", [False, True])
def test_packed_projection_replay(fuse, rows, combine_fma):
    """Compare all five outputs with the fallback kernels on changing inputs."""
    from lightop.attention import prepare_fuse_mhc_weight

    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        args = list(inputs(rows + 1, 4096))
        args[5] = prepare_fuse_mhc_weight(args[5])

        def run(start, stop):
            batch = [v[start:stop] for v in args[:5]]
            return fuse(*batch, *args[5:], combine_fma=combine_fma)

        def fallback():
            # Rows are independent. An extra row disables specialization while
            # retaining the K split and reduction order. At the 40-row boundary
            # split the input in two to stay on the segmented reduction path.
            if rows == 40:
                halves = zip(run(0, 20), run(20, 40), strict=True)
                return tuple(torch.cat(pair) for pair in halves)
            return tuple(v[:rows] for v in run(0, rows + 1))

        _assert_bitwise_same(run(0, rows), fallback())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = run(0, rows)

        for step in range(3):
            if step == 1:
                args[0].zero_()
                args[1].zero_()
            elif step == 2:
                args[0].fill_(-0.125)
                args[1].fill_(0.25)
                args[7].neg_()
            graph.replay()
            _assert_bitwise_same(outputs, fallback())


@pytest.mark.parametrize(
    "rows,hidden,iters,prepare",
    [
        (1, 4096, 20, True),
        (25, 4096, 20, True),
        (41, 4096, 20, True),
        (85, 4096, 20, True),
        (40, 4096, 3, True),
        (80, 4096, 3, True),
        (40, 5120, 20, True),
        (80, 4096, 20, False),
    ],
)
def test_packed_projection_fallback(fuse, rows, hidden, iters, prepare):
    from lightop.attention import prepare_fuse_mhc_weight

    args = list(inputs(rows, hidden))
    expected = reference(*args, iters=iters)
    if prepare:
        args[5] = prepare_fuse_mhc_weight(args[5])
    assert_close_outputs(fuse(*args, num_sinkhorn_iters=iters), expected)


@pytest.mark.parametrize("rows", sorted({6 * bs for bs in range(1, 17)} | {0, 1, 40, 41, 128}))
@pytest.mark.parametrize("combine_fma", [False, True])
def test_quantized_boundary(fuse, rows, combine_fma):
    from lightop.attention import prepare_fuse_mhc_weight
    from lightop.quant import per_token_quant_int8

    args = list(inputs(rows, 5120))
    args[5] = prepare_fuse_mhc_weight(args[5])
    if rows:
        args[0][0].zero_()
        args[1][0].zero_()
        # Make the tail beyond the first 4096 elements dominate the scale.
        args[-1][-1] = 1024
    before = fuse(*args, combine_fma=combine_fma)
    after = fuse(*args, combine_fma=combine_fma, return_int8=True)
    _assert_bitwise_same(after[:5], before)
    q, scale = after[5:]
    assert q.shape == (rows, 5120) and q.dtype == torch.int8
    assert scale.shape == (rows, 1) and scale.dtype == torch.float32
    if rows:
        ref_q, ref_scale = per_token_quant_int8(before[1])
        assert torch.equal(q, ref_q)
        assert torch.equal(scale.view(torch.int32), ref_scale.view(torch.int32))
