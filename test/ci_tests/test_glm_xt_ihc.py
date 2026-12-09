# SPDX-License-Identifier: Apache-2.0
"""GLM-XT identity residual HIP integration, independent Torch references.

The pre projection is packed once as [28672,8], not during each call. Native
execution is opt-in; tests cover the actual LightOp binding, fallback, BF16
rounding, stream/device handling and graph replay. No model/engine dependency.
Explicit performance run: python test/ci_tests/test_glm_xt_ihc.py --benchmark.
These synthetic helper timings are not model/serving speedups.
"""

import argparse
import json
import statistics
from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def api():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    import lightop.norm as norm

    return norm


def inputs(tokens, device="cuda", hidden=7168):
    generator = torch.Generator(device=device).manual_seed(391 + tokens)
    x = torch.randn(tokens, hidden * 4, device=device, generator=generator).bfloat16()
    weight = torch.randn(24, hidden * 4, device=device, generator=generator) * 0.01
    weight[8:] = float("nan")
    scale = torch.tensor([0.7, 0.4, float("nan")], device=device)
    bias = torch.randn(24, device=device, generator=generator) * 0.1
    bias[8:] = float("nan")
    y = torch.randn(tokens, hidden, device=device, generator=generator).bfloat16()
    return x, weight, scale, bias, y


def reference_pre(x, weight, scale, bias):
    inverse = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
    projected = torch.nn.functional.linear(x.float(), weight[:8]) * inverse
    before = torch.sigmoid(projected[:, :4] * scale[0] + bias[:4]) + 1e-6
    after = 2 * torch.sigmoid(projected[:, 4:] * scale[1] + bias[4:8])
    mixed = (before.unsqueeze(-1) * x.float().unflatten(1, (4, -1))).sum(1).bfloat16()
    return mixed, after


def reference_post(y, x, gates, limit):
    out = (
        (x.float().unflatten(1, (4, -1)) + gates.unsqueeze(-1) * y.float().unsqueeze(1))
        .flatten(1)
        .to(x.dtype)
    )
    if limit is not None:
        out = (limit * torch.tanh(out.float() / limit)).to(x.dtype)
    return out


@pytest.mark.parametrize("tokens", [0, 1, 7, 48, 65, 129])
def test_pre_binding_and_default(api, tokens):
    import lightop

    x, w, scale, bias, _ = inputs(tokens)
    packed = api.prepare_glm_xt_ihc_weight(w)
    assert packed.shape == (28672, 8) and packed.is_contiguous()
    assert torch.isfinite(packed).all()
    expected = reference_pre(x, w, scale, bias)
    before = x.clone()
    with patch.object(
        lightop.op, "glm_xt_ihc_pre", wraps=lightop.op.glm_xt_ihc_pre
    ) as called:
        default = api.glm_xt_ihc_pre(x, packed, scale, bias)
        assert called.call_count == 0
        actual = api.glm_xt_ihc_pre(x, packed, scale, bias, native=True)
        assert called.call_count == int(tokens > 0)
    for result in (default, actual):
        torch.testing.assert_close(result[0], expected[0], rtol=0.008, atol=0.004)
        torch.testing.assert_close(result[1], expected[1], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(x, before, rtol=0, atol=0)


@pytest.mark.parametrize("limit", [None, 3.0, 50000.0])
@pytest.mark.parametrize("tokens", [0, 1, 48])
def test_post_binding_rounding(api, limit, tokens):
    import lightop

    x, _, _, _, y = inputs(tokens)
    x *= 40000
    y *= 10000
    gates = torch.rand(tokens, 4, device="cuda")
    expected = reference_post(y, x, gates, limit)
    before = x.clone()
    with patch.object(
        lightop.op, "glm_xt_ihc_post", wraps=lightop.op.glm_xt_ihc_post
    ) as called:
        actual = api.glm_xt_ihc_post(y, x, gates, limit=limit, native=True)
        assert called.call_count == int(tokens > 0)
    torch.testing.assert_close(
        actual, expected, rtol=0 if limit is None else 0.008, atol=0
    )
    torch.testing.assert_close(x, before, rtol=0, atol=0)


def test_post_all_bf16_encodings(api):
    x = torch.zeros(3, 28672, device="cuda", dtype=torch.bfloat16)
    codes = (
        torch.arange(65536, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .cuda()
    )
    x.flatten()[:65536].copy_(codes)
    y = torch.zeros(3, 7168, device="cuda", dtype=torch.bfloat16)
    gates = torch.ones(3, 4, device="cuda")
    actual = api.glm_xt_ihc_post(y, x, gates, limit=50000.0, native=True)
    torch.testing.assert_close(
        actual.float(),
        reference_post(y, x, gates, 50000.0).float(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )


def test_cpu_shapes_layout_and_grad_fallback(api):
    import lightop

    x, w, scale, bias, y = inputs(2, "cpu", hidden=16)
    packed = api.prepare_glm_xt_ihc_weight(w)
    with patch.object(
        lightop.op, "glm_xt_ihc_pre", side_effect=AssertionError("native fallback")
    ):
        actual = api.glm_xt_ihc_pre(x, packed, scale, bias, native=True)
    torch.testing.assert_close(actual[0], reference_pre(x, w, scale, bias)[0])
    x, w, scale, bias, y = inputs(2)
    packed = api.prepare_glm_xt_ihc_weight(w).requires_grad_()
    with torch.enable_grad(), patch.object(
        lightop.op, "glm_xt_ihc_pre", side_effect=AssertionError("grad fallback")
    ):
        actual = api.glm_xt_ihc_pre(x, packed, scale, bias, native=True)
        actual[0].float().sum().backward()
    assert packed.grad is not None
    gates = torch.ones(2, 4, device="cuda")
    wide = torch.empty(2, 57344, device="cuda", dtype=x.dtype)
    wide[:, ::2] = x
    with patch.object(
        lightop.op, "glm_xt_ihc_post", side_effect=AssertionError("layout fallback")
    ):
        out = api.glm_xt_ihc_post(y, wide[:, ::2], gates, native=True)
    torch.testing.assert_close(out, reference_post(y, x, gates, None), rtol=0, atol=0)


def test_invalid_metadata_and_missing_native(api):
    import lightop

    x, w, scale, bias, y = inputs(1)
    packed = api.prepare_glm_xt_ihc_weight(w)
    with pytest.raises(ValueError, match="packed_weight"):
        api.glm_xt_ihc_pre(x, packed[:, :7], scale, bias, native=True)
    with pytest.raises(ValueError, match="positive"):
        api.glm_xt_ihc_post(
            y, x, torch.ones(1, 4, device="cuda"), limit=-1.0, native=True
        )
    with pytest.raises(RuntimeError, match="incompatible"):
        lightop.op.glm_xt_ihc_pre(x.float(), packed, scale, bias)
    with patch.object(lightop.op, "glm_xt_ihc_pre", None):
        with pytest.raises(RuntimeError, match="rebuild LightOp"):
            api.glm_xt_ihc_pre(x, packed, scale, bias, native=True)
    with patch.object(
        lightop.op, "glm_xt_ihc_pre", side_effect=RuntimeError("launch sentinel")
    ):
        with pytest.raises(RuntimeError, match="launch sentinel"):
            api.glm_xt_ihc_pre(x, packed, scale, bias, native=True)


def test_graph_replay_changed_inputs(api):
    x, w, scale, bias, y = inputs(7)
    packed = api.prepare_glm_xt_ihc_weight(w)

    def run():
        mixed, gates = api.glm_xt_ihc_pre(x, packed, scale, bias, native=True)
        return (
            mixed,
            gates,
            api.glm_xt_ihc_post(y, x, gates, limit=50000.0, native=True),
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for _ in range(2):
        x.normal_()
        y.normal_()
        graph.replay()
        torch.cuda.synchronize()
        expected, gates = reference_pre(x, w, scale, bias)
        torch.testing.assert_close(out[0], expected, rtol=0.008, atol=0.004)
        torch.testing.assert_close(out[1], gates, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(
            out[2], reference_post(y, x, gates, 50000.0), rtol=0.008, atol=0.004
        )


def test_cross_device_current_stream(api):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible gfx938 devices")
    if not torch.cuda.get_device_properties(1).gcnArchName.startswith("gfx938"):
        pytest.skip("requires second gfx938 device")
    previous = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        x, w, scale, bias, y = inputs(3, "cuda:1")
        packed = api.prepare_glm_xt_ihc_weight(w)
        stream = torch.cuda.Stream(device=1)
        stream.wait_stream(torch.cuda.current_stream(1))
        with torch.cuda.stream(stream):
            torch.cuda.set_device(0)
            actual, gates = api.glm_xt_ihc_pre(x, packed, scale, bias, native=True)
            assert torch.cuda.current_device() == 0
            written = api.glm_xt_ihc_post(y, x, gates, native=True)
            assert torch.cuda.current_device() == 0
        stream.synchronize()
        expected, expected_gates = reference_pre(x, w, scale, bias)
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.004)
        torch.testing.assert_close(gates, expected_gates, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(
            written, reference_post(y, x, expected_gates, None), rtol=0.008, atol=0.004
        )
    finally:
        torch.cuda.set_device(previous)


def benchmark():
    import lightop.norm as api

    x, w, scale, bias, y = inputs(48)
    packed = api.prepare_glm_xt_ihc_weight(w)
    gates = torch.rand(48, 4, device="cuda")
    results = []

    def measure(run):
        with torch.inference_mode():
            for _ in range(10):
                run()
            torch.cuda.synchronize()
            values = []
            for _ in range(5):
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                for _ in range(100):
                    run()
                end.record()
                end.synchronize()
                values.append(begin.elapsed_time(end) * 10)
            return {"median_us": statistics.median(values), "samples_us": values}

    for name, run, traffic in [
        (
            "ihc_pre_t48_d7168",
            lambda enabled: api.glm_xt_ihc_pre(x, packed, scale, bias, native=enabled),
            x.numel() * 2 + packed.numel() * 4 + 48 * 7168 * 2 + 48 * 4 * 4,
        ),
        (
            "ihc_post_clamp_t48_d7168",
            lambda enabled: api.glm_xt_ihc_post(
                y, x, gates, limit=50000.0, native=enabled
            ),
            y.numel() * 2 + x.numel() * 4 + gates.numel() * 4,
        ),
    ]:
        base, native = measure(lambda: run(False)), measure(lambda: run(True))
        results.append(
            dict(
                case=name,
                baseline=base,
                native=native,
                ratio=base["median_us"] / native["median_us"],
                logical_bytes=traffic,
                effective_gbps=traffic / native["median_us"] / 1000,
            )
        )
    print(
        json.dumps(
            {
                "scope": "single-card synthetic full helpers; pre weight packing amortized, no serving",
                "results": results,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
