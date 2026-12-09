# SPDX-License-Identifier: Apache-2.0
"""GLM-XT native Top1024: independent sort oracle, overflow and graph coverage.

Optional synchronized helper timings: python test/ci_tests/test_glm_xt_topk.py
--benchmark. Source kernels are ported from xt-operators-current, never loaded
from its CPython 3.10 shared libraries. Native mode remains opt-in.
"""

import sys
import statistics
import math

import pytest
import torch

from lightop import op
from lightop.attention import glm_xt_top1024


def oracle(scores, lengths):
    # Python sorting of host values is deliberately independent of GPU ranking.
    logical = 65536 if scores.shape[1] == 66048 else scores.shape[1]
    result = []
    for values, length in zip(
        scores[:, :logical].cpu().tolist(), lengths.cpu().tolist()
    ):
        ids = [
            i for i in range(max(0, min(length, logical))) if math.isfinite(values[i])
        ]
        ids.sort(key=lambda i: (-values[i], i))
        result.append(ids[:1024] + [-1] * max(0, 1024 - len(ids)))
    return torch.tensor(result, dtype=torch.int32, device=scores.device).reshape(
        -1, 1024
    )


def device():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires HCU")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
        pytest.skip("requires gfx938")
    return "cuda"


@pytest.mark.parametrize("width", [51264, 65600, 66048])
@pytest.mark.parametrize("kind", ["random", "ties", "uniform", "extremes"])
def test_native_exact(width, kind, monkeypatch):
    target = device()
    torch.manual_seed(41)
    scores = torch.randn(5, width, device=target)
    if kind == "ties":
        scores.round_()
        scores[:, ::3] = -0.0
    elif kind == "uniform":
        scores.fill_(2)
        scores[4, 10007] = 8  # An unsampled outlier invalidates the uniform hint.
    elif kind == "extremes":
        scores.mul_(1e30)
        scores[:, 0::7] = float("nan")
        scores[:, 1::7] = float("inf")
        scores[:, 2::7] = -float("inf")
    if width == 66048:
        scores[:, 65536:] = 1e38  # Physical padding must never win.
    lengths = torch.tensor(
        [-7, 0, 999, 2049, width + 100], dtype=torch.int32, device=target
    )
    hits = []
    original = op.glm_xt_top1024

    def call(*args):
        hits.append(True)
        return original(*args)

    monkeypatch.setattr(op, "glm_xt_top1024", call)
    expected = oracle(scores, lengths)
    torch.testing.assert_close(
        glm_xt_top1024(scores, lengths), expected, rtol=0, atol=0
    )
    assert not hits
    torch.testing.assert_close(
        glm_xt_top1024(scores, lengths, native=True), expected, rtol=0, atol=0
    )
    assert len(hits) == 1
    if width == 66048:
        torch.testing.assert_close(
            glm_xt_top1024(scores[:, :65536], lengths, native=True),
            expected,
            rtol=0,
            atol=0,
        )


def test_native_large_rows():
    target = device()
    scores = torch.randn(97, 65600, device=target)
    lengths = torch.full((97,), 65600, dtype=torch.int32, device=target)
    actual = glm_xt_top1024(scores, lengths, native=True)
    expected = scores.argsort(descending=True, stable=True)[:, :1024].to(torch.int32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fallback_and_metadata(monkeypatch):
    def forbidden(*args):
        raise AssertionError("native path selected for unsupported input")

    monkeypatch.setattr(op, "glm_xt_top1024", forbidden, raising=False)
    scores = torch.tensor(
        [[2.0, 3.0, 3.0, float("nan"), float("inf"), -0.0, 0.0, -4.0]]
    )
    lengths = torch.tensor([100], dtype=torch.int32)
    expected = oracle(scores, lengths)
    torch.testing.assert_close(glm_xt_top1024(scores, lengths, native=True), expected)
    torch.testing.assert_close(
        glm_xt_top1024(scores[:, ::2], lengths, native=True),
        oracle(scores[:, ::2], lengths),
    )
    assert glm_xt_top1024(scores[:0], lengths[:0]).shape == (0, 1024)
    with pytest.raises(ValueError):
        glm_xt_top1024(scores.half(), lengths)
    with pytest.raises(ValueError):
        glm_xt_top1024(scores, lengths.long())


@pytest.mark.parametrize("layout", ["contiguous", "expanded", "transposed"])
@pytest.mark.parametrize("native", [False, True])
def test_padded_fallback_is_independent_of_layout(layout, native):
    scores = torch.zeros(1, 66048)
    scores[:, 65536:] = 1e6
    scores = scores.expand(2, -1)
    if layout == "contiguous":
        scores = scores.contiguous()
    elif layout == "transposed":
        scores = scores.t().contiguous().t()
    lengths = torch.full((2,), 66048, dtype=torch.int32)
    expected = torch.arange(1024, dtype=torch.int32).expand(2, -1)
    actual = glm_xt_top1024(scores, lengths, native=native)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_errors_and_graph(monkeypatch):
    target = device()
    scores = torch.randn(2, 51264, device=target)
    lengths = torch.tensor([1000, 51264], dtype=torch.int32, device=target)
    native = op.glm_xt_top1024
    monkeypatch.delattr(op, "glm_xt_top1024")
    with pytest.raises(RuntimeError, match="rebuild"):
        glm_xt_top1024(scores, lengths, native=True)

    def broken(*args):
        raise RuntimeError("launch sentinel")

    monkeypatch.setattr(op, "glm_xt_top1024", broken, raising=False)
    with pytest.raises(RuntimeError, match="launch sentinel"):
        glm_xt_top1024(scores, lengths, native=True)
    monkeypatch.setattr(op, "glm_xt_top1024", native)
    for _ in range(3):
        glm_xt_top1024(scores, lengths, native=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = glm_xt_top1024(scores, lengths, native=True)
    scores.normal_()
    lengths.fill_(3000)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(result, oracle(scores, lengths), rtol=0, atol=0)


def test_nondefault_device_stream():
    device()
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    torch.cuda.set_device(0)
    scores = torch.randn(3, 65600, device="cuda:1")
    lengths = torch.full((3,), 65600, dtype=torch.int32, device="cuda:1")
    stream = torch.cuda.Stream(device=1)
    stream.wait_stream(torch.cuda.current_stream(1))
    with torch.cuda.stream(stream):
        result = glm_xt_top1024(scores, lengths, native=True)
    stream.synchronize()
    assert torch.cuda.current_device() == 0
    torch.testing.assert_close(result, oracle(scores, lengths), rtol=0, atol=0)


if __name__ == "__main__" and "--benchmark" in sys.argv:
    scores = torch.randn(48, 65600, device="cuda")
    lengths = torch.full((48,), 65600, dtype=torch.int32, device="cuda")
    for use_native in (False, True):
        fn = lambda: glm_xt_top1024(scores, lengths, native=use_native)
        for _ in range(10):
            fn()
        samples = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            for _ in range(100):
                fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 10)
        us = statistics.median(samples)
        print(
            {
                "native": use_native,
                "shape": list(scores.shape),
                "median_us": us,
                "samples_us": samples,
                "logical_GB_s": (scores.numel() * 4 + 48 * 1024 * 4) / us / 1000,
            },
            flush=True,
        )
