# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""gfx938 SwiGLU INT8 dispatch, rounding and graph replay."""

import json
from contextlib import contextmanager

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or not torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).gcnArchName.startswith("gfx938"),
    reason="requires gfx938",
)

LEGACY = "LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY"
HIDDEN = 2304


def _outputs(x):
    shape = x.shape[:-1]
    return (
        torch.full((*shape, x.shape[-1] // 2), -128, dtype=torch.int8, device=x.device),
        torch.full((*shape, 1), -1.0, dtype=torch.float32, device=x.device),
    )


def _check(actual, reference, valid):
    q, scales = actual
    assert torch.equal(q, reference[0])
    assert torch.equal(scales.view(torch.int32), reference[1].view(torch.int32))
    assert torch.all(scales[valid] > 0) and torch.all(q[valid] != -128)
    assert torch.all(scales[~valid] == -1) and torch.all(q[~valid] == -128)


@contextmanager
def _profile(tmp_path):
    launches = []
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        yield launches
        torch.cuda.synchronize()
    trace = tmp_path / "dispatch.json"
    prof.export_chrome_trace(str(trace))
    launches.extend(
        e for e in json.loads(trace.read_text())["traceEvents"]
        if e.get("cat") == "kernel" and "swiglu_clamp_quant" in e["name"]
    )
    launches.sort(key=lambda e: e["ts"])


@pytest.mark.parametrize("layout", ["dense", "device_count", "masked_ep", "fallback_ep"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("round_silu", [True, False])
def test_gfx938_hidden2304_multiwave(layout, dtype, round_silu, monkeypatch, tmp_path):
    from lightop import fuse_silu_mul_clamp_quant

    experts = {"masked_ep": 3, "fallback_ep": 65}.get(layout, 0)
    rows = 8 if experts == 65 else 96
    shape = (experts, rows) if experts else (rows,)
    rng = torch.Generator(device="cuda").manual_seed(2304)
    x = torch.randn((*shape, 2 * HIDDEN), generator=rng, device="cuda", dtype=dtype)
    x.clamp_(-2, 2)
    # Make the final lane of the last wave supply the maximum. Row zero
    # exercises the scale floor and 9.97 needs rounding in both input types.
    x[..., HIDDEN - 1] = 9.5
    x[..., -1] = -11
    x[..., 0, :] = 0
    kwargs = {"round_silu": round_silu}
    valid = torch.ones(shape, dtype=torch.bool, device=x.device)
    if experts:
        mask = torch.tensor(
            [rows, 4, 0] + [1] * (experts - 3), device=x.device, dtype=torch.int32
        )
        kwargs.update(mask_m=mask, expect_m=2)
        valid = torch.arange(rows, device=x.device)[None, :] < mask[:, None]
    elif layout == "device_count":
        kwargs.update(
            num_local_tokens_tensor=torch.tensor([80], device=x.device, dtype=torch.int32),
            expect_m=16,
        )
        valid[80:] = False

    ref, got = _outputs(x), _outputs(x)
    with _profile(tmp_path) as kernels:
        monkeypatch.setenv(LEGACY, "1")
        fuse_silu_mul_clamp_quant(x, 9.97, output=ref[0], scales=ref[1], **kwargs)
        monkeypatch.delenv(LEGACY)
        fuse_silu_mul_clamp_quant(x, 9.97, output=got[0], scales=got[1], **kwargs)
    _check(got, ref, valid)

    old, new = kernels
    assert "swiglu_clamp_quant_kernel<" in old["name"]
    assert old["args"]["block"] == [512, 1, 1]
    if experts == 65:
        assert "swiglu_clamp_quant_kernel<" in new["name"]
    else:
        assert "swiglu_clamp_quant_multiwave_2304_kernel<" in new["name"]
    block, grid = {
        "dense": (576, [rows, 1, 1]),
        "device_count": (576, [16, 1, 1]),
        "masked_ep": (192, [6, 1, 1]),
        "fallback_ep": (512, [65, 2, 1]),
    }[layout]
    assert new["args"]["block"] == [block, 1, 1]
    if "grid" in new["args"]:
        assert new["args"]["grid"] == grid


@pytest.mark.parametrize("experts", [1, 20, 52, 64, 65])
def test_gfx938_hidden2304_ep_replay(experts, monkeypatch):
    from lightop import fuse_silu_mul_clamp_quant

    rows = 17
    rng = torch.Generator(device="cuda").manual_seed(experts)
    x = torch.randn(
        experts, rows, 2 * HIDDEN, device="cuda", dtype=torch.bfloat16, generator=rng
    )
    mask = torch.zeros(experts, dtype=torch.int32, device=x.device)
    got, ref = _outputs(x), _outputs(x)

    def launch(q, scales):
        fuse_silu_mul_clamp_quant(x, 10.0, output=q, scales=scales, mask_m=mask, expect_m=1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    monkeypatch.setenv(LEGACY, "0")
    with torch.cuda.stream(stream):
        launch(*got)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch(*got)
        monkeypatch.setenv(LEGACY, "1")
        for counts in (
            [-1] * experts,
            [0] * (experts - 1) + [rows + 1],
            [rows if i % 3 else 2 for i in range(experts)],
        ):
            mask.copy_(mask.new_tensor(counts))
            for q, scales in (got, ref):
                q.fill_(-128)
                scales.fill_(-1)
            launch(*ref)
            graph.replay()
            valid = torch.arange(rows, device=x.device)[None, :] < mask[:, None]
            _check(got, ref, valid)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("case", ["other_hidden", "fp32", "gelu", "smooth"])
def test_gfx938_multiwave_fallback(case, monkeypatch, tmp_path):
    from lightop import fuse_silu_mul_clamp_quant

    hidden = 2048 if case == "other_hidden" else HIDDEN
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    x = torch.randn(5, 2 * hidden, device="cuda", dtype=dtype)
    smooth = torch.rand(hidden, device=x.device) if case == "smooth" else None
    kwargs = {"use_gelu": case == "gelu", "smooth_scale": smooth}
    monkeypatch.setenv(LEGACY, "1")
    ref = fuse_silu_mul_clamp_quant(x, 10.0, **kwargs)
    monkeypatch.setenv(LEGACY, "0")
    with _profile(tmp_path) as kernels:
        got = fuse_silu_mul_clamp_quant(x, 10.0, **kwargs)
    _check(got, ref, torch.ones(5, device=x.device, dtype=torch.bool))
    (kernel,) = kernels
    assert "swiglu_clamp_quant_kernel<" in kernel["name"]
