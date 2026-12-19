# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import os

import pytest
import torch
import torch.nn.functional as F

from lightop import (
    fuse_silu_mul_clamp_quant,
    fuse_silu_mul_clamp_quant_ep,
)


def _reference(
    input: torch.Tensor,
    limit: float,
    use_gelu: bool = False,
    smooth_scale: torch.Tensor | None = None,
    round_silu: bool = True,
):
    hidden = input.shape[-1] // 2
    if use_gelu:
        gate = input[..., :hidden]
        up = input[..., hidden:]
        activated = F.gelu(gate, approximate="none") * up
        activated = activated.clamp(min=-limit, max=limit)
    else:
        gate = input[..., :hidden].clamp(max=limit)
        up = input[..., hidden:].clamp(min=-limit, max=limit)
        if round_silu:
            activated = F.silu(gate) * up
        else:
            activated = (F.silu(gate.float()) * up.float()).to(input.dtype)

    if smooth_scale is not None:
        activated = activated * smooth_scale.to(dtype=input.dtype)

    absmax = activated.float().abs().amax(dim=-1, keepdim=True)
    absmax = absmax.clamp_min(1.0e-10)
    scales = absmax / 127.0
    quantized = torch.round(activated.float() / scales)
    quantized = quantized.clamp(-128, 127).to(torch.int8)
    return quantized, scales


def _assert_quantized_close(actual, expected):
    actual_q, actual_scale = actual
    expected_q, expected_scale = expected
    for a, b in zip(actual, expected):
        assert a.shape == b.shape and a.dtype == b.dtype
    if actual_q.numel():
        assert (actual_q.to(torch.int16) - expected_q.to(torch.int16)).abs().max() <= 1
    torch.testing.assert_close(
        actual_scale, expected_scale, rtol=1.0e-6, atol=1.0e-8
    )


@pytest.fixture
def silu_and_mul_clamp():
    if os.environ.get("LIGHTOP_TEST_SGLANG_INTEGRATION") != "1":
        pytest.skip("set LIGHTOP_TEST_SGLANG_INTEGRATION=1 for SGLang integration")
    from sglang.kernels.ops.moe.dsv4 import silu_and_mul_clamp

    return silu_and_mul_clamp


def test_clamp_quant_activation_exports():
    from lightop import activation

    assert activation.fuse_silu_mul_clamp_quant is fuse_silu_mul_clamp_quant
    assert activation.fuse_silu_mul_clamp_quant_ep is fuse_silu_mul_clamp_quant_ep
    assert "fuse_silu_mul_clamp_quant" in activation.__all__
    assert "fuse_silu_mul_clamp_quant_ep" in activation.__all__


def test_product_rounding_native_capability():
    from lightop.fuse_silu_mul_quant import is_silu_clamp_product_rounding_available

    assert is_silu_clamp_product_rounding_available()


@pytest.mark.parametrize(
    "rows,hidden",
    [(0, 2304), (1, 2304), (16, 2304), (4096, 2304), (7, 128), (7, 513)],
)
@pytest.mark.parametrize("use_smooth", [False, True])
def test_product_rounding_matches_torch(rows, hidden, use_smooth):
    torch.manual_seed(1117)
    x = torch.randn(rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 4
    if rows:
        boundaries = torch.tensor(
            [-12, -10, -0.5, 0, 0.5, 9.5, 10, 12], device=x.device, dtype=x.dtype
        )
        x[0, :8] = boundaries
        x[0, hidden : hidden + 8] = boundaries
    if rows > 1:
        x[1].zero_()
    before = x.clone()
    smooth = torch.rand(hidden, device=x.device) + 0.5 if use_smooth else None
    actual = fuse_silu_mul_clamp_quant(
        x, 10.0, smooth_scale=smooth, round_silu=False
    )
    expected = _reference(x, 10.0, smooth_scale=smooth, round_silu=False)
    assert torch.equal(x, before)
    _assert_quantized_close(actual, expected)


@pytest.mark.parametrize("hidden", [128, 513, 2304])
@pytest.mark.parametrize("expect_m", [-1, 1, 3, 32])
@pytest.mark.parametrize("use_smooth", [False, True])
def test_product_rounding_ep_matches_torch(hidden, expect_m, use_smooth):
    torch.manual_seed(1118)
    experts, rows = 4, 9
    x = torch.randn(experts, rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 4
    before = x.clone()
    mask = torch.tensor([9, 5, 1, 0], device=x.device, dtype=torch.int32)
    smooth = torch.rand(hidden, device=x.device) + 0.5 if use_smooth else None
    q = torch.full((experts, rows, hidden), 99, device=x.device, dtype=torch.int8)
    scales = torch.full((experts, rows, 1), -1.0, device=x.device)
    actual = fuse_silu_mul_clamp_quant_ep(
        x, 10.0, mask, expect_m, q, scales, smooth_scale=smooth, round_silu=False
    )
    expected = _reference(x, 10.0, smooth_scale=smooth, round_silu=False)
    valid = torch.arange(rows, device=x.device)[None, :] < mask[:, None]
    _assert_quantized_close(
        tuple(t[valid] for t in actual), tuple(t[valid] for t in expected)
    )
    assert torch.equal(x, before)
    assert actual[0].data_ptr() == q.data_ptr()
    assert actual[1].data_ptr() == scales.data_ptr()
    assert torch.all(q[~valid] == 99)
    assert torch.all(scales[~valid] == -1.0)
    dispatched = fuse_silu_mul_clamp_quant(
        x, 10.0, mask_m=mask, expect_m=expect_m,
        smooth_scale=smooth, round_silu=False,
    )
    for a, b in zip(dispatched, actual):
        assert torch.equal(a[valid], b[valid])


@pytest.mark.parametrize(
    "experts,capacity,hidden,expect_m,round_silu,dtype,compact_waves,fallback_grid_y",
    [
        (experts, capacity, 2304, hint, True, torch.bfloat16,
         2 if hint <= 3 else 1, None)
        for experts, capacities in (
            (48, (1024, 2048)), (24, (2048, 4096)), (12, (4096, 8192))
        )
        for capacity in capacities for hint in range(1, 26)
    ] + [
        (experts, capacity, 2304, hint, True, torch.bfloat16,
         2 if hint <= 6 else 1, None)
        for experts, capacities in (
            (16, (1024, 2048)), (8, (2048, 4096)), (4, (4096, 8192))
        )
        for capacity in capacities for hint in range(1, 34)
    ] + [
        (64, 1024, 2048, hint, True, torch.bfloat16, 4, None)
        for hint in (*range(1, 9), 64)
    ] + [
        (64, 1024, 2048, 0, True, torch.bfloat16, 0, 1),
        (64, 1024, 2048, 9, True, torch.bfloat16, 0, 9),
        (64, 1024, 2048, 4, False, torch.bfloat16, 0, 4),
        (64, 512, 2048, 8, True, torch.bfloat16, 0, 8),
        (48, 2048, 2304, 26, True, torch.bfloat16, 0, 26),
        (16, 2048, 2304, 34, True, torch.bfloat16, 0, 34),
        (48, 2048, 2304, 0, True, torch.bfloat16, 0, 16),
        (16, 2048, 2304, 0, True, torch.bfloat16, 0, 16),
        (48, 3072, 2304, 25, True, torch.bfloat16, 0, 25),
        (24, 2048, 2304, 0, True, torch.bfloat16, 0, 1),
        (12, 4096, 2304, 26, True, torch.bfloat16, 0, 26),
        (8, 2048, 2304, 0, True, torch.bfloat16, 0, 1),
        (4, 4096, 2304, 34, True, torch.bfloat16, 0, 34),
        (24, 512, 2304, 7, True, torch.bfloat16, 0, 7),
        (12, 4096, 2304, 1, False, torch.bfloat16, 0, 1),
        (48, 512, 2304, 7, True, torch.bfloat16, 0, 16),
        (16, 512, 2304, 8, True, torch.bfloat16, 0, 16),
        (48, 1024, 2304, 7, False, torch.bfloat16, 0, 16),
        (16, 2048, 2304, 32, False, torch.bfloat16, 0, 32),
        (48, 128, 128, 7, True, torch.bfloat16, 0, 7),
        (32, 128, 2304, 7, True, torch.bfloat16, 0, 7),
        (48, 128, 2304, 7, True, torch.float16, 0, 7),
    ],
)
def test_gfx936_ep_compact_rows_match_fallback(
    experts,
    capacity,
    hidden,
    expect_m,
    round_silu,
    dtype,
    compact_waves,
    fallback_grid_y,
    tmp_path,
):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm device")
    props = torch.cuda.get_device_properties(0)
    if props.warp_size != 64:
        pytest.skip("compact row reduction requires wave64")

    torch.manual_seed(1124)
    x = torch.empty((experts, capacity, 2 * hidden), device="cuda", dtype=dtype)
    counts = [0] * experts
    # Include empty experts, uneven rows, and a hot expert at the C256 edge.
    counts[1], counts[experts // 2], counts[-1] = (
        1,
        min(capacity, max(17, expect_m * experts)),
        33,
    )
    if compact_waves and expect_m == (25 if experts in (12, 24, 48) else 33):
        counts[experts // 2] = capacity
    if compact_waves in (2, 4) and expect_m == 1:
        # An underestimated hint must still process multiple tasks per block.
        # This exercises wave_max reuse across iterations of the grid-stride loop.
        counts[experts // 2] = capacity
        assert sum(counts) > 480
    for expert, count in enumerate(counts):
        if count:
            x[expert, :count].normal_().mul_(4)
    mask = torch.tensor(counts, device=x.device, dtype=torch.int32)

    expected_q = torch.full((experts, capacity, hidden), 99, device=x.device, dtype=torch.int8)
    expected_scales = torch.full((experts, capacity, 1), -1.0, device=x.device, dtype=torch.float32)
    q, scales = expected_q.clone(), expected_scales.clone()
    # A zero hint forces the per-expert reference without changing valid rows.
    fuse_silu_mul_clamp_quant_ep(
        x,
        10.0,
        mask,
        0,
        expected_q,
        expected_scales,
        round_silu=round_silu,
    )
    # Warm up outside profiling so only the dispatched operator is inspected.
    fuse_silu_mul_clamp_quant_ep(x, 10.0, mask, expect_m, q, scales, round_silu=round_silu)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fuse_silu_mul_clamp_quant_ep(x, 10.0, mask, expect_m, q, scales, round_silu=round_silu)
        torch.cuda.synchronize()
    trace = tmp_path / "dispatch.json"
    prof.export_chrome_trace(str(trace))
    kernels = [e for e in json.loads(trace.read_text())["traceEvents"] if e.get("cat") == "kernel"]
    assert len(kernels) == 1
    kernel = kernels[0]
    if hidden != 2048 and not props.gcnArchName.startswith("gfx936"):
        # The existing H2304 optimization is device-specific. Other devices
        # still check the outputs of the generic per-expert kernel below.
        assert "swiglu_clamp_quant_kernel<" in kernel["name"]
    elif compact_waves:
        assert f"swiglu_compact_rows<{compact_waves}, {hidden}>" in kernel["name"]
        assert kernel["args"]["grid"] == [320 if compact_waves == 4 else 480, 1, 1]
        assert kernel["args"]["block"] == ([128, 1, 1] if compact_waves == 2 else [256, 1, 1])
    else:
        assert "swiglu_clamp_quant_kernel<" in kernel["name"]
        assert kernel["args"]["grid"] == [experts, fallback_grid_y, 1]
    assert torch.equal(q, expected_q)
    assert torch.equal(scales, expected_scales)

    if compact_waves == 4:
        valid = torch.arange(capacity, device=x.device)[None, :] < mask[:, None]
        _assert_quantized_close((q[valid], scales[valid]), _reference(x[valid], 10.0))
        assert torch.all(q[~valid] == 99)
        assert torch.all(scales[~valid] == -1.0)

    if compact_waves in (2, 4) and expect_m == 1:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fuse_silu_mul_clamp_quant_ep(
                x, 10.0, mask, expect_m, q, scales, round_silu=True
            )
        # Replay with changed values and an empty intermediate workload.
        # The graph must reread masked_m, preserve inactive output, and remain
        # bitwise equal to the existing per-expert kernel on every replay.
        for empty in (False, True, False):
            for expert, count in enumerate(counts):
                if count:
                    x[expert, :count].normal_().mul_(4)
            mask.copy_(torch.tensor(
                [0] * experts if empty else counts,
                device=x.device, dtype=torch.int32,
            ))
            q.fill_(99)
            scales.fill_(-1)
            expected_q.fill_(99)
            expected_scales.fill_(-1)
            graph.replay()
            fuse_silu_mul_clamp_quant_ep(
                x, 10.0, mask, 0, expected_q, expected_scales,
                round_silu=True,
            )
            assert torch.equal(q, expected_q)
            assert torch.equal(scales, expected_scales)


@pytest.mark.parametrize(
    "capacity, live, hidden, fast, expect_lut",
    [
        (33, 29, 2304, True, True),
        (257, 253, 2304, True, True),
        (257, 0, 2304, True, True),
        (8192, 8187, 2304, None, True),
        (8192, 8187, 2304, False, False),
        (8191, 37, 2304, None, False),
        (7, 7, 512, True, False),
    ],
)
def test_gfx936_ep_flat_silu_clamp_quant(
    capacity, live, hidden, fast, expect_lut, tmp_path
):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires an HCU device")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("requires gfx936")

    torch.manual_seed(167)
    x = torch.randn(1, capacity, 2 * hidden, dtype=torch.bfloat16, device="cuda") * 4
    x[:, 0] = 0
    mask = torch.tensor([live], dtype=torch.int32, device=x.device)
    q = torch.full((1, capacity, hidden), -123, dtype=torch.int8, device=x.device)
    scales = torch.full((1, capacity, 1), -3.0, dtype=torch.float32, device=x.device)
    hint = 8192 if capacity >= 8191 else -1
    options = {} if fast is None else {"prefill_fast": fast}

    def run(limit):
        return fuse_silu_mul_clamp_quant_ep(x, limit, mask, hint, q, scales, **options)

    # Reuse the same device table across clamp values, including a limit
    # that is not exactly representable in BF16.
    for limit in (7.0, 3.14):
        reference = fuse_silu_mul_clamp_quant_ep(
            x, limit, mask, hint, prefill_fast=False
        )
        q.fill_(-123)
        scales.fill_(-3.0)
        actual, actual_scales = run(limit)
        assert actual is q and actual_scales is scales
        assert torch.equal(q[:, :live], reference[0][:, :live])
        assert torch.equal(scales[:, :live], reference[1][:, :live])
        assert (q[:, live:] == -123).all()
        assert (scales[:, live:] == -3.0).all()

    name = _profile_clamp_quant_kernel(lambda: run(7.0), tmp_path / "flat_ep.json")
    assert ("swiglu_clamp_quant_flat_lut_kernel" in name) == expect_lut


def _profile_clamp_quant_kernel(run, trace):
    # A fallback can produce the same values. Verify the actual device path.
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        run()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    names = [
        event["name"]
        for event in json.loads(trace.read_text())["traceEvents"]
        if event.get("cat") == "kernel"
    ]
    assert len(names) == 1, names
    return names[0]


def test_gfx938_2d_silu_clamp_quant_replay(tmp_path):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires an HCU device")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not props.gcnArchName.startswith("gfx938"):
        pytest.skip("requires gfx938")

    torch.manual_seed(168)
    # The final row needs a second iteration of the grid-stride loop.
    capacity, hidden = 5120 * 4 + 1, 2304
    x = torch.randn(capacity, 2 * hidden, dtype=torch.bfloat16, device="cuda") * 4
    x[:2].zero_()
    # Reference rows for all positive and negative BF16 NaN encodings.
    nan_bits = torch.tensor(
        [*range(0x7F81, 0x8000), *range(-127, 0)], dtype=torch.int16, device=x.device
    )
    gate_rows = slice(2, 2 + nan_bits.numel())
    up_rows = slice(gate_rows.stop, gate_rows.stop + nan_bits.numel())
    x[gate_rows, 0], x[gate_rows, hidden] = 0, 1
    x[up_rows, 0], x[up_rows, hidden] = 1, 0
    count = torch.tensor([capacity], dtype=torch.int32, device=x.device)
    q = torch.empty((capacity, hidden), dtype=torch.int8, device=x.device)
    scales = torch.empty((capacity, 1), dtype=torch.float32, device=x.device)

    def run(limit=10.0, **kwargs):
        fuse_silu_mul_clamp_quant(
            x, limit, output=q, scales=scales, num_local_tokens_tensor=count, **kwargs
        )

    def prefill(**kwargs):
        run(prefill_fast=True, **kwargs)

    # Even with opt-in, nonstandard limits and grid hints keep the regular kernel.
    name = _profile_clamp_quant_kernel(lambda: prefill(limit=7.0), tmp_path / "limit.json")
    assert "swiglu_clamp_quant_kernel<" in name
    _assert_quantized_close((q, scales), _reference(x, 7.0))
    name = _profile_clamp_quant_kernel(lambda: prefill(expect_m=4096), tmp_path / "hint.json")
    assert "swiglu_clamp_quant_kernel<" in name
    # Identical layout and count must not opt in existing callers.
    name = _profile_clamp_quant_kernel(run, tmp_path / "default.json")
    assert "swiglu_clamp_quant_kernel<" in name
    expected_q, expected_scales = q.clone(), scales.clone()
    _assert_quantized_close((expected_q, expected_scales), _reference(x, 10.0))

    # Capture before the first table initialization as well as after warmup.
    cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold):
        prefill()
    prefill()
    name = _profile_clamp_quant_kernel(prefill, tmp_path / "gfx938.json")
    assert "swiglu_clamp_quant_gfx938_kernel<true>" in name
    assert torch.equal(q, expected_q)
    assert torch.equal(scales, expected_scales)
    warm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(warm):
        prefill()
    name = _profile_clamp_quant_kernel(run, tmp_path / "default_after_warmup.json")
    assert "swiglu_clamp_quant_kernel<" in name

    # NaNs leave both zero and mixed rows identical to their zero-product reference.
    x[0, 0] = x[1, hidden] = float("nan")
    x[0, hidden] = x[1, 0] = 1.0
    x.view(torch.int16)[gate_rows, 0] = nan_bits
    x.view(torch.int16)[up_rows, hidden] = nan_bits
    for live in (capacity - 4, 0, 1, 64, capacity):
        count.fill_(live)
        for graph in (cold, warm):
            q.fill_(-123)
            scales.fill_(-3.0)
            graph.replay()
            assert torch.equal(q[:live], expected_q[:live])
            assert torch.equal(scales[:live], expected_scales[:live])
            assert (q[live:] == -123).all()
            assert (scales[live:] == -3.0).all()
    assert torch.count_nonzero(q[:2]) == 0
    torch.testing.assert_close(
        scales[:2], torch.full_like(scales[:2], 1.0e-10 / 127.0),
        rtol=1.0e-6, atol=0,
    )


def test_product_rounding_graph_replay_matches_torch():
    x = torch.randn(16, 4608, device="cuda", dtype=torch.bfloat16)
    fuse_silu_mul_clamp_quant(x, 10.0, round_silu=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fuse_silu_mul_clamp_quant(x, 10.0, round_silu=False)
    pointers = [t.data_ptr() for t in actual]
    for repeat in range(3):
        x.normal_().mul_(4)
        x[repeat].zero_()
        before = x.clone()
        graph.replay()
        _assert_quantized_close(actual, _reference(x, 10.0, round_silu=False))
        assert torch.equal(x, before)
        assert pointers == [t.data_ptr() for t in actual]


@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.parametrize("hidden", [128, 768, 1536, 2048, 12288])
@pytest.mark.parametrize("use_gelu", [False, True])
def test_fuse_silu_mul_clamp_quant_glm_shapes(tokens, hidden, use_gelu):
    torch.manual_seed(1234)
    limit = 10.0
    input = (
        torch.randn((tokens, 2 * hidden), device="cuda", dtype=torch.bfloat16)
        * 4
    )
    # Exercise both clamp boundaries, not only the normal random range.
    input[0, :8] = torch.tensor(
        [-12.0, -10.0, -9.5, 0.0, 9.5, 10.0, 10.5, 12.0],
        device=input.device,
        dtype=input.dtype,
    )
    input[0, hidden : hidden + 8] = torch.tensor(
        [-12.0, -10.0, -9.5, 0.0, 9.5, 10.0, 10.5, 12.0],
        device=input.device,
        dtype=input.dtype,
    )

    actual_q, actual_scale = fuse_silu_mul_clamp_quant(
        input, limit, use_gelu=use_gelu
    )
    expected_q, expected_scale = _reference(input, limit, use_gelu=use_gelu)

    assert torch.max(
        torch.abs(actual_q.to(torch.int16) - expected_q.to(torch.int16))
    ).item() <= 1
    torch.testing.assert_close(
        actual_scale, expected_scale, rtol=1.0e-6, atol=1.0e-8
    )


@pytest.mark.parametrize(
    "rows,hidden", [(0, 2304), (1, 2304), (16, 2304), (4096, 2304), (7, 128)]
)
def test_product_rounding_matches_sglang_clamp_then_native_int8(
    rows, hidden, silu_and_mul_clamp
):
    from lightop.quant import per_token_quant_int8
    torch.manual_seed(1117)
    x = torch.randn(rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 4
    if rows:
        boundaries = torch.tensor(
            [-12, -10, -0.5, 0, 0.5, 9.5, 10, 12], device=x.device, dtype=x.dtype
        )
        x[0, :8] = boundaries
        x[0, hidden : hidden + 8] = boundaries
    source = x.clone()
    ref = x.new_empty((rows, hidden))
    if rows:
        silu_and_mul_clamp(x, ref, 10.0)
        expected = per_token_quant_int8(ref)
    else:
        expected = (
            torch.empty((0, hidden), device=x.device, dtype=torch.int8),
            torch.empty((0, 1), device=x.device, dtype=torch.float32),
        )
    actual = fuse_silu_mul_clamp_quant(x, 10.0, round_silu=False)
    assert torch.equal(x, source)
    for a, b in zip(actual, expected):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )


def test_product_rounding_graph_replay_reads_changed_input(silu_and_mul_clamp):
    from lightop.quant import per_token_quant_int8
    x = torch.randn(16, 4608, device="cuda", dtype=torch.bfloat16)
    fuse_silu_mul_clamp_quant(x, 10.0, round_silu=False)
    ref = x.new_empty((16, 2304))
    silu_and_mul_clamp(x, ref, 10.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fuse_silu_mul_clamp_quant(x, 10.0, round_silu=False)
    pointers = [t.data_ptr() for t in actual]
    for repeat in range(3):
        x.normal_()
        x[repeat].zero_()
        before = x.clone()
        graph.replay()
        silu_and_mul_clamp(x, ref, 10.0)
        expected = per_token_quant_int8(ref)
        assert torch.equal(x, before)
        assert pointers == [t.data_ptr() for t in actual]
        for a, b in zip(actual, expected):
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )


@pytest.mark.parametrize("expect_m", [-1, 1, 3, 32])
@pytest.mark.parametrize("use_smooth", [False, True])
def test_product_rounding_ep_matches_sglang_with_mask(
    expect_m, use_smooth, silu_and_mul_clamp
):
    from lightop.quant import per_token_quant_int8
    torch.manual_seed(1118)
    experts, rows, hidden = 4, 9, 2304
    x = torch.randn(experts, rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 4
    before = x.clone()
    mask = torch.tensor([9, 5, 1, 0], device=x.device, dtype=torch.int32)
    smooth = torch.rand(hidden, device=x.device) + 0.5 if use_smooth else None
    ref = x.new_empty((experts * rows, hidden))
    silu_and_mul_clamp(x.reshape(experts * rows, 2 * hidden), ref, 10.0)
    if smooth is not None:
        ref = ref * smooth.to(dtype=x.dtype)
    expected = per_token_quant_int8(ref.reshape(experts, rows, hidden))
    q = torch.full((experts, rows, hidden), 99, device=x.device, dtype=torch.int8)
    scales = torch.full((experts, rows, 1), -1.0, device=x.device)
    actual = fuse_silu_mul_clamp_quant_ep(
        x,
        10.0,
        mask,
        expect_m,
        q,
        scales,
        smooth_scale=smooth,
        round_silu=False,
    )
    valid = torch.arange(rows, device=x.device)[None, :] < mask[:, None]
    assert torch.equal(x, before)
    assert actual[0].data_ptr() == q.data_ptr()
    assert actual[1].data_ptr() == scales.data_ptr()
    for a, b in zip(actual, expected):
        assert torch.equal(a[valid].view(torch.uint8), b[valid].view(torch.uint8))
    assert torch.all(q[~valid] == 99)
    assert torch.all(scales[~valid] == -1.0)


def test_fuse_silu_mul_clamp_quant_zero_row_scale():
    input = torch.zeros((1, 4096), device="cuda", dtype=torch.bfloat16)

    actual_q, actual_scale = fuse_silu_mul_clamp_quant(input, 10.0)

    assert torch.count_nonzero(actual_q).item() == 0
    torch.testing.assert_close(
        actual_scale,
        torch.full_like(actual_scale, 1.0e-10 / 127.0),
        rtol=1.0e-6,
        atol=0,
    )


@pytest.mark.parametrize("hidden", [128, 513, 1536])
@pytest.mark.parametrize("expect_m", [-1, 1, 3, 32])
@pytest.mark.parametrize("use_gelu", [False, True])
def test_fuse_silu_mul_clamp_quant_ep_masked(hidden, expect_m, use_gelu):
    torch.manual_seed(2026)
    experts, tokens = 4, 9
    limit = 10.0
    mask_m = torch.tensor(
        [tokens, 5, 1, 0], device="cuda", dtype=torch.int32
    )
    input = (
        torch.randn(
            (experts, tokens, 2 * hidden),
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 4
    )

    actual_q, actual_scale = fuse_silu_mul_clamp_quant_ep(
        input, limit, mask_m, expect_m, use_gelu=use_gelu
    )
    dispatched_q, dispatched_scale = fuse_silu_mul_clamp_quant(
        input,
        limit,
        mask_m=mask_m,
        expect_m=expect_m,
        use_gelu=use_gelu,
    )
    expected_q, expected_scale = _reference(input, limit, use_gelu=use_gelu)
    valid = (
        torch.arange(tokens, device="cuda").unsqueeze(0)
        < mask_m.unsqueeze(1)
    )

    assert torch.max(
        torch.abs(
            actual_q[valid].to(torch.int16)
            - expected_q[valid].to(torch.int16)
        )
    ).item() <= 1
    torch.testing.assert_close(
        actual_scale[valid],
        expected_scale[valid],
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    assert torch.equal(dispatched_q[valid], actual_q[valid])
    torch.testing.assert_close(
        dispatched_scale[valid],
        actual_scale[valid],
        rtol=0,
        atol=0,
    )


def test_fuse_silu_mul_clamp_quant_ep_requires_mask():
    input = torch.empty((2, 4, 256), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="mask_m is required"):
        fuse_silu_mul_clamp_quant(input, 10.0, expect_m=2)


def test_fuse_gelu_mul_clamp_smooth_quant_matches_reference_ordering():
    torch.manual_seed(20260807)
    input = (
        torch.randn((17, 2048), device="cuda", dtype=torch.bfloat16) * 4
    )
    smooth_scale = torch.empty(
        (1024,), device="cuda", dtype=torch.float32
    ).uniform_(0.25, 1.75)

    actual_q, actual_scale = fuse_silu_mul_clamp_quant(
        input,
        8.0,
        use_gelu=True,
        smooth_scale=smooth_scale,
    )
    expected_q, expected_scale = _reference(
        input,
        8.0,
        use_gelu=True,
        smooth_scale=smooth_scale,
    )

    assert torch.max(
        torch.abs(actual_q.to(torch.int16) - expected_q.to(torch.int16))
    ).item() <= 1
    torch.testing.assert_close(
        actual_scale, expected_scale, rtol=1.0e-6, atol=1.0e-8
    )


def test_fuse_gelu_mul_clamp_smooth_quant_ep_masked():
    torch.manual_seed(20260808)
    experts, tokens, hidden = 16, 8, 1024
    input = torch.randn(
        (experts, tokens, 2 * hidden),
        device="cuda",
        dtype=torch.bfloat16,
    )
    smooth_scale = torch.empty(
        (hidden,), device="cuda", dtype=torch.float32
    ).uniform_(0.5, 2.0)
    mask_m = torch.tensor(
        [8, 7, 6, 5, 4, 3, 2, 1, 8, 6, 4, 2, 7, 5, 3, 0],
        device="cuda",
        dtype=torch.int32,
    )

    actual_q, actual_scale = fuse_silu_mul_clamp_quant_ep(
        input,
        8.0,
        mask_m,
        expect_m=4,
        use_gelu=True,
        smooth_scale=smooth_scale,
    )
    expected_q, expected_scale = _reference(
        input,
        8.0,
        use_gelu=True,
        smooth_scale=smooth_scale,
    )
    valid = (
        torch.arange(tokens, device="cuda").unsqueeze(0)
        < mask_m.unsqueeze(1)
    )

    assert torch.max(
        torch.abs(
            actual_q[valid].to(torch.int16)
            - expected_q[valid].to(torch.int16)
        )
    ).item() <= 1
    torch.testing.assert_close(
        actual_scale[valid],
        expected_scale[valid],
        rtol=1.0e-6,
        atol=1.0e-8,
    )


def test_fuse_gelu_mul_clamp_quant_default_preserves_legacy_api():
    torch.manual_seed(20260809)
    input = torch.randn((3, 256), device="cuda", dtype=torch.bfloat16)

    default_q, default_scale = fuse_silu_mul_clamp_quant(
        input, 8.0, use_gelu=True
    )
    none_q, none_scale = fuse_silu_mul_clamp_quant(
        input, 8.0, use_gelu=True, smooth_scale=None
    )

    assert torch.equal(default_q, none_q)
    torch.testing.assert_close(default_scale, none_scale, rtol=0, atol=0)
