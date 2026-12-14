# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Wave-per-token SiLU/clamp/INT8 quantization with legacy rounding semantics.

The wave path reuses the legacy arithmetic for both round_silu modes. Small
launch grids retain block reduction (below 256 blocks, or 512 for EP).
LEGACY=1 retains the block-reduction implementation for comparisons. Tests
cover independent references, small products, NaN row scales, aligned and
misaligned buffers, masks, and changed-input Graph replay. Run this file
explicitly for paired timing; ordinary pytest does not run benchmarks.
"""

import json
import os
from contextlib import contextmanager

import pytest
import torch

from lightop import fuse_silu_mul_clamp_quant, fuse_silu_mul_clamp_quant_ep

LIMIT = 10.0
FAST_HIDDEN = [512, 1024, 1536, 2048, 3072, 4096]
LEGACY_ENV = "LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")


@contextmanager
def legacy_kernel(enabled):
    previous = os.environ.get(LEGACY_ENV)
    os.environ[LEGACY_ENV] = str(int(enabled))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(LEGACY_ENV, None)
        else:
            os.environ[LEGACY_ENV] = previous


@pytest.fixture(autouse=True)
def default_dispatch():
    with legacy_kernel(False):
        yield


def _make_input(shape, dtype=torch.bfloat16, seed=0, scale=4.0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(shape, generator=generator, device="cuda") * scale).to(dtype)
    d = shape[-1] // 2
    edge = x.new_tensor([-12, -10, -9.5, 0, 9.5, 10, 10.5, 12])
    x.reshape(-1, 2 * d)[0, :8] = edge
    x.reshape(-1, 2 * d)[0, d:d + 8] = edge
    return x


def _reference(x, limit, round_silu):
    d = x.shape[-1] // 2
    gate = x[..., :d].clamp(max=limit)
    up = x[..., d:].clamp(-limit, limit)
    activated = torch.nn.functional.silu(gate.float())
    if round_silu:
        activated = activated.to(x.dtype).float()
    product = (activated * up.float()).to(x.dtype).float()
    absmax = product.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    scale = absmax / 127
    q = torch.round(product / scale).clamp(-128, 127).to(torch.int8)
    return q, scale


def _assert_bitexact(got, expected):
    assert torch.equal(got[0], expected[0])
    assert torch.equal(got[1], expected[1])


@pytest.mark.parametrize("tokens", [1, 7, 4099])
@pytest.mark.parametrize("hidden", FAST_HIDDEN)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("round_silu", [True, False])
def test_default_preserves_legacy(tokens, hidden, dtype, round_silu):
    x = _make_input((tokens, 2 * hidden), dtype, hidden + tokens)
    got = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    with legacy_kernel(True):
        expected = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    _assert_bitexact(got, expected)


@pytest.mark.parametrize("hidden", FAST_HIDDEN)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("round_silu", [True, False])
@pytest.mark.parametrize("limit", [10.0, 10.1])
def test_matches_independent_reference(hidden, dtype, round_silu, limit):
    x = _make_input((257, 2 * hidden), dtype, hidden)
    q, scale = fuse_silu_mul_clamp_quant(x, limit, round_silu=round_silu)
    rq, rs = _reference(x, limit, round_silu)
    assert (q.to(torch.int16) - rq.to(torch.int16)).abs().max().item() <= 1
    torch.testing.assert_close(scale, rs, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("hidden", [1536, 2048])
@pytest.mark.parametrize("round_silu", [True, False])
def test_saturated_scale_keeps_bf16_product_rounding(hidden, round_silu):
    x = torch.full((256, 2 * hidden), 10, dtype=torch.bfloat16, device="cuda")
    q, scale = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    assert torch.all(q == 127)
    torch.testing.assert_close(scale, torch.full_like(scale, 100 / 127), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("limit", [0.1, 10.0, 10.1, 1e-40, 1e-8, 65536.5, 3.5e38, float("inf")])
@pytest.mark.parametrize("round_silu", [True, False])
def test_clamp_boundaries_all_bf16_gate_patterns(limit, round_silu):
    tokens, hidden = 256, 2048
    x = _make_input((tokens, 2 * hidden), seed=814)
    patterns = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    x[:, :hidden].copy_(patterns.repeat(tokens * hidden // 65536).view(tokens, hidden))
    x[0, hidden], x[1, hidden + 1] = float("nan"), float("inf")
    x[2, hidden + 2], x[3, hidden + 3] = -float("inf"), -0.0
    q, scale = fuse_silu_mul_clamp_quant(x, limit, round_silu=round_silu)
    with legacy_kernel(True):
        old_q, old_scale = fuse_silu_mul_clamp_quant(x, limit, round_silu=round_silu)
    # NaN-to-INT8 conversion is outside the finite-output contract. The scale
    # must still match for every row, including mixed NaNs and overflowing rows.
    finite = (torch.isfinite(x[:, :hidden]) & torch.isfinite(x[:, hidden:])
              & torch.isfinite(scale))
    _assert_bitexact((q[finite], scale), (old_q[finite], old_scale))


@pytest.mark.parametrize("limit", [-10.0, 0.0, -0.0, float("nan")])
def test_invalid_clamp_limit_still_rejected(limit):
    x = torch.ones((256, 4096), device="cuda", dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError), match="positive"):
        fuse_silu_mul_clamp_quant(x, limit)


@pytest.mark.parametrize("round_silu", [True, False])
def test_fp16_small_product_rounds_to_zero(round_silu):
    x = torch.zeros((256, 4096), dtype=torch.float16, device="cuda")
    x[0, 0], x[0, 2048] = 2**-13, 2**-12
    q, scale = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    assert torch.count_nonzero(q).item() == 0
    torch.testing.assert_close(scale, torch.full_like(scale, 1e-10 / 127), rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("round_silu", [True, False])
@pytest.mark.parametrize("nan_in_up", [False, True])
def test_nan_clamp_matches_block_and_finite_reference(dtype, round_silu, nan_in_up):
    hidden = 2048
    x = torch.ones((256, 2 * hidden), dtype=dtype, device="cuda")
    x[0, hidden if nan_in_up else 0] = float("nan")
    q, scale = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    with legacy_kernel(True):
        old_q, old_scale = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    _assert_bitexact((q, scale), (old_q, old_scale))
    # The block path uses fminf(gate, limit) and fmaxf(up, -limit).
    # With one NaN operand the finite operand wins before quantization.
    clean = torch.ones_like(x)
    clean[0, hidden if nan_in_up else 0] = -LIMIT if nan_in_up else LIMIT
    reference_q, reference_scale = _reference(clean, LIMIT, round_silu)
    assert torch.equal(q, reference_q)
    torch.testing.assert_close(scale, reference_scale, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("input_offset,output_offset", [(8, 0), (1, 0), (0, 1), (1, 1)])
@pytest.mark.parametrize("round_silu", [True, False])
def test_offset_buffers_match_independent_reference(input_offset, output_offset, round_silu):
    tokens, hidden = 256, 2048
    buf = torch.empty(tokens * 2 * hidden + input_offset, dtype=torch.bfloat16, device="cuda")
    x = buf[input_offset:].view(tokens, 2 * hidden)
    x.copy_(_make_input(x.shape, seed=3))
    out = torch.full((tokens * hidden + output_offset,), 99, dtype=torch.int8, device="cuda")
    q = out[output_offset:].view(tokens, hidden)
    scale = torch.empty((tokens, 1), device="cuda")
    if input_offset == 8:
        assert x.data_ptr() % 16 == 0 and x.data_ptr() % 32 != 0
    got = fuse_silu_mul_clamp_quant(x, LIMIT, output=q, scales=scale, round_silu=round_silu)
    rq, rs = _reference(x, LIMIT, round_silu)
    assert (got[0].to(torch.int16) - rq.to(torch.int16)).abs().max().item() <= 1
    torch.testing.assert_close(got[1], rs, rtol=1e-6, atol=1e-8)
    assert torch.all(out[:output_offset] == 99)


def _assert_dispatch(run, expected_kernel):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]) as prof:
        run()
        torch.cuda.synchronize()
    assert any(expected_kernel in event.name for event in prof.events())


@pytest.mark.parametrize("offset,expected_kernel", [
    (0, "swiglu_clamp_quant_wave_kernel"),
    (8, "swiglu_clamp_quant_kernel"),
    (1, "swiglu_clamp_quant_scalar_kernel"),
])
def test_alignment_dispatch_hits_expected_kernel(offset, expected_kernel):
    hidden, tokens = 2048, 256
    buf = torch.zeros(tokens * 2 * hidden + offset, device="cuda", dtype=torch.bfloat16)
    x = buf[offset:].view(tokens, 2 * hidden)
    fuse_silu_mul_clamp_quant(x, LIMIT)
    _assert_dispatch(lambda: fuse_silu_mul_clamp_quant(x, LIMIT), expected_kernel)


@pytest.mark.skipif(not torch.version.hip, reason="ROCm GELU lookup kernel")
@pytest.mark.parametrize("input_offset,output_offset,expected_kernel", [
    (0, 0, "gelu_clamp_quant_large_m_lut_kernel"),
    (8, 0, "swiglu_clamp_quant_kernel"),
    (0, 8, "swiglu_clamp_quant_kernel"),
    (1, 0, "swiglu_clamp_quant_scalar_kernel"),
    (0, 1, "swiglu_clamp_quant_scalar_kernel"),
])
def test_large_ep_gelu_alignment(input_offset, output_offset, expected_kernel):
    capacity, hidden, valid = 8192, 1024, 17
    buf = torch.empty(capacity * 2 * hidden + input_offset, device="cuda", dtype=torch.bfloat16)
    x = buf[input_offset:].view(1, capacity, 2 * hidden)
    x[0, :valid].copy_(_make_input((valid, 2 * hidden), seed=42))
    out = torch.full((capacity * hidden + output_offset,), 99, device="cuda", dtype=torch.int8)
    q = out[output_offset:].view(1, capacity, hidden)
    scale = torch.full((1, capacity, 1), -1.0, device="cuda")
    mask = torch.tensor([valid], device="cuda", dtype=torch.int32)
    assert x.data_ptr() % 32 == 2 * input_offset
    assert q.data_ptr() % 16 == output_offset

    def run():
        fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask, output=q, scales=scale, use_gelu=True)

    _assert_dispatch(run, expected_kernel)
    gate, up = x[0, :valid].chunk(2, dim=-1)
    product = (torch.nn.functional.gelu(gate) * up).clamp(-LIMIT, LIMIT).float()
    ref_scale = product.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127
    ref_q = torch.round(product / ref_scale)
    torch.testing.assert_close(scale[0, :valid], ref_scale, rtol=1e-6, atol=1e-8)
    assert (q[0, :valid].float() - ref_q).abs().max().item() <= 1
    assert torch.all(out[:output_offset] == 99)
    assert torch.all(q[0, valid:] == 99) and torch.all(scale[0, valid:] == -1)


@pytest.mark.parametrize("ep", [False, True])
def test_masked_wave_grid_stride(ep):
    # Launch exactly the wave threshold, with more live rows than blocks.
    hidden = 2048
    capacity, hint = (17, 16) if ep else (2000, 256)
    counts = [17, 16, 1, 0] * 8 if ep else [777]
    mask = torch.tensor(counts, device="cuda", dtype=torch.int32)
    shape = (len(counts), capacity) if ep else (capacity,)
    x = _make_input((*shape, 2 * hidden), seed=47)
    q = torch.full((*shape, hidden), 99, device="cuda", dtype=torch.int8)
    scale = torch.full((*shape, 1), -1.0, device="cuda")

    def run():
        if ep:
            fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask, hint, q, scale)
        else:
            fuse_silu_mul_clamp_quant(x, LIMIT, output=q, scales=scale,
                                      num_local_tokens_tensor=mask, expect_m=hint)

    _assert_dispatch(run, "swiglu_clamp_quant_wave_kernel")
    valid = torch.arange(capacity, device="cuda") < (mask[:, None] if ep else mask)
    # Compare every live row to an unmasked, one-block-per-row launch.
    with legacy_kernel(True):
        expected = fuse_silu_mul_clamp_quant(x[valid], LIMIT)
    _assert_bitexact((q[valid], scale[valid]), expected)
    assert torch.all(q[~valid] == 99) and torch.all(scale[~valid] == -1)


@pytest.mark.parametrize("ep,launch_rows,wave", [
    (False, 255, False), (False, 256, True),
    (True, 15, False), (True, 16, True),
])
def test_small_grid_dispatch_boundary(ep, launch_rows, wave):
    shape = (32, 17, 4096) if ep else (launch_rows, 4096)
    x = _make_input(shape, seed=launch_rows)
    mask = torch.full((32,), 16, device="cuda", dtype=torch.int32) if ep else None
    def run():
        if ep:
            return fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask, launch_rows)
        return fuse_silu_mul_clamp_quant(x, LIMIT)
    run()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]) as prof:
        got = run()
        torch.cuda.synchronize()
    name = "swiglu_clamp_quant_wave_kernel" if wave else "swiglu_clamp_quant_kernel"
    assert any(name in event.name for event in prof.events())
    with legacy_kernel(True):
        expected = run()
    if ep:
        _assert_bitexact((got[0][:, :16], got[1][:, :16]),
                         (expected[0][:, :16], expected[1][:, :16]))
    else:
        _assert_bitexact(got, expected)


@pytest.mark.parametrize("hidden", [1024, 1536, 2048, 4096])
@pytest.mark.parametrize("experts,tokens", [(5, 9), (32, 17)])
@pytest.mark.parametrize("expect_m", [-1, 1, 3, 32])
@pytest.mark.parametrize("round_silu", [True, False])
def test_ep_valid_rows_and_sentinels(hidden, expect_m, round_silu, experts, tokens):
    x = _make_input((experts, tokens, 2 * hidden), seed=hidden)
    mask = torch.tensor(([tokens, 5, 1, 0, -3] * 7)[:experts], dtype=torch.int32, device="cuda")
    q = torch.full((experts, tokens, hidden), 99, dtype=torch.int8, device="cuda")
    scale = torch.full((experts, tokens, 1), -1.0, device="cuda")
    fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask, expect_m, q, scale, round_silu=round_silu)
    with legacy_kernel(True):
        expected = fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask, expect_m, round_silu=round_silu)
    valid = torch.arange(tokens, device="cuda")[None, :] < mask[:, None]
    _assert_bitexact((q[valid], scale[valid]), (expected[0][valid], expected[1][valid]))
    assert torch.all(q[~valid] == 99) and torch.all(scale[~valid] == -1)


@pytest.mark.parametrize("valid", [0, 1, 777, 2000])
@pytest.mark.parametrize("hidden", [1024, 2048, 3072])
@pytest.mark.parametrize("expect_m", [-1, 64])
@pytest.mark.parametrize("round_silu", [True, False])
def test_device_token_count(valid, round_silu, hidden, expect_m):
    tokens = 2000
    x = _make_input((tokens, 2 * hidden), seed=valid)
    nlt = torch.tensor([valid], device="cuda", dtype=torch.int32)
    q = torch.full((tokens, hidden), 99, device="cuda", dtype=torch.int8)
    s = torch.full((tokens, 1), -1.0, device="cuda")
    fuse_silu_mul_clamp_quant(x, LIMIT, output=q, scales=s, num_local_tokens_tensor=nlt,
                            expect_m=expect_m, round_silu=round_silu)
    with legacy_kernel(True):
        old = fuse_silu_mul_clamp_quant(x, LIMIT, num_local_tokens_tensor=nlt,
                                       expect_m=expect_m, round_silu=round_silu)
    _assert_bitexact((q[:valid], s[:valid]), (old[0][:valid], old[1][:valid]))
    assert torch.all(q[valid:] == 99) and torch.all(s[valid:] == -1)


@pytest.mark.parametrize("hidden", [1024, 2048, 4096])
def test_original_pr_zero_row_scale(hidden):
    x = torch.zeros((3, 2 * hidden), device="cuda", dtype=torch.bfloat16)
    q, scale = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.count_nonzero(q).item() == 0
    torch.testing.assert_close(scale, torch.full_like(scale, 1e-10 / 127), rtol=1e-6, atol=0)


@pytest.mark.parametrize("hidden", [1536, 2048])
def test_original_pr_positive_and_negative_saturation(hidden):
    x = torch.full((4, 2 * hidden), 50, device="cuda", dtype=torch.bfloat16)
    x[1, hidden:] = -50
    got = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.all(got[0][0] == 127) and torch.all(got[0][1] == -127)
    with legacy_kernel(True):
        expected = fuse_silu_mul_clamp_quant(x, LIMIT)
    _assert_bitexact(got, expected)


@pytest.mark.parametrize("hidden", [128, 768, 2560, 8192])
def test_uncovered_shape_preserves_legacy(hidden):
    x = _make_input((9, 2 * hidden), seed=hidden)
    got = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        expected = fuse_silu_mul_clamp_quant(x, LIMIT)
    _assert_bitexact(got, expected)


@pytest.mark.parametrize("use_gelu,use_smooth", [(True, False), (False, True), (True, True)])
def test_gelu_and_smooth_preserve_legacy(use_gelu, use_smooth):
    x = _make_input((17, 4096), seed=11)
    smooth = torch.linspace(0.5, 1.5, 2048, device="cuda") if use_smooth else None
    got = fuse_silu_mul_clamp_quant(x, LIMIT, use_gelu=use_gelu, smooth_scale=smooth)
    with legacy_kernel(True):
        expected = fuse_silu_mul_clamp_quant(x, LIMIT, use_gelu=use_gelu, smooth_scale=smooth)
    _assert_bitexact(got, expected)


@pytest.mark.parametrize("round_silu", [True, False])
def test_ep_offset_buffers_keep_masked_rows_untouched(round_silu):
    experts, tokens, hidden = 3, 5, 2048
    buf = torch.empty(experts * tokens * 2 * hidden + 1, dtype=torch.bfloat16, device="cuda")
    x = buf[1:].view(experts, tokens, 2 * hidden)
    x.copy_(_make_input(x.shape, seed=31))
    out = torch.full((experts * tokens * hidden + 1,), 99, dtype=torch.int8, device="cuda")
    q = out[1:].view(experts, tokens, hidden)
    scale = torch.full((experts, tokens, 1), -1.0, device="cuda")
    mask = torch.tensor([tokens, 2, 0], dtype=torch.int32, device="cuda")
    fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask, 1, q, scale, round_silu=round_silu)
    rq, rs = _reference(x, LIMIT, round_silu)
    valid = torch.arange(tokens, device="cuda")[None, :] < mask[:, None]
    assert (q[valid].to(torch.int16) - rq[valid].to(torch.int16)).abs().max().item() <= 1
    torch.testing.assert_close(scale[valid], rs[valid], rtol=1e-6, atol=1e-8)
    assert out[0] == 99
    assert torch.all(q[~valid] == 99) and torch.all(scale[~valid] == -1)


@pytest.mark.parametrize("tokens", [7, 256])
@pytest.mark.parametrize("round_silu", [True, False])
def test_graph_replay_reads_changed_input(tokens, round_silu):
    x = _make_input((tokens, 4096), seed=7)
    fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    pointers = [t.data_ptr() for t in got]
    for step in range(3):
        x.normal_()
        x[step].zero_()
        graph.replay()
        with legacy_kernel(True):
            expected = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
        _assert_bitexact(got, expected)
        assert pointers == [t.data_ptr() for t in got]


def _bench_us(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def main():
    # Match PR #239's direct benchmark: BF16, seed=0, scale=3, clamp=10,
    # hidden-major order, 10 warmups / 100 eager calls, preallocated outputs.
    # Keep timing explicit: pytest exercises correctness, not speed thresholds.
    for hidden in FAST_HIDDEN:
        for tokens in [128, 1024, 8192, 25088]:
            x = _make_input((tokens, 2 * hidden), seed=0, scale=3.0)
            q = torch.empty((tokens, hidden), device="cuda", dtype=torch.int8)
            s = torch.empty((tokens, 1), device="cuda")
            fn = lambda: fuse_silu_mul_clamp_quant(x, LIMIT, output=q, scales=s)
            with legacy_kernel(True):
                old = _bench_us(fn)
            with legacy_kernel(False):
                fast = _bench_us(fn)
            nbytes = x.numel() * x.element_size() + q.numel() + s.numel() * s.element_size()
            print(json.dumps(dict(tokens=tokens, hidden=hidden, dtype="torch.bfloat16",
                                  round_silu=True, fast_us=fast, legacy_us=old,
                                  speedup=old / fast, algorithm_bytes=nbytes,
                                  effective_GBps=nbytes / fast / 1e3)), flush=True)


if __name__ == "__main__":
    main()
