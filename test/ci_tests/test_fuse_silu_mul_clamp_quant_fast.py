# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Accuracy + performance tests for the fast SiLU path of fuse_silu_mul_clamp_quant.

The fast path (d in {512, 1024, 1536, 2048, 3072, 4096}, BF16/FP16, no GELU,
no smooth) gives one wavefront per token a shuffle absmax instead of an LDS
reduction, wide vector loads and packed INT8 stores, and keeps the activation
in FP32.  Dropping the legacy kernel's intermediate round-trips through the
input dtype is what makes it bandwidth bound, so the results are *not*
bit-identical to LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY=1 -- they are closer to an
FP32 reference instead, and within one INT8 step of the legacy kernel.

LIGHTOP_SWIGLU_CLAMP_QUANT_EXACT=1 opts back in to replaying the legacy
rounding (for both round_silu=True and round_silu=False) bit for bit, at about
half the bandwidth.  It exists to A/B the layout change against the numerics
change, and has its own tests below.

Run directly for the benchmark table:
    python test_fuse_silu_mul_clamp_quant_fast.py
"""

import os
from contextlib import contextmanager

import pytest
import torch

from lightop import fuse_silu_mul_clamp_quant, fuse_silu_mul_clamp_quant_ep
from lightop.fuse_silu_mul_quant import is_silu_clamp_product_rounding_available

LIMIT = 10.0
FAST_HIDDEN = [512, 1024, 1536, 2048, 3072, 4096]
FALLBACK_HIDDEN = [128, 768, 2560, 8192]
LEGACY_ENV = "LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY"
EXACT_ENV = "LIGHTOP_SWIGLU_CLAMP_QUANT_EXACT"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA/ROCm 设备"
)

requires_product_rounding = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_silu_clamp_product_rounding_available(),
    reason="native package predates round_silu",
)


@contextmanager
def _env(name: str, enabled: bool):
    old = os.environ.get(name)
    os.environ[name] = "1" if enabled else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def legacy_kernel(enabled: bool):
    return _env(LEGACY_ENV, enabled)


def exact_rounding(enabled: bool):
    return _env(EXACT_ENV, enabled)


def _reference_fp32(input: torch.Tensor, limit: float):
    """clamp -> SiLU -> mul in FP32, per-token symmetric INT8 quant."""
    hidden = input.shape[-1] // 2
    gate = input[..., :hidden].float().clamp(max=limit)
    up = input[..., hidden:].float().clamp(min=-limit, max=limit)
    activated = gate * torch.sigmoid(gate) * up
    absmax = activated.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-10)
    scales = absmax / 127.0
    quantized = torch.round(activated / scales).clamp(-128, 127).to(torch.int8)
    return quantized, scales, activated


def _reference_rounded(input: torch.Tensor, limit: float, round_silu: bool):
    """Legacy ordering: intermediates materialized in the input dtype."""
    hidden = input.shape[-1] // 2
    dtype = input.dtype
    gate = input[..., :hidden].clamp(max=limit)
    up = input[..., hidden:].clamp(min=-limit, max=limit)
    silu = gate.float() * torch.sigmoid(gate.float())
    if round_silu:
        silu = silu.to(dtype).float()
    activated = (silu * up.float()).to(dtype).float()
    absmax = activated.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-10)
    scales = absmax / 127.0
    quantized = torch.round(activated / scales).clamp(-128, 127)
    return quantized.to(torch.int8), scales


def _make_input(shape, dtype=torch.bfloat16, seed=0, scale=4.0):
    torch.manual_seed(seed)
    x = torch.randn(shape, device="cuda", dtype=torch.float32) * scale
    hidden = shape[-1] // 2
    # Hit both clamp boundaries in the first row of gate and up.
    edge = torch.tensor([-12.0, -10.0, -9.5, 0.0, 9.5, 10.0, 10.5, 12.0])
    x.view(-1, shape[-1])[0, :8] = edge
    x.view(-1, shape[-1])[0, hidden : hidden + 8] = edge
    return x.to(dtype)


def _assert_bitexact(got, expected, what=""):
    q, s = got
    q_ref, s_ref = expected
    mismatch = q.to(torch.int16).ne(q_ref.to(torch.int16))
    assert not mismatch.any(), (
        f"{what}: {mismatch.sum().item()} / {q.numel()} INT8 values differ, "
        f"max |diff| "
        f"{(q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item()}"
    )
    assert torch.equal(s, s_ref), f"{what}: scales differ"


def _assert_int8_close(actual_q, actual_s, expected_q, expected_s, max_q_diff, scale_rtol):
    diff = (actual_q.to(torch.int16) - expected_q.to(torch.int16)).abs()
    assert diff.max().item() <= max_q_diff, f"max int8 diff {diff.max().item()}"
    # Off-by-one only at .5 rounding ties: must be rare.
    assert diff.ne(0).float().mean().item() < 1.0e-3
    torch.testing.assert_close(actual_s, expected_s, rtol=scale_rtol, atol=1.0e-12)


def _mean_err(q, s, truth):
    return (q.float() * s - truth).abs().mean().item()


def _assert_within_one_step(q, q_ref, what=""):
    """The FP32 ordering may move a value by at most one quantization step."""
    if q.numel() == 0:
        return
    diff = (q.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item()
    assert diff <= 1, f"{what}: max int8 diff {diff}"


# --------------------------------------------------------------------------
# The default fast path: more accurate than legacy, never further than 1 step
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 7, 4099])
@pytest.mark.parametrize("hidden", FAST_HIDDEN)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fast_path_is_closer_to_fp32_than_legacy(tokens, hidden, dtype):
    x = _make_input((tokens, 2 * hidden), dtype=dtype, seed=hidden + tokens)
    _, _, truth = _reference_fp32(x, LIMIT)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(x, LIMIT)
    err, err_legacy = _mean_err(q, s, truth), _mean_err(q_old, s_old, truth)
    assert err <= err_legacy * 1.001, (err, err_legacy)
    # Dropping the round-trips may only move a value by one quantization step.
    diff = (q.to(torch.int16) - q_old.to(torch.int16)).abs().max().item()
    assert diff <= 1, f"d={hidden} tokens={tokens} {dtype}: max int8 diff {diff}"


@pytest.mark.parametrize("hidden", FAST_HIDDEN)
def test_fast_path_matches_fp32_reference(hidden):
    x = _make_input((33, 2 * hidden), seed=hidden)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    rq, rs, _ = _reference_fp32(x, LIMIT)
    # exp2+rcp on device differ from torch's sigmoid by up to an ulp.
    _assert_int8_close(q, s, rq, rs, max_q_diff=1, scale_rtol=1.0e-5)


@requires_product_rounding
@pytest.mark.parametrize("hidden", [1024, 2048])
def test_round_silu_is_a_no_op_on_the_fast_path(hidden):
    """The fast path never materializes the activation, so the flag is moot."""
    x = _make_input((512, 2 * hidden), seed=5)
    q_true, s_true = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=True)
    q_false, s_false = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=False)
    _assert_bitexact((q_true, s_true), (q_false, s_false), f"d={hidden}")


@pytest.mark.parametrize("hidden", [1024, 2048, 3072])
@pytest.mark.parametrize("valid", [0, 1, 777, 2000])
@pytest.mark.parametrize("expect_m", [-1, 64])
def test_fast_path_num_local_tokens(hidden, valid, expect_m):
    tokens = 2000
    x = _make_input((tokens, 2 * hidden), seed=valid + hidden)
    nlt = torch.tensor([valid], device="cuda", dtype=torch.int32)

    def run():
        q = torch.full((tokens, hidden), 99, device="cuda", dtype=torch.int8)
        s = torch.full((tokens, 1), -1.0, device="cuda", dtype=torch.float32)
        fuse_silu_mul_clamp_quant(
            x, LIMIT, output=q, scales=s, num_local_tokens_tensor=nlt,
            expect_m=expect_m,
        )
        return q, s

    q, s = run()
    with exact_rounding(True):
        q_exact, s_exact = run()
    with legacy_kernel(True):
        q_old, s_old = run()
    _assert_bitexact((q_exact, s_exact), (q_old, s_old), f"num_local_tokens d={hidden}")
    _assert_within_one_step(q[:valid], q_old[:valid], f"num_local_tokens d={hidden}")
    # Rows past the device-side count must stay untouched.
    assert torch.all(q[valid:] == 99)
    assert torch.all(s[valid:] == -1.0)


@pytest.mark.parametrize("hidden", [1024, 1536, 2048])
@pytest.mark.parametrize("expect_m", [-1, 1, 3, 32])
def test_fast_path_ep_masked(hidden, expect_m):
    experts, tokens = 5, 9
    mask_m = torch.tensor([tokens, 5, 1, 0, -3], device="cuda", dtype=torch.int32)
    x = _make_input((experts, tokens, 2 * hidden), seed=hidden + expect_m)
    q, s = fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask_m, expect_m)
    q2, s2 = fuse_silu_mul_clamp_quant(x, LIMIT, mask_m=mask_m, expect_m=expect_m)
    with exact_rounding(True):
        q_exact, s_exact = fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask_m, expect_m)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask_m, expect_m)
    valid = torch.arange(tokens, device="cuda").unsqueeze(0) < mask_m.unsqueeze(1)
    _assert_bitexact(
        (q_exact[valid], s_exact[valid]), (q_old[valid], s_old[valid]), f"ep d={hidden}"
    )
    _, _, truth = _reference_fp32(x, LIMIT)
    assert _mean_err(q[valid], s[valid], truth[valid]) <= _mean_err(
        q_old[valid], s_old[valid], truth[valid]
    ) * 1.001
    assert torch.equal(q2[valid], q[valid])
    assert torch.equal(s2[valid], s[valid])


@pytest.mark.parametrize("hidden", [1024, 2048, 4096])
def test_fast_path_zero_row_scale(hidden):
    x = torch.zeros((3, 2 * hidden), device="cuda", dtype=torch.bfloat16)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.count_nonzero(q).item() == 0
    torch.testing.assert_close(
        s, torch.full_like(s, 1.0e-10 / 127.0), rtol=1.0e-6, atol=0
    )


@pytest.mark.parametrize("hidden", [1536, 2048])
def test_fast_path_saturated_rows(hidden):
    """Rows clamped everywhere must quantize exactly to +-127."""
    x = torch.full((4, 2 * hidden), 50.0, device="cuda", dtype=torch.bfloat16)
    x[1, hidden:] = -50.0
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.all(q[0] == 127) and torch.all(q[1] == -127)
    with exact_rounding(True):
        q_exact, s_exact = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(x, LIMIT)
    _assert_bitexact((q_exact, s_exact), (q_old, s_old), f"saturated d={hidden}")
    torch.testing.assert_close(s, s_old, rtol=1.0e-2, atol=0)


# --------------------------------------------------------------------------
# Fallbacks keep the legacy kernel
# --------------------------------------------------------------------------


@pytest.mark.parametrize("hidden", FALLBACK_HIDDEN)
def test_uncovered_hidden_falls_back_to_legacy(hidden):
    x = _make_input((9, 2 * hidden), seed=hidden)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.equal(q, q_old)
    assert torch.equal(s, s_old)


def test_misaligned_input_falls_back_to_legacy():
    hidden, tokens = 2048, 5
    buf = torch.empty(tokens * 2 * hidden + 1, device="cuda", dtype=torch.bfloat16)
    x = buf[1:].view(tokens, 2 * hidden)
    x.copy_(_make_input((tokens, 2 * hidden), seed=3))
    assert x.is_contiguous() and x.data_ptr() % 32 != 0
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.equal(q, q_old)
    assert torch.equal(s, s_old)


@pytest.mark.parametrize("use_gelu", [False, True])
def test_gelu_and_smooth_keep_legacy_kernel(use_gelu):
    hidden = 2048
    x = _make_input((17, 2 * hidden), seed=11)
    smooth = torch.empty(hidden, device="cuda", dtype=torch.float32).uniform_(0.5, 1.5)
    q, s = fuse_silu_mul_clamp_quant(x, LIMIT, use_gelu=use_gelu, smooth_scale=smooth)
    with legacy_kernel(True):
        q_old, s_old = fuse_silu_mul_clamp_quant(
            x, LIMIT, use_gelu=use_gelu, smooth_scale=smooth
        )
    assert torch.equal(q, q_old)
    assert torch.equal(s, s_old)


# --------------------------------------------------------------------------
# Opt-in bit-exact replay of the legacy rounding
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 7, 4099])
@pytest.mark.parametrize("hidden", FAST_HIDDEN)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_exact_opt_in_is_bitexact_with_legacy(tokens, hidden, dtype):
    x = _make_input((tokens, 2 * hidden), dtype=dtype, seed=hidden + tokens)
    with exact_rounding(True):
        fast = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        legacy = fuse_silu_mul_clamp_quant(x, LIMIT)
    _assert_bitexact(fast, legacy, f"d={hidden} tokens={tokens} {dtype}")


@requires_product_rounding
@pytest.mark.parametrize("tokens", [1, 7, 4099])
@pytest.mark.parametrize("hidden", FAST_HIDDEN)
def test_exact_opt_in_is_bitexact_with_legacy_product_rounding(tokens, hidden):
    x = _make_input((tokens, 2 * hidden), seed=hidden + tokens)
    with exact_rounding(True):
        fast = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=False)
    with legacy_kernel(True):
        legacy = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=False)
    _assert_bitexact(fast, legacy, f"round_silu=False d={hidden}")


@requires_product_rounding
@pytest.mark.parametrize("hidden", [1024, 2048])
def test_exact_opt_in_honours_round_silu(hidden):
    """Guard against the two rounding modes silently collapsing into one."""
    x = _make_input((512, 2 * hidden), seed=5)
    with exact_rounding(True):
        q_true, _ = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=True)
        q_false, _ = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=False)
    assert not torch.equal(q_true, q_false)


@pytest.mark.parametrize("hidden", FAST_HIDDEN)
@pytest.mark.parametrize("round_silu", [True, False])
def test_exact_opt_in_matches_torch_reference(hidden, round_silu):
    if not round_silu and not is_silu_clamp_product_rounding_available():
        pytest.skip("native package predates round_silu")
    x = _make_input((33, 2 * hidden), seed=hidden)
    with exact_rounding(True):
        q, s = fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
    rq, rs = _reference_rounded(x, LIMIT, round_silu)
    # exp2 on device differs from torch's expf by up to an ulp.
    _assert_int8_close(q, s, rq, rs, max_q_diff=1, scale_rtol=1.0e-6)


def test_exact_opt_in_does_not_leak_into_the_default():
    hidden = 2048
    x = _make_input((64, 2 * hidden), seed=19)
    with exact_rounding(True):
        q_exact, _ = fuse_silu_mul_clamp_quant(x, LIMIT)
    q_default, _ = fuse_silu_mul_clamp_quant(x, LIMIT)
    with legacy_kernel(True):
        q_legacy, _ = fuse_silu_mul_clamp_quant(x, LIMIT)
    assert torch.equal(q_exact, q_legacy)
    # The env var is read per call, so it must have changed something.
    assert not torch.equal(q_default, q_legacy)


# --------------------------------------------------------------------------
# Performance
# --------------------------------------------------------------------------


def _bench_us(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def _bench_all(tokens, hidden, dtype=torch.bfloat16):
    """Returns (legacy, fast, fast with the legacy rounding replayed) in us."""
    x = _make_input((tokens, 2 * hidden), dtype=dtype, seed=0, scale=3.0)
    q = torch.empty((tokens, hidden), device="cuda", dtype=torch.int8)
    s = torch.empty((tokens, 1), device="cuda", dtype=torch.float32)
    run = lambda **kw: _bench_us(
        lambda: fuse_silu_mul_clamp_quant(x, LIMIT, output=q, scales=s, **kw)
    )
    with legacy_kernel(True):
        t_legacy = run()
    t_fast = run()
    with exact_rounding(True):
        t_exact = run()
    nbytes = x.numel() * x.element_size() + q.numel() + s.numel() * 4
    return t_legacy, t_fast, t_exact, nbytes


# HY4 prefill expert activation: ~25k routed tokens per rank, moe d=2048.
@pytest.mark.parametrize("tokens,hidden", [(25088, 2048), (8192, 2048), (8192, 3072)])
def test_fast_path_speedup(tokens, hidden):
    t_legacy, t_fast, t_exact, nbytes = _bench_all(tokens, hidden)
    print(
        f"\n[swiglu_clamp_quant] tokens={tokens} d={hidden} "
        f"legacy={t_legacy:.1f}us ({nbytes / t_legacy / 1e3:.0f} GB/s) "
        f"fast={t_fast:.1f}us ({nbytes / t_fast / 1e3:.0f} GB/s, "
        f"{t_legacy / t_fast:.2f}x) "
        f"fast[exact]={t_exact:.1f}us ({t_legacy / t_exact:.2f}x)"
    )
    # Measured 2.9-3.2x (~1200 GB/s) on gfx938; the exact replay only gets
    # ~1.3x. Keep slack for noisy shared CI GPUs.
    assert t_fast < t_legacy / 2.0


def main():
    header = (
        f"{'tokens':>7} {'d':>5} {'legacy':>8} {'fast':>8} {'x':>6} "
        f"{'exact':>8} {'x':>6} {'GB/s':>6}"
    )
    print(header)
    for hidden in FAST_HIDDEN:
        for tokens in [128, 1024, 8192, 25088]:
            t_leg, t_fast, t_exact, nbytes = _bench_all(tokens, hidden)
            print(
                f"{tokens:7d} {hidden:5d} {t_leg:8.1f} {t_fast:8.1f} "
                f"{t_leg / t_fast:5.2f}x {t_exact:8.1f} {t_leg / t_exact:5.2f}x "
                f"{nbytes / t_fast / 1e3:6.0f}"
            )


if __name__ == "__main__":
    main()
