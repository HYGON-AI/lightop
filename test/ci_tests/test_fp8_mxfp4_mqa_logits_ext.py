# SPDX-License-Identifier: Apache-2.0

"""Correctness and performance checks for the gfx946 MQA extension.

Run with ``python -m pytest -q test/ci_tests/test_fp8_mxfp4_mqa_logits_ext.py`` on a
gfx946 host after rebuilding the LightOp extension.
"""

import statistics

import pytest
import torch


@pytest.fixture(scope="module")
def ext_op():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a HIP GPU")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx946":
        pytest.skip(f"mqa_logits_ext requires gfx946, got {arch}")
    from lightop import op

    return op.mqa_logits_ext


def _packed_scale(rows, heads=None):
    shape = (rows, heads) if heads is not None else (rows,)
    # Four UE8M0 bytes per int32. 127 represents a unit scale.
    return torch.full(shape + (4,), 127, dtype=torch.uint8).view(torch.int32).reshape(shape).contiguous()


def _fp4_case(t=32, heads=32, length=256):
    generator = torch.Generator().manual_seed(20261222)
    q = torch.randint(256, (t, heads, 64), dtype=torch.uint8, generator=generator).view(torch.int8)
    k = torch.randint(256, (length, 64), dtype=torch.uint8, generator=generator).view(torch.int8)
    q_scale = _packed_scale(t * heads).reshape(t, heads)
    k_scale = _packed_scale(length)
    weights = torch.randn(t, heads, generator=generator)
    starts = torch.zeros(t, dtype=torch.int32)
    ends = torch.full((t,), length, dtype=torch.int32)
    return q, q_scale, k, k_scale, weights, starts, ends


def _decode_fp4(packed):
    table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=packed.device,
    )
    raw = packed.view(torch.uint8).long()
    return table[torch.stack((raw & 15, raw >> 4), dim=-1).reshape(*packed.shape[:-1], -1)]


def _scaled_fp4(packed, scale):
    # Each UE8M0 byte scales 32 consecutive E2M1 elements.
    exponents = scale.view(torch.uint8).reshape(*scale.shape, 4).float() - 127
    return _decode_fp4(packed) * torch.exp2(exponents).repeat_interleave(32, dim=-1)


def _fp4_reference(case, width):
    q, qs, k, ks, weights, starts, ends = case
    qf = _scaled_fp4(q, qs)
    kf = _scaled_fp4(k, ks)
    out = torch.full((q.shape[0], width), -torch.inf)
    for row in range(q.shape[0]):
        begin = max(starts[row].item(), 0)
        end = min(ends[row].item(), k.shape[0], begin + width)
        if begin >= end:
            continue
        dots = torch.einsum("hd,ld->hl", qf[row], kf[begin:end])
        out[row, :end - begin] = (dots.relu() * weights[row, :, None]).sum(0)
    return out


def _median_ms(fn, warmup=10, repeats=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def test_mqa_logits_ext_mxfp4_correctness_and_perf(ext_op):
    case = _fp4_case()
    q, q_scale, k, k_scale, weights, starts, ends = (x.cuda() for x in case)

    def run():
        return ext_op(q, q_scale, k, k_scale, weights, starts, ends, k.shape[0], False)

    actual = run()
    expected = _fp4_reference(case, k.shape[0])
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-3)
    print(f"MQA_EXT_MXFP4 median_ms={_median_ms(run):.4f}")


def test_mqa_logits_ext_fp8_path_and_perf(ext_op):
    generator = torch.Generator().manual_seed(20261223)
    t, heads, length = 32, 32, 256
    qf = torch.randn(t, heads, 128, generator=generator)
    kf = torch.randn(length, 128, generator=generator)
    q = qf.to(torch.float8_e4m3fn).cuda()
    k = kf.to(torch.float8_e4m3fn).cuda()
    weights = torch.randn(t, heads, generator=generator).cuda()
    starts = torch.zeros(t, dtype=torch.int32, device="cuda")
    ends = torch.full((t,), length, dtype=torch.int32, device="cuda")

    def run():
        return ext_op(q, None, k, None, weights, starts, ends, length, False)

    actual = run()
    assert actual.shape == (t, length)
    assert torch.isfinite(actual).all()
    reference = torch.einsum("thd,ld->thl", q.float(), k.float())
    reference = (reference.relu() * weights[:, :, None]).sum(1)
    torch.testing.assert_close(actual, reference, rtol=1e-3, atol=1e-3)
    max_abs_err = (actual - reference).abs().max().item()
    print(f"MQA_EXT_FP8 median_ms={_median_ms(run):.4f} max_abs_err={max_abs_err:.4f}")


@pytest.mark.parametrize("width", [0, 17, 289])
def test_mxfp4_scaled_windows(ext_op, width):
    case = _fp4_case(t=10, length=521)
    q, qs, k, ks, weights, starts, ends = case
    generator = torch.Generator().manual_seed(21)
    for scale in (qs, ks):
        scale.view(torch.uint8).random_(125, 130, generator=generator)
    starts[:] = torch.tensor([0, 1, 2, 3, 7, 11, 13, 17, 510, -1])
    ends[:] = starts + torch.tensor([0, 1, 15, 16, 17, 63, 255, 300, 32, 8])
    args = (q.view(torch.uint8), qs, k.view(torch.uint8), ks, weights, starts, ends)
    actual = ext_op(*(x.cuda() for x in args), width, False)
    torch.testing.assert_close(actual.cpu(), _fp4_reference(case, width), rtol=1e-4, atol=2e-3)


@pytest.mark.parametrize("t,heads,n", [
    (7, 32, 257),
    (16, 32, 8193),
    (16, 8, 12288),
    (64, 32, 2560),
    (64, 32, 63),
    (65, 16, 513),
    (67, 64, 511),
    (90, 64, 1024),
    (64, 64, 512),
    (5, 4, 129),
    (3, 1, 15),
    (4, 2, 17),
    (7, 128, 65),
])
def test_fp8_scaled_windows(ext_op, t, heads, n):
    generator = torch.Generator().manual_seed(42)
    q = torch.randn(t, heads, 128, generator=generator).to(torch.float8_e4m3fn)
    k = torch.randn(n, 128, generator=generator).to(torch.float8_e4m3fn)
    weights = torch.randn(t, heads, generator=generator)
    scale = torch.rand(n, generator=generator)
    starts = torch.arange(t, dtype=torch.int32) % 9
    ends = n - torch.arange(t, dtype=torch.int32) % 17
    actual = ext_op(q.cuda(), None, k.cuda(), scale.cuda(), weights.cuda(),
                    starts.cuda(), ends.cuda(), n, True)
    dots = q.float() @ k.float().T
    ref = (dots.relu() * weights[:, :, None]).sum(1) * scale
    columns = torch.arange(n)
    ref.masked_fill_((columns < starts[:, None]) | (columns >= ends[:, None]), -torch.inf)
    torch.testing.assert_close(actual.cpu(), ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("heads,n", [(32, 8191), (64, 8191), (64, 8192)])
def test_fp8_causal_prefill(ext_op, heads, n):
    # Exercise both the 64x256 TLS kernel and the 64x512 packed kernel.
    # Sample complete rows to avoid materializing a [T,H,N] reference.
    t = 1050
    generator = torch.Generator().manual_seed(946)
    q = torch.randn(t, heads, 128, generator=generator).to(torch.float8_e4m3fn)
    k = torch.randn(n, 128, generator=generator).to(torch.float8_e4m3fn)
    weights = torch.randn(t, heads, generator=generator)
    scale = torch.rand(n, generator=generator)
    starts = torch.arange(t, dtype=torch.int32) % 17
    ends = (2 * n - t + torch.arange(t, dtype=torch.int32) + 1) // 2
    starts[64:128] = 513
    ends[64:128] = 550
    ends[128:192] = 0
    rows = [0, 1, 63, 64, 127, 128, 191, 192, 1023, 1024, t - 1]
    actual = ext_op(q.cuda(), None, k.cuda(), scale.cuda(), weights.cuda(),
                    starts.cuda(), ends.cuda(), n, True)
    assert actual.shape == (t, n) and actual.is_contiguous()
    ref = (q.float()[rows] @ k.float().T).relu_()
    ref = (ref * weights[rows, :, None]).sum(1) * scale
    col = torch.arange(n)
    ref.masked_fill_((col < starts[rows, None]) | (col >= ends[rows, None]), -torch.inf)
    torch.testing.assert_close(actual[rows].cpu(), ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("n", [8191, 8192])
def test_fp8_causal_guard_and_empty_windows(ext_op, n):
    # An extreme coefficient selects the unscaled MMAC loop for this tile.
    t = 1025
    q = torch.ones(t, 64, 128, device="cuda", dtype=torch.float8_e4m3fn)
    k = torch.ones(n, 128, device="cuda", dtype=q.dtype)
    w = torch.zeros(t, 64, device="cuda")
    w[:, 0] = 1.0
    w[0, 0] = 2.0 ** 104
    starts = torch.full((t,), 130, dtype=torch.int32, device="cuda")
    ends = starts + 8
    ends[1] = 0
    actual = ext_op(q, None, k, None, w, starts, ends, n, True)
    expected = torch.full_like(actual, -torch.inf)
    expected[:, 130:138] = w[:, :1] * 128
    expected[1] = -torch.inf
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
