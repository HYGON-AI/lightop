# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Correctness-first checks and synchronized Prefill fusion comparisons."""
from lightop.engram import engram_gated_residual
from lightop.attention.rope import inverse_rope_copy_bf16_64
from lightop.dsv4_prefill import build_interleaved_prefill_indices
from lightop.engram import engram_gather_owned_fp8
import pytest
from lightop import op
import argparse
import json
import os
import statistics
import time

import torch
import lightop
from lightop.attention import dsv41_rope_fake_quant_store
from lightop.rmsnorm import dsv41_pool_pairs_norm


def inputs(n, index_dtype=torch.int64, page_size=64):
    x = torch.randn(n, 512, device='cuda', dtype=torch.bfloat16)
    phase = torch.randn(n, 32, device='cuda')
    freqs = torch.polar(torch.ones_like(phase), phase)
    loc = (torch.randperm(n, device='cuda') + 1).to(index_dtype)
    page_bytes = ((page_size * 584 + 575) // 576) * 576
    cache = torch.full(((n + page_size) // page_size + 1, page_bytes), 165,
                       dtype=torch.uint8, device='cuda')
    return x, freqs, loc, cache


def reference(x, freqs, cache, loc, page_size):
    """Torch oracle: BF16 RoPE, per-16 FP4 round-trip, then V4 cache packing."""
    if x.shape[0] == 0:
        return
    tail = torch.view_as_complex(x[:, -64:].float().reshape(-1, 32, 2))
    rotated = torch.view_as_real(tail * freqs).flatten(-2).to(x.dtype)
    blocks = torch.cat((x[:, :-64], rotated), dim=-1).float().reshape(-1, 32, 16)
    scale = (blocks.abs().amax(dim=-1, keepdim=True) * (1. / 6.)).clamp(2**-9, 448.)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-6., 6.)
    magnitude = scaled.abs()
    step = torch.where(magnitude < 2., .5, torch.where(magnitude < 4., 1., 2.))
    rounded = torch.round(magnitude / step) * step * torch.sign(scaled)
    latent = (rounded * scale).flatten(-2).to(x.dtype)

    # V4 pages contain 576 data bytes/token and a separate 8-byte scale row.
    # Only seven scale bytes are written; the eighth and page padding stay intact.
    nope = latent[:, :448].float().reshape(-1, 7, 64)
    # Match DTK's HIP_FP8_TYPE_FNUZ clamp, including HCU's native E4M3 encoding.
    gfx = torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0] if torch.version.hip else ''
    fp8_max = 224. if gfx and gfx not in ('gfx950', 'gfx1200', 'gfx1201') else 448.
    fp8_dtype = torch.float8_e4m3fnuz if gfx == 'gfx942' else torch.float8_e4m3fn
    raw_scale = nope.abs().amax(dim=-1).clamp_min(1e-4) / fp8_max
    bits = raw_scale.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7fffff) != 0).to(torch.int32)
    physical_scale = (exponent << 23).view(torch.float32)
    data = (nope / physical_scale.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    data = data.view(torch.uint8).flatten(-2)
    rope = latent[:, 448:].contiguous().view(torch.uint8)
    page, offset = loc.long() // page_size, loc.long() % page_size
    cache[page[:, None], offset[:, None] * 576 + torch.arange(448, device=x.device)] = data
    cache[page[:, None], offset[:, None] * 576 + 448 + torch.arange(128, device=x.device)] = rope
    cache[page[:, None], page_size * 576 + offset[:, None] * 8 + torch.arange(7, device=x.device)] = exponent.to(torch.uint8)


def baseline(x, freqs, cache, loc, page_size):
    reference(x, freqs, cache, loc, page_size)


def candidate(x, freqs, cache, loc, page_size):
    dsv41_rope_fake_quant_store(x, freqs, cache, loc, page_size)


def correctness(baseline_only):
    torch.manual_seed(20261024)
    cases = 0
    for n in (0, 1, 63, 64, 65, 513):
        for index_dtype in (torch.int32, torch.int64):
            for page_size in (64, 128):
                x, freqs, loc, cache = inputs(n, index_dtype, page_size)
                expected, current = cache.clone(), cache.clone()
                reference(x, freqs, expected, loc, page_size)
                baseline(x, freqs, current, loc, page_size)
                torch.testing.assert_close(current, expected, atol=0, rtol=0)
                if not baseline_only:
                    actual = cache.clone()
                    candidate(x, freqs, actual, loc, page_size)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                cases += 1
    for magnitude in (0., 2**-10, .5, 1., 2., 4., 6., 100., 1000.):
        x, freqs, loc, cache = inputs(65)
        x.fill_(magnitude)
        x[:, 1::2].neg_()
        expected, actual = cache.clone(), cache.clone()
        reference(x, freqs, expected, loc, 64)
        (baseline if baseline_only else candidate)(x, freqs, actual, loc, 64)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        cases += 1
    if not baseline_only:
        # Unit scale and identity RoPE expose every FP4 tie-to-even boundary.
        x, freqs, loc, cache = inputs(3)
        ties = torch.tensor([6., .25, .75, 1.25, 1.75, 2.5, 3.5, 5.,
                             -6., -.25, -.75, -1.25, -1.75, -2.5, -3.5, -5.],
                            dtype=torch.bfloat16, device='cuda')
        x.copy_(ties.repeat(32).expand_as(x))
        freqs.fill_(1)
        expected, actual = cache.clone(), cache.clone()
        reference(x, freqs, expected, loc, 64)
        before = x.clone()
        candidate(x, torch.view_as_real(freqs).flatten(-2), actual, loc, 64)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(x, before, atol=0, rtol=0)
        cases += 1
        # Negative slots must not write any cache bytes or modify the input.
        x, freqs, loc, cache = inputs(65)
        loc[::2] = -1
        keep = loc >= 0
        expected, actual = cache.clone(), cache.clone()
        reference(x[keep], freqs[keep], expected, loc[keep], 64)
        candidate(x, freqs, actual, loc, 64)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        cases += 1
        x, freqs, loc, cache = inputs(65)
        for bad_x in (x.float(), x[:, ::2], x.cpu()):
            try:
                candidate(bad_x, freqs, cache, loc, 64)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Unsupported input was accepted')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        expected, actual = cache.clone(), cache.clone()
        with torch.cuda.stream(stream):
            reference(x, freqs, expected, loc, 64)
            candidate(x, freqs, actual, loc, 64)
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.cuda.synchronize()
    print(json.dumps(dict(phase='correctness', cases=cases,
                          cache_bytes='exact',
                          candidate_checked=not baseline_only)), flush=True)


def timing(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(100):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1000)
    values = torch.tensor(samples, dtype=torch.float64)
    mean = statistics.mean(samples)
    return dict(mean_us=mean, p50_us=values.quantile(.5).item(),
                p90_us=values.quantile(.9).item(), cv=statistics.stdev(samples) / mean)


def pool_norm_inputs(n, strided=False, weight_dtype=torch.float32):
    width = 1024 if strided else 512
    tensors = [torch.randn(n, width, device='cuda')[:, :512] for _ in range(4)]
    weight = (torch.rand(512, device='cuda') + .5).to(weight_dtype)
    return (*tensors, weight, 1e-6)


def pool_norm_reference(previous, current, previous_score, score, weight, eps):
    probabilities = torch.stack((previous_score, score), dim=1).softmax(dim=1)
    pooled = (torch.stack((previous, current), dim=1) * probabilities).sum(dim=1)
    pooled = pooled.bfloat16().float()
    inv_rms = torch.rsqrt(pooled.square().mean(dim=-1, keepdim=True) + eps)
    return ((pooled * inv_rms) * weight.float()).bfloat16()


def assert_pool_norm_close(actual, expected):
    """Allow at most one BF16 representable step; signed zeros compare equal."""
    if (actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16
            or actual.shape != expected.shape or actual.device != expected.device):
        raise AssertionError('Pool/norm results must have matching BF16 metadata')
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError('Pool/norm results must be finite')
    actual_bits = actual.contiguous().view(torch.int16).to(torch.int32)
    expected_bits = expected.contiguous().view(torch.int16).to(torch.int32)
    actual_order = torch.where(actual_bits < 0, -32768 - actual_bits, actual_bits)
    expected_order = torch.where(expected_bits < 0, -32768 - expected_bits, expected_bits)
    ulps = (actual_order - expected_order).abs()
    torch.testing.assert_close(ulps, torch.zeros_like(ulps), rtol=0, atol=1)


def pool_norm_main(args):
    torch.manual_seed(20261024)
    candidate = dsv41_pool_pairs_norm if not args.baseline_only else pool_norm_reference
    if args.profile_only:
        for n in args.rows:
            data = pool_norm_inputs(n, strided=True)
            for _ in range(10):
                candidate(*data)
            torch.cuda.synchronize()
        return
    cases = 0
    for n in tuple(dict.fromkeys((0, 1,63, 64, 65, 513, *args.rows))):
        for strided in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                data = pool_norm_inputs(n, strided, dtype)
                before = [x.clone() for x in data[:-1]]
                expected, actual = pool_norm_reference(*data), candidate(*data)
                if not torch.equal(expected, actual):
                    print(json.dumps(dict(phase='pool_norm_difference', rows=n, strided=strided,
                                          weight_dtype=str(dtype), mismatches=(expected != actual).sum().item(),
                                          max_abs=(expected.float() - actual.float()).abs().max().item())), flush=True)
                assert_pool_norm_close(actual, expected)
                for original, unchanged in zip(data[:-1], before):
                    torch.testing.assert_close(original, unchanged, rtol=0, atol=0)
                cases += 1
    for magnitude in (0., 1e-6, 1., 1000.):
        data = list(pool_norm_inputs(65, True))
        data[0].fill_(magnitude)
        data[1].fill_(-magnitude)
        data[2].fill_(1000. if magnitude else 0.)
        data[3].fill_(-1000. if magnitude else 0.)
        assert_pool_norm_close(candidate(*data), pool_norm_reference(*data))
        cases += 1
    if not args.baseline_only:
        data = pool_norm_inputs(65)
        for replacement, index in ((data[0].double(), 0), (data[0][:, ::2], 0),
                                   (data[4][::2], 4), (0., 5)):
            invalid = list(data)
            invalid[index] = replacement
            try:
                candidate(*invalid)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Unsupported pool/norm metadata accepted')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected, actual = pool_norm_reference(*data), candidate(*data)
        torch.cuda.current_stream().wait_stream(stream)
        assert_pool_norm_close(actual, expected)
        cases += 1
    print(json.dumps(dict(phase='pool_norm_correctness', cases=cases, max_bf16_ulp=1)), flush=True)
    if args.correctness_only:
        return
    for n in args.rows:
        for strided in (False, True):
            data = pool_norm_inputs(n, strided)
            for repeat in range(3):
                variants = [('baseline', pool_norm_reference)]
                if not args.baseline_only:
                    variants.append(('candidate', candidate))
                if repeat % 2:
                    variants.reverse()
                results = {}
                for label, fn in variants:
                    stats = timing(lambda: fn(*data))
                    stats['effective_GB_s'] = n * 512 * (4 * 4 + 2) / stats['mean_us'] / 1000
                    results[label] = stats
                print(json.dumps(dict(phase='pool_norm_benchmark', rows=n, strided=strided,
                                      repeat=repeat, **results)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--correctness-only', action='store_true')
    parser.add_argument('--profile-only', action='store_true')
    parser.add_argument('--pool-norm', action='store_true')
    parser.add_argument('--rows', type=int, nargs='+', default=[512, 1024, 2048, 4096, 8192, 32768])
    args = parser.parse_args()
    print(json.dumps(dict(torch=torch.__version__, hip=torch.version.hip,
                          gfx=torch.cuda.get_device_properties(0).gcnArchName,
                          selected_card=os.environ.get('HIP_VISIBLE_DEVICES'),
                          lightop=lightop.__file__, reference_impl='torch')), flush=True)
    if args.pool_norm:
        pool_norm_main(args)
        return
    if args.profile_only:
        for n in args.rows:
            x, freqs, loc, cache = inputs(n)
            fn = baseline if args.baseline_only else candidate
            for _ in range(10):
                fn(x, freqs, cache, loc, 64)
            torch.cuda.synchronize()
        return
    correctness(args.baseline_only)
    if args.correctness_only:
        return
    for n in args.rows:
        x, freqs, loc, cache = inputs(n)
        for repeat in range(3):
            results = {}
            variants = [('baseline', baseline)]
            if not args.baseline_only:
                variants.append(('candidate', candidate))
            if repeat % 2:
                variants.reverse()
            for name, fn in variants:
                stats = timing(lambda: fn(x, freqs, cache, loc, 64))
                stats['effective_GB_s'] = n * (1024 + 256 + 8 + 583) / stats['mean_us'] / 1000
                results[name] = stats
            print(json.dumps(dict(phase='benchmark', rows=n, repeat=repeat,
                                  dtype='bf16', page_size=64, **results)), flush=True)


if __name__ == '__main__':
    main()


def _exact(got, wanted):
    assert torch.equal(got.cpu().view(torch.uint8), wanted.view(torch.uint8))


@pytest.mark.parametrize("integer", [torch.int32, torch.int64])
def test_overlap_snapshots_page_before_commit(integer):
    # Row 0 commits page 1, whose *old* value is needed by row 1 in this step.
    # Row 2 reads negative physical page -1 and row 3 is a padding request.
    n, width, padding = 4, 1024, 4
    pos = torch.tensor([255, 256, 512, 8], dtype=integer)
    req = torch.tensor([0, 1, 2, -9], dtype=integer)
    slots = torch.tensor([511, 768, 1024, -1], dtype=integer)
    last = torch.tensor([0, 1, 2, 3], dtype=integer)
    valid = torch.tensor([True, True, True, False])
    table = torch.zeros((4, 524), dtype=integer, device="cuda")[:, 4:516]
    table[1, 255] = 511
    table[2, 511] = -1
    torch.manual_seed(107)
    x, g = [torch.randn(n, width) for _ in range(2)]
    caches = [torch.randn(rows, 1, width) for rows in (5, 5, 6, 6)]
    actual = [value.cuda() for value in caches]
    args = [x, g, pos, slots, req, pos, valid, last, valid]
    from lightop.kvcache import gather_and_update_paged_history

    pairs, gates, mask = gather_and_update_paged_history(
        *(t.cuda() for t in args), table, *actual, 256, padding
    )
    for out, fresh, state, pages, got_state, got_pages in (
        (pairs, x, caches[0], caches[2], actual[0], actual[2]),
        (gates, g, caches[1], caches[3], actual[1], actual[3]),
    ):
        expected = torch.zeros(n, 2, width)
        expected[:3, 1] = fresh[:3]
        expected[0, 0] = state[0, 0]
        expected[1, 0] = pages[1, 0]
        expected[2, 0] = pages[-1, 0]
        _exact(out, expected)
        state[:3, 0] = fresh[:3]
        pages[1, 0] = fresh[0]
        _exact(got_state, state)
        _exact(got_pages, pages)
    _exact(mask, valid[:, None].expand(n, 2).contiguous())


@pytest.mark.parametrize("integer", [torch.int32, torch.int64])
def test_index_complete_pending_idle_and_negative_slot(integer):
    torch.manual_seed(937)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    pos = torch.tensor([3, 256, 2, -1], dtype=integer)
    req = torch.tensor([1, 0, 3, 2], dtype=integer)
    valid = torch.tensor([True, True, True, False])
    slots = torch.tensor([511, 768, -5, -8], dtype=integer)
    keys = torch.randn(5, 3, 128, dtype=torch.bfloat16)
    positions = torch.zeros(5, dtype=integer)
    tails = torch.randn(5, 3, 128, dtype=torch.bfloat16)
    state = [t.cuda() for t in (keys, positions, tails)]
    from lightop.kvcache import append_paged_index_history

    out, compact, complete, starts = append_paged_index_history(
        *(t.cuda() for t in (x, pos, req, valid, slots)), *state, 4, 256
    )
    blocks = torch.zeros(4, 4, 128, dtype=torch.bfloat16)
    for row, (position, request, slot, live) in enumerate(zip(pos.tolist(), req.tolist(), slots.tolist(), valid.tolist())):
        blocks[row, :3] = keys[request if live else 4]
        phase = position % 4
        blocks[row, phase] = x[row]
        if live:
            keys[request] = 0 if phase == 3 else blocks[row, :3]
            positions[request] = position + 1
            if slot >= 0:
                tails[slot // 256] = keys[request]
    for seen, want in zip((out, compact, complete, starts, *state),
                          (blocks, slots >> 2, valid & ((pos & 3) == 3), (pos & ~3).clamp_min(0), keys, positions, tails)):
        _exact(seen, want)


def is_gfx936():
    return torch.cuda.is_available() and getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).split(":")[0] == "gfx936"


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_engram_owned_strided_rows(dtype):
    ids = torch.tensor([[29, 30, 31, 63], [31, -1, 30, 63]], dtype=dtype, device="cuda")[:, :3]
    scales = torch.tensor([[127, 128] * 4, [126, 127] * 4], dtype=torch.uint8, device="cuda")
    weights = torch.tensor([[0x38] * 256, [0xB8] * 256], dtype=torch.uint8, device="cuda")
    out = engram_gather_owned_fp8(ids, weights.data_ptr(), scales.data_ptr(), 30, 32)
    first = torch.tensor([1.0, 2.0] * 4, device="cuda").repeat_interleave(32)
    second = torch.tensor([-0.5, -1.0] * 4, device="cuda").repeat_interleave(32)
    zero = torch.zeros_like(first)
    expected = torch.stack([zero, first, second, second, zero, first]).reshape_as(out).bfloat16()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
@pytest.mark.parametrize("prefix", [0, 32768])
def test_interleaved_swa_window(prefix):
    pos = prefix + 8 * torch.arange(16, device="cuda") + 3
    floor = (pos - 73).clamp_min(0)
    valid = pos % 7 != 0
    table = torch.zeros((2, 65536), device="cuda", dtype=torch.int32)
    result = build_interleaved_prefill_indices(
        pos.new_empty((len(pos), 0)), pos, torch.ones_like(pos),
        torch.full_like(pos, prefix), valid, floor, table, 0, 70000, 72000, 3, 8,
    )
    logical = pos[:, None] + torch.arange(-127, 1, device="cuda")
    src = torch.where(logical >= prefix, 72000 + logical - prefix, 70256 + logical % 256)
    expected = torch.where(valid[:, None] & (logical >= floor[:, None]), src, -1).int()
    assert result.dtype == torch.int32 and torch.equal(result, expected)


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
@pytest.mark.parametrize("tokens", [512, 4096])
def test_inverse_rope_new_output(tokens):
    generator = torch.Generator(device="cuda").manual_seed(707)
    x = torch.randn((tokens, 64, 512), generator=generator, device="cuda", dtype=torch.bfloat16)
    original = x.clone()
    freqs = torch.full((tokens, 32), 1j, device="cuda", dtype=torch.complex64)
    positions = torch.arange(tokens - 1, -1, -1, device="cuda")
    out = inverse_rope_copy_bf16_64(x, freqs, positions)
    assert out.data_ptr() != x.data_ptr() and torch.equal(x, original)
    assert torch.equal(out[..., :448], x[..., :448])
    assert torch.equal(out[..., 448::2], x[..., 449::2])
    assert torch.equal(out[..., 449::2], -x[..., 448::2])


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
def test_fused_gate():
    generator = torch.Generator(device="cuda").manual_seed(819)
    def sample(shape):
        return torch.randn(shape, device="cuda", generator=generator, dtype=torch.bfloat16)
    x = sample((32, 4, 4096))
    kv = sample((32, 20480))
    qw, kw, gw = [sample((4, 4096)) for _ in range(3)]
    k = kv[:, :16384].reshape_as(x).float()
    v = kv[:, 16384:].float()[:, None, :]
    def norm(value):
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-20)
    dot = (norm(x.float()) * qw * (norm(k) * kw)).sum(-1, keepdim=True) * 0.015625
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    value = v * gate
    expected = (x.float() + value + torch.nn.functional.silu(norm(value) * gw)).bfloat16()
    assert torch.equal(engram_gated_residual(x, kv, qw, kw, gw).view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
def test_inverse_rope_rejects_invalid_layout():
    x = torch.zeros((1, 4, 512), device="cuda", dtype=torch.bfloat16)
    frequencies = torch.ones((8, 32), device="cuda", dtype=torch.complex64)
    with pytest.raises(RuntimeError, match="expected aligned contiguous BF16"):
        inverse_rope_copy_bf16_64(x, frequencies, torch.zeros(1, device="cuda", dtype=torch.int32))


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_owned_columns_exchange(dtype):
    from lightop.engram import engram_check_columns, engram_unpack_columns
    n = 4
    owner = torch.arange(24, device="cuda") // 3
    ids = (owner * 10).repeat(n, 1).to(dtype)
    raw = torch.arange(8 * n * 5, device="cuda").bfloat16().reshape(8, n, 5, 1)
    buf = raw.expand(8, n, 5, 256).contiguous().reshape(n * 8, 5, 256)
    buf[..., 0] = -0.0
    assert not engram_check_columns(ids, 80).any()
    actual = engram_unpack_columns(ids, buf, 80)
    cols = torch.arange(24, device="cuda") - (owner * 3 - 1).clamp(0, 19)
    expected = buf.view(8, n, 5, 256)[owner, torch.arange(n, device="cuda")[:, None], cols]
    expected[..., 0] = 0.0
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    ids[0, 0] = 80
    assert engram_check_columns(ids, 80).any()


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
@pytest.mark.parametrize("negative", [True, False])
def test_inverse_rope_zero_bits(negative):
    zero = -0.0 if negative else 0.0
    x = torch.full((8, 64, 512), zero, device="cuda", dtype=torch.bfloat16)
    phases = torch.tensor([1+1j, 1-1j, -1+1j, -1-1j], device="cuda").repeat(8, 8)
    out = inverse_rope_copy_bf16_64(x, phases, torch.arange(8, device="cuda"))
    assert torch.equal(out[..., :448].view(torch.int16), x[..., :448].view(torch.int16))
    f = torch.view_as_real(phases)
    even_negative = ((f[..., 0] < 0) != negative) & ((f[..., 1] < 0) != negative)
    sign_bits = torch.where(even_negative, -32768, 0).to(torch.int16)
    assert torch.equal(out[..., 448::2].view(torch.int16), sign_bits[:, None, :].expand(-1, 64, -1))
    assert torch.count_nonzero(out[..., 449::2].view(torch.int16)) == 0


@pytest.mark.skipif(not is_gfx936(), reason='requires gfx936')
@pytest.mark.parametrize("rows", [0, 7, 8192])
def test_index_max4_norm(rows):
    from lightop.norm import index_max4_norm

    torch.manual_seed(7631)
    x = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, device=x.device, dtype=x.dtype)
    eps = 1e-6

    def expected():
        pooled = x.max(dim=1).values.float()
        inv_rms = (pooled.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
        return (pooled * inv_rms * weight.float()).bfloat16()

    result = index_max4_norm(x, weight, eps)
    assert result.shape == (rows, 128)
    assert result.dtype == torch.bfloat16
    if rows == 0:
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = index_max4_norm(x, weight, eps)
    for _ in range(3):
        x.normal_()
        x[:, 1, 8] = x[:, 0, 8]
        x[::13, :, 4] = 0
        x[::13, 0, 4] = -0.0
        x[::19, 2, 6] = float("nan")
        graph.replay()
        assert torch.equal(result.view(torch.int16), expected().view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available() or 'gfx936' not in torch.cuda.get_device_properties(0).gcnArchName, reason='requires gfx936')
@pytest.mark.parametrize("rank", [0, 7])
def test_interleaved_addresses_and_shared_selection(rank):
    rows, columns = 80, 256
    positions = torch.arange(rows, device="cuda") * 8 + rank
    prefix = torch.full_like(positions, 192)
    floor = torch.full_like(positions, 60)
    req = torch.arange(rows, device="cuda") % 2
    valid = (req == 0) | (positions < 400)
    picks = (torch.arange(256, device="cuda").repeat(rows, 1) % 68) - 2
    table = torch.arange(2 * columns, device="cuda", dtype=torch.int32).reshape(2, columns)
    table[:, 5::11] = -1
    main, swa, scratch = 1024, 4096, 8192
    args = (picks, positions, req, prefix, valid, floor, table)
    result = build_interleaved_prefill_indices(*args, main, swa, scratch, rank, 8)
    pos = positions[:, None] + torch.arange(-127, 1, device="cuda")
    addresses = torch.where(pos >= prefix[:, None], scratch + pos, swa + req[:, None] * 256 + pos % 256)
    expected_swa = torch.where(valid[:, None] & (pos >= floor[:, None]), addresses, -1)
    logical = (picks[:, :, None] * 4 + torch.arange(4, device="cuda")).flatten(1)
    slots = table[req[:, None], logical.clamp(0, columns - 1)]
    expected_main = torch.where(valid[:, None] & (logical >= 0) & (logical < columns) & (slots >= 0), slots + main, -1)
    assert torch.equal(result, torch.cat((expected_swa, expected_main), 1).int())
    shared = build_interleaved_prefill_indices(*args, main, swa + 256, scratch, rank, 8, saved=result)
    fresh = build_interleaved_prefill_indices(*args, main, swa + 256, scratch, rank, 8)
    assert torch.equal(shared, fresh)

@pytest.mark.parametrize("width", [127, 512, 513])
def test_native_adjacent_row_pooling(width):
    from lightop.norm import dsv41_pool_adjacent_rows

    values = torch.arange(10 * width, device="cuda").reshape(5, 2, width).float() / 256
    gates = values.flip(0) / 4
    prior_v = torch.full((width,), -0.25, device="cuda")
    prior_g = torch.full_like(prior_v, 0.5)
    positions = torch.tensor([64, 65, 0, 50, 0], device="cuda")
    valid = torch.tensor([True, True, False, False, True], device="cuda")
    actual = dsv41_pool_adjacent_rows(values.flatten(1), gates.flatten(1),
                                      prior_v, prior_g, positions, valid)
    prev = torch.cat((prior_v[None], values[:-1, 0]))
    prev_gates = torch.cat((prior_g[None], gates[:-1, 0]))
    live = torch.stack((positions > 0, valid), dim=1)
    scores = torch.stack((prev_gates, gates[:, 1]), dim=1).masked_fill(~live[..., None], -torch.inf)
    probs = torch.softmax(scores, dim=1).masked_fill(~live[..., None], 0)
    expected = (torch.stack((prev, values[:, 1]), dim=1) * probs).sum(1).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0)


@pytest.mark.parametrize("page_size,pages", [(16, 3), (64, 257), (256, 128), (512, 4)])
def test_native_page_write_compaction(page_size, pages):
    from lightop.kvcache import compact_page_writes

    rows, base = page_size * pages, 256
    pos = torch.arange(base, base + rows, device="cuda")
    slots = (torch.arange(rows, device="cuda", dtype=torch.int32) + 2 * page_size).flip(0)
    req = torch.full_like(pos, 2)
    prefix = torch.full_like(pos, base)
    valid = torch.ones_like(pos, dtype=torch.bool)
    writes = valid.clone()
    writes[page_size - 1::2 * page_size] = False
    last = torch.tensor(rows - 1, device="cuda")
    ordinals, physical, summary = compact_page_writes(
        pos, slots, req, prefix, valid, last, writes, base, 3, 0, page_size,
    )
    selected = torch.arange(pages, device="cuda")[1::2]
    assert summary.tolist() == [1, len(selected), int(pages % 2 == 0)]
    assert torch.equal(ordinals[:len(selected)], selected)
    expected = (slots[page_size - 1::page_size] // page_size)[1::2]
    assert torch.equal(physical[:len(selected)], expected.long())

    valid[0] = False
    _, _, summary = compact_page_writes(
        pos, slots, req, prefix, valid, last, None, base, 3, 0, page_size,
    )
    assert summary.tolist() == [0, pages, 1]
