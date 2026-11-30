# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Request-local INT8 logits reuse and packed no-RoPE KV dedup contracts."""

import pytest
import torch

from lightop import gemmopt, op


@pytest.fixture(autouse=True)
def require_gfx936():
    if not torch.cuda.is_available():
        pytest.skip("requires a ROCm device")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (getattr(props, "gcnArchName", "").split(":")[0] != "gfx936"
            or props.multi_processor_count != 80):
        pytest.skip("grouped INT8 launch is qualified for gfx936/80CU")
    assert getattr(op, "PAGED_MQA_GROUPED_INT8_VERSION", 0) >= 3
    assert getattr(op, "DECODE_GATHER_NO_ROPE_DEDUP_VERSION", 0) >= 1
    torch.manual_seed(20261130)


def make_int8_cache(maxlen, extra_pages=16):
    pages = (maxlen + 15) // 16
    values = torch.randint(
        -100, 101, (pages + extra_pages, 16, 1, 128),
        device="cuda", dtype=torch.int8)
    scales = torch.rand((pages + extra_pages, 16), device="cuda") * .01 + .001
    packed = torch.empty((pages + extra_pages, 16 * 132), device="cuda", dtype=torch.int8)
    packed[:, :2048] = values.reshape(pages + extra_pages, 2048)
    packed[:, 2048:] = scales.contiguous().view(torch.int8)
    return values, scales, packed.view(pages + extra_pages, 16, 1, 132), pages


@pytest.mark.parametrize("width,requests,graph", [
    (2, 2, False), (3, 2, False), (4, 2, False), (5, 2, True),
    (5, 10, False), (6, 2, False), (7, 2, False), (11, 2, False),
])
@torch.no_grad()
def test_grouped_int8_logits(width, requests, graph):
    maxlen, rows = 65549, width * requests
    values, scales, packed, pages = make_int8_cache(maxlen)
    queries = torch.randint(-100, 101, (rows, 1, 32, 128), device="cuda", dtype=torch.int8)
    weights = torch.rand((rows, 32), device="cuda") * .01
    lengths = torch.tensor(
        [maxlen - (width - 1 - r % width) if r else 0 for r in range(rows)],
        device="cuda", dtype=torch.int32)
    tables = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(rows, 1)
    # Exercise a query-specific page and a zero-length first row in one group.
    tables[1, 11] = pages + 1

    def call():
        return gemmopt.paged_mqa_logits_grouped_int8(
            queries, packed, weights, lengths, tables, maxlen,
            rows_per_request=width)

    actual = call()
    torch.cuda.synchronize()
    if graph:
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            actual = call()
        # Replay with a changed causal tail, rather than checking capture alone.
        lengths[1:].sub_(3)
        captured.replay()
        torch.cuda.synchronize()

    valid = torch.arange(maxlen, device="cuda")[None, :] < lengths[:, None]
    assert torch.equal(torch.isneginf(actual), ~valid)
    assert torch.isfinite(actual[valid]).all()
    for row in range(rows):
        length = int(lengths[row].item())
        if not length:
            continue
        selected = values[tables[row].long()].reshape(-1, 128)[:length].float()
        sf = scales[tables[row].long()].reshape(-1)[:length]
        reference = torch.relu(queries[row, 0].float() @ selected.T)
        reference = (reference * weights[row, :, None]).sum(0) * sf
        error = (actual[row, :length] - reference).abs().max()
        # Same normalized maximum-error criterion as native INT8 paged MQA.
        assert (error / reference.abs().max().clamp_min(1e-12)).item() < 2e-5


@pytest.mark.parametrize("width,graph", [(4, False), (5, True), (6, False), (7, False)])
@pytest.mark.parametrize("length_kind", ["row", "request"])
@torch.no_grad()
def test_no_rope_kv_dedup(width, graph, length_kind):
    requests, topk, physical = 2, 513, 4096
    rows = requests * width
    cache = torch.empty((physical, 528), device="cuda", dtype=torch.uint8)
    raw = torch.randint(0, 126, (physical, 512), device="cuda", dtype=torch.uint8)
    raw.bitwise_xor_(torch.randint(0, 2, raw.shape, device="cuda", dtype=torch.uint8) << 7)
    cache[:, :512] = raw
    cache[:, 512:] = (torch.rand((physical, 4), device="cuda") + .125).contiguous().view(torch.uint8)
    ids = torch.randint(0, physical, (requests, topk), device="cuda", dtype=torch.int32)
    ids = ids.repeat_interleave(width, 0)
    ids[:, 31::137] = -1
    ids[:, 71::199] = physical + 3
    ids[-1] = -1
    if length_kind == "row":
        lengths = topk - torch.arange(rows, device="cuda", dtype=torch.int32) % 7
    else:
        lengths = torch.full((requests,), 100000, device="cuda", dtype=torch.int32)
    baseline = torch.empty((rows, topk, 512), device="cuda", dtype=torch.bfloat16)
    actual = torch.empty_like(baseline)
    c0, c1 = torch.empty_like(ids), torch.empty_like(ids)

    def call():
        op.decode_gather_and_up_convert_with_indices(
            cache, ids, actual, lengths, c1, tokens_per_request=width)

    call()
    torch.cuda.synchronize()
    if graph:
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            call()
        # The mapping must be rebuilt on replay when selections change.
        ids[:, 0] = (ids[:, 0] + 1) % physical
        captured.replay()
        torch.cuda.synchronize()
    op.decode_gather_and_up_convert_with_indices(cache, ids, baseline, lengths, c0)
    valid = (ids >= 0) & (ids < physical)
    if length_kind == "row":
        valid &= torch.arange(topk, device="cuda")[None, :] < lengths[:, None]
    assert torch.equal(c1 >= 0, valid)
    expected = baseline.reshape(-1, 512)[c0[valid].long()].view(torch.int16)
    recovered = actual.reshape(-1, 512)[c1[valid].long()].view(torch.int16)
    assert torch.equal(expected, recovered)


@pytest.mark.parametrize("heads,maxlen", [(32, 1024), (16, 65549)])
@torch.no_grad()
def test_grouped_native_fallback(heads, maxlen):
    rows = 4
    _, _, packed, pages = make_int8_cache(maxlen)
    queries = torch.randint(-7, 8, (rows, 1, heads, 128), device="cuda", dtype=torch.int8)
    weights = torch.ones((rows, heads), device="cuda") * .1
    lengths = torch.full((rows,), maxlen - 3, device="cuda", dtype=torch.int32)
    tables = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(rows, 1)
    expected = gemmopt.paged_mqa_logits(
        queries, packed, weights, lengths, tables, None, maxlen, clean_logits=True)
    actual = gemmopt.paged_mqa_logits_grouped_int8(
        queries, packed, weights, lengths, tables, maxlen, rows_per_request=2)
    assert torch.equal(expected, actual)