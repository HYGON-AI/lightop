# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Independent oracles for the opt-in gfx938 FP8 H32/D128 MQA paths."""

import pytest
import torch


@pytest.fixture(scope="module")
def device():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires gfx938 on ROCm")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":", 1)[0] != "gfx938":
        pytest.skip(f"requires gfx938, got {props.gcnArchName}")
    return device


@pytest.fixture(scope="module")
def mqa_ops(device):
    from lightop.attention import mqa_logits, paged_mqa_logits

    return mqa_logits, paged_mqa_logits


def _fp8(shape, generator, device):
    return torch.randn(shape, generator=generator, device=device).to(torch.float8_e4m3fn)


@pytest.mark.parametrize("rows,columns", [(0, 35), (17, 0), (17, 71), (129, 257)])
def test_ragged_mqa_rounds_each_head_before_applying_scale(device, mqa_ops, rows, columns):
    mqa_logits, _ = mqa_ops
    rng = torch.Generator(device).manual_seed(53)
    q = _fp8((rows, 32, 128), rng, device)
    k = _fp8((columns, 128), rng, device)
    scales = 0.001 + 0.02 * torch.rand(columns, generator=rng, device=device)
    weights = torch.randn((rows, 32), generator=rng, device=device)
    starts = torch.arange(rows, device=device, dtype=torch.int32) % 17
    ends = torch.full_like(starts, columns) - (2 * starts)
    if rows:
        ends[0] = starts[0]

    got = mqa_logits(q, k, weights, starts, ends, scales, round_scores_bf16=True)
    dots = torch.einsum("qhd,kd->qhk", q.float(), k.float())
    rounded = dots.bfloat16().float() * scales
    expected = (rounded.relu() * weights[..., None]).sum(1)
    offsets = torch.arange(columns, device=device)
    live = (offsets >= starts[:, None]) & (offsets < ends[:, None])
    expected.masked_fill_(~live, float("-inf"))
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
    if rows and columns:
        continuous = ((dots * scales).relu() * weights[..., None]).sum(1)
        assert (continuous[live] - expected[live]).abs().max() > 1e-3


def test_ragged_mqa_preserves_nan_in_valid_scores(device, mqa_ops):
    mqa_logits, _ = mqa_ops
    q = torch.ones((2, 32, 128), device=device)
    q[0, 0, 0] = float("nan")
    q = q.to(torch.float8_e4m3fn)
    k = torch.ones((2, 128), device=device).to(torch.float8_e4m3fn)
    weights = torch.ones((2, 32), device=device)
    scales = torch.ones(2, device=device)
    starts = torch.zeros(2, device=device, dtype=torch.int32)
    ends = torch.tensor([1, 2], device=device, dtype=torch.int32)

    actual = mqa_logits(q, k, weights, starts, ends, scales, round_scores_bf16=True)
    expected = torch.tensor([[float("nan"), float("-inf")], [4096, 4096]], device=device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def _pack_ps16(values, scales):
    pages, page, dim = values.shape
    payload = (
        values.view(torch.uint8).reshape(pages, page // 16, 16, dim // 16, 16)
        .transpose(2, 3).reshape(pages, -1)
    )
    storage = torch.empty(
        (pages, page * (dim + 4) + 64), device=values.device, dtype=torch.uint8
    )
    storage[:, : page * dim].copy_(payload)
    storage[:, page * dim:page * (dim + 4)].copy_(scales.view(torch.uint8))
    return storage[:, :page * (dim + 4)].view(pages, page, 1, dim + 4)


@pytest.mark.parametrize("page,next_n,per_row", [(16, 2, False), (64, 1, False), (128, 4, True)])
def test_ps16_graph_replay_reads_live_metadata(device, mqa_ops, page, next_n, per_row):
    _, paged_mqa_logits = mqa_ops
    rng = torch.Generator(device).manual_seed(page)
    values = _fp8((2, page, 128), rng, device)
    gain = torch.rand((2, page), generator=rng, device=device)
    cache = _pack_ps16(values, gain)
    q = _fp8((1, next_n, 32, 128), rng, device)
    weights = torch.randn((next_n, 32), generator=rng, device=device)
    columns = 2 * page - 3
    lens_shape = (1, next_n) if per_row else (1,)
    lengths = torch.zeros(lens_shape, dtype=torch.int32, device=device)
    table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    offsets = torch.arange(columns, device=device)
    causal_shift = torch.arange(next_n - 1, -1, -1, device=device)

    def run():
        return paged_mqa_logits(q, cache, weights, lengths, table, None, columns, cache_layout="ps16")

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()

    for limit, mapping in [(columns, (1, 0)), (page + 2, (0, -1)), (0, (2, 1))]:
        if per_row:
            lengths.copy_(limit - causal_shift)
        else:
            lengths.fill_(limit)
        table.copy_(torch.tensor([mapping], dtype=torch.int32))
        graph.replay()

        mapped = table[0, offsets // page].long()
        legal_page = (0 <= mapped) & (mapped < 2)
        safe_page = mapped.clamp(0, 1)
        logical_keys = values.view(torch.uint8)[safe_page, offsets % page].view(values.dtype)
        dots = torch.einsum("kD,nhD->nkh", logical_keys.float(), q[0].float()).relu()
        expected = (dots * weights[:, None, :]).sum(-1) * gain[safe_page, offsets % page]
        expected.masked_fill_(~legal_page | (offsets >= (limit - causal_shift)[:, None]), float("-inf"))
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_ps16_rejects_overlapping_pages(device, mqa_ops):
    _, paged_mqa_logits = mqa_ops
    q = torch.empty((1, 1, 32, 128), device=device, dtype=torch.float8_e4m3fn)
    shape = (2, 16, 1, 132)
    cache = torch.empty(shape, device=device, dtype=torch.uint8).as_strided(shape, (4, 132, 132, 1))
    weights = torch.ones((1, 32), device=device)
    lengths = torch.ones((1,), dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="nonoverlapping aligned pages"):
        paged_mqa_logits(q, cache, weights, lengths, table, None, 8, cache_layout="ps16")
