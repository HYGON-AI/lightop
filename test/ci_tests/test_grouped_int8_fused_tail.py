"""Bit-exact suffix initialization for grouped INT8 paged MQA."""

import pytest
import torch
from lightop import gemmopt, op
from lightop.config_paged_mqa import select_grouped_int8_paged_mqa_schedule


@pytest.mark.parametrize("bs", [1, 3, 4, 7, 10])
@pytest.mark.parametrize("width", [1, 4, 5, 6, 7, 13])
@pytest.mark.parametrize("waves,tiles", [(2, 1), (2, 2), (4, 1), (4, 2)])
@pytest.mark.parametrize("case", ["mixed", "zero", "short", "full"])
def test_grouped_int8_fused_tail_is_bit_exact(bs, width, waves, tiles, case):
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    properties = torch.cuda.get_device_properties(0)
    if not properties.gcnArchName.startswith("gfx936") or properties.multi_processor_count != 80:
        pytest.skip("grouped gfx936/80CU specialization required")
    if not hasattr(op, "paged_mqa_logits_grouped_int8_fused_tail"):
        pytest.skip("LightOp fused-tail API is not installed")
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(27183 + bs * 101 + width)
    rows = bs * width
    context = 100003
    pages = 128
    queries = torch.randint(-127, 128, (rows, 1, 32, 128), device=device, dtype=torch.int8, generator=generator)
    cache = torch.randint(-127, 128, (pages, 16, 1, 132), device=device, dtype=torch.int8, generator=generator)
    scales = torch.rand((pages, 16), device=device, generator=generator) * 0.02 + 0.001
    cache.view(pages, -1)[:, 2048:].copy_(scales.view(torch.int8))
    weights = torch.randn((rows, 32), device=device, generator=generator)
    table = torch.randint(0, pages, (bs, (context + 15) // 16), dtype=torch.int32, device=device, generator=generator).repeat_interleave(width, 0)
    table[1::3, 1::97] = -1
    chunk = waves * 16 * tiles
    edge = torch.tensor([0, 1, 15, 16, 17, chunk - 1, chunk, chunk + 1, context - 1, context, context + 9, -3], device=device, dtype=torch.int32)
    if case == "mixed":
        lengths = edge.repeat((rows + edge.numel() - 1) // edge.numel())[:rows].contiguous()
    elif case == "zero":
        lengths = torch.zeros(rows, device=device, dtype=torch.int32)
    elif case == "short":
        lengths = torch.arange(rows, device=device, dtype=torch.int32) % 31
    else:
        lengths = torch.full((rows,), context, device=device, dtype=torch.int32)
    args = (queries, cache, weights, lengths, table, context, 16, waves, tiles, width)
    reference = op.paged_mqa_logits_grouped_int8(*args)
    actual = op.paged_mqa_logits_grouped_int8_fused_tail(*args)
    torch.cuda.synchronize()
    assert torch.equal(reference.view(torch.int32), actual.view(torch.int32))
    stride = actual.stride(0)
    reference_storage = reference.as_strided((rows, stride), (stride, 1))
    actual_storage = actual.as_strided((rows, stride), (stride, 1))
    assert torch.equal(reference_storage.view(torch.int32), actual_storage.view(torch.int32))
    columns = torch.arange(stride, device=device)[None, :]
    invalid = columns >= lengths.clamp(0, context)[:, None]
    assert torch.all(torch.isneginf(actual_storage[invalid]))


@pytest.mark.parametrize("bs,width", [(1, 4), (2, 5), (7, 4), (7, 6), (10, 4), (10, 7), (10, 13)])
@torch.no_grad()
def test_grouped_fused_tail_graph_updates_lengths(bs, width):
    if not torch.cuda.is_available() or not hasattr(op, "paged_mqa_logits_grouped_int8_fused_tail"):
        pytest.skip("fused-tail GPU API required")
    props = torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith("gfx936") or props.multi_processor_count != 80:
        pytest.skip("grouped gfx936/80CU required")
    rows, context = bs * width, 257
    q = torch.ones((rows, 1, 32, 128), device="cuda", dtype=torch.int8)
    kv = torch.ones((32, 16, 1, 132), device="cuda", dtype=torch.int8)
    kv.view(32, -1)[:, 2048:].copy_(torch.ones((32, 16), device="cuda").view(torch.int8))
    weights = torch.ones((rows, 32), device="cuda")
    lengths = torch.full((rows,), context, device="cuda", dtype=torch.int32)
    table = torch.arange((context + 15) // 16, device="cuda", dtype=torch.int32).repeat(rows, 1)
    args = (q, kv, weights, lengths, table, context, 16, 4, 1, width)
    for _ in range(3):
        op.paged_mqa_logits_grouped_int8_fused_tail(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = op.paged_mqa_logits_grouped_int8_fused_tail(*args)
    for changed in [torch.arange(rows, device="cuda", dtype=torch.int32) % 17,
                    torch.full_like(lengths, context), torch.zeros_like(lengths)]:
        lengths.copy_(changed)
        graph.replay()
        reference = op.paged_mqa_logits_grouped_int8(*args)
        torch.cuda.synchronize()
        stride = actual.stride(0)
        assert torch.equal(actual.as_strided((rows, stride), (stride, 1)).view(torch.int32),
                           reference.as_strided((rows, stride), (stride, 1)).view(torch.int32))


@pytest.mark.parametrize("bs,width", [(1, 4), (2, 5), (7, 4), (10, 4), (10, 6), (3, 7), (2, 13)])
@pytest.mark.parametrize("case", ["mixed", "zero", "short", "full"])
@torch.no_grad()
def test_grouped_fused_tail_python_wrapper_is_bit_exact(bs, width, case, monkeypatch):
    """Exercise the same Python entry point called by SGLang."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    props = torch.cuda.get_device_properties(0)
    if (props.gcnArchName.split(":")[0] != "gfx936"
            or props.multi_processor_count != 80):
        pytest.skip("grouped gfx936/80CU specialization required")
    if (getattr(op, "PAGED_MQA_GROUPED_INT8_VERSION", 0) < 3
            or not hasattr(op, "paged_mqa_logits_grouped_int8_fused_tail")):
        pytest.skip("LightOp fused-tail API is not installed")

    rows, context, pages = bs * width, 65549, 32
    generator = torch.Generator(device="cuda:0").manual_seed(91473 + rows)
    q = torch.randint(-31, 32, (rows, 1, 32, 128), device="cuda",
                      dtype=torch.int8, generator=generator)
    kv = torch.randint(-31, 32, (pages, 16, 1, 132), device="cuda",
                       dtype=torch.int8, generator=generator)
    scales = torch.rand((pages, 16), device="cuda", generator=generator) * .01 + .001
    kv.view(pages, -1)[:, 2048:].copy_(scales.view(torch.int8))
    weights = torch.randn((rows, 32), device="cuda", generator=generator) * .01
    table = torch.randint(0, pages, (bs, (context + 15) // 16),
                          device="cuda", dtype=torch.int32,
                          generator=generator).repeat_interleave(width, 0)
    table[1::3, 1::97] = -1
    if case == "mixed":
        edges = torch.tensor([0, 1, 15, 16, 17, 63, 64, 65, context - 1,
                              context, context + 9, -3],
                             device="cuda", dtype=torch.int32)
        lengths = edges.repeat((rows + edges.numel() - 1) // edges.numel())[:rows]
    elif case == "zero":
        lengths = torch.zeros(rows, device="cuda", dtype=torch.int32)
    elif case == "short":
        lengths = torch.arange(rows, device="cuda", dtype=torch.int32) % 31
    else:
        lengths = torch.full((rows,), context, device="cuda", dtype=torch.int32)
    args = (q, kv, weights, lengths, table, context)
    schedule = select_grouped_int8_paged_mqa_schedule(width, bs)
    launch = (schedule.persistent_ctas, schedule.waves, schedule.tiles, width)
    expected = op.paged_mqa_logits_grouped_int8(*args, *launch)
    direct = op.paged_mqa_logits_grouped_int8_fused_tail(*args, *launch)
    native_call = Mock(wraps=op.paged_mqa_logits_grouped_int8_fused_tail)
    monkeypatch.setattr(gemmopt, "op", SimpleNamespace(
        PAGED_MQA_GROUPED_INT8_VERSION=op.PAGED_MQA_GROUPED_INT8_VERSION,
        paged_mqa_logits_grouped_int8_fused_tail=native_call,
        paged_mqa_logits_grouped_int8=op.paged_mqa_logits_grouped_int8,
    ))
    gemmopt._get_grouped_int8_paged_mqa_kernel.cache_clear()
    try:
        actual = gemmopt.paged_mqa_logits_grouped_int8_fused_tail(
            *args, rows_per_request=width)
        native_call.assert_called_once_with(*args, *launch)
        torch.cuda.synchronize()
        stride = expected.stride(0)
        expected_bits = expected.as_strided((rows, stride), (stride, 1)).view(torch.int32)
        for output in (direct, actual):
            assert output.shape == expected.shape
            assert output.stride() == expected.stride()
            storage = output.as_strided((rows, stride), (stride, 1))
            assert torch.equal(storage.view(torch.int32), expected_bits)
            invalid = torch.arange(stride, device="cuda")[None] >= lengths.clamp(0, context)[:, None]
            assert torch.all(torch.isneginf(storage[invalid]))
    finally:
        gemmopt._get_grouped_int8_paged_mqa_kernel.cache_clear()
