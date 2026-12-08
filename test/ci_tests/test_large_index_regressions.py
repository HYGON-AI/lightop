# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Large-index correctness regressions for the original public entry points.

Metadata cases are lightweight and run by default. The original multi-GiB
MoE, MQA and quantization shapes require LIGHTOP_RUN_LARGE_INDEX_TESTS=1:

    HIP_VISIBLE_DEVICES=0 LIGHTOP_RUN_LARGE_INDEX_TESTS=1 python -m pytest -q \
        test/ci_tests/test_large_index_regressions.py

References process only selected rows/columns with independent Torch arithmetic;
they neither allocate full FP32 references nor call the kernels under test.
"""

import os
from bisect import bisect_right
from contextlib import contextmanager
from itertools import accumulate

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires a HIP device",
)
large_memory = pytest.mark.skipif(
    os.environ.get("LIGHTOP_RUN_LARGE_INDEX_TESTS") != "1",
    reason="set LIGHTOP_RUN_LARGE_INDEX_TESTS=1 for the original multi-GiB shapes",
)
INT_MAX = 2**31 - 1


@contextmanager
def _capture_kernels():
    if os.environ.get("LIGHTOP_CAPTURE_REGRESSION_KERNELS") != "1":
        yield
        return
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        yield
        torch.cuda.synchronize()
    names = sorted({event.name for event in profile.events()
                    if "CUDA" in str(event.device_type)})
    print("DEVICE_KERNELS", names, flush=True)


def _metadata_values(rows, block_kv, pattern):
    split = 4 * block_kv
    values = {
        "zero": [0],
        "boundaries": [0, 1, split - 1, split, split + 1, INT_MAX, 0, INT_MAX],
        "large_total": [INT_MAX],
    }[pattern]
    return [values[index % len(values)] for index in range(rows)]


def _metadata_reference(values, block_kv, schedulers):
    split = 4 * block_kv
    # Python integers deliberately avoid a fixed-width prefix accumulator.
    prefix = list(accumulate((int(value) + split - 1) // split for value in values))
    total = prefix[-1] if prefix else 0
    quotient, remainder = divmod(total, schedulers)
    result = []
    for scheduler in range(schedulers + 1):
        boundary = scheduler * quotient + min(scheduler, remainder)
        row = bisect_right(prefix, boundary)
        previous = prefix[row - 1] if row else 0
        result.append([row, 0 if row == len(values) else boundary - previous])
    return torch.tensor(result, dtype=torch.int32)


def _metadata(lengths, block_kv):
    from lightop.gemmopt import get_paged_mqa_logits_metadata

    num_sms = torch.cuda.get_device_properties(lengths.device).multi_processor_count
    return get_paged_mqa_logits_metadata(lengths, block_kv, num_sms)


def _assert_metadata(actual, values, block_kv):
    assert actual.dtype == torch.int32 and actual.ndim == 2 and actual.shape[1] == 2
    schedulers = actual.shape[0] - 1
    assert schedulers > 0
    expected = _metadata_reference(values, block_kv, schedulers)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 1, 64, 1024, 1025, 2049, 8193, 53248])
@pytest.mark.parametrize("block_kv", [4, 64])
@pytest.mark.parametrize("pattern", ["zero", "boundaries", "large_total"])
def test_metadata_original_api_batch_and_prefix_boundaries(rows, block_kv, pattern):
    values = _metadata_values(rows, block_kv, pattern)
    if pattern == "large_total" and rows >= 1024:
        assert sum((value + 4 * block_kv - 1) // (4 * block_kv) for value in values) > 2**32
    lengths = torch.tensor(values, device="cuda", dtype=torch.int32)
    _assert_metadata(_metadata(lengths, block_kv), values, block_kv)


def test_metadata_reads_lengths_on_current_stream():
    rows, block_kv = 1025, 64
    lengths = torch.empty(rows, device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for value in (0, INT_MAX, 4 * block_kv + 1):
        values = [value] * rows
        with torch.cuda.stream(stream):
            lengths.fill_(value)
            actual = _metadata(lengths, block_kv)
        stream.synchronize()
        _assert_metadata(actual, values, block_kv)


@pytest.mark.parametrize("rows", [1024, 1025])
def test_metadata_graph_replay_reads_updated_lengths(rows):
    block_kv = 4
    lengths = torch.ones(rows, device="cuda", dtype=torch.int32)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            _metadata(lengths, block_kv)
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _metadata(lengths, block_kv)
    output_ptr = captured.data_ptr()
    for pattern in ("zero", "boundaries", "large_total", "zero"):
        values = _metadata_values(rows, block_kv, pattern)
        lengths.copy_(torch.tensor(values, device=lengths.device, dtype=torch.int32))
        graph.replay()
        assert captured.data_ptr() == output_ptr
        _assert_metadata(captured, values, block_kv)


@large_memory
def test_moe_original_shape_across_int32_input_offsets():
    from lightop import op

    rows, experts, topk = 7864352, 288, 8
    torch.manual_seed(0)
    logits = torch.randn((rows, experts), device="cuda", dtype=torch.float32)
    bias = torch.randn(experts, device="cuda", dtype=torch.float32)
    with _capture_kernels():
        weights, ids = op.moe_fused_gate(logits, bias, 1, 1, topk, 1, 2.0, True, False)
    torch.cuda.synchronize()
    assert weights.shape == ids.shape == (rows, topk)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    samples = [0, 1, rows // 2, 7456539, 7456540, 7456541, 7456542, rows - 2, rows - 1]
    selected = torch.tensor(samples, device=logits.device)
    probabilities = logits[selected].cpu().sigmoid()
    scores = probabilities + bias.cpu()
    routed_ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :7]
    routed_weights = probabilities.gather(1, routed_ids)
    routed_weights = routed_weights / routed_weights.sum(-1, keepdim=True) * 2.0
    expected_ids = torch.cat((routed_ids, torch.full((len(samples), 1), experts)), dim=1)
    expected_weights = torch.cat((routed_weights, torch.ones(len(samples), 1)), dim=1)
    actual_ids, actual_weights = ids[selected].cpu().long(), weights[selected].cpu()
    actual_order, expected_order = actual_ids.argsort(-1), expected_ids.argsort(-1)
    torch.testing.assert_close(actual_ids.gather(1, actual_order),
                               expected_ids.gather(1, expected_order), rtol=0, atol=0)
    torch.testing.assert_close(actual_weights.gather(1, actual_order),
                               expected_weights.gather(1, expected_order), rtol=2e-5, atol=2e-6)


def _mqa_samples(rows, columns):
    row_samples = {0, 1, rows // 2, rows - 1}
    column_samples = {0, 1, 63, 64, 127, 128, columns - 1}
    for offset in (2**31, 2**32):
        row, column = divmod(offset, columns)
        row_samples.update((row - 1, row, row + 1))
        column_samples.update((column - 1, column, column + 1))
    return (sorted(row for row in row_samples if 0 <= row < rows),
            sorted(column for column in column_samples if 0 <= column < columns))


@large_memory
@pytest.mark.parametrize("length", [70000, 81921, 80000])
def test_mqa_original_shapes_across_int32_and_uint32_output_offsets(length):
    from lightop import op

    heads, dim = 32, 128
    torch.manual_seed(0)
    q = torch.randint(-127, 127, (length, heads, dim), device="cuda", dtype=torch.int8)
    k = torch.randint(-127, 127, (length, dim), device="cuda", dtype=torch.int8)
    weights = torch.randn((length, heads), device="cuda", dtype=torch.float32)
    starts = torch.zeros(length, device="cuda", dtype=torch.int32)
    ends = torch.full((length,), length, device="cuda", dtype=torch.int32)
    scales = torch.ones(length, device="cuda", dtype=torch.float32)
    with _capture_kernels():
        actual = op.mqa_logits(q, k, weights, starts, ends, length, length, heads, dim,
                               KV_scale=scales)
    torch.cuda.synchronize()
    assert actual.shape == (length, length) and actual.dtype == torch.float32
    sample_rows, sample_columns = _mqa_samples(length, length)
    row_ids = torch.tensor(sample_rows, device=q.device)
    column_ids = torch.tensor(sample_columns, device=q.device)
    # Small CPU FP32 INT8 dot products are exact; weighting/head reduction may
    # round differently from the four-way split-K accumulation on the device.
    q_ref, k_ref = q[row_ids].cpu().float(), k[column_ids].cpu().float()
    dots = (q_ref.reshape(-1, dim) @ k_ref.T).reshape(len(sample_rows), heads, -1)
    expected = (dots.relu() * weights[row_ids].cpu()[:, :, None]).sum(1)
    sampled = actual[row_ids[:, None], column_ids[None, :]].cpu()
    assert torch.isfinite(sampled).all()
    torch.testing.assert_close(sampled, expected, rtol=2e-5, atol=0.25)


@large_memory
@pytest.mark.parametrize("rows,width", [(1572864, 4096), (786432, 4096),
                                            (500000, 4096), (699052, 3072),
                                            (349527, 6144), (174764, 12288)])
def test_quant_original_api_across_large_element_offsets(rows, width):
    from lightop.quant import per_token_quant_int8

    torch.manual_seed(0)
    x = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    with _capture_kernels():
        actual, scales = per_token_quant_int8(x)
    torch.cuda.synchronize()
    assert actual.shape == x.shape and actual.dtype == torch.int8
    assert scales.shape == (rows, 1) and scales.dtype == torch.float32
    samples = {0, 1, rows // 2, rows - 1}
    for boundary in (2**31, 2**32):
        first_row = (boundary + width - 1) // width
        samples.update((first_row - 1, first_row, first_row + 1))
    selected = torch.tensor(sorted(row for row in samples if 0 <= row < rows), device=x.device)
    values = x[selected].float()
    amax = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    quant_max = torch.full_like(amax, 127.0)
    expected_scales = torch.div(amax, quant_max)
    # Tensor.__rdiv__ computes reciprocal() * 127 and introduces another
    # FP32 rounding step. Use direct division to match the kernel's FP32
    # operation, while keeping an independent Torch reference and exact checks.
    inverse_scale = torch.div(quant_max, amax)
    expected = torch.round(values * inverse_scale).to(torch.int8)
    torch.testing.assert_close(actual[selected], expected, rtol=0, atol=0)
    assert torch.equal(scales[selected].view(torch.int32), expected_scales.view(torch.int32))
