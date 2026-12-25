# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import random

import pytest
import torch
from lightop.attention import mqa_logits, paged_mqa_logits


DECODE_MODES = [(False, False, False), (True, False, False), (False, True, False), (False, False, True)]
CSV_FIELDS = [
    "Mode", "Impl", "Dtype", "Chunk", "Q Shape", "KV Shape", "Weights Shape", "Context Lens Shape",
    "Page Table Shape", "Max Context Len", "Correctness", "Latency (us)", "TFLOPS",
    "Logical BW (GB/s)", "Raw Samples (us)",
]


def generate_cp_test_data(seq_len, seq_len_kv):
    assert seq_len_kv % seq_len == 0 and seq_len % 2 == 0
    chunk_size = seq_len // 2
    cp_size = seq_len_kv // seq_len
    # Select an arbitrary CP rank
    cp_id = cp_size // 3
    ks = torch.zeros(seq_len, dtype=torch.int, device='cuda')
    ke = torch.zeros(seq_len, dtype=torch.int,  device='cuda')
    for i in range(chunk_size):
        ke[i] = cp_id * chunk_size + i
        ke[i + chunk_size] = (cp_size * 2 - 1 - cp_id) * chunk_size + i
    return ks, ke

def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y

def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, num_heads, head_dim = x.shape
    assert num_heads == 1
    x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    x_fp8 = torch.empty((num_blocks, block_size * (head_dim + 4)), device=x.device, dtype=torch.uint8)
    x_fp8[ :, : block_size * head_dim] = x_scaled.view(num_blocks, block_size * head_dim).view(dtype=torch.uint8)
    x_fp8[ :, block_size * head_dim :] = sf.view(num_blocks, block_size).view(dtype=torch.uint8)
    return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)

def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim

def count_bytes(*tensors):
    total = 0
    for t in tensors:
        if isinstance(t, (tuple, list)):
            total += count_bytes(*t)
        elif t is not None:
            total += t.numel() * t.element_size()
    return total

def bench_kineto(func, warmups=5, reps=20):
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    for _ in range(warmups):
        func()

    torch.cuda.synchronize()

    total_time_ms = 0.0
    for _ in range(reps):
        start_event.record()
        func()
        end_event.record()
        torch.cuda.synchronize()
        total_time_ms += start_event.elapsed_time(end_event)

    avg_time_s = (total_time_ms / reps) / 1000.0
    return avg_time_s

def ref_paged_mqa_logits(q: torch.Tensor, kv_cache: torch.Tensor, weights: torch.Tensor,
                         context_lens: torch.Tensor, block_tables: torch.Tensor, max_model_len: int,
                         kv_scales: torch.Tensor = None):
    batch_size, next_n = q.size(0), q.size(1)
    block_size = kv_cache.size(1)
    logits = torch.full([batch_size * next_n, max_model_len], float('-inf'), device=q.device, dtype=torch.float32)
    context_lens = context_lens.tolist()
    for i in range(batch_size):
        context_len = context_lens[i]
        q_offsets = torch.arange(context_len - next_n, context_len, device='cuda')
        weight_slice = weights[i * next_n:(i + 1) * next_n, :].transpose(0, 1).contiguous()
        for block_rk in range(ceil_div(context_len, block_size)):
            block_idx = block_tables[i][block_rk]
            # qx, kx = q[i], kv_cache[block_idx]
            qx, kx = q[i].to(torch.float32), kv_cache[block_idx].to(torch.float32)
            k_offsets = torch.arange(block_rk * block_size, (block_rk + 1) * block_size, device='cuda')
            mask = (k_offsets[None, :] < context_len) & (k_offsets[None, :] <= q_offsets[:, None])
            s = torch.where(mask[None, :, :], (qx.transpose(0, 1) @ kx.transpose(0, 1).transpose(1, 2)).to(logits.dtype), float('-inf'))
            s = torch.relu(s) * weight_slice[..., None]
            s = s.sum(dim=0)
            if kv_scales is not None:
                s *= kv_scales[block_idx]
            logits[i * next_n:(i + 1) * next_n, block_rk * block_size: (block_rk + 1) * block_size] = torch.where(k_offsets[None, :] <= q_offsets[:, None], s, float('-inf'))
    return logits

@pytest.mark.parametrize("use_fp8,use_mixed,use_int8", DECODE_MODES, ids=["bf16", "fp8", "mixed", "int8"])
def test_paged_mqa_logits(use_fp8, use_mixed, use_int8, csv_writer=None):
    assert sum((use_fp8, use_mixed, use_int8)) <= 1

    if not torch.cuda.is_available():
        pytest.skip("A CUDA/ROCm device is required")
    random.seed(20260914)
    torch.manual_seed(20260914)
    device_props = torch.cuda.get_device_properties(0)
    device_name = (
        device_props.gcnArchName.split(':')[0] if hasattr(device_props, 'gcnArchName') else device_props.name
    )
    if use_fp8 and 'gfx938' not in device_name:
        pytest.skip(f'FP8 Paged MQA Logits requires gfx938, got {device_name}')

    max_model_len = 320 if use_int8 else 111 * 1000
    batch_next_cases = [(2, 1), (2, 2)] if use_int8 else [(1, 1), (64, 1), (64, 2), (128, 1)]
    avg_kv_values = (287,) if use_int8 else (4096, 72000)
    block_sizes = (4, 8, 16, 32, 64) if use_int8 else (64,)
    for batch_size, next_n in batch_next_cases:
        for heads, index_dim in [(8, 128), (16, 128), (32, 128), (64, 128)]:
            for avg_kv, blocksize in (
                (avg_kv, blocksize)
                for avg_kv in avg_kv_values
                for blocksize in block_sizes
            ):
                if use_int8:
                    context_lens = torch.tensor(
                        [min(max_model_len, blocksize * 3 + 3), 287], device='cuda', dtype=torch.int32
                    )
                    page_counts = [ceil_div(int(context_len), blocksize) for context_len in context_lens]
                    num_blocks = sum(page_counts) + 11
                else:
                    num_blocks = max_model_len * 3

                if use_int8:
                    q = torch.randint(
                        -127, 128, (batch_size, next_n, heads, index_dim), device='cuda', dtype=torch.int8
                    )
                    kv_cache = torch.randint(
                        -127, 128, (num_blocks, blocksize, 1, index_dim), device='cuda', dtype=torch.int8
                    )
                    kv_scales = torch.rand(
                        (num_blocks, blocksize), device='cuda', dtype=torch.float32
                    ) * 0.09 + 0.01
                else:
                    q = torch.randn(
                        (batch_size, next_n, heads, index_dim), device='cuda', dtype=torch.bfloat16
                    )
                    kv_cache = torch.randn(
                        (num_blocks, blocksize, 1, index_dim), device='cuda', dtype=torch.bfloat16
                    )
                    kv_scales = None
                weights = torch.randn((batch_size * next_n, heads), device='cuda', dtype=torch.float32)

                if not use_int8:
                    context_lens = torch.randint(
                        int(0.9 * avg_kv), int(1.1 * avg_kv), (batch_size,), device='cuda', dtype=torch.int32
                    )
                    page_counts = [ceil_div(int(context_len), blocksize) for context_len in context_lens]
                max_block_len = (
                    max(page_counts)
                    if use_int8
                    else (context_lens.max().item() + blocksize - 1) // blocksize * blocksize
                )
                block_tables = torch.zeros((batch_size, max_block_len), device='cuda', dtype=torch.int32)

                counter = 0
                block_idx_pool = list(range(num_blocks))
                random.shuffle(block_idx_pool)
                for i in range(batch_size):
                    for j in range(page_counts[i]):
                        block_tables[i][j] = block_idx_pool[counter]
                        counter += 1

                schedule_metadata = None
                torch.cuda.synchronize()

                if use_int8:
                    test_name = 'INT8'
                    q_input = q
                    kv_cache_input = pack_int8_fused_cache(kv_cache, kv_scales)
                elif use_fp8:
                    test_name = 'FP8'
                    q_input = q.to(torch.float8_e4m3fn)
                    kv_cache_input = kv_cache_cast_to_fp8(kv_cache)
                elif use_mixed:
                    test_name = 'BF16-Q/FP8-KV'
                    q_input = q
                    kv_cache_input = kv_cache_cast_to_fp8(kv_cache)
                else:
                    test_name = 'BF16'
                    q_input = q
                    kv_cache_input = kv_cache

                logits = paged_mqa_logits(
                    q_input, kv_cache_input, weights, context_lens, block_tables, schedule_metadata, max_model_len,
                    clean_logits=True
                )
                torch.cuda.synchronize()

                ref_logits = ref_paged_mqa_logits(
                    q, kv_cache, weights, context_lens, block_tables, max_model_len, kv_scales=kv_scales
                )
                positions = torch.arange(max_model_len, device='cuda').unsqueeze(0).expand(batch_size * next_n, -1)
                row_indices = torch.arange(batch_size * next_n, device='cuda') // next_n
                next_n_offset = torch.arange(batch_size * next_n, device='cuda') % next_n
                ref_neginf_mask = ~(
                    positions <= (context_lens[row_indices] - next_n + next_n_offset).unsqueeze(1)
                )
                neginf_mask = logits == float('-inf')
                assert torch.equal(neginf_mask, ref_neginf_mask)

                logits = logits.masked_fill(neginf_mask, 0)
                ref_logits = ref_logits.masked_fill(ref_neginf_mask, 0)
                if use_int8:
                    assert torch.isfinite(logits).all()
                    max_abs = (logits - ref_logits).abs().max()
                    max_ref = ref_logits.abs().max()
                    normalized_error = max_abs / max_ref.clamp_min(1.0)
                    assert normalized_error < 2e-5, f'{max_abs=}, {normalized_error=}, not pass'
                elif use_fp8 or use_mixed:
                    diff = calc_diff(logits, ref_logits)
                    tolerance = 1.1e-3 if batch_size == 1 else 1e-3
                    assert diff < tolerance, f'{diff=}, not pass'
                else:
                    assert torch.allclose(logits, ref_logits, rtol=1e-3, atol=1e-3)

                sum_lens = sum(context_lens.to(torch.int64))
                tflops = 2 * sum_lens * next_n * heads * index_dim / 1e12
                quantized_kv = use_fp8 or use_mixed or use_int8
                input_bytes = (
                    count_bytes(q_input, weights, context_lens)
                    + sum_lens * (index_dim * (1 if quantized_kv else 2) + (4 if quantized_kv else 0))
                    + (sum_lens / blocksize) * 4
                )
                output_bytes = batch_size * max_model_len * next_n * 4
                t = bench_kineto(
                    lambda: paged_mqa_logits(
                        q_input, kv_cache_input, weights, context_lens, block_tables, schedule_metadata, max_model_len,
                        clean_logits=False
                    )
                )
                print(f'decode {test_name} Q={tuple(q_input.shape)} KV={tuple(kv_cache_input.shape)} | '
                      f'PASS | {t * 1e6:.2f} us | {tflops / t:.2f} TFLOPS | '
                      f'{(input_bytes + output_bytes) / t / 1e9:.2f} GB/s')
                if csv_writer is not None:
                    csv_writer.writerow({
                        "Mode": "decode", "Impl": "paged", "Dtype": test_name,
                        "Q Shape": tuple(q_input.shape), "KV Shape": tuple(kv_cache_input.shape),
                        "Weights Shape": tuple(weights.shape), "Context Lens Shape": tuple(context_lens.shape),
                        "Page Table Shape": tuple(block_tables.shape), "Max Context Len": max_model_len,
                        "Correctness": "PASS", "Latency (us)": f"{t * 1e6:.2f}",
                        "TFLOPS": f"{tflops / t:.2f}",
                        "Logical BW (GB/s)": f"{(input_bytes + output_bytes) / t / 1e9:.2f}",
                    })


def test_paged_mqa_logits_fp8_query_nonzero_all_arch():
    """Regression: FP8-Q must not silently return all zeros on non-gfx938.

    Only gfx938 implements the native FP8 MMAC builtins used by the FP8-Q
    kernel; on gfx92a (and gfx936/gfx928) they compiled to no-ops and the
    kernel returned all-zero logits. The wrapper must fall back to the
    BF16-Q/FP8-KV path instead of passing FP8 Q straight to the native op.
    """
    if not torch.cuda.is_available():
        pytest.skip("A CUDA/ROCm device is required")
    torch.manual_seed(20261223)
    batch, heads, head_dim, block_size = 2, 32, 128, 64
    pages_per_row, context_len = 4, 256
    num_blocks = batch * pages_per_row
    max_context_len = context_len

    q = torch.randn((batch, 1, heads, head_dim), device='cuda', dtype=torch.bfloat16)
    kv = torch.randn((num_blocks, block_size, 1, head_dim), device='cuda', dtype=torch.bfloat16)
    weights = torch.randn((batch, heads), device='cuda', dtype=torch.float32)
    context_lens = torch.full((batch,), context_len, device='cuda', dtype=torch.int32)
    block_tables = torch.arange(num_blocks, device='cuda', dtype=torch.int32).view(batch, pages_per_row)

    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_fp8 = kv_cache_cast_to_fp8(kv)

    logits_fp8 = paged_mqa_logits(
        q_fp8, kv_fp8, weights, context_lens, block_tables, None, max_context_len, clean_logits=True
    )
    torch.cuda.synchronize()
    assert torch.isfinite(logits_fp8).all(), 'FP8-Q paged_mqa_logits returned non-finite logits'
    assert logits_fp8.abs().max().item() > 0.0, 'FP8-Q paged_mqa_logits returned all-zero logits'

    # Same numeric Query as BF16: wrapper converts FP8->BF16 on non-gfx938, so
    # the result must match the BF16-Q call (and gfx938's native path closely).
    logits_bf16 = paged_mqa_logits(
        q_fp8.to(torch.bfloat16), kv_fp8, weights, context_lens, block_tables, None, max_context_len,
        clean_logits=True
    )
    diff = calc_diff(logits_fp8, logits_bf16)
    assert diff < 1e-3, f'FP8-Q logits diverge from BF16-Q logits: {diff=}'

    ref_logits = ref_paged_mqa_logits(q_fp8.to(torch.bfloat16), kv, weights, context_lens, block_tables,
                                      max_context_len)
    diff_ref = calc_diff(logits_fp8, ref_logits)
    assert diff_ref < 1.1e-3, f'FP8-Q logits diverge from reference: {diff_ref=}'


def pack_int8_fused_cache(kv: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    num_blocks, block_kv, num_kv_heads, head_dim = kv.shape
    assert num_kv_heads == 1 and head_dim == 128

    packed = torch.empty((num_blocks, block_kv * (head_dim + 4)), device=kv.device, dtype=torch.int8)
    packed[:, :block_kv * head_dim] = kv.reshape(num_blocks, block_kv * head_dim)
    packed[:, block_kv * head_dim:] = scales.contiguous().view(dtype=torch.int8)
    return packed.view(num_blocks, block_kv, 1, head_dim + 4)


def make_prefix_prefill_case(chunk, device='cuda', seed=20260914):
    """The four CP8 chunks of one 128K request, with one shared KV sequence.

    Packed pages contain all 64 INT8 keys followed by all 64 FP32 scales;
    the apparent last dimension of 132 is not a per-token interleaved layout.
    The cache and physical page permutation are identical across chunks.
    """
    if chunk not in (1, 2, 3, 4):
        raise ValueError('chunk must be in [1, 4]')
    tokens, heads, head_dim, block_size, physical_pages = 4096, 64, 128, 64, 1161
    max_context_len = chunk * 8192
    generator = torch.Generator(device=device).manual_seed(seed)
    kv = torch.randint(-128, 128, (physical_pages, block_size, 1, head_dim),
                       dtype=torch.int8, device=device, generator=generator)
    scales = torch.rand((physical_pages, block_size), dtype=torch.float32,
                        device=device, generator=generator) * 0.09 + 0.01
    shared_pages = torch.randperm(physical_pages, device=device, generator=generator)[:512].int()
    # Materialize the supplied [4096, pages] shape. Every row has the same prefix.
    page_table = shared_pages[:max_context_len // block_size].repeat(tokens, 1)
    generator.manual_seed(seed + chunk)
    q = torch.randint(-128, 128, (tokens, 1, heads, head_dim), dtype=torch.int8,
                      device=device, generator=generator)
    weights = torch.randn((tokens, heads), dtype=torch.float32,
                          device=device, generator=generator)
    q_scales = torch.rand((tokens, heads), dtype=torch.float32,
                         device=device, generator=generator) * 0.09 + 0.01
    weights *= q_scales
    context_lens = torch.arange(tokens, dtype=torch.int32, device=device) * 2 + (chunk - 1) * 8192
    return dict(q=q, fused_kv_cache=pack_int8_fused_cache(kv, scales), weights=weights,
                context_lens=context_lens, block_table=page_table, schedule_meta=None,
                max_context_len=max_context_len)


@pytest.mark.parametrize("chunk", [1, 2, 3, 4], ids=["chunk1", "chunk2", "chunk3", "chunk4"])
def test_paged_mqa_logits_prefill(chunk, csv_writer=None):
    if not torch.cuda.is_available():
        pytest.skip("A CUDA/ROCm device is required")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, 'gcnArchName', props.name).split(':')[0]
    if arch != 'gfx936':
        pytest.skip(f'INT8 prefix prefill requires gfx936, got {arch}')

    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        case = make_prefix_prefill_case(chunk)
        q, weights, lengths = case['q'], case['weights'], case['context_lens']
        tokens, _, heads, dim = q.shape
        max_len = case['max_context_len']
        num_blocks, block_size = case['fused_kv_cache'].shape[:2]
        raw = case['fused_kv_cache'].view(num_blocks, -1)
        pages = case['block_table'][0].long()
        k = raw[:, :block_size * dim].reshape(num_blocks, block_size, dim)[pages].reshape(max_len, dim)
        scales = raw[:, block_size * dim:].contiguous().view(torch.float32)[pages].reshape(max_len)
        ks = torch.zeros_like(lengths)
        calls = (
            ('paged', lambda: paged_mqa_logits(**case, clean_logits=True, is_prefill=True)),
            ('native', lambda: mqa_logits(q[:, 0], k, weights, ks, lengths, scales, clean_logit=True)),
        )
        outputs = [call() for _, call in calls]
        # Full independent reference: exact FP32 INT8 dots, FP64 weighted reduction.
        k_float, positions = k.float(), torch.arange(max_len, device=q.device)
        max_error = torch.zeros(len(outputs), device=q.device, dtype=torch.float64)
        max_reference = torch.zeros((), device=q.device, dtype=torch.float64)
        for row in range(0, tokens, 32):
            dots = q[row:row + 32, 0].reshape(-1, dim).float() @ k_float.T
            reference = (dots.reshape(-1, heads, max_len).double().relu()
                         * weights[row:row + 32, :, None].double()).sum(1) * scales.double()
            valid = positions[None, :] < lengths[row:row + 32, None]
            max_reference = torch.maximum(max_reference, reference.masked_fill(~valid, 0).abs().max())
            for index, output in enumerate(outputs):
                assert output.shape == (tokens, max_len) and output.dtype == torch.float32
                actual = output[row:row + 32]
                assert torch.equal(torch.isneginf(actual), ~valid)
                assert torch.isfinite(actual[valid]).all()
                error = (actual.double() - reference).masked_fill(~valid, 0).abs().max()
                max_error[index] = torch.maximum(max_error[index], error)
        normalized_errors = (max_error / max_reference.clamp_min(1)).tolist()
        assert max(normalized_errors) < 2e-5, f'{chunk=}, {normalized_errors=}'

        del outputs, output, actual, dots, reference, valid, k_float, error
        sum_lens = lengths.long().sum().item()
        page_bytes = ((lengths.long() + block_size - 1) // block_size).sum().item() * 4
        for name, call in calls:
            for _ in range(10):
                call()
            torch.cuda.synchronize()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            samples_us = []
            for _ in range(5):
                start.record()
                for _ in range(20):
                    call()
                end.record()
                torch.cuda.synchronize()
                samples_us.append(start.elapsed_time(end) * 1000 / 20)
            median_us = sorted(samples_us)[2]
            a_bytes = count_bytes(q, weights, lengths) + (count_bytes(ks) if name == 'native' else 0)
            b_bytes = sum_lens * (dim + 4) + (page_bytes if name == 'paged' else 0)
            c_bytes = tokens * max_len * 4
            q_shape = tuple(q.shape if name == 'paged' else q[:, 0].shape)
            kv_shape = tuple(case['fused_kv_cache'].shape if name == 'paged' else k.shape)
            print(f'prefill chunk{chunk} {name} Q={q_shape} KV={kv_shape} | '
                  f'PASS | {median_us:.2f} us | '
                  f'{2 * sum_lens * heads * dim / median_us / 1e6:.2f} TFLOPS | '
                  f'{(a_bytes + b_bytes + c_bytes) / median_us / 1000:.2f} GB/s')
            if csv_writer is not None:
                csv_writer.writerow({
                    "Mode": "prefill", "Impl": name, "Dtype": "INT8", "Chunk": chunk,
                    "Q Shape": q_shape, "KV Shape": kv_shape,
                    "Weights Shape": tuple(weights.shape), "Context Lens Shape": tuple(lengths.shape),
                    "Page Table Shape": tuple(case['block_table'].shape) if name == 'paged' else "",
                    "Max Context Len": max_len, "Correctness": "PASS",
                    "Latency (us)": f"{median_us:.2f}",
                    "TFLOPS": f"{2 * sum_lens * heads * dim / median_us / 1e6:.2f}",
                    "Logical BW (GB/s)": f"{(a_bytes + b_bytes + c_bytes) / median_us / 1000:.2f}",
                    "Raw Samples (us)": "; ".join(f"{sample:.3f}" for sample in samples_us),
                })
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32




@pytest.mark.parametrize("heads", [8, 16, 32, 64])
@pytest.mark.parametrize("group", [1, 2, 3, 4, 5])
def test_grouped_paged_mqa_integer_regression(heads, group):
    from lightop.attention import paged_mqa_logits_persisten
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("gfx936 required")
    torch.manual_seed(2026111500 + heads + group)
    rows, width, blocks = group * 2 + 1, 320, 17
    q = torch.randint(-3, 4, (rows, 1, heads, 128), device="cuda", dtype=torch.int8)
    kv = torch.randint(-3, 4, (blocks, 64, 1, 128), device="cuda", dtype=torch.int8)
    scales = torch.ones((blocks, 64), device="cuda", dtype=torch.float32)
    packed = pack_int8_fused_cache(kv, scales)
    weights = torch.ones((rows, heads), device="cuda", dtype=torch.float32)
    lengths = (torch.arange(rows, device="cuda", dtype=torch.int32) * 31 + 1).clamp(max=287)
    tables = torch.randint(0, blocks, (rows, 5), device="cuda", dtype=torch.int32)
    actual = paged_mqa_logits_persisten(q, packed, weights, lengths, tables, width, group_size=group)
    expected = ref_paged_mqa_logits(q, kv, weights, lengths, tables, width, scales)
    assert torch.equal(actual, expected)


def test_sampled_paged_mqa_default_disabled():
    from lightop.attention import paged_mqa_topk_sampled_int8
    assert paged_mqa_topk_sampled_int8(*([None] * 7), 262400) is None


@pytest.mark.parametrize("bs", [1, 2, 3, 4, 8, 16, 32])
@pytest.mark.parametrize("kind", ["normal", "zero", "nonfinite", "invalid_pages", "uneven", "short"])
def test_sampled_paged_mqa_exact_sets_and_graph(kind, bs):
    check_sampled_paged_mqa(kind, 9 * bs, 9)


@pytest.mark.parametrize(("rows", "rows_per_request", "kind"), [
    (1, 1, "normal"), (2, 2, "normal"), (3, 3, "normal"), (4, 4, "zero"),
    (6, 3, "normal"), (7, 4, "invalid_pages"), (8, 4, "normal"),
    (8, 4, "zero"), (8, 4, "short"), (8, 4, "uneven"),
    (10, 5, "normal"), (287, 4, "normal"),
])
def test_sampled_paged_mqa_query_rows(rows, rows_per_request, kind):
    check_sampled_paged_mqa(kind, rows, rows_per_request)


def check_sampled_paged_mqa(kind, rows, rows_per_request):
    from lightop import op
    from lightop.attention import paged_mqa_logits_persisten, paged_mqa_topk_sampled_int8
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("gfx936 required")
    width, blocks = 262400, 8216
    requests = (rows + rows_per_request - 1) // rows_per_request
    q = torch.empty((rows, 1, 32, 128), device="cuda", dtype=torch.int8)
    packed = torch.empty((blocks, 64, 1, 132), device="cuda", dtype=torch.int8)
    weights = torch.empty((rows, 32), device="cuda", dtype=torch.float32)
    lengths = torch.empty(rows, device="cuda", dtype=torch.int32)
    tables = torch.empty((rows, width // 64), device="cuda", dtype=torch.int32)
    pages = torch.empty((rows, width), device="cuda", dtype=torch.int32)
    cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    def update(generation):
        torch.manual_seed(2026111500 + generation)
        q.random_(-100, 101)
        flat = packed.view(blocks, -1)
        flat[:, :8192].copy_(torch.randint(-100, 101, (blocks, 8192), device="cuda", dtype=torch.int8))
        flat[:, 8192:].copy_((torch.rand((blocks, 64), device="cuda") * .01 + .001).contiguous().view(torch.int8))
        weights.uniform_(.001, .01)
        lengths.fill_(width - 17)
        lengths[9:-1].fill_(1)
        request_tables = torch.stack([
            torch.randperm(blocks, device="cuda", dtype=torch.int32)[:width // 64]
            for _ in range(requests)
        ])
        tables.copy_(request_tables.repeat_interleave(rows_per_request, 0)[:rows])
        if kind == "zero":
            weights.zero_()
        elif kind == "nonfinite":
            weights[0].fill_(float("nan"))
            weights[1].fill_(float("inf"))
        elif kind == "invalid_pages":
            tables[:, ::13] = -1
        elif kind == "uneven":
            lengths[:3].copy_(torch.tensor([262145, 262200, 262350], device="cuda", dtype=torch.int32))
            tables[1:3].copy_(tables[:2].clone())
        elif kind == "short":
            values = [0, 1, 63, 64, 65, 2047, 2048, 2049, 32768, 65536, 262144, 262145, 262207, 262208, 262272, 262273, width - 1, width]
            lengths.copy_(torch.tensor((values * ((rows + len(values) - 1) // len(values)))[:rows], device="cuda", dtype=torch.int32))
        pages.copy_((tables[:, :, None] * 64 + torch.arange(64, device="cuda", dtype=torch.int32)).reshape(rows, width))
    def baseline():
        logits = paged_mqa_logits_persisten(q, packed, weights, lengths, tables, width, group_size=3, clean_logits=rows != 18)
        result = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)
        op.fast_topk_transform_interface(logits, lengths, result, pages, cu, None, False)
        return result
    def candidate():
        return paged_mqa_topk_sampled_int8(q, packed, weights, lengths, tables, pages, cu, width, enabled=True)
    update(0)
    for _ in range(3):
        baseline()
        candidate()
    torch.cuda.synchronize()
    graphs, outputs = [], []
    for fn in [baseline, candidate]:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = fn()
        graphs.append(graph)
        outputs.append(result)
    for generation in range(3):
        update(generation + 1)
        a, b = baseline(), candidate()
        assert b is not None
        assert torch.equal(a.sort(1).values, b.sort(1).values)
        for graph in graphs:
            graph.replay()
        assert torch.equal(outputs[0].sort(1).values, outputs[1].sort(1).values)


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA/ROCm device is required")
    csv_filename = "paged_mqa_logits_results.csv"
    # Match ci_tests: pytest validates cases; the standalone entry writes CSV.
    # Logical BW counts algorithmic traffic, not measured physical DRAM traffic.
    with open(csv_filename, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for mode in DECODE_MODES:
            try:
                test_paged_mqa_logits(*mode, csv_writer=writer)
            except pytest.skip.Exception as error:
                print(f"SKIP: {error}")
            csv_file.flush()
        for chunk in (1, 2, 3, 4):
            try:
                test_paged_mqa_logits_prefill(chunk, csv_writer=writer)
            except pytest.skip.Exception as error:
                print(f"SKIP: {error}")
            csv_file.flush()
    print(f"CSV saved => {csv_filename}")


@pytest.mark.parametrize("paged,subset", [(False, False), (True, False), (False, True), (True, True)])
def test_ordered_mqa_logits_bf16(paged, subset):
    from lightop.attention import ordered_mqa_logits_bf16

    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    rows, width = 4, 512
    generator = torch.Generator(device="cuda").manual_seed(71)
    rand = lambda *shape: torch.randn(*shape, device="cuda", generator=generator)
    q = rand(rows, 32, 128).bfloat16()
    k = rand(width, 128).bfloat16()
    weights = rand(rows, 32)
    lengths = torch.tensor([0, 33, width - 1, width], dtype=torch.int32, device="cuda")
    slots = torch.randint(width, (rows, width), device="cuda", dtype=torch.int32, generator=generator) if paged else None
    blocks = torch.arange(1, width // 8, 2, device="cuda", dtype=torch.int32).expand(rows, -1) if subset else None
    columns = torch.arange(width, device="cuda")
    keep = (blocks.long()[:, :, None] * 8 + columns[:8]).flatten(1) if subset else columns.expand(rows, -1)
    def score():
        return ordered_mqa_logits_bf16(q, k, weights, lengths, keep.size(1), slots=slots, blocks=blocks)
    score()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = score()
    for _ in range(3):
        q.copy_(rand(*q.shape))
        k.copy_(rand(*k.shape))
        weights.copy_(rand(*weights.shape))
        if paged:
            slots.copy_(torch.roll(slots, 1, 1))
        lengths.copy_(lengths.roll(1))
        keys = k[slots.long()].float() if paged else k.float().expand(rows, -1, -1)
        scores = (torch.bmm(q.float(), keys.transpose(1, 2)).relu() * weights[:, :, None]).sum(1)
        wanted = scores.gather(1, keep).masked_fill(keep >= lengths[:, None], -torch.inf)
        graph.replay()
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


@pytest.mark.parametrize("width", [8192, 16384])
def test_ordered_mqa_dense_packed_matches_paged_identity(width):
    from lightop.attention import ordered_mqa_logits_bf16

    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    gen = torch.Generator(device="cuda").manual_seed(4123)
    q = torch.randn(256, 32, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    k = torch.randn(width, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    weights = torch.randn(256, 32, device="cuda", generator=gen)
    lengths = torch.randint(width + 1, (256,), dtype=torch.int32, device="cuda", generator=gen)
    lengths[:6] = torch.tensor([0, 1, 255, 256, width - 1, width], device="cuda")
    weights[::5] = 0
    slots = torch.arange(width, dtype=torch.int32, device="cuda").expand(256, -1)
    expected = ordered_mqa_logits_bf16(q, k, weights, lengths, width, slots=slots)
    actual = ordered_mqa_logits_bf16(q, k, weights, lengths, width)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_ordered_mqa_slot_int8_rows(rows):
    from lightop.attention import ordered_mqa_logits_bf16

    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    width = 1024
    gen = torch.Generator(device="cuda").manual_seed(7226)
    q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    weights = torch.randn(rows, 32, device="cuda", generator=gen)
    slots = torch.randint(width, (rows, width), device="cuda", dtype=torch.int32, generator=gen)
    limits = torch.full((rows,), width - 3, device="cuda", dtype=torch.int32)
    values = torch.randint(-127, 128, (width, 128), device="cuda", dtype=torch.int8, generator=gen)
    scales = torch.rand(width, 1, device="cuda", generator=gen)
    packed = torch.cat((values, scales.view(torch.int8)), dim=-1)
    decoded = (values.float() * scales).bfloat16()
    before = ordered_mqa_logits_bf16(q, decoded, weights, limits, width, slots=slots)
    after = ordered_mqa_logits_bf16(q, packed, weights, limits, width, slots=slots)
    assert torch.equal(before.view(torch.int32), after.view(torch.int32))

@pytest.mark.parametrize("width", [1024, 1152])
def test_decode_request_table_scores(width):
    from lightop import op

    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    torch.manual_seed(228)
    n = 2
    q = torch.randn(n, 32, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, 32, device="cuda")
    packed = torch.randint(-127, 128, (width, 132), device="cuda", dtype=torch.int8)
    packed[:, 128:] = torch.rand(width, 1, device="cuda").view(torch.int8)
    table = torch.randint(width * 4, (n + 1, width * 4 + 12), device="cuda", dtype=torch.int32)
    req = torch.tensor([1, n + 1], device="cuda")
    pos = torch.tensor([width * 4 - 1, width * 3 - 1], device="cuda")
    valid = torch.tensor([True, False], device="cuda")
    scores, lengths = op.decode_request_paged_mqa_logits(q, packed, w, pos, req, valid, table, width)
    assert torch.equal(lengths, torch.tensor([width, 0], device="cuda", dtype=torch.int32))
    slots = (table[req.clamp(0, n), 3 : width * 4 : 4] // 4).int().contiguous()
    reference = op.ordered_mqa_logits_bf16(q, packed, w, lengths, width, slots, None)
    assert torch.equal(scores.view(torch.int32), reference.view(torch.int32))

@pytest.mark.parametrize("bs", [1, 2, 4, 5])
@pytest.mark.parametrize("layout", ["packed", "views", "separate"])
def test_flat_int8_full_visible_graph(bs, layout, monkeypatch):
    """Compare gfx936 full-range decode to the deployed INT8 P kernel and its sorted Top256."""
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires gfx936")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    monkeypatch.setenv("LIGHTOP_MQA_LOGITS_BETA", "1")
    from lightop import op
    from lightop.attention.flat_index import direct_scores
    from lightop.attention import flat_paged_mqa_top256_int8 as select_flat_int8
    from lightop.gemmopt import mqa_logits

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(19023 + bs)
    width, rows, pages, per_page = 517, 5, 48, 64
    cache = torch.empty((pages * per_page, 132), dtype=torch.int8, device=device)
    cache[:, :128].random_(-127, 128, generator=gen)
    cache[:, 128:].view(torch.float32).uniform_(0.001, 0.03, generator=gen)
    # Distinct maps per request, permuted physical pages, padded row stride.
    slots = torch.stack([torch.randperm(pages, device=device, generator=gen)[:9] for _ in range(rows)])
    slot_rows = (slots[:, :, None] * 256 + torch.arange(256, device=device)).reshape(rows, -1).int()
    table = slot_rows[:, :width * 4]
    q = torch.randint(-127, 128, (bs, 32, 128), device=device, dtype=torch.int8, generator=gen)
    gates = torch.randn(bs, 32, device=device, generator=gen)
    positions = torch.ones(bs, dtype=torch.int64, device=device)
    requests = torch.arange(bs, device=device, dtype=torch.int32)
    valid = torch.ones(bs, dtype=torch.bool, device=device)
    keys, scales = cache[:, :128], cache[:, 128:].view(torch.float32)[:, 0]
    assert keys.data_ptr() == cache.data_ptr() and keys.stride() == (132, 1)
    assert scales.data_ptr() == cache.data_ptr() + 128 and scales.stride() == (33,)
    kv_arg = {"packed": cache, "views": (keys, scales), "separate": (keys.contiguous(), scales.contiguous())}[layout]
    args = (q, kv_arg, gates, positions, requests, valid, table, width)
    direct_scores(*args)
    select_flat_int8(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores, lengths = direct_scores(*args)
        chosen = select_flat_int8(*args)
    for cycle, length in enumerate((0, 1, 63, 65, 255, 256, 257, width, width)):
        positions.copy_((4 * length - 1 - torch.arange(bs, device=device)).clamp_min(-1))
        requests.copy_((torch.arange(bs, device=device) + cycle) % rows)
        valid.fill_(True)
        if cycle == 5:
            valid[0] = False
        if cycle == 6:
            requests[0] = -1
        if cycle == 7:
            requests[-1] = rows
        if cycle == 2:
            # Negative sentinels must never alias physical slot zero. Include a
            # positive out-of-cache slot and two fully invalid visible rows.
            for i, bad in enumerate((-1, -2, -3, -4, (len(cache) + 1) * 4)):
                table[:, 4 * i + 3] = bad
            table[0, 3:4 * 65:4] = -1
        if cycle == 8:
            q.zero_()  # exercise P's deterministic tie resolution
        graph.replay()
        for row in range(bs):
            req = int(requests[row])
            n = min(max((int(positions[row]) + 1) // 4, 0), width) if valid[row] and 0 <= req < rows else 0
            assert int(lengths[row]) == n
            if n == 0:
                assert bool((chosen[row] == -1).all())
                continue
            raw = table[req, 3:width * 4:4].long()
            keep = (raw >= 0) & (raw // 4 < len(cache))
            physical = (raw // 4).clamp(0, len(cache) - 1)
            kv = cache.index_select(0, physical)
            k = kv[:, :128].contiguous()
            scales = kv[:, 128:].view(torch.float32).flatten().contiguous()
            end = lengths[row:row+1]
            expected = mqa_logits(q[row:row+1], k, gates[row:row+1], torch.zeros_like(end), end,
                                  clean_logit=False, kv_scale=scales)
            expected = expected.masked_fill(~keep[None, :], -torch.inf)
            assert torch.equal(scores[row, :n], expected[0, :n])
            ids = op.adaptive_top256_logical_ids(expected, end, True)[0]
            filtered = torch.where((ids >= 0) & keep[ids.clamp_min(0)], ids, -1).sort().values
            assert torch.equal(chosen[row], filtered)


@pytest.mark.parametrize(
    "batch,width,layout,queries,threads",
    [
        (5, 4096, "packed", 2, 256),  # partial final pair
        (10, 4099, "separate", 2, 256),
        (20, 4099, "packed", 5, 64),
        (40, 4096, "separate", 5, 64),
        (60, 4099, "packed", 5, 64),
        (80, 4099, "packed", 5, 64),
        (20, 4099, "odd_stride", 5, 256),
        (20, 4099, "offset_q", 5, 256),
        (20, 4095, "packed", 1, 256),
        (15, 4099, "packed", 1, 256),
    ],
)
def test_request_paged_index_shared_k(batch, width, layout, queries, threads, tmp_path):
    """Check the selected grid and bitwise parity on each query's visible prefix."""
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm")
    if torch.cuda.get_device_properties(0).warp_size != 64:
        pytest.skip("requires wave64")
    from lightop import op
    from lightop.attention import request_paged_mqa_logits_int8

    gen = torch.Generator(device="cuda").manual_seed(903 + batch)
    int8 = {"device": "cuda", "dtype": torch.int8, "generator": gen}
    slots = 509
    cache = torch.empty((slots, 132), device="cuda", dtype=torch.int8)
    keys, scales = cache[:, :128], cache[:, 128:].view(torch.float32)[:, 0]
    if layout == "odd_stride":
        keys = torch.empty((slots, 129), device="cuda", dtype=torch.int8)[:, :128]
    elif layout == "separate":
        keys, scales = keys.contiguous(), scales.contiguous()
    keys.random_(-127, 128, generator=gen)
    scales.uniform_(0.001, 0.03, generator=gen)
    offset = int(layout == "offset_q")
    q = torch.randint(-127, 128, (batch * 4096 + offset,), **int8)[offset:].view(batch, 32, 128)
    weights = torch.randn((batch, 32), device="cuda", generator=gen)
    dtype = torch.int64 if layout == "packed" else torch.int32
    table = torch.randint(slots * 4, (3, width * 4 + 7), dtype=dtype, device="cuda", generator=gen)
    table[:, 3::256] = -1
    table[:, 7::256] = slots * 4
    requests = torch.arange(batch, dtype=dtype, device="cuda") // 5 % 3
    positions = torch.full_like(requests, width * 4 - 1)
    valid = torch.ones_like(requests, dtype=torch.bool)
    # Reuse only within the first row's visible prefix. Each group also has
    # an unrelated request, an invalid row and an independently visible tail.
    positions[::5] = 259
    requests[2::5] = (requests[2::5] + 1) % 3
    valid[3::5] = False
    args = (q, keys, scales, weights, positions, requests, valid, table, width)
    # A single query cannot reuse another row's key. Compare each visible
    # prefix with that path, keeping the same strided cache and request table.
    rows = []
    for i in range(batch):
        row = slice(i, i + 1)
        rows.append(
            request_paged_mqa_logits_int8(
                q[row],
                keys,
                scales,
                weights[row],
                positions[row],
                requests[row],
                valid[row],
                table,
                width,
            )
        )
    expected = torch.cat([scores for scores, _ in rows])
    expected_lengths = torch.cat([lengths for _, lengths in rows])
    request_paged_mqa_logits_int8(*args)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        actual, lengths = request_paged_mqa_logits_int8(*args)
        torch.cuda.synchronize()
    trace = tmp_path / "dispatch.json"
    prof.export_chrome_trace(str(trace))
    kernels = [
        e
        for e in json.loads(trace.read_text())["traceEvents"]
        if e.get("cat") == "kernel" and "request_paged_mqa_logits_int8_kernel" in e["name"]
    ]
    assert len(kernels) == 1
    assert kernels[0]["args"]["grid"] == [
        ceil_div(width, threads // 4),
        ceil_div(batch, queries),
        1,
    ]
    assert kernels[0]["args"]["block"] == [threads, 1, 1]
    assert torch.equal(lengths, expected_lengths)
    visible = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
    assert torch.equal(actual[visible].view(torch.int32), expected[visible].view(torch.int32))
    if batch == 20:
        actual_ids = op.adaptive_top256_logical_ids(actual, lengths, True)
        expected_ids = op.adaptive_top256_logical_ids(expected, expected_lengths, True)
        assert torch.equal(actual_ids, expected_ids)


def test_native_request_paged_index_scale_and_last_row():
    """Indexed MQA consumes P's per-head scaled weights exactly once."""
    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    from lightop import op
    from lightop.quant.int8 import per_token_dynamic_quant_int8

    device = "cuda"
    width, n = 261, 384
    q = torch.zeros(3, 32, 128, device=device, dtype=torch.bfloat16)
    q[:, 0, 0] = 254.0
    q[:, 1, 0] = 63.5
    gates = torch.zeros(3, 32, device=device)
    gates[:, 0] = 1.25
    gates[:, 1] = -0.5
    quant, q_scale, scaled = per_token_dynamic_quant_int8(
        q.view(-1, 128), torch.ones(128, device=device), weights=gates
    )
    assert torch.equal(scaled, gates * q_scale.view_as(gates))
    assert torch.equal(q_scale.view_as(gates)[0, :2], torch.tensor([2.0, 0.5], device=device))

    packed = torch.zeros(n, 132, device=device, dtype=torch.int8)
    keys, k_scale = packed[:, :128], packed[:, 128:].view(torch.float32)[:, 0]
    keys[:, 0] = torch.arange(n, device=device).remainder(7) + 1
    k_scale.fill_(0.25)
    k_scale[-1] = 2.0
    table = torch.zeros(2, width * 4 + 9, device=device, dtype=torch.int32)
    table[:, 3 : width * 4 : 4] = torch.arange(width, device=device) * 4 + 3
    table[0, 3] = -1
    table[0, 7] = n * 4
    table[0, width * 4 - 1] = n * 4 - 1
    requests = torch.tensor([0, 1, -1], device=device)
    positions = torch.tensor([width * 4 - 1, 15, 2**62], device=device)
    valid = torch.ones(3, dtype=torch.bool, device=device)
    scores, lengths = op.request_paged_mqa_logits_int8(
        quant.view_as(q), keys, k_scale, scaled, positions, requests, valid, table, width
    )
    assert lengths.tolist() == [width, 4, 0]

    raw = table[0, 3 : width * 4 : 4].long()
    physical = raw.clamp(0, n * 4 - 1) // 4
    # Both nonzero heads dot to 127 * K0. Their exact fused weight sum is 2.25.
    reference = 127.0 * keys[physical, 0].float() * 2.25 * k_scale[physical]
    reference.masked_fill_((raw < 0) | (raw >= n * 4), -torch.inf)
    assert torch.equal(scores[0].view(torch.int32), reference.view(torch.int32))
    assert scores[0, -1] == 127.0 * keys[-1, 0].float() * 2.25 * k_scale[-1]
    selected = op.adaptive_top256_logical_ids(scores, lengths, True)
    result = op.filter_paged_top256(selected, scores, lengths)
    live = (selected >= 0) & (selected < lengths[:, None])
    live &= scores.gather(1, selected.clamp(0, width - 1)) != -torch.inf
    expected = torch.where(live, selected, -1).sort(dim=1).values
    assert torch.equal(result, expected)
    assert (result[2] == -1).all()
    assert result[1, -4:].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("width,dtype", [(32, torch.float32), (128, torch.bfloat16), (4096, torch.bfloat16)])
def test_native_exact_rms_norm(width, dtype):
    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    from lightop import op
    generator = torch.Generator(device="cuda").manual_seed(383 + width)
    x = torch.randn(4, width, dtype=dtype, device="cuda", generator=generator)
    x[0].zero_()
    x[2].mul_(1.e-10)
    mean = x.float().square().mean(-1, keepdim=True)
    expected = (x.float() * (1.0 / (mean + 1.e-20).double().sqrt()).float()).to(dtype)
    assert torch.equal(op.exact_rms_norm(x, 1.e-20), expected)


@pytest.mark.parametrize("count", [0, 1, 7, 65])
@pytest.mark.parametrize("table_dtype", [torch.int32, torch.int64])
def test_gather_paged_index_rows(count, table_dtype):
    from lightop.attention import gather_paged_index_rows

    rows, width, first = 73, 80, 3
    packed = torch.empty((rows, 132), device="cuda", dtype=torch.int8)
    packed[:, :128] = torch.arange(rows * 128, device="cuda").view(rows, 128) % 127
    scales = packed[:, 128:].view(torch.float32).flatten()
    scales.copy_(torch.arange(1, rows + 1, device="cuda") / 128)
    keys = packed[:, :128]
    slots = torch.arange(width, device="cuda", dtype=table_dtype).expand(2, -1).clone()
    slots[0, 4], slots[0, 5] = -1, -2 * rows
    table = torch.full((2, width * 4 + 7), -3, device="cuda", dtype=table_dtype)
    table[:, 3:4 * width:4] = slots * 4 + 3

    requests = torch.tensor([-1, 1, 9], device="cuda", dtype=torch.int64)
    lengths = torch.tensor([12, 17, 67], device="cuda", dtype=torch.int32)
    out = gather_paged_index_rows(keys, scales, table, requests, lengths, first, count)
    assert out.shape == (3, count, 128)
    positions = torch.arange(first, first + count, device="cuda")
    selected = slots[requests.clamp(0, 1), first:first + count].long()
    selected = torch.where(positions[None, :] < lengths[:, None], selected, 0)
    selected = torch.where(selected < 0, selected + rows, selected)
    valid = (selected >= 0) & (selected < rows)
    index = selected.clamp(0, rows - 1)
    reference = (keys[index].float() * scales[index, None]).masked_fill(~valid[..., None], 0)
    assert torch.equal(out, reference.bfloat16())


def test_sparse_paged_mqa_logits_block4_separated_k():
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    from lightop.attention import sparse_paged_mqa_logits

    torch.manual_seed(123)
    batch_q, num_heads, head_dim = 64, 32, 128
    num_blocks = 128
    cand_blocks = 32
    page_size = 256
    block_size = 4
    total_tokens = num_blocks * block_size
    num_pages = total_tokens // page_size
    q = torch.randint(-64, 64, (batch_q, num_heads, head_dim), device="cuda", dtype=torch.int8)
    k_int8 = torch.randint(-64, 64, (total_tokens, head_dim), device="cuda", dtype=torch.int8)
    k_scales = torch.rand((total_tokens,), device="cuda", dtype=torch.float32) * 0.05 + 0.01
    weights = torch.randn((batch_q, num_heads), device="cuda", dtype=torch.float32)
    context_lens = torch.full((batch_q,), total_tokens, device="cuda", dtype=torch.int32)
    block_table = torch.arange(total_tokens, device="cuda", dtype=torch.int32).view(1, total_tokens)
    cand_block_ids = torch.randint(0, num_blocks, (batch_q, cand_blocks), device="cuda", dtype=torch.int32)
    cand_lens = torch.full((batch_q,), cand_blocks * block_size, device="cuda", dtype=torch.int32)
    cand_lens[:8] = 20
    req_indices = torch.zeros((batch_q,), device="cuda", dtype=torch.int32)

    out = sparse_paged_mqa_logits(
        q,
        (k_int8, k_scales),
        weights,
        context_lens,
        block_table,
        cand_blocks * block_size,
        is_prefill=True,
        table_block_size=1,
        candidate_blocks=cand_block_ids,
        candidate_block_size=block_size,
        request_indices=req_indices,
        cand_lens=cand_lens,
    )
    assert out.shape == (batch_q, cand_blocks * block_size) and out.dtype == torch.float32
    for r in range(16):
        valid_len = int(cand_lens[r].item())
        blks = cand_block_ids[r].long()
        tok_ids = (blks[:, None] * block_size + torch.arange(block_size, device="cuda")[None, :]).reshape(-1)
        k_sel = k_int8[tok_ids].float() * k_scales[tok_ids, None]
        dots = torch.einsum("hd,kd->hk", q[r].float(), k_sel)
        ref = (torch.relu(dots) * weights[r, :, None]).sum(dim=0)
        assert torch.allclose(out[r, :valid_len], ref[:valid_len], rtol=1e-3, atol=1e-3)
        if valid_len < out.shape[1]:
            assert torch.all(out[r, valid_len:] == float("-inf"))
