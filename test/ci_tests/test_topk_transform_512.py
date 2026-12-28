# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import time

import torch

from lightop.attention import topk_transform_512

MAX_CONTEXT_LEN = 512 * 1024
TOPK = 512
PAGE_SIZE = 64


def topk_transform_512_reference(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    page_size: int,
):
    batch_size = scores.size(0)
    positions = torch.arange(scores.size(1), device=scores.device)
    valid_scores = positions.unsqueeze(0) < seq_lens.unsqueeze(1)
    masked_scores = scores.masked_fill(~valid_scores, float("-inf"))
    selected = torch.topk(masked_scores, TOPK, dim=1, sorted=False).indices

    sequential = positions[:TOPK].unsqueeze(0).expand(batch_size, -1)
    short_rows = seq_lens.unsqueeze(1) <= TOPK
    raw_indices = torch.where(short_rows, sequential, selected)
    valid_indices = raw_indices < seq_lens.unsqueeze(1)
    safe_raw_indices = raw_indices.masked_fill(~valid_indices, 0)

    page_slots = torch.div(
        safe_raw_indices, page_size, rounding_mode="floor"
    )
    page_offsets = safe_raw_indices.remainder(page_size).to(torch.int32)
    page_indices = (
        torch.gather(page_tables, 1, page_slots) * page_size + page_offsets
    )
    page_indices.masked_fill_(~valid_indices, -1)
    raw_indices = raw_indices.to(torch.int32)
    raw_indices.masked_fill_(~valid_indices, -1)

    return page_indices, raw_indices


def make_inputs(seq_lens_host, row_padding=17):
    max_seq_len = max(max(seq_lens_host), TOPK)
    batch_size = len(seq_lens_host)
    score_storage = torch.randn(
        batch_size,
        max_seq_len + row_padding,
        dtype=torch.float32,
        device="cuda",
    )
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.tensor(seq_lens_host, dtype=torch.int32, device="cuda")
    num_pages = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    page_tables = torch.stack(
        [
            torch.randperm(num_pages, device="cuda", dtype=torch.int64).to(
                torch.int32
            )
            for _ in range(batch_size)
        ]
    )
    return scores, seq_lens, page_tables


def check_case(seq_lens_host, return_raw_indices):
    scores, seq_lens, page_tables = make_inputs(seq_lens_host)
    out_page_indices = torch.empty(
        len(seq_lens_host), TOPK, dtype=torch.int32, device="cuda"
    )
    out_raw_indices = (
        torch.empty_like(out_page_indices) if return_raw_indices else None
    )

    topk_transform_512(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        PAGE_SIZE,
        out_raw_indices,
    )
    ref_page_indices, ref_raw_indices = topk_transform_512_reference(
        scores, seq_lens, page_tables, PAGE_SIZE
    )
    torch.cuda.synchronize()

    assert torch.equal(
        out_page_indices.sort(dim=1).values,
        ref_page_indices.sort(dim=1).values,
    )
    if out_raw_indices is not None:
        assert torch.equal(
            out_raw_indices.sort(dim=1).values,
            ref_raw_indices.sort(dim=1).values,
        )

        valid = out_raw_indices >= 0
        safe_raw_indices = out_raw_indices.clamp_min(0)
        page_slots = torch.div(
            safe_raw_indices, PAGE_SIZE, rounding_mode="floor"
        ).to(torch.long)
        page_offsets = safe_raw_indices.remainder(PAGE_SIZE)
        transformed = (
            torch.gather(page_tables, 1, page_slots) * PAGE_SIZE + page_offsets
        )
        transformed.masked_fill_(~valid, -1)
        assert torch.equal(out_page_indices, transformed)


def check_invalid_page_size():
    scores, seq_lens, page_tables = make_inputs([TOPK], row_padding=0)
    out_page_indices = torch.empty(1, TOPK, dtype=torch.int32, device="cuda")
    try:
        topk_transform_512(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            63,
        )
    except RuntimeError as error:
        assert "power of two" in str(error)
        return
    raise AssertionError("non-power-of-two page_size should be rejected")


def benchmark(callable_fn, warmup=10, repeat=100):
    for _ in range(warmup):
        callable_fn()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(repeat):
        callable_fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e6 / repeat


def run_performance(batch_size=4, seq_len=8192):
    scores, seq_lens, page_tables = make_inputs([seq_len] * batch_size)
    out_page_indices = torch.empty(
        batch_size, TOPK, dtype=torch.int32, device="cuda"
    )
    out_raw_indices = torch.empty_like(out_page_indices)

    def run_lightop():
        topk_transform_512(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            PAGE_SIZE,
            out_raw_indices,
        )

    def run_reference():
        topk_transform_512_reference(scores, seq_lens, page_tables, PAGE_SIZE)

    reference_us = benchmark(run_reference)
    lightop_us = benchmark(run_lightop)
    logical_bytes = (
        scores.numel() * scores.element_size()
        + seq_lens.numel() * seq_lens.element_size()
        + batch_size * TOPK * page_tables.element_size()
        + out_page_indices.numel() * out_page_indices.element_size()
        + out_raw_indices.numel() * out_raw_indices.element_size()
    )
    effective_gbps = logical_bytes / (lightop_us * 1e-6) / 1e9

    print("\nPerformance (10 warmup, 100 iterations)")
    print(f"shape: scores=[{batch_size}, {seq_len}], dtype=float32")
    print(f"PyTorch reference: {reference_us:.2f} us")
    print(f"LightOp:           {lightop_us:.2f} us")
    print(f"Speedup:           {reference_us / lightop_us:.2f}x")
    print(f"Effective BW:      {effective_gbps:.2f} GB/s")


def test_topk_transform_512():
    assert torch.cuda.is_available(), "CUDA/ROCm device is required"
    torch.manual_seed(2026)

    seq_lens_cases = [
        [0, 1, 127, 511],
        [512, 513, 1024, 4096],
        [777, 2049, 8192],
        [65536, 131072, MAX_CONTEXT_LEN - 1, MAX_CONTEXT_LEN],
    ]
    for seq_lens_host in seq_lens_cases:
        for return_raw_indices in (False, True):
            check_case(seq_lens_host, return_raw_indices)
            print(
                f"PASS seq_lens={seq_lens_host}, "
                f"return_raw_indices={return_raw_indices}"
            )

    check_invalid_page_size()
    print("PASS invalid page_size check")


def test_long_rows_exact_adaptive_sampler():
    if __package__:
        from .test_adaptive_topk import assert_fixed_pairs, fixed_call, fixed_inputs
    else:
        from test_adaptive_topk import assert_fixed_pairs, fixed_call, fixed_inputs

    for length in (131071, 131072, 131073, 262144, 262656, 262657):
        for kind in ("dense", "negative", "zero", "sparse", "narrow",
                     "overflow", "underfill", "special"):
            args, (_, expected_raw) = fixed_inputs(kind, length, TOPK)
            mapped, raw = fixed_call(args, TOPK)
            assert_fixed_pairs(mapped, raw, args, expected_raw)

    # Small-batch retry guard and the DSpark query-row regimes on either side.
    if __package__:
        from .test_adaptive_topk import fixed_reference
    else:
        from test_adaptive_topk import fixed_reference
    generator = torch.Generator().manual_seed(20261028)
    length = 262144
    for rows in (1, 5, 6, 7, 12, 18, 24):
        scores = torch.randn(rows, length, generator=generator)
        lengths = torch.full((rows,), length, dtype=torch.int32)
        pages = torch.arange((length + PAGE_SIZE - 1) // PAGE_SIZE,
                             dtype=torch.int32)[None, :].repeat(rows, 1) * 3 + 17
        _, expected_raw = fixed_reference(scores, lengths, pages, TOPK, PAGE_SIZE)
        args = (scores.cuda(), lengths.cuda(), pages.cuda())
        mapped, raw = fixed_call(args, TOPK)
        assert_fixed_pairs(mapped, raw, args, expected_raw)


def test_long_rows_graph_replay():
    if __package__:
        from .test_adaptive_topk import (
            assert_fixed_pairs, fixed_call, fixed_inputs, fixed_reference,
        )
    else:
        from test_adaptive_topk import (
            assert_fixed_pairs, fixed_call, fixed_inputs, fixed_reference,
        )

    args, _ = fixed_inputs("dense", 262657, TOPK)
    fixed_call(args, TOPK)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mapped, raw = fixed_call(args, TOPK)
    for kind in ("zero", "dense", "overflow", "underfill", "narrow", "special"):
        replacement, (_, expected_raw) = fixed_inputs(kind, 262657, TOPK)
        for dest, source in zip(args, replacement):
            dest.copy_(source)
        graph.replay()
        assert_fixed_pairs(mapped, raw, args, expected_raw)
    args[1].copy_(torch.tensor(
        [131071, 131072, 131073, 262655, 262656, 262657],
        dtype=torch.int32, device="cuda",
    ))
    _, expected_raw = fixed_reference(*(x.cpu() for x in args), TOPK, PAGE_SIZE)
    graph.replay()
    assert_fixed_pairs(mapped, raw, args, expected_raw)


def test_topk_transform_512_candidate_overflow_and_ties():
    from lightop.fuse_topk_transform import topk_transform_ragged_v2

    def ordered_top512_ids(row_scores: torch.Tensor) -> torch.Tensor:
        u32 = row_scores.view(torch.uint32).to(torch.int64)
        ordered = torch.where((u32 & 0x80000000) != 0, (~u32) & 0xFFFFFFFF, u32 | 0x80000000)
        return ordered.argsort(descending=True, stable=True)[:TOPK].int()

    assert torch.cuda.is_available(), "CUDA/ROCm device is required"
    rows, width = 6, 32768
    row_pad = 13
    scores_backing = torch.full((rows, width + row_pad), -50.0, dtype=torch.float32, device="cuda")
    scores = scores_backing[:, :width]
    torch.manual_seed(20261210)
    scores.normal_(-10.0, 1.0)
    # For the aligned first row the proposal samples four consecutive
    # values every 32 columns. Force the other 28 into the candidate set,
    # overflowing the 3072 slots and tying at the selection boundary.
    scores[0].fill_(10.0)
    scores[0].view(-1, 32)[:, :4] = -1.0
    scores[1, 300:900] = float("inf")
    scores[2, :] = 0.0
    scores[2, 1::2] = -0.0
    scores[3, :7000] = torch.linspace(1.0, 100.0, 7000, device="cuda")
    scores[3, 5000:5400] = scores[3, 6500]
    scores[4, ::3] = -float("inf")
    scores[4, 2000:6800:3] = 5.0

    seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    seq_lens[5] = 12345
    pages = torch.arange((width + PAGE_SIZE - 1) // PAGE_SIZE, dtype=torch.int32, device="cuda")
    pages = (pages * 3 + 7).unsqueeze(0).expand(rows, -1).contiguous()

    ref_raw_list = []
    ref_page_list = []
    for r in range(rows):
        ids = ordered_top512_ids(scores[r, : int(seq_lens[r].item())])
        ref_raw_list.append(ids)
        mapped = pages[r, ids.long() // PAGE_SIZE] * PAGE_SIZE + (ids % PAGE_SIZE)
        ref_page_list.append(mapped.int())
    ref_raw_indices = torch.stack(ref_raw_list)
    ref_page_indices = torch.stack(ref_page_list)

    out_page = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
    out_raw = torch.empty_like(out_page)
    topk_transform_512(scores, seq_lens, pages, out_page, PAGE_SIZE, out_raw)
    assert torch.equal(out_page.sort(dim=1).values, ref_page_indices.sort(dim=1).values)
    assert torch.equal(out_raw.sort(dim=1).values, ref_raw_indices.sort(dim=1).values)

    offsets = torch.arange(rows, dtype=torch.int32, device="cuda") * 100000
    starts = torch.tensor([0, 3, 7, 1, 5, 11], dtype=torch.int32, device="cuda")
    rag_lens = torch.tensor([width, width - 19, 8193, 12000, width - 31, 9001], dtype=torch.int32, device="cuda")
    rag_out = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
    topk_transform_ragged_v2(scores, rag_lens, out_offsets=offsets, out_indices=rag_out, row_starts=starts)

    for r in range(rows):
        s = int(starts[r].item())
        l = int(rag_lens[r].item())
        ref_ids = ordered_top512_ids(scores[r, s : s + l]) + offsets[r]
        assert torch.equal(rag_out[r].sort().values, ref_ids.sort().values)


if __name__ == "__main__":
    test_topk_transform_512()
    test_long_rows_exact_adaptive_sampler()
    test_long_rows_graph_replay()
    test_topk_transform_512_candidate_overflow_and_ties()
    run_performance()
    run_performance(batch_size=6, seq_len=131072)
