# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stable local-column reference, candidate boundaries and graph contracts."""

import numpy as np
import pytest
import torch

hip = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires HIP"
)


def keys(values, ordered=False):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    sign = np.uint32(1 << 31)
    result = np.where(bits & sign, ~bits, bits ^ sign)
    if not ordered:
        result[values == 0] = sign
        result[np.isnan(values)] = 1
    return result


def reference(scores, lengths, starts, k, ordered=False):
    result = torch.full((len(scores), k), -1, dtype=torch.int32)
    for row, (n, start) in enumerate(zip(lengths.tolist(), starts.tolist())):
        values = scores[row, start : start + n].numpy()
        ids = np.argsort(~keys(values, ordered), kind="stable")[:k]
        result[row, : len(ids)] = torch.from_numpy(np.sort(ids))
    return result


def mapped(raw, pages, requests, size):
    ids = raw.clamp_min(0).long()
    physical = pages[requests.long()[:, None], ids // size]
    return torch.where(
        (raw < 0) | (physical < 0), -1, physical * size + raw.remainder(size)
    )


def inputs():
    n = 65537
    lengths = torch.tensor(
        [0, 17, 2047, 2048, 2049, 6144, 6145, n, n, n, n, n, n, n],
        dtype=torch.int32,
    )
    starts = torch.arange(len(lengths), dtype=torch.int32) % 4
    storage = torch.full((len(lengths), n + 10), torch.inf)
    scores = storage[:, 1 : n + 4]
    rng = torch.Generator().manual_seed(73)
    for i, (length, start) in enumerate(zip(lengths.tolist(), starts.tolist())):
        x = scores[i, start : start + length]
        if 7 <= i <= 10:
            x.zero_()
            if i == 7:
                # Eight complete slices exceed rank 224 but underfill K.
                for j in range(8):
                    base = j * (n - 32) // 127
                    x[base : base + 32] = 1
            else:
                x[: (4097, 6144, 6145)[i - 8]] = 1
        elif i == 11:
            x.copy_(1 + torch.arange(n).remainder(37).float() * 2**-23)
        elif i in (5, 12):
            x.fill_(-0.0)
            x[1::2] = 0.0
            x[::5] = torch.nan
            x[2::7] = -torch.inf
            x[4::113] = torch.inf
        else:
            x.copy_(torch.randn(length, generator=rng).relu())
    return storage, scores, lengths, starts


@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("ordered", [True, False])
def test_cpu_byte_selection(k, ordered):
    """Check the four residual ranks independently against stable sorting."""
    _, scores, lengths, starts = inputs()
    expected = reference(scores, lengths, starts, k, ordered)
    for i, (n, start) in enumerate(zip(lengths.tolist(), starts.tolist())):
        values = keys(scores[i, start : start + n].numpy(), ordered)
        ids = np.arange(n)
        if n > k:
            need = k
            for shift in (24, 16, 8, 0):
                digit = (values[ids] >> shift) & 255
                hist = np.bincount(255 - digit.astype(np.int64), minlength=256)
                total = hist.cumsum()
                bucket = total.searchsorted(need)
                need -= total[bucket] - hist[bucket]
                ids = ids[digit == 255 - bucket]
            winners = np.flatnonzero(values > values[ids[0]])
            ids = np.sort(np.concatenate((winners, ids[:need])))
        np.testing.assert_array_equal(ids, expected[i, : min(k, n)].numpy())
        assert (expected[i, n:] == -1).all()


def test_cpu_page_slots_and_special_values():
    x = torch.tensor([[torch.nan, -0.0, 0.0, -torch.inf, torch.inf, torch.nan]])
    args = (x, torch.tensor([6]), torch.tensor([0]))
    assert reference(*args, 2).tolist() == [[1, 4]]
    assert reference(*args, 4).tolist() == [[1, 2, 3, 4]]
    assert reference(*args, 5).tolist() == [[0, 1, 2, 3, 4]]
    assert reference(*args, 2, ordered=True).tolist() == [[0, 5]]
    ids = torch.tensor([[0, 63, 64, 129, -1]])
    pages = torch.tensor([[9, 8, 7], [3, -1, 0]])
    assert mapped(ids, pages, torch.tensor([1]), 64).tolist() == [[192, 255, -1, 1, -1]]


def reserve(scores):
    import lightop

    return torch.empty(
        lightop.topk2048_workspace_size(*scores.shape),
        device=scores.device,
        dtype=torch.uint8,
    )


@hip
@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("size", [1, 64, 128])
def test_paged_v2(k, size):
    import lightop

    storage, scores, lengths, starts = inputs()
    gpu = storage.cuda()[:, 1 : scores.shape[1] + 1]
    assert gpu.stride(0) % 4 and gpu.data_ptr() % 16
    cols = (scores.shape[1] + size - 1) // size
    pages = torch.arange(3 * (cols + 3), dtype=torch.int32).view(3, -1).flip(1)
    pages[:, 1] = -1
    requests = torch.arange(len(scores), dtype=torch.int32).remainder(3).flip(0)
    expected = reference(scores, lengths, starts, k)
    out = torch.empty((len(scores), k), device="cuda", dtype=torch.int32)
    raw = torch.empty_like(out)
    lightop.topk_transform_paged_v2(
        gpu,
        lengths.cuda(),
        pages.cuda()[:, :cols],
        out,
        size,
        None,
        raw,
        row_starts=starts.cuda(),
        request_indices=requests.cuda(),
    )
    assert torch.equal(raw.cpu(), expected)
    assert torch.equal(out.cpu(), mapped(expected, pages, requests, size))
    if size == 1:
        out.fill_(-77)
        raw.fill_(-77)
        lightop.topk_transform_paged_v2(
            gpu, lengths.cuda(), None, out, 1, None, raw, row_starts=starts.cuda()
        )
        assert torch.equal(out.cpu(), expected)
        assert torch.equal(raw.cpu(), expected)
        local = lightop.fast_topk_v2(gpu, lengths.cuda(), k, starts.cuda())
        assert torch.equal(local.cpu(), expected)


@hip
def test_candidate_counts_and_offsets():
    import lightop

    storage, scores, lengths, starts = inputs()
    gpu = storage.cuda()[:, 1 : scores.shape[1] + 1]
    offsets = torch.arange(len(scores), dtype=torch.int32) * scores.shape[1]
    out = torch.empty((len(scores), 2048), device="cuda", dtype=torch.int32)
    raw = torch.empty_like(out)
    counts = torch.empty_like(lengths, device="cuda")
    ws = reserve(gpu)
    lightop.topk_transform_2048(
        gpu,
        lengths.cuda(),
        row_starts=starts.cuda(),
        out_indices=out,
        out_offsets=offsets.cuda(),
        out_raw_indices=raw,
        counts=counts,
        workspace=ws,
    )
    assert counts[7:12].tolist() == [256, 4097, 6144, 6145, 65537]
    expected = reference(scores, lengths, starts, 2048)
    assert torch.equal(raw.cpu(), expected)
    assert torch.equal(
        out.cpu(), torch.where(expected < 0, -1, expected + offsets[:, None])
    )
    lightop.topk_transform_ragged_v2(
        gpu,
        lengths.cuda(),
        out_offsets=offsets.cuda(),
        out_indices=out,
        row_starts=starts.cuda(),
        workspace=ws,
    )
    expected = reference(scores, lengths, starts, 2048, ordered=True)
    assert torch.equal(
        out.cpu(), torch.where(expected < 0, -1, expected + offsets[:, None])
    )
    torch.testing.assert_close(gpu.cpu(), scores, equal_nan=True)


@hip
@pytest.mark.parametrize("width", [0, 2048, 6144, 8193])
def test_packed_queries_and_empty_pages(width):
    import lightop

    row = torch.arange(width, device="cuda", dtype=torch.float32)
    scores = row.repeat(3, 1)
    lengths = torch.tensor([width, width // 2, 0], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 0, 1, 3], device="cuda", dtype=torch.int32)
    pages = torch.arange(3 * width, device="cuda", dtype=torch.int32).reshape(3, width)
    out = torch.empty((3, 2048), device="cuda", dtype=torch.int32)
    lightop.topk_transform_paged_v2(scores, lengths, pages, out, 1, cu_seqlens_q=cu)
    expected = reference(
        scores.cpu(), lengths.cpu(), torch.zeros(3, dtype=torch.int32), 2048
    )
    expected = torch.where(
        expected < 0, -1, expected + torch.tensor([[1], [2], [2]]) * width
    )
    assert torch.equal(out.cpu(), expected)
    result = lightop.fast_topk_transform_fused(
        row.expand(3, -1), lengths, pages, cu, 2048
    )
    assert torch.equal(result.cpu().sort(1).values, expected.sort(1).values)
    lightop.topk_transform_paged_v2(scores, lengths.zero_(), pages[:, :0], out, 1)
    assert (out == -1).all()


@hip
@pytest.mark.parametrize(
    "target",
    [
        "scores",
        "lengths",
        "out_indices",
        "out_raw_indices",
        "counts",
        "row_starts",
        "out_offsets",
        "page_tables",
        "request_indices",
        "cu_seqlens_q",
    ],
)
def test_workspace_overlap(target):
    import lightop

    scores = torch.empty((2, 8193), device="cuda")
    lengths = torch.zeros(2, dtype=torch.int32, device="cuda")
    ws = reserve(scores)
    out = torch.empty((2, 2048), dtype=torch.int32, device="cuda")
    args = {"scores": scores, "seq_lens": lengths, "out_indices": out, "workspace": ws}
    if target in ("page_tables", "request_indices", "cu_seqlens_q"):
        args["page_tables"] = out.clone()
    # Different base pointers, with the overlapped view starting inside ws.
    view = ws[8:].view(torch.int32)
    if target == "scores":
        args[target] = view[: scores.numel()].view(torch.float32).view_as(scores)
    elif target in ("page_tables", "out_indices", "out_raw_indices"):
        args[target] = view[: out.numel()].view_as(out)
    else:
        args["seq_lens" if target == "lengths" else target] = view[
            : 3 if target == "cu_seqlens_q" else 2
        ]
    with pytest.raises(RuntimeError, match="overlap"):
        lightop.topk_transform_2048(**args)


@hip
def test_invalid_buffers():
    import lightop

    scores = torch.zeros((2, 7001), device="cuda")
    lengths = torch.zeros(2, dtype=torch.int32, device="cuda")
    out = torch.empty((2, 2049), dtype=torch.int32, device="cuda").flatten()
    ws = reserve(scores)
    for bad in (
        ws[:-1],
        torch.empty(ws.numel() + 1, dtype=torch.uint8, device="cuda")[1:],
    ):
        with pytest.raises(RuntimeError, match="workspace"):
            lightop.topk_transform_2048(
                scores, lengths, out_indices=out[:-2].view(2, -1), workspace=bad
            )
    with pytest.raises(RuntimeError, match="overlap"):
        lightop.topk_transform_2048(
            scores,
            lengths,
            out_indices=out[:-2].view(2, -1),
            out_raw_indices=out[2:].view(2, -1),
            workspace=ws,
        )


@hip
def test_cold_long_graph_requires_workspace():
    import lightop

    scores = torch.zeros((1, 6145), device="cuda")
    lengths = torch.full((1,), 6145, dtype=torch.int32, device="cuda")
    out = torch.empty((1, 2048), dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.fill_(-1)  # Keep the capture nonempty even when launch is rejected.
        with pytest.raises(RuntimeError, match="workspace.*topk2048_workspace_size"):
            lightop.fast_topk_v2(scores, lengths, 2048, out_indices=out)


@hip
def test_concurrent_graph_replay():
    import lightop

    width = 131075
    graphs = []
    for paged in (False, True):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            scores = torch.zeros((2, width), device="cuda")
            lengths = torch.full((2,), width, dtype=torch.int32, device="cuda")
            out = torch.empty((2, 2048), dtype=torch.int32, device="cuda")
            offsets = torch.tensor([0, width], dtype=torch.int32, device="cuda")
            pages = torch.arange(2 * width, dtype=torch.int32, device="cuda").view(
                2, width
            )
            ws = reserve(scores)
            if paged:
                op = lightop.topk_transform_paged_v2
                args, kwargs = (scores, lengths, pages, out, 1), {}
            else:
                op = lightop.topk_transform_ragged_v2
                args, kwargs = (
                    (scores, lengths),
                    {"out_indices": out, "out_offsets": offsets},
                )
            op(*args, **kwargs, workspace=ws)
            graph = torch.cuda.CUDAGraph()
            # Capture setup itself can allocate graph state. Measure only the
            # operator, including any temporary allocations freed before return.
            with torch.cuda.graph(graph, stream=stream):
                allocated = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
                op(*args, **kwargs, workspace=ws)
                after = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            assert after == allocated
            # Retain all storage referenced by both graphs until replay finishes.
            graphs.append((stream, graph, scores, lengths, out, offsets, pages, ws))

    for step in range(4):
        checks = []
        for j, (stream, graph, scores, lengths, out, offsets, pages, ws) in enumerate(
            graphs
        ):
            with torch.cuda.stream(stream):
                n = [width, 17, width - 2, 0][(step + j) % 4]
                x = torch.arange(width, dtype=torch.float32).repeat(2, 1)
                if (step + j) % 2:
                    x.neg_()
                if step == 2:
                    x.zero_()
                lens = torch.tensor([n, width - step], dtype=torch.int32)
                scores.copy_(x)
                lengths.copy_(lens)
                out.fill_(-77)
                # Two rows of 6144 key/ID pairs precede internal counts.
                counts = ws.view(torch.int32)[2 * 6144 * 2 :][:2]
                counts.fill_(-1)
                graph.replay()
                checks.append((stream, out, x, lens, counts))
        for stream, out, x, lens, counts in checks:
            stream.synchronize()
            # Row 1 is always long. Direct selection would leave the
            # workspace untouched or report the full window length.
            if step == 2:
                assert counts[1].item() == lens[1].item()
            else:
                assert 2048 <= counts[1].item() <= 6144
            ids = reference(x, lens, torch.zeros_like(lens), 2048)
            expected = torch.where(ids < 0, -1, ids + torch.tensor([[0], [width]]))
            assert torch.equal(out.cpu(), expected)


@hip
@pytest.mark.parametrize("width", [131072, 262144])
def test_recent_scores_and_ties(width):
    import lightop

    x = torch.zeros((4, width), device="cuda")
    x[0] = torch.arange(width, device="cuda", dtype=torch.float32)
    x[1, -4096:] = torch.arange(1, 4097, device="cuda", dtype=torch.float32)
    x[3, :4096] = 1
    lengths = torch.full((4,), width, device="cuda", dtype=torch.int32)
    out = torch.empty((4, 2048), device="cuda", dtype=torch.int32)
    counts = torch.full_like(lengths, -1)
    lightop.topk_transform_2048(
        x, lengths, out_indices=out, workspace=reserve(x), counts=counts
    )
    assert all(2048 <= n <= 6144 for n in counts.tolist()[:2]), counts
    assert counts[2:].tolist() == [width, 4096]
    first = torch.arange(2048, device="cuda", dtype=torch.int32)
    assert torch.equal(out[:2], (first + width - 2048).expand(2, -1))
    assert torch.equal(out[2:], first.expand(2, -1))


@hip
@pytest.mark.parametrize("entry", ["paged", "local", "ragged", "plain", "transform"])
@pytest.mark.parametrize(
    "rows,width,segmented",
    [
        (2, 4099, False),
        (2, 6144, False),
        (2, 6145, False),
        (2, 65537, False),
        (2, 131071, False),
        (128, 131072, True),
        (129, 131072, False),
        (129, 262144, True),
    ],
)
def test_kernel_dispatch(entry, rows, width, segmented):
    import lightop

    scores = torch.zeros((rows, width), device="cuda")
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    out = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)
    ws = reserve(scores)
    pages = None
    if entry == "paged":
        pages = torch.arange(width, device="cuda", dtype=torch.int32).repeat(rows, 1)
    offsets = torch.zeros_like(lengths)

    def launch():
        if entry in ("paged", "local"):
            lightop.topk_transform_paged_v2(
                scores, lengths, pages, out, 1, workspace=ws
            )
        elif entry == "ragged":
            lightop.topk_transform_ragged_v2(
                scores, lengths, out_offsets=offsets, out_indices=out, workspace=ws
            )
        elif entry == "plain":
            lightop.fast_topk_v2(scores, lengths, 2048, out_indices=out, workspace=ws)
        else:
            lightop.topk_transform_2048(scores, lengths, out_indices=out, workspace=ws)

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    first = torch.arange(2048, device="cuda", dtype=torch.int32).expand(rows, -1)
    for replay in (False, True):
        scores.zero_()
        if replay:
            scores[:, -4096:] = 1
        out.fill_(-77)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            if replay:
                graph.replay()
            else:
                launch()
            torch.cuda.synchronize()
        names = [
            e.name
            for e in prof.events()
            if e.device_type != torch.autograd.DeviceType.CPU
        ]
        collect = [name for name in names if "topk2048_collect" in name]
        assert sum("topk2048_radix" in name for name in names) == (
            6 if segmented else 0
        ), names
        direct = width <= 6144
        assert len(collect) == 1, names
        assert ("<true>" if direct else "<false>") in collect[0], names
        assert sum("topk2048_filter" in name for name in names) == int(not direct), (
            names
        )
        assert not any("adaptive_topk_kernel" in name for name in names)
        expected = first + (width - 4096) if replay else first
        assert torch.equal(out, expected)


@hip
@pytest.mark.parametrize("ordered", [False, True])
def test_segmented_radix(ordered):
    import lightop

    width = 131075
    x = torch.zeros((5, width), dtype=torch.float32)
    # Force both a narrowed shortlist and a final-byte tie. The midpoint
    # deliberately misses the cutoff. Include the lowest ordered FP32 key.
    for j in range(10):
        base = j * (width - 32) // 127 + 32
        x[0, base : base + 500] = torch.arange(500) + 1
    x[0, width // 2] = -1
    x[1].view(torch.int32).fill_(0x3F800000)
    x[1].view(torch.int32)[1::3].add_(1)
    x[1, 1 + (width - 1) // 2] = 0
    x[2].view(torch.int32).fill_(-1)
    x[2, 2 + (width - 2) // 2] = torch.inf
    x[3, ::2] = -0.0
    x[3, ::7] = torch.nan
    x[3, ::11] = -torch.inf
    x[4, -512:] = torch.inf
    lengths = torch.tensor(
        [width, width - 1, width - 2, width - 3, 17], dtype=torch.int32
    )
    starts = torch.arange(5, dtype=torch.int32) % 4
    gpu = x.cuda()
    out = torch.empty((len(x), 2048), dtype=torch.int32, device="cuda")
    ws = torch.empty(
        lightop.topk2048_workspace_size(129, width), dtype=torch.uint8, device="cuda"
    )
    assert ws.numel() >= lightop.topk2048_workspace_size(128, width)
    lightop.op.topk_transform_v2_interface(
        gpu, lengths.cuda(), out, starts=starts.cuda(), workspace=ws, ordered=ordered
    )
    assert torch.equal(out.cpu(), reference(x, lengths, starts, 2048, ordered))
