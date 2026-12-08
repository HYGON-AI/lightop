# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exact append allocation, mixed metadata types, page boundaries and replay.

The independent CPU oracle consumes free pages in request order. No SGLang
dependency: callers own input/output buffers and free-list accounting.
Run this file with --benchmark to time graph replay outside pytest.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import pytest
import torch


def get_op():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a HIP GPU")
    from lightop.kvcache import hcu_alloc_decode_kernel
    return hcu_alloc_decode_kernel


def make_case(batch, page, seq_dtype, last_dtype):
    pre = [(0, 1, page - 1, page, page + 1, 65536, 1048576)[i % 7]
           for i in range(batch)]
    last = [(10000 + i) * page + (p - 1) % page if p else -1
            for i, p in enumerate(pre)]
    pages = torch.arange(100000, 100000 + batch, dtype=torch.int64)
    expected, used = [], 0
    for p, loc in zip(pre, last):
        if p % page == 0:
            expected.append(int(pages[used]) * page)
            used += 1
        else:
            expected.append(loc + 1)
    storage = torch.full((batch + 2,), -99, dtype=torch.int64, device="cuda")
    return dict(seq=torch.tensor([p + 1 for p in pre], dtype=seq_dtype, device="cuda"),
                last=torch.tensor(last, dtype=last_dtype, device="cuda"),
                pages=pages.cuda(), out=storage[1:-1], storage=storage,
                expected=torch.tensor(expected, dtype=torch.int64), batch=batch, page=page)


def invoke(op, c):
    return op(c['seq'], c['last'], c['pages'], c['out'], c['batch'], c['page'])


@pytest.mark.parametrize("batch", [0, 1, 7, 8, 16, 32, 63, 64, 65, 127, 128, 255, 256, 257, 1025])
@pytest.mark.parametrize("page", [1, 3, 64, 256])
@pytest.mark.parametrize("seq_dtype,last_dtype", [
    (torch.int32, torch.int32), (torch.int32, torch.int64),
    (torch.int64, torch.int32), (torch.int64, torch.int64),
])
def test_decode_exact(batch, page, seq_dtype, last_dtype):
    op = get_op();c = make_case(batch, page, seq_dtype, last_dtype)
    snapshots = [c[k].clone() for k in ['seq', 'last', 'pages']]
    invoke(op, c);torch.cuda.synchronize()
    torch.testing.assert_close(c['out'].cpu(), c['expected'], rtol=0, atol=0)
    assert c['storage'][0].item() == c['storage'][-1].item() == -99
    for key, old in zip(['seq', 'last', 'pages'], snapshots):
        torch.testing.assert_close(c[key], old, rtol=0, atol=0)


def test_decode_int64_locations():
    op = get_op();c = make_case(4, 256, torch.int64, torch.int64)
    c['last'].add_(2**40);c['pages'].add_(2**32)
    c['expected'].add_(2**40)
    invoke(op, c);torch.cuda.synchronize()
    torch.testing.assert_close(c['out'].cpu(), c['expected'], rtol=0, atol=0)


def test_decode_empty_free_list():
    op = get_op();c = make_case(8, 256, torch.int64, torch.int64)
    c['seq'].fill_(2);c['last'].fill_(256);c['pages'] = c['pages'][:0]
    invoke(op, c);torch.cuda.synchronize()
    assert torch.all(c['out'] == 257)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("seq", lambda tensor: tensor.to(torch.float32)),
        ("last", lambda tensor: tensor.repeat_interleave(2)[::2]),
        ("seq", lambda tensor: tensor[:-1]),
        ("out", lambda tensor: tensor[:-1]),
    ],
    ids=["invalid-dtype", "noncontiguous", "short-metadata", "short-output"],
)
def test_decode_rejects_invalid_tensor(field, invalid):
    op = get_op()
    case = make_case(7, 64, torch.int32, torch.int64)
    case[field] = invalid(case[field])
    with pytest.raises(RuntimeError):
        invoke(op, case)
    assert torch.all(case["storage"] == -99)


def test_decode_rejects_cpu_metadata():
    op = get_op()
    case = make_case(0, 64, torch.int32, torch.int64)
    case["last"] = case["last"].cpu()
    with pytest.raises(RuntimeError):
        invoke(op, case)


def test_decode_native_keyword_arguments():
    get_op()
    from lightop import op as native

    case = make_case(65, 64, torch.int64, torch.int32)
    native.hcu_alloc_decode_kernel(
        seq_lens_ptr=case["seq"],
        last_loc_ptr=case["last"],
        free_page_ptr=case["pages"],
        out_indices=case["out"],
        bs=case["batch"],
        page_size=case["page"],
    )
    torch.testing.assert_close(case["out"].cpu(), case["expected"], rtol=0, atol=0)


def test_decode_stream_and_replay():
    op = get_op();c = make_case(128, 256, torch.int64, torch.int64)
    stream = torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        invoke(op, c)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):invoke(op, c)
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(c['out'].cpu(), c['expected'], rtol=0, atol=0)
    # Input values change in-place without recapturing the graph.
    c['seq'].fill_(2);c['last'].fill_(256)
    graph.replay();torch.cuda.synchronize()
    assert torch.all(c['out'] == 257)


def benchmark(args):
    op = get_op()
    seq_dtype = getattr(torch, args.seq_dtype)
    last_dtype = getattr(torch, args.last_dtype)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    rows = []
    for batch in args.batch:
        case = make_case(batch, args.page_size, seq_dtype, last_dtype)
        invoke(op, case)
        torch.testing.assert_close(case["out"].cpu(), case["expected"], rtol=0, atol=0)
        for _ in range(args.warmup):
            invoke(op, case)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.graph_calls):
                invoke(op, case)
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(args.samples):
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / args.graph_calls)

        median = statistics.median(samples)
        row = dict(
            batch=batch,
            p50_us=median,
            p90_us=sorted(samples)[math.ceil(0.9 * len(samples)) - 1],
            slots_per_second=batch * 1e6 / median,
            samples_us=samples,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)

    if args.output:
        from lightop import op as native

        args.output.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(
            torch=torch.__version__, hip=torch.version.hip,
            device=props.name, gfx=props.gcnArchName, cu=props.multi_processor_count,
            native=native.__file__, page_size=args.page_size,
            seq_dtype=args.seq_dtype, last_dtype=args.last_dtype,
            warmup=args.warmup, graph_calls=args.graph_calls, samples=args.samples,
            measurement="synchronized CUDA graph replay / calls per graph",
        )
        args.output.write_text(json.dumps(dict(metadata=metadata, rows=rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--batch", nargs="+", type=int,
                        default=[1, 8, 16, 32, 63, 64, 65, 128, 256, 257, 1025])
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--seq-dtype", choices=["int32", "int64"], default="int64")
    parser.add_argument("--last-dtype", choices=["int32", "int64"], default="int32")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--graph-calls", type=int, default=32)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.benchmark:
        parser.error("use pytest for correctness, or pass --benchmark explicitly")
    if min(*args.batch, args.page_size, args.graph_calls, args.samples) <= 0 or args.warmup < 0:
        parser.error("batch, page size, graph calls and samples must be positive; warmup must be nonnegative")
    if not torch.cuda.is_available() or torch.version.hip is None:
        parser.error("benchmark requires a HIP GPU")
    benchmark(args)
