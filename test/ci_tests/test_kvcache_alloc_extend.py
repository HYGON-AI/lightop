# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exact paged Extend allocation, dynamic lengths and graph replay.

The CPU oracle assigns physical pages independently of the device implementation.
Long chunks, mixed requests, partial pages and 64-bit locations share the existing
public API. Explicit --benchmark measures graph replay per call; importing this
module or collecting pytest tests never starts a performance sweep.

Compare the base and candidate LightOp wheels in separate environments on the
same GPU. Use this same script with identical shape and timing flags:

    <base-python> test/ci_tests/test_kvcache_alloc_extend.py --benchmark --shape 1:32768 --shape 64:4096 --shape 128:64 --output extend-base.json
    <head-python> test/ci_tests/test_kvcache_alloc_extend.py --benchmark --shape 1:32768 --shape 64:4096 --shape 128:64 --baseline-json extend-base.json --output extend-head.json
"""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics

import pytest
import torch


def get_op():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a HIP GPU")
    from lightop.kvcache import hcu_alloc_extend_kernel
    return hcu_alloc_extend_kernel


def make_case(prefixes, extends, page_size):
    assert len(prefixes) == len(extends)
    batch = len(prefixes)
    seq_lens = [p + n for p, n in zip(prefixes, extends)]
    page_counts = [
        (s + page_size - 1) // page_size - (p + page_size - 1) // page_size
        for p, s in zip(prefixes, seq_lens)
    ]
    generator = torch.Generator().manual_seed(42)
    free_pages = torch.randperm(sum(page_counts), generator=generator).long() + 2**33 + 17
    last_locs = [
        (2**35 + i * 11) * page_size + (p - 1) % page_size if p else -1
        for i, p in enumerate(prefixes)
    ]
    parts = []
    cursor = 0
    for p, n, last, pages in zip(prefixes, extends, last_locs, page_counts):
        old_count = min(n, ((p + page_size - 1) // page_size) * page_size - p)
        if old_count:
            parts.append(torch.arange(last + 1, last + 1 + old_count, dtype=torch.int64))
        if n > old_count:
            positions = torch.arange(p + old_count, p + n, dtype=torch.int64)
            indices = cursor + positions // page_size - (p + page_size - 1) // page_size
            parts.append(free_pages[indices] * page_size + positions % page_size)
        cursor += pages
    expected = torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64)
    inputs = [
        torch.tensor(prefixes, dtype=torch.int64, device="cuda"),
        torch.tensor(seq_lens, dtype=torch.int64, device="cuda"),
        torch.tensor(last_locs, dtype=torch.int64, device="cuda"),
        free_pages.cuda(),
    ]
    sentinel = -(2**40)
    storage = torch.full((sum(extends) + 16,), sentinel, device="cuda", dtype=torch.int64)
    output = storage[8:-8]
    return dict(inputs=inputs, output=output, storage=storage, expected=expected,
                batch=batch, page_size=page_size, sentinel=sentinel, guard=8)


def invoke(op, case):
    return op(*case["inputs"], case["output"], case["batch"], case["page_size"])


def check_case(op, case):
    before = [t.cpu().clone() for t in case["inputs"]]
    invoke(op, case)
    torch.cuda.synchronize()
    torch.testing.assert_close(case["output"].cpu(), case["expected"], rtol=0, atol=0)
    guard = case["guard"]
    assert torch.all(case["storage"][:guard] == case["sentinel"])
    assert torch.all(case["storage"][-guard:] == case["sentinel"])
    for actual, expected in zip(case["inputs"], before):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("page_size", [1, 4, 16, 64, 128, 256, 3, 63, 127])
def test_mixed_partial_pages(page_size):
    op = get_op()
    check_case(op, make_case(
        [0, 1, page_size - 1, page_size, page_size + 1, 2**32 + 3],
        [0, 1, page_size + 2, 0, 2 * page_size + 1, 4352], page_size,
    ))


@pytest.mark.parametrize("extend", [
    1, 7, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 4352, 8191, 8192,
    8193, 16384, 28416, 32767, 32768, 32769, 65536, 131072, 262144, 524288, 1048576,
])
def test_dynamic_extend_length(extend):
    op = get_op()
    check_case(op, make_case([131075], [extend], 64))


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 7, 8, 9, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129])
def test_ragged_batch(batch):
    op = get_op()
    prefixes = [0 if i % 5 == 0 else 65536 + (i * 17) % 129 for i in range(batch)]
    extends = [32768 if i == 0 else (0, 1, 63, 64, 4096, 4352, 8193)[i % 7]
               for i in range(batch)]
    check_case(op, make_case(prefixes, extends, 64))


@pytest.mark.parametrize("batch,extend,page_size", [
    (64, 65536, 64), (128, 32768, 64), (64, 131072, 64),
    (128, 65536, 64), (64, 131072, 3),
])
def test_large_output_working_set(batch, extend, page_size):
    op = get_op()
    check_case(op, make_case(
        [65539 + i * 7 for i in range(batch)], [extend] * batch, page_size,
    ))


@pytest.mark.parametrize("page_size", [1, 4, 16, 64, 128, 256, 3, 63, 127])
def test_long_ragged_page_sizes(page_size):
    op = get_op()
    check_case(op, make_case([0, 2**32 + 1, 131], [65539, 0, 28417], page_size))


@pytest.mark.parametrize("prefix", [
    0, 63, 32768, 65536, 131072, 262144, 524288, 1048576, 2**32 + 63,
])
def test_context_prefix(prefix):
    op = get_op()
    check_case(op, make_case([prefix, prefix + 63, prefix + 64], [32768, 4352, 65], 64))


@pytest.mark.parametrize("prefixes", [[], [0], [63, 64, 65]])
def test_empty_extend(prefixes):
    op = get_op()
    check_case(op, make_case(prefixes, [0] * len(prefixes), 64))


@pytest.mark.parametrize("metadata_idx", [0, 1, 2])
def test_extend_rejects_short_metadata(metadata_idx):
    op = get_op()
    case = make_case([1, 65], [1, 1], 64)
    case["inputs"][metadata_idx] = case["inputs"][metadata_idx][:1]
    with pytest.raises(RuntimeError, match="at least bs elements"):
        invoke(op, case)


@pytest.mark.parametrize("tensor_idx", range(5))
def test_extend_rejects_cpu_tensor(tensor_idx):
    op = get_op()
    tensors = [torch.empty(0, dtype=torch.int64, device="cuda") for _ in range(5)]
    tensors[tensor_idx] = tensors[tensor_idx].cpu()
    with pytest.raises(RuntimeError, match="same GPU"):
        op(*tensors, 0, 64)


def test_extend_entirely_in_existing_page():
    op = get_op()
    check_case(op, make_case([1, 65, 131], [3, 7, 9], 64))


@pytest.mark.parametrize("batch", [1, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("extend", [1, 6, 16, 256])
def test_decode_reserve_extend(batch, extend):
    op = get_op()
    check_case(op, make_case(
        [65536 + (0, 1, 255)[i % 3] for i in range(batch)],
        [extend] * batch, 256,
    ))


def test_eight_byte_storage_alignment():
    op = get_op()
    case = make_case([3, 131], [4352, 32769], 64)
    for i, tensor in enumerate(case["inputs"]):
        storage = torch.empty(tensor.numel() + 2, dtype=torch.int64, device="cuda")
        storage[1:-1].copy_(tensor)
        case["inputs"][i] = storage[1:-1]
    storage = torch.full(
        (case["output"].numel() + 2,), case["sentinel"], device="cuda", dtype=torch.int64,
    )
    case.update(storage=storage, output=storage[1:-1], guard=1)
    check_case(op, case)


def test_native_keyword_arguments():
    get_op()
    from lightop import op as native

    def keyword_op(pre, seq, last, free, output, batch, page):
        return native.hcu_alloc_extend_kernel(
            pre_lens_ptr=pre, seq_lens_ptr=seq, last_loc_ptr=last,
            free_page_ptr=free, out_indices=output, bs=batch, page_size=page,
        )

    check_case(keyword_op, make_case([3, 64], [4352, 4096], 64))


def test_non_default_stream():
    op = get_op()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        case = make_case([7, 128], [28416, 4352], 64)
        invoke(op, case)
    stream.synchronize()
    torch.testing.assert_close(case["output"].cpu(), case["expected"], rtol=0, atol=0)


def test_graph_replay_reads_current_metadata():
    op = get_op()
    prefixes, extends = [3, 64, 131], [4096, 4352, 65]
    case = make_case(prefixes, extends, 64)
    for _ in range(3):
        invoke(op, case)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke(op, case)
    for iteration in range(3):
        updated = make_case([p + 64 * iteration for p in prefixes], extends, 64)
        updated["inputs"][2].add_(iteration * 97 * 64)
        updated["inputs"][3].add_(iteration * 97)
        updated["expected"].add_(iteration * 97 * 64)
        for dest, src in zip(case["inputs"], updated["inputs"]):
            dest.copy_(src)
        case["output"].fill_(case["sentinel"])
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            case["output"].cpu(), updated["expected"], rtol=0, atol=0,
        )
        assert torch.all(case["storage"][:8] == case["sentinel"])
        assert torch.all(case["storage"][-8:] == case["sentinel"])


@pytest.mark.parametrize("large_working_set", [False, True])
def test_graph_replay_rebalances_extend_rows(large_working_set):
    op = get_op()
    variants = []
    scenarios = (
        ([131072] * 64, [0] + [131072] * 62 + [262144], [1, 262143] + [131072] * 62)
        if large_working_set else
        ([32768, 4352, 65], [1, 32768, 4416], [0, 65, 37120])
    )
    for iteration, extends in enumerate(scenarios):
        prefixes = ([3 + 64 * iteration + 7 * i for i in range(64)]
                    if large_working_set else [3 + 64 * iteration, 64, 131])
        case = make_case(prefixes, extends, 64)
        case["inputs"][2].add_(iteration * 97 * 64)
        case["inputs"][3].add_(iteration * 97)
        case["expected"].add_(iteration * 97 * 64)
        variants.append(case)
    capacity = max(case["inputs"][3].numel() for case in variants)
    for case in variants:
        pages = case["inputs"][3]
        padded = torch.empty(capacity, dtype=torch.int64, device="cuda")
        padded[:pages.numel()].copy_(pages)
        padded[pages.numel():].fill_(2**33)
        case["inputs"][3] = padded
    captured = variants[0]
    for _ in range(3):
        invoke(op, captured)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke(op, captured)
    for case in variants:
        for dest, src in zip(captured["inputs"], case["inputs"]):
            dest.copy_(src)
        captured["output"].fill_(captured["sentinel"])
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured["output"].cpu(), case["expected"], rtol=0, atol=0)
        assert torch.all(captured["storage"][:8] == captured["sentinel"])
        assert torch.all(captured["storage"][-8:] == captured["sentinel"])


def load_baseline(path, metadata, shapes, page_size, prefix_base):
    baseline = json.loads(path.read_text(encoding="utf-8"))
    comparable = ("torch", "hip", "device", "gfx", "cu", "backend",
                  "warmup", "graph_calls", "samples", "measurement")
    mismatched = [key for key in comparable if baseline["metadata"].get(key) != metadata[key]]
    if mismatched:
        raise ValueError("baseline settings differ: " + ", ".join(mismatched))

    timings = {
        (row["batch"], row["extend"], row["page_size"], row["prefix_base"]): row["p50_us"]
        for row in baseline["rows"]
    }
    current = {(batch, extend, page_size, prefix_base) for batch, extend in shapes}
    if timings.keys() != current or len(timings) != len(baseline["rows"]):
        raise ValueError("baseline must have exactly one result per benchmark shape")
    if any(not 0 < duration < float("inf") for duration in timings.values()):
        raise ValueError("baseline timings must be positive and finite")
    return timings


def benchmark(args):
    # The CPU oracle is outside the timing region; do not oversubscribe the
    # build host while preparing the larger coverage sweep.
    torch.set_num_threads(1)
    op = get_op()
    if args.backend == "triton":
        if args.reference_module is None:
            raise ValueError("--reference-module is required for the Triton baseline")
        if args.page_size & (args.page_size - 1):
            raise ValueError("the Triton reference requires a power-of-two page size")
        spec = importlib.util.spec_from_file_location("kvalloc_triton_reference", args.reference_module)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def op(pre, seq, last, free, output, batch, page):
            module.alloc_extend_kernel[(batch,)](
                pre, seq, last, free, output, 1 << (batch - 1).bit_length(), page,
            )

    lengths = (
        1, 63, 64, 65, 4095, 4096, 4097, 4352, 8191, 8192, 8193,
        16384, 28416, 32767, 32768, 32769, 65536, 131072, 262144, 524288, 1048576,
    )
    shapes = [(batch, length) for batch in (1, 2, 3, 4, 8, 16, 32, 64, 128)
              for length in lengths if batch * length <= 8 * 1048576]
    if args.shape:
        shapes = [tuple(map(int, text.split(":"))) for text in args.shape]
    if any(batch <= 0 or extend <= 0 for batch, extend in shapes):
        raise ValueError("benchmark shapes must have a positive batch and Extend length")
    if len(set(shapes)) != len(shapes):
        raise ValueError("benchmark shapes must be unique")

    import lightop

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = dict(
        torch=torch.__version__, hip=torch.version.hip,
        device=props.name, gfx=props.gcnArchName, cu=props.multi_processor_count,
        lightop=lightop.__file__, native=lightop.op.__file__, backend=args.backend,
        warmup=args.warmup, graph_calls=args.graph_calls, samples=args.samples,
        measurement="synchronized CUDA graph replay / calls per graph",
    )
    baseline = None
    if args.baseline_json:
        baseline = load_baseline(
            args.baseline_json, metadata, shapes, args.page_size, args.prefix_base,
        )
    rows = []
    for batch, extend in shapes:
        case = make_case(
            [args.prefix_base + i * 7 for i in range(batch)],
            [extend] * batch, args.page_size,
        )
        check_case(op, case)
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
        samples = []
        for _ in range(args.samples):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / args.graph_calls)
        median = statistics.median(samples)
        # Output-only effective bandwidth, not measured HBM traffic.
        row = dict(batch=batch, extend=extend, total_tokens=batch * extend,
                   prefix_base=args.prefix_base, page_size=args.page_size, backend=args.backend,
                   mean_us=statistics.mean(samples), p50_us=median,
                   p90_us=sorted(samples)[min(len(samples) - 1, int(len(samples) * 0.9))],
                   min_us=min(samples), max_us=max(samples), samples_us=samples,
                   output_write_GB_s=case["output"].numel() * 8 / median / 1000)
        if baseline is not None:
            base_p50 = baseline[(batch, extend, args.page_size, args.prefix_base)]
            row["baseline_p50_us"] = base_p50
            row["speedup_vs_baseline"] = base_p50 / median
        rows.append(row)
        print(json.dumps(row), flush=True)
        del graph, case
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        result = dict(rows=rows, metadata=metadata)
        if args.baseline_json:
            result["baseline_json"] = str(args.baseline_json)
        path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--backend", choices=["lightop", "triton"], default="lightop")
    parser.add_argument("--reference-module", type=Path)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--prefix-base", type=int, default=65539)
    parser.add_argument("--shape", action="append", help="batch:extend; may be repeated")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--graph-calls", type=int, default=32)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--baseline-json", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.benchmark:
        parser.error("use pytest for correctness, or pass --benchmark explicitly")
    if (args.page_size <= 0 or args.prefix_base < 0 or args.graph_calls <= 0
            or args.samples <= 0 or args.warmup < 0):
        parser.error("page size, graph calls and samples must be positive; prefix and warmup must be nonnegative")
    if args.baseline_json and args.backend != "lightop":
        parser.error("--baseline-json compares the same script run with two LightOp wheels")
    benchmark(args)
