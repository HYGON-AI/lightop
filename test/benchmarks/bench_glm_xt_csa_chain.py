# SPDX-License-Identifier: Apache-2.0
"""Single-device hot graph latency, optionally against a compatible reference."""

import argparse
import importlib
import math
import statistics

import torch

from lightop.attention import CsaChainIndex, CsaChainQueries, try_glm_xt_csa_chain_


def workload(batch):
    t, d, i, h, page = 4, 512, 128, 64, 32
    n = batch * t

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    def branch(width):
        return (
            rand(n, 4 * width),
            rand(2 * batch + 1, 3, 4 * width),
            rand(4, width, dtype=torch.float32),
            rand(width, dtype=torch.float32),
        )

    x, ring, ape, w = branch(d)
    src, state, pos, iw = branch(i)
    slots = torch.arange(1, batch + 1, device="cuda")
    prefix = torch.full_like(slots, 100348)
    loc = torch.arange(4, n + 4, device="cuda")
    q, weights = rand(n, h, i), rand(n, h)
    args = (x, ring, ape, w, 1e-6, slots, prefix, loc)

    def make(op):
        pages = torch.zeros(2, page * (i + 4), device="cuda", dtype=torch.uint8)
        query = CsaChainQueries(
            q,
            weights,
            0.01953125,
            torch.empty_like(q, dtype=torch.float8_e4m3fn),
            torch.empty_like(weights, dtype=torch.float32),
        )
        index = CsaChainIndex(
            src, state, pos, iw, 1e-6, pages, torch.empty_like(src), query
        )
        opts = dict(
            chain_len=t,
            write_ring=False,
            index=index,
            stash=torch.empty_like(x),
            cache=x.new_zeros((n + 4, d)),
            raw_out=x.new_empty((n, 3, d)),
            round_cache_to_input=True,
        )

        def run():
            if op(*args, **opts) is False:
                raise RuntimeError(f"Unsupported inputs for {op.__name__}")

        return run, (
            opts["cache"],
            opts["raw_out"],
            opts["stash"],
            index.stash,
            pages,
            query.output,
            query.votes,
        )

    return make


def measure(batch, ops):
    make = workload(batch)
    # Keep all inputs, outputs and launch closures alive through replay.
    jobs = {name: make(fn) for name, fn in ops}
    graphs = {}
    for name, (fn, _) in jobs.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(8):
                fn()
        graph.replay()
        graphs[name] = graph

    if "ref" in jobs:
        for a, b in zip(jobs["ref"][1], jobs["hip"][1]):
            if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise AssertionError(f"byte mismatch for B={batch}, shape={a.shape}")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in graphs}
    for step in range(37):
        for name in reversed(graphs) if step % 2 else graphs:
            graph = graphs[name]
            graph.replay()
            start.record()
            for _ in range(6):
                graph.replay()
            end.record()
            end.synchronize()
            if step >= 6:
                samples[name].append(start.elapsed_time(end) * 1000 / 48)
    return {name: statistics.median(v) for name, v in samples.items()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", help="Optional module:callable with the same input contract"
    )
    ref = parser.parse_args().reference
    ops = [("hip", try_glm_xt_csa_chain_)]
    if ref:
        module, name = ref.split(":")
        ops.append(("ref", getattr(importlib.import_module(module), name)))
    results = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in (451, 959):
            torch.manual_seed(seed)
            for batch in range(1, 5) if seed == 451 else range(4, 0, -1):
                results.setdefault(batch, []).append(measure(batch, ops))
            ops.reverse()
    for b, (a, c) in results.items():
        times = {k: math.sqrt(a[k] * c[k]) for k in a}
        print(f"B={b} us={times}", end="")
        if ref:
            print(
                f" reduction={1 - times['hip'] / times['ref']:.2%} bytes_equal=True",
                end="",
            )
        print()


if __name__ == "__main__":
    main()
