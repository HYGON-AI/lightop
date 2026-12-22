# SPDX-License-Identifier: Apache-2.0
"""Single-card decode. Use --sweep for all validated variants."""

import argparse
import csv
import statistics
from functools import partial

import torch
from lightop.attention import paged_mqa_logits
from lightop.attention.ihc import ihc_clamp_table, ihc_pack_gate, ihc_post, ihc_post_pre
from lightop.attention.topk_mla import topk_prepare_mla


def measure(name, functions, writer):
    graphs, results, samples = {}, {}, {}
    for key, fn in functions.items():
        for _ in range(50):
            fn()
        graphs[key] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[key], stream=torch.cuda.current_stream()):
            for _ in range(100):
                results[key] = fn()
        for _ in range(3):
            graphs[key].replay()
        samples[key] = []
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for cycle in range(5):
        for step, key in enumerate([*functions, *reversed(functions)]):
            begin.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            us = begin.elapsed_time(end) * 10
            samples[key].append(us)
            writer.writerow((name, key, cycle, step, us))
    print(name, {k: round(statistics.median(v), 4) for k, v in samples.items()}, flush=True)


def main(writer, sweep):
    gen = torch.Generator().manual_seed(20260922)

    def normal(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    pos = torch.arange(131072, 131078, dtype=torch.int32).repeat(8, 1).cuda()
    lens = ((pos + 1) // 2).flatten()
    origins = pos[:, 0].contiguous() - 2
    pages = torch.randperm(8200, generator=gen, dtype=torch.int32).view(8, 1025)
    fp8 = torch.float8_e4m3fn
    query = normal(8, 6, 64, 128).to(fp8)
    weight = torch.randn((48, 64), generator=gen)
    keys = normal(8200, 64, 128).float()
    scale = keys.abs().amax(-1).clamp_min(1e-4) / 448
    k = (keys / scale[..., None]).to(fp8)
    cache = torch.cat((k.view(torch.uint8).flatten(1), scale.view(torch.uint8)), 1)
    score = partial(
        paged_mqa_logits,
        query.cuda(),
        cache.view(8200, 64, 1, 132).cuda(),
        weight.cuda(),
        lens,
        pages.cuda(),
        None,
        65600,
        clean_logits=True,
    )
    scores = score()
    q = normal(8, 6, 16, 512).cuda()
    variants = range(4) if sweep else (0, 3)
    ref = scores.cpu().argsort(descending=True, stable=True)[:, :1024].int()
    for v in variants:
        chosen, _, _, _, counts = topk_prepare_mla(scores, lens, q, pos, origins, variant=v)
        torch.testing.assert_close(chosen.cpu(), ref, rtol=0, atol=0)
    print("pool counts", counts.cpu().tolist(), flush=True)
    measure(
        "topk",
        {v: partial(topk_prepare_mla, scores, lens, q, pos, origins, variant=v) for v in variants},
        writer,
    )
    measure(
        "fp8_topk",
        {
            v: lambda v=v: topk_prepare_mla(score(), lens, q, pos, origins, variant=v)
            for v in (0, 3)
        },
        writer,
    )

    x, r = normal(48, 7168).cuda(), normal(48, 4, 7168).cuda()
    g = torch.randn((48, 4, 1), generator=gen).cuda()
    packed = ihc_pack_gate((normal(8, 28672).float() * 0.005).cuda())
    scale, base = torch.ones(2, device=x.device), torch.zeros(8, device=x.device)
    lut = ihc_clamp_table(x.device)
    for name, table in [("plain", None), ("clamp", lut)]:
        configs = [
            (128, 2048),
            (256, 1024),
            (256, 2048),
            (128, 1024),
            (512, 1024),
            (512, 2048),
            (64, 2048),
        ]
        configs = (configs if sweep else configs[:1]) + [(None, 1024)]
        measure(
            name + "_post_pre",
            {
                f"{s}_{b}": partial(
                    ihc_post_pre, x, r, g, packed, scale, base, table=table, split=s, block=b
                )
                for s, b in configs
            },
            writer,
        )
        opts = [(1024, False), (512, False), (256, True)]
        if table is not None:
            opts += [(1024, True), (512, True)]
        if not sweep:
            opts = opts[:2]
        measure(
            name + "_post",
            {
                f"{w}_{int(k)}": partial(ihc_post, x, r, g, table=table, width=w, masked=k)
                for w, k in opts
            },
            writer,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--out", default="decode_ops.csv")
    args = parser.parse_args()
    print(torch.cuda.get_device_properties(0))
    with open(args.out, "w", newline="") as file, torch.cuda.stream(torch.cuda.Stream()):
        log = csv.writer(file)
        log.writerow(["case", "variant", "cycle", "step", "us"])
        main(log, args.sweep)
