# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level benchmark: split-K LightOp kernel vs Triton prefill projection.

python test/benchmarks/benchmark_hc_parts_project.py --m 4096 8192 16384
"""

import argparse
import json
import statistics

import torch

import lightop
from lightop.hc_parts_project import hc_parts_project

HC, K, N = 4, 20480, 24
ITERS, RMS_EPS, HC_EPS = 20, 1e-6, 1e-6


def _time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(3):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters * 1000.0)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", nargs="+", type=int, default=[4096, 8192, 16384])
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-output", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    weight = torch.randn(N, K, device="cuda", dtype=torch.float32) / (K**0.5)
    parts = lightop.split_bf16_hc_weight(weight)
    scale = torch.tensor([0.3, 0.3, 0.3], device="cuda", dtype=torch.float32)
    base = torch.randn(N, device="cuda", dtype=torch.float32) * 0.1

    rows = []
    print(f"{'M':>7} {'lightop us':>12} {'triton us':>10} {'speedup':>8}")
    for m in args.m:
        x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
        t_ref = _time(
            lambda: lightop.hc_mix_stats_sinkhorn_bf16x3(
                x, parts, scale, base, ITERS, RMS_EPS, HC_EPS
            ),
            args.warmup,
            args.iters,
        )
        t_new = _time(
            lambda: hc_parts_project(x, parts, scale, base, ITERS, RMS_EPS, HC_EPS),
            args.warmup,
            args.iters,
        )
        rows.append(
            {"m": m, "lightop_us": t_ref, "triton_us": t_new, "speedup": t_ref / t_new}
        )
        print(f"{m:>7} {t_ref:>12.1f} {t_new:>10.1f} {t_ref / t_new:>7.2f}x")

    if args.json_output:
        with open(args.json_output, "w", encoding="utf-8") as fh:
            json.dump({"arch": lightop.gfx, "rows": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
