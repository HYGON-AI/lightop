# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in SiTU + per-token FP8 quant microbenchmark; no serving framework.

Compares the EP masked operator against an independent PyTorch reference and a
contiguous call. Correctness is checked before timing. Shapes follow Kimi-K3
decode/prefill buffers: experts=28, hidden=3072, token capacity 4096, with
valid rows clustered in a few experts (decode) or filling the buffer (full).

Run from the repository root after building/installing LightOp, e.g.::

    python3 test/benchmarks/benchmark_situ_fp8_quant.py --capacities 512 4096 \
        --output /tmp/situ-fp8-quant.json

Timing uses CUDA events around repeated calls on persistent buffers; the
reference, allocation and correctness checks are outside the timed region.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

import lightop
from lightop import op
from lightop.activation import (
    fuse_situ_mul_fp8_quant,
    fuse_situ_mul_fp8_quant_ep,
)


def check_ep(x, counts, out, scales, fp8type, beta, linear_beta):
    y = reference_activation(x, beta, linear_beta, None)
    ref_q, ref_scale = reference_fp8(y, fp8type)
    live = torch.arange(x.shape[1], device=x.device) < counts.view(-1, 1)
    torch.testing.assert_close(scales[live], ref_scale[live], rtol=1e-4, atol=1e-7)
    deq = (out.float() * scales)[live]
    step = 0.125 if fp8type == 0 else 0.25
    tol = ref_scale[live] * 2.0 + ref_q[live].abs() * step
    assert ((deq - ref_q[live]).abs() <= tol).all().item()


def reference_activation(x, beta, linear_beta, limit):
    xf = x.float()
    hidden = xf.shape[-1] // 2
    gate, up = xf[..., :hidden], xf[..., hidden:]
    if limit is not None and limit > 0:
        gate = gate.clamp(-limit, limit)
        up = up.clamp(-limit, limit)
    return beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * linear_beta * torch.tanh(up / linear_beta)


def reference_fp8(y, fp8type):
    fp8_max = 448.0 if fp8type == 0 else 57344.0
    scale = (y.abs().amax(-1, keepdim=True) / fp8_max).clamp_min(1.0 / (fp8_max * 512.0))
    dtype = torch.float8_e4m3fn if fp8type == 0 else torch.float8_e5m2
    q = (y / scale).to(dtype)
    return q.float() * scale, scale


def make_counts(capacity, experts, distribution, device):
    if distribution == "decode":
        return torch.randint(0, 9, (experts,), device=device, dtype=torch.int32)
    if distribution == "skewed":
        raw = [0] * experts
        raw[0] = min(capacity, 8 * experts)
        return torch.tensor(raw, device=device, dtype=torch.int32)
    if distribution == "full":
        return torch.full((experts,), capacity, device=device, dtype=torch.int32)
    raise ValueError(distribution)


def run_case(capacity, args, distribution):
    experts, width = args.experts, args.width
    x = torch.randn(experts, capacity, 2 * width, device="cuda", dtype=torch.bfloat16)
    counts = make_counts(capacity, experts, distribution, x.device)
    out = torch.empty(experts, capacity, width, device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty(experts, capacity, 1, device="cuda", dtype=torch.float32)
    args_variants = {
        "ep": lambda: fuse_situ_mul_fp8_quant_ep(
            x, fp8type=0, tokens_per_expert=counts, output=out, scales=scales,
            situ_beta=4.0, situ_linear_beta=25.0,
        ),
    }

    def _torch_ref():
        y = reference_activation(x, 4.0, 25.0, None)
        reference_fp8(y, 0)

    args_variants["torch_ref"] = _torch_ref
    runners = {}
    for name, fn in args_variants.items():
        if name == "ep":
            out.view(torch.uint8).fill_(165)
            scales.fill_(-123)
            fn()
            check_ep(x, counts, out, scales, 0, 4.0, 25.0)
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize()
        runners[name] = fn

    samples = {name: [] for name in runners}
    names = list(runners)
    for repeat in range(args.repeats):
        order = names[repeat % len(names):] + names[:repeat % len(names)]
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iterations):
                runners[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / args.iterations)
    medians = {name: statistics.median(times) for name, times in samples.items()}
    return {
        "shape": list(x.shape), "counts_total": int(counts.sum()), "counts_max": int(counts.max()),
        "distribution": distribution, "valid_rows": int(counts.sum()),
        "correctness": "FP32 oracle + scale + padding passed",
        "median_us": medians, "samples_us": samples,
        "speedup_vs_torch_ref": medians["torch_ref"] / medians["ep"],
    }


def run_contiguous(tokens, args):
    width = args.width
    x = torch.randn(tokens, 2 * width, device="cuda", dtype=torch.bfloat16)
    out, scales = fuse_situ_mul_fp8_quant(x)
    y = reference_activation(x, 4.0, 25.0, None)
    ref_q, ref_scale = reference_fp8(y, 0)
    torch.testing.assert_close(scales, ref_scale, rtol=1e-4, atol=1e-7)
    tol = ref_scale * 2.0 + ref_q.abs() * 0.125
    assert (((out.float() * scales) - ref_q).abs() <= tol).all().item()
    for _ in range(args.warmup):
        fuse_situ_mul_fp8_quant(x)
    torch.cuda.synchronize()
    samples = []
    for _ in range(args.repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            fuse_situ_mul_fp8_quant(x)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / args.iterations)
    return {
        "shape": list(x.shape), "correctness": "FP32 oracle passed",
        "median_us": statistics.median(samples), "samples_us": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=28)
    parser.add_argument("--width", type=int, default=3072)
    parser.add_argument("--capacities", nargs="+", type=int, default=[512, 4096])
    parser.add_argument("--distributions", nargs="+", default=["decode", "skewed", "full"])
    parser.add_argument("--tokens", nargs="+", type=int, default=[96])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1:
        parser.error("timing counts must be positive")
    if not torch.cuda.is_available():
        parser.error("requires a GPU")
    torch.manual_seed(args.seed)
    native_path = Path(op.__file__)
    result = {
        "torch": torch.__version__, "hip": torch.version.hip,
        "device": str(torch.cuda.get_device_properties(torch.cuda.current_device())),
        "package": lightop.__file__, "native_path": str(native_path),
        "native_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "note": "GPU event microbenchmark on persistent buffers; not end-to-end performance.",
        "cases": [],
    }
    for capacity in args.capacities:
        for distribution in args.distributions:
            case = run_case(capacity, args, distribution)
            result["cases"].append(case)
            print(json.dumps(case), flush=True)
    for tokens in args.tokens:
        case = run_contiguous(tokens, args)
        result["cases"].append(case)
        print(json.dumps(case), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
