# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce gfx936 operator timings and gfx936/gfx938 BF16 SwiGLU timings.

Run this script from the updated checkout with the base package installed:

    python3 test/benchmarks/benchmark_gfx936_ops.py --variant base \
        --commit b6a0b0af --json-out /tmp/lightop-base.json

Then activate the updated package in a separate environment and run:

    python3 test/benchmarks/benchmark_gfx936_ops.py --commit "$(git rev-parse HEAD)" \
        --baseline-results /tmp/lightop-base.json --json-out /tmp/lightop-updated.json

Use the same HCU, DTK and PyTorch for both runs. Defaults are 24 warm-up calls,
50 calls per event timing and 9 samples. Pass --case more than once to select
individual cases. Select wide BF16 SwiGLU explicitly, e.g.
--case silu_and_mul_1189x9216. PyTorch references run in the updated environment.
The quantized MoE SwiGLU case reuses both preallocated output buffers.
In the LayerNorm comparison, the LightOp output is preallocated and
PyTorch allocates its output.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics

import torch


DEFAULT_BASE_CASES = (
    "moe_swiglu_dynamic_quant", "ep_gather", "reduce_sum", "softmax", "rms_norm",
)
SILU_MUL_CASES = {
    "silu_and_mul_64x4104": (64, 4104),
    "silu_and_mul_1024x5120": (1024, 5120),
    "silu_and_mul_1189x9216": (1189, 9216),
}
LIGHTOP_BASE_CASES = DEFAULT_BASE_CASES + tuple(SILU_MUL_CASES)
PYTORCH_CASES = (
    "topk", "log", "reduce_max", "reduce_min", "gelu", "silu", "index_select",
    "index_add_", "embedding", "gather_rows", "scatter_rows", "layer_norm",
)


@dataclass(frozen=True)
class Case:
    workload: str
    run: Callable
    reference: Callable | None = None
    reset: Callable | None = None


def make_existing_case(name, rng):
    from lightop import op, sum as lightop_sum
    from lightop.attention.softmax import FuseSoftmax
    from lightop.moe import ep_gather
    from lightop.norm import rms_norm

    if name in SILU_MUL_CASES:
        from lightop.activation import silu_and_mul_opt

        rows, width = SILU_MUL_CASES[name]
        x = torch.randn((rows, 2 * width), dtype=torch.bfloat16, device="cuda", generator=rng)
        out = torch.empty((rows, width), dtype=x.dtype, device=x.device)
        return Case(f"BF16, out {rows}x{width}", lambda: silu_and_mul_opt(out, x))
    if name == "moe_swiglu_dynamic_quant":
        tokens, width, experts = 131072, 4096, 16
        x = torch.randn((tokens, 2 * width), dtype=torch.bfloat16, device="cuda", generator=rng)
        smooth = torch.rand((experts, width), device="cuda", generator=rng) + 0.5
        counts = torch.full((experts,), tokens // experts, dtype=torch.int32, device="cuda")
        offsets = counts.cumsum(0, dtype=torch.int32) - counts
        dst = torch.empty((tokens, width), dtype=torch.int8, device="cuda")
        scales = torch.empty((tokens, 1), dtype=torch.float32, device="cuda")
        return Case("BF16, 131072 tokens, H=4096, 16 balanced experts, out",
                    lambda: op.moe_swiglu_dynamic_quant(x, smooth, counts, offsets, dst, scales, 1.0))
    if name == "ep_gather":
        tokens, width, k = 256, 4096, 4
        x = torch.randn((tokens * k, width), device="cuda", generator=rng)
        expert_ids = torch.arange(k, dtype=torch.int32, device="cuda").repeat(tokens, 1)
        weights = torch.randn((tokens, k), device="cuda", generator=rng).softmax(-1)
        offsets = torch.arange(tokens * k, dtype=torch.int32, device="cuda").view(tokens, k)
        dst = torch.empty((tokens, width), device="cuda")
        return Case("FP32, 256 tokens, H=4096, top-k=4",
                    lambda: ep_gather(x, expert_ids, weights, offsets, None, dst, False))
    if name == "reduce_sum":
        x = torch.randn((1024, 8192), device="cuda", generator=rng)
        return Case("FP32, 1024x8192, dim=-1", lambda: lightop_sum(x))
    if name == "softmax":
        x = torch.randn((1024, 2048), device="cuda", generator=rng)
        softmax = FuseSoftmax(dim=-1).eval()
        return Case("FP32, 1024x2048, dim=-1", lambda: softmax(x))
    if name == "rms_norm":
        x = torch.randn((512, 4096), dtype=torch.bfloat16, device="cuda", generator=rng)
        weight = torch.randn(4096, dtype=x.dtype, device=x.device, generator=rng)
        dst = torch.empty_like(x)
        return Case("BF16, 512x4096, eps=1e-5, out", lambda: rms_norm(x, weight, 1e-5, out=dst))
    raise ValueError(f"No LightOp base case for {name}")


def make_row_case(name, rng):
    from lightop.tensor import embedding, gather_rows, index_add_, index_select, scatter_rows

    if name == "scatter_rows":
        src = torch.randn((256, 2055), device="cuda", generator=rng)
        dst = torch.empty((512, 2055), device="cuda")
        index = torch.arange(256, device="cuda") * 2
        return Case("FP32, src 256x2055, dst 512x2055",
                    lambda: scatter_rows(dst, index, src),
                    lambda: dst.index_copy_(0, index, src))
    if name == "index_add_":
        src = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda", generator=rng)
        dst = torch.zeros_like(src)
        index = torch.randperm(1024, device="cuda", generator=rng)
        return Case("BF16, src and dst 1024x1024, unique indices",
                    lambda: index_add_(dst, 0, index, src, assume_unique=True),
                    lambda: dst.index_add_(0, index, src), reset=dst.zero_)

    rows, width, dtype = {
        "index_select": (1024, 1024, torch.bfloat16),
        "embedding": (4096, 1024, torch.float16),
        "gather_rows": (256, 8192, torch.float32),
    }[name]
    src = torch.randn((rows * 2, width), dtype=dtype, device="cuda", generator=rng)
    dst = torch.empty((rows, width), dtype=dtype, device="cuda")
    index = torch.randint(rows * 2, (rows,), device="cuda", generator=rng)
    if name == "index_select":
        run = lambda: index_select(src, 0, index, assume_valid=True, out=dst)
    elif name == "embedding":
        run = lambda: embedding(dst, index, src)
    else:
        run = lambda: gather_rows(dst, index, src)
    return Case(f"{str(dtype).removeprefix('torch.')}, out {rows}x{width}",
                run, lambda: torch.index_select(src, 0, index, out=dst))


def make_case(name, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    if name in LIGHTOP_BASE_CASES:
        return make_existing_case(name, rng)
    if name in ("embedding", "gather_rows", "index_add_", "index_select", "scatter_rows"):
        return make_row_case(name, rng)

    from lightop.activation import gelu, silu
    from lightop.norm import layer_norm
    from lightop.sampling import topk
    from lightop.tensor import log, reduce_max, reduce_min

    if name == "topk":
        x = torch.randn((1024, 1024), device="cuda", generator=rng)
        out = (torch.empty((1024, 16), device="cuda"),
               torch.empty((1024, 16), dtype=torch.int64, device="cuda"))
        return Case("FP32, 1024x1024, k=16, sorted=False, out",
                    lambda: topk(x, 16, sorted=False, out=out),
                    lambda: torch.topk(x, 16, sorted=False, out=out))
    if name in ("reduce_max", "reduce_min"):
        x = torch.randn((1024, 16384), device="cuda", generator=rng)
        out = torch.empty(1024, device="cuda"), torch.empty(1024, dtype=torch.int64, device="cuda")
        native, torch_fn = (reduce_max, torch.max) if name == "reduce_max" else (reduce_min, torch.min)
        return Case("FP32, 1024x16384, dim=-1, out",
                    lambda: native(x, out=out), lambda: torch_fn(x, dim=-1, out=out))
    if name == "layer_norm":
        x = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda", generator=rng)
        weight = torch.ones(1024, dtype=x.dtype, device=x.device)
        bias = torch.zeros_like(weight)
        dst = torch.empty_like(x)
        return Case("BF16, 1024x1024, eps=1e-5",
                    lambda: layer_norm(x, weight, bias, 1e-5, out=dst),
                    lambda: torch.nn.functional.layer_norm(x, (1024,), weight, bias, 1e-5))

    elements = 8192 if name == "log" else 131072
    x = torch.randn(elements, dtype=torch.bfloat16, device="cuda", generator=rng)
    dst = torch.empty_like(x)
    if name == "log":
        x.abs_().add_(0.25)
        native, torch_fn = log, torch.log
    elif name == "gelu":
        native, torch_fn = gelu, torch.ops.aten.gelu.out
    else:
        native, torch_fn = silu, torch.ops.aten.silu.out
    return Case(f"BF16, {elements} elements, out",
                lambda: native(x, out=dst), lambda: torch_fn(x, out=dst))


def time_case(case, args):
    calls = {"lightop": case.run}
    if case.reference is not None:
        calls["pytorch"] = case.reference
    samples = {name: [] for name in calls}
    for fn in calls.values():
        if case.reset:
            case.reset()
        for _ in range(args.warmup):
            fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for repeat in range(args.repeats):
        order = list(calls) if repeat % 2 == 0 else list(reversed(calls))
        for name in order:
            if case.reset:
                case.reset()
            fn = calls[name]
            start.record()
            for _ in range(args.iterations):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / args.iterations)
    return samples


def package_info(commit):
    import lightop
    from lightop import op

    native = Path(op.__file__)
    with native.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "commit": commit,
        "package": lightop.__file__,
        "native": str(native),
        "native_sha256": digest.hexdigest(),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=("base", "updated"), default="updated")
    parser.add_argument("--commit", required=True, help="Git commit used to build the installed LightOp")
    parser.add_argument("--case", action="append", choices=LIGHTOP_BASE_CASES + PYTORCH_CASES)
    parser.add_argument("--baseline-results", type=Path, help="JSON file produced with --variant base")
    parser.add_argument("--json-out", type=Path, help="Write raw samples and timing metadata to this file")
    parser.add_argument("--warmup", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1:
        parser.error("warm-up, iterations and repeats must be positive")
    names = args.case or DEFAULT_BASE_CASES + (PYTORCH_CASES if args.variant == "updated" else ())
    names = tuple(dict.fromkeys(names))
    needs_base = any(name in LIGHTOP_BASE_CASES for name in names)
    if args.variant == "base" and (set(names) - set(LIGHTOP_BASE_CASES) or not args.json_out):
        parser.error("--variant base takes only LightOp base cases and requires --json-out")
    if args.variant == "updated" and needs_base and not args.baseline_results:
        parser.error("LightOp base cases require --baseline-results")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("HIP PyTorch with an available GPU is required")
    device = torch.cuda.get_device_properties(0)
    arch = device.gcnArchName.split(":")[0]
    if arch != "gfx936" and not (arch == "gfx938" and set(names) <= SILU_MUL_CASES.keys()):
        parser.error("requires gfx936 or a selection of BF16 SwiGLU cases on gfx938")
    environment = {
        "device": device.name,
        "arch": device.gcnArchName,
        "memory_bytes": device.total_memory,
        "compute_units": device.multi_processor_count,
        "torch": torch.__version__,
        "hip": torch.version.hip,
    }
    timing = {field: getattr(args, field) for field in ("warmup", "iterations", "repeats", "seed")}
    package = package_info(args.commit)
    base = None
    if args.variant == "updated" and needs_base:
        base = json.loads(args.baseline_results.read_text(encoding="utf-8"))
        if base["variant"] != "base" or base["environment"] != environment or base["timing"] != timing:
            parser.error("base must use the same device, PyTorch, HIP, seed and timing parameters")
        if base["package"]["native_sha256"] == package["native_sha256"]:
            parser.error("base and updated are loading the same native binary")
        if missing := set(names).intersection(LIGHTOP_BASE_CASES).difference(base["cases"]):
            parser.error(f"baseline results are missing: {', '.join(sorted(missing))}")

    results = {}
    print(f"{environment['arch']}, torch {environment['torch']}, HIP {environment['hip']}")
    print(f"LightOp {package['commit']} ({package['native']})")
    for name in names:
        case = make_case(name, args.seed)
        samples = time_case(case, args)
        latest = statistics.median(samples["lightop"])
        baseline = None
        source = None
        if "pytorch" in samples:
            baseline = statistics.median(samples["pytorch"])
            source = "PyTorch"
        elif base is not None:
            base_case = base["cases"][name]
            if base_case["workload"] != case.workload:
                parser.error(f"baseline workload does not match {name}")
            baseline = base_case["median_us"]
            source = f"LightOp {base['package']['commit']}"
        result = {
            "workload": case.workload, "median_us": latest, "samples_us": samples,
            "baseline": source, "baseline_median_us": baseline,
            "speedup": baseline / latest if baseline is not None else None,
        }
        results[name] = result
        if baseline is None:
            print(f"{name:28} {latest:9.3f} us")
        else:
            print(f"{name:28} {baseline:9.3f} -> {latest:9.3f} us  {result['speedup']:.3f}x")
        del case
    if args.json_out:
        payload = {
            "variant": args.variant, "environment": environment, "timing": timing,
            "package": package, "cases": results,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
