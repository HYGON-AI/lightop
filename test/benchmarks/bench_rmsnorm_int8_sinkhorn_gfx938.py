"""Compare the BS16 gfx938 INT8+Sinkhorn kernel with SGLang's Triton kernel.

Run only with an allocated card and both modules on the Python import path.
    HIP_VISIBLE_DEVICES=0 python3 test/benchmarks/bench_rmsnorm_int8_sinkhorn_gfx938.py --run-hcu --installed --output bench-result.json
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics


M, H, HC, MIX, S = 96, 5120, 4, 24, 80
EPS, RMS_EPS, HC_EPS = 1e-20, 1e-20, 1e-6
NAMES = ("out_norm", "out_q", "out_scale", "pre", "post", "comb")
VARIANTS = ("triton", "lightop")
SEED = 20261216
CALLS = 80


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-hcu", action="store_true", help="enable device execution")
    parser.add_argument("--installed", action="store_true", help="use installed lightop.op instead of the isolated extension")
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("bench-result.json"))
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--rotation", type=int, choices=(8, 16, 20, 40, 80), default=40)
    args = parser.parse_args()
    if not args.run_hcu:
        parser.error("HCU execution is disabled without --run-hcu")
    if args.rounds < 2 or args.replays < 1:
        parser.error("use at least 2 rounds and 1 replay")
    if not re.fullmatch(r"[0-9]+", os.environ.get("HIP_VISIBLE_DEVICES", "")):
        parser.error("set HIP_VISIBLE_DEVICES to exactly one nonnegative device index")
    return args


def describe(samples):
    return dict(median_us=statistics.median(samples), mean_us=statistics.mean(samples),
                p95_us=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                samples_us=samples)


def run(args, report, save):
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("one visible HIP device is required")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938":
        raise RuntimeError(f"expected gfx938, got {props.gcnArchName}")

    import triton
    from sglang.kernels.ops.layernorm import mhc_boundary_hip as mhc
    if not hasattr(mhc, "_rmsnorm_per_token_quant_sinkhorn_kernel"):
        from hcu_sglang.models.deepseek.current_v4.hcu_backend import mhc_boundary_hip as mhc
    if args.installed:
        from lightop import op as native
    else:
        import _rms_int8_sinkhorn_gfx938 as native

    chunk = mhc.rmsnorm_row_chunk(H)
    if chunk != 2048 or mhc._HC_SINKHORN_NUM_WARPS != 4:
        raise RuntimeError("Triton configuration differs from the BS16 baseline")
    report.update(arch=props.gcnArchName, card=props.name, torch=str(torch.__version__),
                  triton=triton.__version__, hip_visible_devices=os.environ["HIP_VISIBLE_DEVICES"],
                  shape=dict(M=M, H=H, HC=HC, MIX=MIX, S=S), iters=20,
                  eps=EPS, rms_eps=RMS_EPS, hc_eps=HC_EPS, seed=SEED,
                  modules={m.__name__: dict(path=m.__file__,
                      sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest())
                           for m in (mhc, native)})
    save()
    torch.manual_seed(SEED)
    order_rng = random.Random(SEED)
    stream = torch.cuda.Stream()
    device = "cuda:0"
    bf, fp = torch.bfloat16, torch.float32

    def make(case="random"):
        def rnd(*shape):
            return torch.randn(*shape, dtype=fp, device=device)

        x, w = rnd(M, H).to(bf), (1 + 0.2 * rnd(H)).to(bf)
        mix, sq = rnd(S, M, MIX) * 0.25, rnd(S, M).abs() * 256
        scale, base = rnd(3), rnd(MIX) * 0.25
        if case == "zero":
            x.zero_()
            mix.zero_()
            sq.zero_()
            base.zero_()
        elif case == "amax_floor":
            w.fill_(1e-14)
            x[::2].zero_()
        elif case == "ties":
            # rstd=1 and amax=127 make the quantizer see exact signed half-integers.
            x.fill_(1)
            w.copy_((torch.arange(H, device=device) % 254).float() - 126.5)
            w[0] = 127
        elif case == "sparse":
            x[:, 1:-1].zero_()
            mix[1:-1].zero_()
            sq[1:-1].zero_()
        elif case == "cancellation":
            mix[1::2].copy_(-mix[0::2])
            mix[-1].add_(0.0001)
        elif case == "wide":
            x.copy_(x.float() * torch.exp2(rnd(M, H).clamp(-4, 4) * 4))
            mix.mul_(4)
            base.mul_(3)
        elif case != "random":
            raise ValueError(case)
        outputs = tuple(torch.empty(shape, device=device, dtype=dtype) for shape, dtype in (
            ((M, H), bf), ((M, H), torch.int8), ((M, 1), fp),
            ((M, HC), fp), ((M, HC), fp), ((M, HC, HC), fp)))
        return (x, w, mix, sq, scale, base), outputs, torch.empty((M, 32), device=device, dtype=fp)

    def call(tag, item):
        inputs, outputs, scratch = item
        if tag == "lightop":
            if not native.rmsnorm_int8_sinkhorn_out(*inputs, *outputs, EPS, RMS_EPS, HC_EPS):
                raise RuntimeError("LightOp declined the case, refusing to time a fallback")
            return
        x, w, mix, sq, scale, base = inputs
        norm, q, out_scale, pre, post, comb = outputs
        mhc._rmsnorm_per_token_quant_sinkhorn_kernel[(2 * M,)](
            x, w, norm, q, out_scale, H, x.stride(0), norm.stride(0), q.stride(0), EPS,
            mix, sq, scratch, scale, base, pre, post, comb, M, M, 1.0 / (HC * H), RMS_EPS,
            Q_MAX=127.0, INT8=True, CHUNK=chunk, NUM_CHUNKS=triton.cdiv(H, chunk),
            MIX=MIX, HC=HC, NUM_SLICES=S, SLICES_PAD=triton.next_power_of_2(S),
            ITERS=20, EPS=HC_EPS, num_warps=4)

    def poison(outputs):
        for t in outputs:
            t.fill_(-128 if t.dtype == torch.int8 else float("nan"))

    def check(label, outputs, launch):
        poison(outputs)
        launch("triton")
        reference = [v.clone() for v in outputs]
        poison(outputs)
        launch("lightop")
        stats = {}
        for name, got, ref in zip(NAMES, outputs, reference):
            int_type = {bf: torch.int16, fp: torch.int32, torch.int8: torch.int8}[got.dtype]
            different = got.view(int_type) != ref.view(int_type)
            invalid = ((got == -128) | (ref == -128) if int_type == torch.int8 else
                       ~(torch.isfinite(got) & torch.isfinite(ref)))
            record = dict(count=got.numel(), bits_different=different.sum().item(),
                          invalid=invalid.sum().item())
            if record["bits_different"]:
                delta = (got.float() - ref.float()).abs()
                record.update(max_abs_finite=delta.masked_fill(~torch.isfinite(delta), 0).max().item(),
                              first_index=different.nonzero()[0].tolist())
            stats[name] = record
        ok = all(not (r["bits_different"] or r["invalid"]) for r in stats.values())
        report["checks"].append(dict(case=label, passed=ok, outputs=stats))
        save()
        print(label, "PASS" if ok else stats, flush=True)
        if not ok:
            raise RuntimeError(f"bitwise or validity check failed in {label}")

    def perf(label, addresses):
        bank = [make() for _ in range(addresses)]
        items = bank * (CALLS // addresses)
        graphs = {}
        for tag in VARIANTS:
            for item in items[:3]:
                call(tag, item)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for item in items:
                    call(tag, item)
            graphs[tag] = graph
        check(label + "_graph", bank[-1][1], lambda tag: graphs[tag].replay())
        for _ in range(4):
            for graph in graphs.values():
                graph.replay()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
        end.synchronize()
        samples = {tag: [] for tag in VARIANTS}
        orders = [VARIANTS, VARIANTS[::-1]] * (args.rounds // 2)
        if args.rounds % 2:
            orders.append(order_rng.choice((VARIANTS, VARIANTS[::-1])))
        order_rng.shuffle(orders)
        for order in orders:
            for tag in order:
                graph = graphs[tag]
                graph.replay()
                start.record()
                for _ in range(args.replays):
                    graph.replay()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end) * 1000 / (CALLS * args.replays)
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise RuntimeError(f"invalid event time {elapsed}")
                samples[tag].append(elapsed)
        stats = {tag: describe(vals) for tag, vals in samples.items()}
        base, candidate = (stats[tag]["median_us"] for tag in VARIANTS)
        report["timings"][label] = dict(
            addresses=addresses, calls_per_graph=CALLS, replays=args.replays, orders=orders,
            results=stats, latency_reduction_pct=100 * (1 - candidate / base),
            paired_wins=sum(y < x for x, y in zip(samples["triton"], samples["lightop"])))
        save()
        print(f"{label}: Triton {base:.3f} us, LightOp {candidate:.3f} us", flush=True)

    with torch.cuda.stream(stream), torch.inference_mode():
        for case in ("random", "zero", "amax_floor", "ties", "sparse", "cancellation", "wide"):
            item = make(case)
            check(case, item[1], lambda tag: call(tag, item))
        if not args.correctness_only:
            perf("fixed", 1)
            perf("rotating", args.rotation)
        stream.synchronize()
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()


def main():
    args = parse_args()
    report = dict(status="running", checks=[], timings={}, correctness_only=args.correctness_only)

    def save():
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(args.output)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    save()
    try:
        run(args, report, save)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
