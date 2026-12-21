"""gfx938 DSPARK VERIFY, 6 rows per local request. Run with an allocated card.

HIP_VISIBLE_DEVICES=0 python3 test/benchmarks/bench_mhc_bs1_32_gfx938.py --run-hcu
The Triton reference follows the gfx938 fallback in /opt/sglang-das.
The two direct LightOp calls must both return True.
This measures isolated kernels, not service latency or model accuracy.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics

H, HC, MIX, S = 5120, 4, 24, 80
EPS, RMS_EPS, HC_EPS = 1e-20, 1e-20, 1e-6
TAGS = ("triton", "lightop")
SEED = 20261217
BRANCHES = ((True, True), (False, True), (False, False), (True, False))
# Positions in the captured DSPARK verify workload. 74 post+combine, 5 combine, 1 stats.
MIXTURE = [2 if i == 0 else 1 if i in (2, 28, 74, 76, 78) else 0 for i in range(80)]
HC_NAMES = ("residual_out", "y", "part_mix", "part_sq")
RMS_NAMES = ("out_norm", "out_q", "out_scale", "pre", "post", "comb")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-hcu", action="store_true")
    p.add_argument("--correctness-only", action="store_true")
    p.add_argument("--bs", type=int, nargs="+", choices=range(1, 33), default=list(range(1, 33)))
    p.add_argument("--rotation", type=int, default=8, help="max buffer sets per branch")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--replays", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("mhc-bs1-32.json"))
    a = p.parse_args()
    if not a.run_hcu or not os.environ.get("HIP_VISIBLE_DEVICES", "").isdigit():
        p.error("set HIP_VISIBLE_DEVICES to a single device and pass --run-hcu")
    if a.rounds < 2 or a.replays < 1 or not 1 <= a.rotation <= len(MIXTURE):
        p.error("require rounds >= 2, replays >= 1 and 1 <= rotation <= 80")
    if len(set(a.bs)) != len(a.bs) or a.output.suffix != ".json":
        p.error("use distinct BS values and a .json output path")
    return a


def timing(samples, orders):
    stats = {}
    for tag, times in samples.items():
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"invalid {tag} event times {times}")
        stats[tag] = dict(median_us=statistics.median(times), mean_us=statistics.mean(times),
                          p95_us=sorted(times)[math.ceil(0.95 * len(times)) - 1],
                          samples_us=times)
    base, candidate = (stats[tag]["median_us"] for tag in TAGS)
    return dict(results=stats, orders=orders, latency_reduction_pct=100 * (1 - candidate / base),
                paired_wins=sum(y < x for x, y in zip(samples["triton"], samples["lightop"])))


def write_report(path, report):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(["bs", "M", "kernel", "triton_us", "lightop_us", "reduction_pct",
                    "paired_wins", "rounds", "slower", "all_checks_bitwise_equal"])
        for row in report["batches"]:
            for label, bench in row["timings"].items():
                times = [bench["results"][tag]["median_us"] for tag in TAGS]
                pct = bench["latency_reduction_pct"]
                w.writerow([row["bs"], row["M"], label, *times, pct, bench["paired_wins"],
                            len(bench["orders"]), pct < 0, row.get("passed")])


def sweep(args, report):
    import torch
    import triton
    from lightop import op

    from sglang.kernels.ops.layernorm import mhc_boundary_hip as hc
    if not hasattr(hc, "_rmsnorm_per_token_quant_sinkhorn_kernel"):
        from hcu_sglang.models.deepseek.current_v4.hcu_backend import mhc_boundary_hip as hc
    rms = hc

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("one visible HIP device required")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938":
        raise RuntimeError(f"expected gfx938, got {props.gcnArchName}")
    native_hc = op.hc_boundary_partial_wave4_out
    native_rms = op.rmsnorm_int8_sinkhorn_out
    chunk = rms.rmsnorm_row_chunk(H)
    report.update(
        device=props.name, arch=props.gcnArchName, torch=str(torch.__version__),
        triton=triton.__version__, chunk=chunk, seed=SEED, calls_per_graph=len(MIXTURE),
        modules={mod.__name__: dict(path=mod.__file__,
                 sha256=hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest())
                 for mod in (hc, rms, op)},
    )
    stream = torch.cuda.Stream()
    bf, fp = torch.bfloat16, torch.float32

    def rand(*dims, dtype=fp):
        return torch.randn(*dims, device="cuda", dtype=dtype)

    def run_bs(bs, row):
        m = 6 * bs
        torch.manual_seed(SEED + bs)
        rng = random.Random(SEED + bs)
        guards = []

        def empty(*dims, dtype=fp):
            if guards is None:
                return torch.empty(*dims, device="cuda", dtype=dtype)
            # Leave space for up to 31 excess output rows after a partial CTA.
            # Check both ends before reusing the outputs in the other variant.
            size = math.prod(dims)
            buf = torch.empty(32 + size + 31 * (size // m), device="cuda", dtype=dtype)
            guards.extend((buf[:32], buf[32 + size:]))
            return buf[32:32 + size].view(dims)

        def make_hc(branch, padded=False):
            post, combine = BRANCHES[branch]

            def rows(n):
                width = n * H
                if not padded:
                    return rand(m, n, H, dtype=bf)
                buf = rand(m, width + 16, dtype=bf)
                return buf[:, 8:-8].view(m, n, H)

            return (rows(1).squeeze(1) if post else None, rows(HC),
                    rand(m, HC) if post else None, rand(m, HC, HC) if post else None,
                    rand(m, HC) if combine else None, rand(MIX, HC * H) * 0.01,
                    empty(m, HC, H, dtype=bf) if post else None,
                    empty(m, H, dtype=bf) if combine else None, empty(S, m, MIX), empty(S, m))

        def make_rms(source=None):
            if source is None:
                x, mix, sq = rand(m, H, dtype=bf), rand(S, m, MIX) * 0.25, rand(S, m).abs() * 256
            else:
                x, mix, sq = source[7:]
            return (x, (1 + rand(H) * 0.2).to(bf), mix, sq, rand(3), rand(MIX) * 0.25,
                    empty(m, H, dtype=bf), empty(m, H, dtype=torch.int8), empty(m, 1),
                    empty(m, HC), empty(m, HC), empty(m, HC, HC), empty(m, 32))

        def boundary(tag, item):
            if tag == "lightop":
                if not native_hc(*item):
                    raise RuntimeError(f"BS{bs}: LightOp hc_boundary declined")
                return
            x, res, post, comb, pre, w, out, y, mix, sq = item
            p, c = x is not None, pre is not None
            a = x if p else res
            # Use the reference module's launch configuration.
            cfg = dict(BLOCK_M=hc._HC_BOUNDARY_BLOCK_M, num_warps=hc._HC_BOUNDARY_NUM_WARPS,
                       num_stages=hc._HC_BOUNDARY_NUM_STAGES)
            row["triton_hc"] = cfg
            hc._hc_boundary_partial_kernel[(triton.cdiv(m, cfg["BLOCK_M"]), S)](
                a, res, post if p else sq, comb if p else sq, pre if c else sq, w,
                out if p else sq, y if c else sq, mix, sq, m, H, a.stride(0),
                res.stride(0), w.stride(0), HC=HC, MIX=MIX, MIX_PAD=32,
                BLOCK_K=hc._HC_BOUNDARY_BLOCK_K, DOT_PRECISION=hc._HC_MIX_DOT_PRECISION,
                HAS_POST=p, HAS_COMBINE=c, **cfg)

        def normalize(tag, item):
            if tag == "lightop":
                if not native_rms(*item[:-1], EPS, RMS_EPS, HC_EPS):
                    raise RuntimeError(f"BS{bs}: LightOp rmsnorm_int8_sinkhorn declined")
                return
            x, w, mix, sq, scale, base, norm, q, out_scale, pre, post, comb, scratch = item
            rms._rmsnorm_per_token_quant_sinkhorn_kernel[(2 * m,)](
                x, w, norm, q, out_scale, H, x.stride(0), norm.stride(0), q.stride(0), EPS,
                mix, sq, scratch, scale, base, pre, post, comb, m, m, 1.0 / (HC * H), RMS_EPS,
                Q_MAX=127.0, INT8=True, CHUNK=chunk, NUM_CHUNKS=triton.cdiv(H, chunk),
                MIX=MIX, HC=HC, NUM_SLICES=S, SLICES_PAD=triton.next_power_of_2(S),
                ITERS=20, EPS=HC_EPS, num_warps=rms._HC_SINKHORN_NUM_WARPS)

        def compare(label, outputs, dispatch):
            def launch(tag):
                for guard in guards or ():
                    guard.fill_(41)
                for val in outputs.values():
                    val.fill_(-128 if val.dtype == torch.int8 else float("nan"))
                dispatch(tag)
                if guards and not torch.stack([(g == 41).all() for g in guards]).all().item():
                    raise RuntimeError(f"BS{bs} {label} {tag} wrote beyond an output")

            launch("triton")
            refs = {name: val.clone() for name, val in outputs.items()}
            launch("lightop")
            stats = {}
            for name, val in outputs.items():
                ref = refs[name]
                bits = {torch.int8: torch.int8, bf: torch.int16, fp: torch.int32}[val.dtype]
                diff = ref.view(bits) != val.view(bits)
                invalid = ((ref == -128) | (val == -128) if bits == torch.int8 else
                           ~(torch.isfinite(ref) & torch.isfinite(val)))
                rec = dict(count=val.numel(), bits_different=diff.sum().item(),
                           invalid=invalid.sum().item())
                if rec["bits_different"]:
                    delta = (ref.float() - val.float()).abs()
                    rec["max_abs_finite"] = delta.masked_fill(~torch.isfinite(delta), 0).max().item()
                    rec["first_index"] = diff.flatten().to(torch.int32).argmax().item()
                stats[name] = rec
            passed = all(not (s["bits_different"] or s["invalid"]) for s in stats.values())
            row["checks"][label] = dict(passed=passed, outputs=stats)
            if guards is not None:
                guards.clear()
            if not passed:
                print(f"BS{bs} mismatch {label}", stats, flush=True)

        def outputs(names, item):
            return {k: v for k, v in zip(names, item[6:]) if v is not None}

        for branch in range(len(BRANCHES)):
            for padded in (False, True):
                a = make_hc(branch, padded)
                compare(f"hc_{branch}_pad{int(padded)}", outputs(HC_NAMES, a),
                        lambda tag: boundary(tag, a))
        a = make_hc(0)
        b = make_rms(a)
        compare("both", {**outputs(HC_NAMES, a), **outputs(RMS_NAMES, b)},
                lambda tag: (boundary(tag, a), normalize(tag, b)))
        for case in ("random", "zero", "ties"):
            b = make_rms()
            if case == "zero":
                for j in (0, 2, 3, 5):
                    b[j].zero_()
            elif case == "ties":
                b[0].fill_(1)
                b[1].copy_((torch.arange(H, device="cuda") % 254).float() - 126.5)
                b[1][0] = 127
            compare("rms_" + case, outputs(RMS_NAMES, b), lambda tag: normalize(tag, b))

        def graph_test(label, fn, names, schedule, factory):
            # Retain every input, workspace and output until both graphs finish.
            # Both graphs use the same addresses. Keep one bank per branch.
            bank = {k: [factory(k) for _ in range(min(args.rotation, schedule.count(k)))]
                    for k in sorted(set(schedule))}
            pos = dict.fromkeys(bank, 0)
            items = []
            for k in schedule:
                items.append(bank[k][pos[k] % len(bank[k])])
                pos[k] += 1
            graphs = {}
            for tag in TAGS:
                for group in bank.values():
                    fn(tag, group[0])
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for item in items:
                        fn(tag, item)
                graphs[tag] = graph
            selected = {}
            for k, group in bank.items():
                group[0][1].mul_(0.75)
                for name, val in outputs(names, group[0]).items():
                    selected[f"{k}.{name}"] = val
            compare(label + "_graph", selected, lambda tag: graphs[tag].replay())
            stream.synchronize()
            if args.correctness_only:
                return
            for _ in range(4):
                for graph in graphs.values():
                    graph.replay()
            samples = {tag: [] for tag in TAGS}
            orders = [TAGS, TAGS[::-1]] * (args.rounds // 2)
            if args.rounds % 2:
                orders.append(rng.choice((TAGS, TAGS[::-1])))
            rng.shuffle(orders)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            end.record()
            end.synchronize()
            for order in orders:
                for tag in order:
                    graph = graphs[tag]
                    graph.replay()
                    start.record()
                    for _ in range(args.replays):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    samples[tag].append(start.elapsed_time(end) * 1000 / (len(items) * args.replays))
            result = timing(samples, orders)
            row["timings"][label] = result
            print(f"BS{bs} {label} reduction {result['latency_reduction_pct']:.3f}%", flush=True)

        guards = None  # Ordinary allocations for event timings.
        graph_test("hc_mixed", boundary, HC_NAMES, MIXTURE, make_hc)
        graph_test("rms", normalize, RMS_NAMES, [0] * len(MIXTURE), lambda _: make_rms())
        row["passed"] = all(c["passed"] for c in row["checks"].values())

    with torch.inference_mode(), torch.cuda.stream(stream):
        for bs in args.bs:
            row = dict(bs=bs, M=6 * bs, checks={}, timings={})
            report["batches"].append(row)
            run_bs(bs, row)
            write_report(args.output, report)
            print(f"BS{bs} bitwise checks passed={row['passed']}", flush=True)
        stream.synchronize()
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()


def main():
    args = parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(status="running", batches=[], options={**vars(args), "output": str(args.output)})
    try:
        sweep(args, report)
        if not all(row["passed"] for row in report["batches"]):
            raise RuntimeError("numerical differences, see per-BS JSON before deployment")
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        write_report(args.output, report)


if __name__ == "__main__":
    main()
