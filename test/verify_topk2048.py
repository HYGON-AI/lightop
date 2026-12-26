# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run with python3 test/verify_topk2048.py [--base origin/master] in DTK.

Requires the normal LightOp wheel build environment, pytest, numpy, DTK LLVM tools
and hipprof. Builds are isolated. Nothing is installed globally.
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
THIS = Path(__file__).resolve()
K = 2048


def run(command, cwd, log, **kwargs):
    with (cwd / log).open("w") as out:
        subprocess.run(
            command, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, check=True, **kwargs
        )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as data:
        while chunk := data.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_source(destination=None):
    # Hash exactly the files used for B, including staged, unstaged and new
    # sources. A deleted path disappears from the manifest even before staging.
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    )
    files = {}
    for name in os.fsdecode(paths).split("\0"):
        path = ROOT / name
        if not path.is_file():
            continue
        if destination:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            path = Path(shutil.copy2(path, target))
        files[name] = sha256(path)
    return files


def artifacts(directory):
    (op,) = (directory / "lightop").glob("op*.so")
    (obj,) = (directory / "src/build").rglob("fuse_topk_transform*.o")
    return {str(path.relative_to(directory)): sha256(path) for path in (op, obj)}


def build(directory, base=None):
    directory.mkdir()
    source = directory / "src"
    if base:
        source.mkdir()
        archive = directory / "baseline.tar"
        run(
            ["git", "-C", ROOT, "archive", "-o", archive, base],
            directory,
            "archive.log",
        )
        run(["tar", "-xf", archive, "-C", source], directory, "unpack.log")
    else:
        files = candidate_source(source)
    run([sys.executable, "setup.py", "bdist_wheel"], source, "wheel.log")
    (wheel,) = (source / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as package:
        package.extractall(directory)
    (op,) = (directory / "lightop").glob("op*.so")
    print("Built", wheel.name, op.name, flush=True)
    return None if base else files


def check_isa(directory, arch):
    # Inspect the object linked into the wheel. A zero private size by itself
    # does not exclude register-to-register spills.
    (obj,) = (directory / "src/build").rglob("fuse_topk_transform*.o")
    isa = Path(tempfile.mkdtemp(prefix="isa-", dir=directory))
    if shutil.which("dccobjdump"):
        run(
            ["dccobjdump", f"--inputs={obj}", "--extract-elf=all", f"--output={isa}"],
            isa,
            "extract.log",
        )
        run(
            [
                "dccobjdump",
                f"--inputs={obj}",
                "--show-sass",
                "--show-instruction-encoding",
                "--separate-functions",
                f"--output={isa}",
            ],
            isa,
            "sass.log",
        )
    else:
        # Some DTK images ship the LLVM tools without the dccobjdump frontend.
        run(
            ["llvm-objcopy", "--dump-section=.hip_fatbin=topk.fb", obj, "host.o"],
            isa,
            "extract.log",
        )
        bundle = ["clang-offload-bundler", "--type=o", "--input=topk.fb"]
        targets = subprocess.check_output([*bundle, "--list"], cwd=isa, text=True)
        (target,) = [t for t in targets.splitlines() if f"--{arch}" in t]
        run(
            [*bundle, "--unbundle", f"--targets={target}", "--output=topk.elf"],
            isa,
            "unbundle.log",
        )

    seen = {}
    for elf in list(isa.rglob("*")):
        if not elf.is_file() or elf.name == "host.o":
            continue
        with elf.open("rb") as data:
            if data.read(4) != b"\x7fELF":
                continue
        notes = subprocess.check_output(["llvm-readobj", "--notes", elf], text=True)
        if arch not in notes or "topk2048_collect" not in notes:
            continue
        elf.with_suffix(".notes").write_text(notes)
        run(["llvm-objdump", "-d", elf], isa, "disassembly.log")
        asm = (isa / "disassembly.log").read_text()
        for kernel in re.split(r"(?m)^\s*-\s+\.args:", notes):
            symbol = re.search(
                r"""\.name:\s*['"]?([^\s'"]*topk2048_(?:filter|radix|collect)[^\s'"]*)""",
                kernel,
            )
            if not symbol:
                continue
            name = symbol[1]
            demangled = subprocess.check_output(["c++filt", name], text=True)
            variant = re.search(
                r"topk2048_(filter|radix|collect<(?:true|false)>)", demangled
            )
            if not variant:
                raise RuntimeError(f"Unknown TopK symbol {name}")
            body = re.search(
                rf"(?ms)^[0-9a-f]+ <{re.escape(name)}>:\n(.*?)(?=^[0-9a-f]+ <|\Z)", asm
            )
            if (
                not body
                or "s_endpgm" not in body[1]
                or re.search(r"\bscratch_\w+", body[1])
            ):
                raise RuntimeError(f"Missing ISA or scratch instructions in {name}")
            resources = {}
            for metric in (
                "sgpr_spill_count",
                "vgpr_spill_count",
                "private_segment_fixed_size",
                "sgpr_count",
                "vgpr_count",
                "group_segment_fixed_size",
            ):
                value = re.search(rf"\.{metric}:\s*(\d+)", kernel)
                if not value or (
                    ("spill" in metric or "private" in metric) and int(value[1])
                ):
                    raise RuntimeError(
                        f"{name} has missing or invalid {metric}: {value}"
                    )
                resources[metric] = int(value[1])
            seen[variant[1]] = resources
            print(arch, variant[1], resources, flush=True)
    if set(seen) != {"filter", "radix", "collect<true>", "collect<false>"}:
        raise RuntimeError(f"Missing kernel resource records for {arch}, found {seen}")
    (isa / "resources.json").write_text(json.dumps(seen, indent=2))


def run_counters(directory, env):
    pmc = Path(tempfile.mkdtemp(prefix="pmc-", dir=directory))
    run(
        [
            "hipprof",
            "-o",
            "topk",
            "--pmc",
            "--pmc-type",
            "3",
            sys.executable,
            THIS,
            "--probe",
        ],
        pmc,
        "hipprof.log",
        env=env,
    )
    observed = set()
    for file in pmc.rglob("*.csv"):
        with file.open(encoding="utf-8-sig") as data:
            for row in csv.DictReader(data):
                text = str(row)
                if "topk2048_filter" in text:
                    name = "filter"
                elif "topk2048_radix" in text:
                    name = "radix"
                elif "topk2048_collect" in text:
                    if "ILb0E" in text or "<false>" in text:
                        name = "collect<false>"
                    elif "ILb1E" in text or "<true>" in text:
                        name = "collect<true>"
                    else:
                        raise RuntimeError(f"Unknown collect instance: {text[:180]}")
                else:
                    continue
                for key, value in row.items():
                    # DTK 26.10 exports the raw SQ counter in type-3 CSV.
                    if key and (
                        "LDSBankConflict" in key or key == "SQ_LDS_BANK_CONFLICT"
                    ):
                        if float(value.strip().rstrip("%")) != 0:
                            raise RuntimeError(f"{key} for {name} = {value}")
                        observed.add(name)
    if observed != {"filter", "radix", "collect<true>", "collect<false>"}:
        raise RuntimeError(f"Incomplete LDSBankConflict counters, found {observed}")
    print(
        "LDSBankConflict = 0 for filter, radix and both collect instances", flush=True
    )


def probe():
    import lightop

    # One segmented row forces multi-split staging on multi-CU devices.
    # With all scores tied every lane contributes four hits per full pack.
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.multi_processor_count <= 1:
        raise RuntimeError("Multi-split filter probe requires multiple CUs")
    for width in (262144, 4096):
        x = torch.zeros((1, width), device="cuda")
        if width == 4096:
            words = x.view(64, 64)
            words[:32, :16] = 1
            words[32:, :48] = 1
        lens = torch.full((1,), width, dtype=torch.int32, device="cuda")
        out = torch.empty((1, K), dtype=torch.int32, device="cuda")
        ws = torch.empty(
            lightop.topk2048_workspace_size(1, width), dtype=torch.uint8, device="cuda"
        )
        lightop.topk_transform_2048(x, lens, out_indices=out, workspace=ws)
        expected = (
            x.nonzero()[:, 1] if width == 4096 else torch.arange(K, device="cuda")
        )
        assert torch.equal(out[0], expected.int())

    for width in (4099, 65537, 131075):
        x = torch.randn((4, width), device="cuda")
        lens = torch.full((len(x),), width, dtype=torch.int32, device="cuda")
        out = torch.empty((len(x), K), dtype=torch.int32, device="cuda")
        ws = torch.empty(
            lightop.topk2048_workspace_size(*x.shape), dtype=torch.uint8, device="cuda"
        )
        for step in range(3):
            if step == 1:
                x.zero_()
            if step == 2:
                x[:, ::3] = 1
                x[:, width // 2] = -1
            lightop.topk_transform_2048(x, lens, out_indices=out, workspace=ws)
    torch.cuda.synchronize()


def graph_case(rows, width, decode, candidate, kind):
    import lightop

    torch.manual_seed(73)
    x = torch.zeros((rows, width), device="cuda")
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    offsets = torch.zeros_like(lengths)
    out = torch.empty((rows, K), device="cuda", dtype=torch.int32)
    options = {}
    if candidate:
        ws = torch.empty(
            lightop.topk2048_workspace_size(rows, width),
            device="cuda",
            dtype=torch.uint8,
        )
        options["workspace"] = ws
        # Internal counts follow the pair/bitmap region, before alignment padding.
        start = rows * max(6144, (width + 63) // 64) * 2
        counts = ws.view(torch.int32)[start : start + rows]
    if decode:
        pages = torch.arange(width, device="cuda", dtype=torch.int32).repeat(rows, 1)
        cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)

    def launch():
        if not decode:
            lightop.topk_transform_ragged_v2(
                x, lengths, out_offsets=offsets, out_indices=out, **options
            )
        elif candidate:
            lightop.topk_transform_paged_v2(x, lengths, pages, out, 1, **options)
        else:
            lightop.op.fast_topk_transform_interface(x, lengths, out, pages, cu, None)

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    # Capture zeros, then replay with different data at the same addresses.
    first = torch.arange(K, device="cuda", dtype=torch.int32)
    if kind == "random":
        x.normal_()
        expected = torch.empty_like(out)
        for block, ids in zip(x.split(256), expected.split(256), strict=True):
            # Stable ties at the threshold, even for duplicate random FP32 keys.
            cut = block.topk(K, sorted=False).values.amin(1, keepdim=True)
            above = block > cut
            ties = block == cut
            keep = above | (
                ties
                & (ties.cumsum(1, dtype=torch.int32) <= K - above.sum(1, keepdim=True))
            )
            ids.copy_(keep.nonzero()[:, 1].view_as(ids))
    elif kind == "recent":
        x.copy_(torch.arange(width, device="cuda", dtype=x.dtype))
        expected = (first + (width - K)).expand_as(out)
    elif kind == "ties":
        x.fill_(1)
        expected = first.expand_as(out)
    else:
        # 512 sampled winners meet the sample rank even at 32K, but not K.
        # The remaining slots must be the lowest zero-valued column IDs.
        high = [j * (width - 32) // 127 + lane for j in range(16) for lane in range(32)]
        x[:, high] = 1
        chosen = set(high)
        for i in range(K):
            if len(chosen) == K:
                break
            chosen.add(i)
        expected = torch.tensor(
            sorted(chosen), device="cuda", dtype=torch.int32
        ).expand_as(out)

    def measure():
        out.fill_(-77)
        if candidate:
            counts.fill_(-1)
        graph.replay()
        actual = out if candidate else out.sort(dim=1).values
        assert torch.equal(actual, expected), (rows, width, kind, candidate)
        result = {}
        if candidate:
            lo, hi = int(counts.min()), int(counts.max())
            result["counts"] = [lo, hi]
            assert 0 < lo <= hi <= width
            if kind == "recent":
                assert K <= lo <= hi <= 6144, result
            elif kind in ("ties", "sparse"):
                assert lo == hi == (width if kind == "ties" else 512), result

        repeats = 20 if decode else 1
        for _ in range(5 if decode else 2):
            graph.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end) * 1000 / repeats)
        result["us"] = samples
        return result

    # The graph holds device addresses only. Keep all launch arguments alive.
    return measure, launch


def benchmark(candidate):
    import lightop

    assert Path(lightop.op.__file__).resolve().parent == Path.cwd() / "lightop"
    assert hasattr(lightop.op, "topk_transform_v2_interface") == candidate
    for line in sys.stdin:
        rows, width, decode, kind = json.loads(line)
        measure, launch = graph_case(rows, width, decode, candidate, kind)
        torch.cuda.synchronize()
        print("READY", flush=True)
        for request in sys.stdin:
            if request.strip() == "RELEASE":
                break
            print("RESULT", json.dumps(measure()), flush=True)
        torch.cuda.synchronize()
        del measure, launch
        gc.collect()
        torch.cuda.empty_cache()
        print("RELEASED", flush=True)


def cases():
    for decode, rows, width in [
        (False, 128, 131072),
        (False, 129, 131072),
        (False, 2048, 32768),
        (False, 32768, 32768),
        *((True, m, n) for n in (131072, 262144) for m in (1, 4, 16, 48)),
    ]:
        for kind in ("random", "recent", "ties", "sparse"):
            yield rows, width, decode, kind


def abba(work, envs):
    # Keep the two extensions in distinct processes. Only the requested side
    # runs, and each leg reuses its graphs, inputs and preallocated outputs.
    from contextlib import ExitStack

    def request(proc, command, marker):
        print(command, file=proc.stdin, flush=True)
        for line in proc.stdout:
            if marker == "RESULT" and line.startswith("RESULT "):
                return json.loads(line[7:])
            if line.strip() == marker:
                return
            print(line, end="")
        raise RuntimeError(f"Benchmark exited before {marker}: {proc.wait()}")

    with ExitStack() as stack:
        workers = {}
        for side in "AB":
            worker = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, THIS, "--leg", side],
                    cwd=work / side,
                    env=envs[side],
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            workers[side] = worker
        rounds = [[{} for _ in "ABBA"] for _ in range(9)]
        for case in cases():
            rows, width, decode, kind = case
            tag = f"{'decode' if decode else 'prefill'} {rows}x{width} {kind}"
            for proc in workers.values():
                request(proc, json.dumps(case), "READY")
            for legs in rounds:
                for leg, side in zip(legs, "ABBA", strict=True):
                    leg[tag] = request(workers[side], "MEASURE", "RESULT")
            for proc in workers.values():
                request(proc, "RELEASE", "RELEASED")
            print("Graph ABBA complete", tag, flush=True)
        for i, legs in enumerate(rounds):
            for j, side in enumerate("ABBA"):
                dest = work / f"round-{i + 1}-{j}-{side}.json"
                dest.write_text(json.dumps(legs[j], indent=2))
        for proc in workers.values():
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Benchmark worker failed")
    results = {}
    for name in rounds[0][0]:
        a, b = [
            [
                statistics.mean(statistics.median(legs[j][name]["us"]) for j in pair)
                for legs in rounds
            ]
            for pair in ((0, 3), (1, 2))
        ]
        rows, width = map(int, name.split()[1].split("x"))
        logical = 4 * rows * (width + K + 1)
        old, new = statistics.median(a), statistics.median(b)
        counts = rounds[0][1][name]["counts"]
        results[name] = {
            "A_us": a,
            "B_us": b,
            "speedup": old / new,
            "counts": counts,
            "A_GBs": logical / old / 1000,
            "B_GBs": logical / new / 1000,
        }
        print(
            f"{name} A={old:.2f} us B={new:.2f} us {old / new:.3f}x "
            f"B={logical / new / 1000:.2f} effective GB/s counts={counts}",
            flush=True,
        )
    (work / "summary.json").write_text(json.dumps(results, indent=2))


def verify(base, prebuilt):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("A HIP-enabled PyTorch and a visible device are required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = props.gcnArchName.split(":")[0]
    print(torch.__version__, torch.version.hip, arch, props.multi_processor_count)
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    os.environ.pop("SGL_USE_LIGHTOP_TOPK_BACKAND", None)
    (ROOT / "build").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="topk2048-", dir=ROOT / "build"))
    print("Validation artifacts:", work.relative_to(ROOT), flush=True)
    os.environ["TMPDIR"] = str(work)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    base = subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "--verify", f"{base}^{{commit}}"], text=True
    ).strip()
    (work / "base").write_text(base)
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if prebuilt:
        if (prebuilt / "base").read_text().strip() != base:
            raise RuntimeError("Prebuilt baseline does not match --base")
        files = candidate_source()
        for side in "AB":
            (work / side).symlink_to(
                (prebuilt / side).resolve(), target_is_directory=True
            )
    else:
        files = build(work / "B")
        build(work / "A", base)
    manifest = {
        "A": base,
        "B": head,
        "sources": files,
        "artifacts": {side: artifacts(work / side) for side in "AB"},
    }
    if prebuilt:
        saved = json.loads((prebuilt / "manifest.json").read_text())
        for key, value in manifest.items():
            if saved.get(key) != value:
                raise RuntimeError(f"Prebuilt mismatch: {key}")
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
    check_isa(work / "B", arch)
    envs = {
        side: dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                (str(work / side), str(ROOT / "test"), os.environ.get("PYTHONPATH", ""))
            ),
        )
        for side in "AB"
    }
    run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "-p",
            "no:cacheprovider",
            "-x",
            "test/ci_tests/test_topk2048.py",
            "test/ci_tests/test_adaptive_topk.py",
            "test/test_topk_transform_ragged_v2.py",
            "test/test_topk_backend_selection.py",
            "test/ci_tests/test_dsv4_topk_workspace.py",
            "test/ci_tests/test_dsv4_topk_fusion_hcu.py",
            "test/ci_tests/test_dsv41_ragged_topk_postprocess.py",
        ],
        ROOT,
        work / "pytest.log",
        env=envs["B"],
    )
    print((work / "pytest.log").read_text().splitlines()[-1])
    run_counters(work / "B", envs["B"])
    abba(work, envs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/master")
    parser.add_argument("--leg", choices=("A", "B"), help=argparse.SUPPRESS)
    parser.add_argument(
        "--prebuilt",
        type=Path,
        help="Reuse isolated A/B build directories with a verified build manifest",
    )
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        probe()
    elif args.leg:
        benchmark(args.leg == "B")
    else:
        verify(args.base, args.prebuilt)
