# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare gfx938 GLM-5.3 MQA against the original vLLM and Adapter paths.

Install the candidate LightOp wheel, vLLM 0.33 with the GLM-5.3 KPool writer
and hcu-adapter with its PS16 Triton kernel in the same ROCm environment.
The reference imports are required only for their corresponding phase.

    python test/benchmarks/benchmark_mqa_fp8_h32.py --output mqa-fp8-h32.json
"""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch


HEADS = 32
DIM = 128
PREFILL_SEED = 5303
DECODE_SEED = 5313
PREFILL_CASES = ((512, 1024), (129, 1025), (2048, 2048))
DECODE_CASES = ((128, 1024, 1, 0), (128, 28160, 1, 0), (64, 1024, 1, 0), (128, 2048, 4, 64))


def measure(launch, warmup, repeats):
    for _ in range(warmup):
        launch()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    output = launch()
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - allocated) / 2**20
    del output

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        launch()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {"median_ms": median(samples), "samples_ms": samples, "peak_mib": peak_mib}


def check_logits(output, expected, valid, nrmse_limit):
    assert output.shape == expected.shape and output.dtype == torch.float32
    assert torch.isneginf(output[~valid]).all()
    actual, reference = output[valid], expected[valid]
    assert torch.isfinite(actual).all()
    nrmse = ((actual - reference).norm() / reference.norm()).item()
    assert nrmse <= nrmse_limit, (nrmse, nrmse_limit)
    return nrmse


def prefill(warmup, repeats):
    from lightop.attention import mqa_logits
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import fp8_mqa_logits_torch

    torch.manual_seed(PREFILL_SEED)
    for nq, nk in PREFILL_CASES:
        q = torch.randn(nq, HEADS, DIM, device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn(nk, DIM, device="cuda").to(torch.float8_e4m3fn)
        scale = 0.002 + 0.008 * torch.rand(nk, device="cuda")
        weights = 0.2 * torch.randn(nq, HEADS, device="cuda")
        rows = torch.arange(nq, device="cuda", dtype=torch.int32)
        starts = (rows // 37) % 11
        ends = (nk - rows % 29).clamp_min(0)
        ends[0] = starts[0]
        offsets = torch.arange(nk, device="cuda")
        valid = (offsets >= starts[:, None]) & (offsets < ends[:, None])
        baseline = partial(fp8_mqa_logits_torch, q, (k, scale), weights, starts, ends)
        candidate = partial(mqa_logits, q, k, weights, starts, ends, scale, round_scores_bf16=True)
        nrmse = check_logits(candidate(), baseline(), valid, nrmse_limit=0.00005)
        yield {
            "q": nq, "k": nk, "nrmse": nrmse,
            "vllm_torch": measure(baseline, warmup, repeats),
            "lightop": measure(candidate, warmup, repeats),
        }


def decode_reference(q, keys, scales, weights, limits, table, columns, page):
    offsets = torch.arange(columns, device=q.device)
    scores = []
    for request, queries in enumerate(q):
        slots = (table[request, offsets // page] * page + offsets % page).long()
        values = keys.view(torch.uint8)[slots].view(keys.dtype).float()
        for token, query in enumerate(queries):
            row = request * q.shape[1] + token
            dots = (values @ query.float().T).relu()
            scores.append((dots * weights[row]).sum(dim=1) * scales[slots])
    valid = offsets < limits[:, None]
    return torch.stack(scores).masked_fill(~valid, float("-inf")), valid


def decode(warmup, repeats):
    from hcu_adapter.kernels.glm53_paged_mqa_logits_triton import paged_mqa_ps16
    from lightop.attention import paged_mqa_logits
    from vllm.models.glm5next.amd.ops.kpool_compress import kpool_compress_and_write_cache

    torch.manual_seed(DECODE_SEED)
    for page, columns, next_n, padding in DECODE_CASES:
        pages = (columns + page - 1) // page
        payload = page * (DIM + 4)
        storage = torch.zeros((pages, payload + padding), device="cuda", dtype=torch.uint8)
        cache = storage[:, :payload].view(pages, page, DIM + 4)
        slot_keys = torch.randn((pages * page, 4, DIM), device="cuda", dtype=torch.bfloat16)
        gate = torch.randn_like(slot_keys)
        ape = torch.randn((4, DIM), device="cuda")
        positions = torch.arange(pages * page, device="cuda", dtype=torch.int64)
        keys, scales = kpool_compress_and_write_cache(
            cache, slot_keys, gate, ape, positions, 4, return_compressed=True
        )
        query = torch.randn((4, next_n, HEADS, DIM), device="cuda")
        query_scale = query.abs().amax(-1).clamp_min(1e-4) / 448
        q = (query / query_scale[..., None]).to(torch.float8_e4m3fn)
        weights = (torch.randn_like(query_scale) * query_scale).flatten(0, 1)
        table = torch.stack([torch.randperm(pages, device="cuda") for _ in range(4)]).int()
        lengths = torch.tensor(
            [columns, columns - 17, columns // 2, max(513, columns // 3)],
            device="cuda", dtype=torch.int32,
        )
        if next_n > 1:
            shift = torch.arange(next_n - 1, -1, -1, device="cuda", dtype=torch.int32)
            lengths = lengths[:, None] - shift
        expected, valid = decode_reference(q, keys, scales, weights, lengths.flatten(), table, columns, page)
        cache = cache.unsqueeze(2)
        baseline = partial(paged_mqa_ps16, q, cache, weights, lengths, table, columns)
        candidate = partial(
            paged_mqa_logits, q, cache, weights, lengths, table, None, columns, cache_layout="ps16"
        )
        triton_nrmse = check_logits(baseline(), expected, valid, nrmse_limit=0.005)
        lightop_nrmse = check_logits(candidate(), expected, valid, nrmse_limit=0.005)
        yield {
            "batch": 4, "page": page, "k": columns, "next_n": next_n, "page_padding": padding,
            "triton_nrmse": triton_nrmse, "lightop_nrmse": lightop_nrmse,
            "adapter_triton": measure(baseline, warmup, repeats),
            "lightop": measure(candidate, warmup, repeats),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "prefill", "decode"), default="all")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, help="Override 4 Prefill / 5 Decode timing samples.")
    parser.add_argument("--output", type=Path, help="Also write the JSON result to this path.")
    args = parser.parse_args()
    if args.warmup < 1 or (args.repeats is not None and args.repeats < 1):
        parser.error("--warmup and --repeats must be positive")

    props = torch.cuda.get_device_properties(torch.cuda.current_device()) if torch.version.hip and torch.cuda.is_available() else None
    arch = props.gcnArchName.split(":", 1)[0] if props else None
    results = {"arch": arch, "torch": torch.__version__, "hip": torch.version.hip}
    if arch == "gfx938":
        torch.backends.cuda.matmul.allow_tf32 = False
        results.update(heads=HEADS, head_dim=DIM, warmup=args.warmup, status="ok")
        if args.phase in ("all", "prefill"):
            results["prefill"] = {"seed": PREFILL_SEED, "cases": list(prefill(args.warmup, args.repeats or 4))}
        if args.phase in ("all", "decode"):
            results["decode"] = {"seed": DECODE_SEED, "cases": list(decode(args.warmup, args.repeats or 5))}
    else:
        results.update(status="skipped", reason="requires gfx938 on ROCm")
    output = json.dumps(results, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
