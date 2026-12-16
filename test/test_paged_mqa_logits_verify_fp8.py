# SPDX-License-Identifier: Apache-2.0
"""Check FP32 scores before measuring graph latency on gfx938.

Run with --baseline on a build without the Verify entry point.
"""
import argparse
import statistics

import torch

from lightop import attention


def quantize(*shape):
    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16).float()
    scale = x.abs().amax(-1).clamp_min(1e-12) / 448
    return (x / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def measure(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            output = fn()
    graph.replay()
    torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(10)]
    for start, stop in pairs:
        start.record()
        graph.replay()
        stop.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(stop) * 100 for start, stop in pairs], output


def run(batch, steps, width, prefix, baseline):
    rows = batch * steps
    lengths = ((prefix + torch.arange(1, steps + 1, device="cuda", dtype=torch.int32))
               // 2).repeat(batch, 1)
    n = ((prefix + steps) // 2 + 31) // 32 * 32
    q, qs = quantize(batch, steps, 64, 128)
    w = (torch.randn(rows, 64, device="cuda") * qs.view(rows, 64) / 128**0.5 / 8)
    k, ks = quantize(batch, n, 128)
    pages = batch * n // 32
    cache = torch.zeros(max(pages, 11131), 32 * 132, dtype=torch.uint8, device="cuda")
    ids = torch.randperm(cache.size(0), device="cuda")[:pages]
    cache[ids] = torch.cat((k.view(torch.uint8).view(pages, -1),
                            ks.view(pages, 32).view(torch.uint8)), -1)
    cache = cache.view(-1, 32, 1, 132)
    table = torch.full((batch, width // 32), -1, device="cuda", dtype=torch.int32)
    table[:, :n // 32] = ids.view(batch, -1).int()
    expanded = table.repeat_interleave(steps, 0)

    def flat():
        return attention.paged_mqa_logits(
            q.view(rows, 1, 64, 128), cache, w, lengths.flatten(), expanded, None, width
        )

    def verify(clean=True):
        return attention.paged_mqa_logits_verify_fp8(
            q, cache, w, lengths, table, width, clean_logits=clean
        )

    funcs = {"flat": flat}
    if not baseline:
        funcs.update(dense=verify, valid=lambda: verify(False))
    ref = torch.stack([
        ((q[b, s].float() @ k[b].float().T).relu() * w[b * steps + s, :, None]).sum(0)
        * ks[b] for b in range(batch) for s in range(steps)
    ])
    valid = torch.arange(n, device="cuda")[None, :] < lengths.view(-1, 1)
    ref.masked_fill_(~valid, -torch.inf)
    ref_ids = ref.topk(1024).indices.sort().values
    original = flat()
    print(f"B={batch} S={steps} width={width} prefix={prefix}")
    for name, fn in funcs.items():
        y = fn()
        scores = y[:, :n].masked_fill(~valid, -torch.inf)
        torch.testing.assert_close(scores, ref, rtol=3e-4, atol=2e-5)
        if name != "valid":
            assert torch.equal(scores, y[:, :n]) and torch.isneginf(y[:, n:]).all()
        error = (scores[valid] - ref[valid]).abs().max().item()
        equal = torch.equal(scores[valid].view(torch.int32),
                            original[:, :n][valid].view(torch.int32))
        topk = torch.equal(scores.topk(1024).indices.sort().values, ref_ids)
        print(f"{name} max_abs={error:.3g} bits_equal_flat={equal} top1024={topk}")
    # Logical bytes count a request's live KV once, independent of the kernel.
    inputs = rows * (64 * 128 + 64 * 4) + lengths.amax(1).sum().item() * 132
    for name, fn in funcs.items():
        samples, out = measure(fn)
        torch.testing.assert_close(out[:, :n].masked_fill(~valid, -torch.inf), ref,
                                   rtol=3e-4, atol=2e-5)
        count = lengths.sum().item() if name == "valid" else rows * width
        avg = statistics.mean(samples)
        print(f"{name} mean_us={avg:.3f} median_us={statistics.median(samples):.3f} "
              f"p90_us={sorted(samples)[8]:.3f} std_us={statistics.pstdev(samples):.3f} "
              f"logical_GBps={(inputs + count * 4) / avg / 1e3:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(121607)
    for case in [(4, 6, 262208, 131072), (4, 4, 262208, 131072),
                 (4, 6, 65760, 131072), (4, 6, 262208, 132096),
                 (1, 4, 65760, 131072), (8, 6, 262208, 131072)]:
        run(*case, args.baseline)
