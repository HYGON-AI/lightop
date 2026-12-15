# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare the BW1100 MoE operators with a PyTorch baseline.

Run on one BW1100 with the LightOp wheel from the commit under test:
    python test/bench_bw1100_moe.py

The synthetic inputs are shared by both providers. Input allocation and
quantization are outside the timed region, except for IR's output quantization.
"""

import argparse
from functools import partial
from statistics import median

import torch


def _median_ms(operation, warmup, repeat):
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeat)
    ]
    for start, end in events:
        start.record()
        operation()
        end.record()
    torch.cuda.synchronize()
    return median(start.elapsed_time(end) for start, end in events)


def _report(name, base, lightop, config):
    times = [_median_ms(op, config.warmup, config.repeat) for op in (base, lightop)]
    baseline_ms, lightop_ms = times
    print(f"{name:<18} {baseline_ms:>9.4f} {lightop_ms:>9.4f} {baseline_ms / lightop_ms:>8.3f}x")


def _quantize_fp8(x):
    values = x.float()
    scale = values.abs().amax(dim=-1).clamp_min(1e-12) / 448
    codes = (values / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes, scale


def _bench_routing(config, moe):
    x = torch.randn(config.tokens, config.hidden, device="cuda", dtype=torch.bfloat16)
    ranks = torch.rand(config.tokens, config.experts, device="cuda")
    topk_ids = ranks.topk(config.topk, dim=1).indices
    flat_ids = topk_ids.flatten()
    mapping = flat_ids.argsort(stable=True).argsort()
    weights = torch.rand(config.tokens, config.topk, device="cuda")
    grouped = torch.randn(
        flat_ids.numel(), config.hidden, device="cuda", dtype=torch.bfloat16
    )
    bias = torch.randn(config.experts, config.hidden, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)

    def torch_finalize():
        rows = grouped.index_select(0, mapping).reshape(config.tokens, config.topk, -1)
        combined = ((rows.float() + bias[topk_ids].float()) * weights.unsqueeze(-1)).sum(1)
        return (combined + residual.float()).to(torch.bfloat16)

    fr = partial(
        moe.moe_finalize_routing, "bf16", grouped, None, weights, mapping,
        bias=bias, expert_ids=topk_ids, residual=residual,
    )
    torch.testing.assert_close(fr(), torch_finalize(), rtol=1e-2, atol=1e-2)
    _report("FR BF16", torch_finalize, fr, config)

    def torch_init(quantize):
        experts, order = flat_ids.sort(stable=True)
        rows = order // config.topk
        counts = torch.bincount(experts, minlength=config.experts)
        expanded = x.index_select(0, rows)
        if quantize:
            codes, scale = _quantize_fp8(expanded)
            return codes, rows, counts, experts, scale
        return expanded, rows, counts, experts

    for quantize in (False, True):
        base = partial(torch_init, quantize)
        ir = partial(moe.moe_init_routing, x, topk_ids, config.experts, quantize_fp8=quantize)
        actual, expected = ir(), base()
        torch.testing.assert_close(actual[1:4], expected[1:4], rtol=0, atol=0)
        if quantize:
            torch.testing.assert_close(actual[4], expected[4])
            torch.testing.assert_close(actual[0].float(), expected[0].float(), rtol=0.13, atol=0)
        else:
            torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        _report("IR FP8" if quantize else "IR BF16", base, ir, config)


def _quantize_inputs(x, w, dtype):
    divisor = 127 if dtype == torch.int8 else 448
    xf, wf = x.float(), w.float()
    x_scale = xf.abs().amax(dim=-1).clamp_min(1e-12) / divisor
    w_scale = wf.abs().amax(dim=1).clamp_min(1e-12) / divisor
    x_codes = xf / x_scale.unsqueeze(-1)
    w_codes = wf / w_scale.unsqueeze(1)
    if dtype == torch.int8:
        x_codes = x_codes.round().clamp(-127, 127)
        w_codes = w_codes.round().clamp(-127, 127)
    return x_codes.to(dtype), x_scale, w_codes.to(dtype), w_scale


def _torch_epilogue(y):
    activated = torch.nn.functional.gelu(y.float().flatten(0, 1), approximate="none")
    scale = activated.abs().amax(dim=1).clamp_min(1e-12) / 127
    codes = (activated / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes, scale


def _bench_grouped_matmul(config, moe):
    rows = (config.tokens * config.topk + config.experts - 1) // config.experts
    counts = torch.full((config.experts,), rows, dtype=torch.int64, device="cuda")
    x = torch.randn(config.experts, rows, config.hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(
        config.experts, config.hidden, config.interm, device="cuda", dtype=torch.bfloat16
    )

    def torch_bf16():
        return _torch_epilogue(torch.bmm(x, w))

    def torch_quantized(xq, xs, wq, ws):
        scaled = torch.bmm(xq.float(), wq.float()) * xs.unsqueeze(-1) * ws.unsqueeze(1)
        return _torch_epilogue(scaled.to(torch.bfloat16))

    bf16 = partial(moe.group_matmul_gelu_quant, x.flatten(0, 1), w, counts)
    cases = [("GMM BF16", torch_bf16, bf16, 1)]
    for label, dtype, op in (
        ("GMM FP8", torch.float8_e4m3fn, moe.group_matmul_gelu_quant_fp8),
        ("GMM INT8", torch.int8, moe.group_matmul_gelu_quant_int8),
    ):
        xq, xs, wq, ws = _quantize_inputs(x, w, dtype)
        base = partial(torch_quantized, xq, xs, wq, ws)
        lightop = partial(op, xq.flatten(0, 1), xs.flatten(), wq, ws, counts)
        cases.append((label, base, lightop, 2 if dtype == torch.float8_e4m3fn else 1))

    print(f"GMM grouped rows={rows * config.experts}")
    for label, base, lightop, code_atol in cases:
        codes, scales = lightop()
        expected_codes, expected_scales = base()
        torch.testing.assert_close(scales, expected_scales, rtol=0.05, atol=1e-5)
        torch.testing.assert_close(codes.float(), expected_codes.float(), rtol=0, atol=code_atol)
        _report(label, base, lightop, config)


def _bench_attention(config):
    from lightop.attention import fused_infer_attention

    shape = (1, config.attention_heads, config.tokens, 128)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))

    def attention_base():
        out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, dropout_p=0.0, is_causal=True, return_debug_mask=False,
        )
        return out.transpose(1, 2), lse.unsqueeze(-1)

    attention = partial(fused_infer_attention, q.transpose(1, 2), k.transpose(1, 2),
                        v.transpose(1, 2), causal=True)
    actual, expected = attention(), attention_base()
    if config.tokens >= 324000:
        rows = torch.tensor([0, config.tokens // 2, config.tokens - 1], device=q.device)
        actual, expected = [
            (out.index_select(1, rows), lse.index_select(2, rows)) for out, lse in (actual, expected)
        ]
    torch.testing.assert_close(actual[0], expected[0], rtol=0.016, atol=0.016)
    torch.testing.assert_close(actual[1], expected[1], rtol=0.001, atol=0.001)
    _report("Attention BF16", attention_base, attention, config)


def _bench_projection(config, moe):
    rows = (config.tokens * config.topk + config.experts - 1) // config.experts
    x = torch.randn(config.experts, rows, config.hidden, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(config.experts, config.hidden, config.interm, dtype=x.dtype, device=x.device)
    counts = torch.full((config.experts,), rows, dtype=torch.int64, device=x.device)

    def projection_base():
        return torch.bmm(x, w).flatten(0, 1)

    projection = partial(moe.group_matmul, x.flatten(0, 1), w, counts)
    torch.testing.assert_close(projection(), projection_base(), rtol=0.016, atol=0.125)
    _report("Projection BF16", projection_base, projection, config)

    def swiglu_base():
        gate, up = projection_base().float().chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        scale = activated.abs().amax(dim=-1).clamp_min(1e-12) / 127
        return (activated / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale

    swiglu = partial(moe.group_matmul_swiglu_quant, x.flatten(0, 1), w, counts)
    actual, expected = swiglu(), swiglu_base()
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=2)
    torch.testing.assert_close(actual[1], expected[1], rtol=0.02, atol=1e-5)
    _report("SwiGLU BF16", swiglu_base, swiglu, config)



def _unpack_signed_int4(packed):
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return (nibbles.to(torch.int8) ^ 8) - 8


def _bench_w4a4(config, moe):
    m, e, k, n = config.tokens * config.topk, config.experts, config.hidden, config.interm
    group_rows, extra = divmod(m, e)
    counts = [group_rows + (expert < extra) for expert in range(e)]
    sizes = torch.tensor(counts, device="cuda")
    x = torch.randint(0, 256, (m, k // 2), device="cuda", dtype=torch.uint8)
    w = torch.randint(0, 256, (e, k, n // 2), device="cuda", dtype=torch.uint8)
    xs = torch.rand(m, device="cuda") * 0.05 + 0.01
    ws = torch.rand(e, n, device="cuda") * 0.05 + 0.01
    kwargs = dict(fmt="w4a4", x_scale=xs, weight_scale=ws)
    projection = partial(moe.group_matmul, x, w, sizes, **kwargs)
    swiglu = partial(moe.group_matmul_swiglu_quant, x, w, sizes, **kwargs)

    last_expert = min(m, e) - 1
    rows = torch.tensor([0, m - 1], device=x.device)
    expected = []
    for row, expert in ((0, 0), (m - 1, last_expert)):
        acc = _unpack_signed_int4(x[row]).float() @ _unpack_signed_int4(w[expert]).float()
        expected.append((acc * xs[row] * ws[expert]).bfloat16())
    reference = torch.stack(expected)
    torch.testing.assert_close(projection().index_select(0, rows), reference, rtol=0.008, atol=0.001)
    gate, up = reference.float().chunk(2, dim=-1)
    activated = torch.nn.functional.silu(gate) * up
    scales = activated.abs().amax(dim=-1).clamp_min(1e-12) / 127
    codes = (activated / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
    actual, actual_scale = swiglu()
    torch.testing.assert_close(actual.index_select(0, rows), codes, rtol=0, atol=1)
    torch.testing.assert_close(actual_scale.index_select(0, rows), scales, rtol=0.001, atol=1e-8)
    del actual, actual_scale

    print(f"Native W4A4 ND: M={m} E={e} K={k} N={n}, SwiGLU width={n // 2}")
    for label, fn in (("Projection W4A4", projection), ("SwiGLU W4A4", swiglu)):
        print(f"{label:<18} {_median_ms(fn, config.warmup, config.repeat):.4f} ms (LightOp)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--include-projection-attention", action="store_true",
                        help="Also compare 021-023 against PyTorch on representative BF16 inputs")
    standalone = parser.add_mutually_exclusive_group()
    standalone.add_argument("--w4a4-only", action="store_true",
                            help="Measure the two native packed INT4 projections on ND weights")
    standalone.add_argument("--attention-only", action="store_true",
                        help="Measure BF16 causal attention without allocating MoE inputs")
    parser.add_argument("--attention-heads", type=int, default=4, help="Query and KV head count")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=512, help="Hidden dimension and GMM K")
    parser.add_argument("--interm", type=int, default=512, help="GEMM output N (SwiGLU output width N/2)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    config = parser.parse_args()
    if config.attention_heads < 1:
        parser.error("attention head count must be positive")
    if config.tokens < 1 or not 1 <= config.topk <= config.experts:
        parser.error("positive tokens and 1 <= topk <= experts are required")
    if config.w4a4_only:
        if min(config.hidden, config.interm) < 2 or config.hidden % 2 or config.interm % 2:
            parser.error("packed INT4 requires positive even K and N")
    elif config.hidden < 64 or config.hidden % 64:
        parser.error("hidden must be a positive multiple of 64")
    if not config.w4a4_only and (not 128 <= config.interm <= 4096 or config.interm % 128):
        parser.error("interm must be a multiple of 128 in 128..4096")
    if config.warmup < 1 or config.repeat < 1:
        parser.error("warmup and repeat must be positive")
    if not torch.cuda.is_available() or torch.version.hip is None:
        parser.error("a ROCm/DTK HCU environment is required")

    import triton

    from lightop import moe

    properties = torch.cuda.get_device_properties(0)
    arch = properties.gcnArchName.partition(":")[0]
    if arch != "gfx938":
        parser.error(f"this benchmark targets BW1100 (gfx938), found {arch}")
    print(f"{properties.name} ({arch}), torch={torch.__version__}, triton={triton.__version__}")
    print(f"tokens={config.tokens}, experts={config.experts}, topk={config.topk}, "
          f"hidden={config.hidden}, interm={config.interm}")
    if config.attention_only or config.include_projection_attention:
        print(f"Attention B=1 Hq=Hkv={config.attention_heads} D=128, causal BF16, BNSD storage")
    print(f"GPU event median over {config.repeat} runs after {config.warmup} warmups")
    if not config.w4a4_only:
        print(f"{'Case':<18} {'Torch ms':>9} {'LightOp ms':>9} {'Speedup':>9}")
    torch.manual_seed(0)
    with torch.inference_mode():
        if config.w4a4_only:
            _bench_w4a4(config, moe)
            return
        if config.attention_only:
            _bench_attention(config)
            return
        _bench_routing(config, moe)
        _bench_grouped_matmul(config, moe)
        if config.include_projection_attention:
            _bench_attention(config)
            _bench_projection(config, moe)


if __name__ == "__main__":
    main()
