# hc_parts_project benchmark

`hc_parts_project` replaces the split-K LightOp prefill projection with a single
Triton kernel: the activation is read once, the three BF16 weight parts are
accumulated in FP32 in registers, and the row sum of squares rides the same
load. The 80 partial projections and their reduction disappear, and Sinkhorn
runs on one `[M, 24]` mix matrix.

## Run

```bash
python test/benchmarks/benchmark_hc_parts_project.py --m 4096 8192 16384 \
    --json-output /tmp/hc_parts_project.json
```

Requires gfx938. Each point warms up 5 times and reports the median of three
timed groups of 20 launches, on random BF16 activations and a random FP32
weight of shape `[24, 20480]` split by `lightop.split_bf16_hc_weight`.

## Reference numbers (gfx938 / BW1100, DTK 26.04, torch 2.11.0)

| M | LightOp (µs) | hc_parts_project (µs) | speedup |
|---|---|---|---|
| 4096 | 1011 – 1162 | 410 – 533 | 2.18 – 2.47x |
| 8192 | 2047 – 2165 | 810 – 877 | 2.47 – 2.53x |
| 16384 | 4085 | 1615 | 2.53x |

Ranges cover repeated runs on an otherwise idle card and on a busy host; the
spread comes from the GPU clock state, not from the kernel. The LightOp side
scales linearly with M (80 partials per row block), the Triton side scales
sub-linearly below 8K because the fixed per-launch cost dominates.

The Triton kernel is tuned for prefill-sized M (>= 4096). Below that the split-K
kernel is competitive, so callers should keep the existing entry point for
decode and small chunks.
