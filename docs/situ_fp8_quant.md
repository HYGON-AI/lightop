# SiTU + per-token FP8 quantization

Kimi-K3 uses SiTU (SoftCap-GLU) in its MoE experts instead of SwiGLU. The
existing `fuse_situ_mul_quant_contiguous` / `fuse_situ_mul_quant_ep` produce
INT8 output. The FP8 W8A8 path needs `float8_e4m3fn` / `float8_e5m2` output
with the same per-token scaling contract as the SiLU FP8 ops.

Two new operators fill that gap:

| API | Input layout | Output |
| --- | --- | --- |
| `lightop.fuse_situ_mul_fp8_quant` | `[tokens, 2 * hidden]` | `q [tokens, hidden]`, `scales [tokens, 1]` |
| `lightop.fuse_situ_mul_fp8_quant_ep` | `[experts, tokens, 2 * hidden]` + `masked_m [experts]` | `q [experts, tokens, hidden]`, `scales [experts, tokens, 1]` |

## Semantics

For gate `g` and up `u` (input is split in half):

```text
gate = situ_beta * tanh(g / situ_beta) * sigmoid(g)
up   = situ_linear_beta * tanh(u / situ_linear_beta)
y    = gate * up
```

If `limit > 0`, `g` and `u` are clamped to `[-limit, limit]` before the
activation (same convention as the SiLU FP8 `limit`). `limit=None` and
`limit=-1` both disable the clamp; other non-positive values are rejected.

Per-token FP8 quantization:

```text
scale = max(amax(y) / fp8_max, 1 / (fp8_max * 512))
q     = cast_fp8(y / scale)
```

`fp8type = 0` selects `float8_e4m3fn` (`fp8_max = 448`), `fp8type = 1`
selects `float8_e5m2` (`fp8_max = 57344`), matching `fuse_silu_mul_fp8_quant`.

## EP masked contract

`masked_m` (int32, `[experts]`) gives the valid token count per expert.
Only rows `row < masked_m[e]` are read and written. Padding rows keep the
caller's buffer contents; they are never touched. Rows are clamped to the
container width defensively (`0 <= count <= tokens`). When `scales` is not
provided, the default allocation is prefilled with `1.0` (same convention as
the INT8 EP wrapper) so any consumer that scans the whole tensor still sees a
finite scale on padding rows.

The kernel reads the counts on device and compacts the valid rows into a
logical range `[0, total)`, then walks that range with a fixed 1024-block
grid-stride. No host readback, no extra launch and no scratch allocation are
needed, and decode shapes with only a few dozen valid rows spread across all
CUs instead of concentrating work in the first block of each expert.

`expect_m` is accepted for interface parity with the SiLU FP8 EP path; the
compact schedule derives its worklist from the device counts and does not use
the hint.

## Kernel notes

- One 64-lane wavefront processes one token (`hidden = 3072 = 64 * 48`).
  The 48 intermediates stay in VGPRs, and the per-token amax is a wave-local
  shuffle reduction, so there is no shared memory use.
- `hidden == 3072` uses 16-byte loads and 8-byte FP8 stores. Other hidden
  sizes that are multiples of 64 fall back to a two-pass generic path with
  the same semantics.

## Local design measurements

Standalone build on gfx938 (BW1300_LC), E=28, m_capacity=4096, valid rows
93–228 (decode shapes):

| Case | Kernel time |
| --- | ---: |
| all padded rows (before) | 4.69 ms |
| compact, 1659 valid rows | 0.083 ms |
| compact, 13 valid rows | 0.036 ms |

These numbers characterize the scheduling design; the CI run is the source of
truth for the integrated operator.

## Reproducing the measurement

```bash
# after building and installing LightOp (scripts/build_hcu_wheel.sh)
python3 test/benchmarks/benchmark_situ_fp8_quant.py \
    --capacities 512 4096 --distributions decode skewed full \
    --tokens 96 --output /tmp/situ-fp8-quant.json
```

The benchmark checks correctness against an independent FP32 reference before
timing, reports median microseconds per call for the EP masked and contiguous
paths plus a PyTorch reference, and writes environment/package hashes to JSON.
