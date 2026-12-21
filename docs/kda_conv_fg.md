# KDA verify: fused convolution and F/G on gfx938

`lightop.attention.kda_conv_fg_` takes the TP4 projection results and
updates the verification windows while computing beta and two independent
128-to-3072 projections. The existing KDA recurrence is a separate
operation. The caller owns state allocation, slot validity and acceptance.

The launch uses the input device's cached CU count and the shape of the
verification window. Each wave covers 16 projection columns or 128 convolution
channels. Blocks use two, three or four waves; all layouts keep the same
tap order, MMAC accumulation order and per-slot state writes.

```python
from lightop.attention import kda_conv_fg_, supports_kda_conv_fg

args = (qkv, conv_weight, conv, scratch, scratch_ids, ids, bfg, fg_weight, beta, fg)
if supports_kda_conv_fg(*args):
    convolved = kda_conv_fg_(*args)
    f, g = fg.unbind(0)
```

For `M = rows * steps`, use 4 or 6 steps, `8 <= M <= 24`. All tensors must be on
the same device. Query support before dispatch; unsupported layouts need the
caller's usual path. The support check reads tensor metadata only.

| Argument | Shape | Type | Contract |
|---|---|---|---|
| qkv | M × 9216 | BF16 | contiguous |
| conv_weight | 9216 × 4 | FP32 | contiguous |
| conv | slots × 3 × 9216 | BF16 | updated in place |
| scratch | windows × steps × 3 × 9216 | BF16 | one rollback window per step |
| scratch_ids, ids | rows each | int32 | active window and state slots are unique and in bounds |
| bfg | M × 280 | BF16 | raw beta, then two 128-element vectors |
| fg_weight | 2 × 3072 × 128 | BF16 | contiguous, F then G |
| beta, fg | M × 24, 2 × M × 3072 | BF16 | caller-provided contiguous outputs |

Use non-overlapping buffers. A negative `ids` entry zeroes that row of the
returned QKV tensor and leaves both state buffers alone; beta and F/G are still
computed for padded tokens. Call `lightop.verify.prepare("kda_conv_fg")` to build
without modifying state. Use disposable or restored state for any warmup that
executes the operator: **execution advances the convolution state**. Keep the
buffers live and reuse their addresses for replay.

The wheel includes the HIP source. The first supported invocation loads a
PyTorch JIT extension with strict floating-point flags. The process caches the
launcher; the extension name includes the source and compiler flags. A working
DTK/HIP toolchain and writable PyTorch extension cache are needed to build it.
