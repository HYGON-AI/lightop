# Masked expert SwiGLU and INT8 quantization on gfx938

Supply BF16 GateUp [E,C,6144] and INT32 counts [E] with 1 <= E <= 64 (one lane per expert). C is positive and E*C*6144 must fit a signed 32-bit index. Each count must be in [0,C]. The activation soft cap is 10. Pass the all-NaN reduction winner from the reference layout as nan_column; if it cannot be established, use the reference path.

~~~python
from lightop.verify import prepare

op = prepare("swiglu_masked")  # before graph capture
result = op(x, counts, nan_column=nan_column)
if result is not None:
    q, scale = result
~~~

Only rows below each expert count are valid in INT8 Q [E,C,3072]. FP32 scales [E,C,1] are additionally padded with ones through the next multiple of 16, capped at C. Never consume uninitialized padding outside these ranges.

On the first eager call on each device, this operator evaluates the gate
function for every BF16 bit pattern using the original FP32 device instructions.
It caches the 256 KiB FP32 table on that device after a one-time stream sync.
Table reads for magnitudes at or below 2^-26 and at or above 256 share
the exact FP32 endpoint values. NaN encodings keep their own slots.
Warm up once before graph capture to use the table. If capture starts first,
the graph retains the direct calculation. The up branch always evaluates the
original expression. Counts, scales and activations are never cached.

The table kernel uses four blocks per CU and the direct kernel uses two.
Both launch at least 64 blocks for scale padding and process additional live
rows with a grid-stride loop. The 64-expert limit comes from the wave width.

Unsupported tensor metadata returns `None` before launch. See [JIT setup](verify_jit.md).
