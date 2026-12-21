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

The launch uses two blocks per compute unit (128 on 64 CUs and 144 on 72 CUs), with a minimum of 64 blocks for scale padding. The CU count is cached per device. A grid-stride loop processes additional rows without reading live counts on the host. The 64-expert limit comes from the wave width, not the number of CUs.

Unsupported tensor metadata returns `None` before launch. See [JIT setup](verify_jit.md).
