# Router and shared GateUp on gfx938

Pass BF16 activations [M,7168] and router weights [576,7168] together with the corresponding INT8 activations, FP32 row scales, N32 packed INT32 weights [112,192,2,64,4] and 6144 FP32 weight scales. M is between 1 and 16.

~~~python
from lightop.verify import prepare

op = prepare("router_gate_up")  # before graph capture
result = op(x, router, q, sx, gate, sw)
if result is not None:
    partials, gate_up = result
~~~

The two independent projections share one grid. The route partials are FP32 [14,M,576] in split order. GateUp is BF16 [M,6144]. A caller may use either its ordinary router reduction or a compatible fused consumer.

Unsupported tensor metadata returns `None` before launch. See [JIT setup](verify_jit.md).
