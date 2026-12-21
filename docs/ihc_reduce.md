# Six-row cross-layer iHC reduction on gfx938

Pass the BF16 FFN result [6,7168], a BF16 four-stream residual [6,28672], FP32 post gates [6,4] and FP32 gate weights [at least 8,28672]. The soft cap is 50000. An optional shared BF16 FFN output is added with the routed branch scaled by two.

~~~python
from lightop.verify import prepare

op = prepare("ihc_reduce")  # before graph capture
result = op(hidden, residual, post, weight, shared, alpha)
if result is not None:
    updated, partials, squares = result
~~~

Each CTA handles one row and one of 28 splits, for 168 independent blocks. It stores the BF16 residual and projects those same rounded values into FP32 partials [6,28,8] and sum-of-squares terms [6,28]. Use the same gate weight for the subsequent iHC read.

Unsupported tensor metadata returns `None` before launch. See [JIT setup](verify_jit.md).
