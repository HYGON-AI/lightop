# Padded Top8 and shared SwiGLU on gfx938

Pass FP32 router partials [14,M,576], correction bias [576], disjoint FP32 logits storage [M,576], one INT32 valid count, BF16 GateUp [M,6144], an integer pad ID, a renormalization flag and a finite scale factor. The small-batch path accepts 1 through 16 rows.

~~~python
from lightop.verify import prepare

op = prepare("router_topk8")  # before graph capture
result = op(partials, bias, logits, valid, gate_up, pad_id, renormalize, factor)
if result is not None:
    weights, ids, q, scale = result
~~~

The operator writes logits even for padded rows. It returns FP32 weights and INT64 IDs [M,8], plus shared INT8 activations [M,3072] and FP32 scales [M,1]. Padding has zero weights and the supplied ID. The router and activation CTAs have no data dependency.

Unsupported tensor metadata returns `None` before launch. See [JIT setup](verify_jit.md).
