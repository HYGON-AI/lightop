# Paired CSA scoring and Top1024 on gfx938

Use B requests with six contiguous query rows each. Supply E4M3FN queries [6*B,64,128], FP32 weights [6*B,64], INT32 counts [6*B], a B-row INT32 page table and a byte view [pages,32,1,132]. Each page stores 32 vectors followed by 32 FP32 scales. Width must be divisible by four and between 12288 and 51200.

~~~python
from lightop.verify import prepare

op = prepare("csa_top1024")  # before graph capture
result = op(query, cache, weights, counts, table, width)
if result is not None:
    selected = result
~~~

Width is the score capacity, not a request length. For each row, counts limits valid keys; lengths may differ within a batch. This API uses the paired FP32 summation tree. Call it only when the reference uses that tree; the ordinary scorer can differ in low bits.

The scorer emits a coarse histogram per pair and key tile. The selector reads only valid scores and returns INT32 positions [6*B,1024] in ascending order. Both launches use the current stream. Partial score rows are private scratch.

Unsupported tensor metadata returns `None` before launch. See [JIT setup](verify_jit.md).
