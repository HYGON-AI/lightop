# Direct O projection and TP4 iHC post-reduction on gfx938

Use an AITER IPC group of four local devices, with matching headers and runtime. All four ranks must agree on the fast path before capture. The caller owns the communicator and the uncached registered input buffer. Only use this specialization immediately after the O projection writes that buffer on the same stream. Intermediate collectives, overlapping batches, hooks and a nonzero soft cap require a different path.

~~~python
from lightop.verify import prepare

reduce = prepare("ipc_post")  # before capture
updated, partials, squares = reduce(comm_ptr, projection, residual, post, weight)
~~~

The live AITER communicator pointer and the registered BF16 projection [24,7168] must refer to the same group. Supply a BF16 residual [6,28672], FP32 post gates [6,4] and FP32 weights [at least 8,28672]. The kernel starts the sum at the owner of each six-row shard. It stores the updated BF16 residual, FP32 projection partials [6,28,8] and square sums [6,28].

The input buffer is reused only after peer reads complete. Do not retry after entering a collective. This operator needs neither a separate staging copy nor the iHC gather module. See [JIT setup](verify_jit.md).
