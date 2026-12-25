# Direct O projection and TP4 iHC post-reduction on gfx938

Use four peer-connected local devices with the same LightOp revision, AITER headers and runtime. The caller owns the live AITER IPC communicator and the registered, uncached input pool. Each rank writes its O projection into that pool immediately before the reduction. Use a different path for overlapping batches, intervening collectives, hooks or a nonzero soft cap.

## Choose the grid before capture

~~~python
from lightop.verify import prepare

# On each rank, set the current device and initialize the AITER communicator first.
ipc_post = prepare("ipc_post")
reduce = ipc_post.negotiate(comm, wide=True)  # all four ranks, once, outside capture

# Run eagerly to warm up, then capture the projection and this call together.
updated, partial, squares = reduce(comm._ptr, projection, residual, post, weight)
~~~

Negotiation uses the communicator's CPU process group. All four ranks must participate in the same order. Any opt-out, device below 72 CUs or common AITER block capacity below 63 selects the default grid for everyone. An unusable communicator or inconsistent AITER block capacity raises before the GPU collective. Retain the returned callable for graph capture and replay. Never retry a failed collective.

The default `ipc_post` launches `min(7*M, 42)` blocks. The experimental `ipc_post.wide_grid` launches up to `min(7*M, 63)`. Its `required_cus` is **72**. Integrations with an existing TP4 capability exchange may select these entry points directly after agreement. The wide entry also enforces the local CU and block limits.

Use a single ordered stream per rank and keep competing GPU work off these devices. The kernel uses 1024-thread blocks with spinning peer barriers. The CU threshold leaves scheduling headroom but cannot guarantee forward progress under contention. On 64-CU devices use the default grid.

## Layout and lifetime

All ranks must supply the same positive shard length `M` and collective order. Use contiguous tensors on the local device. The signed indexing limit is `4*M*7168 < 2**31` (at most 74,898 rows per shard). The registered input pool must hold at least `4*M*7168*2` bytes.

| Tensor | Type | Shape |
| --- | --- | --- |
| projection, at the registered pool base | BF16 | [4*M, 7168] |
| residual | BF16 | [M, 28672] |
| post | FP32 | [M, 4] |
| weight | FP32 | [at least 8, 28672] |
| updated | BF16 | [M, 28672] |
| partial | FP32 | [M, 28, 8] |
| squares | FP32 | [M, 28] |

Each rank reduces its own shard in owner-first order. Persistent blocks fetch up to two rows at a time, including single-row tails. Keep the communicator, registered addresses and graph inputs alive through the last replay. Reuse the pool only after this collective finishes on the same stream.

Both grids advance the same logical signal slots, up to 63 when AITER supports them and 42 otherwise. For more than six rows a default-grid block may service a second slot. This protects legacy callers against a missing peer signal if they accidentally mix grid sizes. It still requires matching versions, rows and collective order on every rank.

## Regression check

On four idle gfx938 devices with AITER installed, run `python -m pytest -v test/ci_tests/test_verify_ipc_post.py`. The test compares all three outputs against one-row reductions with the same inputs, replays graphs, reuses the registered pool and checks signal epochs. See [JIT setup](verify_jit.md).
