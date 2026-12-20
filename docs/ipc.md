# TP4 iHC normalization, quantization and AllGather on gfx938

This is a low-level interface for a same-node AITER IPC group with four devices. The caller owns all mappings and must keep them live across graph replays. Use matching headers and runtime, uncached registered buffers and a single ordered model stream. Agree on the format and fallbacks on every rank before entering a collective. Do not use concurrent graphs on one workspace.

~~~python
from lightop.verify import prepare

kernels, finish = prepare("ipc")  # resolve HIP bindings before capture
~~~

The finish kernel consumes a BF16 four-stream residual [6,28672], FP32 gate and square partials [6,28,8] and [6,28], FP32 gate scales and offsets, and BF16 RMS weights [7168]. It rounds to BF16 before dynamic per-token INT8 quantization. Use nearest-even rounding for the projection. The caller chooses the format from the actual consumers:

- KDA: publish six INT8 rows with FP32 scales. Only the six local BF16 rows are retained.
- CSA: also publish BF16 for the indexer. The BF16 plane is available before quantization finishes.

For fused publication, pass four local mapping addresses as a device INT64 vector, the TP rank, slot size and BF16 flag in `fused_gather`. Each peer mapping needs two contiguous slots plus six 128-byte flag rows, initialized to zero. A slot is 43136 bytes for KDA or 129152 bytes for CSA. Keep workspaces separate. Use at least 64 CUs with the full cooperating grid resident. Device epochs advance on replay, and every wave acquires peer data before reading it.

The alternative registered-pool and ring paths use `kernels.gather_quant` and `kernels.gather_ring` immediately after local publication. The ring uses two 128 KiB slots before the fused workspaces. `kernels.peers` resolves the peer addresses during initialization. A missing capability must select the standard collective on the whole group. See [JIT setup](verify_jit.md).
