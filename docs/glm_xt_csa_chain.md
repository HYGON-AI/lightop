# GLM-XT CSA decode on gfx938

`lightop.attention.glm_xt_csa_chain_` launches a ratio-2 overlap compressor on
the current stream. It combines main compression, index compression, two optional
input stashes, paged FP8 index K publication and local Q quantization. It leaves
the existing prefill API unchanged. No framework environment variable is required.

```python
from lightop.attention import CsaChainIndex, CsaChainQueries, glm_xt_csa_chain_

queries = CsaChainQueries(q, head_weights, score_scale, q_fp8, votes)
index = CsaChainIndex(z, index_ring, index_ape, index_weight, index_eps,
                      pages, index_stash, queries)
glm_xt_csa_chain_(
    x, ring, ape, weight, eps, slots, prefix, loc,
    chain_len=t, cache=cache, raw_out=raw, index=index, stash=stash,
    key_scale=1.0, round_cache_to_input=True,
)
```

The in-place operation returns `None`. Unsupported devices, dtypes or layouts
raise `lightop.attention.UnsupportedCsaChainError` before any writes. A caller
with a fallback can catch this specific exception. Build and launch errors
propagate and must not trigger a retry.

For a standalone capability check, `lightop.attention.supports_glm_xt_csa_chain`
accepts the same arguments and returns a boolean without compiling or launching.
The operation checks support internally, so calling it directly avoids checking
twice on the hot path.

This inference-only API has no backward pass. Use a gfx938 DTK toolchain with
hipcc, Ninja and HIP PyTorch. Warm up each specialization before graph capture.
The packaged HIP source is compiled lazily by PyTorch and cached by source,
widths, chain length, page size and flags. Batch and query head counts are dynamic.

## Buffer contract

Let B be requests, T the positive chain length and N = B × T. Inputs use
request-major order. D and I are independent widths in {128, 256, 512}.
All tensors must be on the same device. Metadata is contiguous int32 or int64
unless stated otherwise. Each floating-point scalar must be finite.

| Buffer | Dtype and shape | Meaning |
| --- | --- | --- |
| x, index.source | BF16 [N, 4d] | Two value vectors followed by two gate vectors, d = D or I |
| ring, index.ring | BF16 [slots, 3, 4d] | History at position modulo 3 |
| ape, index.ape | FP32 [4, d] | Bias in A0, A1, B0, B1 order |
| weight, index.weight | FP32 [d] | RMS weight with nonnegative epsilon |
| slots, prefix, loc | [B], [B], [N] | State slot, prefix length, uncompressed cache location |
| cache, raw_out | BF16 or FP8 E4M3FN [rows, D], [N, 3, D] | Compressed keys and the normalized raw window |
| stash, index.stash | BF16 [N, 4d] | Supply both or neither. All input rows are copied |
| index.pages | uint8 [pages, P × (I + 4)] | Per page, P consecutive FP8 rows followed by P FP32 scales |
| queries.query, queries.output | BF16, FP8 E4M3FN [*, I] | Contiguous local query rows and output |
| queries.weights, queries.votes | BF16 or FP32, FP32 [*] | Per-head weights and scaled votes |

Source, ring, stash, cache and raw buffers may have padded row strides with dense
innermost dimensions and no overlapping rows. Other tensors must be contiguous.
Index BF16 vectors must be aligned to I/64 elements, as must input and output
query vectors. Pages must also allow aligned FP32 scale access. FP8 main outputs
use a positive `key_scale` divisor. `round_cache_to_input` rounds normalized
compressed keys to BF16 before FP8 conversion. It does not change the raw window.

The caller is responsible for device-side index values and buffer separation.
Checking these on the host would synchronize the stream.

- Supply nonnegative prefix positions, including offsets that fit signed int64.
  Nonpositive slots or locations indicate padding. Positive slots and active
  checkpoint indices must be within both rings. Odd positions close a block.
  Their `loc // 2` rows must be positive, unique and within both caches.
- Reserve compressed row zero. A chain containing an open or padded position
  clears index row zero and sets its scale to 1e-4 / 448. A fully closed T=1
  batch preserves that row.
- Keep writes disjoint from each other and from live input rows. Raw scratch may
  use unused cache rows. For T=1, `write_ring=True` updates the ring. Optional
  `track_slots` and boolean `track_mask` of shape [B] checkpoint the updated
  state. Use distinct active and checkpoint slots. Longer chains leave commit
  to the caller after acceptance.

## Verification and timing

```bash
python -m pytest -q test/ci_tests/test_glm_xt_csa_chain.py
python test/benchmarks/bench_glm_xt_csa_chain.py
```

The tests use analytically normalized values and a CPU Sylvester matrix for the
Hadamard reference. They compare bytes, including untouched cache rows, scale
storage, stashes and tracked state. For A/B timing, pass
`--reference module:callable` with a separate implementation of the same
argument contract. Disable any dispatch back into this operator in the reference.
The benchmark verifies bytes before timing and reports graph-event microseconds
per call. It measures batches 1 through 4, T=4, D=512, I=128, 64 heads and P=32.
Each timed interval covers six replays of eight calls. Two passes reverse order
and change the random seed. The reported time is the geometric mean of the two
medians over 31 samples after discarding six warm-up samples per pass. This
excludes compilation and Python dispatch.
