# FP8 paged MQA verification on gfx938

Use `lightop.attention.paged_mqa_logits_verify_fp8` when several queries share one
request's page table. Each query supplies its own length in **cached keys**.
Repeated counts, zero counts and nonmonotone counts are valid. The existing
`paged_mqa_logits` entry point and its backend settings are independent.

| Argument | Type and shape | Layout |
| --- | --- | --- |
| `q` | E4M3FN `[B, S, 64, 128]` | Contiguous, request-major |
| `cache` | uint8 `[pages, 32, 1, 132]` | Each page contains 4096 E4M3FN bytes followed by 32 FP32 scales |
| `weights` | FP32 `[B*S, 64]` | Contiguous, includes query scales |
| `lengths` | int32 `[B, S]` | Contiguous, clipped to the output width |
| `block_table` | int32 `[B, P]` | Unit column stride, at least `ceil(max_context_len / 32)` columns |
| `max_context_len` | int | Positive output width in keys |
| `clean_logits` | bool | Defaults to `True` |

All tensors must be on the same gfx938 device. Use finite inputs and 16-byte
aligned Q, weights and cache pages. Padding **between** pages is supported.
A negative or out-of-range physical page ID contributes zero inside a live
prefix. For each live key the score is the key scale times the weighted sum
of rectified query-key dot products over heads.

```python
from lightop.attention import paged_mqa_logits_verify_fp8

# Reuse request-major inputs without repeating the table or repacking pages.
scores = paged_mqa_logits_verify_fp8(
    query.view(batch, steps, 64, 128),
    cache,
    weights.view(batch * steps, 64),
    counts.view(batch, steps),
    table,
    width,
)
```

The result is contiguous FP32 `[B*S, width]`. Masked positions are negative
infinity. Pass `clean_logits=False` only if the next operation reads at most
the live prefix of each row. The remaining storage can be uninitialized.
Keep the default for a dense operation such as `torch.topk(scores, k)`.

Run `python test/test_paged_mqa_logits_verify_fp8.py` for the FP32 check and
a graph benchmark against the existing flattened paged scorer. The benchmark
pre-expands the reference table outside the timed region. It reports logical
bandwidth, counting a request's live KV once plus Q, weights and defined
output bytes. This does not measure physical memory traffic.
