# Paired CSA scoring and Top1024 on gfx938

Use one page-table row per request and an even number of contiguous queries per request. For R total rows, supply E4M3FN queries [R,64,128], FP32 weights [R,64], INT32 counts [R], an INT32 page table and a byte view [pages,32,1,132]. Each physical page stores 32 FP8 vectors followed by 32 FP32 scales.

~~~python
from lightop.verify import prepare

op = prepare("csa_top1024")  # before graph capture
result = op(query, cache, weights, counts, table, width)
if result is not None:
    selected = result
~~~

Width is the aligned score capacity. It must be a multiple of four, at least 1024, and covered by the page table. The score matrix must fit in INT32 indexing and the grid can contain up to 65535 column tiles. Counts control each live prefix independently on every graph replay. The operation uses the adjacent-head FP32 reduction tree of the paired reference scorer.

Each scoring block writes a packed histogram for two queries. Capacities up to 65535 use 1024 columns per tile. Larger capacities use 2048 columns per tile and sum the counters in 32 bits. The long-row selector retains every position in or above the cutoff bucket if the set fits in shared memory. Otherwise it narrows the bucket by ten bits and rechecks the size. Large tie sets can stay in the full row through the final pass. The 5120-entry buffer limits temporary storage only.

The output contains INT32 positions [R,1024] in ascending index order. Lower indices win equal-score ties. Rows shorter than 1024 are padded with -1. Both launches use the current stream. Scores and histograms are private scratch. Unsupported tensor metadata returns `None` before launch. See [JIT setup](verify_jit.md).

## Validation

Run `python test/test_top1024_bitmap.py` with the matching LightOp package on gfx938. Add `--bench` to measure both kernels together with 24 rows, 10 warmups and 100 timed graph replays per length. The reported logical KV bandwidth counts 132 bytes per live key once per query pair. Actual memory traffic depends on reuse and intermediate data.
