# Gather whole tensor rows

`lightop.tensor.gather_rows(dst, index, src)` gathers full source rows into a preallocated 2D output. `index` contains one valid index per output row. The gfx936 fast path accepts aligned contiguous FP32 `src` and `dst` with width 8192 and 256 contiguous `int64` indices. Other supported shapes use PyTorch Index Select.

```bash
python3 -m pytest -q test/ci_tests/test_tensor_gather_rows.py
```
