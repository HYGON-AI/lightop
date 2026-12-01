# Indexed row selection

`lightop.tensor.index_select(x, dim, index, *, out=None, assume_valid=False)` uses the PyTorch behavior by default. Callers with known in-range indices can set `assume_valid=True` to use the gfx936 fast path for aligned contiguous BF16 input along axis 0, with width 1024 and 1024 `int64` indices. `out` is optional and can provide an output buffer of shape `(1024, 1024)`.

```bash
python3 -m pytest -q test/ci_tests/test_tensor_index_select.py
```
