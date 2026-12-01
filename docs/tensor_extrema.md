# Last-dimension minimum and maximum

`lightop.tensor.reduce_max(x, *, out=None)` and `reduce_min` return the extreme value and its first index in the last dimension of `x`. Supply `(values, indices)` to reuse preallocated outputs. Indices use `torch.int64`.

The fast path on gfx936 accepts aligned contiguous FP32 input with shape `(1024, 16384)`. Other inputs use `torch.max` or `torch.min`. Tests cover repeated extrema, NaN and infinity, and the sign of a first-occurring zero.

```bash
python3 -m pytest -q test/ci_tests/test_tensor_reduce_minmax.py
```
