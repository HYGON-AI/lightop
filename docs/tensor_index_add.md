# In-place indexed row addition

`lightop.tensor.index_add_(dst, dim, index, src, *, alpha=1, assume_unique=False)` adds source rows to their indexed destinations in place. Use `assume_unique=True` only when every destination index is in range and no index repeats.

The gfx936 fast path accepts aligned contiguous FP32, FP16, and BF16 tensors of width 1024 with `dim=0`, `alpha=1`, and `int64` indices. Other calls use PyTorch. The caller can leave `assume_unique` at its default for repeated indices.

```bash
python3 -m pytest -q test/ci_tests/test_tensor_index_add.py
```
