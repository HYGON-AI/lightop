# Embedding with preallocated output

`lightop.tensor.embedding(dst, index, weight)` looks up rows of a 2D embedding tensor into `dst`. Use one valid index per output row. The gfx936 fast path accepts aligned contiguous FP16 tensors with width 1024 and 4096 `int64` indices. Other supported calls use PyTorch Index Select.

```bash
python3 -m pytest -q test/ci_tests/test_tensor_embedding.py
```
