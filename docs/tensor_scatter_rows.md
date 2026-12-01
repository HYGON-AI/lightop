# Scatter whole tensor rows

`lightop.tensor.scatter_rows(dst, index, src)` copies each source row into `dst[index[row]]` in place. `dst` and `src` must be contiguous 2D floating tensors of the same width, dtype, and GPU, with one `int64` index per source row. Invalid destination indices are ignored. Duplicate destinations have no defined write order. This API is intended for inference.

```python
import torch
from lightop.tensor import scatter_rows

src = torch.randn((256, 2055), device="cuda")
dst = torch.zeros((512, 2055), device="cuda")
index = torch.arange(256, device="cuda", dtype=torch.int64) * 2
scatter_rows(dst, index, src)
```

```bash
python3 -m pytest -q test/ci_tests/test_tensor_scatter.py
```
