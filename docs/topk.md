# Top-K with preallocated outputs

`lightop.sampling.topk` accepts an optional keyword-only `out=(values, indices)` argument. `values` has the input dtype and `indices` uses `torch.int64`. Calls without `out` keep the existing behavior.

On gfx936, contiguous FP32, FP16, and BF16 inputs can use the native path when selecting the largest 16 values along the last dimension with `sorted=False`. The supported widths are 256, 512, 1024, and 2048. Supply contiguous outputs on the same device with their last dimension set to 16. Other `out` calls use `torch.topk`.

```python
import torch
from lightop.sampling import topk

x = torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
values = torch.empty((1024, 16), device=x.device, dtype=x.dtype)
indices = torch.empty((1024, 16), device=x.device, dtype=torch.int64)
topk(x, 16, sorted=False, out=(values, indices))
```

```bash
python3 -m pytest -q test/ci_tests/test_topk_out_gfx936.py
```
