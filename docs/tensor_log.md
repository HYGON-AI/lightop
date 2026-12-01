# Elementwise natural logarithm

`lightop.tensor.log(x, *, out=None)` computes the natural logarithm. Supply `out` to write into an existing tensor.

The fast path on gfx936 accepts aligned contiguous BF16 input with 8192 to 524288 elements. A supplied output must be aligned, contiguous, and match the input shape, device, and dtype. Other inputs use the PyTorch operation. The native path is intended for inference and accepts positive, zero, negative, and special values with the same result categories as PyTorch.

```python
import torch
from lightop.tensor import log

x = torch.ones(8192, dtype=torch.bfloat16, device="cuda")
out = torch.empty_like(x)
log(x, out=out)
```

```bash
python3 -m pytest -q test/ci_tests/test_tensor_log_gfx936.py
```
