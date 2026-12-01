# Elementwise GELU and SiLU

Use `lightop.activation.gelu(x, approximate="none", out=None)` or `lightop.activation.silu(x, out=None)`. The optional keyword-only output lets inference callers reuse a preallocated tensor.

The gfx936 fast path accepts 8192 to 131072 FP32, FP16, or BF16 elements in aligned contiguous input and output buffers. GELU uses the fast path for `approximate="none"`. Other calls use the corresponding PyTorch operation.

```bash
python3 -m pytest -q test/ci_tests/test_elementwise_activation_gfx936.py
```
