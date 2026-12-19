# Optional verify operators

The `lightop.verify` package contains independent inference operators. Importing it does not launch kernels or build extensions. Install the desired operators with their HIP sources and headers. They require PyTorch with HIP, a gfx938 device, a compatible DTK compiler and a writable PyTorch extension cache. IPC operations additionally require the matching AITER runtime and headers.

Choose the target device before calling `prepare(name)` during model initialization. It resolves a single installed module and caches its binding without executing the operator. The HIP extension name includes the source, local headers, HIP version and compiler flags. A cold build during graph capture is rejected. Warm up any additional Triton specializations before capture.

~~~python
from lightop import verify

if verify.VERIFY_ABI == 1:
    binding = verify.prepare(name)
~~~

Each operator documents its return type. A missing optional module raises `ImportError` at preparation. Fall back before launch when an operator is absent or metadata is unsupported. Never retry a failed launch on another path: the first path may have written state or advanced a collective. All members of a communication group must agree on the chosen path before capture.
