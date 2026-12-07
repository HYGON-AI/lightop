# hipblaslt_gemm_per_token_per_tensor

`lightop.gemm_ops.hipblaslt_gemm_per_token_per_tensor(a, weight, activation_scale, weight_scale, bias=None)` 在 gfx938 上调用 hipBLASLt V2。

| 参数 | 形状和类型 |
| --- | --- |
| `a` | 连续的 E4M3FN `[M,K]` |
| `weight` | 列主序的 E4M3FN `[K,N]`，例如连续的 `[N,K]` 权重转置后的视图 |
| `activation_scale` | 连续的 FP32 `[M,1]` |
| `weight_scale` | FP32 标量或连续的 `[1]` |
| `bias` | 可选的连续 BF16 `[N]`，沿 M 广播 |

输入位于同一张 HCU，K 和 N 为 16 的正整数倍。GEMM 使用 FP32 累加，在 epilogue 内应用 scale 和 bias，返回连续的 BF16 `[M,N]`。若 hipBLASLt 找不到混合 scale 模式的算法，算子会把同一个权重 scale 复制到各输出通道，再查询向量 scale 模式。

使用 HIP Graph 时，在同一个宿主线程预热对应形状及 bias 模式，并确保捕获时其 plan 仍在缓存中。每个线程最多缓存 16 个 plan。输入契约与回归用例见 [测试](../../test/ci_tests/test_hipblaslt_gemm_per_token_per_tensor.py)。
