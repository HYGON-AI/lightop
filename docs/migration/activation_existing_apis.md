# lightop.activation 既有接口归类记录

- 按设计文档将 19 个现有 LightOp activation/gating/dropout/drop-path API 直接重导出到 `lightop.activation`。
- 顶层兼容 API 保持不变，分类入口与顶层入口为同一 Python 对象。
- LMSlim 原生入口采用按需加载，导入既有接口时不会注册 LMSlim custom op。
- `test/test_activation_existing_api.py` 检查上面 19 个既有对象的身份，并核对分类包的公开符号清单。

## 新增逐元素接口

- `gelu` / `gelu_out`、`silu` / `silu_out` 是本次变更新增的独立入口，但设备端计算复用 `csrc/kernels/activation_kernels_opt.cu` 中既有的 `gelu_kernel`、`gelu_tanh_kernel`、`silu_kernel`，与 `gelu_and_mul_opt`、`gelu_tanh_and_mul_opt`、`silu_and_mul_opt` 共享同一套激活数学。
- `log` / `log_out` 是新增的逐元素自然对数算子。LightOp 此前没有等价的通用 `torch.log` 实现：`mqa_logits` 是 attention logits 计算，`fuse_logsoftmax` 是 softmax epilogue，二者都不能替代逐元素 log。因此该内核保留在 `csrc/kernels/log_opt.cu`，不属于重复实现。
- 上述 6 个入口由 `lightop.ops_basic` 实现，`lightop` 与 `lightop.activation` 导出同一 Python 对象；非 CUDA 或非 fp16/bf16/fp32 输入的回退行为见各 wrapper。
