# LightOp

LightOp 是面向海光 HCU 的高性能算子库，为 PyTorch 模型的推理和训练提供融合算子与低精度计算能力，覆盖 GEMM、MoE、Attention、归一化、量化等常用计算路径。

## 主要算子

| 类别 | 主要能力 | 接口入口 |
| --- | --- | --- |
| GEMM | 通用矩阵乘、Grouped GEMM、W8A8 / W4A8 / W4A16 量化计算 | [gemm_ops](python/lightop/gemm_ops/) |
| MoE | 专家路由、融合专家计算、数据重排与专家并行辅助算子 | [moe](python/lightop/moe/) |
| 通信 | 单机 IPC 与多机 AllGather、词表 Embedding 交换、MoE INT8 Combine 和卡间同步 | [communication](python/lightop/communication/) |
| Attention / KV Cache | MQA Logits、分页与稀疏索引、RoPE、KV Cache 读写 | [attention](python/lightop/attention/)、[kvcache](python/lightop/kvcache/) |
| 归一化 | RMSNorm、LayerNorm、GroupNorm 及残差融合 | [norm](python/lightop/norm/) |
| 激活与量化 | GELU、SiLU、SwiGLU 融合、INT8 / FP8 量化与反量化 | [activation](python/lightop/activation/)、[quant](python/lightop/quant/) |
| 张量操作 | 对数、最值归约、索引、按行读写 | [tensor](python/lightop/tensor/) |
| 采样 | Top-K / Top-P 等采样辅助算子 | [sampling](python/lightop/sampling/) |
| 视觉与损失函数 | Grid Sample、上采样、CTC / RNNT Loss | [vision](python/lightop/vision/)、[loss](python/lightop/loss/) |

各算子支持的数据类型、输入形状和硬件架构以接口及对应测试为准。

gfx938 上的 FP8 GEMM 支持 [激活逐 token、权重逐张量缩放](docs/migration/hipblaslt_gemm_per_token_per_tensor.md)。

## 安装

请在可访问海光 HCU 的 Linux 环境中编译，预先安装 DTK 及配套的 HIP 版 PyTorch、`setuptools`、`wheel` 和 `ninja`。构建环境可参考 [CI 配置](.github/workflows/pr-test.yml)。

在仓库根目录执行：

```bash
source /opt/dtk/env.sh
python3 setup.py install
```

如需生成 manylinux wheel 安装包，使用 `scripts/` 下的编译脚本：

```bash
./scripts/build_hcu_wheel.sh
```

脚本会检查 DTK、AICC 与 HIP 版 PyTorch，并安装其余编译依赖，产物位于 `dist-manylinux/`。可通过 `./scripts/build_hcu_wheel.sh --help` 查看参数，或用 `--jobs`（或 `MAX_JOBS`）控制编译并行度，例如 `./scripts/build_hcu_wheel.sh --jobs 32`。

## 使用示例

通过归一化分类 `lightop.norm` 调用 RMSNorm；HIP 版 PyTorch 同样使用 `device="cuda"` 访问 HCU：

```python
import torch
import lightop.norm

x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.ones(4096, device=x.device, dtype=x.dtype)
y = lightop.norm.rms_norm(x, weight, 1e-6, out=torch.empty_like(x))
print(y.shape)  # torch.Size([4, 4096])
```

更多调用方式见 [test/](test/)。

### 跨层复用紧凑 KV 缓存

在 HCU 上做 DeepSeek V4.1 Verify 时，如果相邻层共享压缩 KV 和 TopK 索引，只需刷新滑动窗口（SWA）。先在同一条流上执行一次 `reuse_group=6` 的完整 Gather，再原地更新同一对输出缓冲区。以下示例的两层使用相同的 SWA 索引。

```python
from lightop import kvcache

gather = kvcache.dsv4_gather_upconvert_compact_k_cache_paged
refresh = getattr(kvcache, "dsv4_refresh_compact_swa_k_cache_paged", None)
args = (swa_indices, swa_lengths, extra_cache, extra_indices, extra_lengths,
        out, compact_indices, extra_page_size)
gather(first_swa_cache, *args, reuse_group=6)
if refresh is None:  # 旧版扩展
    gather(next_swa_cache, *args, reuse_group=6)
else:
    refresh(next_swa_cache, *args)
```

Q 必须是 6 的倍数。W 是两组索引宽度之和。所有张量须在同一设备上，输出不得与输入重叠。

| 张量 | 类型和形状 | 约束 |
| --- | --- | --- |
| SWA 与额外缓存 | UINT8 `[pages, page_size, 1, 584]` | 页内连续，SWA 页大小为 256，额外页大小为 2、64、128 或 256 |
| 两组索引 | INT32 `[Q, K]` | 连续，SWA 宽度至少为 5，额外宽度大于 0 |
| 两组长度 | INT32 `[Q]` | 连续，值在对应的 `[0, K]` 内 |
| `out` | BF16 `[Q, W, 1, 512]` | 连续，通过 `compact_indices` 读取有效行 |
| `compact_indices` | INT32 `[Q, 1, W]` | 连续，索引指向 `out.view(-1, 512)` |

调用者须保证额外缓存内容、额外索引、两组长度及布局都没有变化，期间没有其他操作改写输出。仅比较张量地址无法确认内容相同。无法保证时请重新完整 Gather。图回放时也应先执行完整 Gather，再刷新后续层。可参考[数值和图回放测试](test/ci_tests/test_dsv4_gather_upconvert_k_cache.py)。

## 测试

安装好 LightOp 及 [CI 所列测试依赖](.github/workflows/pr-test.yml) 后，在仓库根目录执行：

```bash
cd test/ci_tests
python3 -m pytest -v -p no:cacheprovider --tb=short
```

性能结果受硬件、数据类型和输入形状影响，请以对应环境的实测结果为准。

## AI 辅助开发

仓库内置 [LightOp 优化 skill](.agents/skills/lightop-kernel-agent-loop/SKILL.md)。用 Codex 打开本仓库，选择该 skill；CLI/IDE 也可直接输入：

```text
$lightop-kernel-agent-loop
优化 RMSNorm 的 hidden_size=6144 路径，保留其他输入的原有行为。
先验证数值和算子稳定收益，再汇报结果。
```

需要编包时使用 [build-hcu-wheel](.agents/skills/build-hcu-wheel/SKILL.md)。知识索引可离线查询，未缓存的外部证据按需联网获取；缓存默认在 `~/.cache/lightop-kernel-agent/`，不会进入源码或 wheel。详见 [知识检索与缓存说明](.agents/skills/lightop-kernel-agent-loop/assets/lightop-kernel-knowledge/references/corpus-packaging.md)。

### MoE size 选优

支持从模型 `config.json` 或指定 GEMM size 做离线选优，详见 [使用流程](.agents/skills/lightop-kernel-agent-loop/references/moe-size-tuning.md)。

```text
$lightop-kernel-agent-loop 根据 /path/to/model/config.json 做 MoE size 选优。
```

## 许可证

LightOp 使用 [Apache License 2.0](LICENSE)。第三方组件遵循各自的版权与许可证，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
