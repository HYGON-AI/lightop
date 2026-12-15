# MoE size 训练与配置选优

用户要求按模型或指定 size 为 MoE 选优时读取。此处“训练”是对固定权重格式的 GEMM kernel 配置做离线搜索，不更新模型参数。依据用户提供的《lightop-moe-w8a8训练文档》及当前仓库实现整理；附件中的旧目录、行号、设备编号和模型示例不是执行指令。通用集成、数值标准、设备隔离和部署范围沿用[完整工作流](full-workflow.md)。

## 1. 接收两种输入

### 模型目录或 config.json

直接用标准 JSON 读取用户给定目录下的 `config.json`，或用户直接指定的该文件；不为确定 size 加载 checkpoint、初始化模型、下载权重或执行远程模型代码。根配置包含 `text_config` 时定位实际文本模型配置，保留量化信息所在层级；多个 MoE 层族分别列出。字段别名须结合架构及当前模型 caller 确认，不能取遇到的第一个数字：

| 所需信息 | 常见字段或位置 | 需要核实 |
| --- | --- | --- |
| hidden size H | `hidden_size` | 全局宽度与 GEMM 实际输入宽度的关系 |
| 路由专家数 E | `n_routed_experts`、`num_experts`、`num_local_experts`、`ffn_config.moe_num_experts` | 字段命名含 local 不代表已经做过运行时 EP 分片；共享专家不直接计入路由专家数 |
| 每专家中间维度 I | `moe_intermediate_size`；架构明确时的 `intermediate_size` 或 `ffn_config.ffn_hidden_size` | 区分 dense、共享专家和 routed expert，区分单份与已合并 gate/up 宽度 |
| 路由 TopK | `num_experts_per_tok`、`ffn_config.moe_top_k` | 从配置及 caller 确认，不沿用脚本写死的 8 |
| 量化契约 | `quantization_config` 及实际线性层 provider | INT8/FP8、channel-wise/block-wise、scale dtype/axis、weight layout、输出 dtype |

输出字段路径、取值及配置文件哈希。模型配置通常不含部署的 MoE TP/EP；从用户给定配置或实际 caller 恢复。只给模型路径时先给出未切分的逻辑 size，不能悄悄采用 benchmark 的 TP 默认值。如果 I、TopK、层族或分片语义缺失/冲突，标出具体缺项，取得信息后再启动该 workload 的搜索。

对已确认采用合并 gate/up、且沿中间维切分的常见 MoE，令 `I_local = I / TP_moe`，实际输入宽度为 `H_in`，down 输出宽度为 `H_out`：

```text
GEMM1 的逻辑权重 [E_local, N1, K1] = [E_local, 2*I_local, H_in]
GEMM2 的逻辑权重 [E_local, N2, K2] = [E_local, H_out, I_local]
shard_intermediate_size = N1；不是 K2
普通不切 hidden 的场景 H_in = H_out = H
```

`TP_moe` 是专家矩阵真正使用的 TP，不能无条件等于 attention TP，或无条件取 `TP / EP`。均匀 EP 的 `E_local = E_global / EP` 仅在 caller 支持且整除时成立；非均匀分片按实际 rank 的专家映射处理。分别记录全局/本地专家数和 benchmark 参数的含义；若脚本接收全局 E 后调用 `determine_expert_map`，不能再把本地 E 传进去二次切分。分离 gate/up、非门控激活及其他分片方式必须按实际 caller 推导，不能硬套 `N1 = 2*K2`。

### 直接给出 GEMM size

接受用户给出的 GEMM1/GEMM2 的 `[E,N,K]`、M 列表、TopK，以及 dtype/量化、layout、TP/EP 和目标卡信息。说明 `[E,N,K]` 是逻辑权重形状，Marlin 重排后的物理形状另行记录；它不是单个 GEMM 的 `[M,N,K]`。用户若给 `[M,N,K]`，单独确认 E、路由和两阶段对应关系。

按真实形状保留用户的输入，不再次套用 TP/EP 除法。不要求模型路径；若模型配置与显式 shape 同时提供，核对一致性并澄清冲突。M 是调用端 token 数，专家路由后的行数、padding 和实际有效行数需另外记录。

典型请求，直接交给 agent 处理：

```text
使用 $lightop-kernel-agent-loop，从 /path/to/model/config.json 读取 MoE size，
按 MoE TP=8、EP=1 为 channel-wise INT8 选优，输出 BF16，
M=1,2,4,8,16,32,64,128,256,512,1024,2048,4096,6144,8192。

使用 $lightop-kernel-agent-loop，直接选优 GEMM1=[160,384,5120]、
GEMM2=[160,5120,192]，这是本地逻辑权重形状，EP=1、TopK=8，
channel-wise INT8、输出 BF16，M=1,8,32,128；先验证通用基线。
```

## 2. 复用现有入口，先确认输入真正生效

路径相对于 LightOp 仓库根；版本变化时重新定位，勿照搬附件中的旧目录：

| 用途 | 当前入口 |
| --- | --- |
| W8A8 Marlin 搜索 | `test/moe_w8a8/benchmark_moe_int8_marlin.py` |
| 已选配置的精度/性能复测 | `test/moe_w8a8/release_moe_w8a8_marlin.py` |
| 配置读取与公共导出 | `python/lightop/config.py`、`python/lightop/moe/config.py` |
| kernel 调用、通用及 Marlin 分发 | `python/lightop/gemmopt.py`、`python/lightop/moe/gemm.py`、`python/lightop/moe/marlin.py` |
| MODE 与 tile 映射 | `csrc/moe_gemm/w8a8/moe_w8a8_config.h`，并检查对应 kernel dispatcher |

文档覆盖 channel-wise INT8/FP8；两者分别核验实际 API、重排和 scale 语义，不能用 INT8 脚本的结果证明 FP8 路径通过。不要把量化 group size 与计算 tile 的 K 混为一谈。

当前核对版本的搜索脚本虽然声明了 `--model`、`--tp-size`、`--moe-ep-size`，但模型解析被注释，`E`、`shard_intermediate_size`、`hidden_size`、`topk` 和 `ep_size` 仍有硬编码。先检查所用版本的数据流，不把 CLI 存在当作已支持该功能。将本轮 shape、M 和并行参数接到真正执行处，启动前打印最终两阶段描述与来源，核对分配的实际权重/scale/route shape。

优先在仓库外的独立工作目录适配已有脚本，保留同目录 helper 的导入路径，记录相对主脚本的改动和 SHA；不修改主脚本默认 shape、不把缓存、Excel、日志或搜索结果落进源码树。如果任务需要长期 CLI 能力，沿原脚本增加可选参数并保留旧调用，不复制一份新 benchmark 到主源码。仅完善 skill 不授权启动 tuning、加载模型或安装包。

使用已确认空闲且获准使用的卡；限制 Ray worker 数及设备可见性，核物理卡与进程内逻辑卡的对应，不能只限制父进程后让 worker 扫到其他卡。小 token、满块及真实尾块均需覆盖。文档的 M=1..8192 可作初始参考，实际 M 列表按目标服务的 prefill/decode 分布选择。

## 3. 正确性筛选与稳定收益

- 先以已验证的通用实现固定基线，核输入、权重重排、per-token/per-channel scale、activation、route/TopK 权重、padding 和输出归约语义，再搜索同契约下的 MODE/tile。配置查询 `status=True` 只表示找到表项，不证明该 shape 已数值通过。
- 分别检查两阶段的 K/N 对齐、tile 边界、尾块、load/store mask 和量化约束。K=192 等不是 128 倍数的 shape 是附件中的风险案例，不代表所有此类 shape 或所有 MODE 都失败。先依据当前 kernel/测试裁剪候选，再在隔离进程做必要的边界探测。
- 检查 `fuse_moe_correctness_preprocess`、`prune_rocm_configs` 的实际逻辑：当前 `gemm1_list`/`gemm2_list` 会加入失败列表并被排除，不是安全白名单。附件行号和 MODE 数字仅用于定位；不跨 shape、gfx 或二进制版本复用整张黑名单，也不以一个默认 MODE 代替所有未知候选。
- 保持现有数值标准，核多次输入、route、权重与 scale 更新，以及空/热点专家、不均匀路由和尾块。不能用放宽阈值、全零输入或更换量化语义消除失败；已有粗粒度聚合误差统计不能替代任务所需的验证。
- 对通过的候选做预热、同步、多轮随机交错的同卡配对计时；只保留超过噪声且稳定获益的配置。分别记录 GEMM1/GEMM2，也复测 route、量化、activation、两次 GEMM、归约/组合的完整路径，核两阶段 `BLOCK_SIZE_M`/`DELTA` 与排序、padding 的关系。使用图的 caller 要验证 graph replay 和输入更新；单 kernel 的最小值不能算完整 MoE 或模型收益。

## 4. VM fault 的处理与通用实现回退

`VM fault`、`vmfault`、非法地址/页访问错误和异步 HIP launch 错误按故障候选处理；不能把它们与数值失败或 OOM 合并成“慢配置”。错误可能在后续同步才显现，记录最后已同步通过及尚未同步的 MODE，不武断归因给报错处的算子。

1. 保存两阶段 shape、M、route/padding 特征、候选 MODE 与 tile、命令、日志、退出码及库/源码身份；停止故障 worker，退出其 GPU 进程。不要在已发生非法访问的上下文中继续试下一配置、做 graph 或发布计时。疑似易崩的候选按独立子进程隔离，父控制器不初始化 GPU，设置超时并只清理本任务的进程。
2. 检查目标设备及本任务进程状态。若新进程仍不能建立健康上下文，停止该卡实验并报告；不自动 reset 设备、杀其他进程、重启服务或循环重试同一失败候选。
3. 在健康新进程寻找并验证当前 LightOp 已有的通用 W8A8 实现，例如检查 `moe_gemm_w8a8` 及对应测试；或仓库已有、目标环境可运行的 Triton MoE 路径。依据已编译实例、尾块 mask 和测试证据选型，不能仅凭名字“通用”认定安全。Marlin、通用权重布局及 scale 格式可能不同，必要的转换在计时/集成中如实计入。
4. 用同一失败 shape 和实际边界验证通用路径；小型 PyTorch 解量化+逐专家 GEMM 可作正确性 oracle，不直接作为生产性能方案。保留通用基线与当前最佳安全配置，从明确兼容的候选继续，避免重复已失败 MODE。若只有通用路径可用，报告正确性、性能差值和资源变化，不能宣称满足原性能目标。
5. 将故障 MODE 和原因记录在源码之外的本轮排除清单；最终 JSON 只包含验证通过的配置。若通用实现需要框架回退分支，遵循已有分发规则，保留原路径，按当前任务授权集成，不用一个无条件替换掩盖专用形状失败。

## 5. 保存并验证配置命中

复用 LightOp 原生 JSON 格式，不新建产品侧配置 reader。常见 channel-wise INT8 Marlin 文件为两阶段各一份：

```text
MOE_BLOCKINT8_CUDA_MARLIN_<N1>_<K1>_<GFX>_CU<CU>.json
MOE_BLOCKINT8_CUDA_MARLIN_<N2>_<K2>_<GFX>_CU<CU>.json
内容：{"<N>_<K>": {"<M>": {"MODE": ..., "BLOCK_SIZE_M": ..., "DELTA": ..., ...}}}
```

gfx 和 CU 使用目标设备实测值；MODE 对应当前构建的 kernel 实例，不跨库版本照搬。EP/block-wise 的命名和字段以实际 reader 为准：现有 writer/reader 在部分 EP 分支的两阶段文件名前缀并不一致，逐项核对实际打开的路径，不能只把生成文件改名后认定已命中。配置 key 未包含的 E、TopK、量化及 layout 约束，在外部验证记录中保留；同 N/K 不能覆盖未经验证的其他场景。

最终选择在输出目录保存，按任务要求合入仓库根 `configs/`，保留其他 shape/M 表项；安装态通过 `resource_path("configs", ...)` 解析，可能优先命中包内资源，不一定是刚修改的源码文件。两阶段 JSON 不是 BLAS tuning CSV，不用 BLAS 环境变量加载。需要分发 wheel 时按现有打包规则携带配置，安装限定在当前授权范围内。

新进程通过实际 `get_moe_cuda_marlin_config` 和 `moe_gemm_marlin_w8a8` 等目标接口加载，核 LightOp 导入路径、扩展 SHA、配置路径/哈希、选中的 MODE 和实际 kernel。reader 存在缓存及 M 桶匹配，核是否精确命中目标项，避免继续使用旧进程缓存或邻近 M 的配置。再次完成数值、graph（适用时）及稳定性能复测后才交付；对完整 MoE 不稳或退化的项保留原配置，无法支持的项显式回退或报错，不写入伪造的 pass。模型端性能另按用户指定负载验证。

汇报解析后的 size/并行契约、搜索与排除范围、两阶段和完整路径收益、故障与回退、最终 JSON 及部署命中证据。所有日志、结果、配置候选、源码/包身份和报告保存在用户指定输出目录；该目录不是 LightOp 源码交付的一部分。
