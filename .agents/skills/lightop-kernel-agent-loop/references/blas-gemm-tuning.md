# LightOp 库 GEMM 选优与架构表

适用于 LightOp 调用 hipBLASLt、rocBLAS，或在这些库与本地计算内核之间选优的任务。模型、服务框架、GPU 型号、机器编号、序列长度和 solution index 都从本次工作负载获取。其他库拥有的 grouped/masked GEMM 应沿实际调用方定位其配置入口。

## 1. 先确定实际设备与库

在将执行 GEMM 的容器、rank 和可见设备环境中查询。单设备进程可用下例，多个设备时按服务实际使用的设备分别查询。

```bash
python3 - <<'PY'
import torch
i = torch.cuda.current_device()
p = torch.cuda.get_device_properties(i)
print(p.gcnArchName.split(":")[0], p.multi_processor_count, p.name)
print("torch", torch.__version__, "HIP", torch.version.hip)
PY
```

保留完整 arch 字符串、CU 数、DTK/驱动版本、LightOp 扩展路径，以及进程实际加载的 BLAS 库与构建版本或哈希。可用进程的 `/proc/<pid>/maps` 核对路径。匹配版 bench 的 `--help`、头文件和库决定可用的算法枚举与日志选项。同一 gfx 的不同 CU 数或不同库构建需要分别核验。

## 2. 从模型 prof 定位并还原 GEMM

### 在目标 rank 和阶段找热点

先选代表性 worker、阶段和稳定的几个 step，按 GPU kernel 的累计耗时排序，同时看调用次数和单次耗时。对 Kineto/Chrome 的每个 worker trace 可运行：

```bash
python3 "$SKILL/scripts/profile_gemm_hotspots.py" "$TRACE"
python3 "$SKILL/scripts/profile_gemm_hotspots.py" --step "$GPU_STEP_REGEX" --kernel "$KERNEL_REGEX" "$TRACE"
```

输出逐文件、逐设备分组，包含调用次数、累计和平均微秒，以及可回查的 GPU 时间戳、track 和 correlation。第一次可看全部 kernel，再用实际出现的名称筛选。指定 `--step` 时只统计同 GPU track 上完整落在匹配标记内的 kernel。跨流工作按 launch/flow 另行关联。只有 CPU 标记的 trace 应沿 CPU→GPU 的关联定位，无标记的 graph replay 可用下述回放。多流、多 rank 的 kernel 时间可能重叠，计算关键路径时查看时间线。

### 确认调用来自哪个库

1. 从一个实际 GPU 事件沿同进程的 correlation/flow 回查 HIP launch，再沿 CPU operator、模块范围或调用栈定位框架 wrapper。结合部署版本的 pybind 注册、原生调用点和实际加载的扩展确认后端。以现有 W8A8 为例，LightOp 的 `gemm_w8a8_smooth` 与框架量化 wrapper 都可能直接进入 `_lmslimquant_blaslt_w8a8_bf16_gemm_cached`，再经 `lightop_int8_blaslt::scaled_mm` 提交 `hipblasLtMatmul`。其他 dtype、scale 或版本应检索实际绑定，例如 `rg -n 'm\.def\("_lmslimquant_.*blaslt|hipblasLtMatmul\(' csrc`。
2. 一个 `hipGraphLaunch` 的 correlation 可关联许多 kernel，多个 GEMM 也可能使用同一个 kernel 名。此时在同配置的一次 eager warmup 或独立回放中记录**层名、rank、wrapper、输入及权重的 shape/stride/dtype**。需要区分同名后端时，用该构建支持的库日志或临时拦截 `hipblasLtMatmul`，记录调用方共享库、矩阵描述符和实际提交的算法。若该版本无法回读布局属性，可在建 plan 时记录布局创建/更新参数，再按描述符句柄关联提交。拿回放中的完整 kernel 名、调用次序/次数和邻近算子与原 prof 交叉核对。仅有共享符号或 graph 关联时保留候选归属；逐调用证据不足的耗时按 kernel 族报告。走 LightOp ASM、原生 rocBLAS 或其他分支的形状分别记账。

### 从模型和部署推导 rank 上的候选形状

读取该工作负载的 `config.json`（按模型定位 `text_config` 和量化目标）、线性层构造及权重加载/融合逻辑。先写出逻辑权重 `W[N_global,K_global]`，再查看**这层**实际使用的进程组、分片轴、每个 rank 的本地权重及 padding。对线性层 `Y = X Wᵀ` 可按下表推导。

| 层的实际部署 | 当前 rank 的 N、K |
|---|---|
| 权重复本 | N、K 均为完整宽度。DP 通常改变该 rank 的请求和 token 数。 |
| 沿输出通道切分（column parallel） | N 取该 rank 的输出分片，K 取完整输入宽度。融合 gate/up 或 Q/K/V 时，逐分量核实切分、复制及补齐后再相加；GQA/MQA 的 KV 头可能跨 rank 复制。 |
| 沿输入通道切分（row parallel） | K 取该 rank 参与乘法的输入分片，N 取输出宽度。GEMM 后的归约按另一事件记录。 |
| MoE | 按实际路由与共享专家的各自进程组还原。EP 决定专家归属，专家内 TP 决定权重分片；grouped/masked 的行数、有效 token 和容量单列。详见[MoE size 流程](moe-size-tuning.md)。 |

M 取本次传给该层的二维激活行数。P 端看本步各请求的实际 chunk、序列/上下文切分以及进入线性层之前的 gather；D 端区分普通 decode、draft 和 target verify。verify 要看实际校验的 token 槽位、变长请求与 graph bucket 的 padding。记录“有效行数”和“实际提交行数”，benchmark 复现后者。模型的全局并行度、上下文总长、接受率都不足以单独确定 M/N/K。

### 用实参闭合核验

对一个热点和一个邻近形状，将推导的 `(M,N,K)` 与调用现场的 `X[M,K]`、逻辑权重 `W[N,K]`、输出 `Y[M,N]` 逐项比对，核对 dtype、stride、scale/bias 和 batch。再核对库端 A/B/C/D 的维度、转置和 leading dimensions。例如此处的 packed TN W8A8 以列主序提交权重 A[K,N]、激活 B[K,M]、输出 D[N,M]，库端问题是 (N,M,K)。其他绑定按其真实布局换算。若出现差异，回查融合、局部分片、图补齐和后端回退，保留差异来源。

每条结果注明 rank/阶段/层、prof 次数与耗时、config 和分片推导、实测张量及库端尺寸、后端与命中依据。只有在对应真实 M 上核验支持、输出和时延的记录才进入第 4 节的胜者表。

## 3. 搜索并验证

| 调用路径 | 搜索与回放 |
|---|---|
| hipBLASLt | 用匹配的 `hipblaslt-bench` 或扩展 API 枚举与原始描述符一致的解。可用 `getAllAlgos`、`matmulIsAlgoSupported` 筛选，并用 `getIndexFromAlgo` 记录 index。bench 若支持 `--algo_method heuristic --requested_solution -1`，先核对实际枚举数量。部署要求零 workspace 时剔除所有非零候选。重新按 index 建 plan，核对实际使用的算法或 kernel。 |
| rocBLAS | 从实际日志提取合法参数，用当前版本支持的 tuner（例如已提供时用 `rocblas-gemm-tune --yaml`）搜索。同一问题分别以默认和候选配置在新进程回放。确认本地构建使用原生 override CSV 还是 vendor library 目录，并据此转换。 |
| LightOp 自带 kernel | 对同一输入把当前 dispatch 和可用的原生/ASM 配置作为对照。记录其 mode、slide 或 tile 的实际含义，分别解释各后端自己的 solution 编号。 |

先比较输出。按算子精度契约选独立参考，检查多个输入及 scale，必要时验证尾部、零值、极值和 bias。若契约要求 BF16 逐元素一致，直接检查全输出相等。将方案的 plan 初始化与编译放在预热阶段，使用与服务一致的 graph/eager 模式，同卡同流交错测默认与候选，用 GPU event 同步计时，报告多轮中位数、波动和样本量。接近噪声或可重复性差时保留现有配置。多设备验证各自配对；服务正在共享设备时标注条件，避免把单算子结果外推为服务吞吐。

## 4. 选择文件，追加或更新

对于由 LightOp 分派的 hipBLASLt 和 ASM，以 **LightOp 源码根目录** 为起点，维护 `configs/GEMM_Tunning/<arch>_gemm.csv`。文件名用查询得到的架构基本名，例如 `gfx936_gemm.csv`、`gfx938_gemm.csv`。新架构首次有通过验证的记录时，创建目录和带表头的新文件。相同架构的不同模型共用文件，同架构的不同 CU 记录分别匹配。模型名可作为测量来源，通常不参与 dispatch。

rocBLAS 原生 override CSV 单独放在使用它的服务启动脚本目录，按该库要求的列顺序、原生 M/N/K 和 leading dimensions 写入。追加前按除 solution index 外的完整原生问题描述核对已有行，替换已有解前复测旧解与候选解。

先查看当前读取器按哪些字段匹配、该调用能消费哪些后端或参数。目录中的表、安装后的包资源和运行时实际读入的表要分别核对。旧读取器可能只看 M/N/K 或 dtype+M/N/K，并且只接受显式表路径。此时在隔离副本验证，生产启用前需由读取器支持相应键，或导出只含目标设备和该契约的兼容子表。服务自动发现架构表、额外 CSV 列生效，都要有对应代码和命中证据。

对新记录按以下方式维护：

1. 在运行目录保留原始计时、基线、候选、精度判据和版本信息。准备只含胜者的 CSV。每条记录确定 CU、操作语义、形状、dtype 与布局。实际区分 kernel 的 batch strides、D 的类型/布局、量化与 epilogue、workspace 或库构建也须进入匹配契约。按调用方语义给 `op` 稳定命名，统一同一字段的枚举和值写法。
2. 新键追加；相同键和记录再次写入应无变化；同一键有新胜者时，先与旧胜者复测，再原位替换。变更后端也属于替换。其余算子、架构、CU 和键保持各自的记录。若两条记录在真实读取器中会碰撞，先解决分派歧义。
3. 附带的 `scripts/merge_gemm_winners.py` 面向带设备和契约字段的架构表，默认只预览。首次创建沿用胜者 CSV 表头，其余次序按原表写回。基础表头如下，实测用到的附加契约列应同时进入读取器及合并键。旧表的隐含字段先按原调用核实并迁移。

```csv
arch,cu_count,op,m,n,k,input_type,output_type,compute_type,transA,transB,batch_count,alpha,beta,lda,ldb,ldc,backend,solution
```

```bash
# ARCH 为步骤 1 查询到的基本名；WINNERS 由本次实测获得。
python3 "$SKILL/scripts/merge_gemm_winners.py" --repo "$LIGHTOP_SRC" --arch "$ARCH" --winners "$WINNERS"
python3 "$SKILL/scripts/merge_gemm_winners.py" --repo "$LIGHTOP_SRC" --arch "$ARCH" --winners "$WINNERS" --apply
```

确认替换后加 `--replace`。表头含有 `weight_type`、`ldd`、`stride_a/b/c/d`（四列）、`scale_mode`、`epilogue`、`workspace_bytes` 或 `lib_build` 时自动纳入匹配。batched 行需提供四个 stride，广播或未用的 stride 按其实际描述符填写。自定义的匹配列可重复传 `--extra-key 列名`。运行环境应支持目录文件锁和同目录原子替换；共享文件系统不支持锁时，改在单写者工作副本完成合并后再按项目流程同步。相同键同时提交不同胜者时，依据同一基线重新比较。

## 5. 核验消费路径

启动独立验证进程，避免沿用旧表或 plan 缓存。让实际 wrapper 查询命中键，再检查未命中键仍能走默认路径。对入围 solution 检查支持状态、workspace 和实际提交的 index/kernel；有些 wrapper 对不支持的 index 会静默改用 heuristic。服务脚本须在首次调用 rocBLAS 前将 `ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` 指向同目录的原生表。在新进程中检查该路径，并比较走默认 API 的实际 kernel、全量输出与显式指定胜者 index 的结果。注明实测结论属于离线查表、算子执行、模型 trace 或端到端性能中的哪一步。

方法参考了按真实 token 轴建族、按库版本搜索及分层验证的做法。此 skill 可在本地执行，参考仓库提供额外的捕获和 bench 适配器。[hipBLASLt / rocBLAS 调优流程](https://github.com/Sherlolo/hcu-infer-pilot/tree/994e89a448dcd0019db0c1efc077d233d9689fd0/skills/hipblaslt-rocblas-tuning)
