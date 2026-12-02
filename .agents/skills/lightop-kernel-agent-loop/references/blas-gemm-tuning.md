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

## 2. 从调用现场恢复问题

- 用目标模型和目标阶段已有的 trace、BLAS 日志或张量调用点提取热形状，记录每步次数与耗时。结合 Python wrapper、原生调用、实际 kernel 确认计算归属。只凭 kernel 名不能区分预编译 ASM、hipBLASLt 与 rocBLAS。
- 表中 M/N/K 采用调用方约定，另记它们在 BLAS 描述符中对应的维度。行主序输出用列主序表示时可能交换 M/N 或 A/B。核对 A/B/C/D dtype、计算类型、transpose、leading dimensions、batch/stride、alpha/beta、缩放粒度、bias/epilogue、workspace 和 graph/eager。推测解码要取每个 rank 的实际 verify 行数，prefill 要取 chunk 与并行切分后的实际行数。
- 优先覆盖真实高频形状。M 很多时可按同一算子族测幂次点、真实高频点及边界，再用邻近点提出候选。只有在目标 M 上验证支持、精度和时延的候选，才可作为该 M 的胜者入表。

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
