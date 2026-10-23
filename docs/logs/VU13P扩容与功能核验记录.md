# VU13P 扩容与功能核验记录

## 2026-10-21：200 MHz 与 2 MiB 基础扩容

### 任务状态

目标为 XCVU13P-2FHGB2104I、200 MHz、2 MiB L1、W4A8 1.5 TOPS 和 10 tokens/s。**本阶段只完成基础扩容和功能修复；1.5 TOPS、10 tokens/s 与正时序尚未验收完成。** 当前默认十六 PE 为 128 W4A8 MAC/cycle，200 MHz 理论峰值 0.0512 TOPS。所需后续结构见 [扩容设计](../VU13P_200MHz_NPU扩容设计.md)，不能把该结构的预算数值视为已实现硬件。

### 源码修改

- Direct Array 支持 4/8/16 个物理 PE，默认十六；参数贯穿 Matrix、Matrix/Vector、NPU 与 SoC。4/8 PE 使用原 BRAM 上下文，16 PE 使用十六上下文寄存结构，避免每拍更新时的 BRAM 读写冲突。
- 对齐 P=16 的结果读取上下文和退休标签；结果 BRAM 前增加十六项同步 FIFO，修复连续完成覆盖未排空结果的问题。
- L1 实际容量改为 2 MiB，顶层十六 bank；普通、DMA、面板、Matrix、Complex、Vector 和 CPU 窗口统一 21-bit 地址。参数区排他上限与溢出中间值为 22 bit。
- Complex 三输入 word tag 扩展为 54 bit；修复请求 FIFO 截断写标志、地址 tag 截断、bit20 溢出标志混用、RoPE/FP32 MAC 返回地址标签宽度等问题。FP32 MAC 仍使用 23-bit 返回标签，通过压缩元素数标志容纳高地址位。
- 高半区 group-requant 测试发现请求选择器仍使用 20-bit 掩码；修复为 21 bit。DMA 写入事件不再过滤合法的地址 bit20，保证高半区缓存失效通知正确产生。
- AREF 支持 2 MiB；完整动态 A8、RMS-A8 和 group-requant 描述符允许高地址。原有紧凑 LREF 和 INLINE 字段保留原宽度，明确拒绝不能表达的地址。**通用编译器尚未为所有紧凑 Direct 操作自动生成高地址外部描述符。**
- 编译器、CPU 和 CModel 默认容量与物理 PE 数同步。CModel 不再执行 RTL 已禁用的 INT4 激活乘法；保留 INT4 权重。旧成功断言改为验证拒绝执行、进度为零且输出没有部分写入。
- 审查发现实际 group-requant 只有一个 scale lane，ACCUM 按每三拍一列组织流水。纠正旧的四 lane 周期假设，区分 dot PE 数和 scale lane 数；Engine Data 的实际访存重放不再重复扣除 compact-wide 访存周期。周期模型仍为粗粒度估计，不能替代 RTL 整模型周期测量。

### 已取得的功能证据

以下测试均在 `ua437-tcp-relay` 执行；本机只编辑与管理 Git。

| 测试 | 结果及覆盖 |
| --- | --- |
| PE array，P=4/8/16 | 三种配置均通过；连续同上下文、多上下文、输入回压、种子与类型组合 |
| Direct engine 低半区 | 完整数值回归通过 |
| Direct engine 高半区 | `L1_BASE_OFFSET=1048576`，完整数值回归通过；包括 grouped requant |
| L1 2 MiB | `0`、`0x100000`、`0x1ffff8` 无别名，未对齐错误正确；`0x180000` 面板读取通过 |
| Complex 低/高半区 | 完整回归通过；896 维 RMSNorm、SiLU、动态 A8 与 CModel fixture 逐 bit 一致 |
| CPU/CModel 硬件数值 helper | RMS896、SiLU、FP32 SUM/QK、Softmax/PV、RoPE、A8 与高 1 MiB 重复检查通过 |
| CModel 全回归 | 当前工作树 49/49；隔离提交候选 48/48，额外一项属于未合入的独立任务 |
| 驱动回归 | 驱动、TVM runtime、Direct panel、packed INT4 通过 |
| 编译器候选回归 | 3 项新目标检查、4 项 Direct 调度、73 项模型编译、58 项汇编检查通过 |
| CPU/CModel 真实“你好” | 最大上下文设置 32768，生成 32 token；24,981 条检查点哈希、32 条 top-k、32 条采样 token 全部一致 |
| 三轮事实记忆 | CPU/CModel 均输出“已记住。”、`314159。`、`Qwen 314159。`，自然停止；实际 KV 最大 119 |

Matrix 测量例：P=16，M=1、N=16、K=1024，计算窗口 129 拍，活跃槽 2048、可用槽 2064，稳态 PE 时间利用率 99.2%；完整任务 278 拍。该利用率只适用于计算窗口，不能表示整条指令或整个 token 的利用率。

CPU/CModel 数值对照使用真实完整 ChatML 前缀，没有 teacher forcing、固定 prompt KV 或截短输入。模型包为 `qwen25_v26_hardware_float_32k.npu`，SHA-256：

`785777b41cb537b397d2c331e2bee86d4f83aa1208a305be6f7fb421e694f760`

32K 是当前测试的容量设置；这些样本不等于填满 32K 的实际历史测试。开放三轮测试使用原有三个中文长问题、每轮上限 341、总上限 1023。运行完成与回答质量分别检查，不能只凭进程退出成功判定回答正确。原始输出保留在下述日志目录。

### OOC 环境和首轮诊断

远端 Vivado 2024.2 最初没有 VU13P 器件数据。检查本机已有安装后，仅补充该器件及必需共享数据；rsync 未覆盖已有安装文件，没有修改许可。实际传输压缩后约 760 MB；随后 `get_parts` 返回精确器件，综合正常取得 Synthesis 许可。

首轮综合完成，0 个综合错误、0 个综合 critical warning；后续约束检查发现 XDC 中调用工程自定义 proc 被 Vivado 拒绝，`HD.CLK_SRC` 为空。该轮不作为时序通过结果。修复方式是在生成 XDC 时先解析为 `BUFGCE_X0Y0` 字面值；检查点恢复也明确验证器件、周期和时钟源。

从首轮优化后检查点补设时钟源，只用于定位问题，得到：

| 项目 | 首轮诊断结果 |
| --- | ---: |
| LUT | 142,834 / 1,728,000，8.27% |
| FF | 104,293 |
| 全 NPU RAMB36 / RAMB18 | 570 / 31 |
| DSP | 210 |
| L1 RAMB36 | 512 |
| L1 LUT RAM | 0 |
| Matrix | 50,651 LUT |
| Complex | 40,747 LUT |
| L1 控制与接口 | 19,318 LUT |
| DMA | 7,576 LUT |
| 5 ns 综合后估计 WNS | **−0.639 ns，未通过** |

最差路径从 DMA controller 的 `desc_q[528]` 到 DMA datapath 的 `current_dst_addr_q[0].CE`，21 级 LUT，估计数据路径 5.343 ns。该报告尚未布局布线，并且早于最终高地址修复，不能作为当前提交的最终资源或时序验收。

最终源文件已冻结为独立提交候选，在远端启动完整 NPU OOC，执行综合、布局、物理优化与布线。最终报告未生成前不报告 200 MHz 通过。

### 证据位置

远端长期记录目录：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_200mhz_20261021/
```

CPU/CModel 对照为 `candidate_backend_parity/parity.json`；事实与开放会话为 `cpu_memory.stdout`、`cmodel_memory.stdout`、`cpu_open.stdout`、`cmodel_open.stdout`，对应 JSON 保留配置、实际 KV 长度与退出状态。

远端临时构建及详细回归日志：

```text
/tmp/npu_vu13p_200mhz_20261021/
```

其中 `final_ooc.log` 与 `final_ooc/` 为最终候选 OOC；`baseline_*rpt` 仅为上述失败基线。`complex21.log`、`direct_high.log`、`group_high.log`、`l1_2m.log`、`candidate_compiler.log`、`candidate_cmodel.log`、`candidate_driver.log` 为功能证据。`cmodel_scale1.log` 和 `geometry_scale1.log` 记录修正单 scale lane 后的回归。

### 性能预算及未完成项

`soc/tools/npu_target_budget.py` 是解析包体与计算上界的工具，不执行推理。当前包包含 206 个 Direct W4 张量：W4 code 246,980,608 byte，scale/zero/clip 19,295,360 byte。忽略其他流量后，每 token 至少读取 266,275,968 byte 权重及 profile。

| 上下文 | FP32 KV 历史读取量 | 64-bit/200 MHz、90% 有效带宽的乐观上限 | 10 tokens/s 所需有效带宽下界 |
| --- | ---: | ---: | ---: |
| 1024 | 25,165,824 byte | 4.94 tokens/s | 2.91 GB/s |
| 32768 | 805,306,368 byte | 1.34 tokens/s | 10.72 GB/s |

尚需实现 4096 MAC/cycle 阵列、相应输入与后处理宽度、完整高地址紧凑指令替代导出、板级 DDR 宽接口及 SoC 整模型测试。只有实际完整回答 UART 完成时间达到要求，才可报告 10 tokens/s；当前没有这项实测结果。


### 后续正向修改：分组缩放 II=1

基础扩容提交为 `b86dbca`。在该基线之后，将原先互斥的输入捕获、校正准备与乘法发射改为三个可重叠的弹性级。旧部分和的指数对齐与乘法返回的指数对齐分开处理；返回标签 FIFO 从两项扩大为八项，覆盖固定乘法延迟。乘法器数量、W4 code、zero point、公共指数和最终 RNE 规则不变。

独立模块实测，同一测试夹具对旧、新模块实测，16 列从原来 55 拍降为 25 拍（减少 54.5%）；无回压时连续每拍发射一列。有意阻塞乘法输入时为 29 拍，列号和结果保持正确。4,097 组随机数据、溢出、异常排空与中途复位检查通过。完整 group-requant 的高半区、L1 回压与最终错误返回回归全部通过；CModel 工作树 49/49 通过，缩放发射间隔同步为一。25 拍包含固定的 9 拍尾段，并非声称整个任务只需 25 拍。最终量化 FINAL 的单 lane 调度本轮没有加速。

上述验证日志为 `scale_ii1.log`、`scale_ii1_full.log`、`cmodel_ii1.log`。首个完整 OOC 仍使用 `b86dbca` 的三拍版本；后续单拍版本必须重新综合，不能引用旧检查点证明新版本时序通过。

SoC chat 前端增加 `--clock-mhz`，默认 200，用于将实测周期换算为时间；旧 100 MHz 测试可显式设为 100。该参数不会修改仿真逻辑或证明 FPGA 时序通过，也不改变历史日志的单位。

开放会话的 CPU 结果已完成：第三轮拒绝总结前两轮，并未给出要求的五条 NPU 建议，故语言质量检查不通过。其最大实际 KV 长度为 503。CModel 使用相同数值实现，当前已观察到相同的拒答前缀；两端输出相同不能证明原有量化方案的开放问答质量合格。本轮不以更换器件或扩大 L1 为理由宣布该问题已经修复。


### SoC 集成发现的面板请求截断

增加真实 RV64 小模型检查后，W4A8 独立引擎的数值回归通过，但 SoC 返回全零。分层检查证实 DMA 发出的权重、激活和 L1 实际写入正确，而矩阵发出的 C 写入没有到达存储器。

根因为 `npu_matrix_vector_engine` 内面板请求 FIFO 的载荷仍固定为 1107 bit。三个地址从 20 bit 增为 21 bit 后，实际载荷为 1110 bit，最高三位 write、b_only、compact_a 被截断：写回变成读请求，compact-A 第二个分组也取错地址。新增 `npu_matrix_panel_request_t`，用 `$bits` 推导 FIFO 宽度，消除该硬编码。该问题说明仅验证 Direct 和 L1 两个独立模块不足以确认跨模块的数据通路正确。

修复后的带诊断输出 SoC 测试，RV64 已完成全部 256 个 INT32 结果比较并输出 `SOC_NPU_AOT_PASS`。随后更新旧测试夹具的命令计数：当前持久会话入口包含四条模型命令、一条 DMA fence 和三条事件重置命令，共八条接收、四次 DMA 完成和一次 Matrix 完成，不能继续要求旧入口的四条接收和三次 DMA 完成。无诊断输出的最终 `soc_smoke_final.log` 已通过，周期 275,059，接收 8 条命令、DMA 完成 4 次、Matrix 完成 1 次；该小模型测试没有启用 DDR 时序，不能作为整模型速度验收。

TVM 通用 MatMul 输入验证原先要求两端 dtype 相同，补充 INT8 activation × INT4 constant weight；INT4 activation 和 INT16×INT4 仍明确拒绝。旧 W4A4 小模型重新生成成 W4A8，RV64 输入覆盖完整 INT8 范围；未借助不受支持的乘法模式验收。生成的 C 入口同步修复无中间 tensor 时的 unused-variable 编译失败。39 项 Relax 后端检查通过；静态 AOT 的 15 项检查中 12 项通过，3 项因远端未安装 TVM 而跳过。

另删除 PE 寄存器上下文中同一信号的重复连续赋值，避免 Icarus 报多驱动。Icarus 运行还触发其内部 `recv_real` 断言；这不是功能通过记录，正式数值回归使用 Verilator。

面板 FIFO 截断修复之前的两个完整 OOC 已主动终止，不作当前版本的时序验收。后续必须基于修复后的源码重新执行完整 OOC；上面的资源和负 WNS 数值仅保留为诊断历史。


### VU13P 单 SLR 放置实验

器件检查确认存在 SLR0..SLR3。旧诊断检查点的单 SLR 容量报告显示，SLR0 提供 432,000 LUT、672 个 BRAM tile 和 3072 个 DSP；当前基础设计约占 33.1% LUT、87.1% BRAM tile，资源上可装入单 SLR。该报告不是新版本的最终资源值。

完整 OOC 增加可选的 `NPU_OOC_SLR=SLR0`。不设置时仍可使用全部器件；设置后仅限制放置区域，不增加 false path、不放宽时钟，也不修改 RAM 或 PE 的计算规则。下一个修复后 OOC 将尝试此配置，检查是否能减少跨 SLR 的长连线；只有实际布线结果能决定该实验是否成立。


### 修复版系统回归与当前 OOC

修复后的独立 NPU `system-test` 完成，输出 `TB_SYSTEM_PASS static_commands=20 system_reads=42 system_writes=1 matrix_l1=37 vector_l1=60`；软复位保留待完成任务检查也通过。日志为 `system_final.log`。

CPU/CModel 开放三轮现已全部运行完成：实际 KV 最大均为 503，三轮回答文字逐轮完全一致，均自然停止。但第三轮拒绝提供要求的总结和五条建议，质量结果仍为失败。两端一致性检查通过与问答质量失败同时记录。

另外关闭原始汇编入口残留的 INT4 activation 接受条件，避免手写 Direct 指令绕过模型编译器产生 RTL 不支持的计算模式。INT4 weight、INT4 存储与转换仍保留。四项新目标检查及 58 项汇编检查，共 62 项，在隔离候选通过。

当前完整 OOC 使用 RTL 提交 `bfaba61`，流程提交 `0864702`，5 ns、两线程、SLR0。实际后台日志为：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/vu13p_200mhz_20261021/release_ooc_0864702.log
```

报告完成后保存到同目录的 `release_ooc_0864702/`；进程状态为 `process_status.txt`，真正的时序结果以 `summary.txt` 中 `post_route_timing_check` 及完整 setup/hold 报告为准。此处记录的是启动状态，尚非 200 MHz 通过结论。旧的 `final_ooc/` 和 `ii1_ooc/` 已终止，不能继续引用它们作为当前版本验收。


### 10 tokens/s 的第二个硬件限制

进一步检查实际 RTL，两个 FMA 请求入口最终共享一个物理 FMA；FP16 公共字的四个元素也在当前配置中分四次发射。与本地 Qwen2.5 config 的 24 层、14 个 query head、64 head dimension 结合，得到 1K 历史下完整 FP32 QK/PV 至少 44,040,192 MAC/token。200 MHz 单 FMA 的理想上限只有 4.54 tokens/s；旧整数 QK 程序仅计算 PV 也最多约 9.08 tokens/s。以上均未计 EXP、供数和停顿。

容量工具增加独立的 Attention 下界，显式区分 `fp32-qk` 和 `matrix-qk`，查询 head 与 KV head 分开。`reference_capacity.json` 与 `legacy_attention_capacity.json` 保留计算结果。它们是分析结果，不是模型运行记录。

同时确认现有 SoC 静态导出器还没有采用 CPU/CModel v26 的全部 FP32 算子和 KV 表示。基础算子核验和小模型通过不能替代最新整模型程序的一致性验收。后续必须同步该导出程序，并扩大 Complex 实际算力和输入带宽；当前 1.5 TOPS、10 tokens/s 和完整新程序的 SoC 验收均未完成。


### 正确版本的综合后报告及指数校验简化

`bfaba61` RTL 的优化后综合报告为 144,843 LUT（8.38%）、108,202 FF、570 RAMB36、30 RAMB18。L1 单独为 512 RAMB36，LUT RAM 与存储数组 FF 均为零。5 ns 下估计 WNS 为 −0.488 ns、TNS 为 −222.649 ns，789 个 setup 端点不满足要求；这些仍是布局前数据，不能作为最终时序结果。该结果与此前含错误面板 FIFO 的报告分别保留。

最差 setup 路径从 group-requant 的 `row_shift_q` 经过 FINAL 参数校验、状态选择、数值诊断，再到 LSC 的饱和计数器，合计 25 级逻辑。检查发现指数关系使用了通用 32-bit 有符号连减：

$$
e-127=o-r-a.
$$

对三个无符号 8-bit shift 与 8-bit FP32 指数字段，可严格等价改写为

$$
e+(r+a)=o+127.
$$

`r+a` 最大 510，保留 9 bit；左侧最大 765，使用 10 bit；右侧最大 382，使用 9 bit。FINAL 校验、REDUCE 范围校验和数值诊断同步使用显式位宽，避免有符号长减法串联。没有增加计算延迟、没有修改 Q31 参数、指数合法范围、RNE 或饱和规则，CPU/CModel 的数值公式无需改变。

新增 `tb_npu_matrix_scale_validation.sv`，独立参考保留原 32-bit 公式。远端验证 65,536 个完整 shift 二元组合、262,144 个随机配置及 768 个指数字段/符号/尾数检查，共 328,448 项全部通过；同时比较 FINAL/REDUCE 的错误状态与诊断事件。记录为 `scale_validation.log`。整引擎回归与该修改后的 OOC 另行记录，不能引用旧 RTL 的物理结果作为此修改通过证据。

随后隔离候选的完整 `numeric-integration-test` 通过，包括 v2/v3 宽整数存取、最终 RNE、合法饱和计数、范围错误与 profile 错误分类、L1 回压。日志为 `narrow_group_integration.log`。

注意随机 FP32 位模式绝大多数是非法缩放因子，不能据此声称覆盖合法配置。测试进一步穷举全部合法 `activation_shift+row_shift<=126` 与 `output_shift=0..126`，新增 1,032,256 个有效配置；总计 1,360,704 项全部通过，日志为 `scale_validation_exhaustive.log`。该扩展只增加测试，不修改 OOC 正在使用的 RTL。

### SoC 综合入口的扩容配置

发现直接调用 SoC Tcl 时仍默认 1 MiB，且沿用 Artix-7 的全核 100k、计算引擎 70k LUT 预算。直接 Tcl 容量同步为 2 MiB。VU13P 的设计预算改为查询实际器件容量后，全 SoC 使用 80%、Matrix/Vector 加 Complex 使用 70%；当前器件分别为 1,382,400 与 1,209,600 LUT，为 DDR 和板级逻辑保留余量。该预算不是实际资源统计，更不代表可以忽略时序和存储组织。历史 7 Series 显式运行仍使用 100k/70k；物理资源上限、L1 全 BRAM、计算引擎与全核 LUT RAM 检查均保留。

远端 `test_fpga_target.tcl`、`test_soc_fpga_acceptance.tcl`、`test_npu_ooc_config.tcl` 全部通过。同步修正文档的 200 MHz/5 ns、2 MiB 和实际脚本路径，避免把历史目录名误认为当前周期。

### 软件频率及利用率统计同步

SoC Make 与 CPU 目标频率配置改为 200 MHz；仅修改配置值，没有改变 CPU/cache 的结构。BSP 默认 `SYSTEM_CLOCK` 改为 200 MHz，MHz 宏由该值推导，UART 分频因此使用同一频率。SoC 整轮统计工具默认改为 200 MHz，历史报告可用 `--clock-hz 100000000` 重算。CPU 参考的 RTL 周期换算同步为 200 MHz；Matrix 全程利用率分母不再硬编码旧四 PE，而读取公共 CModel 的物理 PE 常量。

远端 27 项前端/整轮统计回归通过；隔离 C++ 后端以 `-O3 -Wall -Wextra -Werror -Wpedantic` 编译成功，RV64 裸机小模型重新构建成功。频率统计设置本身不构成时序通过或速度达标证据。

使用窄指数校验 RTL 和最新频率配置，重新构建整个 Verilator SoC 后，小模型再次通过：`cycles=275059 accepted=8 dma_done=4 matrix_done=1`，256 个 W4A8 输出均正确。日志为 `clock200_soc_smoke.log`；此测试仍没有启用 DDR 时序，不将它计为整模型速度结果。

窄指数版本的完整 OOC 已在远端以两线程、5 ns、全器件可放置配置运行，日志为 `narrow_ooc_53edc10.log`，最终报告目录为 `narrow_ooc_53edc10/`。另外两个 `bfaba61` RTL 的 SLR0/不限区域运行保留为物理放置对照；它们不能替代窄指数版本的最终验收。

### DMA 请求寄存隔离与读写响应顺序修复

窄指数版本综合后为 145,228 LUT（较基线增加 385）、108,221 FF；估计 WNS 为 −0.626 ns、TNS −370.898 ns。最差路径改为 DMA 描述符经过突发长度选择、两级 MIF 仲裁、L1 返回控制，最后到地址寄存器使能，共 21 级逻辑。此轮不能称为面积改善，也没有达到 5 ns 时序。

在三个 MIF 请求入口各增加两项标准寄存 FIFO，载荷使用局部 packed 类型并由 `$bits` 确定位宽。`CUT_READY` 使上游 ready 只取决于队列占用，切断跨越两级仲裁的组合返回。队列每拍仍可持续接收一项；回压转满后的重新接收可能多等一拍。idle 同时检查入口与出口队列，activity 仍只统计实际握手，不把阻塞中的非空队列当作持续进展。

专门的三源测试发现了原有 MIF 返回顺序问题：同一 DMA 读写重叠时，AXI B 已经返回，而 R 中间有空拍，旧实现把零数据写确认先送给没有类型标签的 MIF 返回口。实际复现为 `write response bypassed DMA read beat=0 data=0000000000000000`。修复后，AW/W/B 可以继续与读事务重叠，但写确认等整个已接收读窗口及两项读返回缓存排空后才交给 DMA。还修复空读窗口同拍接收新请求时，状态机退出 IDLE 的更新覆盖新事务的问题；仅修返回顺序而没有该保护时，测试可复现超时。

旧 lookahead 测试人为先等待 MIF 写确认、然后才提供 R 数据，与无类型标签返回口所需顺序不符。改为先允许 AXI B 早到、明确断言 MIF 不提前报告完成，再送完全部 R，最后核对写确认。新测试同时核对存储模型中实际读写事务交叠，避免只观察 AW 当拍是否已有 R 而漏计合法的握手相位。

`mif_cut_duplex_after.log` 已通过：360 拍有序读、16 次正确写回、AXI 读写事务实际交叠、三客户端回压及待完成请求复位均正确。`cut_memory_final.log` 包含仲裁、八项读前取、读写并行和存储检查；`cut_system_final.log` 的整核及软复位保留任务回归也通过。新增 `make -C rtl mif-system-path-test`，并纳入 `memory-test`，不依赖完整模型即可复现该类错误。

这些修改不改变整数/浮点算子或量化公式，因此不替换 CPU/CModel 的数值 kernel。CModel 的粗粒度周期估计仍不代替这些逐拍 AXI 检查；没有用修改估计周期的方式宣布推理加速。当前跨客户端仍按 owner 窗口轮换，同一 DMA 窗口内的读写重叠不能解释为任意客户端都可同时占用返回口。

RV64 整体复核 `cut_soc_smoke.log` 已通过，所有 256 个输出正确：`cycles=277225 accepted=8 dma_done=4 matrix_done=1`。相较未加入口隔离的 275,059 拍增加 2,166 拍（约 0.79%）；不能称为该小模型的周期加速。此处用有限的队列延迟换取明确的时序隔离，并修复此前没有覆盖到的响应顺序错误；是否达到 200 MHz 仍需新版本的布线结果。

旧 RTL 的 SLR0 放置结果约为 WNS −1.57 ns，不限区域约为 −1.83 ns，均不满足 5 ns，且尚未完成布线。物理优化正在处理 L1 bank 数据返回和高扇出信号，不能再把综合前的估计当作物理结果。完整 OOC 流程因此增加 `post_place.dcp`、布局后 summary 和 32 条 setup 路径报告，以便直接诊断与复用实际放置，时钟约束与最终 setup/hold 检查不变。远端流程配置回归通过。

### 面板地址回归的 2 MiB 范围修正

扩大存储容量后，旧 `tb_l1_panel_address` 仍使用 20-bit panel 地址，并将 `0xfff88+128` 判断为越界；在 2 MiB 物理容量下，这其实是合法区域。测试现使用 21-bit 地址，将最后 128 byte 的有效开始位置设为 `0x1fff80`、越界位置设为 `0x1fff88`。地址图案函数及普通客户端操作数同步扩展；并未放宽硬件范围检查。当前 RTL 的普通与对齐面板测试均通过，记录为 `panel_2m_address.log`。

### 面板返回测试遵守有效握手周期

面板测试原来在 `valid && ready` 完成并撤销有效标志后，继续检查实时返回数据。该数据此时不再受接口保证；旧 BRAM 保持值恰好掩盖了测试问题。测试现于有效返回期间保存完整面板，再核对保存值；回压稳定性检查仍直接观察实时接口。未修改 RTL，也未跳过任何有效数据比较。当前已提交 RTL 的普通与对齐测试均通过，记录为 `panel_sampling_baseline.log`。这使后续返回 FIFO 实验不必维持接口未规定的无效周期数据。

### L1 BRAM 输出寄存与面板返回流水

L1 bank 增加第二级同步读出寄存器，保留 1R1W、逐 byte 写使能和无数据复位。普通客户端的完成标签同步增加一级，返回信用从三项增加为四项；每拍发射能力保持不变。面板使用八项标准寄存 FIFO 保存 bank 数据及返回标签，信用覆盖在途 BRAM 读与 FIFO 占用。面板输出回压不再冻结 bank 的旧读值，普通客户端可以继续使用空闲读端口。八/十六 bank 可连续发射面板片段；四 bank 保留完整面板出口寄存级。FIFO 明确使用寄存存储，没有引入大规模 LUT RAM。

相同随机输入、1000 个混合位宽面板、并行普通读和长输出停顿的比较：

| bank 数 | 原结构周期 | 新结构周期 | 结果 |
| --- | ---: | ---: | --- |
| 4 | 6512 | 6570 | 增加 0.89%；额外读寄存延迟大于此规模的重叠收益 |
| 8 | 7970 | 4577 | 周期减少 42.57% |
| 16 | 5352 | 3119 | 周期减少 41.72% |

`l1_pipeline_direct.log` 的 4/8/16 bank 地址旋转、INT4 权重存储、错误地址、普通读写争用和随机回压检查全部通过。改进后的回压检查还要求：面板保持有效且数据不变时，普通读必须在解除面板回压前完成。

CModel 原来的实际移位只写死两个级，即使更改延迟常量也不会改变推进。现改成按级数推进的弹性三级返回，写完成的寄存等待也同步增加一级。公共参考配置、LSC 功能配置及 RTL `L1_CONFIG[47:40]` 均报告三拍；动态 A8 的两处周期预期各增加一拍，未改量化数学。`l1_cmodel_pass.log` 为 48 项全部通过。

修正 Direct-L1 测试显式选择物理 PE 数；默认四 PE 测试继续执行原有独立的 95% 要求，而非在继承十六 PE 后沿用四 PE 的周期界限。普通与延迟尾包分别为 408/411 个命令周期，计算窗口利用率 99.6%/98.4%；这不是十六 PE 的全核利用率。两组测试的多客户端地址包改为 21 bit，去掉原 20-bit 兼容补位，避免第二客户端地址错一位。`l1_direct_final.log` 和 `l1_memory_acceptance.log` 分别核对 Direct 结果和 Matrix/Vector 并行读、未确认写回、四个在途返回。

整核与软复位测试通过（20 条静态指令、42 次外存读、1 次外存写）；`l1_memory_final.log` 的 MIF 读写并行和普通存储测试通过。RV64 全 SoC 小模型的 256 个输出正确，记录 `l1_soc_smoke.log`：277306 周期、8 条接收、4 次 DMA、1 次 Matrix。较入口隔离版本增加 81 周期，约 0.029%；DDR 时序仍关闭，不用于整模型速度验收。

候选完整 OOC 以 5 ns、两线程、不限定 SLR 启动，日志为 `l1_pipeline_ooc.log`，187 个源文件摘要为 `l1_pipeline_ooc_sources.sha256`。运行中的源文件保持冻结；正式文件仅修正文中“三项信用”为“四项”的注释，与冻结候选的逻辑相同。最终物理时序仍待报告，不以 BRAM 输出寄存的写法推断通过。

入口隔离版本 `76bdc7d` 的综合结果为 147130 LUT（器件的 8.51%）、113126 FF、585.5 个 BRAM tile、210 DSP；综合估计 WNS 为 −0.132 ns，仍不通过。旧版本布线的中间 WNS 进一步恶化，说明原先仅看综合估计是不充分的；不能把此轮功能通过解释为 200 MHz 达标。

16-bank 原结构比较记录为 `l1_baseline_16split.log`。未拆分的生成 C++ 在 GCC 15 的两个翻译单元上持续优化十余分钟；只停止本次旧比较的编译树，改用与候选相同的 output-split 设置，并禁用 PCH 强制注入与 ccache 后，9.19 秒构建完成。没有改变 Verilator 的逻辑优化设置、RTL 或随机输入，所以周期结果仍可直接比较。

### 200 MHz 时间基准及真实 DDR 工作区功能验证

发现 SoC C++ 仿真器仍按 5 ns 半周期推进，即实际模拟 100 MHz，而软件已设置 200 MHz。新增公共 `npu_soc_sim_clock.h`，由 Make 的 `PIPELINE_TARGET_CLK_MHZ` 生成频率宏；默认 200 MHz 时半周期为 2500 ps，并访问每个 0.5 ns 时间点，保留 CPU 中 #1 ns 行为延迟的触发。smoke 与 chat 前端共用该实现。单位测试用独立时间计数和延迟事件核对 200/100/120 MHz；当前 200 MHz 的 5 ns 周期能够精确表示。这只是行为仿真的时钟，不代表布线时序已经满足。

新增 `make -C soc sim-smoke-ddr`。测试开启 DDR 时序模型，把完整生成程序的工作区放到 `0x1000010000`，仍由通用 DMA 和 NPU DMA 完成搬运。C++ 还要求真正观察到 NPU 向高地址 DDR 的读与写，避免只打开开关却继续访问片内 RAM。裸机 Make 记录编译配置，切换工作区选项时会正确重编译，后续同配置执行不重复编译。

两种配置均通过完整 RV64 程序及全部 256 个 W4A8 数值检查：

| 功能配置 | 时钟 | 完成周期 | NPU DDR 读事务 | NPU DDR 写事务 |
| --- | ---: | ---: | ---: | ---: |
| 原片内工作区 | 200 MHz | 277306 | 0 | 0 |
| DDR 工作区及延时模型 | 200 MHz | 308969 | 3 | 3456 |

记录分别为 `soc_200mhz_ram_smoke.log`、`soc_200mhz_ddr_smoke.log`，公共时钟检查为 `soc_sim_clock_test.log`。两次均为 8 条接收、4 次 DMA、1 次 Matrix，UART 输出 `SOC_NPU_SMOKE_PASS`。DDR 模型保持现有行命中/冲突等待和 `tCCD=2` 设置；这不是板卡 DDR PHY 的实测参数，且该小模型结果不用于推断 10 tokens/s。CPU 结构与缓存组织没有修改。

### FP16 公共字流水的可扩展配置与物理结果

修正 `npu_mixed_fma_word_pipeline` 在四个 FP16 元素配置下的空切片和多余 pending 阶段。共同端口保持 64 bit；一、二、四条物理 FP16 通路分别用四、二、一拍发射完整数据字。FP32 仍使用低 32 bit，标签、clear、RNE 和输出回压规则不变。正式 Complex 默认仍为一条 FP16 通路，本次没有在供数能力未验证时扩大默认数量。

远端 `full_word_fma.log` 对三个配置分别完成 18432 项数值、标签、交错格式、停顿与清除检查，共 55296 项。连续 FP16 输入的 2048 个数据字分别使用 8192、4096、2048 次物理发射，发射区间没有空拍；总完成周期为 8207、4111、2063。该结果只说明独立组件的供数充分时吞吐，不代表整个 Complex 的实际利用率。

新增独立组件 OOC 入口 `mixed-fma-word-ooc`，默认检查四条 FP16 通路。首次 5 ns 布线结果 setup WNS 为 +0.089 ns、TNS 为零，但 hold WNS 为 −1.418 ns、696 个失败端点，因此明确失败。该结果没有作为 200 MHz 验收。完整 NPU 的旧 SLR0 版本也已返回布线失败：setup WNS −2.371 ns、TNS −88725.308 ns，hold WNS −1.338 ns。最差内部 setup 路径从 L1 请求地址经过 11 级逻辑到 BRAM 写使能，数据延迟 6.921 ns，其中布线 5.741 ns。

部分 hold 路径起点为没有真实布线的 OOC 虚拟输入端口。新增可选 `NPU_OOC_PARTPIN_SLR` 物理上下文：从实际器件所选 SLR 的 SLICE 范围设置端口 `HD.PARTPIN_RANGE`，保持 5 ns、0.2 ns 时钟不确定度及 1 ns 输入/输出预算不变。未设置时行为保持原样；没有增加例外或修改源时钟延迟。单独比较结果保存在新目录，不能覆盖原失败报告。配置回归已通过，实际布线尚在执行。

组件流程还记录综合配置及 post-synth DCP 的 SHA-256；恢复运行必须验证器件、周期、物理通路数量、标签位宽、文件摘要和实际检查点时钟，避免把不同规模的检查点混用。

### L1 bank 命令寄存与四拍返回

针对实际布线报告中请求地址到 BRAM 写使能的长路径，在每个 bank 增加命令寄存器：读写使能复位，地址、写数据和逐 byte 写使能不作数据复位。仲裁不再直接驱动固定 BRAM 的端口。载荷使用局部 packed 类型，读写有效位独立保存，避免不同 always 块写同一 packed 对象产生 MULTIDRIVEN 警告。

普通客户端的完成标签与面板返回标签各增加一级；返回信用扩为五项，面板仍使用八项 FIFO。未完成写标志和 idle 包含新寄存级，不能在实际写入 BRAM 前提前报告完成。CModel、公共参考配置、LSC `L1_CONFIG` 均同步为四拍；数值算子、权重码和量化公式不变。

独立 4/8/16-bank 测试通过，1000 面板随机回压周期仍为 6570/4577/3119；整核 20 条静态指令、软复位、Matrix/Vector 并发读及 MIF 全双工顺序测试通过。CModel 48 项通过，记录 `bankcmd_cmodel.log`。4-PE Direct-L1 的 64 组 M=1,K=511 运算窗仍达到 99.6%，延迟尾包为 98.0%；增加的读延迟未造成该窗口内持续空拍。它不代表十六 PE 的同等利用率。

旧存储测试仅等待四拍，新增寄存后合法面板读需要五拍，导致超时。测试现允许最多十六拍，并记录实际等待：写四拍、读五拍；继续逐项比较全部有效数据、状态与回压稳定性。未放宽数值检查。排队写冲突测试也按实际返回容量填满信用，明确确认“请求头为读、请求尾为写”，避免新增信用使测试不再覆盖原冲突场景。

200 MHz、DDR 时序启用的 RV64 全 SoC 小模型再次通过 256 项 W4A8 结果：309148 周期、8 条指令、4 次 DMA、1 次 Matrix、DDR AR=3/AW=3456，记录 `bankcmd_soc_ddr.log`。相较读出寄存版本增加 179 周期（约 0.058%）。该结果证明功能，不能证明新增寄存已达 5 ns，更不代表整模型 10 tokens/s。

### 十六 PE 的前取窗口与有效供数

实际测得旧两项 A/B FIFO、三组请求距离不能隐藏四拍 L1 返回。在十六 PE、十六 bank、M=1,N=16,K=511 的相同输入下，虽然 A 缓存只读 64 次、B 面板只读 64 次，计算窗口仍有大量空拍。将两个标准 FIFO 改为可配置深度，十六 PE 默认八项；A 缓存安全信用和 B 前取距离均使用深度加一。四/八 PE 默认保持两项。所有地址、复用范围和存储分配继续由指令指定，没有加入针对模型的固定 A 缓存容量。

| 同一 64-group 测试 | 原两项 FIFO | 八项 FIFO |
| --- | ---: | ---: |
| 普通命令周期 | 297 | 213 |
| 普通计算窗口周期 | 149 | 65 |
| 普通计算窗口 PE 利用率 | 42.9% | 98.4% |
| 四拍尾包停顿命令周期 | 301 | 216 |
| 四拍尾包停顿计算窗口周期 | 153 | 68 |
| 尾包停顿计算窗口 PE 利用率 | 41.8% | 94.1% |

记录为 `operand_baseline_16.log` 与 `operand_depth8_16.log`。普通命令周期减少约 28.3%，不改变该测试的 DDR 读取次数；该结果不是整模型的 tokens/s。

另以 K=1023、128 个 group 执行严格数值和 95% 运算窗要求：十六 PE 普通/尾包命令为 341/344 拍，窗口为 129/132 拍，利用率为 99.2%/96.9%，全部输出正确，记录 `operand_final16_numeric.log`。较长 K 仍使用同样八项 FIFO，不随 K 增长复制硬件。测试初次扩大 K 时暴露旧 A/B 区域相交，已调整测试的 B 起点，使各区域不重叠；没有通过更改期望数值绕过问题。

缓存信用测试覆盖 4/16 PE × 2/8 项深度，先填满全部 FIFO 与返回暂存槽，确认额外请求停止，再分别停顿 A 读、B 返回和计算。四组均按原顺序得到正确结果，信用完全归零。普通 W8 结果含正负操作数，避免仅用全正数漏查配对错误。PE 累加 context 入口按实际 4/6-bit 宽度显式转换，消除十六 PE 配置的隐式端口截断警告。

DDR 时序开启的 200 MHz RV64 SoC 小模型再次通过全部 256 个输出，完成仍为 309148 周期。该小模型没有形成足够长的连续输入，因此不能从周期不变否定前取改进，也不能据此宣称整体加速。记录为 `operand_soc_ddr.log`。CPU/CModel 的算子数值公式保持不变；CModel 的粗粒度周期估计没有伪造该 RTL FIFO 的逐拍空闲消除。

`797c34b` 的完整 NPU OOC 已在远端启动，源文件冻结并保留 187 项 SHA-256；使用 5 ns、两线程、SLR0 放置及显式端口物理范围。该运行不含随后八项 FIFO，二者的结果必须分别记录。日志为 `bankcmd_ooc.log`，此处未宣布 200 MHz 达标。

最终 `operand_modes_final.log` 已通过通用阵列 context 测试、全部 Direct 多位宽/seed/饱和/连续 tile 测试，以及四 PE、四 bank 的真实 L1 回归。四 PE 的 K=1023 正常/尾包窗口为 513/517 拍，利用率 99.8%/99.0%；十六 PE 的同组结果见前表。新 FIFO 参数没有降低低 PE 配置原有能力。两个公开入口分别支持选择真实 L1 的 PE/bank 数，以及一次运行全部缓存信用配置。

八项前取版本 `5378189` 的完整 NPU OOC 也已独立启动，记录 `operand_ooc.log`、`operand_ooc_sources.sha256`。与 bank 命令版本相比，仅四个 Matrix 文件不同，其余源文件一致。两个目录分别保存布线结果，不在运行期间修改源码。新版本已经通过功能，不代表它已通过 5 ns。当前所有正式提交的代码、脚本和文档已直接同步到远端工程目录；构建继续使用对应冻结版本。

端口范围比较现已结束，明确判负：独立四路 FP16 组件从原无附加范围约束的 setup +0.089 ns，变为 setup −9.034 ns、TNS −86.190 ns；hold 仍为 −1.954 ns、684 个失败端点。范围约束没有解决 OOC 外端 hold，反而造成新的 setup 问题，记录 `word4_partpin_ooc.log`。该选项仍默认关闭，不将它设为正式通过条件，也不修改 IO 延迟或时钟来掩盖失败。两个完整 NPU 候选将保留已经计算的 post-synth 检查点，后续布线取消该附加端口范围；原比较目录和结果不覆盖。

### 按最新要求改为 1024 MAC，连续 group 组件三端对照

用户将阵列规模调整为 W4A8 1024 MAC/拍。新通用组件采用 8×16 个 PE，每 PE 复用八个 4×8 基元；W8A8 和 W16A16 分别为 512/128 MAC/拍，200 MHz 下理论峰值分别为 0.4096/0.2048/0.0512 TOPS。先前 4096 MAC 候选不再作为当前默认规模。

`npu_matrix_stream_tile` 将 A/B、首尾标志和 tag 一起保存在两项寄存 FIFO。四组本地累加上下文隐藏计算与逐行输出之间的等待，结果每拍输出十六列 48-bit 部分和。共享 PE 增加默认关闭的 `STREAM_GROUP_INIT`：首个乘积初始化对应上下文，后续拍正常累加。传统调用方固定首拍输入为零，保留原 reset、seed、shift 及数值行为。浅上下文和 tag 明确使用寄存存储，避免推断大 LUT RAM。

远端 CPU 整数计算与现有 CModel Direct 先逐项核对 18432 个参考结果。参考覆盖 16×32 区域，以两条既有 N=16 指令组成，供不同 tile 形状选择对应元素；这不是增加原生 N=32 指令。随后 RTL 读取这一独立参考，同时与 testbench 的整数点积比较。8×16 正式规模在三种位宽、无停顿/长输出停顿下共通过 9216 项检查；2×4 小规模另外通过 576 项。

| 8×16 组件 | W4A8 | W8A8 | W16A16 |
| --- | ---: | ---: | ---: |
| 有效 MAC/拍 | 1024 | 512 | 128 |
| 无停顿有效发射数/发射区间 | 192/192 | 192/192 | 192/192 |
| 无停顿总完成周期 | 202 | 202 | 202 |
| 长输出停顿有效发射数/发射区间 | 192/226 | 192/226 | 192/226 |
| 长输出停顿总完成周期 | 280 | 280 | 280 |

长输出停顿测试每 97 拍暂停 61 拍，检查输出数据保持、group/行/tag 顺序以及上下文复用。不能将受下游持续停顿时的 84.96% 发射比例报告为 95%；无停顿运算区间才是 100%。记录为 `stream_tile_1024_stall_final.log`，公开复现入口为 `make -C rtl/engines matrix-stream-tile`。

原有 packed、紧凑 W4A8、位宽、seed、饱和和 shift 回归通过；共享 PE 的默认模式又通过完整 RV64 小模型：200 MHz、DDR 时序启用、309148 周期、8 条指令、4 次 DMA、1 次 Matrix、256 个输出正确，真实 DDR AR=3/AW=3456。记录为 `stream_pe_soc_ddr.log`。此回归的整核仍是原十六 PE，不能把它当作 128 PE 已接入 SoC 的证据。

新增独立阵列 OOC 入口 `matrix-stream-tile-ooc`，使用实际 VU13P、5 ns、0.2 ns 不确定度、1 ns IO 预算及两线程；检查 setup 和 hold，保存配置、检查点摘要和资源报告。远端冻结源码运行记录为 `stream_tile_1024_ooc.log`，源文件摘要为 `stream_tile_1024_ooc_sources.sha256`。运行刚启动，尚无时序通过结论。

当前组件输出为 raw partial；affine zero point、group profile、宽域合并、最终一次 RNE、整行动态输出 scale，以及 128 byte/拍供数和整核指令接入仍须完成。现有整核的单列重量化流水不匹配新阵列。CModel 参考证明数学结果，不代表其周期模型已实现新阵列，也不能代替完整模型对话验收。

### 2026-10-21 布线结果复查及响应反压隔离

旧窄指数版本布线 WNS −6.865 ns；只有 L1 输出寄存的版本为 −7.349 ns；L1 bank 命令寄存版本为 −2.265 ns；再加八项操作数 FIFO 的版本为 **−1.864 ns**，TNS −18019.624 ns、hold −1.402 ns，仍未达到 200 MHz。后一版本综合后 setup +0.121 ns，说明综合通过不能替代布线结果。所有版本 L1 均为 512 个 RAMB36，没有 L1 LUT RAM 或存储数组 FF。

最新最差 setup 从 DMA 状态寄存器，经 DMA 响应 ready、两级外存仲裁、MIF 返回消费，到错误地址寄存器 CE，数据延迟 6.614 ns，其中布线 5.892 ns。新增三项独立响应 FIFO，每个客户端两项、67 bit、寄存存储、CUT_READY。响应归属确认后写入相应队列，客户端 ready 不再组合返回 MIF。idle 同时检查响应队列，排空前不能软复位；activity 包含真正的输出握手。

hold 报告还显示 AXI W 数据直接到 ingress LUT RAM 的虚拟输入路径。AXI 从端增加两项 73-bit 标准寄存 FIFO，保存 WDATA/WSTRB/WLAST，随后由原事务状态机按序消费。没有更改 burst 检查、错误处理和命令提交条件。前端回归按新增一级输入寄存调整驱动时点，仍明确要求内部 cmd_commit 与 cmd_pop 在同一拍发生，并核对指针、剩余两字与两个命令响应；没有删除原覆盖场景。

1024-MAC 独立组件此前未完成 route。其物理优化阶段因 clear/dtype/reset 被识别为缺少时钟源信息的输入而中止，综合同时报告 payload 寄存器 set/reset 冲突。流式 PE 现把产品、上下文及 seed 的同步写过程与异步复位的 valid/控制过程分开，group 首拍仍覆盖旧值。传统 PE 分支保持原行为。三种位宽的 CPU/CModel/RTL 对照、长输出停顿，以及传统 packed/seed/shift/位宽测试均通过。

远端 `vu13p_timing_20261021/` 中，`control_regression.log` 的 MIF 三源突发与读写并发通过；`frontend_final.log` 的完整 AXI 前端通过；`pe_regression.log` 的共享 PE 回归通过。DDR 时序开启、200 MHz RV64 小模型通过全部 256 个结果，完成 **312630 周期**，仍为 8 指令/4 DMA/1 Matrix，真实 DDR AR=3/AW=3456。相较旧版本 309148 周期增加约 1.13%，由新增事务边界寄存带来，不能宣称没有延迟成本。记录 `soc_ddr.log`。

修正后的 tile 与整核分别重新执行实际 VU13P、5 ns、两线程 OOC，目录独立冻结。日志为 `tile_ooc.log`、`core_ooc.log`，仍需等待 setup/hold 完整结果；未增加时序例外、未放宽时钟，也未把虚拟输入 hold 问题视为自动通过。

### Complex 两条物理 FMA 与完整 FP16 公共字

为适应 VU13P 吞吐目标，正式 FMA pair 由两个请求口共享一条物理流水，改为两条独立流水；每条 FP16 公共字从四拍分片改为一拍处理四个 half。输入/输出位宽均为两组 64 bit，FP32 每拍最多两个结果、FP16 最多八个结果，保持每元素运算、RNE、格式、标签与 clear 行为。单条共享配置保留作为面积和吞吐对照。

远端 `complex_engine.log` 的独立饱和供数与不对称回压完成 4096 项结果/tag 检查。无停顿时两个格式均为 1024 个请求/512 拍发射区间、527 总周期。长回压时一侧阻塞，另一侧仍单独退休 329 个结果，不存在跨端口队首阻塞。记录 `PARALLEL_FMA_ALL_PASS`。

`complex_parallel.log` 同时比较旧单条/每字四拍与新双条/每字一拍。所有长度、尾部、普通/定点转换、ADD/FMA、读写同拍、错误排空及强回压通过。4 行×256 个 raw FP16 元素，旧单条 1057 周期、新双条 807 周期，减少约 23.65%；FP32 为 2329→2157 周期，减少约 7.38%。完整 Complex 的所有指令回归也通过，记录 `complex_full.log`。这些是组件测试的周期，不是完整模型速度。

新路径的 raw FP16 完整任务仍明显受 L1 请求与结果服务限制；不得把 8 FP16/拍峰值报告为实际任务利用率 95%。现有普通读取端口每拍最多一个 64-bit 字，Online 又存在 score/PV 依赖；增加更多裸 FMA 不能自动解决这些限制。CPU/CModel 的每元素数学没有变化，但既有 CModel 粗粒度延迟公式尚不能替代新 RTL 的逐拍测量，10 tokens/s 必须用真实 SoC 对话重新测定。

32K SoC 对话预检发现旧目录扫描未随 Complex 拆分更新，误报缺失 Online 实现。预检现递归检查 stream，并检查拆分的 controller package 和实际 descriptor validation 调用；移除校验模块时仍必须失败。远端六项测试通过。现有 v38 包在修正扫描后仍被拒绝，唯一阻塞是 `structural_compile_only=true / full_24_layer_cmodel_numeric_validation`；没有修改 manifest 绕过它，也没有启动无效长聊天并冒充验收。

### 八项驻留窗口进一步隐藏 FMA 延迟

保持双物理 FMA、完整 64-bit FP16 字和相同普通读/独立写端口，比较 mixed-FMA 的六项与八项驻留槽。三位槽标签不变，没有增加指令字段。全长度、尾部、转换、ADD/FMA、故障排空及强回压通过，完整 Complex 回归也通过，记录 `complex_slots8.log`、`complex_slots8_full.log`。

4 行×256 元素的普通 FMA：FP32 **2157→1625** 周期（−24.66%），FP16 **807→795** 周期（−1.49%），定点转换 **2099→1594** 周期（−24.06%）。这些同源比较只改变驻留槽数，不更改每元素数值与 DDR 读取次数。按 FP32 的 1536 次输入读取、FP16 的 768 次输入读取计算，普通读端口有效发射占任务周期约为 **94.52% / 96.60%**。这不是整个 token 的 DDR 带宽利用率，也不是全部物理 FMA 的任务级利用率。八项槽作为后续 VU13P 默认配置。

32K 诊断工具的 L1 容量改为公共 `NPU_REF_L1_BYTES`，避免仍固定 1 MiB；可选失败转储保存真实 L1，正常执行不产生额外转储。旧 v38 包在完整 30-token ChatML“你好”诊断开始后，于 command 64588、REQUANTIZE（字段 37）返回 BAD_DESC。转储显示该指令读取的 `0x12740` 量化表首字为 **0x5354344d（M4TS）**，并非 QRQ1：final RMSNorm 统计状态与后续重量化参数共用地址，不能通过放宽校验绕过。该包不是功能通过的聊天包。

当前工作区已有融合 final RMS_A8 的导出实现及对应测试，直接输出 LM Head 所需 A8，去掉同一状态地址上的旧 REQUANTIZE。正基于当前工程源码重新导出 32768 容量通用包，并准备先做真实前缀诊断；未把既有工作区修改或新导出包直接当作数值验证通过。SoC chat 的最新双 FMA 仿真器已用远端 32 线程、O3 构建完成，运行使用两线程；包的数值检查仍是启动正式长聊天前的必要条件。

### SoC 实际启动暴露的 NPU 功能裁剪配置

最新 SoC chat 仿真器 O3、32 线程构建通过，运行两线程。使用新导出的 Q25FUL2（SHA-256 `e9f654e9c603ed578014ed69b02e82884ddc45395692fe0e04b964dbddbcc4a4`）、32768 KV 容量、真实 30-token ChatML“你好”前缀启动，DDR timing 开启，实际日志参数为 8 bank、8 KiB row、tRCD/tCL/tRP=6、tCCD=1。没有固定前缀 KV。该程序仍作为数值诊断运行，公开聊天入口的 manifest 检查没有改为允许结构包。

初次运行在 I2F（0x85）id=120 返回 ILLEGAL_OPCODE。SoC 的旧面积裁剪关闭了 MIXED_FMA_STREAM，而 I2F/F2I 也依赖它；只检查程序是否显式包含 MIXED_FMA 的判断不成立。恢复 Complex 通用 Softmax/Stat、FP16 mixed 和 mixed stream 默认开关后越过该点；随后 Direct GEMM（0x46）id=291 返回 BAD_DESC，因为旧 W4A8-only 配置同样拒绝了 INT16 widening。现恢复通用 Matrix 位宽模式。CPU 结构、缓存、AXI 结构未改。

两份失败证据为 `soc_disabled_mixed_stream_failure.log`、`soc_w4only_profile_failure.log`。通用配置重新构建并启动后尚未产生首 token，不能把“进程运行中”称为 SoC 数值通过或 10 tokens/s。诊断分别保存 simulator 原始日志、只含 SOC UART 行的 `.uart.stdout` 和解码聊天 `.chat.stdout`，路径前缀为 `soc_numeric_nihao`。

相同新包的 CModel 已执行完整 30 个真实前缀位置及八个反馈生成位置，未再遇到旧 final-norm 的 BAD_DESC。生成 ID 为 `[108386,0,6567,60757,52801,30,220,14880]`，解码为“你好! 您好? 我”。首词正确，但八个 token 不能作为长对话验收，重复问候也需要后续质量核对。每位置粗粒度估计约 4147 万周期、DDR 读 265624640 byte；这不是 SoC 实测速度，更不是 10 tokens/s 的证据。旧 composition 的 LM Head 仍输出 INT8，另在远端按当前导出器默认 INT16 输出建立候选，不改变 W4 最小运算基元。

### 流式 tile 的 OOC 时钟诊断仍未结束

同步 payload 改写消除了 Synth 8-7137 多控制警告，但旧结论中将 HD.CLK_SRC 错误直接归因于 payload 的解释不成立：新版仍在 phys_opt_design 阶段对 clear/dtype/reset 报 Timing 38-242。新版非限定区域布局后估计 WNS −3.062 ns，尚无 route 验收。

独立读取 post-synth DCP 的 `report_clocks` 只有 core_clk=5 ns；all_fanout 对 clear_i/reset_n/dtype_i[0] 分别找到 31188/27952/309128 个端点，但没有 C/CLK/CLKA/CLKB/WCLK/G 时钟引脚端点。不能因此把这些控制信号声明成时钟以消除工具报错。AMD [HD.CLK_SRC 约束说明](https://docs.amd.com/api/khub/documents/Z2EXIopH3XyqVKZTNw53kQ/content) 也明确要求该属性用于已经定义时钟的时钟端口。本轮继续使用原错误等级、5 ns 及 IO 预算。

已增加可选 SLR 放置及 post-place DCP/报告保存，对同一综合 DCP 在 SLR0 单独比较。2 MiB 存储和新双 FMA 的整核 OOC 仍在远端执行；不同源版本与独立组件的结果分别保存，不混作完整 1024-MAC SoC 已验收。流式组件综合后为 70828 LUT、27036 FF、1536 DSP、无 LUT RAM；这些是资源数，不是时序通过结果。

### 2026-10-21 宽总线目标与原生 MIF 拍宽核验

用户确认双路 DDR4 各 8 GB，仿真系统数据总线采用 256 bit、200 MHz，CPU 保持 64 位；NPU MIF 与 DMA 要支持 64/128/256 bit 配置，宽总线同时服务指令 fetch。10 tokens/s 的目标按 32768 KV 容量、三轮约 1024 token 验收，不要求已填满 32K 历史时保持该速度。单条 256-bit 系统通路原始带宽为 6.4 GB/s，不能因有两个 DDR 通道就把同一系统端口计为 12.8 GB/s。

第一步将 AXI MIF master、两级仲裁及请求/响应队列的数据宽度参数化。`DATA_W` 取 64/128/256；burst 长度计物理拍，地址仍为 byte 地址，ARSIZE/AWSIZE 分别为 3/4/5。4 KiB 检查使用足够的中间位宽，避免 256×32 byte 长度在旧 13-bit 表达式中回绕；范围检查包含最后一个 byte。未放宽地址权限或错误检查。

远端 `native_mif_width.log` 中三种配置均完成 128 个原生读拍、高位数据核对、一个与读取重叠的写拍、返回强反压以及三项非法地址/跨页测试，均为 `MIF_NATIVE_WIDTH_PASS`。旧 64-bit lookahead 和三源 MIF 集成回归仍通过，后者为 360 读拍/16 写拍、读写并发与 reset 通过，记录 `mif_width_compatibility.log`。公开组件入口为 `make -C rtl/memory native-width-test BUILD_JOBS=32`。

本项只证明原生 MIF 组件与旧配置兼容；此时 DMA 主流水、SoC fabric 与指令读取尚未全部接入宽配置，不能把默认整核称为 256-bit 已完成，更不能据此报告模型吞吐达标。

另对 Verilator 精确事件推进与旧固定 500 ps 步进做了两份真实 SoC 的 200 万周期对照。100 万周期的全部进度字段一致，最终 timeout 的读拍、任务数和 PC 也一致；前百万周期 wall time 为 60.795/60.050 s，没有测得加速。该改动已撤回，运行中的真实前缀测试保持原时间推进。结果为 `clock_parity_2m.json`，不把该实验称为性能正向结果。

### 原生宽指令读取与半条指令故障排空

`npu_program_sequencer.MIF_DATA_W` 支持 64/128/256 bit。指令保持 cmd128 格式；64 bit 用两拍组装，128 bit 一拍一条，256 bit 一拍最多两条。新 `npu_program_command_store` 用两个独立的标准 1R1W BRAM bank，同时写两条指令及其绝对序号，调度侧仍按顺序读取。程序只需 16-byte 指令对齐；256-bit 请求自动对齐到 32 byte，首拍较早的指令与尾部多取的字不进入执行队列。跨 4 KiB、尾部、guard、位置 patch 与 32K 循环维持原行为。

远端 `native_fetch_width.log` 三种配置均通过 1032 条命令与 ID 回绕、屏障、出错、abort、guard、位置 patch、32767/32768 长度循环等完整测试。相同 1032 条指令的实际返回拍为 **2064 / 1032 / 516**；256-bit 配置出现 **516 个双指令同拍写入周期**。此结果证明宽 fetch 的输入能力，不等于调度器已经每拍发射两条命令。公开入口 `make -C rtl/memory native-fetch-test BUILD_JOBS=32`。

较快的返回暴露原有数值无关的控制死锁：fetch 故障恰好在 CMD_DATA 低半已发送、高半待发送时发生，旧 halted 门控会永久阻断高半和准入应答。现保留这两步的事务原子性，收齐高半及准入确认，再排空 completion/ack。新增专门的“低半已接收时 abort”测试，三种宽度均要求一条已接收任务正确完成和确认，再报告 ABORTED。没有采用轮询绕过或放宽错误检查。

### 原生宽 DMA 与多 bank L1 组件

新增通用 `npu_dma_burst_copy`，支持 DATA_W=64/128/256，DDR/L1 的连续区间搬运。读请求窗口、数据 FIFO、写地址/写数据、B 确认独立推进；DDR→DDR 时实测 R/W 同拍，未把写确认阻塞进读取状态机。AXI 写采用真正的 INCR burst，不是每 32 byte 等一次单拍 B。最后一拍用 byte strobe 保留邻接字节；非对齐起点和越界、重叠、零长度明确拒绝，待上层兼容路径处理非对齐起点。错误后仍排空已发出的事务，再报告失败。

L1 的宽端口通过 `npu_l1_wide_port` 将一个原生拍分给 1/2/4 个并行 64-bit 客户端，各 lane 独立排队、按组收齐响应。多个组可以同时在途，不是收齐一次返回再发下一组。只复用现有多 bank 1R1W RAM，不增加真多端口存储。跨容量边界先让所有 lane 被拒绝，避免地址截断后写回 L1 头部。32 项 DMA 数据 FIFO 通过标准 FIFO 的 `BLOCK_RAM` 参数指定 BRAM；没有新增大 LUT RAM。

远端 `native_dma_width_clang20.log` 三种配置全部为 `DMA_NATIVE_WIDTH_ALL_PASS`，覆盖真实 16-bank L1、双通道 DDR 时序、DDR↔L1、DDR↔DDR、L1↔L1、8205 byte 非整拍尾部、每 lane 独立停顿、返回错误、完成状态保持。256 bit 的 L1 连续写为 **257 拍**，DDR 连续写为 **128 拍**（一段 4 KiB burst），R/W 同拍共 391 次。无停顿 8205-byte DDR→L1 完成周期：64 bit 为 1055，256 bit 为 286，含测试中完成应答前的五拍等待；这是组件测试，不是整模型性能。

DDR 模型增加可选双通道的独立 bank/row 计时，按 256-byte 区间交错；容量保持系统 byte 地址。发现旧 DPI 存储函数仅返回/写入 64 bit，宽拍会丢失高位。现逐 64-bit 子字读取、按 strobe 合并后写入所有有效子字。`native_dma_dpi256.log` 使用真正的 DPI 存储后也通过相同逐 byte 检查，验证高 192 bit 及尾部保留。双通道共享一条 256-bit AXI，模型不宣称能够同时从这条端口输出两拍。

公开入口：`make -C rtl/memory native-dma-test native-dma-dpi-test BUILD_JOBS=32`，默认测试编译器为 Clang/C++20/O3，运行两线程。远端 GCC 15 在该大型生成函数上优化耗时异常，改用 Clang 后约数秒完成；这只改变宿主构建，不改变 RTL 时钟或周期。组件尚待接入计算集群、SoC 和编译器策略，不能把独立组件结果当成完整 SoC 已达宽总线吞吐。

### 2026-10-22 CPU 64-bit 与原生 NPU 宽 DDR 互连

新增独立读写仲裁器与 SoC DDR 宽互连：CPU/通用 DMA 仍为 64 bit，NPU 端口可选 64/128/256 bit，DDR 侧为 256 bit。源编号附在 AXI ID 高位，R/B 按 ID 返回；AW 的接受顺序通过小 FIFO 保持 W 数据顺序，读地址与写地址分别仲裁。相同宽度直接连接，不增加串行宽度转换。异宽采用带 MIT 许可证的 verilog-axi 三个原始文件，固定上游提交 516bd5dadc3365b7f9e225d2af8fe0b8d804fe53。

远端 native_ddr_fabric.log 三种 NPU 宽度均通过 CPU64_WIDE_FABRIC_PASS 与 DMA_NATIVE_WIDTH_ALL_PASS。CPU 同时完成 32 个读字、一个非 32-byte 对齐的 64-bit byte-strobe 写与读回；DMA 检查所有高位和非整拍尾部。256-bit DDR DPI 回归也通过。该结果仅证明独立互连组件，不代表真实 SoC 顶层已经接入或整体模型吞吐达标。

### 原生宽 DMA 与 fetch 接入整核及 SoC

`AXI_M_DATA_W` 在独立核支持 64/128/256；SoC 的 `NPU_AXI_DATA_WIDTH` 和 `SYSTEM_AXI_DATA_WIDTH` 分别控制 NPU 主端与 DDR 主干，默认均为 256。CPU、片上存储和 MMIO 保持 64 bit。原生 DDR 请求直接进入宽互连，片上目标经宽度转换后进入原 64-bit 互连。DDR 仿真移入 SoC 存储子模块，使用 16 GiB 总容量、双通道 bank/row 状态，AXI ID 保留到 9 bit。此前的 XC7K325 板级入口显式保持 64 bit，并同步保留 9-bit 返回 ID；本项没有完成该旧板卡的硬件部署验证。

整核存储交互拆入 `npu_core_memory_path`，内部成组信号使用 `npu_memory_bus_pkg`。NPU 顶层为 956 行非空非注释代码，新存储子模块约 400 行，计算集群 466 行，SoC 存储子模块 614 行；不再在顶层展开全部兼容/原生仲裁。L1 在原七类客户端外，为宽 DMA 读、写各提供 1/2/4 个 bank 客户端；未完成的宽写同时进入 Matrix/Complex 缓存失效条件。DDR→DDR 没有 L1 请求时，其 AXI 握手也进入进展和看门狗统计，不能被误判为停止推进。

COPY_1D 和连续内层的 COPY_ND 在满足描述符合同及原生对齐时进入宽 DMA；其他指令继续用原通用控制器。新增按任务 burst/outstanding 配置限流、三行 COPY_ND、错误排空和完成保持测试。尾拍权限检查覆盖实际读取的全部 byte；初始越界时报告正确的源或目的地址。宽写和读请求独立推进，没有因 B 确认而串行化全部搬运。

两项整合问题由真实 SoC 核验发现。第一，旧 CSR 上限是最后一个 64-bit 字的首地址，原生 master 的 byte 检查必须在 CSR 边界用 `limit | 7` 转换；未改驱动和已导出程序。第二，inline COPY 的内层 stride 为零，表示固定连续内层，旧快速选择条件要求显式 dtype byte stride，导致全部退回旧路径。现接受零值和显式连续值，并要求 SoC smoke 统计实际选择的宽 DMA 任务数，不能只凭引脚位宽宣称已使用宽搬运。两份负向日志为 `native_soc_smoke_debug.log`、`native_soc_smoke_final.log`。

远端最终 `native_soc_smoke_inline_retry.log` 按 256/128/64-bit NPU、固定 256-bit 系统依次通过：**305312 / 312161 / 305483** 周期，均为 8 条已接收命令、4 项 DMA 完成、1 项矩阵完成，且 **3 项 COPY 实际进入原生宽 DMA**。CPU 通用 DMA 和 256 个矩阵结果逐项核对通过，DDR timing 开启，仿真时钟为 200 MHz。这是小模型功能测试；CPU 准备和控制占比较大，不能把其周期变化当作大模型速度比例。

`native_width_final_regression.log` 中三宽 MIF、三宽完整 fetch、三宽连续搬运、三宽 CPU64 并发互连、256-bit 真正 DPI 及三宽描述符入口全部通过；覆盖 burst=4/outstanding=1、非法描述符回退和错误后排空。零内层 stride 另经 `native_dma_dispatch_inline_retry.log` 的三宽测试通过。相同 1032 条指令的物理读拍仍为 **2064/1032/516**，256-bit 有 **516 次双指令同拍写入**。现有调度入口仍逐条执行。

独立构建目录带 NPU/系统位宽后缀，避免不同配置并行构建覆盖正在运行的可执行文件。OOC 以 `NPU_OOC_AXI_DATA_W` 在综合前选择宽度，默认 256，仍为 5 ns；恢复检查点时检查实际端口位宽。配置 Tcl 检查通过。为使严格的 Verilator 支持 256→64 转换，第三方写适配器两个不会执行的 EXPAND 分支中的零次 replication 改为至少一次，实际执行分支不变，差异已在第三方说明中记录。

远端本轮临时目录触及用户磁盘配额，造成部分 makefile 空文件及 Clang 输出失败。这不是 RTL 功能结论；仅删除本次已结束实验的 `.o/.a/.gch` 中间产物，保留源码、报告、模型和正在运行的真实前缀仿真，再用新目录重跑通过。

旧 64-bit 源版本的整核 OOC 已得到布线结果：setup **−0.936 ns**、hold **−1.531 ns**，不能报告 200 MHz 通过。L1 仍为 512 RAMB36、无 L1 LUT RAM；整核其他存储有分布式 RAM。该结果不属于本次新宽接口版本。新版本需要独立 OOC；本节的功能通过不能替代物理时序或整模型 10 tokens/s 验收。

宽 L1 返回增加严重度合并测试：同组第一条 lane 返回不可纠正 ECC、后续 lane 返回已纠正 ECC，结果必须保持失败，不能被后者覆盖。`native_dma_dispatch_ecc.log` 三宽均通过，任务返回 `L1_ECC_UNCORRECTABLE`。调试探针也改为读取新同步指令 RAM 的 `command_read_q`，不再引用已删除的旧数组；完整 chat 顶层 lint 通过。

`native_ddr_cross_width_final.log` 完成 NPU 与系统拍宽各取 64/128/256 的 **九种组合**，每种均有 CPU64 并发核对及 `DMA_NATIVE_WIDTH_ALL_PASS`，包括系统窄于 NPU 的转换。系统较窄时吞吐受其实际容量限制，不要求 NPU 侧仍连续每拍接受宽数据；逐 byte 数值、尾部保留、错误和并发检查保持不变。

为确认提交可以独立编译，从 Git 暂存区导出仅含必要 RTL/Tcl/仿真源码的冻结输入，压缩约 1.24 MB，保留 SHA-256。该输入的 SoC 顶层 lint 通过；另启动该冻结输入的 SoC smoke 和 256-bit、5 ns、VU13P 的 OOC，报告目录分别为 `/tmp/npu_axi_width_20261022/indexed_smoke256`、`/tmp/npu_axi_width_20261022/ooc256`，日志为 `native_indexed_smoke.log`、`native256_ooc.log`。生产源码仍直接同步到远端当前工程，没有新增工程内 remote_sync 副本。

提交 `a9429cf` 的冻结 RTL 单独通过 256-bit SoC smoke：**305312** 周期、3 项实际原生宽 COPY、CPU 通用 DMA 和全部 256 个矩阵结果正确，日志为 `native_indexed_smoke_retry.log`。首次冻结输入遗漏了 SoC 测试平台 `.sv`，仅构建脚本报缺文件；随后从同一 Git 提交补入该文件并记录单独 SHA-256，再完成核验，没有改动正在综合的生产 RTL。新 256-bit OOC 已进入综合阶段，`native256_ooc.log` 尚无最终时序结果。

此版本仍为一个 DMA 任务上下文：单项 DDR→DDR 可以读写同拍，程序读取和 DMA 写回也可重叠；两项相反方向 COPY 同时提交尚未实现。宽总线组件通过不代表跨 DMA 任务的并行调度已经完成。CModel 的原 64-bit 周期估算也尚未据新 RTL 校准，不用它报告新版本模型速度。

### 2026-10-23：三宽 fetch 复核与整核 OOC 最终结果

在远端重新执行本轮三宽构建所得的 `Vtb_program_sequencer`，64/128/256 bit 均通过
1032 条指令、ID 回绕、错误/abort 排空，以及 32767/32768 上下文循环测试。日志位于远端
`.work/logs/vu13p_timing_20261021/native_fetch_confirm_20261023_{64,128,256}.log`。
复核使用已有构建，没有在本机编译或仿真；完整构建及 SoC 数值测试证据见前文。
256-bit fetch 每拍接收两条 cmd128，减少的是读取物理拍数，不能据此宣称执行发射速率或
整模型推理速度提高四倍。

前文尚在运行的 256-bit 整核 OOC 现已结束，结果为 **FAIL**。冻结输入对应提交
`a9429cf`，器件为 `xcvu13p-fhgb2104-2-i`，周期 5 ns，Vivado 两线程：

| 阶段 | setup WNS | hold WHS |
| --- | ---: | ---: |
| 综合后 | −3.637 ns | −0.160 ns |
| 布线后 | −6.164 ns | −1.530 ns |

最终报告在远端 `/tmp/npu_axi_width_20261022/ooc256/summary.txt`，详细 setup/hold 路径分别为
同目录的 `timing_paths_setup_post_route.rpt` 和 `timing_paths_hold_post_route.rpt`。
最差 setup 路径为以太网 DMA 外部目的地址输入至 RX stream 的故障地址寄存器，数据路径
11.610 ns 中布线占 11.513 ns；不能把它解释为宽 DMA 算术本身需要 11.610 ns。
综合后还存在描述符快速选择条件进入兼容 DMA 接收控制的长路径，需要独立流水分段。
保持现有时钟、输入输出延时与错误检查，不能用放宽约束代替修复。

L1 为 512 个 RAMB36、零 L1 LUT RAM，L1 存储数组未转为 FF；整核合计 584 RAMB36、
32 RAMB18，其他存储仍有 5471 个 LUT RAM primitive。该数量不是 L1 占用，也不是 LUT
总数。功能已通过和 200 MHz 时序尚未通过是两项独立结论；当前不能宣称达到 200 MHz
部署或 10 tokens/s。

### Complex 完整 2 MiB 行地址修复

三条 Complex 流水的端口已是 21-bit byte 地址，但 mixed FMA、FP16 同宽 SUM 和
FP16 精确宽 SUM 的行地址及 stride 寄存器仍为 20 bit。访问 `0x110000` 等上半区地址时
会折回下半区，跨行越过 1 MiB 时也会回绕。现保持全部行地址/stride 为 21 bit，并修正
任务路由中的两处 stride 截断；算术格式、舍入方式和数据流水级数不变。

新增经正式 Complex descriptor 路由的上半区测试：下半区别名填入 NaN/哨兵，上半区执行
三行、每行 17 元素，核对逐元素结果、SUM 的逐行输出、尾部 strobe 以及下半区未被改写。
另检查源行从 `0xffff0` 递增到 `0x100000`。未修改 RTL 时第一项 FP32 mixed FMA 即失败，
证据 `complex_upper_baseline.log`；修复后四种运算与跨界检查均通过：

| 模式 | 无反压任务周期 | 反压任务周期 |
| --- | ---: | ---: |
| FP32 mixed FMA，三行 × 17 元素 | 117 | 123 |
| FP16 mixed FMA，三行 × 17 元素 | 85 | 92 |
| FP16 同宽 SUM，三行 × 17 元素 | 679 | 683 |
| FP16→FP32 精确 SUM，三行 × 17 元素 | 58 | 60 |

日志在远端主工程 `.work/logs/vu13p_timing_20261023/`：`complex_upper_fixed_retry.log`、
`complex_upper_stall.log`。第一次修复验证中，测试把 SUM 的 padded row stride 写成 40 而
不是规定的 48，描述符被正确拒绝；已修正测试后重跑，未放宽硬件合法性检查。
原完整 Complex 回归与精确宽 SUM 的正常/反压回归仍通过，见 `complex_full_compat.log`、
`complex_wide_compat.log` 和 `complex_wide_compat_stall.log`。

这证明 2 MiB 地址能力的一项真实缺陷已修复，不能代替 SoC 对话数值验收。现有真实 ChatML
诊断包的声明区域不超过 1 MiB，因此尚不能用本项解释该包的 SoC/CModel token 差异。

仅导出 Git 暂存源码的独立构建也通过全部上述上半区检查，见
`complex_upper_index_retry.log`；没有把工作区其他尚未提交的 Argmax/LM Head 改动混入这项修复。

### 200 MHz chat UART 启动修复及真实前缀复测

重新从当前源码编译 RV64 固件，启动后在 19477 周期出现串口 framing error。原因是 BSP
默认时钟已为 200 MHz，固件 `uart_init(...,12500000)` 写入的实际 bit 分频为 16；C++
串口收发器仍固定为旧 100 MHz 下的 8 周期。现由仿真时钟与相同波特率计算 bit 周期，
同时用于 RX 与 TX，并在编译时检查整数分频。没有改动 UART RTL 或用主机文字替换结果。
失败证据 `soc_numeric_nihao.sim.log`，修复构建记录 `chat_uart_rebuild.log`。

chat 测试平台增加可配置的独立启动镜像路径，默认路径不变。远端本次固件和仿真器均放在
`/tmp/npu_goal_20261023/native_chat/`，避免新构建覆盖其他仿真正在使用的 ELF。修复后 UART
正确报告 `position_count=32768`、空的持久会话，已接收真实“你好”ChatML 的 30 个输入 token
中的第一个并进入 NPU 计算。没有固定前缀 KV 预加载。

后台数值诊断日志在远端主工程 `.work/logs/vu13p_timing_20261023/`：

- `soc_native_uart16_nihao.chat.stdout`：用户文字界面；
- `soc_native_uart16_nihao.uart.stdout`：UART 控制记录；
- `soc_native_uart16_nihao.sim.log`：完整仿真及硬件计数；
- `soc_native_uart16_nihao.result.json`：完成后才写入的 SoC/CModel token 对照。

该任务使用现有完整 Q25FUL2 数值诊断包，SHA-256 为
`e9f654e9c603ed578014ed69b02e82884ddc45395692fe0e04b964dbddbcc4a4`，NPU/系统端口均为
256 bit、DDR 延时开启、200 MHz、Verilator 两线程。它仍是确定性数值对照，不是已通过
正式采样的三轮 1024-token 语言验收；前端 release 门禁未放宽。实际文字经 CPU UART
完成的计时与通用 token 解码能力仍须继续核验，不能把 token ID 记录当成最终文字计时。

### DMA 接收选择分拍与 200 MHz 综合时序改善

宽路径选择原先把 `16-bit 行数 × 32-bit stride`、跨度相加、端地址计算及多项范围比较串在
一起，再直接控制兼容 DMA 的 task 接收信号。整核综合后最差路径由 descriptor bit493 到
兼容 DMA `shape_product_q` 的控制端，34 级逻辑、8.328 ns。现把乘法、跨度、端地址、最终
比较分成四级；调用方保持描述符直到真正握手，选择期间不启动以太网旁带任务。
不复制整个 descriptor，不放宽范围、重叠、保留位、格式或类型检查。

以提交 `bf90ee5` 的原组合选择模块作为冻结对照，三种拍宽各执行 10000 个描述符的
逐项选择比较，覆盖正负任务、INT8/16/32、零 stride、行数 0/65535/65536、48-bit 地址
边界、大跨度、重叠与非法保留位，全部一致。通过/拒绝数量分别为 64 bit 的 4272/5728、
128 和 256 bit 的 4271/5729；测试在任务选择完成前保持输入，检查四级有效位。
证据为 `decode_eq_retry_{64,128,256}.log`，冻结对照与测试源在远端
`/tmp/npu_goal_20261023/`。第一次编译误写 `-j32` 被工具拒绝，改为 `-j 32` 后完成验证；
该错误不作为设计结果。原生 DMA 描述符/错误/ECC/反压三宽回归也全部通过，见
`dma_decode_pipeline.log`。

真实 SoC smoke 再次按 256/128/64 bit 通过：305312/312161/305483 周期，三项任务真正
采用原生宽 DMA，CPU 通用 DMA 与 256 个矩阵结果正确，DDR 延时开启、200 MHz。
证据 `soc_smoke_decode.log`。准备延迟仍存在，不能仅从本项小模型总周期不变推断大模型
任务开销为零。

冻结输入包含上述 DMA 修改及已提交的 Complex 地址修复，其他生产 RTL 与上一轮相同。
在同一 VU13P、5 ns、0.2 ns 不确定度和 1 ns IO 延时下，整核综合后结果为：

| 指标 | 原版 | 分拍后 |
| --- | ---: | ---: |
| setup WNS | −3.637 ns | −0.115 ns |
| setup TNS | −12257.253 ns | −3.986 ns |
| setup 失败端点 | 3930 | 65 |
| hold WHS | −0.160 ns | −0.160 ns |

新的最差 setup 路径转为 L1 panel 仲裁至客户端信用计数使能，18 级、4.819 ns；不能据此
称作时序已经通过。L1 仍为 512 RAMB36、零 LUT RAM，整核存储 primitive 数量保持
584 RAMB36、32 RAMB18、5471 LUT RAM。报告在远端
`/tmp/npu_goal_20261023/ooc256/summary_post_synth.txt`，完整日志
`ooc256_synth.log`。这次仅运行到综合后，布线后 setup/hold 尚须继续验证。

### 64/128/256-bit 参数入口与 fetch 再核验

本次再次在远端执行 `make -C rtl/memory native-width-test native-fetch-test
BUILD_JOBS=32`，三种宽度的 MIF 与指令读取均通过。日志为远端工程目录下
`.work/logs/vu13p_timing_20261023/bus_width_fetch_recheck.log`。1032 条 cmd128 的
物理读取拍数依次为 2064、1032、516；256-bit 配置记录 516 次双指令同拍缓存写入。
读取测试同时覆盖 32767/32768 上下文循环、ID 回绕及错误/abort 排空。

配置在 elaboration/综合前确定：独立核使用 `npu_single_core_top.AXI_M_DATA_W`，SoC
使用 `NPU_AXI_DATA_WIDTH`，DDR 主干独立使用 `SYSTEM_AXI_DATA_WIDTH`；三者允许值均为
64、128、256。SoC 的后两个参数默认 256，CPU 保持 64 bit。例如
`make -C soc sim-smoke-ddr NPU_AXI_DATA_WIDTH=128 SYSTEM_AXI_DATA_WIDTH=256`
选择 128-bit NPU 与 256-bit DDR。fetch 与 DMA 跟随 NPU 宽度，不需要另改指令编码；
单条指令仍为 128 bit，调度入口仍逐条发射。宽 fetch 接收能力不代表双发射或整模型速度倍增。

再次使用当前源码在远端增量构建并运行上述公开入口，三宽 MIF、fetch 及 32767/32768
循环检查均通过；证据为 `.work/logs/vu13p_timing_20261023/bus_width_fetch_current_recheck.log`。
配置参数、默认值、SoC 构建示例、RAM 双 bank 接收方式及带宽边界已整理到
[`soc/README.md`](../../soc/README.md#npu-与-ddr-数据总线宽度)，便于直接选择总线宽度。

### Complex 实际输入回放与参数发布竞争定位

新增仅在 `NPU_SOC_COMPLEX_TRACE` 编译时启用的观测器，记录实际 L1 bank 写、接受的
cmd128、Complex 描述符及任务开始/结束的 2 MiB L1 快照。不注入结果或替代 RAM 应答。
`replay_complex_l1_trace.c` 使用正式 wire/inline 解码及 CModel 内核，按总线写日志检查
所有应写字节，包括值未变化的写；另检查被读取且非自身输出的输入字节是否被并发改写。
若输入变化则返回 2，不能把这种快照回放失败当作算术错误。完整层输出另由
`compare_qwen25_layer_trace.py` 对照独立 CModel 运行；缺少快照保持未完成。

原 Q25FUL2 包 `e9f654e9c603ed578014ed69b02e82884ddc45395692fe0e04b964dbddbcc4a4`
的第一层 896 个 INT16 输出与 CModel 完全相同；第二层首个 RMS_A8，command 673，
输入 residual 仍完全相同，但 gamma 的 1686 byte 和 QNorm 参数的 12 byte 在其计算期间
被 DMA 改写。gamma 乘积 absmax 从开始快照的 389885136 变为结束快照的 555579074；
实际首个 A8 code 为 6，使用开始快照应为 9。

为区分计算错误与参数竞争，分别冻结两组参数，在独立的正式 Complex 引擎、流水 L1
应答模型中回放。RTL 与 CModel 的完整 2 MiB 最终内容均逐 byte 一致，分别为 1690 和
1671 周期。因此本轮没有修改 RMS/A8 算术。混合参数的原始 SoC 回放由新工具明确报告
`COMPLEX_TRACE_INPUT_CHANGED consumed_bytes=1698 arithmetic_replay_valid=0`。
前 32 个输入稳定的 Complex 操作仍全部通过。证据在远端
`.work/logs/vu13p_timing_20261023/complex_trace_replay_guard.log`、
`rms_capture_stable_before.log`、`rms_capture_stable_after.log`；原始快照只保留远端
`/tmp/npu_goal_20261023/`，不经源码同步传输。小型层输出检查器另通过正常、单元素篡改及
缺失快照检查。这些诊断不能替代完整聊天和最终 UART 文字计时。

### 融合 RMS_A8 保留参数 DMA 的完成依赖

原先有序 NORM 提供了参数发布屏障；替换成仅等待动态 state DMA 的 RMS_A8 后，这个条件
丢失。参数 DMA 即使位于指令流前方，也不能据此假定跨引擎消费者会等它完成。编译器现于
预取改写完成后，为 Q 和 gate 的融合 RMS_A8 增加各自 gamma/QNorm DMA 的完成事件，
并保留原 state 依赖。只等待两个必需事件，不增加全局串行屏障；缺少发布者或超过两个等待
事件时拒绝导出。

远端新增三项测试覆盖两种 Norm、层 0/1/23、事件编号、幂等、旧 DYNAMIC_A8 不变及非法图
拒绝；`test_qwen25_static_full_token` 的 33 项回归亦通过。日志为
`fused_norm_dependency_tests.log`、`full_token_dependency_regression.log`。
对原导出图重新汇编，核对旧源码与原命令逐 byte 相同后补充 48 条依赖；逐条确认所有算术字段、
地址、dtype、描述符和 76476 条命令数量保持不变，仅重分配等待/完成事件及对应 rearm 范围。
权重、常量、tokenizer、零初始化 KV 保持原 SHA-256；包重建仍执行目录约束和摘要校验，未放宽
公共 chat 的结构包限制。

新包 SHA-256 为 `ba5dc1c8c9b718d33bc5ae4fe1ec4295ddd7002f56fc1885f7a8d9f29e7e3a0b`，
位于远端 `/tmp/npu_goal_20261023/norm_dependency_package/qwen25_static_full_q25ful2.bin`。
32K 容量、DDR 延时开启、200 MHz、两线程的真实 ChatML“你好”prefill 已启动；独立两层
数值检查同时运行。日志分别为远端工程下
`.work/logs/vu13p_timing_20261023/soc_norm_dependency_full.chat.stdout` 和
`soc_norm_dependency_layers.chat.stdout`，硬件进展另见同目录各自的 `_nihao.sim.log`。
这仍是诊断包，不是完整对话、官方采样或 10 tokens/s 已验收。

参数依赖修复后的真实 SoC 已完成前两层，1792 个 INT16 输出均与独立完整 CModel 的
对应检查点逐元素相同；原第二层差异已消失。报告
`soc_norm_dependency_layers_compare.json` 使用完整参考文件的前两层切片，其 SHA-256 为
`d8c10e2882b8d0af3f33a02e01edc356b0d60ecd815cd480fe4aa3ad0518ac73`。
该检查是两层数值验证，不是两轮聊天或完整首输出 token 通过；随后继续运行 24 层诊断及
真实完整前缀生成，未使用预置 KV。

### Matrix 普通 L1 请求由单项暂存改为双项 FIFO

原 `npu_mv_memory_path` 在消费暂存项后才能重新拉高 ready，持续 Matrix 读请求因此
只能隔拍接收。现复用 `npu_mv_l1_request_fifo` 双项 FIFO，ready 仅由登记占用决定，
没有加入从 L1 grant 返回计算单元的组合旁路。Vector 旁路检查整个请求 FIFO 的待写项，
包括“队首是读、队尾是写”的情况，防止读出旧缓存。完成响应、元信息顺序和错误检查不变。

远端组件测试的 16 个连续读拍从 33 周期降至 18 周期；增加六拍返回延迟后，双项请求
FIFO 配合 2/8 项响应容量分别需要 58/23 周期，说明流水必须有足够在途项覆盖往返。
SoC 计算集群通过 `MV_RESPONSE_TAG_DEPTH` 配置，默认改为 8；独立模块仍支持原 2 项。
新测试覆盖队尾待写阻止旧值旁路、响应停顿、错误、缓存失效与两种深度/两种延迟。
旧测试平台在 Vector 地址切片仍使用 20 bit，本轮同步修为真实 21 bit；修正后的旧 RTL
基线与新 RTL 用相同端口宽度比较，避免把测试错误算作性能改善。

证据为远端 `mv_path_baseline_fixed.log`、`mv_path_fifo_latency.log`、`mv_path_fifo.log`。
实际双客户端多 bank 测试通过。新 FIFO 与 8 项容量整合后，256-bit SoC、DDR 时序开启、
200 MHz smoke 为 305312 周期，3 个原生宽 DMA、4 个 DMA 完成及 256 个矩阵结果均正确，
见 `mv_fifo_soc_smoke.log`。小模型总周期受 CPU 控制主导，不能据此推算整模型速度。
真实 ChatML + 32K 容量的独立新可执行文件位于远端
`/tmp/npu_goal_20261023/mv_fifo_chat/obj/Vtb_npu_rv64_soc_chat`，不覆盖其他运行版本。

### L1 时序候选的取舍与后续成对综合

逐位 toggle 替代请求/响应计数器增减的候选虽通过功能测试，但整核综合后 setup WNS 从
−0.115 ns 恶化为 −0.597 ns，TNS 为 −15.127 ns、失败端点 98 个，最差路径仍起于
`panel_stage_b_only_q`。该候选已撤回，未作为正向 RTL 提交；仅停止本次对应的 Vivado
进程，保留 `/tmp/npu_goal_20261023/ooc256_l1_counter/summary_post_synth.txt` 等报告。

下一候选在面板接收时预先登记首阶段和 B 阶段的 bank 预约与首行地址，避免 B-only/状态
选择继续穿过普通请求仲裁至完成计数器。请求/响应拍数不变，不扩充 RAM 端口。
4/8-bank 连续面板测试、16-bank Clang 构建的 1000 项混合面板测试、三种位宽 DMA
描述符测试及普通 bank 仲裁随机测试均通过，见 `l1_panel_decode.log`、
`l1_panel_decode_clang16.log`、`l1_panel_decode_dma.log`、`l1_panel_bank_test.log`。
GCC 的另一份 16-bank 构建仍在优化慢函数，未将其无新日志误判成 RTL 停止，也未把它作为
功能通过依据。

新的成对 OOC 使用当前实际工程源码，包括 Matrix FIFO 和最新 Complex 整数 argmax，
不能与旧冻结源码的数值直接混称同一版。209 个源文件共约 2.67 MB，逐文件 SHA-256 检查
确认两组只有 `rtl/memory/npu_l1buf.sv` 不同。器件为 VU13P -2、5 ns、0.2 ns 不确定度、
1 ns IO 延时，两任务各用两线程，先比较综合后结果；尚未宣称 200 MHz 通过。
源清单分别在远端 `/tmp/npu_goal_20261023/mv_fifo_l1_{baseline,decode}_sources/source_hashes.json`，
任务 PID、命令和日志路径在
`.work/logs/vu13p_timing_20261023/paired_l1_panel_ooc_jobs.json`。

32K 容量的完整 ChatML prefill 及生成仍在远端执行，Matrix 新 FIFO 版本的界面日志为
`.work/logs/vu13p_timing_20261023/soc_mv_fifo.chat.stdout`，详细周期进展为同目录
`soc_mv_fifo_nihao.sim.log`。另一个不含 FIFO 修改的版本保留作同包对照。24 层数值检查
已连续通过前四层，见 `soc_norm_dependency_all_layers_compare.json`；仍不足以宣称完整
首输出 token、三轮长对话或 10 tokens/s 达标。

随后同包真实 prefill 的两个版本均到达 1000 万周期。FIFO 改写前后，已处理指令为
15832/19886，DDR 读取量为 46503520/58651104 byte，profile 阶段为 2927518/848315
周期，Matrix 有效计算为 191248/241152 周期。单条 256-bit、200 MHz 端口对应这段
周期内的原始读取容量为 320000000 byte，实测读取占比由 14.53% 增至 18.33%；仍远未
充分使用 DDR。不同版本在固定周期点所处算子不同，不能将指令数增加 25.6% 直接当成
整 token 加速比，也不能把 profile 与其上层 ACCUM 阶段相加。
证据分别为 `soc_norm_dependency_full_nihao.sim.log`、`soc_mv_fifo_nihao.sim.log`。
此时 24 层检查已完成前七层，所有 6272 个 INT16 输出逐元素相同；完整输出 token 和
UART 文字耗时仍未完成。

### L1 面板预约预解码的整核时序对照

使用同一批 209 个冻结源文件，保持 VU13P-2、256-bit 外存、5 ns 时钟、0.2 ns
uncertainty、1 ns IO 预算和 Vivado 两线程，仅改变 L1 面板预约的入口预解码。
将 B-only 的首阶段 bank 使能与首行地址在接收面板时登记，使普通仲裁不再组合判断
`panel_stage_b_only_q`。没有增加读写延迟，也没有改变每个 bank 的 1R1W 组织。

| 综合后指标 | 改动前 | 改动后 |
| --- | ---: | ---: |
| 整核 WNS/ns | -1.072 | -0.102 |
| 整核 TNS/ns | -117.072 | -0.260 |
| setup 失败端点 | 157 | 5 |
| L1 FF | 16124 | 16105 |
| L1 RAMB36 / LUT RAM / 存储 FF | 512 / 0 / 0 | 512 / 0 / 0 |

功能依据为本节前述 4/8/16-bank 面板、普通 bank 并发以及三宽 DMA 回归；面板流水周期
保持不变。两份时序报告分别在远端
`/tmp/npu_goal_20261023/ooc256_mv_fifo_l1_{baseline,decode}/summary_post_synth.txt`，
冻结输入逐文件摘要在相邻 `mv_fifo_l1_{baseline,decode}_sources/source_hashes.json`。
改动后剩余最差路径变为指令前端经调度器描述符计算到 DMA 的跨度乘法器输入，仍未通过
200 MHz。此对照也不包含后续 Complex 整拍 F2I 改动，不能当作最新全部工作区的结果。
已从同一改动后 DCP 启动布局布线，保持约束并设置 SLR0 的物理区域及端口位置范围；任务
记录为 `.work/logs/vu13p_timing_20261023/l1_decode_implementation_job.json`。

### 仲裁归约与 DMA 请求反馈的第二批时序修改

L1 将候选位图的优先编号选择改为最低有效位提取加并行编码，并将读写同 row 冲突改为
两级位图归约。round-robin 起点、同址读写交替、普通请求队列及返回周期均保持不变。
使用实际 256-bit 通路所需的 15 客户端、16 bank、2 MiB，在同一 VU13P-2、5 ns、
0.2 ns uncertainty、1 ns IO 预算下做单模块综合对照：

| L1 综合后指标 | 面板预解码版本 | 加入位图归约 |
| --- | ---: | ---: |
| LUT | 35145 | 32350 |
| FF | 16901 | 16868 |
| RAMB36 | 512 | 512 |
| WNS/ns | -0.011 | +0.542 |

报告为远端 `/tmp/npu_goal_20261023/l1_isolated_{panel_decode,priority_reduce}/`。
此处为完整可变读写客户端的独立 L1 综合，不与整核中常量裁剪后的 L1 面积混用。
两版本均通过 15 客户端的 1920 项随机事务，均为 386 周期；同 bank、异 bank、异 row
读写与同 row 交替均通过，响应反压稳定、byte strobe、错误返回及 FIFO 尾部写 hazard
检查保持有效。测试平台的客户端数现可设置，区域大小及退休计数相应扩展。

DMA 描述符选择在跨度乘法前先登记 count/stride，隔开上游 inline 描述符运算，选择
流水由四级变为五级；任务接收仍由选择完成握手驱动。三种宽度各 10000 组与原组合
参考的选择结果一致，范围边界、零 stride、保留位及非法任务未放宽。复现源和新增复位
排空检查移入正式测试目录，公开入口为 `make -C rtl/memory native-dma-decode-test`。

原生 DMA 另以两项 57-bit 寄存 FIFO 保存读地址和长度，切断 burst 选择经 MIF 范围
校验回到 cursor 使能的路径。FIFO 接收与长度标签、outstanding 信用同步，读写数据与
B 确认仍独立推进。独立 256-bit DMA 综合对照的 WNS 由 -0.136 ns 到 +0.934 ns，
LUT 为 2374/2405、FF 为 2284/2397、BRAM 均为 4；新增队列不使用 LUT RAM。
报告为 `/tmp/npu_goal_20261023/dma_burst_{before_queue,read_queue}_ooc/`，不能替代
整核布线后的 setup/hold 验证。

`dma_read_queue.log` 的三宽搬运、三宽描述符/CPU64 宽互连、256-bit DPI 存储均通过。
与新 L1 组合后，`l1_priority_dma_queue_integrated.log` 中相同三宽搬运及描述符测试也
通过，4/8/16 bank 的 1000 项面板分别仍为 6570/4577/3119 周期。DDR→DDR 的读写同拍
仍被实际观测到。当前全部修改与 Complex 整拍转换一起冻结后启动新的完整 OOC，任务记录
为 `.work/logs/vu13p_timing_20261023/l1_priority_dma_queue_complex16_ooc_job.json`。
时钟仍为 5 ns，最终结果未出，尚不能宣称整核 200 MHz 通过。

### Complex 整拍转换的功能结果与 OOC 失败边界

Mixed-FMA 的逐元素定点出口替换为四级 64-bit word 转换：四个 FP16→INT16 或两个
FP32→INT32 同拍处理，解码/对齐/RNE/饱和流水复用；上半两个 lane 只实现 FP16。
纯 F2I 绕过乘一加零，直接使用输入缓存。驻留槽由 8 到 16，隐藏读返回及出口退休延迟。
对四行、每行 256 个元素的无停顿 FP32 F2I，同一测试由 779 到 527 周期，512 个
写拍在连续 512 周期内输出；FP16 F2I 为 274 周期，256 个写拍的输出区间为 257 周期。
这些是组件结果，不是完整模型速度。记录分别为 `mixed_word_quant_bypass.log` 和
`mixed_word_quant_slots16.log`；`complex_word_stream_final16.log` 的六种模式均通过。

独立标准 Python/IEEE 数值参考覆盖全部 65536 种 FP16 位型与 32 种 fraction bits、
FP32 指数/尾数边界及混合随机流，共 606208 个连续 word，发射和输出均无空拍。
`float_fixed_word.log`、后续格式预解码版的 `float_fixed_mode_decode.log` 均通过。
公共 F2I 指令夹具复现旧版本将 FP32 `0x007fffff` 转成整数 4 的错误；正确值为 0。
新版本也验证 FP16 次正规数在 fraction_bits=31 时的非饱和结果，并通过 NaN、无穷、
负数及 ties-to-even 边界。最新 `complex_mode_decode.log` 的定向检查与完整 Complex
无停顿/反压回归全部通过。CModel 现有 `npu_complex_float_to_fixed` 已实现相同 RNE 与
饱和规则，无须改变其数学行为；旧周期估算尚未按此流水重新校准。

OOC 保留 5 ns、0.2 ns uncertainty、1 ns IO，不以综合或布局估计的正 WNS 作为通过。
生产 16 槽使用的 6-bit 标记版完成布线后 setup 为 +0.131 ns，但 hold 为 -0.968 ns，
因此失败。显式两轮 hold 修复仍为 setup -0.247 ns、hold -0.959 ns，判负。
固定 PartPin 并启用分区属性的对照为 +0.578/-0.756 ns，仍失败。报告分别保存在远端
`/tmp/npu_goal_20261023/float_fixed_word_{tag6,tag6_holdfix,partition}/summary.txt`。

最差 setup 来自原始 `fp16_i` 对首级格式选择的 112 扇出。将两种格式分别解码登记，
在对齐级使用已登记的模式选择；移位、RNE、饱和和四拍延迟不变。该版再次通过全部
606208 word 及完整 Complex 回归；布线后 setup 改善为 +1.023 ns，hold 仍为 -0.909 ns，
不得称作 OOC 通过。报告为 `float_fixed_mode_decode_ooc/summary.txt`。
残余最差 hold 主要为输入至首级寄存器，继续保留真实 IO 检查；不新增 false path，
不调整时钟或将只检查内部寄存器的结果代替完整 OOC。

显式 hold 优化依据 Vivado 2024.2 [UG835 phys_opt_design](https://docs.amd.com/r/2024.2-English/ug835-vivado-tcl-commands/phys_opt_design)，
失败报告和输入 DCP 均保留。手动恒等 LUT 延迟的私有实验首次因输入连接被裁剪而停止，
未进入生产脚本；修正连接次序后的独立实验仍因同一连接 DRC 失败，也不作为通过证据。

### 第二批完整整核复核与面板状态并行仲裁候选

完整整核结果再次说明局部正时序不能替代整核：包含入口寄存及 16 槽 Complex 的冻结
版本，综合后 WNS=-0.986 ns；再加入仲裁位图归约和 DMA 读地址队列的冻结版本为
WNS=-1.120 ns、TNS=-124.929 ns、178 个失败端点。后者最差路径为
`panel_reserved_q[3]` 经普通仲裁到客户端 `reserved_count_q.CE`，23 级逻辑。
报告为 `/tmp/npu_goal_20261023/ooc256_l1_priority_dma_queue_complex16/summary_post_synth.txt`。
这些版本仍在布局布线，不报告已通过 200 MHz。

下一候选先并行计算“无面板”及每个 chunk 的读/写面板条件下的完整仲裁结果，最后才由
面板信用、chunk 和读写类型选择，切断它们穿过 RR 选择和同 row 冲突归约的长路径。
没有在面板停顿时保守占用空闲 bank，也不增加响应拍数。私有源为
`.work/vu13p_goal_20261023/npu_l1buf_parallel_context.sv`，799 行；尚未替换生产版本。
15 客户端随机读写、4/8/16 bank 的面板连续流、地址旋转及读写边界已通过，面板仍为
6570/4577/3119 周期，见 `l1_parallel_context_test15.log` 和 `l1_parallel_context_panels.log`。
独立综合在 `l1_parallel_context_ooc.log` 运行，最终时序与资源尚待报告。

提交前另从 Git 暂存树 `821ad88ac11167f8e6f5365a2235491fb2edb736` 导出独立源快照，
远端重新编译执行 606208 word、Mixed-FMA 六模式、完整 Complex、F2I 定向边界及反压回归，
全部通过。日志为 `indexed_complex_word_tests.log`。该检查不依赖工作区中未提交的
INT16 argmax 等其他功能修改；数值与吞吐正向不代表 OOC hold 已通过。

### 并行仲裁反例、前缀归约及物理上下文后续核验

面板状态全展开的私有候选已完成独立综合：48556 LUT、16914 FF、512 RAMB36，
WNS=-0.285 ns。对照已合入的位图归约版为 32350 LUT、16868 FF、512 RAMB36、
WNS=+0.542 ns，因此全展开候选不合入；未完成的整核冻结综合已终止并保留日志。报告目录为
`/tmp/npu_goal_20261023/l1_isolated_parallel_context/`。

固定低位掩码的并行前缀归约替换补码最低位提取，独立综合得到 32880 LUT、16889 FF、
512 RAMB36、WNS=+0.604 ns；15 客户端随机事务与 4/8/16-bank 连续面板均通过，
周期不变。该小幅正向不能单独证明整核通过，尚等待轮转掩码版的同源对比。

布局后的最差路径另外暴露了控制输出风险：旧冻结整核的面板返回 FIFO 经全核 idle
归约到 `dvfs_prepare_ack_o` 为 -1.240 ns，`power_down_ack_o/core_idle_o` 也在前列。
为避免仅登记应答造成错误的提前应答，私有候选只在 L1 中登记保守 empty 快照，
原始请求 valid 同时阻止快照写入空闲、并立即撤销外部空闲。新请求入队、阻塞响应和
排空后的恢复均通过专门测试；正常 bank 及面板吞吐不变。该候选尚未作为时序通过结果。

手动恒等 LUT 的第三次私有 ECO 改为在目标寄存器所属层级内插入，消除了先前的无驱动
输入问题，但重建路由时触发 CARRY 物理 shape DRC，仍判失败，不进入生产脚本。
完整整核则从相同放置 DCP 启动显式 `ExploreWithHoldFix` 及必要时的一轮 `-hold_fix`
对照，保持 5 ns、0.2 ns uncertainty、1 ns IO，任务记录为
`l1_dma_complex16_hold_aware_job.json`。尚无新的布线通过结论。

### Complex raw-FP32 模式准入登记与整核前缀候选复核

布局检查点 `ooc256_mv_fifo_l1_decode` 的第三类关键路径从 task router 的 opcode
经过 raw-FP32 模式识别、浮点裁剪和操作数选择，到慢数学请求 FIFO，17 级逻辑、
setup=-1.068 ns。模式识别现移入既有 `npu_complex_task_mode_registers` 的准入拍，
只增加一个模式结果寄存器，不新增执行级，不改 FP32/定点数值规则。

远端 `complex_raw_mode_tests_retry.log` 通过 36 组 raw RMSNorm/LayerNorm/SiLU
字段破坏与保持检查、256 opcode 的 1025 次任务模式检查，以及完整 Complex
无停顿/反压回归。首次新夹具误把 INT16 的编码 3 作为 INT32；改为引用公共
`NPU_DTYPE_INT32` 后完成上述检查，未修改公共 dtype ABI。

随后从暂存树 `6c8c704efbe4b10cade1113a30559813a4d8671a` 独立导出 RTL，
压缩包 SHA-256=`db1ffc4bd940140c976f51159dc67365da3f5fc534c3941464061ead48d62f19`，
重新编译并通过模式检查、完整 Complex、F2I 定向数值和反压回归，日志为
`indexed_complex_raw_mode_tests.log`。因此该提交不依赖工作区中的其他 INT16 argmax 修改。

轮转掩码候选的独立 L1 为 34057 LUT、17236 FF、WNS=+0.553 ns，仍为 512 RAMB36。
其完整整核冻结候选综合后为 WNS=-0.174 ns、TNS=-7.913 ns、56 个 setup 失败端点，
最差 L1 路径 19 级。前一冻结候选为 -1.120 ns、-124.929 ns、178 个端点、23 级；
两个全核快照还包含不同的 Complex 格式预解码，不能将全部差值归给单项 L1 写法。
报告为 `ooc256_l1_prefix_mask_complex_mode/summary_post_synth.txt`，仍不是时序通过。

固定前缀与保守 idle 快照组合已通过 64/128/256-bit 原生 DMA 逐 byte 回归，分别为
`DMA_NATIVE_WIDTH_ALL_PASS`，输出连续段及 DDR 读写同拍均保留；日志为
`l1_prefix_idle_dma_tests.log`。包含准入 raw-FP32、前缀与 idle 快照的最新全核候选
正在 `l1_prefix_idle_hold_aware_ooc.log` 综合/实现，源文件摘要与 PID 在同名 job JSON。

显式路由独立转换器的输入 net 仍未改善虚拟接口 hold：最终 setup=+1.023 ns、
hold=-0.909 ns，仍判失败。未将输入 hold 排除，也未修改时钟和 IO 预算。

### 描述符 BRAM 输出登记：面积与流水回归

根据完整布局中的 BRAM→descriptor 装配路径，通用 SDP RAM 新增默认关闭的
`OUTPUT_REGISTER`；仅描述符 payload 缓存开启，回放有效位由一位改为两级。
不复位 RAM 或数据寄存器，不新增任务上下文，也不改变 descriptor 内容及寻址 ABI。

同源公共 RAM、VU13P-2、5 ns/0.2 ns uncertainty/1 ns IO 的独立综合对照为：

| 指标 | 一拍读 | 两拍读输出 |
| --- | ---: | ---: |
| LUT | 3595 | 3111 |
| FF | 4319 | 4339 |
| BRAM tile | 33.5 | 30 |
| 综合后 WNS/ns | +1.181 | +1.185 |

数据来自远端 `/tmp/npu_goal_20261023/desc_{before,after}_output_register/`。
新 payload 29 个 RAMB 原语中只有 3 个的 DOB_REG=1，其余仍是未启用该内部输出级的
原语；不能把部分吸收描述为全部 DO_REG=1。此处总 LUT 减少 484、FF 增加 20、
BRAM 减少 3.5 tile，仍不能替代新版本整核布线时序。

`descriptor_output_register_abort_tests.log` 中，RAM 自动/BRAM、单级/双级输出四组合
各 8000 次有效读通过；同址读写保留旧值，读空拍输出保持。2048/1728-bit 两种上下文
的真实 loader→scheduler→Matrix/Complex dispatch 全部通过，并分别完成 5 次缓存
回放，检测首字延迟=2、字间隔=1；首部、中部、尾部取消及随后重取/再次命中也通过。

`probe_external_desc_loader.tcl` 不再在综合前静默使用旧 10 ns 时钟；默认读取统一 OOC
配置，也可显式传周期，IO 约束在综合前应用。其 summary 标记 post_synth/diagnosis_only，
不输出最终时序通过。分层时序脚本也已匹配 engine_cluster 之后的真实层级，分别记录
源模块的 setup/hold 和寄存器间路径，保留跨模块/IO 检查；寄存器子集不等于整核通过。

另一个保留的全核候选 `ooc256_l1_prefix_idle_hold_aware` 综合后 WNS=-0.402 ns、
TNS=-7.783 ns、75 个失败端点，最差路径已转为 group-requant 的 tile_cols 到状态更新，
22 级逻辑。该候选未包含本节 descriptor 读输出级及后续 L1 返回选择流水。其布局布线
仍在进行，不能以其他输入快照的局部正 WNS 宣称它通过。

本次提交另由暂存树 `0edf22a13f3dc7aa4ca5a056e7fbb53d09489454` 独立导出并在远端重编译；
输入 tar SHA-256=`ef0afd04c1fbf50195178cbae1b888b69b632cf90a0540a3d56e4d34d2e6139c`。
`indexed_descriptor_output_tests.log` 中四组 RAM 各 8000 次有效读、2048/1728-bit
两类上下文的完整 descriptor→scheduler 集成，以及缓存首/中/尾取消恢复全部通过。

### 分组重量化端口握手去交叉反馈（2026-10-23）

`l1_prefix_idle_hold_aware` 综合后最差为 tile_cols→FSM、22 级逻辑。原因是九个互斥
内存流的局部 fire 又使用全局 `l1_req_valid_o`，使不属于当前状态的 beat-count/error
条件经过 OR 汇聚，返回其他流的计数器与状态机。改为各流局部 valid 与 ready 相与；
外部请求仍由相同九项 OR 产生。应答 ready 在所属状态恒为真，因此应答 fire 也直接使用
本流状态和 rsp_valid。增加仿真 onehot0 断言证明端口所有者不重叠，无新增执行拍。

远端 `matrix_owner_fire_tests_final.log` 完整通过 v2/v3/v4、四行批次、反压、三个 FINAL
故障位置、profile 错误排空、Direct/scale/context 重叠与 K=256/896/4864。最长 38 组
精确宽部分和与一次 RNE 输出通过；流水供数 group 间隔 45–49 拍，尚不是模型性能结论。
补齐两个独立回归目标遗漏的 numeric-events 源文件。旧 long-group 夹具写死四 PE 的
65 拍窗口，与当前默认 16 PE 的 17 拍不符，现显式传 PE 参数并按 256/PE+1 验证窗口，
活跃槽仍独立要求每组 256，不以控制状态时间代替真实 PE 工作。

L1 返回试验把 ordinary bank 返回 16:1 选择分为两级 4:1，增加一拍和相应第六项
响应信用，panel 延迟不变；再把固定 chunk 行相等比较前置，chunk 只选比较的一位结果。
`l1_late_row_pipeline_tests.log` 的 15-client、4/8/16-bank 混合面板与长反压全部通过；
`l1_late_row_dma_tests.log` 三种 64/128/256-bit DMA 逐 byte 校验通过，并保留读写同拍。
返回流水独立综合 34639 LUT、21166 FF、512 RAMB36，WNS=+0.543 ns；晚选行比较版
独立 OOC 与整核还在运行，暂不以该候选替换生产 L1。

上述 Matrix 修改、descriptor 两拍缓存、raw-FP32 准入模式和私有 L1 返回/晚选行候选
已冻结为 198 个输入文件，整核日志为 `l1_return_late_row_matrix_local_fire_ooc.log`，
job JSON 与 source_hashes.json 保存 PID、命令、输出目录及逐文件 SHA-256。

旧冻结版本 `ooc256_mv_fifo_l1_decode` 已完成布线并失败：setup=-28.427 ns、
hold=-0.812 ns。最差 AXI rdata 输入→首 FF 为 0 级逻辑、34.123 ns 路由延迟；
route-status 报告 1139 条 antenna/island，不能以综合 -0.102 ns 替代最终结论。
另一个旧版本 `ooc256_l1_dma_register_complex_word16` 失败为 setup=-5.381 ns、
hold=-1.423 ns。现保留失败报告，分别追踪 OOC 接口物理上下文及真正内部路径。

Matrix 提交由暂存树 `6a919c9fc9c05289bd3d2b474c5797a4e97613cc` 独立导出
（tar SHA-256=`3e19658121026a09aa94821ecb0f17026bb8424becd75dae8a692f0e681705cd`）。
`indexed_matrix_local_fire_tests.log` 重编译并通过上述完整正常/反压/错误/长 K 与
流水供数回归；不依赖工作区尚未提交的 INT16 argmax 源文件重命名。

### AXI 主机窗口突发地址校验简化

AXI frontend 的 `l1_burst_ok` 允许窄单拍，所有多拍必须 size=3。因此末拍起始地址
偏移可等价为 `(beats-1)<<3`：单拍该项为零，多拍仅有 64-bit 一种合法大小。
以固定移位替代由 size 驱动的宽桶形移位，不更改对齐、4KB 页界、锁定、突发类型或
L1 末地址规则，也不增加事务拍。

远端 `axi_fixed_burst_tests.log` 的独立 64-bit 地址 oracle 覆盖 L1 前一页、第一页、
最后一页与 24-bit 地址尾页的全部 4096 偏移、1..256 beats、size=0..7，
共 33554432 组全部通过；实际 AXI 主机前端事务测试同时通过 13 条命令。
相同 5ns/.2ns/1ns IO 独立综合 LUT=772→730、CARRY8=18→16、FF=710 不变。
最差路径均为 AWLEN→AWREADY，WNS=+1.773→+1.758 ns，不能宣称整体时序改善；
此次保留的是等价移位简化和面积正收益，最终须进入新快照整核复核。

### L1 候选对照与 OOC 接口 hold 试验（2026-10-23）

所有本节构建在远端执行；独立综合统一 15 clients/16 banks/2MiB、VU13P-2、
5 ns/.2 ns uncertainty/1 ns IO。下表均为综合后结果，不能代替布线。

| 私有候选 | LUT | FF | RAMB36/URAM288 | WNS/ns | 决策 |
| --- | ---: | ---: | ---: | ---: | --- |
| 两级普通返回选择 | 34639 | 21166 | 512/0 | +0.543 | 继续检查物理实现 |
| 增加 chunk 晚选行比较 | 37267 | 21168 | 512/0 | +0.536 | 全核冻结试验中 |
| 按位 toggle 计数 | 37133 | 21167 | 512/0 | +0.493 | 不因少量面积下降替换时序候选 |
| 普通输入改为标准两项 head FIFO | 38235 | 21163 | 512/0 | +0.180 | 未获得时序收益，不合入 |
| head FIFO + UltraRAM | 37326 | 20768 | 0/64 | +0.311 | 仅证明存储映射，未合入 |
| BRAM cascade_height=1 | 38161 | 22217 | 512/0 | +0.536 | 继续核对内部 cascade hold |

head FIFO 的15-client、4/8/16-bank 面板及全部64/128/256-bit DMA均通过，
但实验说明“标准写法”不自动意味着更快；其宽 head payload 的 CE 负载使最差裕量下降。
保持原圆形两槽请求结构，改为试验缓存 slot/slot、slot/panel 的 row 相等结果：
比较 next 槽内容与 next 面板行，并与两者在同一时钟提交，不增加请求发射拍。
仿真断言每拍将缓存值与当前真实行重新比较，覆盖并发新面板、新普通输入与头指针翻转。
该候选四种 bank/client 回归已通过，独立 OOC 与原生 DMA 仍需以最终日志判定。

从旧整核 post_route DCP 单独报告寄存器路径，最差 setup=-1.669 ns：L1 面板行
到普通队列计数 CE；最差内部 hold=-0.156 ns：相邻 RAMB36 的 CASDOUTB→CASDINB。
这两项属于真实内部违例，不能全部归因于虚拟 IO。

为诊断裸 OOC 端口的 hold，从未布局的浮点转定点 word 流水综合 DCP 插入逐 bit
`LUT1 INIT=2'h2` 恒等缓冲，所有原约束不变，无新增寄存器或执行拍。78 个有效输入
各四级缓冲时，post_route STA 的 setup=+1.062 ns、hold=+0.010 ns、失败端点均为0；
相比同输入 DCP 的常规实现 1023 LUT，物理实现为1252 LUT，FF均529。八级缓冲反而
hold=-0.056 ns，因此不能按“更多缓冲一定更好”自动扩展。

四级版本 route-status 仍报告149条 antenna/island 和一个显式 gap；按逻辑 net 去重
分类为81个顶层边界网络、0个内部错误网络。HD.PARTITION标记后的重查报告与分类 TSV
保存在 `float_fixed_identity_synth_4/route_classification/`。这只构成该组件的 STA 正向
结果，不作为完整物理/父级集成验收，更不是整核 OOC 通过。该诊断 ECO 未进入生产 RTL。
证据为 `float_fixed_identity_synth_4.log`、`float_fixed_identity_4_route_classification.log`
及 `/tmp/npu_goal_20261023/float_fixed_identity_synth_4/`；全部保留失败与限定条件。

### 普通 DMA 请求入口寄存 FIFO

最新全核冻结版 `l1_return_late_row_matrix_local_fire` 综合仍失败：WNS=-1.312 ns、
TNS=-89.889 ns、206 个 setup 端点，L1 队首→信用计数为24级。该候选不合入主 L1；
继续保留冻结输入与报告，不将独立 L1 正裕量当作全核结论。

另一个已布局全核 `l1_prefix_idle_hold_aware` 的路径显示普通 DMA descriptor 判断
经过 L1 原始请求 valid、空闲归约到 power-down ACK，setup=-1.698 ns。为切断这条真实
跨模块路径，普通 DMA 主 L1 请求增加标准两项寄存 FIFO（94-bit packed 请求、CUT_READY）。
controller/stream 按 FIFO 接收记账，外侧仍以真实 L1 应答完成，done 仿真断言禁止遗留
排队请求；不改 power-down ACK、LSC 状态、中断或软件轮询语义。原生256-bit搬运路径
不受该普通64-bit兼容口修改影响。

远端 `dma_l1_fifo_tests.log` 全部通过：完整 DMA、aligned/unaligned copy/pack/split、
故障、stream、AXIS RX 与768-beat预取回归。64-byte copy为62拍，aligned pack/split
均83拍；普通请求增加一次排队延迟，峰值仍可每拍接收一项，不能称延迟没有变化。
同源、同 5ns/.2ns/1ns IO 的独立综合对照：

| 指标 | 无入口 FIFO | 两项入口 FIFO |
| --- | ---: | ---: |
| LUT | 7703 | 7427 |
| FF | 4441 | 4619 |
| BRAM/URAM | 0/0 | 0/0 |
| 综合后 WNS/ns | +0.722 | +0.942 |

记录在 `dma_legacy_{before,after}_l1_fifo_ooc.log` 与对应 `/tmp/npu_goal_20261023/`
输出目录。本节只证明功能、独立面积与综合裕量的正收益；全核布线和模型吞吐仍需验收。

首次暂存树独立核验中，DMA/stream/AXIS 已通过，但 `dma-stream-prefetch` 失败于
仓库缺少目标引用的测试文件：该文件仅存在远端工作区。本轮将远端165行的原始768-beat
测试纳入版本控制（源 SHA-256=`a287c1b129f3c3f00cbd81015d54ad1425cf434228d382cddca88b1dd761bb7f`），
使公开 Make 目标不再依赖远端遗留文件，然后从新暂存树重新核验。

补齐后的暂存树为 `83e3984cfa307a60fb18c35cf52d1d60fb4069f5`，
RTL tar SHA-256=`e27cbe700017e5f34226b1ddfff6b222e3454685a7ab8a7ccc2aab67876fc2f0`。
`indexed_dma_l1_fifo_complete_tests.log` 从独立解压目录重建，完整DMA、stream、AXIS
和768-beat预取均通过；源码包包含公开目标需要的测试，不依赖远端残留夹具。

行比较缓存单独综合为 WNS=-0.126 ns，因此未直接合入；加上同拍局部 phase/valid/write
副本后恢复至 +0.728 ns，另一并行双前缀选择版为 +0.713 ns。两者仍只是独立综合；
所有副本均与原状态逐拍断言一致，没有新增执行周期。后续继续按真实全核路径评价，
不因为某个局部名称或写法更简洁而跳过时序门禁。

### L1 入队预留响应额度与两级返回选择（2026-10-23）

针对全核路径“队首/面板 phase→双端口轮转仲裁→同址冲突→完成额度 CE”，
将普通响应额度从发射时分配改为入口握手时分配。每客户端八项端到端额度包含
两项请求 FIFO；已入队的请求不再从 bank grant 回查额度。请求计数显式 toggle，
普通返回的16:1选择拆为寄存的4:1与组选择，最短普通返回从4拍增至5拍，峰值仍为
每客户端每拍一项。面板流水、1R1W bank、地址 ABI、错误状态与量化数学合同不变。

统一 15 clients/16 banks/2MiB、VU13P-2、5ns/.2ns uncertainty/1ns IO 的独立综合：

| 版本 | LUT | FF | RAMB36 | WNS/ns |
| --- | ---: | ---: | ---: | ---: |
| 当前提交 `75d5183` 的 L1（`priority_reduce`） | 32350 | 16868 | 512 | +0.542 |
| 入队预留 + 两级普通返回 | 35203 | 21191 | 512 | +0.694 |
| 同方案增加 `cascade_height=1` | 36071 | 22238 | 512 | +0.473 |

这是以约2.9K LUT、4.3K FF换取独立综合裕量的正收益，并非面积压缩。
新最差路径变为 panel chunk→请求头，已经不再落在额度计数。非级联版虽然针对旧
内部 CASDOUTB→CASDINB hold 问题消除了结构，但 setup 裕量更低，暂不作为主线。
以上均不能代替整核布局布线通过。

`l1_ingress_credit_conservation_tests.log` 的15客户端逐拍检查外部握手计数、请求
FIFO、四级完成标签及响应 FIFO 的额度守恒；八项响应长期背压不覆盖、不丢失。
1920项随机请求353拍完成；256项同 bank读/写冲突262拍，跨 bank或同 bank不同行
读写134拍。4/8/16-bank各1000项连续混合面板通过，分别6570/4577/3119拍。
`l1_ingress_credit_pipeline_dma_tests.log` 的64/128/256-bit原生DMA均通过；256-bit
用例记录451个读写同时活跃周期、257项连续L1请求、128项连续写回。

LSC CSR、周期模型默认值和功能配置的参考 L1 延迟同步为5。首次独立源码构建发现
功能配置仍为4而使三个集成初始化失败；修复后，Dynamic A8的两个旧固定周期断言
又暴露了对旧延迟4的依赖，现改为335/50的固定控制与搬运项加实际配置延迟。未跳过
数据、错误或事务完成检查，也没有将高层周期估计宣称为RTL逐拍校准。

整核另有两个199文件冻结构建：`l1_ingress_credit_no_cascade_dma_fifo_ooc.log`
与 `l1_ingress_credit_ultra_dma_fifo_ooc.log`，都保留200MHz和原IO预算。后者仅试验
2MiB映射为64个URAM288，并严格检查0 RAMB36/RAMB18/LUTRAM/存储阵列FF；不修改
容量或协议。它们包含局部保层级候选，尚未构成主线物理验收。

旧 `l1_return_late_row_matrix_local_fire` 布局后为setup=-1.559ns、hold=-1.569ns，
不能继续宣称收敛。三项被新构建替代的旧实现已按精确PID停止，保留报告、DCP及
`superseded_ooc_jobs_1926.json`。未停止其他项目的综合、编译或推理作业。

最终独立暂存树 `f7ef115b89f29c424303d60bedcd24c3a4d8eb00`，源码 tar SHA-256
`5edc11ec857968ce7e956627eff4ff8ef567b4b71ecf2bac1282d6eb4cd2d1b3`。
`indexed_l1_ingress_v4_tests.log` 从独立目录重建后，CModel 48项0失败，公开L1地址/旋转、
默认5客户端bank/额度/尾写风险、4/8/16-bank面板、LSC/CRG/WDT和64/128/256-bit DMA
全部通过；不依赖未提交的INT16 argmax、批行编译器或其他工作区修改。

原生 `read_checkpoint -cell` 复用及临时EDIF拼装试验未成功，不作为时序证据；当前整核
结论仍只接受冻结源文件重新综合/布局/布线结果。接口约束保持5ns/.2ns/1ns，不用
不完整片段DCP、忽略内部违例或缩减功能的报告替代验收。

### 接受微小综合 setup 负裕量并进入实现与 SoC chat（2026-10-23）

本轮两项冻结整核 OOC 的综合后结果分别为：BRAM 非级联候选 WNS=-0.102 ns、
TNS=-0.262 ns、5个违例端点；URAM候选 WNS=-0.090 ns、TNS=-0.226 ns、3个端点。
两者保持VU13P-2、5ns时钟、0.2ns uncertainty和1ns IO预算。按用户要求，不再为这类
微小综合 setup 负裕量增加执行流水级，继续现有place/phys_opt/route。综合结果不等于
最终布线时序通过；原始实现与接口物理恒等缓冲候选分别保留，后者不作为板级验收。

BRAM候选最初被映射门禁误拦：Vivado推断的32个`memory_q_reg_mux_sel_b_pos_*`是
16个bank的返回多路器地址FF，并非L1数据阵列退化为FF。新增分类子过程同时检查名称
和D端所有起点，只有全部来自同bank `bank_command_q_reg*read_row*`的FF才归为
地址选择寄存器。报告分别列出存储FF、地址FF及逐项D端来源。512 RAMB36、0 RAMB18、
0 LUTRAM和0数据阵列FF的映射门禁仍保留，没有增加时序例外。

远端`l1_address_register_audit_v2.log`在真实post_synth DCP上证明32个地址FF；负向
控制在相同层级人为建立同名FDRE并通过`connect_net -hier`接到`m_axi_rdata_i[0]`，
显式确认D端来源后检查分类器拒绝该数据FF。测试通过，未写回或改变原始DCP。
第一次负向夹具未正确跨层级接线，因此只接受v2的已接线结果。

另外两项小实验不进入主线：DMA宽描述符输入FF增加DONT_TOUCH后，独立综合WNS仍为
+1.221 ns且FF增加64，未证明系统收益，恢复原实现；普通MIF请求两项FIFO只保留在
私有实验源，虽通过DMA/stream/AXIS/预取功能测试，独立WNS反而从+0.942降至+0.722 ns。
不以这些局部改动继续追逐已接受的微小综合违例。

远端SoC chat任务` soc_l1_ingress_chat_20261023_2026 `采用最新工作源码（基线755aa22，
源文件SHA逐项记录，包括未提交的integer argmax相关改动），独立固件和仿真输出目录，
不覆盖旧仿真。固件O3，Verilator O3、32线程编译、2线程执行；200MHz、256-bit NPU/系统
AXI、DDR时序开启、32K持久KV容量、真实ChatML prefill。已验证包的initial KV全零，
包SHA-256=`ba5dc1c8c9b718d33bc5ae4fe1ec4295ddd7002f56fc1885f7a8d9f29e7e3a0b`。
输入为`compiler/tests/data/qwen25_open_three_turn_zh.txt`，三轮每轮最多341个生成token。

日志位于远端`.work/logs/vu13p_timing_20261023/`：同名前缀的`.build.log`记录构建/启动，
`.stdout`仅记录解码后的对话界面，`.stderr`分离Python/tokenizer警告，`.sim.log`保留
UART记录和RTL进度/性能计数，`.manifest.json`记录源码、包和运行配置。启动时先做源码
构建前后一致性检查。按200MHz将实际周期折算成时间，回合统计包含真实prefill和UART
排空，不能把宿主机仿真运行速度当作硬件token/s。

当前导出图明确标记`release_sampling_executable=false`：仍是NPU argmax诊断路径，
不是官方temperature/top-k/top-p采样。新任务可作为RTL功能与吞吐测量，尚不能宣称
三轮开放语义、实际32K历史推理或10 tokens/s目标已经通过。

新任务已于远端2026-10-23 20:24:41实际进入仿真，supervisor PID=3571499，
frontend PID=3572718，RTL仿真器PID=3572777。构建31.835秒完成，构建前后源文件
哈希一致。已捕获真实UART READY、turn=1/input_tokens=46/retained_before=0，
运行至1,000,000周期（宿主55.930秒），accepted=1732、DMA完成387、Matrix完成1048、
Complex完成282，program_error_status=0。当前处于真实prefill，尚未生成回答token，
不据此推断最终10 tokens/s是否达标。`.stdout`已创建且仅包含对话界面；tokenizer警告
在独立`.stderr`，不会混入对话文件。
