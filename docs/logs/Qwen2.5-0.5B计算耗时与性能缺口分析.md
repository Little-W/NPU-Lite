# Qwen2.5-0.5B 计算耗时与性能缺口分析

## 1 分析对象与测试条件

分析对象为 Qwen2.5-0.5B-Instruct AWQ INT4 检查点。模型包含 24 个 Decoder
层，hidden size 为 896，FFN intermediate size 为 4864，Attention 采用 14 个
Query Head 和 2 个 KV Head，词表包含 151936 个 token。测试输入为“你好”，聊天模板
展开后共有 30 个 prompt token，官方 AWQ 模型的首个输出 token ID 为 108386，文本为
“你好”。

当前编译制品为 `qwen25_awq_w4a8_composition_v7`，包含 169 个 Linear、436 个
segment 和 84397 条 NPU 指令。composition SHA-256 为
`e84c70617cc59023ca0c81aba4b3c8909eaf80761a24d03d86f5aae784337b94`。其中 168 个
Decoder Linear 使用 AWQ INT4 权重和 INT8 乘法器输入，并用 INT16 保存投影输出；
tied LM Head 使用编译期生成的 W4A8 权重和 INT8 输出。

周期换算采用 100 MHz：

```text
等效时间（s） = cycle / 100000000
等效速度（token/s） = 100000000 / cycle
```

报告中的结果分为实测值、计算值和待验收项。CModel 周期来自 cycle model；SoC 周期来自
包含 RV64 CPU、NPU、AXI 和 DDR 时序模型的 Verilator 仿真。主机运行时间只反映仿真器
速度，不代表 100 MHz 芯片运行时间。

当前“全数值算子”CModel 路径已让 169 个 Linear、RMSNorm、RoPE、QK/PV Matrix、
Softmax、残差、SwiGLU 和 Argmax 经过 NPU CModel。Embedding 查表、张量格式转换和各次
调用的 scale 计算仍在 Python 侧完成，且 Python 耗时没有计入硬件 cycle。因此它用于
验证算子数值和当前指令执行成本，尚不能替代静态整图 SoC 测量。

## 2 当前验收状态

表 1  当前功能与性能状态

| 项目 | 当前证据 | 结果 |
| --- | --- | --- |
| 官方 Python 与 C++ CPU 四轮对话 | 两端生成的 47 个 token ID 逐个一致 | 参考后端数值一致；该模型在给定历史中把“2+3”回答为“4”，属于检查点本身的回答质量，CPU 后端未引入额外差异 |
| CModel 单个最终位置，全数值算子执行 | 输出 108386，与官方结果一致 | 功能通过；Embedding 和 scale 计算在 Python 侧，并使用官方 prefix KV，因此还不是独立完成 prompt 的结果 |
| CModel 单个最终位置，8 PE 与分组 GQA | 48,023,109 cycle，输出 108386 | 功能通过；100 MHz 等效 2.082331 token/s，尚未通过 37,037,037-cycle 的 2.7 token/s 门限 |
| CModel 完整 30-token prompt | 最终输出 108386“你好”，与官方结果一致 | 正确性通过；TTFT 为 1,422,808,854 cycle/14.228 s，逐位置重算实现尚未达到性能要求 |
| SoC staged 首 token | 49,660,750 cycle，输出 108386 | 功能通过，速度为 2.0136627 token/s；非 Linear 输入来自离线采集，未达到完整模型验收范围 |
| 完整 SoC 首 token | 尚无包含 prompt、KV、全部 Linear 与非 Linear 算子的连续程序证据 | 未完成 |

## 3 CModel 单位置真实累计结果

### 3.1 计数修正

通用 C Runtime 在每次 `npu_tvm_runtime_invoke()` 开始时执行 soft reset。此前 Python
端只在全部调用结束后读取一次计数器，因此 128146 cycle 实际只属于最后一次 Argmax，
其余 1513 次调用没有进入总周期。修正后，每次调用返回时立即读取并累加计数器，同时按
算子种类统计周期。此前记录的 39,763,367 cycle 和 2.5149 token/s 不能作为全算子
性能结果。

修正后的单位置测试仍输出 token ID 108386，但总周期为 **81,595,577 cycle**，100 MHz
等效时间为 **0.815956 s**，速度为 **1.225557 token/s**。该结果超过 2.7 token/s
对应的 37,037,037-cycle 上限 44,558,540 cycle，需要将总周期减少 **54.61%**。

表 2  单位置全数值算子周期分布

| 阶段 | 调用次数 | cycle | 总周期占比 |
| --- | ---: | ---: | ---: |
| 169 个 Linear，包含 LM Head | 169 | 36,493,438 | 44.725% |
| Attention QK/PV Matrix | 672 | 39,974,592 | 48.991% |
| SwiGLU | 24 | 2,392,152 | 2.932% |
| RMSNorm | 49 | 954,177 | 1.169% |
| 残差加法 | 48 | 873,264 | 1.070% |
| RoPE | 384 | 523,776 | 0.642% |
| Softmax | 336 | 256,032 | 0.314% |
| Argmax | 1 | 128,146 | 0.157% |
| 合计 | 1683 | 81,595,577 | 100.000% |

表 2 中 Linear 次数是模型层数统计；非 Linear C Runtime 调用共 1514 次。QK 和 PV
按 24 层、14 个 Query Head 分别调用一次，共 672 次。Softmax 为 336 次，RoPE 对每层
的 Query 与 Key Head 分开执行，共 384 次。

### 3.2 DMA 与计算阵列占用

Linear 阶段的 DMA active 为 36,488,223 cycle，非 Linear 阶段为 44,863,841 cycle，
合计 **81,352,064 cycle，占总周期 99.70%**。Linear Matrix MAC active 为 130144
cycle，Attention Matrix MAC active 为 8064 cycle，合计只有 **138208 cycle，占总周期
0.169%**。这些 active 计数可能相互重叠，不能与总周期直接相加，但足以说明当前性能由
搬运和调用开销决定，而不是 PE 算术吞吐决定。

Linear 读取 280,986,240 byte。DDR 首响应延迟设为 6 cycle 时，stream read 为
36,280,779 cycle，平均每周期传输 7.745 byte；相对于 64-bit、100 MHz 接口的理论
800 MB/s，利用率为 **96.81%**。Linear 总周期只比 stream read 多 212659 cycle，继续
单独压缩 Linear 控制周期的收益已经很小。

非 Linear 阶段中，Attention QK/PV Matrix 占 39,974,592 cycle，即非 Linear 周期的
**88.63%**。其 MAC active 只有 8064 cycle，而 DMA active 为 39,963,840 cycle。
原因是每个 Head 的 QK 或 PV 都作为独立 Runtime 模型执行；每次调用都重新配置、搬入
输入和常量、运行、搬出结果并复位 NPU。该方式验证了单个算子的数值，但与目标静态指令
流差异很大。

### 3.3 8 PE 与分组 GQA 复用实测

将 14 个 Query Head 按两个 KV Head 分为两组，每组 7 个 Query Head。QK 阶段让组内
7 行 Query 共用一次 K 面板，PV 阶段让 7 行概率共用一次 V 面板。A 的量化 scale 仍按
行独立计算，保持原逐 Head 数值合同。每个 token 的 QK/PV Matrix 调用由 672 次降为
**96 次**，避免同一个 K/V 面板被重复装入 7 次。

同一次修改将物理 PE 从 16 个减为 8 个；逻辑 16-lane step 分为低、高两个物理 phase，
每个 PE 保存两组逻辑 lane 的 accumulator context。若高 8 lane 的 enable mask 为空，
RTL 会跳过高 phase，因此 M=1 等窄形状不会无条件多耗一拍。

表 3  分组 GQA 后的单位置全数值周期

| 阶段 | 调用次数 | cycle | 总周期占比 |
| --- | ---: | ---: | ---: |
| 169 个 Linear，包含 LM Head | 169 | 37,128,842 | 77.315% |
| 分组 Attention QK/PV Matrix | 96 | 5,766,720 | 12.008% |
| 其余 Complex 算子 | 842 | 5,127,547 | 10.677% |
| 合计 | 1107 | **48,023,109** | 100.000% |

结果仍为 token ID **108386（“你好”）**。100 MHz 等效 **2.082331 token/s**，相对
81,595,577-cycle 基线减少 **41.14%**。DMA active 由 81,352,064 降为
**47,100,800 cycle，减少 42.10%**，已经超过“减少 30% DMA 搬运”的专项指标；但它仍占
总周期 **98.08%**。距离 2.7 token/s 门限还差 10,986,072 cycle，需要再减少当前总
周期的 22.88%。

Decoder Linear 的输出由 INT8 改为 INT16 后，乘法输入仍为 W4A8，权重字节数、
Matrix 指令数和单位置周期不变。该修改使得后续层重量化前能保留更多中间精度，
解决了 30-token prompt 内 KV 和残差状态的累计偏差。因此 W4A8 应被解释为乘法输入
合同，不应强制每个 Decoder 投影在写回时再损失一次精度。

该测量说明分组复用方向有效，也说明 1536 KiB L1 本身不能消除每层约 10 MB 以上的
权重流。下一阶段必须让 Linear 输出、Q/K/V、Softmax 概率和残差在同一静态指令流内直接
留在 L1，并将逐算子 Runtime soft reset 与输入/输出 DMA 合并掉。

## 4 PE 数量与 1536 KiB L1 方案

当前统一 Matrix/Vector 阵列已经改为 8 个物理 PE。每个 PE 保留 16 个 4×4 乘法叶，
INT4、INT8 和 INT16 每拍分别完成 16、4 和 1 次 MAC。100 MHz 的理论峰值依次为
**25.6、6.4、1.6 GOPS**。逻辑 16-lane 接口保持不变，由两个连续物理 phase 完成。
真实 L1 的 M=1、N=16、K=511 INT4 回归用 149 cycle 完成命令，32 个逻辑计算 step
对应 64 个连续物理 PE slot，稳态 physical occupancy 为 **100%**，L1 等待为 0。

L1BUF 已扩展为 **1536 KiB、16 个 1R1W bank**。物理 L1 与 DMA 地址扩为 21 bit，
RTL、Driver、CModel、编译器目标容量和能力寄存器同步更新；高地址 DMA 定向测试覆盖
`0x100200` 与 `0x100300`。Matrix/Vector/Complex 的 inline local reference 仍只能编码
20-bit byte address，因此编译器当前把 1 MiB 以上空间用于 DMA 驻留和从低地址开始、
允许跨过 1 MiB 边界的 Direct panel。普通计算张量的起始地址不得直接放到高窗口；完整
利用高窗口仍需增加由配置寄存器选择的 local-address page。

若 1536 KiB L1 和编译器驻留策略能够将当前全部 DMA active 理想减少 30%，且其他周期
不变，计算值如下：

```text
81595577 - 0.30 × 81352064 = 57189958 cycle
100000000 / 57189958 = 1.7486 token/s
```

因此“减少 30% DMA”本身不足以达到 2.7 token/s。Linear 权重读取已经接近总线满速，
主要新增收益必须来自以下变化：

1. 将 Attention 的 QK、Softmax 和 PV 按层或按多个 Head 合并为静态程序，避免 1344 次
   QK/PV 输入与结果往返外存；
2. 让 Linear 输出直接留在 L1 并由 RMSNorm、RoPE、Attention、SwiGLU 和残差指令继续
   消费，避免 Python/CPU 中转；
3. 对同一层共享的 Q、K、V、KV cache 和 MLP 中间结果进行存活区间分配，使用扩大的 L1
   保存可复用数据；
4. 将 436 个 Linear segment 和非 Linear 指令组合成连续程序，减少 CPU 地址配置、程序
   启停、等待和 event table 清理；
5. 权重窗口切换前等待旧任务全部完成，并在窗口切换时开始新的依赖事件编号周期，使单个
   长程序能够安全复用 255 个事件编号。

在 2.7 token/s 的 37,037,037-cycle 上限内，8 PE 后的 Linear 阶段已为
37,128,842 cycle，单独就超出门限 91,805 cycle。因此非 Linear 阶段不能作为串行附加项；
必须消除逐算子 Runtime 启停和 DDR 往返，并把它们嵌入权重流的等待窗口或与下一段
权重预取重叠。

## 5 SoC 周期分析

已完成的 staged SoC 测试包含 436 个 Linear 程序和 3 个 Argmax 程序。应用观测周期为
49,660,750，测试台结束周期为 49,672,790。NPU session active 为 48,823,879 cycle，
任一 NPU 引擎 active 为 47,691,466 cycle，Matrix L1 stall 为 0。

表 4  staged SoC 周期构成

| 项目 | cycle | 应用周期占比 |
| --- | ---: | ---: |
| 任一 NPU 引擎 active | 47,691,466 | 96.035% |
| NPU session 内无引擎 active | 1,132,413 | 2.280% |
| NPU session 外的应用周期 | 836,871 | 1.685% |
| 应用总周期 | 49,660,750 | 100.000% |

2.1 token/s 对应 **47,619,048 cycle/token**。当前 staged SoC 需要再减少 **2,041,702
cycle（4.11%）**。即使完全消除所有“无引擎 active”周期，47,691,466 cycle 仍比目标
多 72418 cycle，因此还需要减少少量 DMA 或引擎执行周期。合并程序可优先消除约 197
万周期的空档；权重、参数和 activation 只配置一次，再配合连续命令读取，可覆盖剩余
差距。

该 SoC 数据仍未计入完整非 Linear 图。若直接照搬当前逐 Head Runtime 方式，Attention
会增加约 4000 万周期，完整 SoC 不可能达到 2.1 token/s。SoC 达标必须以静态整图程序、
L1 数据驻留、成组 Attention 和真实 KV cache 为前提。

## 6 完整 prompt 的正确性与 TTFT

新的 INT16 Decoder 输出路径完整执行 30 个 prompt 位置、5070 个 Linear 和
13080 个 segment。最终输出 token ID **108386（“你好”）**，与官方 AWQ Python
oracle 一致。这证明 CModel 自行生成的 Q/K/V、KV cache、Attention、MLP 和残差状态已能在
整个 prompt 上保持首 token top-1 正确。

表 5  完整 30-token prompt 周期

| 阶段 | cycle | TTFT 占比 |
| --- | ---: | ---: |
| 5070 个 Linear | 1,113,865,260 | 78.29% |
| 全部非 Linear 算子 | 308,943,594 | 21.71% |
| 合计 | **1,422,808,854** | 100.00% |

100 MHz 下 TTFT 为 **14.228 s**，prefill 吞吐约为 **2.108 prompt token/s**。这个路径为了
精确对比每个 causal 位置，对 30 个位置各自执行一次 M=1 解码图，因而 Linear 权重被重复
读取 30 次。正式 prefill 必须用 M>1 分块执行每层，让一次权重装入服务多个 prompt token；
当前 TTFT 用于正确性回归，不能作为最终 prefill 实现的性能验收值。

## 7 后续性能验收顺序

1. 将逐位置重算的 prompt 验证路径改为 M>1 分块 prefill，每层权重只读取一次；
2. 增加 local-address page 配置，使计算引擎能够直接消费 1 MiB 以上的驻留张量；
3. 生成连续整图 NPU 程序，先在 CModel 达到正确 token 和不超过 37,037,037 cycle；
4. 在启用 DDR 时序模型的 SoC 上输出相同 token，不超过 47,619,048 cycle；
5. 在下一 token 推理启动后，由 CPU 经 UART 输出上一个 token，使串口输出与 NPU 工作
   重叠；
6. 使用可复用 KV cache 连续完成四轮对话，分别记录首 token、后续 token、上下文增长和
   UART 周期，四轮平均速度保持不低于 2 token/s。

Qwen2.5 验收完成后，再建立 Qwen3.5-0.8B INT4 导出与测试。该模型需要单独实现 Gated
DeltaNet 线性 Attention，并分别以单 token 不低于 2 token/s、4K 上下文不低于
1.8 token/s 作为 SoC 验收值。Qwen2.5 的标准 Attention 周期不能直接代替 Gated
DeltaNet 的周期预算。

## 8 复现入口与证据文件

修正后的单位置 CModel 统计由以下命令生成。命令因未达到 2.7 token/s 门限而返回非零，
JSON 结果仍写入日志：

```sh
make qwen25-cmodel-full-token 2>&1 | \
  tee .work/logs/qwen25_full_cmodel_nihao_v6_tcl6_by_stage.log
```

主要证据文件如下：

- `.work/logs/qwen25_full_cmodel_nihao_v6_tcl6_by_stage.log`：修正后的单位置分阶段周期；
- `.work/logs/qwen25_full_cmodel_8pe_grouped_gqa_20260910.log`：8 PE 与分组 GQA 后的正确 token 和周期统计；
- `.work/logs/qwen25_full_prompt_cmodel_8pe_grouped_gqa_int16_20260910.log`：INT16 Decoder 输出下 30-token prompt 的正确首 token 和完整周期；
- `.work/logs/qwen25_awq_python_gpu_multiturn_4x32.log`：官方 Python 四轮 token 序列；
- `.work/logs/qwen25_awq_cpu_multiturn_4x32.log`：C++ CPU 四轮 token 序列；
- `docs/Qwen2.5-0.5B-INT4原生NPU部署与验证.md`：已提交的 staged SoC 结果与复现命令；
- Git 提交 `0439b58`：49,660,750-cycle staged SoC 基线。

## 9 8 PE INT16 staged SoC 控制开销实验

8 PE、INT16 Decoder 制品在未优化裸机上的精确周期为 50,994,610，对应
1.960991 token/s；完整 telemetry 为 DMA 51,861、Matrix 32,536、Complex 594，AXI
读取请求 265,518 次、读取 beat 35,293,262 个。DMA active 为 41,381,857 cycle，
Matrix active 为 35,061,352 cycle，任一 NPU 引擎 active 为 49,126,230 cycle。

复用同一 NPU session 的固定配置，并把 Program 状态查询间隔改为 256 cycle 后，输出
token 保持为 108386，应用周期降至 **50,549,677**，减少 **444,933 cycle（0.8725%）**，
即 **1.978252 token/s@100 MHz**。任务数和 AXI 主端读流量不变，证明该收益来自 CPU
控制访问与 segment 间空档缩短。距 2.1 token/s 上限仍差 **2,930,629 cycle（6.16%）**；
下一项可独立测量的优化是把 84,397 条 cmd128 从逐命令 2-beat 读请求改为最多 8 条命令
的突发预取，同时保持 4 KiB 边界及控制指令屏障语义。

以上两组 SoC 数据均使用 staged activation package，不代表完整数值图。完整 SoC 验收
还需从 prompt/KV 状态执行全图，并逐 token 与官方 AWQ oracle 比较。

## 10 八命令突发取指实测

Program Sequencer 把相邻 cmd128 合并为最多 8 条命令的 DDR burst 后，staged SoC 输出
token 仍为 **108386**。应用周期为 **49,733,617**，即 **2.010697 token/s@100 MHz**；
相对未优化的 50,994,610 cycle 减少 1,260,993 cycle（2.4728%），相对稀疏轮询版本的
50,549,677 cycle 再减少 816,060 cycle。

| 指标 | 未优化 | 八命令 burst | 变化 |
| --- | ---: | ---: | ---: |
| AXI 读请求 | 265,518 | 191,503 | -74,015（-27.88%） |
| AXI 读 beat | 35,293,262 | 35,293,262 | 0 |
| DMA active | 41,381,857 | 41,314,618 | -67,239 |
| Matrix active | 35,061,352 | 35,061,352 | 0 |
| 任一引擎 active | 49,126,230 | 48,287,362 | -838,868 |
| NPU session active | 50,156,286 | 49,315,602 | -840,684 |

2.1 token/s 的上限为 47,619,047 cycle；当前仍超出 **2,114,570 cycle（4.44%）**。
读 beat 完全不变说明该优化只合并命令请求。当前 sequencer 在一批命令全部读完后才开始
提交，尚未实现取指与调度的生产/消费重叠；后续需增加后台 FIFO 预填充，并把 segment
内部的逐 tile 权重 DMA 和逐批 MQR1 DMA 改为 L1 大块驻留。

v7 composition 当前只分配最多 77,824-byte weight 双缓冲和 4,096-byte parameter
window，尽管物理 L1 已有 1536 KiB。436 个 segment 因而生成 28,504 条 weight DMA 和
23,116 条 MQR1 DMA。下一阶段应给普通 Linear 分配约 0.5～0.8 MiB 连续权重区域，并给
重量化参数保留至少 80 KiB；每个 resident block 只做少量 bulk DMA，再连续发出 GEMM。
LM Head 的 607,744-byte输出区和本地地址编码限制需在分配器中单独处理。

本节数据来自 oracle activation staged 回放，用于隔离 sequencer 和数据通路开销；它不
是完整 SoC token。最终门禁仍要求同一裸机 SoC 会话保留 KV/history，连续三轮逐 token
与官方 AWQ oracle 硬比较，并以全部生成 token 的总周期计算平均性能。

## 11 阵列利用率统计口径

SoC 测试台现按 Matrix task 累加 Direct datapath 的四个原始计数，并增加 DMA-Matrix
active 周期交集。2,000,000-cycle 烟测在 1,000,000 cycle 的首个采样如下：

| 指标 | cycle 或 slot |
| --- | ---: |
| 已完成 Matrix task | 707 |
| Matrix compute window | 22,624 cycle |
| logical active step | 11,312 cycle |
| active PE slot | 180,992 slot |
| available PE slot | 180,992 slot |
| DMA-Matrix overlap | 662,693 cycle |

物理 PE slot 发射利用率为 `180992 / 180992 = 100%`。logical active step 与 compute
window 的 50% 比例来自 8 个物理 PE 对一个 16-lane 逻辑 step 的低、高两个 phase，不能
作为气泡率。后续比较优化时同时报告：`active_pe_slots / available_pe_slots`、Matrix
active/token、DMA-Matrix overlap/token，以及由 composition 的真实 M/N/K 推导的非
padding 有效 MAC 数。`pe_issues` 只表示逻辑发射次数，不再单独作为利用率结论。

## 12 后台指令 FIFO 实测

在八命令 burst 基础上，将取指 reader 和 dispatcher 改为独立 producer/consumer，并用
16-command 环形 FIFO 容纳当前与下一批命令。staged SoC 的 token 继续为 **108386**，
应用周期从 49,733,617 降至 **49,702,529**，即 **2.011970 token/s@100 MHz**。本轮只再
减少 31,088 cycle（0.0625%），证明命令短请求合并已经取得大部分收益，后台预填充不能
单独填补 2.1 token/s 缺口。

| 指标 | 后台 FIFO 实测 | 比例 |
| --- | ---: | ---: |
| active/available PE slot | 8,329,216 / 8,329,216 | **100%** |
| active step / compute window | 520,576 / 1,041,152 | 50%（两个物理 phase） |
| Matrix active / token cycle | 35,061,352 / 49,702,529 | 70.54% |
| DMA-Matrix overlap / Matrix active | 28,957,137 / 35,061,352 | 82.59% |
| DMA-Matrix overlap / DMA active | 28,957,137 / 41,325,395 | 70.07% |
| AXI read request / beat | 191,503 / 35,293,262 | 与仅 burst 版本相同 |

2.1 token/s 门限为 47,619,047 cycle，当前仍超出 **2,083,482 cycle（4.38%）**。因此下一
轮直接减少数据 DMA 命令：按真实 tile 边界把连续权重合并为不超过 128 KiB 的 resident
block，在两个 L1 bank 间轮换，并在当前 block 首条 Matrix 发出后预取下一 block。该路径
必须继续保持上述 100% 物理 slot 利用率和 DMA-Matrix 重叠。

## 13 Matrix grouped AWQ 逐状态周期画像

Qwen2.5 v7 composition 的 32,536 条 Matrix 命令全部为 M=1、N=16 grouped W4A8：
K896 有 27,160 条、K1024 有 1,344 条、K1280 有 4,032 条。无 panel gap 的 Direct
定向画像如下；`quant` 包含 issue、drain、store 和最终 response wait。

| K / group 数 | param | A-cache | compute+drain | quant 优化前 | quant 优化后 | 总周期优化前 | 总周期优化后 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 896 / 7 | 35 | 126 | 238 | 410 | 116 | 838 | 544 |
| 1024 / 8 | 40 | 144 | 272 | 474 | 131 | 963 | 620 |
| 1280 / 10 | 50 | 180 | 340 | 602 | 161 | 1213 | 772 |

旧实现的量化收尾占单条命令约 49%：INT32 分块规则使每个中间 group 的 8 个 pair 各自
排空一次六级 MQR1 pipeline。8 pair 连续发射后只排空一次，每个中间 group 减少
49 cycle；对真实命令分布求和，Direct Matrix 状态周期理论上减少 10,224,144，定向
命令缩短 35.1%～36.4%。这个数值尚未扣除 SoC 中与 DMA 并行的周期，因此只能作为
Matrix 上界，必须用 staged SoC token 重新测量应用周期。

现有 A-cache 画像也给出下一项硬件机会。每条 grouped 命令按 128-byte group 重新从 L1
装载 A，v7 一共读取 30,872,576 byte activation，并占 4,341,456 个 A-cache 状态周期。
按同一 Linear 内相同 activation 版本、L1 基址和 K 合并后，652 个复用域只需读取
676,352 byte，可消除 30,196,224 byte（97.81%）和理论 4,246,344 个装载状态周期。
实现时应使用约 8 KiB 的规范 RAM，并由新配置寄存器明确给出 cache base、length、valid
或 generation；编译器在 activation DMA 覆盖前显式失效，不能依靠地址相同猜测数据版本。
M/N 的有效尺寸各只需 4 bit，其原高位已在本轮用于把 requant profile 扩展为
10 bit，因此 A-cache 控制应使用配置寄存器或新控制指令，不再占用这些字段。

## 14 权重与 MQR profile 块驻留实测

v9 compositor 将逐 tile 权重和 MQR1 参数搬运改为成对的 resident block。每个 weight
block 不超过约 128 KiB，其对应的 profile records 一次搬入 64 KiB parameter window；
两套 L1 block 轮换，使当前 block 的多条 Matrix 与下一 block 预取并行。为容纳一个
block 的 profile，`DIRECT_GEMM` 使用 M/N 字段未使用高位把 profile 索引扩展到 10 bit；
W4 grouped K 上限同步提高到 4864，使 down projection 的 38 个 AWQ group 可由一条
Matrix 命令连续处理。

| 指标 | v7 后台 FIFO | v9 resident block | 变化 |
| --- | ---: | ---: | ---: |
| 总命令 | 84,397 | 32,613 | -61.36% |
| weight DMA | 28,504 | 2,160 | -92.42% |
| MQR1 DMA | 23,116 | 1,708 | -92.61% |
| Matrix 命令 | 32,536 | 28,504 | -12.39% |
| AXI read request | 191,503 | 145,628 | -23.96% |
| AXI read beat | 35,293,262 | 35,189,694 | -0.29% |
| 应用周期 | 49,702,529 | **46,484,238** | -6.47% |
| 100 MHz token/s | 2.011970 | **2.151268** | +6.92% |

v9 staged CModel 先以 token 108386 通过，周期为 38,582,667（2.591837 token/s）。精确
SoC 随后输出相同 token，应用周期比 2.1 token/s 门限少 **1,134,809 cycle**。SoC 中
DMA active 为 38,647,399 cycle，Matrix active 为 34,819,432 cycle，交集为
28,433,321 cycle，即 Matrix active 的 81.66%；任一引擎 active 为 45,851,358 cycle，
说明块放大显著减少 DMA 启动空档，同时仍保持大部分 Matrix 与 DMA 重叠。

本 composition 有 241,192 个 128-K AWQ group。每组产生 256 个物理 PE issue slot，
理论 active/available slot 为 **61,745,152/61,745,152（100%）**；所有 169 个 Linear
的有效 M/N/K 均按 8-PE/16-lane tile 整除，因而 493,961,216 个 MAC 全部为非 padding
有效 MAC。当前 SoC 硬件计数在内部 group 的 `accum_clear` 上重置，只报告
7,297,024/7,297,024，比例仍能证明最后 group 无气泡，但绝对值不足以验收整 token；
后续用任务级 perf clear 修复后，应直接观测上述 61,745,152 slots。

制品 composition hash 为
`0e0abd5e6c40cef9a4b28bed3c626afb26e8d9a20d35817de7a0fed06cee22dc`，staged package
hash 为 `cae38a495167c14c0d43e6ea7fe1bb906c543c2da8d0cc3d4d4b5e097e463d5a`。精确 SoC
日志为 `.work/qwen25_profile_block_v9_soc_exact.log`。这些数据属于 activation staged
微基准；最终结论仍要求完整数值图在同一 SoC 会话连续生成三轮 token，并与官方 AWQ
greedy oracle 逐项硬比较。

## 15 PE telemetry 跨 grouped K 的统计修正

第 11、12 节记录的 8,329,216 和后续 v9 实测的 7,297,024 active slot 都是旧计数器在
每个内部 K-group 被 `accum_clear` 清零后的结果，分别等于 32,536 和 28,504 条 Matrix
命令乘以最后一个 group 的 256 slot。它们能证明最后 group 没有 PE slot 气泡，但不能
代表整条 grouped 命令的计算工作量。

v9 的精确命令分布是 K896×27,160、K4864×1,344。按 `K/128` 计算，共执行 241,192 个
内部 group；修正后的完整计数应为：

| 指标 | 完整 group 期望值 |
| --- | ---: |
| compute window | 7,718,144 cycle |
| active step | 3,859,072 cycle |
| active PE slot | 61,745,152 slot |
| available PE slot | 61,745,152 slot |
| physical PE slot 利用率 | 100% |

任务级 `perf_clear` 将计数生命周期从单个 K-group 扩展到整条 Direct 命令；逐 group 的
accumulator、operand 和 A-cache credit 清零保持原语义。K4864 定向测试严格得到
`1216/608/9728/9728`，与 38 group 的解析值完全一致。该修正只提高性能观测的完整性，
不改变 Matrix active cycle、token 周期或实际 PE 发射。

## 16 v9 resident block 与 grouped AWQ 流水组合结果

最终复测使用 DDR timing 模型，启动 marker 为：

```text
SOC_DDR_MODEL enabled=1 timing=1 banks=8 row_bytes=8192 t_rcd=6 t_cl=6 t_rp=6 t_ccd=1
```

同一 v9 staged package 在 resident block 基础上启用 grouped AWQ 中间结果连续重量化，
输出 token 仍为 **108386**。应用周期为 **45,928,406**，测试台周期为 45,940,464，
100 MHz 等效 **2.177302 token/s**；比 2.1 token/s 的 47,619,047-cycle 上限少
**1,690,641 cycle**。

| 指标 | resident block | + grouped 流水 | 变化 |
| --- | ---: | ---: | ---: |
| 应用周期 | 46,484,238 | **45,928,406** | -555,832（-1.20%） |
| token/s@100 MHz | 2.151268 | **2.177302** | +1.21% |
| DMA active | 38,647,399 | 38,640,086 | -7,313 |
| Matrix active | 34,819,432 | **24,397,720** | -10,421,712（-29.93%） |
| DMA-Matrix overlap | 28,433,321 | 18,649,608 | -9,783,713 |
| 任一引擎 active | 45,851,358 | 45,206,046 | -645,312 |
| AXI read request/beat | 145,628 / 35,189,694 | 145,628 / 35,189,694 | 不变 |

Matrix active 大幅下降而 token 只缩短 55.6 万 cycle，是因为 DMA active 已成为组合后的
长板：流水优化消除的 Matrix 周期多数原来已藏在 DMA-Matrix overlap 中。组合后 Matrix
active 占应用周期 53.12%，DMA-Matrix overlap 占 Matrix active 76.44%；后续提高完整
数值图性能时，应继续提高跨投影/层的数据驻留，不能仅缩短 Matrix 控制状态。

任务级 telemetry 终态为：

| 指标 | 实测值 | 验收 |
| --- | ---: | ---: |
| compute window | 7,718,144 cycle | 等于静态解析 |
| active step | 3,859,072 cycle | 等于静态解析 |
| active PE slot | 61,745,152 slot | 通过 |
| available PE slot | 61,745,152 slot | 通过 |
| 发射窗口 slot 利用率 | **100%** | 通过 |
| 全 token 周期物理 slot 占用率 | **16.80%** | 诊断值 |
| 非 padding 有效 MAC | 493,961,216 | **100% 有效** |

`active_step/compute_window=50%` 是 8 个物理 PE 完成 16-lane logical step 的两个 phase，
不是气泡。所有 Linear 的 M/N/K 均整除当前 tile 规则，因此 493,961,216 个 MAC 没有用
padding 虚增。完整日志为
`.work/qwen25_profile_block_pipeline_telemetry_marker_v9_soc_exact.log`。

该门限结果仍来自 activation staged 包，`full_cmodel_operators=false`；尚未覆盖 prompt
embedding 到 24 层 Transformer、KV 更新、采样和同一 SoC 会话三轮连续生成。最终验收
必须对三轮全部 token 与官方 AWQ greedy oracle 硬比较，并以所有生成 token 的总周期
计算平均 token/s。

## 17 完整可对话基准优先与现实性能区间

后续顺序调整为先完成完整静态图和连续对话，再在同一版本上建立性能基准。staged SoC 的
45,928,406 cycle 已占 2.1 token/s 上限 47,619,048 cycle 的 **96.45%**，只剩
1,690,642 cycle；因此 2.177302 token/s 不再作为完整部署性能结论，也不先启动只等待
`Q25FUL1` 文件的后台任务。

`tf_2_18` 下重新执行 v7 全 prompt CModel，“你好”的 30 个 ChatML token 均由全算子路径
逐位置生成 KV，最终 token 为 **108386（“你好”）**，与官方 AWQ oracle 一致。累计执行
5,070 个 Linear、13,080 个 segment 和 2,531,910 条命令。Linear 为 1,113,865,260 cycle；
逐小算子 Runtime 模板另为 308,943,594 cycle。后者包含每个小算子的独立启动和数据往返，
可用于数值回归，不能直接外推整图静态调度周期。摘要位于
`.work/logs/qwen25_full_prompt_cmodel_v7_20260910.summary.log`。

当前无 activation replay 的静态垂直切片已经执行至 layer 0 的 O projection 和第一次
residual，fail-closed 边界为 `layer_0_post_attention_layernorm`。position 0 实测 608 条
命令、228,303 CModel cycle；下一步依次接入 post-Norm、gate/up、SwiGLU、down、第二次
residual，再扩展至 24 层、final Norm、LM Head 和 Argmax。

按当前完整 Linear、timed DDR 和分组 Attention 数据，真实静态 SoC 的预计区间为：

| 场景 | 预计 cycle/token | 100 MHz 预计速度 |
| --- | ---: | ---: |
| position 0 | 47M–49M | 2.04–2.13 token/s |
| “你好”约 position 30 | 49M–52M | 1.92–2.04 token/s |
| 三轮平均 context 约 172 | 50M–55M | 1.82–2.00 token/s |
| position 343 | 52M–58M | 1.72–1.92 token/s |

该区间用于安排完整基准后的优化优先级，不作为实测结果。要让三轮平均重新达到 2.1 token/s，
至少需要把 QK/PV 按每个 KV head 的 7 个 query head 合并、让当前层计算覆盖下一 projection
的 weight/MQR1 预取，并压缩或驻留 33.76 MB MQR1 参数。仅靠删除 CPU 控制空档没有足够
裕量。

## 18 完整静态 position-0 逐层周期与零重叠根因

2026-09-11 为 `qwen25_static_full_token_cmodel_runner.c` 增加逐层 delta、DDR transaction、
DMA/计算 overlap 和 L1 bank stall 遥测，并对当前 v7 完整静态 position-0 图重新实测。24 个
Decoder layer 均完成，单层在 **1,757,885～1,783,095 cycle**，24 层累计
**42,251,426 cycle**；final Norm、LM Head 和流式 Argmax 为 **11,996,003 cycle**，总计
**54,247,429 cycle**。

| 指标 | 实测值 |
| --- | ---: |
| 完整静态命令 | 94,714 |
| 总周期 | 54,247,429 |
| DMA active | 45,455,864 |
| Matrix MAC active | 8,403,456 |
| DDR read bytes | 281,016,832 |
| DDR read transactions | 177,663 |
| DDR read 估算周期 | 39,746,342 |
| DMA/计算 overlap | **0** |
| L1 bank stall | 0 |

在 8 byte/cycle 的数据宽度下，281,016,832 byte 的纯载荷下限是 **35,127,104 cycle**；
当前 DDR transaction/首拍等开销又增加约 4,619,238 cycle。2.7 token/s 的上限为
37,037,037 cycle，即使把全部 Matrix/Complex 计算藏在 DMA 后面，现有 DDR 事务模型本身
仍超预算 2,709,305 cycle。因此需要同时完成两件事：恢复权重 DMA 与 Matrix/Complex 的
并行，并通过更长连续 burst、压缩/驻留 MQR1 参数等方式至少削减约 6.8% 的 DDR 估算周期。

零 overlap 的直接原因已经定位：`qwen25_awq_compositor.py` 生成的每个 Linear segment
本身带有双 weight/profile bank 依赖，可在分段 CModel 中把约 7.69M Matrix 周期藏进 DMA；
但 `qwen25_static_full_token.py::_namespace_layer_document()` 和 LM Head 合并逻辑删除了这些
`depends_on`，再把所有操作标记为 `ordered`，使完整静态图绝对串行。下一版不能简单恢复
全局自动事件，因为单 position 有 94,714 条命令而硬件事件 ID 只有 255 个；应采用可复用的
小事件池加 `EVENT_REARM`，或由 Program Sequencer 链接多个可清 event table 的子程序，
同时保持 CPU 只启动一次并通过一次中断收尾。完整证据为
`.work/logs/qwen25_static_full_position0_per_layer_profile_20260911.log`。

## 19 完整静态图事件流水实测

编译器已按 Decoder layer 和 LM Head segment 划分事件生命周期，保留 composition 的
`depends_on`，并在每个生命周期末尾用 `EVENT_REARM` 排空和复用硬件 event ID。当前
388-segment composition 生成 55,052 条命令；增加的是无张量搬运的事件回收控制命令，用来
换取层内 DMA、Matrix 和 Complex 并行。

| 指标 | 388-segment 串行基线 | 事件流水 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 52,977,375 | **51,317,372** | -1,660,003（-3.13%） |
| 100 MHz 诊断 token/s | 1.887598 | **1.948658** | +3.24% |
| DMA active | 44,318,846 | 44,318,846 | 不变 |
| Matrix MAC active | 8,274,432 | 8,274,432 | 不变 |
| DMA/计算 overlap | 0 | **1,684,227** | +1,684,227 |
| DDR read bytes | 281,016,832 | 281,016,832 | 不变 |
| DDR read transactions | 141,278 | 141,278 | 不变 |

流水版与基线的输出文件逐 byte 相同，SHA-256 均为
`c6dcd9118a19a5c35544f1cfa2bdcd09809249ff886f3cc902e7db22a3fe6de6`，诊断 token 均为
319。周期下降与新增 overlap 基本相等，证明收益来自恢复真实并行，而非删减计算或访存。
当前 overlap 只覆盖 Matrix active 的 20.35%，DDR 估算周期仍为 38,800,332，单靠事件恢复
无法达到 37,037,037-cycle 的 2.7 token/s CModel目标。下一步应扩大相邻 segment 的预取
距离，并降低 MQR1/profile 的 DDR 事务量。该 position-0 测试没有完整 ChatML prompt，不能
用于宣布中文对话 token 正确；文字语义仍由同步量化 CPU 与完整 prompt CModel 门禁验证。

## 20 MQR2 参数带宽压缩实测

Qwen2.5 的对称 W4A8 Linear 不需要 MQR1 重复保存的 64-byte header。MQR2 把输出 dtype 和
格式标志编入每个 lane 的原有 8-byte entry，将每个 16-lane 参数记录由 192 B 减为 128 B；
一般 affine 路径保留 MQR1。完整图数值结果与压缩前逐 byte 相同，输出 token 都是 `49653`，
输出镜像 SHA-256 都是
`ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`。

| 指标 | 事件流水 MQR1 | 事件流水 MQR2 | 变化 |
| --- | ---: | ---: | ---: |
| 参数文件 | 33,758,976 B | 22,542,848 B | -11,216,128 B（-33.22%） |
| 完整 repack 镜像 | 282,907,648 B | 272,051,712 B | -10,855,936 B（-3.84%） |
| 总周期 | 51,317,372 | **49,759,702** | -1,557,670（-3.04%） |
| 100 MHz 诊断 token/s | 1.948658 | **2.009658** | +3.13% |
| DMA active | 44,318,846 | 42,765,276 | -1,553,570（-3.51%） |
| DDR read bytes | 281,016,832 | 269,800,704 | -11,216,128（-3.99%） |
| DDR transactions | 141,278 | 135,449 | -5,829（-4.13%） |
| DDR 估算周期 | 38,800,332 | **37,246,762** | -1,553,570（-4.00%） |
| DMA/计算 overlap | 1,684,227 | 1,688,299 | +4,072 |

MQR2 已把 DDR 估算周期压到接近 2.7 token/s 的 37,037,037-cycle 边界，但端到端仍有
12,722,665 cycle 缺口。Matrix MAC active 仍为 8,274,432 cycle，而 overlap 只有
1,688,299 cycle；下一项应让相邻 segment/Linear 的权重预取覆盖剩余计算窗口。此处吞吐是
单 position 静态图诊断值。完整 CModel 对话仍须在正式采样下检查三轮中文原文、上下文承接、
复读和停止语义，不能用数值图吞吐替代语义质量结论。证据为
`.work/logs/qwen25_static_full_mqr2_position0_20260911.log`。

## 21 MQR3 与 CModel 2.7 token/s 剩余缺口

在首块预取、投影内部事件流水和 streaming command feeder 均启用的同一版本上，重新对照
MQR2 与 MQR3。MQR3 将对称 16-lane grouped requant profile 从 128 byte 压为 64 byte，
完整输出镜像保持逐 byte 一致。

| 指标 | MQR2 | MQR3 | 变化 |
| --- | ---: | ---: | ---: |
| 命令数 | 74,330 | 74,338 | +8 |
| 总周期 | 39,422,765 | **37,894,841** | -1,527,924（-3.876%） |
| 100 MHz 诊断 token/s | 2.536605 | **2.638882** | +4.032% |
| DMA active | 38,054,220 | 36,519,058 | -1,535,162 |
| Matrix MAC active | 8,274,432 | 8,274,432 | 不变 |
| Complex active | 353,747 | 353,747 | 不变 |
| DDR read bytes | 269,798,016 | 258,581,888 | -11,216,128 |
| DDR estimated cycles | 37,237,690 | 35,702,528 | -1,535,162 |
| DMA/compute overlap | 7,354,108 | 7,346,886 | -7,222 |

2.7 token/s 对应 37,037,037 cycle/token，当前仍超出 **857,804 cycle（2.316%）**。
DDR estimated 已低于该门槛，说明下一步需要再覆盖约 0.86M 的 Matrix/Complex 尾部或控制
空档。当前 telemetry 中 `matrix_overlap=0`、`matrix_complex_overlap=0`、
`matrix_operand_stall=0`，优先项是跨 Linear 的下一权重块预取和 LM Head 尾部流水。该数字
是 position-0 CModel 诊断吞吐；SoC 2.1 token/s 仍须用开启 DDR timing 的 RTL 仿真单独验收。

2026-09-12 在本机直接复跑归档的 MQR3 position-0 制品，重新得到同一输出
`49653`，新 `position0.cmodel_20260912.out.bin` 与归档 `position0.out.bin` 的 SHA-256
都为 `ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`。因此上表不是
仅由旧日志推得；37,894,841-cycle 数字在现有 CModel library 和 runner 下仍可复现。默认
`make qwen25-cmodel-static-position0` 的工作目录已清理，重建会重新导出模型；性能复核应先
直接使用下列固定制品，避免把重新导出时间或新的量化候选混入测量：

```sh
cd /media/proj_tmp/Transformer_NPU
ART=.work/qwen2_5_0_5b_int4/qwen25_static_full_position0_mqr3_candidate2
RUN=.work/qwen2_5_0_5b_int4/qwen25_static_full_token_cmodel_runner
KV=$(python3 -c "import json; print(json.load(open('$ART/manifest.json'))['kv_ring_file_offset'])")
"$RUN" \
  "$ART/full-token.structure.cmd128.bin" \
  "$ART/full-token.embedding.i8.bin" \
  "$ART/weight-window-repack/shared_weight_constants.bin" \
  "$ART/full-token.parameters-kv.bin" \
  "$ART/full-token.layer-checkpoints.u32.bin" \
  "$KV" 151644 "$ART/position0.cmodel_20260912.out.bin"
```

归档的 prefetch candidate 在同一 runner 下数值输出正确，但为 39,422,765 cycle，已经
回退；third-buffer candidate 在 command 33 的 task query 出现 busy/failure，不能作为性能
候选。日志分别为 `.work/logs/qwen25_prefetch_candidate_20260911_cmodel_20260912.log` 和
`.work/logs/qwen25_third_buffer_candidate_20260911_cmodel_20260912.log`。MQR3 本轮输出在
`.work/qwen2_5_0_5b_int4/qwen25_static_full_position0_mqr3_candidate2/position0.cmodel_20260912.out.bin`。

## 22. 1 MiB L1 约束下的全层首块预取复核

本节起，Qwen2.5 static position-0 CModel 不再把 1536 KiB 的旧 runner 分配视为
有效配置。性能 runner 固定传入 `l1_bytes=1048576`；导出 manifest 同时写入
`l1_bytes=1048576` 与本图的 `max_l1_descriptor_base=983520 (0xF0300)`。CModel
对每个 descriptor 的实际 span 做边界检查，因此该组合也验证了所有实际读写不越过
1 MiB，而不只是检查 base address。

这项收缩不改变 position-0 图的数值或周期：此图只会访问首个 512-byte KV history
record。此前为 1129 个记录预留的 `0xF0000..0x17d1ff` L1 区间已不能默认使用；动态
decode 生成器现在会按 1 MiB 检查其实际 resident KV history，长期 KV 必须留在 DDR
并按 token/block 流式 gather。故本节不能用于宣称 1129-token L1-resident KV 的支持。

同时修复了 static-full 合图预取 pass 错将每层 projection 写死为 `l0_*` 的问题。它现在
按 `l{layer}_*` 选择 Q/O/gate/down 的首个 DMA panel，并把下一层 Q 的首 panel 放入上一层
FFN Complex 尾部；为避免移动 producer 后 event ID 重叠，decoder 的 event pool 在跨层
重排后统一划分。生成的候选仍是同一 W4A8/MQR3 数值合同，权重、参数和 embedding image
不变。

| 指标 | MQR3 历史 1536 KiB 基线 | 全层预取、1 MiB L1 |
| --- | ---: | ---: |
| 命令数 | 74,338 | 75,902 |
| 总周期 | 37,894,841 | **37,802,703** |
| 100 MHz 诊断 token/s | 2.638882 | **2.645313** |
| DMA active | 36,519,058 | 36,519,058 |
| DMA/compute overlap | 7,346,886 | **7,442,152** |
| DDR read bytes / transactions | 258,581,888 / 129,992 | 相同 |
| 输出 token | 49,653 | 49,653 |

相对历史基线减少 **92,138 cycle（0.243%）**，但距 2.7 token/s 的
37,037,037-cycle 门槛仍有 **765,666 cycle（2.067%）**。输出镜像 SHA-256 为
`ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`，与 MQR3
baseline 完全相同。候选工件、manifest 与运行日志位于
`.work/cmodel_27tps/mqr3_all_layer_cross_q_prefetch_1m/` 和
`.work/cmodel_27tps/mqr3_all_layer_cross_q_prefetch.run_1m.log`。

可复现命令如下；`ART` 目录中的 manifest 必须显示 `l1_bytes: 1048576`：

```sh
cd /media/proj_tmp/Transformer_NPU_cmodel_27tps
make -C cmodel build/libnpu_cmodel.a
cc -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic -Icmodel/include \
  compiler/tests/qwen25_static_full_token_cmodel_runner.c \
  cmodel/build/libnpu_cmodel.a -lm \
  -o .work/cmodel_27tps/qwen25_static_full_token_cmodel_runner_1m
ART=.work/cmodel_27tps/mqr3_all_layer_cross_q_prefetch_1m
.work/cmodel_27tps/qwen25_static_full_token_cmodel_runner_1m \
  "$ART/full-token.structure.cmd128.bin" \
  "$ART/full-token.embedding.i8.bin" \
  "$ART/weight-window-repack/shared_weight_constants.bin" \
  "$ART/full-token.parameters-kv.bin" \
  "$ART/full-token.layer-checkpoints.u32.bin" \
  120192 151644 "$ART/position0_1m.out.bin"
```

该候选的下一步不应通过放宽 L1 或改变量化数据来追周期；优先应在同一 1 MiB bank layout
中验证 LM-head segment 的跨 segment 首 panel 预取，或减少 MQR3/weight 的 DDR transaction
数，并在每次修改后保留上面的 full-token golden 检查。

## 23. 双 AR DDR→L1 流式搬运（1 MiB L1，position-0）

DDR→L1 快路径此前每个 AXI burst 都完成、更新 DMA cursor 后才允许下一笔 AR；即使 DMA
descriptor 的 `max_outstanding=16`，实现仍等效为单 outstanding。现将硬件合同收敛为**一笔
following-burst look-ahead**：连续合法 DDR→L1 copy 在第一笔 R 流入两项 FIFO/L1 写通路时提交
下一笔 AR。MIF 以同一个 AXI ID `0` 发出两个 AR，并分别保持当前与下一 burst 的 beat/`RLAST`
边界；arbiter 只允许正在拥有读响应的 DMA client 再提交一笔读，program client 与写请求仍保持
独占。因此响应顺序和软件可见 DMA 完成语义不变。

`npu_dma_system_to_l1_stream` 将两笔返回作为一个最多 512-beat 的连续 L1 写流，并把实际完成
beat 数回传 datapath 一次更新 cursor。预取只在未跨 4 KiB 页、region 和 row 边界的下一笔存在时
启用；非连续、DDR 写、地址错误与所有其他 DMA opcode 仍走原通路。CModel 的 streaming-read
时间模型同步为同一规则：`max_outstanding>=2` 且 MIF 容量至少为 2 时，每两个 burst 支付一次
AR+first-R 启动等待；不是删除 DDR 延时常数。

远端 `ua437-tcp-relay:/tmp/transformer_npu_cmodel_27tps` 使用 `-O3` 重建 CModel 后，以第 22 节
同一 1 MiB artifact 测得：

| 指标 | 跨层 Q 预取基线 | 双 AR 流 |
| --- | ---: | ---: |
| 总周期 | 37,802,703 | **36,144,657** |
| 100 MHz token/s | 2.645313 | **2.766661** |
| DMA active | 36,519,058 | **34,854,018** |
| 估算 DDR read cycles | 35,702,528 | **34,037,488** |
| 输出 token | 49,653 | 49,653 |

结果低于 2.7 token/s 门槛 `37,037,037` cycles **892,380 cycles**，相对 1 MiB 基线减少
**1,658,046 cycles（4.386%）**。输出 SHA-256 仍为
`ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`，和基线完全一致。远端
运行日志和输出位于
`/tmp/transformer_npu_cmodel_27tps/.work/mqr3_all_layer_cross_q_prefetch_1m/position0_remote_1m_2ar.{log,out.bin}`。

RTL 回归已在远端通过 `make -C rtl/engines dma-engine`（8 KiB DDR→L1 数据逐字节核验；16-beat
4007 cycles、256-beat/预取 3167 cycles）以及 `make -C rtl memory-test`（MIF 基础 burst、响应
backpressure、地址/写事务与 arbiter ownership）。该 memory smoke 仍是单 AXI target read-stream
模型；后续应补充会在第一 burst 返回期间接受第二 AR 的 AXI target 回归，并在 SoC DDR 模型中测量
真实的 AR-overlap，而不能把本 CModel 数字直接视为 SoC 性能结论。

## 24. Complex packed Q31 后处理后的可执行 token 基线

此前 CModel 曾按 `cme_lanes` 估算 QADD、QMUL 和 REQUANT，而 RTL 仍逐元素执行；随后把
计时修正为真实标量控制器后，完整 token 为 **45,723,275 cycles / 2.18707 token/s**。
这才是评估后处理硬件优化的有效基线，不能再把旧的约 37.9M 乐观模型当作优化前实测。

新增 packed Q31 流水后，使用固定可执行制品
`.work/qwen2_5_0_5b_int4/qwen25_static_full_position0_mqr3_candidate2` 得到：

| 指标 | 标量 RTL 对齐计时 | packed Q31 流水 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 45,723,275 | **37,960,003** | **-7,763,272（-16.98%）** |
| 100 MHz token/s | 2.18707 | **2.63435** | **+20.45%** |
| Core active | — | 37,960,003 | — |
| DMA active | — | 33,599,206 | — |
| Matrix MAC active | — | 16,065,920 | — |
| DDR read bytes | — | 258,581,888 | — |
| DDR estimated cycles | — | 32,782,676 | — |
| DMA/compute overlap | — | 14,073,834 | — |

结果 token 为 `49653`，输出镜像 SHA-256 为
`ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`，与历史 golden
完全相同。当前距 2.7 token/s 门槛仍差 **922,966 cycles（相对当前 2.43%）**；下一步必须
继续从 DDR transaction 间隙、跨层首 panel 预取及 MQR group 控制尾部回收周期。

MQR4 wave2 结构制品含 2,312 个可进入新流水的量化操作，理论可少 4,152,664 cycles；但它
在 command 66,417 以状态 2 失败，尚不是完整 token 可执行制品。因此该数字只用于确定优化
上限，不纳入已达成性能，也不用于声称 CModel 已超过 2.7 token/s。

## 25. 全层预取、双 AR 与真实 Complex 计时的合并基线

第 23 节的 36,144,657-cycle 结果产生时，CModel 仍把整数 Complex 后处理按不存在的多 lane
吞吐计时。把双 AR、1 MiB L1 和全层跨 Q 预取制品放到第 24 节已经校准的单路 packed Q31
模型上重新运行后，真实合并基线为：

| 指标 | 合并基线 |
| --- | ---: |
| 总周期 | **37,694,399** |
| 100 MHz token/s | **2.652914** |
| DMA active | 33,599,206 |
| DDR read bytes / transaction | 258,581,888 / 129,992 |
| DDR estimated cycles | 32,782,676 |
| Matrix MAC active | 16,065,920 |
| Complex active | 2,274,221 |
| DMA/compute overlap | 14,342,566 |
| Matrix/Complex overlap | **0** |

该数值替代第 23 节的乐观性能结论；第 23 节仍可用于证明双 AR 相对同一旧模型的局部收益，
不能作为当前完整 token 的最终速度。输出 token 为 49,653，输出镜像 SHA-256 与 golden
完全一致。

通过 runner 的可选 opcode 账本，主要工作量进一步分解如下。各 engine 内的 estimated cycles
可以相加，跨 engine 会因并行执行而重叠，因此本表用于定位瓶颈，不能直接相加为 token 墙钟。

| Engine / opcode | 数量 | 工作周期 | 占对应 engine 工作量 |
| --- | ---: | ---: | ---: |
| DMA COPY1D | 4,325 | 32,800,259 | 97.62% DMA |
| Matrix DIRECT_GEMM | 30,184 | 16,035,736 | 100% Matrix |
| Complex REQUANT | 3,104 | 1,435,208 | 63.11% Complex |
| Complex QADD | 192 | 348,288 | 15.31% Complex |
| Complex QMUL | 456 | 301,872 | 13.27% Complex |
| Complex NORM/ACT/ROPE/SOFTMAX | 1,568 | 142,928 | 6.28% Complex |
| Complex ARGMAX | 603 | 41,002 | 1.80% Complex |

## 26. 双路 Q31 缩放后的 CModel 结果

为减少已经确认的整数后处理瓶颈，packed Q31 通路从单请求扩展为每周期处理两个相邻元素。
RTL 实测和 CModel 公式同步后，同一制品结果为：

| 指标 | 单路 Q31 | 双路 Q31 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 37,694,399 | **37,432,191** | **-262,208（-0.696%）** |
| 100 MHz token/s | 2.652914 | **2.671497** | **+0.700%** |
| Complex active | 2,274,221 | **1,979,949** | **-294,272（-12.94%）** |
| DMA active / 墙钟 | 89.14% | **89.76%** | +0.62 percentage point |
| DDR payload / 墙钟 | 85.74% | **86.35%** | +0.61 percentage point |
| DMA/compute overlap | 14,342,566 | 14,310,502 | -32,064 |

输出 token 和全部 layer checkpoint 保持不变，输出 SHA-256 仍为
`ad96433c7fc22b2b41436617a2185a32e7a7ae6c2474bebb371cb25cb8a139af`。当前距离
37,037,037-cycle 门槛还差 **395,154 cycles**。剩余缺口已小于 Complex 总工作量，但当前
`matrix_complex_overlap=0`，说明更合适的优化是让独立投影的 Matrix 与上一投影的 Complex
后处理并行，并保持 DMA 预取；继续扩大 Q31 lane 数只会增加面积且不能解决依赖图的木桶短板。

画像日志为 `.work/quant_stream_profile/mqr3_prefetch_profiled_position0.log`，双路结果日志为
`.work/quant_stream_profile/mqr3_prefetch_dualq31_position0.log`。这两个工件用于单 token 数值与
性能定位，不是开放长对话精度验收结果。

## 27. MQR4 Q/K 原位重量化的 2.7 token/s 闭环

任务级时间线将完整 24 层 MQR4 token 中 120 条 Q/K 原位 INT16→INT16 `REQUANTIZE` 定位为
可复用既有 packed Q31 流水的关键空洞。严格同址同长度路由启用后，72 条 256-element 任务从
4,041 降至 790 cycle，48 条 128-element 任务从 2,121 降至 406 cycle，合计减少 316,392
cycle。修改前后的完整 token 指标为：

| 指标 | 修改前 | 修改后 |
| --- | ---: | ---: |
| 总周期 | 37,044,999 | **36,728,607** |
| 100 MHz token/s | 2.699420 | **2.722673** |
| DMA active | 34,096,894 | 34,096,894 |
| Matrix MAC active | 17,942,216 | 17,942,216 |
| Complex active | 1,586,061 | **1,269,669** |
| DDR read bytes / transactions | 259,843,904 / 136,991 | 相同 |
| DDR estimated cycles | 33,195,644 | 33,195,644 |
| DMA/compute overlap | 16,600,783 | 16,600,783 |
| Matrix/Complex overlap | 101,070 | 101,070 |

修改后低于 2.7 token/s 的 37,037,037-cycle 上限 **308,430 cycle**。输出 token 仍为
`99771`，输出镜像 SHA-256 在修改前后均为
`09619e6833a13ac2b4ed0a624eb8d2105c418e904fe9551bf83dd7c60b6a2b98`。因此当前 CModel
已经完成一个完整 token 的数值与 2.7 token/s 性能闭环；但 v20 的开放长对话语义已判负，
尚未满足“最新高精度量化策略下完整对话”的最终验收范围。严格的 DDR payload 利用率为
88.43%，距离 90% 仍需回收约 639,176 cycle。

## 2026-09-14：1.95 token/s SoC 第一目标与多 position 测试镜像

本轮把 SoC 第一阶段目标调整为 **1.95 token/s**。在 100 MHz 下，按模拟器完整 token 区间
计时，允许的上限为

$$
T_{1.95}=\frac{100\,000\,000}{1.95}=51\,282\,051\ \text{cycles/token}.
$$

已有 v26 DDR timing 数值闭环的完整区间为 `51,396,817` cycles，等效
`1.945646 token/s`，距离新目标还差 `114,766` cycles（`0.2233%`）。程序自身的
`program_cycles=51,333,024`，但验收采用包含 SoC 启动、IRQ 和 UART 计时边界的完整区间，
避免把软件/输出开销隐去。该结果保持输出 token `21467` 与 CModel golden 一致，PE 利用率
`98.8122%`；瓶颈集中在 DDR/MIF 请求空洞：MIF busy `35,454,309` cycles，
`mif_inter_request_idle=15,779,562`，DMA active `44,331,649`。下一步需要从 DMA
lookahead、请求合并和读写全双工重叠回收约 `0.22%`，不应削减 PE 并行度。

为验证交互前端、位置表和 KV ring，已使用 `soc/tools/make_qwen25_test_multiposition.py`
将一位置 Q25FUL1 数值包扩展为 1,024 条位置记录。远端产物为
`.work/qwen2_5_0_5b_int4/qwen25_static_numeric_test_multiposition_1024.bin`，大小
`435,885,632` bytes，SHA-256
`8439f05e0313d718c4770600241f937d8e67cbd0bf6dcaa598152166432c8d11`；manifest 同名加
`.json`。工具同步移动 section offset、修补 600 个外置 MQR4 绝对指针，并为每条记录设置
`position`、`valid_tokens` 和环形 `kv_slot`。该镜像**只用于 SoC 调度/KV/UART 边界测试**：
所有位置复用 position-0 command image，不能用于质量、长对话语义或发布验收。

### 10.33  SoC 1.95 token/s 基线重建与多 position 后台测试

为避免把未通过 A/B 的第二级预取实验混入性能基线，已恢复
`npu_dma_*`、`npu_axi_mif_master.sv` 和 `npu_mif_arbiter.sv` 到已验证的单级
lookahead 提交 `21daaa0`。在同一 v43 一位置包上进行 2 M-cycle 局部对照时，旧基线的
`mif_active=1,240,125`、`mif_inter_request_idle=723,750`；第二级预取版本为
`1,231,405` 和 `732,469`。后者虽然将 `dma_l1_stalls` 从 `21,618` 降到 `18,899`，
却使 MIF 有效周期减少 `8,720`，因此判定为负优化并不进入主线。

按恢复后的 RTL 在远端重新构建了带 DDR timing 和 MIF telemetry 的交互仿真器：
`.work/soc_qwen25_interactive_obj_baseline_20260914/Vtb_npu_rv64_soc_chat`。编译使用
Verilator `-O3`、`-j 32`、`--threads 2`，C++ 使用 `-O3 -march=native -mtune=native`
及 LTO；构建墙钟约 28 s。完整 v26 SoC 数值基线仍为 `51,396,817 cycles/token`，即
`1.945646 token/s`，距 `1.95 token/s` 门槛只差 `114,766 cycles`（`0.2233%`）。

已在远端启动 4-position、DDR timing、KV ring 和 UART 交互链路测试：

```sh
cd /media/proj_tmp/Transformer_NPU
printf 'T 1 4 151644 151644 151644 151644\nX\n' | \
  NPU_SOC_QWEN25_INTERACTIVE_PACKAGE=.work/qwen2_5_0_5b_int4/qwen25_static_numeric_test_multiposition_1024.bin \
  NPU_SOC_MAX_CYCLES=400000000 NPU_SOC_PROGRESS_CYCLES=10000000 \
  .work/soc_qwen25_interactive_obj_baseline_20260914/Vtb_npu_rv64_soc_chat \
  > .work/logs/qwen25_soc_multiposition_4token_baseline_20260914.log 2>&1
```

后台日志为 `.work/logs/qwen25_soc_multiposition_4token_baseline_20260914.log`，远端
作业 PID 为 `2675351`（仿真子进程 `2675353`）。日志已经通过 READY、TURN_BEGIN 和
第一个 INPUT_READY，说明多 position 交互协议和 DDR 模型已启动；每个位置执行一份完整
图，预计耗时较长。该镜像仍是重复 position-0 command 的**机械边界测试**，只能用于观察
KV 位置递增、DMA/Matrix/Complex 计数和 UART 握手，不能作为生成质量或长对话语义结论。

同时启动三轮 KV 保留测试（每轮 1 个输入 token、1 个生成 token），日志为
`.work/logs/qwen25_soc_three_turn_kv_baseline_sync_20260914.log`，远端作业 PID 为
`2678252`（仿真子进程 `2678254`）：

```sh
cd /media/proj_tmp/Transformer_NPU
printf 'T 1 1 151644\nT 1 1 151644\nT 1 1 151644\nX\n' | \
  NPU_SOC_QWEN25_INTERACTIVE_PACKAGE=.work/qwen2_5_0_5b_int4/qwen25_static_numeric_test_multiposition_1024.bin \
  NPU_SOC_MAX_CYCLES=500000000 NPU_SOC_PROGRESS_CYCLES=10000000 \
  .work/soc_qwen25_interactive_obj_baseline_sync_20260914/Vtb_npu_rv64_soc_chat \
  > .work/logs/qwen25_soc_three_turn_kv_baseline_sync_20260914.log 2>&1
```

本轮又对 `DMA_WINDOW_WHILE_CLIENT1_WAITS=3` 做了独立 2 M-cycle 筛选。相对同一基线，
窗口 3 的 `mif_active=1,233,052`、`mif_inter_request_idle=730,488`、
`dma_active=1,641,830`，均劣于窗口 2 的 `1,240,125`、`723,750`、`1,644,943`；
因此窗口 3 与此前窗口 4 一样不保留，远端源文件已恢复到窗口 2，并重新校验和本机一致。

截至 21:54，4-position 作业已输出 `sim_cycles=10,000,000` 的进度记录：
`dma_done=3315`、`matrix_done=8778`、`complex_done=1621`，PE 槽位为
`2,150,400/2,231,040`（约 `96.39%`），MIF active 为 `5,694,170`，作业仍在继续。
该进度记录确认恢复后的 DDR timing 交互器能够持续推进；它尚未完成一个完整 token，不能
从中推导最终 token/s。

远端 DDR timing 测试命令为：

```sh
cd /media/proj_tmp/Transformer_NPU
printf 'T 1 1 151644\nX\n' | \\
  NPU_SOC_QWEN25_INTERACTIVE_PACKAGE=.work/qwen2_5_0_5b_int4/qwen25_static_numeric_test_multiposition_1024.bin \\
  NPU_SOC_MAX_CYCLES=90000000 NPU_SOC_PROGRESS_CYCLES=10000000 \\
  .work/soc_qwen25_interactive_obj_current/Vtb_npu_rv64_soc_chat \\
  > .work/logs/qwen25_soc_test_multiposition_1024_current.log 2>&1
```

日志路径固定为 `.work/logs/qwen25_soc_test_multiposition_1024_current.log`。当前 RTL 已通过
启动、READY、TURN_BEGIN 和 INPUT_READY；首 token 计算会持续较长时间。若把首行改为
`T 1 N <N 个 token id>`，可以验证多 position KV 环，但每个位置都会执行完整图，周期近似
按 token 数线性增长。DMA lookahead 的短窗口对比日志为
`.work/logs/qwen25_soc_dma_compare_old_5m.log` 和
`.work/logs/qwen25_soc_dma_compare_new_5m.log`，只采纳同时满足 token/command 计数和无错误
状态的结果。

### 2026-09-15：32K DDR SoC 回归的实时遥测

针对 32K 上下文 Q25FUL2 包，使用修复 PLIC 等待逻辑后的独立仿真程序运行首 token 回归。
在 `10,000,000` 个 SoC 周期（主机耗时 `505.983 s`）处，DMA/Matrix/Complex active 周期
分别为 `7,343,871`、`2,853,868`、`2,378,509`；MIF active 为 `2,419,117`，
`mif_inter_request_idle=7,531,650`，AXI 读请求/数据 beat 为 `11,704/2,236,510`。
Matrix 的可用 PE 槽位与实际槽位在该窗口均为 `1,236,736`，说明计算阶段本身没有 PE 空洞；
主要短板是 DMA 请求之间的空闲和 Complex/DDR 等待。该窗口尚未完成首 token，不能作为
1.9 token/s 验收结果。

### 2026-09-16：完整 DDR 单 token 的阶段平衡审计

对 `.work/logs/qwen25_soc_v41_weight_ring3_ddr_position0_20260914.log` 的
`SOC_QWEN25_FULL_PASS` 终点计数进行复核。该 position-0 完整图执行了
`51,874,655` 个 SoC 周期；按 100 MHz 换算为 `0.51874655 s/token`，理论等效为
`1.9277 token/s`。这只证明单 token 的周期边界接近 1.9 token/s，不能替代 3 轮、
1024 token、32K 上下文的端到端验收。

| 指标 | 计数 | 占比或含义 |
| --- | ---: | --- |
| MIF active | 35,523,420 cycles | 有效读窗口占总周期 68.48% |
| MIF inter-request idle | 16,179,309 cycles | 相对 active+idle 约 31.29%，首要短板 |
| DDR payload | 265,535,632 bytes | 全 token 64-bit 总线利用率约 63.98% |
| active-window payload | — | 读窗口内利用率约 93.44% |
| DMA active | 44,429,541 cycles | 与 Matrix/Complex 有较高重叠 |
| Matrix active | 38,858,176 cycles | `matrix_l1_stalls=0` |
| PE slots | 26,834,944 / 27,157,504 | PE 利用率 98.81% |
| DMA/Matrix overlap | 34,278,172 cycles | 占总周期 66.08% |

MQR4 的 `accum_epilogue`、profile、final 和 direct-wait 分别约占总周期
14.43%、9.40%、7.07% 和 4.80%。因此当前没有证据表明计算单元数量不足；应优先合并
连续 DMA 请求、扩大安全预取距离并把 MQR4 收尾阶段做成连续流水，以消除 MIF 请求空洞。
该判断与 Matrix 流回归中的 beat 缓存旁路相互独立：后者将局部窗口降至 963,764 周期，
并已通过严格门限。

### 2026-09-16：32K 可复用图的语义流量复核

对 `.work/qwen25_reusable_32k_current_20260915/full-token.structure.npuasm.json` 重新按
源 tensor 的语义角色统计后，发现旧版分析器把 reusable 图中所有 `base_select=kv` 的参数
记录和真正的 KV ring 合并显示。修正后的单 token 外存读流为：KV ring **402,653,184 B**
（24 层 × 32,768 token × 512 B/token），权重 **246,980,608 B**，其余参数/状态
约 **16,946,176 B**，合计 **666,579,968 B**。
KV ring 的区间并集与传输量完全相同，说明该 32K 图没有重复读取 KV；窗口拆分只是地址
映射限制，不是额外流量。

`soc/tools/analyze_qwen25_ddr_traffic.py` 现在同时输出 `bytes_by_selector` 和
`bytes_by_role`，并提供 `kv_ring_bytes`、`kv_ring_unique_interval_bytes` 与
`kv_ring_reread_bytes`，避免把参数流量误判为 KV 重读。当前审计结果为：
`kv_ring_reread_bytes=0`。在 64 bit、100 MHz、理论 800 MB/s 的总线下，666,579,968 B
的读流仅带来约 **1.20 token/s** 的带宽上限；即使只按 90% 有效带宽计算，仍约为
**1.08 token/s**。因此 32K 下达到 1.9 token/s 的必要条件是把 KV 从 INT16 压缩到
约 INT8（或提升 DDR 有效带宽），同时给每个 KV block 携带可硬件解码的 scale；继续
优化请求合并只能改善空闲气泡，不能突破这个字节数上限。

按同一权重/参数流量估算，不同实际历史长度的带宽上限如下（尚未替代 SoC 实测）：

| 实际历史 token | 估算 DDR 读流/token | 100 MHz 理论上限 | 90% 有效带宽上限 |
| ---: | ---: | ---: | ---: |
| 1,024 | 276,509,696 B | 2.893 token/s | 2.604 token/s |
| 4,096 | 314,258,432 B | 2.546 token/s | 2.291 token/s |
| 32,768 | 666,579,968 B | 1.200 token/s | 1.080 token/s |

这一区分了“最大上下文配置为 32K”和“实际每个 token 已经读取 32K 历史”。因此
3 轮累计 1,024 token 的目标仍有机会通过 DMA/计算重叠达到 1.9 token/s；若验收要求
在历史已经填满 32K 后仍保持 1.9 token/s，则必须先落地 INT8 KV 或增加 DDR 有效吞吐。

### 2026-10-02：当前编译器图的 32K CModel 门禁与周期对照

从当前工作树重新导出 Q25FUL2 32K 图（容量 32,768，单一可复用位置程序；408 个上下文补丁、
24 个上下文循环、672 个 online Softmax/PV 命令），并以同一个 30-token ChatML“你好”序列执行
8-token CModel decode。生成序列 `108386, 0, 104139, 26232, 99663, 26939, 87026, 11319` 与
门禁期望逐 token 相同；晋级记录中的最后 position 为 37,943,906 cycles，即按 100 MHz 折算
2.6355 token/s。当前 Q25FUL2 SHA-256：
`8f7537cc00751fda55d3dc80c70edc9022826a05fb6ca2847f0476c0ba0a5442`。

与 2026-09-29 v31 CModel 日志中同一 ChatML 末 position 的 38,416,766 cycles、79,103 commands
对照，当前图为 37,943,906 cycles、75,983 commands：周期减少 472,860（约 1.23%），命令减少
3,120（约 3.94%）。这证明当前两批次预取图在 CModel 的固定序列数值门禁下保持结果并减少少量
调度周期，但结果仍只是 CModel 的一次 8-token 检查；它不是 DDR SoC token/s，也不证明官方
release sampling 或三轮长对话语义通过。

当前 SoC Verilator 已使用独立对象目录 `.work/soc_qwen25_latest_obj` 以 `-O3`、2 个运行时线程
构建成功。结构预检显示新包尚未置 `release_sampling_executable`，故完整 release 32K 门禁仍为
未通过。为取得非 release 的集成诊断，另以这个数值已验证的包启动了真实 32K UART 三轮会话，
每轮上限 341 token；进程与结果仍在运行中，不能把它记作 release 验收。

复现日志在远端：当前 CModel 数值序列为
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k/dialogue-validation.log`，晋级报告在
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k/q25ful2-multitoken-proof.json`；SoC UART
文本、逐周期遥测和 stderr 分别写入 `.work/logs/qwen25_soc_latest_compiler_3turn_1023_20261002.stdout`、
`.work/logs/qwen25_soc_latest_compiler_3turn_1023_20261002.sim.log`、
`.work/logs/qwen25_soc_latest_compiler_3turn_1023_20261002.stderr`。
