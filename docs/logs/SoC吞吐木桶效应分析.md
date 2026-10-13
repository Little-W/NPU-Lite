# SoC 吞吐木桶效应分析

日期：2026-09-16

## 测量基线

数据来自带 DDR timing 的 Qwen2.5 Q25FUL2 position-0 完整 token 日志
`.work/logs/qwen25_soc_v41_weight_ring3_ddr_position0_20260914.log`。时钟按 100 MHz
换算，token 边界为 `SOC_QWEN25_FULL_PHASE_COUNTERS` 的完整 decode 区间。

| 项目 | 周期/数值 | 占完整 token |
| --- | ---: | ---: |
| 总周期 | 51,874,655 | 100% |
| MIF active | 35,523,420 | 68.48% |
| MIF inter-request idle | 16,179,309 | 31.19% |
| DMA active | 44,429,541 | 85.65% |
| Matrix active | 38,858,176 | 74.91% |
| Complex active | 5,010,058 | 9.66% |
| DMA/Matrix overlap | 34,278,172 | 66.08% |
| Matrix PE slots | 26,834,944 / 27,157,504 | 98.8122% |
| DDR read payload | 265,535,632 B | — |
| 计算结果 | 1.9277 token/s | — |

DDR payload 的有效速率约 511.9 MB/s；MIF active 窗口内的读数据占比约 93.44%。因此
“计算单元不足”不是当前短板：PE 利用率已经高于 95%，增加 PE 只会增加等待 DDR 的时间。
Complex 也不是主短板，当前主要空档来自 DMA 请求受程序取指依赖、突发边界和 Matrix
阶段尾部共同造成的 inter-request idle。

## 已落地的调度改动

提交 `3b0b2c5` 为数据侧 MIF arbiter 增加参数
`DMA_WINDOW_WHILE_CLIENT1_WAITS`，默认仍为 2；SoC 数据 DMA 实例设为 4，描述符实例不变。
它允许 AXI master 的读环在程序取指有请求时保留四个 DMA 读突发，保持响应顺序和地址
契约不变。RTL 的 `matrix-stream-test` 与 `system-test` 均通过。

同一包的 SoC 单 token 对比：

| 指标 | 窗口 2 | 窗口 4 | 变化 |
| --- | ---: | ---: | ---: |
| NPU program cycles | 152,474 | 141,906 | -6.93% |
| SoC wall cycles | 182,604 | 172,335 | -5.62% |
| DDR read bytes | 695,240 | 695,240 | 不变 |
| Matrix PE slots | 37,632 / 37,632 | 37,632 / 37,632 | 不变 |

这项改动改善了争用等待，但并未改变 DDR 流量；完整 position-0 长 token 仍需要重新跑
才能确认收益能否保持。

## 仍存在的硬约束

32K 历史下当前 INT16 KV 方案的单 token 流量约为 666.6 MB（KV 402.7 MB、权重约
247.0 MB、其他读写约 16.9 MB）。100 MHz、64 bit 总线的理论上限为 800 MB/s，按 90%
有效带宽只有约 720 MB/s，对应上限约 1.08 token/s。因此仅靠调度不能同时满足 32K、DDR
timing 和 1.9 token/s；必须采用 INT8 KV、KV 分页/压缩复用，或提高实际 DDR 吞吐。

短期验证顺序：

1. 用 window=4 重跑 position 0 与 1K/4K history，确认程序取指没有 starvation。
2. 统计每个 DMA gap 是否有可合法提前的生产者；只对无地址冲突且不跨 event lifetime 的
   依赖前移，不扩大 Matrix/Complex 数据契约。
3. 将 32K KV 改为 INT8 或分块压缩后重新计算带宽预算，再决定是否需要继续增加 DMA
   outstanding 数量。

当前不能宣称 32K 三轮语义和 1.9 token/s 已验收；Q25FUL2 结构包的单 token 输出仍是
结构验证值，语义正确性需使用已通过精度门禁的完整包复测。

## 2026-10-02 实时 SoC 遥测快照（未完成 token）

远端 `qwen25_soc_gather_fixed_l1_20261002.stdout` 对一个真实两 token 输入运行了带 DDR timing
的交互 SoC；复查时进程 PID 1434138 仍以约 199% CPU 运行。当前日志最新检查点为 90,000,000
模拟周期、4,967.25 host 秒，尚未产生 `SOC_QWEN25_CHAT_TOKEN`，且 `program_error_status=0`、
`program_outstanding=8`。这是进行中的快照，不是完整 token 性能结果；仿真每 10M 周期才打印一次，
不能因为日志短时间未变化就认定卡死。

| 指标 | 90M-cycle 快照 | 含义 |
| --- | ---: | --- |
| SoC DDR read beats | 46,693,888（约 373.55 MB） | 按 64-bit/beat，读端约占单向峰值 51.9% |
| SoC DDR write beats | 2,432 | 当前阶段写流量很少 |
| SoC DDR read/write overlap | 0 cycles | 快照中没有观测到全双工重叠 |
| MIF active / inter-request idle | 49,553,876 / 40,286,857 cycles | 空闲约占总周期 44.8%，请求供给存在明显间隙 |
| DMA active / Matrix active / Complex active | 65,347,067 / 56,145,892 / 18,551,147 cycles | 子引擎活动计数可重叠，不能相加作总占用 |
| DMA/Matrix overlap | 46,489,804 cycles（51.7%） | 两者已有大量并行，但并非覆盖整段运行 |
| Matrix/Complex overlap | 1,368,603 cycles（1.52%） | 当前指令流中跨引擎重叠很少 |
| Matrix PE active slots | 36,514,560 / 36,514,560 | 被统计的计算窗口内 PE 槽位为满；窗口本身仅 9,128,640 cycles（总周期 10.1%） |
| MQR4 accum / profile / final / direct-wait | 40,558,098 / 7,546,589 / 5,682,056 / 3,857,308 cycles | MQR4 累加与相关阶段是明显长阶段，需按完成 token 的完整差分再分解 |

此快照暂不支持“PE 数量不足导致 DDR 带宽吃满”的判断：PE 在有效计算窗口满载，但窗口覆盖率低；读口约 52% 峰值且 MIF 接近 45% 无请求，优先要查指令/descriptor供给、MIF 请求间隙和长 MQR4 阶段能否被预取/其他引擎工作覆盖。读写重叠为零只能说明这段运行未呈现全双工流量，不能单独证明 DMA RTL 不支持并发读写。达到完整 token 后要用同一会话的起止计数差做正式分解，再决定是编译器任务粒度、硬件队列供给还是计算阶段本身成为主瓶颈。

复查确认仿真推进到 100,000,000 周期（host 累积 5,520.7 s），仍没有 UART token 输出，进程仍运行且 `program_error_status=0`。90M→100M 的 10M 周期窗口新增 DDR 读 4,980,940 beats（单向峰值 49.8%）、MIF inter-request idle 4,692,268 cycles（46.9%）、DMA/Matrix overlap 5,364,814 cycles（53.6%）；PE 槽位仍是统计窗口内 100%，Matrix/Complex 重叠新增 182,434 cycles（1.82%）。MQR4 累加阶段该窗口增加 5,385,932 cycles（约 53.9%），profile 阶段增加 961,979 cycles（9.6%）。窗口内已确认问题不是进程不运行，而是 token 生成路径推进极慢；因为仍未完成 token，这些数值不能替代端到端 token 周期。对 100 MHz 硬件时钟而言已超过 1 秒仍无首个 token，远低于首 token响应时延目标，需继续定位 MQR4 累加循环与 program/DMA 任务供给之间的序列化。

对同一窗口继续拆分，MIF active 增加 5,293,632 cycles；DDR 读 beat / MIF active 为 **94.1%**，而 DDR 读 beat / 全窗口为 **49.8%**。因此现有 burst 被服务时效率已经较高，整体带宽低主要由 MIF 间隙造成，而不是活跃 burst 内传输效率不足。MIF 无请求且 Matrix/Complex/DMA 活动掩码至少一位为 1 的周期约 4,571,646（全窗口 45.7%）；无引擎活动的纯空闲约 109,084（1.1%）。同期 `panel_stalls` 增加 90,454、`dma_l1_stalls` 增加 92,106（各约 0.9%），`matrix_l1_stalls` 为 0。这些计数将优先级进一步指向**计算进行时没有可发的预取/写回任务**，而不是 L1 bank 仲裁阻塞或 DMA 与 Matrix 同时争用造成的停顿。下步应审计静态指令依赖和缓冲区生命周期，找出 MQR4 累加/Complex 运算窗口里可安全提前的下一组 DDR DMA，并用完成事件建立双缓冲依赖；避免盲目扩大 DDR outstanding 或增加 PE。

### 当前活动包命令流及首 token 进度

通过运行进程环境确认本次测试实际载入的是
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_v32_index_l1/qwen25_static_full_q25ful2.bin`，SHA-256
`988ddbb3ab7f690431dd10dcfb49c88f8a0d5cd2969e34bf7e0cd6a06677793e`。包的实际静态命令镜像为
76,487 条 128-bit 命令、1,223,792 字节；在 110M 周期进度点，程序已取 62,240 条，处理
62,227 条，约为 81.4%。最后一层输出检查点对应命令索引 65,082，日志此时尚未达到该点，也没有
UART token；`program_error_status=0`，仿真仍在运行。按 90M、100M、110M 三个区间每 10M 周期
约处理 13.0k 条命令的观测速率外推，完整 76.5k 命令大约需要 120M 周期（约 1.2 s@100MHz），
但这只是首 token 的在线估算，必须等 UART 实际 token 和终止计数确认。

命令字段直方图显示：`MQR4_CONTINUE` 37,680 条（49.3%）、`DMA_COPY_1D` 14,949 条（19.5%）、
`DIRECT_GEMM` 12,184 条（15.9%）、`REQUANTIZE` 3,728 条（4.9%）；MQR4 的 168 个完整 descriptor
之外，继续命令占了近半条目。下一轮编译器优化应先查这些 continuation 是否可以用带 tile 地址步长的
MQR4 指令批量表示，并把合法的下一个权重/Profile DMA 与当前 MQR4 累加窗口重叠。字段统计来自
实际加载的 `.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_v32_index_l1/full-token.structure.q25ful2.cmd128.bin`，其 SHA-256 为
`12d3415d83dd030ffd0c83e468d6fc9ba8bb2d30373e285cce14639265562152`。

该包 manifest 仍标记 `structural_compile_only=true`、`whole_token_executable=false`、
`release_sampling_executable=false`，失效门为 `full_24_layer_cmodel_numeric_validation`。因此这次后台运行
可用于 RTL/调度阶段计数和首 token 延迟诊断，不能算作已完成的完整对话/精度验收或 release 包性能结果。

## 32K KV 地址窗口修复

在重新导出非 reusable 的 32K position-0 包时，编译器原先把第 1 层以后的 KV 历史
直接写成内联绝对 DDR AREF。第 1 层历史地址为 `0x1000000`，超过 24 位可重定位区域
偏移，导致 `qwen25-cmodel-static-position0` 在汇编前失败：

```text
operations[2847].fields.dma.src0.addr: relocatable DDR AREF uses a 24-bit region offset
```

现已将长地址转换为编译器管理的 `full_kv_ring_ddr_history` tensor，保留
`kv_layer_offset` 元数据并把窗口内偏移交给 AREF 映射器；编译器自动插入对应的
`SET_KV_WINDOW`，短地址仍保持原有内联形式。这样没有改变 KV 布局或计算语义，只修复了
32K 包的地址可表达性。

验证结果：`test_qwen25_static_vertical_slice.py` 的 16 项测试通过；position-0 包成功
导出，包含 73,483 条指令、24 个 KV window、48 次 window switch，`kv_capacity_tokens`
为 32,768。当前 CModel 对该包完成结构性单 token 执行，输出 token 为 534，总周期
36,520,470，DDR 读 264,064,064 B，DMA active 34,404,352 周期，Matrix MAC active
16,623,416 周期，Complex active 1,757,877 周期。

这项修复解决的是长上下文导出/地址编码阻断，不代表语义对话验收，也没有改变 32K
INT16 KV 的带宽上限；后续仍需在合法窗口包上验证 KV 压缩和流式调度收益。

## 当前 Q25FUL2 SoC 单 token 实测

使用提交后的 RTL、数据侧 window=4、DDR timing 模型和
`qwen25_static_full_q25ful2_32k/qwen25_static_full_q25ful2.bin`，交互终端输入一个
token 后完成一个可复用 position program。turn 区间的实测结果为：

| 指标 | 实测值 |
| --- | ---: |
| turn wall cycles | 172,335 |
| NPU program cycles | 141,906 |
| DDR read payload | 695,240 B |
| DMA active | 138,378 cycles |
| Matrix active | 94,860 cycles |
| DMA/Matrix overlap | 76,293 cycles |
| Matrix PE slots | 37,632 / 37,632（100%） |
| MIF active / inter-request idle | 95,696 / 64,306 cycles |

日志为 `.work/logs/qwen25_soc_q25ful2_one_token_window4_20260916.log`。按 100 MHz
折算，单 token 的硬件时间约 1.723 ms；该数值只反映当前结构包的 position program，
包返回 token `0`，因此不能作为 Qwen 语义或长上下文精度结果。

## Complex 量化流水命中审计

对同一 position-0 CModel 包开启 opcode profile 后，2,720 个 `REQUANTIZE` 操作的估算
总周期为 723,936，即每个 256/128 元素块约 266 周期；这与双 lane
`npu_complex_quant_stream` 合同一致，未出现旧兼容控制器的逐元素回退。当前包的 CModel
总周期为 36,520,470，`matrix_complex_overlap` 为 152,280 周期（0.42%），说明量化
流水本身已收敛，但跨单元并行仍受操作依赖限制。

最新 RTL `engine-test` 通过（`TB_MODULE_ENGINES_PASS l1_handshakes=169 mif_handshakes=4`）。
因此下一步优化重点应放在合法的权重/KV 预取和减少 DDR 重复流量；继续扩大 Complex
量化流水不会解决当前 SoC 的主要空档。

## DDR 读队列复测与当前真正短板

为验证 DDR 仿真器是否错误地把 MIF 的八项读环压成单项 look-ahead，已将
`ddr_sim_axi_controller` 改为默认深度 8 的保持顺序读 FIFO，并用独立测试覆盖连续排队
burst 的 RID/RLAST。该改动已提交为 `43671ec`。同一 Q25FUL2 包的 SoC 对照中，DDR 读
队列只将总仿真周期从 212,568 降到 212,414（-0.0725%），turn wall、MIF active、MIF
inter-request idle、AXI 请求数和 Matrix PE 槽位均不变；顶层 MIF FIFO 2→4、DMA 公平窗口
4→8 的临时实验也完全无变化。

因此当前木桶短板不是 DDR 模型排队深度，而是编译器生成的 DMA descriptor/任务发起间隔
和共享 L1 缓冲生命周期。单 token 遥测仍为 DMA active 138,378、Matrix active 94,860、
DMA/Matrix overlap 76,293，Matrix PE 100%，MIF active 95,696、inter-request idle 64,306。
后续若要提升 DDR 利用率，应围绕可证明无地址冲突的跨任务依赖前移、权重/KV 复用和双缓冲
生命周期改图；继续放大 DDR pending 或 arbiter look-ahead 不会达到 90% 利用率，也不能
单独把 32K INT16-KV 路径推到 1.9 token/s。

## 短 Complex 任务的遥测口径修正

原 SoC testbench 只在 `complex_active_q` 保持期间累计周期，接收和完成发生在同一周期的
短 REQUANT/ROPE 辅助任务会被漏计。现改为在任务握手周期也计入一次，并在最终摘要中同时
输出 DMA、Matrix、Complex 和 NPU 总活动周期；这只改变观测口径，不改变 RTL 数据路径。
同一 Q25FUL2 单 token 回归仍为 212,414 仿真周期，但 Complex 活动从错误的 0 修正为
20,219，NPU 任一单元活动为 168,832 / 171,911（98.21%）。Matrix PE 槽位仍为
37,632 / 37,632（100%），所以后续并行化实验可以区分“单元确实空闲”和“计数器漏计”。

## Scheduler 槽位扩大实验

将 SoC 顶层 `TASK_SLOTS` 从 8 临时扩大到 16，试图为非 ordered 的 MQR4 预取留出更深的
任务窗口。Verilator 构建本身通过，但同一交互包在首 token 后停留在
`SOC_QWEN25_CHAT_INPUT_READY`，未产生 token 完成摘要；恢复为 8 槽位后回归正常。因此
该改动没有合入。它表明简单增加调度表深度不能替代编译器对事件生命周期和共享 L1 地址的
正确建模，后续并行化必须以显式依赖和可验证的双缓冲为边界。

## RMS_A8 第一遍缓存复用优化（2026-09-16）

完整 position-0 数值仿真的阶段计数显示 `complex_norm` 是当前主要空档，而 Matrix PE
槽位已接近满载。检查 `npu_complex_rms_a8_stream` 后确认：第一遍已经从 L1 读取并归约
每个 INT16 source/gamma beat，第二遍又通过同一 L1 端口重新读取 source 和 gamma，导致
DDR/L1 仲裁和重复等待。现将第一遍的最多 1216 个 64-bit beat 分别写入两个
`ram_style="block"` 的本地缓存阵列；第二遍按四路并行乘积直接从缓存产生 A8 code，输出
写回仍通过原有 output FIFO，量化公式、Q31 参数、状态发布顺序和指令 ABI 均保持不变。

该改动只改变数据通路的存储位置，不引入额外浮点运算，也不依赖固定模型形状；长度小于
4864 时只使用缓存前缀。RTL engine 回归通过，RMS_A8 K=8 和 K=896 均保持原有结果，整套
`tb_npu_complex_engine` 通过（包括 QACT、RMS_A8、QADD/QMUL/REQUANT 等 24 项检查）。旧的
数值 SoC 进程在改动前已运行到 layer 2 并在既有 `word=0` 检查点失败，不能用作本次优化的
对照；需重新构建 SoC 仿真器后再比较 `axi_read_beats`、`mif_inter_request_idle` 和
`complex_norm` 周期。

预期收益是 RMS_A8 每个任务消除第二遍 source/gamma 读请求，降低 DDR 流量和 MIF 空档；若
重新 SoC 测试仍由 `complex_norm` 主导，下一步应把其 12 步标量 FP 元数据计算替换为可流水
的共享倒数平方根近似或静态 profile 参数，而不是继续扩大 Matrix PE 数量。

## 编译器参数 DMA 前移（2026-09-16）

`qwen25_static_vertical_slice.build_document` 原先通过统一 `ordered` 标志把所有控制和
参数搬运串成一条链。现增加显式 `ordered` 选项，仅对四个已验证互不重叠的参数搬运关闭
该标志：输入 Norm 参数、Attention 输出参数、post-attention Norm 常量和 FFN 参数。它们
仍位于各自计算阶段之前，后继 NORM/GEMM 保持 ordered 边界，因此不会在参数尚未到达时
启动消费者；L1 目标区域彼此独立，DMA 可在前一阶段的 Matrix/Complex 运算期间提前发起。
MQR4 投影自身的依赖图不变，权重 panel 的生命周期和 event rearm 不变。

`python3 -m unittest compiler.tests.test_qwen25_static_full_token` 通过 19 项。该改动首先
改善可并行调度的候选窗口；是否转化为 DDR 利用率提升仍需在新 RTL 仿真器完成数值包回归
后以 `axi_read_beats`、MIF 空档和 DMA/Matrix overlap 实测确认，不把静态标志变化直接视为
性能达标。

## 通用 NORM 源行缓存复测（2026-09-16）

进一步检查发现，Q25 数值 position-0 包的 NORM 命令仍是通用 `NORM`，并未使用
`RMS_A8` 专用控制器。因此前述 RMS_A8 双 operand 缓存不会作用于这条 SoC 回归路径。针对
通用 NORM 的 INT16 RMSNorm slice，新增一个 4096-element 的 BRAM-inferable source cache：
归约阶段捕获 `src0`，输出阶段只跳过同一 source 的第二次 L1 请求，gamma 仍按原协议读取，
其他 dtype、LayerNorm 和非 slice 命令完全旁路。

修正 request/response 同拍捕获后，DDR timing 数值回归的 layer-0、layer-1 检查点均通过：
layer-0 program cycles 从 `3,635,909` 降为 `3,629,365`，layer-1 累计从 `7,268,332`
降为 `7,255,058`，约 **0.18%**。layer-2 仍在原有量化检查点失败
（`expected=4276355065 actual=4196995067`），所以这项改动不能宣称完整功能或性能通过。
它同时说明通用 NORM 的 source 重读只是次要短板；后续应优先把 NORM 的浮点逐元素序列化
替换为与包 ABI 一致的流水实现，并继续从 DMA 权重/KV 生命周期减少 DDR 流量。

## position-0 数值 SoC 遥测：真正的木桶短板（2026-09-16）

在通用 NORM 源缓存修正后，使用同一 `qwen25_static_numeric_position0.bin`、DDR timing
模型和 `NPU_SOC_PROGRESS_CYCLES=1000000` 重新运行。仿真在 layer-2 的既有量化检查点停止，
因此下表是停止前 8,000,000 个周期的活动计数，不代表完整 token 已完成：

| 指标 | 周期/计数 | 归一化结果 |
| --- | ---: | ---: |
| Complex 总活动 | 2,967,799 | 37.1% |
| 其中通用 NORM | 2,164,675 | 27.1% |
| DMA 活动 | 2,951,887 | 36.9% |
| Matrix 活动 | 1,854,537 | 23.2% |
| Matrix PE 槽位 | 3,770,368 / 3,797,248 | **99.29%** |
| NPU 任一单元活动 | 7,698,481 / 8,000,000 | 96.23% |
| MIF active | 2,264,651 | 28.31% |
| MIF inter-request idle | 5,688,868 | 71.11% |
| DMA/Matrix overlap | 75,742 | 0.95% |
| MIF AR stall/backpressure | 0 / 0 | 无 DDR 回压 |

MIF 利用率按

$$
U_mathrm{MIF}=\frac{C_mathrm{active}}
 {C_mathrm{active}+C_mathrm{inter\text{-}request\ idle}}
$$

计算为约 **28.5%**（只计 active 与 inter-request idle）。因此当前瓶颈不是 DDR 控制器的
读延迟或 Matrix MAC 数量：PE 已接近满载，`mif_ar_stall=0`，而大量时间消耗在请求之间的
软件/调度空档以及通用 NORM 的标量浮点序列。`dma_matrix_overlap_cycles` 仅占总周期约
0.95%，说明 DMA 与 Matrix 尚未形成持续的生产者/消费者流水。

后续优化按影响排序：

1. 将通用 NORM 的 12 步元数据/元素流程改为与现有 ABI 对齐的多 lane 流水，或把可证明的
   per-token 参数提前装入小 RAM，目标是消除约 2.16M 周期的串行空档；不能直接复用
   `RMS_A8` 专用路径而跳过 NORM 语义检查。
2. 编译器为下一块权重和 KV 建立显式事件依赖，允许 DMA 在当前 Matrix/Complex 运算期间
   发起；只有源写入完成、目标缓冲未被消费者使用时才撤销 `ordered`，避免无依赖并发造成
   L1 覆写。目标是把 DMA/Matrix overlap 从 0.95% 提升到可观测的连续区间。
3. 重新测量 `mif_inter_request_idle` 和 PE 槽位后，再决定是否需要增加 DMA outstanding；
   当前无 AR stall，继续扩大 DDR 队列不会解决这个短板。

本轮遥测日志为
`.work/logs/qwen25_soc_numeric_position0_ddr_norm_cache_telemetry_20260916.log`；layer-0、
layer-1 仍通过，layer-2 仍为 `expected=4276355065 actual=4196995067`。因此目前尚未达到
1.9/2 token/s 或完整 32K 对话验收，后续性能数字必须基于先修复该功能检查点后的完整 token。

## 远端 Q25FUL2 32K 长对话首轮 prefill 遥测（2026-09-16）

为验证可复用 32K 包在 DDR timing 模型下的实际推进情况，远端 `ua437-tcp-relay`
后台启动了三轮中文输入，每轮最多 341 个新 token，日志为
`/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_32k_remote_long_20260916.sim.log`。
包为 Q25FUL2 32K reusable image（`881945088` 字节，`command_count=2637695`），启动时报告
`kv_capacity=32768`，DDR 参数为 8 banks、8 KiB row、`t_rcd/t_cl/t_rp=6`。

达到第一个 10,000,000 个仿真周期时，遥测如下：

| 指标 | 数值 | 占比/说明 |
| --- | ---: | --- |
| 仿真周期 | 10,000,000 | host wall `512.750 s` |
| NPU 任一单元活跃 | 9,889,559 | **98.90%** |
| Matrix PE slots | 1,236,736 / 1,236,736 | **100%** |
| DMA active | 7,343,508 | 73.44% |
| Matrix active | 2,853,505 | 28.54% |
| Complex active | 2,378,508 | 23.79% |
| DMA/Matrix overlap | 2,412,896 | 24.13% |
| MIF active | 2,418,756 | — |
| MIF inter-request idle | 7,531,649 | MIF active/(active+idle) ≈ **24.32%** |
| MIF AR stall | 0 | 无 DDR AR 回压 |
| MIF first-response wait | 86,505 | — |
| MIF response gaps | 52,905 | — |
| MIF response backpressure | 22,444 | — |

该检查点已处理到首轮 prefill `index=10`，进程仍在运行；它证明 32K 图和 DDR timing
链路可以持续推进，但不能作为完整 token 或语义验收。PE 利用率已经达到要求，而 MIF
请求间空档仍是主要短板：在没有 AR stall 的情况下，继续增加计算单元或单纯扩大 DDR
队列不会消除这段空档。后续应以 `program_outstanding=8`、任务表占满时的 descriptor
发起间隔为切入点，检查编译器 event 依赖是否过度串行，并保持 L1 双缓冲地址生命周期
不重叠；完成首 token 后再用完整 turn 统计计算 1.9 token/s 目标。

该包随后完成了首轮 prefill 的 30 个输入位置，并生成首个输出 token `64006`；后续 token
仍连续为 `64006`，前端解码为重复的 “outlaw”。这不是可接受的中文语义结果，因此测试在
首 token 语义确认后停止。包的 manifest 同时标记 `structural_compile_only=true`、
`whole_token_executable=false` 和 `fail_closed_at=full_24_layer_cmodel_numeric_validation`，
说明它此前只通过结构导出，未通过完整 24 层数值门禁。该结果不能用于宣称 SoC 功能或性能
达标；下一轮必须先用已通过 CPU/CModel 量化门禁的 profile 重新生成 Q25FUL2，再重复 DDR
timing 和长对话测试。

### Q25FUL2 descriptor 流量基线（2026-09-16）

远端 Q25FUL2 manifest 的完整统计为：每次静态 token 程序包含 **600** 个外部 descriptor，
总 descriptor 字节数为 **153,600B**；其中 MQR4 首描述符 504 个、Dynamic-A8 描述符 96
个，另有 **37,680** 条 `MQR4_CONTINUE`。因此 descriptor 不是当前 DDR 总字节数的主导项，
但 600 次独立 descriptor 请求会带来请求粒度和首响应等待开销。后续评估 inline extension
时必须分别报告：

* descriptor 字节是否减少；
* descriptor 请求数及首响应等待是否减少；
* 程序取指与数据 DMA 的 MIF 争用是否改善。

仅把 153,600B 搬入程序镜像而不压缩字段，不会降低 DDR 字节流量；只有消除独立寻址、允许
顺序预取或复用 descriptor，才可能改善首 token 延迟和 MIF inter-request idle。

### MQR4 外部 descriptor 的取指改造建议（2026-09-16）

当前 cmd128 的 48-bit 头部和 80-bit payload 足以覆盖普通 DMA、Matrix 和 Complex 操作，
但无法同时携带 MQR4 所需的多组地址、区域长度、tile/phase、state、summary 及量化参数。
现行 `MQR4_GEMM` payload 只保存一个对齐的 40-bit descriptor 地址，前端随后通过独立的
MIF 请求读取 256B descriptor。这会在取指之后增加一次寻址和一段 descriptor response 等待，
且 descriptor 请求与程序/数据请求共享 MIF 资源。

扩大所有指令到 2048 bit 会浪费普通指令的程序存储、FIFO 和取指带宽；仅扩大到 256 bit
又不足以承载完整 MQR4 格式。因此候选 ABI 定为 **128-bit 基础头 + 顺序 inline extension
beat**：基础头保留 opcode、事件和 command ID，随后由 Program Sequencer 按扩展长度连续
读取 128-bit beat，并组装到已有的 2048-bit 本地 descriptor 暂存器。扩展 beat 位于程序
镜像中，不再由 payload 指向另一个 DDR descriptor 地址。普通指令不增加宽度，已有
`MQR4_CONTINUE` 继续用于 tile 间复用。

这项改造首先消除二次寻址和不可预取的等待；若扩展内容仍保持 256B，原始字节数不会自动
减少，只有进一步删除可由 M/N/K 推导的字段、压缩长度/地址和扩大 continuation 覆盖范围后，
才会减少 DDR 流量。迁移前基线回归 `make -C rtl external-desc-integration-test` 已通过，
因此后续可用同一测试增加 inline extension 与旧 descriptor 的逐字段等价检查，再比较
descriptor wait、MIF inter-request idle 和首 token 周期。当前尚未把该候选标记为可执行 ABI。

### 远端 Q25FUL2 检查点状态更正（2026-09-16）

上面的“进程仍在运行”仅是 10,000,000 周期时的中间检查点，不能作为最终状态。随后仿真
推进到首轮 prefill 的 `index=29` 并生成首个 token：`token=64006`，该 token 的
`program_cycles=45821`。之后连续生成相同的 `64006`，前端解码为重复的 “outlaw”；进程
已主动终止以避免继续消耗远端资源。此次运行没有完成有效三轮对话，也没有可用于吞吐验收的
完整 token 统计。该最终状态与 manifest 的 `structural_compile_only=true`、
`whole_token_executable=false` 一致，后续应先完成 24 层 CPU/CModel 数值门禁，再重新导出
并进行 SoC DDR 长对话测试。

### MQR4 元数据的静态/动态边界与自主取指约束（2026-09-16）

MQR4 descriptor 中的字段不能笼统地称为“动态参数”。按当前 Qwen2.5 编译器和 RTL
合同，字段可分为三类：

| 字段类别 | 典型字段 | 产生时机 | 是否适合 inline |
| --- | --- | --- | --- |
| 编译期静态元数据 | version/engine、M/N/K、tile base/columns、phase、first/last、权重与 profile 的 DDR/L1 区域、字节数、state/summary 布局、Q31 multiplier/shift 地址 | 模型编译和链接时 | 适合。可放入程序镜像的扩展 beat，并由顺序取指一次读入 |
| 运行时写入但地址静态 | activation_codes、wide accumulator、output、state、summary 的 L1 地址；Dynamic-A8 的 source/state/destination 窗口 | 编译期分配地址，运行时 DMA/Complex 填充内容 | 地址可 inline；数据不能 inline，仍由 DMA/计算流水产生 |
| 每 token/每位置变化 | activation 的实际值、per-token A8 scale/absmax、KV cache 内容、context position 对 AREF 的偏移、分片有效长度 | token 执行期间或启动时 patch | 不应把数值塞进 inline；只 inline patch 规则或 position/stride 等小字段 |

因此，当前 MQR4 的 256B descriptor **在结构上基本是静态的**，但其中引用的张量内容和
少量位置偏移是动态的。`MQR4_CONTINUE` 已经利用这个事实缓存上一份 descriptor，仅传四个
20-bit L1 地址和 tile 局部信息；它是当前最安全的 descriptor 压缩路径。`CONTEXT_PATCH`
只能修改命令中的 AREF 偏移，不能改变 descriptor 内部的 M/N/K、phase 或区域长度，后者
仍应由编译器预先生成。

#### 推荐的自主取指组织

主机只需写入 LSC 的 program base、command count 和启动位，Program Sequencer 即可成为
唯一的指令生产者：

1. 以 128-bit 基础命令为一个记录，基础命令增加 `ext_words`（或使用保留字段编码扩展
   长度）和扩展类型 `MQR4_INLINE`；普通命令的扩展长度为零。
2. 对 `MQR4_INLINE`，Sequencer 在同一 program burst 中连续读取后续 128-bit extension
   beat，写入已有的 2048-bit 本地 descriptor 暂存器，最后一次性向 scheduler 提交完整
   descriptor。扩展长度限制为 16 beats（256B），并在 4KiB 边界前拆 burst。
3. 基础命令和扩展 beat 必须在同一条有序 program stream 中，不能让 scheduler 把扩展 beat
   当作独立任务；发生 abort 时继续 drain 已接受的 burst，保持现有 MIF owner 释放语义。
4. 外部 descriptor 方式保留作为兼容模式。新旧模式在 decoder 入口比较完整 2048-bit
   descriptor，逐字段应完全相同，再允许同一 Matrix controller 执行。

这种方式消除了“先取 cmd128、再按指针寻址 descriptor”的二次寻址和首响应等待，但在扩展
仍为 256B 时不会减少原始字节数；只有删除可由 M/N/K 推导的字段、将静态 profile/scale
改成连续表并扩大 `MQR4_CONTINUE` 覆盖范围，才会同时减少 DDR 流量。不要把每条命令直接
拓宽为 2048-bit：那会放大普通指令的程序存储、FIFO 和取指带宽，而且无法解决动态张量
内容的问题。

在实现前必须增加三项门禁：

* inline 与 external descriptor 经同一 decoder 的逐字段等价测试；
* program burst 在 4KiB 边界、abort/drain 和 scheduler backpressure 下的握手回归；
* 对比 `descriptor_request_count`、首响应等待和 `mif_inter_request_idle`，确认自主取指
  确实减少空档，而不是只把 256B 从一个地址搬到另一个地址。

在这些门禁通过前，`MQR4_INLINE` 只能作为候选 ABI，不能用于当前 SoC 功能或性能验收包。

#### 比完整 256B inline 更合适的压缩形式

对于同一个 Linear，M/N/K、权重/profile 基址、state/summary 布局和量化参数在所有 tile
间不变，真正变化的只有 tile base/columns、phase、first/last 以及四个工作区地址。因此
建议把扩展分为两种记录：

* `MQR4_TEMPLATE`：每个 Linear 首次出现时携带一次完整 256B 模板（16 个 128-bit beat），
  写入 Program Sequencer 的 descriptor cache；
* `MQR4_INLINE`：后续 tile 只携带四个 20-bit L1 地址、tile base/columns、phase/边界标志，
  由硬件从模板复制其余字段。其语义等同于现有 `MQR4_CONTINUE`，但不再经过外部 descriptor
  loader，也不需要把扩展内容放在 DDR 的独立 descriptor 区。

Dynamic-A8 可以复用同一个机制：source/state/destination 的地址和长度作为小增量，
per-token scale/absmax 仍由运行时数据产生，不能静态写进指令。这样既保留动态量化语义，
又避免为每个 token 重新取一份 256B 描述符。

Q25FUL2 的基线有 504 个 MQR4 首描述符、96 个 Dynamic-A8 描述符和 37,680 个
`MQR4_CONTINUE`。迁移到模板/增量后，理论上可把独立 descriptor 请求从 600 次降到每个
Linear 一次模板请求，增量记录直接随 program burst 预取；最终收益应以 MIF 首响应等待和
inter-request idle 的实测下降为准，而不能只按指令字节数估算。

### 2026-09-18：确定 MQR4 的宽指令方向

本轮明确采用**只对需要扩展信息的 MQR4 模板使用可变长度 inline 记录**，不把所有 NPU
指令统一拓宽到 256 bit 或 2048 bit。普通 128-bit 指令继续保持原 ABI；MQR4 模板由一个
128-bit 基础头和紧随其后的若干 128-bit extension beat 组成，Program Sequencer 在同一
program burst 中连续取回并在本地组装成 2048-bit descriptor，再一次性送入现有
TaskScheduler。这样扩展信息与指令位于同一有序地址流，消除“先取 cmd128、再按指针读
descriptor”的二次寻址，同时不增加普通指令的存储和取指带宽。

该扩展只内联编译期确定的模板字段：M/N/K、tile 几何和 phase、权重/profile/state/output
的区域及长度、Q31 multiplier/shift 的表地址、first/last 和边界标志。每 token 的 A8
scale/absmax、activation codes、KV cache 内容、context position 对 AREF 的动态偏移仍由
DMA、Complex 和运行时 patch 产生，不能伪装成静态 descriptor 字段；必要时只在基础头携带
小的 stride/position patch 描述。

第一阶段建议将完整模板限定为最多 16 个 extension beat（256 B），在 4 KiB 边界自动拆分，
并保留现有外部 descriptor 作为兼容回退。第二阶段再删除可由 M/N/K 和版本推导的字段，令
模板真正小于 256 B；`MQR4_INLINE`/`MQR4_CONTINUE` 继续承担 tile 增量，不再为每个 tile
生成完整模板。该方向比全局拓宽指令更节省程序带宽，也比独立 descriptor 指针更适合
自主 burst fetch。

当前 RTL 已实现 `MQR4_INLINE` 的模板缓存和后续 tile 重建，但**完整首模板 inline extension
尚未接入 SoC ABI**。在启用前必须增加：extension 与旧 256-B descriptor 的逐字段等价回归、
Sequencer 跨 4 KiB/abort/backpressure 测试，以及 SoC DDR 日志中 descriptor request、首响应
等待和 `mif_inter_request_idle` 的前后对比。短程 DDR 仿真仍在 4 M cycles 超时，不能把现有
field55 局部测试或 descriptor 字节下降宣称为 1.9/2 token/s 完成。

### 交互式 SoC 单 token 流量测量工具修正与基线（2026-09-16）

`soc/tools/analyze_qwen25_ddr_traffic.py` 原来只识别旧的
`SOC_QWEN25_FULL_PASS` 标记，交互式仿真输出的
`VERILATOR_SOC_QWEN25_CHAT_PASS` 会被误解析为零周期。本轮增加了该终止标记的兼容解析，
并补充两个单元测试；旧格式仍保持兼容。

对现有 Q25FUL2 单 token 交互日志
`.work/logs/qwen25_soc_q25ful2_full_duplex_one_token_20260916.log` 的重新解析结果为：

| 指标 | 数值 |
| --- | ---: |
| 仿真周期 | 212,568 |
| 100 MHz 周期折算吞吐 | 470.44 token/s（仅为该单 token 仿真，不代表完整模型验收） |
| DDR 读字节 | 695,240 |
| MIF active / inter-request idle | 95,696 / 64,306 |
| MIF active 占 active+idle | 59.81% |
| active-window 读带宽利用率 | 90.81% |
| Matrix active / PE 槽位利用率 | 94,860 / 100% 槽位有效 |
| DMA/Matrix overlap | 76,293 周期（占 Matrix active 80.43%） |

这个结果说明当前 Matrix PE 和 DMA/Matrix 重叠并不是首要短板，活动窗口内 DDR 读带宽已超过
90%；但整个 token 的 MIF active 只有 59.81%，空闲的 64,306 周期仍会拉低端到端利用率。该
日志对应的包尚未通过完整 24 层数值和中文语义门禁，不能据此宣称 1.9/2 token/s；它只用于
校准计数器和区分“DDR 回压”与“请求间空档”。

### MQR4_INLINE 第一版落地与描述符流量变化（2026-09-16）

本轮将前述候选中的轻量增量形式接入 RTL 和 assembler。新增命令字段 `55`（
`NPU_CMD_FIELD_MQR4_INLINE`），它不携带 DDR 描述符指针，而是复用最近一次成功加载的
`ACCUM/tile0` MQR4 模板。payload 只保留四个 20-bit L1 地址：weights、profile、wide
accumulator 和 output；`cmd[83:82]` 在该字段下作为 phase 编码（1=ACCUM、2=REDUCE、
3=FINAL）。loader 从独立的 `mqr4_template_descriptor_q` 复制 M/N/K、版本、量化表、
字节数和 state/summary 布局，再覆盖 tile-local 地址与 phase/边界字段，scheduler 仍以
完整 2048-bit descriptor 向 Matrix 派发。因此动态 A8 数值、KV 内容和 DMA 数据没有被静态
塞入指令，仍按原运行时流水产生。

模板缓存与普通 continuation 缓存分开：普通 `MQR4_CONTINUE` 可以继续从最近 tile 重建，
而 `MQR4_INLINE` 永远从首个 ACCUM/tile0 模板重建，避免在 REDUCE/FINAL 位于所有 ACCUM
tile 之后时引用非零 tile。新外部 descriptor 或 abort 会使模板有效位失效，只有版本 2/3、
phase=ACCUM、tile base=0 且未标记 last 的成功 descriptor 才能建立模板。

`build_mqr4_v2_tiled_document` 现在为每个 Linear 保留一个外部 `MQR4_GEMM`（ACCUM tile0），
将 REDUCE tile0 和 FINAL tile0 改为 `MQR4_INLINE`，其余 tile 仍使用
`MQR4_CONTINUE`。按 168 个 Linear 的图统计，MQR4 外部 descriptor 从 504 个降为 168 个，
描述符存储从 129,024 B 降为 43,008 B；新增 336 条 field55 增量命令，原有 37,680 条
field54 continuation 不变。这个数字只表示 descriptor MIF 请求减少，program stream 中的
128-bit 命令仍需取指；要进一步减少程序字节，还需要把 template/增量扩展接入
Program Sequencer 的连续 burst ABI。

RTL 集成测试 `make -C rtl external-desc-integration-test` 已覆盖 field55 的 REDUCE 和 FINAL：
两条命令均检查与预期 descriptor 的逐字段相等、Matrix opcode/command ID、MQR4 decoder
有效，并断言 descriptor MIF request count 不增加。该测试当前使用 16 个 scheduler slots
以容纳未 ACK 的连续任务；工程默认 scheduler 参数和完整 SoC package 尚未因此改变。
CModel wire frontend 也已同步 field55：增加独立的 tile0 模板缓存，按相同 phase 和四地址
规则重建 descriptor，并在 `cmodel/tests/test_matrix_mqr4.c` 中覆盖 REDUCE tile0。`make -C
cmodel test` 与 `make driver-test` 均通过；这只证明命令/描述符合同一致，不代表完整 Q25FUL2
对话已经完成。

这项改动的收益边界必须明确：它消除了 REDUCE/FINAL 首 tile 的二次 descriptor 寻址和
256B response 等待，但没有实现完整的 256B program-stream extension，也没有证明完整
Q25FUL2 数值/语义或 2 token/s 目标。完成 SoC 迁移前仍需补充 Program Sequencer 对 field55
的顺序 burst 取指、全包 assembler/driver ABI 回归，以及真实 DDR 日志中的 descriptor 请求数、
首响应等待和 inter-request idle 对比。此前关于“field55 仍为候选 ABI”的表述仅适用于落地
前版本；当前 field55 已在 loader/scheduler/assembler 和局部 RTL test 中实现，但在上述
全链路门禁通过前仍不得作为最终 SoC 验收依据。

### Q25FUL2 静态导出与自主取指核对（2026-09-18）

用现有 Qwen2.5 AWQ composition 做了一次独立临时目录导出（KV 容量 128，仅用于结构门禁，
没有替换正式包）。导出结果包含 24 层、168 个 decoder Linear，结构命令共 79,509 条，
`main_graph_mqr4_v2` 与每个 Linear 的计数完全一致：

| 项目 | 结果 |
| --- | ---: |
| MQR4 完整 `MQR4_GEMM`（ACCUM/tile0） | 168 |
| `MQR4_INLINE`（REDUCE/FINAL/tile0） | 336 |
| `MQR4_CONTINUE` | 37,680 |
| MQR4 描述符总数 | 264 |
| 描述符总字节数 | 67,584 B |
| MQR4 本体描述符（168 × 256 B） | 43,008 B |
| Dynamic-A8 描述符（96 × 256 B） | 24,576 B |

生成的包为临时目录 `.work/mqr4_inline_validation_1789731864/` 下的
`qwen25_static_full_q25ful2.bin`，导出过程返回 0，且 `manifest.json` 的
`mqr4_full_descriptor_command_count`、`mqr4_inline_command_count`、
`mqr4_continue_command_count` 和 `descriptor_bytes` 均通过内部一致性检查。

取指侧无需新增主机逐条提交协议：`npu_lsc` 目前提供 program address、command count、
position/valid-tokens 和 START 寄存器；`npu_program_sequencer` 在 START 后自主从 MIF 取指，
以最多 8 条命令（16 个 64-bit beat）的 burst 填充双批次环形缓冲，并在 4 KiB 边界自动切分。
因此 `MQR4_INLINE` 只是 command stream 中的普通 128-bit 记录，仍能和 DMA、Matrix、Complex
通过 scheduler 事件并行。它只消除 MQR4 REDUCE/FINAL 首 tile 的 descriptor MIF 读取；命令本身
仍然必须由 ifetch burst 读取。下一步性能测量应在 SoC DDR 日志中分别统计 program-ifetch burst、
descriptor MIF request、Matrix stall 和 inter-request idle，不能把 descriptor 字节下降直接等同
于端到端 token/s 提升。

### 2026-09-19：32K Q25FUL2 远端实跑的取指/数据争用遥测

重新导出的 Q25FUL2 32K 包已经越过 MQR4_INLINE REDUCE 的描述符错误，远端 DDR timing
SoC 仿真在首轮输入预填充阶段继续运行。达到 10,000,000 个 SoC 周期时，遥测快照为：

| 指标 | 周期/计数 |
| --- | ---: |
| MIF active / inter-request idle | 5,575,249 / 4,378,603 |
| AXI R backpressure | 4,392,429 |
| program owner active / program wait | 4,414,640 / 4,403,836 |
| DMA owner active / DMA wait | 1,163,380 / 4,810 |
| DMA / Matrix / Complex active | 4,370,546 / 1,430,797 / 1,244,506 |
| Matrix PE slots | 674,304 / 674,304（100%） |
| DMA/Matrix overlap | 1,187,587 |
| accepted / DMA done / Matrix done / Complex done | 3,489 / 982 / 1,962 / 531 |

这组数据把当前短板从“计算单元数量不足”进一步收窄为**程序取指在共享 MIF 上的响应回压**：
Matrix PE 槽位仍为 100%，DMA 请求几乎没有等待，但 program owner 长时间持有控制 MIF，
同时 AXI R channel 被 backpressure。仅增大 PE 或继续增加 DMA outstanding 不能解决该问题。
下一步应在 `npu_program_sequencer`、两级 `npu_mif_arbiter` 和 MIF response FIFO 之间加入
按 owner 分类的 response-ready 计数，确认回压来自程序 FIFO、descriptor owner 还是顶层
两项仲裁的 ready 链，再针对实际来源增加取指响应缓存或缩短 owner 持有窗口。不能把这次
10M 周期快照当作首 token 语义或 1.9 token/s 验收；完整首 token 仍由远端后台任务继续运行。
### 2026-09-19：取指状态恢复后暴露的 32K 上下文 PATCH 门禁

在 `FETCH_REQUEST` 状态增加了安全恢复分支：若 `fetch_beats_remaining_q` 非零，说明已经有
一笔取指 burst 在 MIF 中，状态机必须先回到 `FETCH_BURST` 消费响应，不能继续保持
`mif_rsp_ready=0`。远端 Verilator 重新构建通过；同一 32K 包在 5M 周期快照中取指响应 FIFO
不再卡满，随后继续执行到 `program_fetched=131000`、`program_processed=130986`。

这项修复消除了前一版在 `program_fetch_state=FETCH_REQUEST`、`fetch_beats_remaining=16`、
MIF response FIFO=2 时的永久停顿，但还没有构成 SoC 语义通过。继续运行时暴露出另一个独立
门禁：`program_error_status=ADDR_FAULT`，在 `cursor=0x10001ffd80`、`fetched=131000`、
`processed=130986` 时停止。`mif_error_addr` 仍为零，说明不是 DDR 地址窗直接拒绝，而是
`npu_program_sequencer` 的 `patch_ref_overflow`（当前 32K reusable graph 的
`CONTEXT_PATCH`/ONLINE_SOFTMAX_PV 组合）主动报错。该问题需要继续核对 guard 与 patch 的
运行时位置/valid-tokens 合同，不能把取指恢复误报为 32K 推理完成。

### 2026-09-19：guard 跳转目标改用 FIFO 队首绝对索引

guard 追踪进一步定位出固定的 8 条命令偏移：预取 FIFO 队首实际是命令 `130177`，但
`processed_count` 已为 `130185`。原实现用后者计算 fast-skip target，目标落在被跳过块内部，
导致后续 `online_valid_length` patch 使用错误的负位置并触发 `ADDR_FAULT`。

`npu_program_sequencer` 现在用
`loaded_command_index = fetched_count - buffer_count` 表示当前 FIFO 队首的绝对命令索引，
并用它检查 guard 剩余范围、更新消费计数和生成 fast-skip target。这样预取深度和未完成任务
数不会改变控制流跳转位置。该改动已提交为后续 RTL 修复，需在远端重新构建后复核首 token、
32K 长上下文和 DDR 遥测。

后续追踪发现计数器差分在 fetch/consume 同周期仍可能与环首数据短暂错位，因此最终实现再给
每个 128-bit FIFO 槽附带一个绝对命令索引 tag；guard 直接使用槽 tag，而不是从全局计数器
反推。这避免了预取窗口和未完成任务改变跳转目标，代价仅为 16 个 32-bit 控制元数据槽。

若一笔被 guard 中止的 burst 仍有返回 beat，`fetched_count` 也可能短时领先于实际 MIF
cursor；tag 的写入因此改为使用每笔 burst 在发起时捕获的 `cursor - program_base`，再加上
beat 在 burst 内的命令偏移。这样即使旧 burst 响应与新 burst 交错，guard 仍绑定到实际取回
的 DDR 命令地址。

### 2026-09-19：cursor tag 修复后的 10M 周期遥测对比

最新提交 `e7aeea6` 的远端 32K Q25FUL2 仿真继续运行至 10,000,000 个周期时，程序取指已
推进到 `program_fetched=219512`、`program_processed=219498`，`program_error_status=0`。
与前一版 guard/取指恢复快照相比，取指响应回压明显消失：

| 指标 | cursor tag 版本 | 前一版快照 |
| --- | ---: | ---: |
| AXI R backpressure | 6,294 | 4,392,429 |
| program owner active | 44,890 | 4,414,640 |
| program wait | 31,477 | 4,403,836 |
| MIF active / inter-request idle | 2,289,664 / 7,608,653 | 5,575,249 / 4,378,603 |
| DMA owner active / DMA wait | 2,249,985 / 9,533 | 1,163,380 / 4,810 |
| DMA / Matrix / Complex active | 8,031,192 / 2,732,324 / 1,699,311 | 4,370,546 / 1,430,797 / 1,244,506 |
| Matrix PE slots | 1,189,120 / 1,189,120（100%） | 674,304 / 674,304（100%） |
| DMA/Matrix overlap | 2,299,699 | 1,187,587 |

这组数据证明 FIFO 槽绝对索引 tag 和 burst cursor tag 已解决 32K reusable graph 的错误跳转
与程序响应 FIFO 长时间回压；不能再把 program fetch 当作当前主要吞吐短板。MIF 的全周期
利用率仍只有约 22.9%，但 `mif_r_backpressure` 已降到千级，空档主要来自 DMA/计算阶段
没有新的 DDR 请求，而不是响应通道堵塞。Matrix 在当前窗口仍保持 100% PE 槽位有效，后续
优化应优先做 DMA 分块预取、写回与下一块读取的请求连续化，并以 `mif_inter_request_idle`
和每 token 的 DDR 字节数为门禁；不能通过盲目增加 PE 数量解决该类空档。

### 2026-09-19：关闭默认逐条 guard 刷屏，保留可选追踪

32K 远端仿真在每个已加载 guard 上都执行 `std::cout << ... << std::flush`，这不会改变 RTL 周期，却会把主机运行时间和磁盘写入量变成主要开销。仿真 testbench 现默认不输出 `PROGRAM_GUARD` 明细；需要定位 command graph 时再设置 `NPU_SOC_TRACE_PROGRAM_GUARDS=1` 恢复完整追踪。该改动已提交为 `50b9604`，远端使用 `make -C soc -j32 sim-qwen25-interactive-build TOOLCHAIN_ROOT=/usr` 编译通过。既有 `CHAT_PROGRESS`、错误、token 和性能摘要仍保持输出，因此不会削弱验收证据。

## 2026-09-20：本机 Q25FUL1 计数修复版运行中期遥测

为验证 `npu_soc_npu_irq_wait_program_count()` 的累计计数修复，使用本机 12-thread
Verilator、DDR timing model 和 54,366-command Q25FUL1 诊断首轮运行：

```
.work/logs/qwen25_soc_prompt_q25ful1_countfix_local_20260920.log
```

在 60,000,000 个 SoC 周期处，`program_error_status=0`，累计提交/完成为
`23690/23682`，仍有 8 个已提交任务处于流水线中，尚未读取首 token，因此这组数据不能
作为 Chat 正确性通过或 token/s 结果。遥测为：

| 指标 | 周期/计数 |
| --- | ---: |
| DMA active | 22,850,713 |
| Matrix active | 15,481,071 |
| Complex active | 21,489,150 |
| MIF active | 18,766,796 |
| MIF inter-request idle | 41,126,053 |
| DMA / Matrix overlap | 385,759 |
| Matrix PE slots | 31,489,280 / 31,717,760（99.28%）|
| AXI/MIF read beats | 17,799,869 |

MIF active 仅占 active+inter-request-idle 的约 31.34%，而 PE 发射槽位约 99.28%；当前
可确认的木桶短板是 DMA 请求源之间的空洞和跨阶段依赖，暂不把增加 PE 或盲目扩大 MIF
outstanding 深度作为结论。待首 token 输出后，再依据完整 token 的请求粒度和重复读取统计
决定编译器预取/驻留改动。

## 2026-09-20：单 position DDR 基线与完整 prompt 规模核对

已有的本机 DDR 数值回归
`.work/logs/qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log` 完成了一个完整
position 图，输出 token `21467` 与 golden 一致。使用
`soc/tools/analyze_qwen25_ddr_traffic.py` 复核得到：

| 指标 | 结果 |
| --- | ---: |
| program cycles | 51,333,024 |
| 100 MHz 等效 token/s | 1.9481 |
| DDR read bytes | 265,521,040 |
| 全 token 读带宽利用率（8 B/cycle） | 64.66% |
| MIF active cycles | 35,454,309 |
| MIF active-window 读带宽利用率 | 93.61% |
| MIF inter-request idle | 15,779,562 |
| Matrix PE 槽位利用率 | 98.81% |
| DMA/Matrix overlap | 35,010,552 cycles |

该结果说明单 position 计算已经接近 2 token/s，PE 利用率和 MIF active-window 利用率达到
目标；全 token 带宽利用率低于 90% 的主要原因是请求间空洞，而不是 DDR 峰值带宽不够。
编译器结构文件的外部 DMA 区间审计为 264,064,960 B，唯一物理区间同样为
264,064,960 B，当前 position 没有检测到重复读取；后续应优先压缩 MIF inter-request idle、
把写回与下一块预取连续化，并保持该读流量不被重复放大。

另一方面，当前 Q25FUL1 ChatML 诊断包的 manifest 为 31 个 position、总计 2,890,626 条
命令。它适合功能二分，不适合直接作为长对话性能回归：本机 12-thread 仿真每 10M 周期约
耗时 280 s，完整前缀预计超过 40 h。要完成三轮 32K 验收，必须使用可复用/流式 position
图或提供预填充 KV 的短图入口；不能把单 position 的 1.9481 token/s 外推为完整对话结果。

## 2026-09-20：任务窗口 8→16 实验判负

为验证 `program_outstanding=8` 是否限制了 DMA/Matrix 并行，将 SoC 顶层和 Chat testbench
临时参数化为 `NPU_TASK_SLOTS`，并以 `NPU_TASK_SLOTS=16` 构建独立 Verilator 镜像。
实验没有修改默认 8-slot 配置，也没有扩大 MIF 读环。16-slot 镜像在约 704 条命令处输出：

```text
VERILATOR_SOC_QWEN25_FULL_PROGRAM_DIAG status=2 error_addr=0x0
cursor=0x1000002d80 fetched=708 processed=704 fetch_state=1
```

这表明当前 program sequencer、事件表或软件命令流仍依赖 8-slot 的完成/回收节奏，简单增加
在途任务会触发协议错误，不能作为吞吐优化合入。实验镜像已废弃，RTL 恢复默认 8-slot；主线
10M～20M 周期遥测仍显示 Matrix PE 利用率约 96.4%～96.7%，所以当前短板仍是 DMA/MIF 请求
间空洞，后续应优化编译器跨任务预取和事件生命周期，而不是增加并发槽位。

## 32K KV 精度选择的实际 bandwidth 门禁（2026-09-20）

此前“改为 INT8 KV 或压缩后重算”的表述不够严格。现在使用
`soc/tools/qwen25_memory_roofline.py` 固化 Q25FUL2 的完整 token 读流量：W4 权重和静态 profile
为 `246,980,608 B`，位置零 trace 的固定非 KV 流量为 `18,542,736 B`，其余按 24 层、2 KV
head、64 元素/head 的历史读取计入。接口保持 100 MHz、64-bit，目标评估按全 token 90% 有效
带宽，而不是只看 MIF active 窗口。

| 32K KV 格式 | record/layer/token | token payload | 90% DDR 理论上限 | 达到 1.9 token/s 所需总线有效率 |
|---|---:|---:|---:|---:|
| 当前 INT16 | 512 B | 637.223 MiB | 1.0776 token/s | 158.69% |
| INT8 + K/V-head FP16 scale | 264 B | 451.223 MiB | 1.5217 token/s | 112.37% |
| KV4 + K/V-head FP16 scale | 136 B | 355.223 MiB | 1.9330 token/s | 88.46% |

32K 是容量上限，不等同于三轮 1024-token 验收时已填满 32K。用同一 roofline 脚本估算当前
INT16 KV 的具体上下文点：1K 历史 payload 为 **265.223 MiB**，90% 带宽理论上限 **2.5889
token/s**，达到 1.9 token/s 需总线有效率 **66.05%**；4K 历史为 **301.223 MiB**，上限
**2.2795 token/s**，需 **75.02%**；32K 历史则为 **637.223 MiB**，上限降至 **1.0776
token/s**。因此应分别报告“实际对话长度下 1.9 token/s”和“填满 32K 后的 steady-state
decode”两个结果；前者在流量下界上仍有机会靠调度实现，后者在当前 INT16 KV 和 100 MHz/64-bit
DDR 下物理上达不到目标。当前 SoC 遥测的全窗口带宽利用率约 48.7%，尚低于 1K/4K 实际长度的
理论需求，也显示降低无请求空档仍是首要工作。

所以 **INT8 KV 仍不能实现 32K、1.9 token/s**；仅靠扩大任务表、预取深度或增加 PE 都无法弥补。
KV4 是保持当前接口时首个可进入目标区间的路径，但理论余量只有 1.7%，实现必须维持读写全双工、
消除 MIF 空档，并保持 Matrix PE 饱和。KV4 的编译器 ABI 已定义为 136 B 紧凑记录；QK 在每个
score 后合并 K scale，PV 必须在 Dynamic-A8 前将每个 probability 与对应 V scale 相乘，不能把
V scale 放到归约之后。若这条 KV4 数值合同不能通过长对话门禁，唯一诚实的性能路径是增加外部
带宽（更宽数据口或更高 DDR 时钟），而不是继续调整控制分支。

## Program Sequencer 的跳转语义与循环边界开销（2026-09-21）

当前 NPU 指令流不需要通用 `BRANCH` 指令。`CONTEXT_GUARD`、`CONTEXT_PATCH` 和
`CONTEXT_LOOP_BEGIN/END` 已覆盖 32K 可复用图所需的三类控制：跳过尚未产生的 KV 块、重定位
AREF/有效长度，以及重放固定的 128-token attention 块。Sequencer 内部仍必须保留受限的
cursor 回跳和 fast-skip；删除它们会迫使编译器为每个 position 展开完整指令图，或让 CPU 每个
token 改写指令，都会增加 DDR 流量和主机延迟。

需要单独关注的是，`CONTEXT_LOOP_END` 必须丢弃循环尾部的旧预取项，并等待旧 MIF burst 排空；
否则会把上一轮 command 混入下一轮。原实现还额外等待 `outstanding=0` 和 ACK 清空后才重新发起
下一轮 burst，形成不必要的控制气泡。现已在 `9a8ff6c` 中把顺序改为：旧 burst 排空后立即发起
下一轮 body 的 MIF 预取，随后才等待旧任务/ACK 清空，最后才允许从 FIFO 派发新 body。这样没有
放宽事件和 L1/KV 写槽的覆盖条件，只把取指延迟隐藏在计算排空期间；`make -C rtl
program-sequencer-test` 已通过。若后续仍需降低气泡，再评估双 scratch bank，不能直接放宽回跳
条件。


## 2026-09-21：DMA 快路径第三笔预取与边界选择

此前 DDR→L1 stream 只允许初始 burst 加两笔 look-ahead。对于仍在同一行、同一 source/destination
region 和同一 4 KiB 页内的连续搬运，第三笔预取本身是安全的，但旧控制器会等前一组数据完全写入
L1 后重新经过 `PREP/FAST_LIMITS/FAST_SELECT`，这段时间形成 MIF inter-request 空洞。现在
`npu_dma_datapath` 增加了三 burst 边界判定：只有三个完整 burst 都满足所有边界条件时才产生
`fast_prefetch_triple`；stream counter 扩为 3 bit，最多保存三笔 look-ahead 的请求计数。MIF
仍按 AXI ID 顺序返回，数据 FIFO 和 L1 写回路径没有扩宽，也没有放宽 region/page 检查。

stream 完成后不再使用固定的“至少有一笔预取”判断，而是按实际已发出的预取数分别选择“初始、
两 burst、三 burst”后的行尾条件。这同时修复了恰好在第二笔预取后到达行尾时可能多走一次
`PREP`、误报地址错误的边界问题。

验证结果：

* `make -C rtl/engines dma-engine OBJ_ROOT=.work/engine_verilator/dma-debug2` 通过，8 KiB
  DDR→L1 快路径数据逐字节校验通过；256-beat 请求仍保持 4 个连续 AR，测试周期为 3,167，
  16-beat 基线为 3,911，减少 744 cycle。
* `make -C rtl/engines dma-stream OBJ_ROOT=.work/engine_verilator/dma-debug2` 通过，错误拍
  drain、FIFO 回压和 L1 响应计数均保持原结果。

该修改只减少同一连续 DMA 任务的请求间控制气泡，尚未等价为完整 Qwen token 的收益；必须在带
DDR timing 的 SoC position-0 和包含 KV 写回的长上下文 workload 中重新采集 `mif_inter_request_idle`、
DDR 有效带宽和 Matrix/Complex active overlap 后，才能把收益纳入 token/s 预算。

## 2026-09-21：32K 长上下文启动门禁复核（历史状态）

本机重新运行 `soc.tools.qwen25_soc_32k_acceptance` 检查
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_v31/qwen25_static_full_q25ful2.bin`。
包头、`kv_capacity_tokens=32768`、可复用 command graph、`CONTEXT_PATCH/LOOP` 和 RTL
Online-Softmax/PV 检查均通过，但 manifest 仍为：

```text
structural_compile_only=true
whole_token_executable=false
release_sampling_executable=false
long_dialogue_executable=false
fail_closed_at=full_24_layer_cmodel_numeric_validation
```

该次复核报告 `.work/logs/qwen25_soc_q25ful2_v31_32k_semantic_gate_20260921_recheck.json`
返回 `ready=false`，当时不能启动长对话 SoC Chat。为确认阻塞不是前端路径问题，又直接调用同一
包的 CModel runner 运行多 position 探针；它可推进 position，但首个输出为 `38941`，与当前
预期序列不一致，说明完整 24 层数值图尚未通过。该探针日志为
`.work/logs/q25_v31_cmodel_dialogue_probe_20260921.log`。在生成并通过数值可执行包之前，任何
远端 SoC Chat 日志都不能作为语义或性能验收证据。

### 2026-09-21：Q25FUL2 首轮 CModel 通过与远端 SoC 长对话启动

随后使用同一 v31 包完成了 30 个 ChatML 前缀位置加 8 个生成位置的连续 CModel 运行，生成序列为
`108386, 0, 104139, 26232, 99663, 26939, 87026, 11319`，与该包的对照序列逐项一致。验证日志为
`.work/logs/q25_v31_cmodel_dialogue_full_20260921_1.log`，包内副本为
`dialogue-validation-v31-20260921.log`。据此将包提升为可执行 whole-token 阶段；包 SHA-256 为
`072b02b612af9c4d2ee946cfd1459eef6cbfc6d804f210aa6987d0abd3ebd347`，在 100 MHz 模型周期下
首轮连续运行的估算为 **38,350,738 cycles/token、2.6075 token/s**。该数值是 CModel 量化路径
的基线，不代表 DDR SoC 实测；manifest 仍保留 `release_sampling_executable=false`，所以完整
开放采样语义门禁尚未宣称通过。

为避免使用旧 SoC 仿真器，已将当前 `rtl/`、`soc/` 和 Q25FUL2 前端源码同步到
`ua437-tcp-relay:/media/proj_tmp/Transformer_NPU`，并用远端 `/usr/bin/riscv64-unknown-elf-gcc`
和 Verilator `-O3 --threads 32 -j32` 重建
`.work/soc_qwen25_interactive_obj/Vtb_npu_rv64_soc_chat`。三轮中文长对话已经在远端后台启动，
当前日志为：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921.log
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921.stdout
```

另有一个 `max-new-tokens=1` 的短路径对照在后台运行：
`.work/logs/qwen25_soc_q25ful2_v31_short_remote_20260921.log`。两项均启用 DDR timing 模型；
在收到 `SOC_QWEN25_CHAT_TURN_END` 前，不把启动信息当作推理完成证据。

静态 command graph 的 DDR 流量审计结果保存在
`.work/logs/q25_v31_ddr_static_20260921.json`：单 token 外部 DMA 为 `265,625,536` bytes，
其中权重 `246,980,608` bytes，静态区间重读仅 `2,944` bytes（约 `0.0011%`）。因此当前优化
重点不是消除已不存在的大块重复权重读取，而是让 DMA burst、MIF 请求和 Matrix/Complex 运算
重叠；若实测 `mif_inter_request_idle` 仍高，优先合并相邻 tile 的可连续搬运并前移下一窗口
预取，不能仅继续增加 PE 数量。

### 2026-09-21：Q25FUL2 远端三轮 SoC 长对话运行状态与带宽结论

完成当前 RTL/编译器同步后，使用远端 `/usr/bin/riscv64-unknown-elf-gcc`、Verilator
`-O3 -j32 --threads 32` 构建交互仿真器，并在 DDR timing model 开启的条件下后台启动三轮中文
对话。运行日志为：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921.log
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921.stdout
```

启动输入包含 46 个首轮 ChatML token，程序会逐 token 完成 24 层计算后才开始生成文本；因此
首个可见 token 前的仿真时间明显长于单 position 回归。当前日志已经通过 `Q25FUL2` 的
32K graph、DDR model 和输入协议门禁，但在出现 `SOC_QWEN25_CHAT_TURN_END` 之前不计为语言
正确性或性能通过。重复的 `READY`/`TURN_BEGIN` 行是 SoC UART 镜像的控制行，前端按行号去重，
不会重复提交 token。

本机 CModel 的完整 30-token 前缀加 8-token 生成序列已通过，连续运行基线为
`38,350,738 cycles/token`（100 MHz 等效 `2.6075 token/s`）。但 Q25FUL2 当前仍使用
INT16 KV：在 32K 上下文和 64-bit/100 MHz DDR 下，完整 token 理论读流量约 `637.223 MiB`，
90% 有效带宽上限约 `1.0776 token/s`。这意味着仅靠 DMA 排队、指令预取或增加 PE 不能达到
1.9 token/s；完成 SoC 语义门禁后，应优先落地 KV4（或更宽/更高频 DDR），同时保持 KV 读写
全双工，并以 `mif_inter_request_idle`、DDR 有效带宽和 Matrix/Complex overlap 作为回归门禁。

### 2026-09-21：远端 32K SoC Chat 实际进度与当前优化边界

为避免把结构检查误当成语言验收，远端重新使用带 DDR timing 的交互仿真器，并显式将
`--progress-cycles` 设为 `1,000,000`。当前后台任务使用 Q25FUL2 v31、`--max-context-tokens
32768`、三轮中文输入和每轮最多 341 个新 token：

```text
ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/logs/
  qwen25_soc_q25ful2_v31_three_turn_remote_20260921_r3.log
ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/logs/
  qwen25_soc_q25ful2_v31_three_turn_remote_20260921_r3.stdout
```

首个百万周期检查点为 `119.894 s` 主机时间，已接受 521 条命令、完成 186 个 DMA、217 个
Matrix、108 个 Complex 任务；Matrix 活跃窗口内 PE 槽位 `109312/109312`，NPU 总活跃度为
`949651/1000000`。此时没有 `program_error_status`，也没有 DDR/AXI 错误。由于单个完整
token 需要多个百万周期窗口，日志必须出现 `SOC_QWEN25_CHAT_TOKEN`、`SOC_QWEN25_CHAT_TURN_END`
和最终退出标志后，才可判定语言正确性和 token/s；运行期间不提前宣称通过。

该检查点还暴露出优化优先级：Matrix PE 并非当前短板，DMA 活跃约 `892705` 周期，而 MIF
有效窗口只有 `94131` 周期，`mif_inter_request_idle=827653`。因此下一轮应先针对可连续
搬运的 DMA burst 和请求间空洞做调度优化；不能通过盲目增加 PE 掩盖外存供给问题。由于 32K
INT16 KV 的带宽下限仍低于 1.9 token/s，任何调度优化都必须与 KV4/压缩 KV 方案分开计量，避免
把 host 仿真耗时下降误认为真实 DDR token/s 提升。

### 2026-09-21：普通投影权重四面板批量搬运候选

在上述 r3 遥测中，`program_outstanding=8` 长时间保持满载，但每个普通 Q/K/V、Gate/Up
投影仍由多个小权重 DMA 交接组成。Matrix 的 ACCUM 依赖链不能并行打乱，适合做的是减少
搬运任务边界，而不是增加 PE。编译器候选将连续的四个 7 KiB W4 panel 合并为一个 28 KiB
`COPY_1D`，并使用两个 28 KiB 的 L1 槽位交替复用：

```text
slot0: 0x16000 .. 0x1d000   （位于 resident profile 之前）
slot1: 0x43000 .. 0x4a000   （位于 profile_alt 之后）
```

每个 panel 的子地址仍由编译器写入 MQR4 指令，Matrix ABI、W4 code/zp、A8 scale 和
1 MiB L1 上限均不变；slot 重用等待前一轮最后一个 ACCUM 完成，因而不覆盖仍在计算的数据。
对 18-panel 合成图，批次数从 9 降到 5，测试不再出现独立 panel DMA；远端
`test_qwen25_static_full_token` 的 19 项和本机 20 项均通过。候选源码尚未替换正在运行的
v31 包，需待 v32 包导出后再做 CModel 数值回归和带 DDR 的 position/长对话遥测。

按已导出的 v31 全图统计，普通投影的批量 DMA 当前共有 8,832 条：`gate_proj`、`up_proj`
各 3,648 条，`q_proj`、`o_proj` 各 672 条，`k_proj`、`v_proj` 各 96 条。四面板候选预计
减少到 4,416 条，DDR 字节数不变；这项收益主要来自事件/描述符和 DMA 请求间隔缩短，不能
等同于 DDR 带宽增加，也不能替代 KV4 对 32K 带宽下限的解决。

当前 r3 在 8,000,000 周期的最新检查点为：

| 指标 | 值 |
|---|---:|
| DMA / Matrix / Complex 活跃周期 | 6,002,924 / 2,734,327 / 1,725,699 |
| MIF active / inter-request idle | 2,245,384 / 5,678,951 |
| Matrix PE 槽位 | 1,196,288 / 1,196,288（100%） |
| DMA–Matrix overlap | 2,300,274 |
| DDR AXI read beats / AR stall | 2,113,003 / 29 |
| program error / outstanding | 0 / 8 |

这进一步确认当前空档来自任务/搬运请求组织，而不是 Matrix PE 在计算窗口内停顿；同时
`mif_ar_stall` 很低，不能把提高 AXI outstanding 当作主要修复。v31 长对话仍未出现
`SOC_QWEN25_CHAT_TOKEN`，因此上述仅是运行中遥测，不构成功能或性能验收。

### 2026-09-21：八面板候选的回归结论

随后把普通投影的合并粒度从四个 panel 扩展为八个 panel（单次 `COPY_1D` 为 56 KiB），
仍使用两个 L1 槽位并保持原 MQR4 指令 ABI。结构测试通过，导出器也能生成 72,887 条命令的
32K reusable graph；但使用最新 CModel runner 做首个 token 数值回归时，在首个 q_proj 的
MQR4 tile 执行处返回 `BAD_DESC`，尚未通过端到端数值门禁。因此该候选没有进入 SoC，已回退
到四面板实现。这个结果说明减少 DMA 描述符数量必须同时验证 tiled-MQR4 的 profile/state
生命周期，不能只依据结构命令数判断收益；后续重新设计时先补充 CModel 的 descriptor
生命周期检查，再评估更大批量。

### 2026-09-21：四面板 v34 长上下文数值门禁

回退到四面板后重新导出了 `qwen25_static_full_q25ful2_32k_v34`。该包包含 75,119 条
命令，单个 position 的 CModel 周期约为 `39,040,703`（100 MHz 等效约 `2.56 token/s`），
但 manifest 将它标记为 `whole_token_executable=false`，并在
`full_24_layer_cmodel_numeric_validation` 处 fail-closed。远端完整的 30-token ChatML 前缀
加 8-token 生成序列日志为：

```text
.work/logs/q25ful2_v34_cmodel_validation_20260921.log
```

生成 token 为：

```text
108386, 0, 104139, 86119, 85106, 100364, 101037, 11319
```

其中首三个 token 与已验证基线一致，但第 4--7 个 token 与基线
`26232, 99663, 26939, 87026` 不一致。因此 v34 没有被提升为部署包，也没有用它启动新的
SoC Chat；后台 SoC 仍使用 manifest 标记 `whole_token_executable=true` 的 v31 包。这个结果
同时说明：当前四面板搬运在结构上可生成、在单 token 周期上接近目标，但必须先统一最新
CModel/编译器的数值合同，再讨论把它用于 32K SoC 语言验收。

### 2026-09-21：v31 长对话后台状态与任务槽位实验

在 v31 的 32K Q25FUL2 包完成 CModel 的 30-token ChatML 前缀加 8-token 生成数值门禁后，远端继续
保持带 DDR timing 的三轮中文 SoC Chat 后台运行。当前日志为：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921_r3.log
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921_r3.stdout
```

截至 `sim_cycles=61,000,000`，遥测为 `accepted=51,168`、`program_error_status=0`、
`program_outstanding=8`、`task_occupancy=8`。Matrix 活跃 PE 槽位为
`9,469,184/9,469,184`（100%），NPU 总活跃度为 `60,485,152/61,000,000`（99.16%）。MIF
有效窗口为 `19,449,423` 周期，而请求间空闲为 `41,438,900` 周期（约 68.1%）；AXI
`mif_ar_stall=29`。这再次把短板定位在任务边界和 DMA 请求供给，而不是 PE 或 AXI 地址通道。
日志截至该检查点仍没有 `SOC_QWEN25_CHAT_TOKEN`、`SOC_QWEN25_CHAT_TURN_END` 或最终退出标记，
所以不能把它宣称为 SoC 语言/性能通过；进程继续由远端后台保留。

为验证 `WAIT_SLOT` 是否适合直接扩大窗口，额外构建了 SoC 级 `TASK_SLOTS=16` 的隔离仿真器，
保持 8 槽位默认设计和同一 v31 包不变。该候选在后台仿真阶段迟迟不能产生 UART `READY`，仅持续
高负载运行，未取得可比较的 token 或吞吐数据，随后停止并删除隔离进程。因此没有把槽位扩大作为
RTL 优化合入。当前应继续从可连续 DMA 合并、任务依赖边界和 KV 流量压缩入手；32K INT16 KV
的外存字节下界仍然独立限制 SoC token/s，不能用主机仿真加速代替真实 DDR 带宽优化。

### 2026-09-21：v31 后台长跑与四面板复导复核

后台任务仍保持运行，最新遥测检查点为 `sim_cycles=74,000,000`、`accepted=62,327`、
`program_error_status=0`、`program_outstanding=8`、`task_occupancy=8`。Matrix 窗口内
PE 槽位为 `11,521,280/11,521,280`（100%），NPU 总活跃度为
`73,383,681/74,000,000`（99.17%）；MIF 有效窗口为 `23,750,415` 周期，请求间空闲
为 `50,020,194` 周期（约 67.6%），`mif_ar_stall=29`。截至该检查点仍没有
`SOC_QWEN25_CHAT_TOKEN`、`SOC_QWEN25_CHAT_TURN_END`、FAIL 或 TIMEOUT 标记，因此长对话
语言验收尚未完成。日志路径保持不变：

```text
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921_r3.log
/media/proj_tmp/Transformer_NPU/.work/logs/qwen25_soc_q25ful2_v31_three_turn_remote_20260921_r3.stdout
```

随后在远端按当前四面板编译器重新导出独立 v35 目录。其结果与已判负的 v34 完全相同：
包 SHA-256 为 `e7211b9f…`、命令数为 `75,119`，且 `whole_token_executable=false`；没有重新
启动 SoC，也已删除该无效大包，避免误用。四面板候选仍需先修复 CModel 第 3 个生成位置的
数值偏差，不能作为当前性能基线。

### 2026-09-21：四面板候选从默认导出路径撤回

四面板候选虽然减少了 DMA 描述符数量，但 v34 的 CModel 生成序列在第 4 个生成位置开始偏离
已验证的 v31 基线，不能继续作为默认导出路径。编译器常量
`MQR4_WEIGHT_BATCH_PANELS` 已恢复为 **2**，并恢复四个 14 KiB 的双槽位地址；这样默认导出
重新与 v31 的已验证 MQR4 L1 生命周期一致。注释明确保留四面板作为待修复实验，避免后续
误把结构测试通过当作数值验证通过。

远端回归使用 `/home/yusen/.opt/qwen25-venv/bin/python3` 执行：

```text
compiler/tests/test_qwen25_static_full_token.py     20 tests: OK
test_qwen25_dma_parameter_merge.py                  2 tests: OK
```

这次修改是导出安全性修复，不宣称吞吐提升；四面板要重新进入性能实验，必须先通过完整
CModel 多 position 数值门禁，再启动 SoC 长对话。

### 2026-09-21：按 L1 环槽释放点提前预取权重

后台 v31 SoC 长跑在 `sim_cycles=82,000,000` 的遥测为：NPU 总活跃度
`81,325,362/82,000,000`（99.18%），Matrix PE 槽位
`14,226,432/14,226,432`（100%），而 MIF 有效窗口仅为 `26,784,567` 周期，请求间空闲
`55,107,396` 周期（67.2%）；`mif_ar_stall=29`、`mif_r_backpressure=34,150`。因此 AXI
读通道没有饱和，当前空档主要来自 DMA 请求没有及时进入可运行状态。

检查普通投影的两面板批量预取后发现，四个 L1 权重槽位中，批次 2/3 原先仍分别等待
`accum_1/accum_3`，即使它们要写入从未使用过的第三、第四槽位；批次 4 以后也按固定的
“前两批”等待，而不是等待同一环槽上一次使用的最后一个 ACCUM。编译器现改为按环槽释放点
建立依赖：首次经过槽位 2/3 时仅保持 profile 依赖，复用槽位时等待该槽位上一次批次的最后
一个 ACCUM。这样不改变 W4 数据、MQR4 ABI 或 L1 容量，只把可安全并行的 DDR COPY_1D 提前。

修改文件为 `compiler/tvm_backend/qwen25_static_full_token.py`，对应的依赖单测更新在
`compiler/tests/test_qwen25_static_full_token.py`。远端使用
`/home/yusen/.opt/qwen25-venv/bin/python3` 执行 20 项测试全部通过；该改动已提交为后续
待数值门禁的优化候选。隔离导出和 CModel 多位置回归完成前，不把它替换为后台 SoC 包，也不
宣称 token/s 提升。

### 2026-09-21：环槽提前预取候选数值门禁失败

隔离导出目录
`qwen25_static_full_q25ful2_32k_ring4_20260921` 使用上述环槽释放点依赖生成，随后运行完整
CModel 多位置序列。候选在第 2 个位置即输出 `18493`，而已验证的 v31 两面板基线输出为
`16`；因此该改动引入了 MQR4/L1 生命周期失配，不能作为性能优化合入。候选 CModel 日志为：

```text
.work/logs/q25_ring4_cmodel_validation_20260921.log
```

源码已恢复到 commit `84ab79e` 验证过的两面板依赖，失败候选包和进程均不再用于 SoC。这个
反例说明仅按 DMA 写入槽位推断释放点是不充分的，MQR4 的 descriptor、profile/state snapshot
和 ordered command 顺序仍共同约束 panel 生命周期；后续必须先在 CModel 中建立逐 panel 的
读写区间检查，再尝试缩短依赖。

截至同一后台任务的 `sim_cycles=90,000,000` 检查点，SoC 仍没有
`SOC_QWEN25_CHAT_TOKEN` 或轮次结束标记，但 `program_error_status=0`、`program_outstanding=8`
保持正常。遥测为 NPU 活跃 `89,261,093/90,000,000`（99.18%）、Matrix PE
`26,132,480/26,132,480`（100%）、MIF active `33,450,047`、请求间 idle `56,428,175`，
AXI 读 beat `31,558,422`，`mif_ar_stall=29`。读流量约 252.5 MB/0.9 s，MIF 有效比例仍
只有 37.2%；这是运行中的带宽利用率诊断，不是 token/s 验收值。只有出现 token/turn marker
后，才能用完整输出时间计算首 token及三轮平均吞吐。

### 2026-09-21：MIF 读写全双工仲裁修复

继续检查 RTL 后确认，`npu_axi_mif_master` 已经有一个独立的 AXI 写上下文，但
`req_ready_o` 仍使用 `!write_active_q && !write_response_pending_q` 作为整个读环的门控。
因此只要 DMA 写回的 AW/W 尚未收到 B 响应，下一条 DDR 读 burst 就会被阻塞；这与设计中
“写回同时预取下一组权重/KV”的目标不一致，也会把 MIF 的请求间空闲放大。

本轮将门控拆开：读请求只受 `READ_OUTSTANDING` 和地址/页边界约束，允许在一个写上下文
有效或等待 B 响应时继续填充有序读环；第二个写请求仍被拒绝，保证写上下文和响应端口的
所有权不变。修改文件为 `rtl/memory/npu_axi_mif_master.sv`，未改变 AXI R 响应顺序、写响应
优先级或 L1 接口时序。

本机 `make -C rtl mif-read-lookahead-test` 已通过：

```text
TB_MIF_READ_LOOKAHEAD_PASS ar=9 ordered_r=16 write=1
```

该回归覆盖 8-entry 有序读环、写回重叠和响应顺序；完整 SoC 长跑仍需在远端重编译后
取得新的 token/轮次标记，不能仅凭 RTL 单测宣称吞吐提升。当前后台 v31 任务的最新状态
为 `sim_cycles=96,000,000`、`program_completed=79,103`，仍无
`SOC_QWEN25_CHAT_TOKEN`/`TURN_END`；它已完成一份 command graph 后停在 CPU 程序状态读取
路径，说明交互前端/中断等待链路还需要单独修复，语言验收暂不通过。

### 2026-09-21：DONE 中断快速完成与累计计数检查修复

上一轮长跑完成首个 79,103-command graph 后，CPU 停在
`npu_soc_npu_irq_wait_program_count()` 的 `PROGRAM_STATUS` MMIO 读取，UART 没有收到首个
token。PLIC 已报告唯一的 `NPU_DRV_IRQ_DONE`，但状态读请求仍可能与同一 APB/NPU 响应路径
互相等待。平台层现在在 `DONE` 且无异常原因时使用 `irq_arm()` 保存的提交基线和本次
`expected_commands` 直接生成完成状态；异常或混合原因仍执行完整状态读取，保留错误诊断。
调用方继续执行既有 `PROGRAM_STATUS` W1C 清除，不改变粘滞状态寄存器语义。

同时修复 `qwen25_static_full_chat.c` 对累计提交计数的错误比较。原条件把累计
`submitted_count` 与当前 launch 的 `command_count` 比较，第二个 token 后总数必然更大；现在
只检查等待函数已验证的本次目标、错误位和 `completed_count == submitted_count`。这使 IRQ
快速路径可安全用于多 position 对话。

远端使用 `/media/proj_tmp/Transformer_NPU/.work/picolibc-toolchain`（而非缺少裸机头文件的
`/usr` 默认工具链）强制清理并重编译 `qwen25-interactive-software`，`-O3 -Werror` 编译和
ELF/ITCM 导出均通过。新的 Verilator SoC 构建在后台运行，完成后将使用同一 32K v31 包启动
独立长对话日志；旧 r3 进程保留用于对照，不作为验收结果。

### 2026-09-21：r4 重建后的早期遥测

新的 r4 仿真器使用上述 IRQ 修复和 32K v31 包运行到 `sim_cycles=3,000,000`；远端日志仍在后台持续增长。该点没有 token/turn 标记，属于首轮 46-token 输入图的中段，不能作为语言验收结果。遥测显示：NPU 活跃度 `2,932,990/3,000,000=97.77%`，Matrix PE 槽位 `484,864/484,864=100%`；DMA 活跃 `2,096,130`，Complex 活跃 `774,093`。MIF 有效 `797,650` 周期（26.59%），请求间空闲 `2,155,417` 周期（71.85%），AXI 读 `3,642` 请求、`749,473` beats，`mif_ar_stall=29`。因此当前不是 PE 空转或 AXI 地址通道饱和，而是 DMA 计算/搬运阶段之间仍有较长的无请求窗口；后续应以 MIF 请求间空闲和 `dma_l1_stalls` 的变化验证调度优化，避免只增加 PE 数量。

r4 在该检查点 `program_error_status=0`、`program_outstanding=8`，中断链路未报告异常；首个 graph 完成后才能确认新的 DONE 快速路径是否让 UART token 正常流出。

### 2026-09-21：降低状态回退轮询对 NPU/APB 的干扰

r4 早期 PC 多次落在 `npu_drv_program_status()`，而程序尚未产生 DONE/ERROR；原回退逻辑会在每次循环立即进行状态 MMIO，实际没有形成稀疏探测。平台层现在先执行 WFI，只有在同一 IRQ ticket 连续 16,777,216 次唤醒后才进行一次状态读取；一旦 IRQ 序列变化仍立即处理 DONE/ERROR。这样正常完成路径只依赖粘滞 PLIC 原因和已验证的提交基线，丢失中断时仍保留有界回退，不会让 CPU 反复占用 NPU 状态响应通道。

该修改只涉及 SoC 裸机等待策略，不改变 NPU 指令或状态寄存器 ABI；将与前一轮累计计数修复一起在新的 r5 远端仿真器中验证。

### 2026-09-21：将 MIF 读并发度开放为 SoC 仿真参数

为验证 DDR 首字延迟对吞吐的影响，`npu_single_core_top`、SoC 集成顶层和
`tb_npu_rv64_soc_chat` 新增 `MIF_READ_OUTSTANDING`（默认 8）以及 DMA 在程序流等待时的
窗口参数（默认 4）。默认值与原有 RTL 行为完全一致；性能实验可通过
`SOC_CHAT_TOP_PARAMS='-GNPU_MIF_READ_OUTSTANDING=16 -GNPU_MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS=8'`
构建独立仿真对象，不改变指令 ABI 或软件包格式。

在相同 32K v31 包的 1M-cycle 短窗口中，16-entry 变体的请求数、AXI beat 数、MIF active
和各单元计数与 8-entry 基线一致，尚未观察到收益，因此没有修改默认配置，也没有把该实验
宣称为吞吐提升。该参数化保留为后续真实 DDR 时序或更长 burst 配置的可复现实验入口。

### 2026-09-21：32K v31 SoC 长跑的 DMA 木桶定位

远端后台任务继续使用
`qwen25_soc_q25ful2_v31_three_turn_irqfix_remote_20260921.log`，在
`sim_cycles=23,000,000` 时仍处于首个 token 的 79,535-command graph 内，尚未产生 UART
`TOKEN` 标记，因此本点不是语言验收结果。遥测为：NPU active `22,778,037/23,000,000`
（99.03%），Matrix PE 槽位 `3,555,328/3,555,328`（100%），DMA active `16,560,282`，
Matrix active `8,767,134`，Complex active `5,755,339`；MIF active `7,243,467`，请求间
idle `15,695,184`，AXI read `6,820,839` beats，`mif_ar_stall=29`。这说明 AXI 地址通道
没有饱和，PE 也没有因阵列规模不足而空转，主要空洞来自 DMA 内部 L1 变换与外部读流共享
同一 DMA 引擎。

对 v31 静态图的分类统计为：DDR→L1 DMA 12,190 条，L1→L1 的 SPLIT/PACK/TRANSPOSE/COPY
6,672 条，L1→DDR 写回 24 条；外部区间重复读只有 2,944 bytes。下一步性能优化应优先考虑
内部变换与 DDR stream 的双通道/流水化，或编译器把可静态布局的变换前移，不能继续通过增加
Matrix PE 或重复预取来解决。

### 2026-09-22：descriptor 常驻缓存的收益边界

对当前 Q25FUL2 32K v31 包的 `full-token.structure.npuasm.json` 和 `manifest.json` 做静态审计：
单个 token 图包含 264 个外部 descriptor，指针全部唯一且 256-byte 对齐，descriptor 总大小为
67,584 B；同一图的 DDR→L1 外部 DMA 传输为 265,625,536 B，连同程序和 descriptor 读取的预测总量
为 266,965,680 B。descriptor 只占约 0.025%，所以减少重复 descriptor fetch 的主要收益是
减少 264 次小 burst 的 MIF 仲裁、首字延迟和请求间空洞，而不是降低 DDR 字节总量。

RTL 已在 `npu_external_desc_loader` 增加 512 项跨 token 直接映射缓存：首个 token 将 264 条
记录装入，后续重放命中缓存并绕过 descriptor MIF；payload/tag 不再在 reset 时逐项清零，只复位
valid 位，以免约 1 Mbit 存储形成复位扇出。`make -C rtl external-desc-integration-test` 已通过。
该缓存不会改变 128-bit 指令 ABI，也不会替代 DMA/L1 变换流水或 KV 流量优化；1.2 token/s 必须
以启用 DDR timing 的 SoC 完整 token 日志验收。

当前启用 DDR timing 的本机首 token probe 日志为
`.work/logs/qwen25_soc_desc_cache_20260922.log`。在 `50,000,000` 个 SoC 周期检查点，
程序已提交 42,154/79,535 条命令，尚未产生 token。NPU 活跃度为 `49,571,192/50,000,000`
（99.14%），Matrix PE 槽位为 `7,803,136/7,803,136`（100%）；MIF active 为 `15,928,151`，
请求间 idle 为 `33,992,037`，有效窗口比例约 31.9%，DMA-L1 stall 为 `253,063`。因此该点
只能定位流水短板，不能作为 token/s 通过结果；按命令进度粗略外推首 token 可能接近
`90M` 周期，须等待 `SOC_QWEN25_CHAT_TOKEN/PASS` 后再计算真实值。一个 `max-new-tokens=2`
的 probe 已排队，专门测量第二 token 对 descriptor cache 的命中收益。

## 2026-09-29：真实 ChatML prefill 的 DDR 与计算阶段占比

远端继续运行未缓存的 32K Q25FUL2 v31 SoC 对话，使用完整 ChatML“你好”输入、DDR timing
模型和 2-thread Verilator。`sim_cycles=3.3e9` 时固件刚报告
`SOC_QWEN25_CHAT_INPUT_READY index=19`，还没有任何生成 token；因此这是 prefill 中途遥测，
不是完整首 token 或语言正确性结果。日志为
`.work/logs/qwen25_soc_nihao_uncached_20260926.sim.log`，UART 过滤输出为
`.work/logs/qwen25_soc_nihao_uncached_20260926.stdout`。

该检查点累计读取 `638,028,543` 个 64-bit AXI beat，即约 `5.10 GB`；MIF active 为
`675,987,459` 周期（20.48%），request 间 idle 为 `2,620,221,565` 周期（79.40%）。按
120 MHz 换算，已观测 DDR 读流约 `186 MB/s`。Matrix、Complex、DMA 活动周期分别为
`745,897,253`（22.60%）、`1,922,536,162`（58.26%）和 `1,302,441,372`（39.47%）；PE
在 Matrix compute window 内为 `563,584,768 / 563,584,768` 槽位（100%），但该窗口只占总周期
约 4.27%。因此“PE 工作时满利用”与“端到端计算资源占空比很低”同时成立，现有数据不支持
直接增加 PE。

从结构上看，Q25FUL2 可复用命令图中的 MQR4 descriptor 将 `rows_o` 固定校验为 1；在 prompt
阶段每个输入位置都重放一遍模型图，并再次流过约 267 MB 的权重。达到 1.5 position/s 在
120 MHz 下要求平均不超过约 80 M 周期/position，对应至少约 400 MB/s 的模型权重流量；本检查点
约为 165–174 M 周期/position、186 MB/s。单纯提升 MIF 并发深度未必有效，因为此前 8→16
outstanding 短测请求与 beat 数完全相同。优化方向因此分成两条可测路径：先用跨层 Q 权重预取
候选做同包周期 A/B，测量 Complex 尾部是否能隐藏更多 DMA；若收益不足，再扩展 MQR4 的多行
累加/输出语义，使多个 prompt positions 共享一次 W4 权重读取。后一项涉及 descriptor、累加状态、
KV 更新和编译器图，不是改一个 `rows` 字段就能实现。

当前 `host_wall_seconds=182,437.776` 对应约 50.7 小时仿真器墙钟时间。SoC 结果尚未达到
1.5 token/s，也尚无“你好”生成 token 可与同包 CModel 对照；该后台任务继续运行，不能把这个
中途检查点记成首 token 通过。

### 2026-09-29：MQR4 有界多行执行原型

针对“每个 prompt position 重读同一份 W4 权重”的结构性成本，增加 MQR4 descriptor v4，允许
2–4 条独立 activation row 共用当前已装入 L1 的 weight/profile panel。每一行有独立的 A8 codes、
M4TS state、wide accumulator、shift、summary 与 output scale；`DYNAMIC_A8` 按行发单行命令生成
动态 scale，矩阵 v4 控制器再用固定隐式行步幅执行同一 panel。FINAL 结果按 `[row,N]` 连续放置，
整批只发一条 DDR output DMA。该原型要求 N 可按 4 对齐且 wide accumulator 全驻留 L1，暂不允许
批量 wide spill。

编译器 lowerer 已能生成此 v4 batch fragment；默认 `batch_rows=1` 保持原 descriptor v3 图不变。
远端 `test_awq_w4a8_lowering` 与 `test_npu_assembler` 共 73 项通过；CModel 全套 44 项通过；
Verilator 的 MQR4 group pipeline、profile stream 与 descriptor decode 测试通过，驱动测试也通过。
这验证了行隔离、descriptor 步幅和汇编字段合同，但尚未把 batch fragment 接入 Q25FUL2 完整
Transformer prefill 图，也没有减少现行对话包的 DDR 权重读取或测得 token/s 提升。因此当前
1.5 position/s 目标仍未通过；下一步必须把同层 Linear 批处理与 causal attention/KV 写入排序
整合进编译器的 position graph，并以真实 ChatML prefill 的 DDR timing SoC trace 验证权重只读一次。

### 2026-09-29：MIF 空洞与候选 SoC 地址故障复核

另启动未修改模型图的 32K v31 全 ChatML “你好”+DDR timing 基线，2-thread Verilator 在
200M sim cycles 检查点仍未输出首 token。计数为 MIF active `71,876,609`、no-request idle
`127,778,765`（63.9%），64-bit read beat `67,832,734`（约 542.7 MB），AR stall 仅 93，
first-R wait `2,353,941`。DMA active 为 `139,535,201` 周期，Matrix active 为 `79,383,667`；
PE 在 `14,940,800` 周期计算窗口中占满 `59,763,200/59,763,200` 槽位，DMA-Matrix 重叠
`66,504,662` 周期。由此全局 DDR 字节利用率约 33.9%，而 MIF 忙碌时读 beat 密度接近满速；
下一优化点仍是让 DMA/MIF 请求连续供给，并把 DMA active 的本地变换阶段按 opcode 拆分统计，
目前没有证据支持增加 PE 数或 MIF outstanding。

同日的 attention chunk32 与跨层 Q prefetch 候选均能在 CModel 检查数值/周期，但 SoC 在第二
个 position 早期因非法 MIF 地址退出（exit=2）；两次报告均为 `status=4, fetched=16,
processed=8`，故不能引用其 CModel 周期变化作为 SoC 性能收益。基线与候选日志分别为
`.work/logs/qwen25_soc_nihao_mif_idle_20260929.sim.log`、
`.work/logs/qwen25_soc_nihao_chunk32_20260929.sim.log` 和
`.work/logs/qwen25_soc_nihao_prefetch_candidate_20260929.sim.log`。MQR4 v4 批行虽通过片段级
验证，尚未进入完整 Transformer prefill 图；1.5 token/s 仍未达成。

### 2026-09-29：SoC 性能验收目标调整为 100 MHz 下 2 token/s

当前 SoC 目标统一为：开启 DDR 时序仿真，以 **100 MHz 等效频率至少输出 2 个完整文字 token/s**；
即稳态平均每个输出 token 不超过 **50 M SoC cycles**。验收以实际 SoC chat UART 输出和完整
生成文字的计时为准，CModel、单 position、固定 KV 或仿真器 host wall time 均不能替代。RTL
同时必须能在 `xc7a200tfbg484-3` 上以 **120 MHz** 综合/实现，并确认 setup WNS 为正。

最新可解析的 DDR SoC opcode-profile 检查点为
`.work/logs/qwen25_soc_complex_opcode_profile_20260929.sim.log` 的 80 M-cycle 行：读回
`24,043,840` 个 64-bit beat，约 `192.35 MB`，按 100 MHz 折算平均约 `240.4 MB/s`。MIF active
为 `25,529,752/80,000,000` cycles（31.91%），no-request idle 为 `54,337,351` cycles
（67.92%），AR stall 仅 23 cycles；MIF 忙碌期间的读速率约 `754 MB/s`，接近 64-bit、100 MHz
接口的 `800 MB/s` 理论值。由此可见当下不是 DDR 数据通道持续跑不满，而是大量周期没有请求到达
MIF。若每个输出 token 需读取约 267 MB 权重，2 token/s 仅权重就要求约 `534 MB/s` 平均读带宽
（约为接口峰值的 66.8%，尚未计 KV、指令和输出）；当前检查点的平均流量不足以证明达标，且
它属于 prefill/profiling 检查点，不是稳态 decode token 计时。

同一检查点 Matrix PE 在 compute window 内为 `12,472,832/12,472,832` 槽位（100%），但
compute window 只占 `3,118,208/80,000,000` cycles（3.90%）。DMA-Matrix 同时活跃
`26,406,742` cycles，DMA 与 Matrix 的主要问题仍是任务/请求供给及算子间空泡，不支持仅因
DDR 平均流量偏低就增加 PE。新的 Complex online Softmax/PV 四 lane 流水候选已完成局部 RTL
周期回归；全 SoC DDR 对话运行及 XC7A200T 120 MHz Vivado 结果仍在等待，尚不能把算子局部收益
折算成整机 token/s。

这一阶段的门禁按顺序为：先以当前完整 SoC chat 完成至少两个连续输出 token，记录每 token
SoC 周期、DDR beats/bytes、MIF no-request 与各 MQR4 phase；再验证三轮长对话的累计完整文字
吞吐达到 2 token/s；并用同一 RTL 源码完成 120 MHz FPGA 综合/实现和正 setup WNS。若每 token
字节流量符合预算而周期仍超 50 M，继续优化 MQR4 profile/activation/final 与 Complex 的并行
调度；若 MIF 忙时速率高而 no-request 占比仍高，应修复静态指令/ DMA panel 的供给空泡，不再
盲目提高 outstanding 或 PE 数量。

### 2026-09-30：2 token/s 目标与 120 MHz 资源/时序复核

当前目标保持为 DDR timing SoC 在 100 MHz 等效频率下至少 2 个完整文字 token/s（平均不高于
50 M SoC cycles/token），并要求 `xc7a200tfbg484-3` 上 120 MHz 综合/实现时序为正。当前全 SoC
Verilator 运行 `.work/logs/qwen25_soc_vec4_three_turn_20260929.sim.log` 使用 32K KV、真实 46-token
ChatML 首轮输入和 DDR 时序模型。最新检查点为 `sim_cycles=100,000,000`，仿真主机累计耗时
5,593.206 秒；日志仍在 `INPUT_READY index=1`，没有输出 token，因此不能从该长对话结果报告
SoC token/s。该仿真仍在远端运行。

上一份完整 SoC post-synth 报告 `.work/vivado_soc_xc7a200t_120mhz_vec4_20260929/` 显示顶层
342,188 LUT（其中 23,644 LUTRAM）、363 RAMB36、500 DSP；Matrix/Vector 子层 165,987 LUT，
Complex 子层 80,487 LUT。Matrix/Vector 的主要逻辑热点是 direct-array controller 92,525 LUT
和 requant pipeline 69,172 LUT。该报告的 setup WNS 为 **-15.051 ns**，154,003 个 endpoint
失败；最差路径从 L1 response-count 寄存器到 Complex Dynamic-A8 `int_absmax_q`，逻辑 34 级、
数据延迟 22.857 ns（未布局估计中的 route delay 16.804 ns）。因此该版本既超出 XC7A200T 的 LUT
容量，也没有通过 120 MHz setup 检查。另一轮 `AreaOptimized_high` 综合仍在运行，尚无最终报告。

针对最差路径的八路 INT8 absmax 归约，RTL 已把串行最大值比较改成 8→4→2→1 的平衡树；每个
L1 beat 的输入/输出速率不变，数值合同不变。随后又把 INT8 scale 的 32×8 乘积与 RNE/饱和拆成
两个带弹性 valid/ready 的流水级，目标仍是每周期接收一个 L1 beat。远端 Complex engine
全量回归通过，最终 `tb_npu_complex_engine PASS`。

针对同一个 Complex 动态 A8 子模块的 XC7A200T speed-grade -3、8.333 ns out-of-context
综合结果如下；这是综合时序估计，不含布局布线，不能替代全 SoC implementation：

| 版本 | LUT | FF | WNS | setup 失败端点 | 最差路径 |
| --- | ---: | ---: | ---: | ---: | --- |
| 原串行 max 与 scale 输出 | 6,754 | 1,648 | -13.274 ns | 283 | pass1 receive 到 INT8 absmax，21.280 ns 数据延迟、35 个逻辑级 |
| 平衡 max tree | 6,702 | 1,641 | -5.211 ns | 239 | code multiplier 到输出 FIFO RAM，13.194 ns 数据延迟 |
| 平衡树 + 单级 scale 输出流水 | 6,742 | 1,741 | -4.557 ns | 219 | INT8 乘积到输出量化寄存器，12.739 ns 数据延迟 |
| 平衡树 + 乘积/RNE 两级拆分 | 6,942 | 2,082 | -3.173 ns | 111 | pass1 response beat index 到 INT8 absmax 寄存器，11.179 ns 数据延迟、17 个逻辑级 |

两级拆分把 multiplier 到输出量化寄存器的长路径移走，局部 WNS 再改善 1.384 ns，但该模块仍未
达到 120 MHz（WNS 为负），关键路径已经回到 pass1 absmax 更新。因此不能据此宣称 Complex 或
SoC 时序通过。该局部模块约 6.9k LUT；顶层之前的 342k LUT 结果仍超出器件容量，且 SoC
120 MHz WNS 为 -15.051 ns，必须继续拆解矩阵/L1 控制及高扇出路径。完整 chat 任务在远端运行约
约 100 分钟时仍未输出 token；随后到达上述 100 M-cycle 检查点。另有历史 profiler 进程继续占用
远端核，所以 host-wall 仿真速度不代表 100 MHz 硬件周期吞吐。

同日导出了一个独立的四批跨层 Q 权重预取实验包
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_prefetch4_32k/`，SHA-256
`8a26d1176a8fd05c031794b42cfe264bd17c46cbba8ba9402be2e5b6d099f701`。它使用两个额外的
14 KiB L1 窗口 `0xF2000..0xF5800` 和 `0xF6000..0xF9800`，仅用于跨层预取阶段，未更改默认包。
此前将四批候选与 9 月 21 日导出的 v31 包比较，并据此记录“第 3 个输入位置分叉”。该比较
不是同源实验：v31 使用旧版编译器图，而现在默认的两批导出同时包含后续 MQR4、attention 和
DMA 调度修改。因此 v31 的 token `16` 与候选 `18493` 不能归因于四批预取；旧结论撤回，不能据此
判定四批候选数值错误。

2026-09-30 使用当前相同编译器源、相同 AWQ 权重、32K KV 容量、128-token Attention chunk，重新
导出默认两批包与四批跨层 Q 预取包，并用同一个 CModel runner、同一 30-token ChatML“你好”前缀及
8 个生成 token 并行复测。37 个执行位置的输出文件逐位相同，覆盖完整 prompt 和 8 个自回归生成
token。两批平均 `38,458,367` cycles/position（范围 `38,456,978..38,460,002`）；四批平均
`38,529,299`（范围 `38,527,910..38,530,934`），多 `70,932` cycles，即慢约 `0.184%`。两边每位置
`delta_dma=35,550,832`、`delta_matrix_mac=17,224,520` 完全相同，所以四批预取既没有减少模型权重
搬运，也没有改善关键路径周期。旧差异确实是版本不一致导致；本轮同源结果不支持启用四批方案。
两批包 SHA-256 为 `862eca9694d70e5209a4522a2a6c583ace941d537903951ca70f1bb8c8d95947`，四批包为
`8a26d1176a8fd05c031794b42cfe264bd17c46cbba8ba9402be2e5b6d099f701`；输出日志分别位于各自包目录
内的 `p2-same-source-8gen.log` 和 `p4-same-source-8gen.log`。

这仍不是可部署 SoC 包：两份导出清单都保持
`fail_closed_at=full_24_layer_cmodel_numeric_validation`。当前两批生成序列与已验证 v31 的历史序列
在第 4 个生成 token 分叉，所以没有通过 promotion gate，也不能拿本轮包启动 SoC chat。这个对照
只证明两种调度对相同 CModel 数值一致，不证明模型语义正确；需要先把 current-source 输出与可信
CPU/Python reference 做 teacher-forced logits/首 token 对照，再生成允许 SoC 使用的验证包。短 prompt
还不能证明 32K KV 满载时高位 L1 暂存窗的生命周期安全。

尝试以两批 current-source 包启动 32-token DDR SoC chat 时，前端按设计在仿真启动前拒绝该包，原因
仍是上述 fail-closed 标志；stdout 记录在
`.work/logs/qwen25_soc_current2_ddr_32tok_20260930.stdout`，没有产生 SoC 仿真周期数据。远端 120 MHz
Vivado `AreaOptimized_high` 综合仍在执行，当前停留在 `npu_vector_controller` FSM 编码阶段，尚无
最终 utilization/timing 报告；因此本轮也不能宣称 XC7A200T 资源或 120 MHz 时序通过。

按两批 CModel 的 `38.458M` 平均周期/位置折算，100 MHz 理想上限约 `2.60` token/s；这是不包含 SoC
DDR 时序、CPU 调度和串口完整文字输出的模型周期值，不能作为 SoC 达到 2 token/s 的证据。现有
DDR SoC 长跑在 100M-cycle 检查点尚未生成首 token，且使用 v31 旧包；需待当前同源包完成数值检查
后再以它做长对话 DDR 复测。实现目标仍要求实际 SoC 完整文字输出平均不低于 2 token/s。

### 2026-09-30：短窗口 DMA/MIF 状态审计与目标收敛

当前验收目标明确为：开启 DDR 时序仿真、等效 100 MHz 下完整输出速度不低于 **2 个用户可见
token/s**；完整 SoC 针对 `xc7a200tfbg484-3` 的 FPGA 流程还必须在 **120 MHz（8.333 ns）**
约束下综合并实现正 setup slack，且 LUT 不超过器件容量。token/s 以 SoC 周期计数换算，UART
完整文字输出事件作为结束边界；单独的 CModel cycles/position 或仿真主机速度不能替代该验收。

为细分 DDR 无请求窗口，`tb_npu_rv64_soc_chat` 增加 DMA FSM 状态、DMA opcode 和源/目的地址空间
遥测。短窗口运行使用已验证格式的旧 v31 Q25FUL2 32K 包和当前 RTL，启用真实 DDR timing，运行
到 10M 周期上限；5M 周期检查点统计如下：

| 指标 | 5M 周期观测 |
| --- | ---: |
| MIF 有效周期 / 总周期 | 1,506,954 / 5,000,000（30.14%） |
| MIF 无请求周期 / 总周期 | 3,468,637 / 5,000,000（69.37%） |
| DMA 活跃周期 | 3,948,558（78.97%） |
| Matrix / Complex 活跃周期 | 1,805,652 / 824,755 |
| DMA 与 Matrix 同时活跃 | 1,519,635 |
| Matrix PE slot 占用 / 可用 slot | 773,888 / 773,888（计算窗口内 100%） |
| Matrix PE 计算窗口 / 总周期 | 193,472 / 5,000,000（3.87%） |
| MIF AXI read beats / AR stall | 1,417,729 / 23 |

按 DMA 状态空间统计，MIF 无请求且 DMA 活跃的周期中 L1→L1 为 2,379,949，DDR→L1 为 60,084，
L1→DDR 为 850。无请求时间主要集中在 L1→L1 数据路径；DMA FSM 的高占比状态包括
`ST_WRITE_RSP` 861,645、`ST_READ_RSP` 271,014、`ST_CONVERT` 287,128、`ST_WRITE_REQ`
287,178、`ST_ADVANCE` 287,830 和 `ST_PREP` 290,137 周期。此轮状态统计尚未按 opcode 与状态
交叉分桶，第二轮专门采集 opcode 分布；因此当前结论是“局部 DMA/L1 流程造成大块 MIF 空窗”，
不能把所有 L1→L1 时间都归因于可删除的格式转换。

受 10M 周期上限影响，该短跑在首个 prompt position 内超时，没有产生生成 token，不属于语义或
chat 失败结论。完整的 v31 SoC 长跑仍在后台，已推进到首轮输入 index 2，尚无 token 输出；它用于
确认长上下文行为，不能代表当前编译器产物。下一轮优化优先依据 opcode 交叉统计削减静态权重图
中的串行 L1 交接/变换，并令这些可预知操作与 DDR→L1 预取重叠；保留 MQR4 累加依赖和现有 8-PE
计算规模，除非更完整的计数证明 PE 阵列成为服务率瓶颈。

远端 SoC 120 MHz `AreaOptimized_high` Vivado 作业仍运行超过一天，日志停留在
`npu_vector_controller` FSM 编码，没有产生 utilization、timing 或 route 结果。该流程目标器件为
`xc7a200tfbg484-3`，脚本约束 LUT 上限 134,600，并在综合与布局布线后分别检查 120 MHz setup
slack；当前状态不等同于综合通过。短窗口仿真日志为
`.work/logs/qwen25_dma_state_audit.sim.log`，完整长跑日志为
`.work/logs/qwen25_soc_vec4_three_turn_20260929.sim.log`。

### 2026-09-30：对齐 L1 PACK/SPLIT 批量通路

DMA 单元原有的 byte-mode PACK/SPLIT 即使源、目的都在 L1，也逐字节执行读、转换和写；对齐的
整字节段因此没有利用已经存在的 64-bit L1 读写宽度。本次在 datapath 中增加受限快路径：仅当
PACK/SPLIT 两端均为 L1、段长度至少 8 字节且为 8 的倍数、段间距为 8 的倍数、当前源/目的地址
均对齐且传输类型相同、无需数值转换时，一次搬运一个 64-bit beat。非对齐、尾段和其他转换继续
走原 byte-mode 路径，维持原语义。

DMA 单元 Verilator 测试通过：同一组 4×16-byte、stride=24 的 PACK 中，对齐版本为 67 周期、8 次
L1 读；非对齐 fallback 为 211 周期、12 次 L1 读，数据逐字节一致，padding 未被覆盖。对齐 SPLIT
同样为 67 周期、8 次 L1 读，输出和行间 padding 检查通过。该用例局部延迟降低约 68.2%。

随后使用相同 v31 Q25FUL2 DDR 仿真输入，比较当前 RTL 与旧基线在相同 3M 仿真周期检查点的累计
计数。当前 SoC 仿真中完成的程序命令从 2,753 增至 3,413（+24.0%），Matrix done 从 1,645 增至
1,941（+18.0%），Matrix 计算窗口由 126,784 增至 163,200 周期，窗口内 PE slots 两边都是
100% 占用。MIF 有效周期由 1,075,316 增至 1,169,830（+8.8%），AXI read beats 由 1,012,681
增至 1,100,050（+8.6%），MIF 无请求周期由 1,902,284 降至 1,807,217（-5.0%）。DMA 活跃周期
反而由 2,406,122 降至 2,320,569，说明同周期完成更多图节点并不依赖让 DMA 长时间忙等。

MIF 无请求且 DMA 执行 L1→L1 操作的累计周期由 1,287,418 降至 1,103,407（-14.3%）；其中
PACK opcode 周期由 491,579 降至 175,315（-64.3%），SPLIT 由 353,456 降至 281,097（-20.5%）。
该短窗证实快路径命中了实际图中的 PACK/SPLIT，并使 SoC 每个固定周期窗口推进更多命令和矩阵
工作。因为两个检查点的工作进度不同，状态绝对值不是稳态 token/s；而且仿真仍在首个 prefill
位置内，不能据此宣称 2 token/s，也不能换算为硬件真实时间性能。

SoC A/B 日志保存在远端 `.work/logs/qwen25_dma_opcode_audit.sim.log`（旧基线）和
`.work/logs/qwen25_dmaopt_opcode_audit_4m.sim.log`（新 RTL，3M 检查点）；完整 DDR 长对话后台任务
使用当前 DMA RTL，输出在 `.work/logs/qwen25_soc_dmaopt_three_turn_20260930.stdout`，仿真遥测在
同名 `.sim.log`。新 RTL 仍需由正在进行的 XC7A200T 全核 120 MHz 流程验证 setup slack 与 LUT；该
Vivado 流程目前尚无结果，因此时序验收未完成。

### 2026-09-30：100M 周期区间的请求供给复核

重新用 `analyze_qwen25_ddr_traffic.py` 解析旧 `soc_qwen25_vec4_obj` 长跑的 100M→200M 周期区间，
而不是比较从启动累计的绝对数。该二进制使用 32K v31 包，早于对齐 PACK/SPLIT RTL 快路径；因此
它作为 DMA 优化前基线，不代表当前 DMA 候选。区间 DDR 返回 `38,623,114` 个 64-bit beat，理论
总带宽利用率为 **38.62%**；MIF active 为 `40,930,951/100,000,000` cycles，忙时 beat 密度为
**94.36%**。MIF no-request 占 `58.88%`，而 DMA-valid idle 与 program-valid idle 分别只有
`0.0845%`、`0.0118%`。无请求周期中，只有 DMA 活跃的 mask1 占 `33,365,094` cycles（区间的
33.37%）；Matrix 与 Complex 单独活跃的 mask2/mask4 分别占 `7.28%`、`11.31%`。所以本窗口的
首要问题是可用 DMA 控制器被 L1 本地转换占住，导致没有 DDR 请求可发；并非 MIF 忙时传输率不足、
MIF 等待 DMA-valid 请求，或指令取指供给不足。

Matrix compute window 占该区间 **8.06%**，窗口内 PE slots 为 `32,220,160/32,220,160`（100%）；
这说明阵列在获准计算时已饱和，却不能据此增加 PE，因为占主导的空档在 DMA/L1 请求供给。结合
3M 周期 A/B 中 PACK 与 SPLIT 快路径分别减少 64.3% 与 20.5% 的 opcode 周期，下一 RTL 候选应先
瞄准仍逐元素执行的 L1→L1 `TRANSPOSE_2D`，并保持旧路径对非对齐、非 INT16 或边界 tile 的回退。
该区间 A/B 还需在当前 DMA RTL 上重跑；完整长对话仍须等 UART token 和整轮 wall-cycle 计数，且
120 MHz 全 SoC 综合/实现报告尚未产出，故这些局部数据不构成 token/s 或 FPGA 时序通过。

同一轮另启动了完整 Q25FUL2 固定会话 SoC 验收，使用 32K 包、DDR timing 和 100 MHz 等效周期；
首轮包含 46 个输入 token、预期最多生成 61 个 token。10M-cycle 检查点仍在 prefill，没有输出
token，因此不计作速度结果。该窗口 MIF 有效 `4,395,320/10,000,000` cycles、无请求
`5,538,351` cycles；Matrix PE slots 在计算窗口内为 `2,175,744/2,175,744`（100%），但
compute window 仅占总周期 5.44%。DMA 活跃 7,650,764 cycles，其中 MIF 无请求且执行 L1→L1
DMA 为 3,078,373 cycles。DDR 忙时 beat 密度约 94.4%，但全窗口仅返回 4,138,173 个 beat。
这再次支持先削减 L1 本地搬运/格式变换占用并增加其与 DDR 预取重叠；不能仅凭 PE 饱和增加
阵列规模。UART 与遥测日志分别为
`.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout` 和同名 `.sim.log`，尚无 token/s
结论。

该完整会话随后推进到 20M 周期，仍处于首轮 prompt prefill，尚无 UART token。10M→20M 区间新增
DDR beat `4,051,748`（约 40.52% 理论 64-bit、100 MHz 带宽），MIF active `4,302,165` cycles，
no-request `5,678,291` cycles；其中 L1→L1 DMA `3,027,741` cycles。Matrix compute window 新增
`538,112` cycles（总周期的 5.38%），其 PE slot 仍为 100%。DDR AR stall 累计仍只有 23 cycles，
所以此窗口没有证据支持增加 PE 或扩大 DDR outstanding 深度；优先级仍是降低本地 L1 重排与复制，
并把 token/s 验收留给完整 UART 输出计时。当前 2 token/s 的硬门槛等价于完整可见输出间隔平均不
超过 50M SoC cycles；20M prefill 检查点不能用于声称达到目标。仿真主机累计耗时约 1,094 s，
这是远端 RTL 仿真速度，不等同于 100 MHz SoC 的实时时间。

同一长跑到 40M cycles 仍未出现首个 UART token。20M→40M 区间新增 DDR beat `8,628,496`，即
理论 64-bit 总线带宽的 **43.14%**；MIF active 增量 `9,160,253` cycles，忙时 beat 密度为
**94.19%**，AR stall 累计仍为 23。L1→L1 DMA 累计增至 `11,886,059` cycles，区间增量
`5,780,945`（总周期的 **28.90%**）；Matrix compute window 增量 `1,101,760` cycles（**5.51%**），
PE slots 仍全部有效。故此区间的主要供给缺口仍在本地搬运，DDR 控制器忙时效率已高；但整段
prefill 还未产出可见文字，不能把 DDR busy density 或单元窗口换算成 token/s。此检查点与后续
首 token / 完整可见输出耗时分别保留在上述 `.stdout`、`.sim.log`。

40M→50M 区间仍处在 prefill，没有首个 UART token。新增 DDR beat `4,321,055`，达到理论带宽的
**43.21%**；MIF active 增量 `4,587,301` cycles，忙时 beat 密度 **94.20%**，no-request 为
`5,392,101` cycles。L1→L1 DMA 再增加 `2,934,172` cycles（区间 **29.34%**），而 Matrix compute
window 增加 `550,784` cycles（**5.51%**），PE slots 为 `2,203,136/2,203,136`。到 50M 的全区间
DDR 带宽利用率为 **42.28%**，仍远低于 90% 目标；因此必须用新包复测满 tile 直写带来的本地 DMA
减量，并继续消除余下 L1 变换阶段的串行占用。遥测位于
`.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout`；仿真仍未进入可见生成阶段，暂无
token/s 或完整会话结果。

针对该瓶颈，QK attention 的完整 16-token INT16 tile 已改为 `TRANSPOSE_2D` 直接写入
`full_attention_k_panel_l1`。该转置自然形成 32-byte 行距，与 Direct B panel ABI 一致，因此省去
后续 L1→L1 `SPLIT`；不足 16 token 的尾块继续写临时区并走原 `SPLIT` 路径。此改动覆盖可复用
attention 与 position-specialized 两条编译路径，新增回归断言验证满块直写、尾块回退以及最终
指令可编码。`test_qwen25_static_vertical_slice` 本机和远端各 17 项通过。当前尚未用新版指令包重跑
DDR SoC 对话，也没有实测周期收益或新版全核 120 MHz 综合结果，因此暂不计为 token/s 或时序验收。
按 32K 满上下文估算，每层 2 个 KV head、2048 个 16-token tile，删除 SPLIT 可省去每 head/tile
一次 2 KiB 读取和 2 KiB 写入，即约 16 MiB/LAYER、24 层约 384 MiB/token 的 L1 本地流量；这是
指令数据量上界估算，不等同于周期收益，也未计入较短历史的尾块回退。

### 2026-09-30：INT16 L1 转置 4×4 tile DMA SoC 固定周期复核

在 DMA datapath 增加 4×4 INT16 对齐 tile 转置路径后，先用 `rtl/engines/tb/tb_npu_dma_engine.sv`
验证 8×8 矩阵转置：tile 实现为 16 次 L1 读，而逐元素通路需要 64 次；逐元素结果、边界和
`done_progress=128` 均通过。构建了独立对象目录
`.work/soc_qwen25_dma_tile_obj`，避免覆盖仍在运行的 SoC 仿真器。随后用同一 v31 Q25FUL2 32K
包、同一 30-token ChatML “你好”输入、DDR timing 和 3M SoC 周期上限，对照 PACK/SPLIT 版本的
3M 检查点。两份遥测分别为
`.work/logs/qwen25_dmaopt_opcode_audit_4m.sim.log` 与
`.work/logs/qwen25_soc_dma_tile_4m_v31_20260930.sim.log`。

| 3M 周期计数 | PACK/SPLIT 版本 | 新 RTL 候选 | 变化 |
| --- | ---: | ---: | ---: |
| 已接收程序指令 | 3,413 | 3,517 | +3.0% |
| DMA 完成 | 954 | 982 | +2.9% |
| Matrix 完成 | 1,941 | 1,962 | +1.1% |
| Complex 完成 | 496 | 552 | +11.3% |
| DDR 读 beat | 1,100,050 | 1,100,290 | +0.02% |
| MIF active cycles | 1,169,830 | 1,170,247 | +0.04% |
| MIF no-request cycles | 1,807,217 | 1,806,770 | -0.02% |
| DMA L1→L1 no-request cycles | 1,103,407 | 865,747 | -21.5% |
| TRANSPOSE_2D no-request cycles | 340,050 | 69,856 | -79.5% |
| Matrix compute window | 163,200 | 168,576 | +3.3% |

新候选计算窗口内 PE slot 仍为 100%，但 compute window 只占 3M 总周期的 5.62%；DDR MIF active
约 39.0%，读 beat 约占 64-bit、100 MHz 理论带宽的 36.7%。因此 tile 路径明显压低了转置操作
占用的 DMA 本地服务周期，尚未让系统整体 DDR 带宽利用率接近 90%；MIF no-request 总量基本不变，
仍需继续查找其他 L1→L1 流量、MIF 请求供给及 Matrix/Complex 之间的空窗。两版当前仿真构建
时间不同且工作树中另有 RTL 更新，所以该 SoC 对照视为候选 RTL bundle 的固定周期结果，不将
所有系统级增量单独归因于 tile 电路。该短跑没有生成用户可见 token，不能据此宣称达到 2 token/s；
新 RTL 的 XC7A200T 120 MHz 综合/实现结果也尚未产出。3M 周期仿真耗时约 229 秒是主机仿真时间，
不是 SoC 的硬件执行时间。

本轮验收目标再次确认为：DDR timing SoC 在 100 MHz 等效频率下至少 **2 个完整文字 token/s**，
并保持 `xc7a200tfbg484-3` 的 120 MHz FPGA 流程可综合，最终以正 setup slack 和器件资源报告
确认实现约束。DMA tile 只通过了单元级功能与短周期 SoC 计数门槛，完整对话吞吐、长上下文语义、
以及 120 MHz FPGA 结果仍未通过验收。

### 2026-09-30：复用 QK 查询面板并前移到上下文循环外

可复用 attention 原先在每个 16-token KV tile、每个 query head 上重复从同一 token 的
`Q_ROPE_L1` 执行 `SPLIT`，再将 panel 送入 QK GEMM。现把 14 个 query head 的 INT16 panel
分别写入 14 个独立 L1 槽位，并在 reusable context loop 开始前一次生成；loop 内所有 tile
直接读取对应 head 的 panel。地址从 `0xE1000` 开始，14×512 B 共占 7 KiB，与 MQR4
final-output scratch 时间复用：Q panel 在 QK loop 结束后释放，O projection 才重新使用该区；
该范围位于 online-score 与 online-state 之间，不覆盖 online-value 缓冲区。编译器回归覆盖了
producer 位置、各 QK GEMM 的 head-to-panel 连线及 L1 区间不重叠。

32K reusable Q25FUL2 候选包位于远端
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_qpanel_prepack_20260930/`，静态
命令数由 79,151 降至 76,799（减少 2,352 条）。30-position ChatML “你好”CModel 对照中，
候选输出与基线 30/30 一致，生成首 token `108386` 一致；最后 position 为 38,143,682 cycles，
基线为 38,257,250 cycles，约减少 0.30%，对应 CModel 折算 2.62 token/s。候选包已通过
`qwen25_promote_reusable_package.py` 数值门禁，SHA-256 为
`087d3e9e4aa203a8f014befc248f55802bc5c077e56e7f182f0bb59f0d2e6370`。该 CModel 测试上下文
只有 30 token，不能代表 32K attention 的节省，也不能作为 SoC DDR 吞吐验收。

随后已用 promoted 包启动 30-token 输入、单生成 token 的 DDR timing SoC 仿真，UART stdout 与
完整周期遥测分别记录在远端 `.work/logs/qwen25_soc_qpanel_prepack_nihao_1token_20260930.stdout`
和同名 `.sim.log`。仿真尚未完成，未取得生成 token 的 SoC 周期，故当前仍不能宣称达到
100 MHz 下 2 token/s。120 MHz `xc7a200tfbg484-3` 全 SoC Vivado 作业也仍在综合中，尚无
LUT/时序结论；必须等 SoC 完整文字输出和 FPGA 报告后再确认目标。

### 2026-09-30：32K Q25FUL2 的真实 prompt prefill 检查点

在 DDR timing 长对话运行 `.work/logs/qwen25_soc_dmaopt_three_turn_20260930.sim.log` 中，
`sim_cycles=200,000,000` 时 SoC 已打印 `SOC_QWEN25_CHAT_INPUT_READY index=3`。固件在每个
prompt token 完成 `qwen25_full_run_token` 后才请求下一个输入，因此 `index=3` 表示前三个
prompt 位置已完成，输入长度为 46 token 的首轮仍在 prefill，尚未产生 assistant UART token。
按 100 MHz SoC 周期折算，这个检查点是约 **66.7M 周期/位置，即 1.50 个 prompt token/s**；
它是 prefill 速率，不是含完整可见回答的 chat token/s。

同一 200M 周期遥测累计读取 `92,906,475` 个 64-bit beat，约 `743.25 MB`，折算 DDR 平均
读取带宽约 `371.6 MB/s`。静态指令流分析得到每个 token 图的唯一 W4 权重区间约
`246,980,608 B`，外部 DMA 权重区间仅有 `2,944 B` 的重复读取（来自 work 区间；权重自身
重复读取为零）。三次权重读取约 `741 MB`，与上述 SoC 读流量同量级，说明该阶段没有证据表明
DDR 权重重复搬运是主因；测得的 prefill 吞吐已接近当前实际权重读带宽对应的 1.5 token/s。

200M 检查点中 MIF active 为 `98,476,415` 周期（49.2%），读地址 stall 仅 `93` 周期；Matrix
计算窗口为 `18,776,832` 周期（9.39%），窗口内 PE slots `75,107,328/75,107,328`。因此 PE
在被调度计算时已满载，但只占较少总周期；目前证据支持继续减少 L1/DMA 空窗并重叠预取，
不支持增加 PE 数量。该长跑仍未输出首个可见回答 token，故完整 UART 输出速度、三轮语义和
长对话验收仍待完成；120 MHz Vivado 综合/布局布线亦尚未有报告。

进一步核对该长跑实际使用的 Q-panel 预打包结构包（静态操作数 `76,799`）后，24 层各自的
reusable-attention context-loop 主体均为 290 条操作；未做 query panel 预打包的结构主体为
418 条，差值正好是 128 条 query-panel `SPLIT`。这些 SPLIT 已移到 context loop 外部，避免
每个 KV chunk 重做 query layout 转换。200M 周期时 NPU 已接收 `228,258` 条任务，完成三个
输入位置后折算 `76,086` 条/位置，与静态图操作数相符，确认当前测试确实运行了该候选图。
这一结构避免了长上下文循环内的重复控制和 L1 转换；但首轮当前只有 46 个输入 token，尚不足以
量出长上下文收益，也还没有完整输出 token 的 SoC 周期数据。下一检查点应同时记录更长上下文
下的 context-loop 迭代数、MIF active/no-request、DDR beat 和 UART token 周期，区分命令数减少
与实际 DDR/端到端吞吐提升。

随后同一 SoC 后台运行到 `sim_cycles=300,000,000`。累计接收任务 `339,641` 条，按静态图每
position `76,799` 条折算约 **4.42 个图 position**，平均约 **1.47 position/s**；`INPUT_READY`
已到 `index=4`，仍在 46-token 首轮 prefill，UART 尚无 assistant token。该换算只描述输入位置
推进，不是生成 token/s。

此检查点读取 `141,644,409` 个 64-bit DDR beat，即 `1,133,155,272` byte；按 3 秒 SoC 模型时间
折算平均约 **377.7 MB/s**，约为 64-bit、100 MHz 理论 `800 MB/s` 的 **47.2%**。MIF active 为
`150,091,318/300,000,000` 周期（50.0%）；只看 active 窗口，读流约 **754.6 MB/s**（理论带宽
94.3%），说明主要缺口是请求空窗而非 active burst 速率。Matrix compute window 为
`30,626,496` 周期（10.2%），PE slots `122,505,984/122,505,984`（100%），DMA-Matrix overlap
为 `139,575,876` 周期（46.5%）。DMA L1→L1 无请求周期达 `73,948,050`（24.6% 总周期），是下一步
应优先拆解/消除的可见本地搬运成本；目前数据不支持增加 PE。完整遥测仍在
`.work/logs/qwen25_soc_dmaopt_three_turn_20260930.sim.log`，该检查点尚未产生 token，不能作为
2 token/s 或语义验收。

### 2026-09-30：四批跨层 Q 预取的 CModel 对照

为判断在前一层 down-projection 尾部预取下一层 Q projection 的四个 weight batch 是否能进一步
隐藏权重 DMA，生成了隔离包
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_qpanel_prepack_qprefetch4_try3_20260930/`，
并用当前 CModel runner 重放完整的 30-position ChatML “你好”前缀。候选和已验收的两批预取基线
逐 position 输出 **30/30 一致**，首个生成 token 均为 `108386`（“你好”），所以这次变更没有复现
旧候选的数值分叉。

候选最后 position 为 `38,214,614` cycles，基线 proof 为 `38,143,682` cycles；候选增加
`70,932` cycles（**+0.186%**），折算从 `2.6217` 降至 `2.6168 token/s`。因此四批跨层 Q 预取在
当前软件 CModel 时序合同下判为**无性能收益**，不提升为默认设置。完整输出和周期日志为
`.work/logs/qwen25_qprefetch4_nihao_cmodel_20260930.log`；该 CModel 对照不代表 DDR timing
SoC 的访存重叠结果。

### 2026-09-30：验收目标调整及 400M 周期 DDR 检查点

当前整机目标确认为：SoC 开启 DDR 时序仿真、按 **100 MHz** 计时，完整可见输出至少达到
**2 token/s**；并要求同一 RTL 在 `xc7a200tfbg484-3` 上保持 **120 MHz 可综合/实现**，最终 setup
WNS 为正且资源不超器件限制。2 token/s 对应平均每个完整输出 token 最多 50M SoC cycles。
prefill position/s、CModel 周期和固定前缀 KV 仍只作诊断，不能替代 UART 完整文字计时。

远端 DDR timing 长对话进程继续运行在旧的 v31 包上，最新检查点为
`.work/logs/qwen25_soc_dmaopt_three_turn_20260930.sim.log` 的 `sim_cycles=400,000,000`；对应
SoC 虚拟时间为 4 秒、远端主机仿真耗时约 23,199 秒。固件刚进入 prompt `index=5`，没有输出
assistant token，因此本次还不能测得 token/s。累计 452,161 个 NPU 任务，按已验证图的
76,799 个任务/position 折算约 5.89 个图 position，即约 **1.47 prompt position/s**；这只是
prefill 进度，不是生成速度。

该检查点累计读出 187,145,288 个 64-bit DDR beat（约 1.497 GB），平均读取约 **374 MB/s**，为
64-bit、100 MHz 理论 800 MB/s 的约 **46.8%**。MIF active 为 198,321,062/400,000,000 周期
（49.6%），no-request idle 为 200,738,928 周期（50.2%）；active 窗口的读流约 755 MB/s，约为
理论峰值的 94.4%。Matrix compute window 为 39,549,888 周期（9.9%），窗口内 PE slot
利用率为 100%；DMA-Matrix overlap 为 185,679,898 周期（46.4%），L1→L1 DMA no-request
计数为 98,962,280 周期（24.7%）。这再次指向 MIF 请求空窗和本地搬运/供给流水为优先瓶颈；
目前没有数据支持增加 PE 数量。若把已观测 DDR 字节流近似当作每生成 token 的权重流量，2 token/s
需要约 494 MB/s 平均读带宽；当前平均值低约 24%，但由于尚未输出生成 token，这只是流量预算，
不能当作实际 decode 性能结果。

120 MHz 全 SoC Vivado 作业仍未给出本版本的 LUT 或 setup slack 报告；正在运行的作业所用综合
快照也早于最新工作区 RTL，不能据此宣称 120 MHz 已通过。故当前状态为：目标已明确，DDR
检查点表明请求供给/本地 DMA 有明显提升空间，完整文字吞吐与 120 MHz FPGA 结果均未验收。

### 2026-09-30：对齐 L1→L1 COPY 独立写通道微基准

针对 `dma_no_req_l1_l1` 空窗，DMA controller 为满足条件的对齐 `COPY_1D` 增加了独立 L1
写请求客户端：主 L1 端口连续取数，独立端口提交写入，使读请求和写请求可重叠。仅对源/目标均
位于 L1、相同 dtype、8-byte 对齐且总长度为 8-byte 整数倍的拷贝启用；其余 descriptor 保持
原路径。SoC L1 client 数由 5 增至 6，读写端口仍使用 L1 bank 原有的 1R1W 结构。

远端 `tb_npu_dma_engine` 的 64-byte 基准结果从原版 **95 cycles** 降至 **60 cycles**，减少
**36.8%**；两版均发出 8 个 L1 读请求且逐字节数据校验通过。DMA 定向仿真和 SoC integration
Verilator lint 通过。快路径准入又补充了首地址合法和整个 transfer extent 不越过两侧 region
边界的检查；越界/高地址描述符不进入快路径，继续由旧逐元素检查路径处理。边界检查合入后的
远端 DMA 定向测试再次通过，64-byte 仍为 60 cycles。DDR 时序 SoC O3 仿真器也已重建，并在运行
三轮中文、最长 1023 输出 token
的测试；当前重启的原时间推进版本直接运行 `QWEN25_FULL` SoC 固件验收镜像，UART 文本和周期遥测
位于 `.work/logs/qwen25_soc_l1copy_three_turn_full_20260930.stdout`。该结果目前只是单元微基准，
尚不能外推为整机 2 token/s；需等待
SoC 遥测确认 COPY 指令占比和真实 cycle 减少。

120 MHz 方面，远端当前仍运行一份较早启动的 Vivado 全 SoC 作业，其综合快照未包含本轮 L1
客户端修改。因而 120 MHz 资源与 setup slack 仍未验收；须在该作业结束后，以当前源重新综合
`xc7a200tfbg484-3`，并确认资源限制及 setup WNS。

随后远端完整 `rtl engine-test` 通过（`TB_MODULE_ENGINES_PASS l1_handshakes=169
mif_handshakes=4`），覆盖 DMA、Matrix、Complex 的集成 smoke；本轮 RTL `git diff --check` 也
通过。事件驱动时间步进试验运行约 8 分钟后尚未到首个 100M-cycle 进度点，已停止该版本。当前
原时间推进长测刚启动，进入第一轮 46-token prefill，仿真器保持约 200% CPU，首个进度点与 UART
文字仍未出现；远端另有多份 Vivado 和 SoC 仿真占用资源。测试使用固件内三轮中文 oracle 输入，
最多生成 1024 token、32K KV 配置和 DDR timing model，以检查三轮持久上下文及逐 token 对照。
因此当前仍没有整机 COPY 路径的净周期收益数据，不能把进程活跃或微基准改善写成 SoC 吞吐验收。

此外对 Verilator 主循环做了 25 万仿真周期的同 RTL A/B：将固定每 1 ns 求值改成按
`nextTimeSlot()` 跳转，并在目标半周期边界求值，DDR/命令计数完全一致，但墙钟从 **18.12 s**
升至 **19.78 s**（慢约 9.2%）。该仿真器改动已撤回，没有并入 SoC 仿真路径；最初经 Python
interactive frontend 的启动因镜像接口不匹配而失败，随后已改用 FULL 固件镜像直接运行，当前长测
使用原时间推进方式。

### 2026-09-30：性能与 FPGA 时序目标调整

当前验收目标调整为：启用 DDR 时序模型，按 **100 MHz** 等效时钟实现至少 **2 token/s**，同时保留
目标器件 `xc7a200tfbg484-3` 在 **120 MHz** 下可综合并通过时序的要求。按 100 MHz 计，2 token/s
对应稳态每 token 最多 **50,000,000 个 SoC 周期**；首 token prefill、后续 decode、UART 输出分别计量，
不能用 host 仿真墙钟或空闲 UART 周期代替 token 延迟。长对话验收仍使用三轮中文对话、32K KV
容量及总计最多 1024 个生成 token。

复核远端进程时发现 `.work/logs/qwen25_soc_dmaopt_three_turn_20260930.sim.log` 对应的 Python
交互前端停在 `你>` 等待 stdin，模拟器未收到用户 prompt；其 400M 级 SoC 周期只是在等待 UART，
不是 prefill 或 decode 性能数据。该无输入作业已停止，不能据此计算 token/s。预置 FULL 固件三轮
测试仍在运行，日志为 `.work/logs/qwen25_soc_l1copy_three_turn_full_20260930.stdout`。

截至 2026-09-30 10:17，该有效固件长测仍未到 100M-cycle 首个遥测点，因此目前没有可计算的
首 token/decode token 周期或语言输出；继续保留后台运行，不把未到检查点的运行时间折算成吞吐率。

截至本记录，64-byte 对齐 L1→L1 COPY 的独立读写通路在定向 DMA 仿真中为 60 cycles，对比旧路径
95 cycles；集成 lint 通过。完整 SoC 端到端 cycle 收益仍待有效输入测试确认。120 MHz Vivado 作业
目前只到 `npu_vector_controller` FSM 编码，超过一天未生成 utilization/timing 报告，且其综合快照
早于最新 RTL；所以 120 MHz 资源与 WNS 仍未验收，不能把 lint 通过等同于 FPGA 时序通过。

### 2026-09-30：有效 FULL 固件 prefill 的 450M 周期检查点

远端预置 FULL 固件长测继续运行，日志为
`.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout`。在 `sim_cycles=450,000,000` 时，
`accepted=506,331`；按同包完整图 76,799 条静态命令折算约 **6.59 个 prompt position**，约
**68.25M cycles/position** 或 **1.47 prefill position/s**。首轮 prompt 有 46 个 token，当前仍处于
prefill，尚无 assistant token；该数值不能当作 decode 或完整文字吞吐率。

检查点累计 `211,406,352` 个 64-bit DDR read beat，约 **1.691 GB**，平均约 **375.8 MB/s**；MIF
active 为 `224,007,781/450,000,000` cycles（**49.78%**），no-request idle 为 `224,926,140`
cycles（**49.98%**）。MIF active 区间的读取速率约 **755 MB/s**，是 64-bit、100 MHz 理论
800 MB/s 的 **94.4%**。Matrix compute window 为 `45,790,208` cycles（10.18%），窗口内 PE slot
利用率仍为 100%；DMA-Matrix overlap 为 `208,214,110` cycles（46.27%）。L1→L1 no-request 为
`109,990,260` cycles（24.44%）：COPY_1D `51,087,913`、TRANSPOSE `28,283,176`、PACK
`14,137,751`、SPLIT `23,990,928`。这与“活跃时 DDR 已接近满速、主要缺口是可供给请求的周期”一致。

模型唯一 W4 权重约 `267,399,168 B`；仅以该流量估算，100 MHz 下持续 2 token/s 需要约
**534.8 MB/s** 平均读带宽，比当前 prefill 检查点平均读速率高约 **42%**。这只是流量预算，不能
代替 decode 测量；但它说明仅优化 64-byte L1 COPY 的 36.8% 微基准收益不会自动补齐整机缺口。
优先验证方向应是让 L1 本地变换与 DDR→L1 权重预取占用不同的执行通路，并维持 Matrix/Complex
同时消费已有 panel；先量化每类变换真正能被隐藏的周期，再决定是否拆分 DMA 通路或扩充 PE。当前
SoC run 仍待首个生成 token，完整三轮对话与 120 MHz 正时序都未验收。

该同一 FULL 固件运行继续推进到 `460,000,000` cycles：`accepted=517,621`，折算约 6.74 个
prompt position，即 **68.25M cycles/position**；仍无 assistant token。DDR 累计 `215,456,180`
个 64-bit beat（约 1.724 GB），MIF active `228,306,978` cycles（49.63%）、no-request idle
`230,605,943`（50.13%）；active-window 读取仍约 753 MB/s，Matrix PE slots 为
`185,248,768/185,248,768`。该续跑确认瓶颈占比基本稳定，尚未跨到生成 token 阶段。

同一有效运行到 `470,000,000` cycles 时，MIF active 为 `232,606,142`（49.49%），no-request
idle 为 `236,285,783`（50.27%），累计 NPU accepted task 为 `528,904`，仍在首轮 prefill，尚无
UART assistant token。窗口内 Matrix PE slots 仍为 `187,336,704/187,336,704`，DMA-Matrix overlap
为 `217,108,593` cycles。按无 DDR 请求时的引擎活动掩码分类，DMA 单独活动占 `90,030,335`
cycles（19.16%），Complex 单独活动占 `66,681,906`（14.19%）；DMA 与 Complex 同时活动但 MIF
空闲为 `8,760,408`（1.86%）。这说明 Matrix-DMA 已形成较强重叠，而 Complex 空档还有进一步
安排 DDR 预取的空间；目标仍是减少无请求时间，不能把“PE 正在工作”误当成 DDR 利用率达标。

为验证该调度方向，生成了隔离的 Q25FUL2 32K 候选：仅将跨层 Q 权重预取从 2 批改为 4 批，
输出目录为
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_qprefetch4_20260930/`。包大小为
840,964,608 B，命令数 76,415；结构图中 layer1 Q projection 的前 4 个 weight batch 均移到
layer0 down projection 的最后一个 ACCUM 之后、layer1 Q ACCUM 之前，额外 2 批可用于覆盖
前一层的收尾阶段。现有 `test_cross_layer_q_four_batch_prefetch_uses_isolated_l1_tail` 远端单测
通过。候选与同为 32K、同为 strided-KV 的 2-batch 图做 CModel 完整输入重放，两个输出文件
SHA-256 均为 `ecf154f792b2c7b330403609d0a580ffa5605dd50091fac75627c328cf579320`，数值一致；
4-batch 为 `38,011,814` cycles，2-batch 为 `37,940,882` cycles，慢 `70,932` cycles（+0.187%）。
两边 DDR 估算读字节同为 `265,624,640`，DMA-compute overlap 从 `16,108,802` 降至 `16,037,870`。
故 4-batch 只作为结构候选保留，不默认启用；CModel 未显示收益，尚未安排长时 DDR timing SoC
对跑。

同一 FULL 固件基线随后推进到 `480,000,000` SoC cycles（DDR timing 开启），远端仿真 host wall
为 `26,982.339 s`，累计 accepted tasks `540,267`，仍在首轮 prompt prefill，尚无 assistant token。
MIF active `236,948,477` cycles（49.36%），no-request idle `241,922,250`（50.40%）；累计 DDR
读 `223,596,451` 个 64-bit beat（约 1.789 GB），平均约 373.9 MB/s。Matrix PE slots 为
`189,436,672/189,436,672`，DMA-Matrix overlap `221,600,107` cycles。无请求窗口分类仍由 DMA-only
`92,216,623` 和 Complex-only `68,453,480` cycles 主导；L1→L1 DMA no-request `118,470,578`
cycles。该检查点重复确认计算 PE 不是目前已观测瓶颈；完整文字 token 周期和 2 token/s 仍未测得。

随后不能再把“DDR active 约 50%”当作每个阶段的稳定值。相同 DDR timing 固件在 `480M→490M`
周期窗口中，MIF active 增加 `7,731,212` cycles（**77.31%**），no-request idle 增加
`2,236,548` cycles（22.37%），DDR 读 `7,330,941` 个 64-bit beat，约 `58.65 MB/100 ms`
（**586.5 MB/s**）。其中 Matrix-only no-request 为 `1,276,551` cycles，Complex-only 为
`459,077`，DMA-only 为 `165,011`；COPY no-request 为 `417,777`，TRANSPOSE/PACK/SPLIT 本窗口
均为 0。Matrix PE slot 仍 100%，矩阵计算窗口增加 `3,107,136` cycles。对比前一窗口
`470M→480M` 的 MIF active 仅 43.42%，可见流量与调度在不同程序阶段显著变化，累计平均值会掩盖
高低区间。586.5 MB/s 高于仅按 W4 权重估算的 2 token/s 下限 `534.8 MB/s`，但这是首轮 prefill
的一个 10M-cycle 阶段；还没有 assistant token，也没有 decode/KV 长上下文和 UART 完整文字时间，
不能据此认定达到 2 token/s。下一步重点要检查 Matrix-only 的 `1.28M` 无请求周期能否由更早的
权重/KV 预取覆盖，并以连续多个 decode token 的 SoC 周期验收。

运行继续到 `500M` 后，`490M→500M` 窗口的 MIF active 降至 `5,430,842` cycles（54.31%），
no-request idle 为 `4,544,454` cycles（45.44%）；DDR 读 `5,132,829` beat，约 `410.6 MB/s`。
PE slot 利用率依旧 100%，Matrix compute window 为 `1,584,640` cycles。DMA-only、Matrix-only、
Complex-only no-request 分别为 `1,615,598`、`938,421`、`1,346,757` cycles；COPY、TRANSPOSE、
PACK、SPLIT no-request 分别为 `872,651`、`544,080`、`271,655`、`461,304` cycles。此窗口跨过
了静态程序循环边界（`program_processed` 从 76,229 回到 7,484），所以它也不是稳定 decode 采样。
与前一窗口 77.31% MIF active 相比再次说明必须按可见输出 token 和相同上下文阶段计量，不可拿
单一 10M 窗口外推 2 token/s。此轮截至 `500M` 仍无 assistant token。

### 2026-09-30：DMA 本地搬运微基准复核

在远端隔离构建目录 `.work/engine_verilator_dma_perf_20260930` 运行当前 RTL 的
`make -C rtl/engines dma-engine`。定向 Verilator 仿真通过，64-byte 对齐 L1→L1 COPY 为
60 cycles/8 个 L1 read beat；同长度对齐 PACK、SPLIT 分别为 67 cycles/8 beat，非对齐
PACK 为 211 cycles/12 beat。这个结果确认非对齐 PACK 的额外读改写开销显著，但短对齐搬运的
总周期也包含任务启动、地址/形状检查和完成握手，不能只通过提高 beat 并发来获得大幅收益。
下一步先在完整程序图中定位这些非对齐 PACK 和矩阵-only 等待对应的实际命令，再选择融合/批处理
或调度前移；本次是基线复测，没有修改 RTL，也不代表 SoC token/s 或 120 MHz 时序通过。

### 2026-09-30：strided-KV 候选的 CModel 公平对照与裸机编译

以 Q-panel prepack 包为基线、以同权重并额外启用 strided-KV transpose 融合的包为候选，远端
CModel 对“你好”固定 30-position 输入完成逐位置重放。两组 120-byte token ID 文件 SHA-256
相同（`319607bb952654bad9f2234ff176f2ce6e2aba359649855e63b5f4ecf607bcb3`），每位置输出相同，
最终 greedy token 都为 `108386`。候选首位置为 `37,940,882` cycles，基线为 `38,141,330`，少
`200,448` cycles（**0.526%**）；执行命令数从 `76,367` 降至 `75,983`，与 24 层减少 384 条
PACK/收集命令一致。该改善仅是 CModel 的单位置数值/周期证据，还没有 DDR timing SoC A/B。

构建候选裸机程序时，远端 Debian `riscv64-unknown-elf-gcc` 缺省没有标准 C 头文件路径，原命令在
`driver/src/npu_driver_device.c` 的 `<string.h>` 处失败。使用已安装 Picolibc sysroot
`RISCV_SYSROOT=/usr/lib/picolibc/riscv64-unknown-elf` 后，Q25FUL interactive 固件和三轮 FULL
固件均以 `-O3 -Werror` 成功编译并生成 ITCM/DTCM 镜像。这个设置只修正工具链头文件/库路径，不代表
SoC 仿真通过。下一步仍需用实际 DDR timing、UART 输入启动 strided 包，并与同条件 Q-panel 基线
比较 token 周期和整轮文字；当前后台 FULL 长测继续使用旧包。

### 2026-09-30：可复用注意力的 KV 下一块预取候选

可复用 attention 每块先从 DDR 将 K/V 记录搬到 `ATTENTION_KV_HISTORY_L1`，再执行 QK 与在线
Softmax/PV。PV 只读取 `ONLINE_SCORES_L1` 和已打包的 `ONLINE_VALUES_L1`，不再访问 history 暂存区；
因而在 QK 完成后，该 history 区可被下一块 KV DMA 覆盖，同时当前块的 PV 继续计算。候选将首块
copy 保留在 loop 外，并把带 `loop_chunk + chunk_tokens` 环回补丁的 next-chunk `COPY_1D` 放到
QK/PV 边界。仅此 DMA 和各 head 的 PV 去掉 ordered 标志；循环结束的 sequencer drain 仍阻止下一
轮覆盖 PV 尚在读取的 score/value/state 缓冲区。RTL 没有变化，所以本项不改变 120 MHz 综合网表。

远端 `test_qwen25_static_vertical_slice`（17 项）和 `test_qwen25_static_full_token`（23 项）通过；
测试确认补丁 stride 为 512 B、bias 为 128 token（默认块长）、next-copy 位于最后一条 QK score
requant 与首条 PV 之间，并与在线输出共享既有缓冲区。首个隔离 Q25FUL2 包已经生成，命令数为
76,439，SHA-256 为 `598071334e1da664fd328731a7d53caf495803f74ba7633fa6516bfc1fb092e9`；包生成日志为
`.work/logs/qwen25_soc_kvprefetch_export_20260930.log`。远端 CModel 已用完整“你好”ChatML token
序列跑完首版包：30 个 prompt position 后首个生成 token 为 `108386`，每个输出 position 报告
`38,136,722` cycles（名义 100 MHz 下约 0.381 s/token，即 2.62 token/s 的 CModel 计算上界）；
这不包含 DDR timing SoC 和完整 UART 文字开销。日志为
`.work/logs/qwen25_cmodel_kvprefetch_nihao_20260930.log`。

CModel 执行过程中发现短上下文（不超过 128 token）没有下一块可预取。第二版因此在 prefetch 原子
对前增加 `valid_tokens_le 128` 的 `CONTEXT_GUARD`，满足时跳过 AREF patch 与 DMA 两条命令；长上下文
仍只在最后一块多发一次环形读取。该命令复用已有程序 sequencer 能力，不改 RTL。guard 版本的远端
单元测试（含 assembler）通过，隔离 Q25FUL2 结构包已生成：命令数 76,463，SHA-256 为
`077d72e0ddba40fd124eaa3c90b8046a0c0b01a4724c0956ea142b5ad1958a35`，导出日志为
`.work/logs/qwen25_soc_kvprefetch_guard_export_20260930.log`。首次启动 SoC chat 时，前端按 fail-closed
规则拒绝了该包：manifest 仍是 structural-compile-only，停在
`full_24_layer_cmodel_numeric_validation`，因此当时并未启动 SoC 仿真。现在正对 guard 包运行完整
“你好”前缀加 8 个生成 token 的 CModel 数值检查。只有生成序列通过既有门禁并由 promotion 工具
更新 manifest 后，才可用于 SoC 对话测试。

首次被 fail-closed 阻止后，guard 包随后在解除结构门禁时进入 SoC 实测，但在首个 prompt position
失败，具体原因见下一节。当前仍暂无候选包的完整文字输出、SoC token 周期或 DDR timing 数据，
100 MHz 下 2 token/s 仍未验收。最终按三轮完整文字输出时间验收，并继续追踪 XC7A200T 120 MHz
Vivado 综合结果。

### 2026-09-30：首轮 SoC 失败定位与命令原子修正

数值验证后实际启动 guard 包，SoC 在第一个 prompt position 立即报 `BAD_DESC`，没有生成 UART
文字。检查最终链接后的 `full-token.structure.npuasm.json` 发现，attention prefetch 的 AREF
`CONTEXT_PATCH` 使用了共用 helper 的占位名 `unused`，在全 token linker 阶段被消去；但 guard 仍
保留 `skip_commands=2`，实际因此跳过了 prefetch DMA 和紧随其后的 PV valid-length patch。CModel
短前缀没有触发 RTL 的同一 sequencer/命令流路径，未能发现这个链接错误。

修正为给 AREF patch 分配稳定名字 `kv_history.prefetch_patch`，并增加两项检查：生成的 guard 必须
紧邻 patch 与 DMA，且 event-pool linker 不能拆散这组三条命令。相关 100 项远端单测通过，
`git diff --check` 通过；新的 `qwen25_static_full_q25ful2_32k_prefetch_fix_20260930` 已远端导出，
命令数为 76,487，包 SHA-256 为
`8f7537cc00751fda55d3dc80c70edc9022826a05fb6ca2847f0476c0ba0a5442`。对最终链接文件检查确认每层
命令顺序现在是 `CONTEXT_GUARD → CONTEXT_PATCH → COPY_1D`，skip count=2 与实际布局一致。修正版
已通过完整 ChatML “你好”前缀和 8-token CModel 数值门禁，生成序列为
`108386, 0, 104139, 26232, 99663, 26939, 87026, 11319`，与预期前缀一致；首位置为
`37,943,906` cycles，即 CModel 名义上约 2.635 token/s。输出文本解码为“你好，请问您想聊什么？”；
promotion proof 已写入包目录，证明该命令图可连续执行多 position，但不代替 DDR SoC 验收。
CModel 日志为 `.work/logs/qwen25_cmodel_kvprefetch_fix_nihao_8tok_20260930.log`。

完整三轮、每轮最多 512 token、32K KV 容量的 SoC 仿真已在远端启动，DDR timing 已明确显示
`enabled=1 timing=1`；首次 prompt position 已进入，未再触发上一版的 `BAD_DESC`。UART 风格输出日志为
`.work/logs/qwen25_soc_kvprefetch_fix_3turn_512_32k_2tps_20260930.stdout`，模拟周期、DDR 流量与
阶段计数在 `.work/logs/qwen25_soc_kvprefetch_fix_3turn_512_32k_2tps_20260930.sim.log`，PID 文件为
`.work/logs/qwen25_soc_kvprefetch_fix_3turn_512_32k_2tps_20260930.pid`。仿真尚未产出首个完整回答，
因此没有 SoC token/s 结果。120 MHz Vivado job 仍运行中，目前没有综合完成或时序报告。

### 2026-09-30：SoC 目标调整为 100 MHz 下 2 token/s

验收目标调整为：DDR timing 模型开启、100 MHz 下完整对话生成达到至少 **2 token/s**；吞吐按
SoC UART 输出完整文字 token 的完成周期统计，而不是 CModel 速度或仿真器 host wall time。同时，
FPGA 目标器件 `xc7a200tfbg484-3` 必须在 **120 MHz** 约束下完成综合与时序检查。对应周期门槛为每个
完整输出 token 平均不超过 **50,000,000 SoC cycles**；最终验收需至少覆盖三轮中文对话、32K KV
容量、DDR timing 开启，并报告每 token `text_complete_cycle` 间隔。

旧版 position-0 DDR timing 完整 decode 区间为 `51,874,655 cycles`，约 `1.9277 token/s`，仅作为
历史基线，不能证明当前 RTL/编译器版本达到新门槛。远端本轮诊断仿真在 `10,000,000 cycles`
检查点仍处于首个输入位置；MIF active 为 `5,102,154 cycles`（约 51.0%），无请求空闲约
`4,857,041 cycles`（约 48.6%），Matrix compute window 为 `636,032 cycles`（约 6.36%）。窗口内
PE slots 为 `2,544,128/2,544,128`，DMA/Matrix overlap 为 `5,162,048 cycles`。这些是 prefill
中途遥测，不是 token 边界吞吐数据；它们提示供数空档和计算窗口占比仍需优化，同时暂不支持
通过增加 PE 解决短板。

修正版完整 ChatML SoC 运行随后在 DMA command 290 的 `TRANSPOSE_2D` 返回 `BAD_DESC`，没有输出
token。相同 shape/stride 的 RTL DMA 单元回归通过；独立 DMA+真实 1 MiB L1BUF 实验观测到成功响应
和 `progress=2048`，但该实验的干净完成门禁及 SoC 集成错误来源仍在复核，因此不能记为已修复。
下一步需定位确切 descriptor 校验分支或接口协议，再跑相同完整 ChatML 首 token，随后进行长对话
周期优化。

远端 `xc7a200tfbg484-3` 120 MHz Vivado 综合仍在运行，尚无资源报告、实现时序报告或 WNS 数据，
所以目前只能记录为“综合/时序未验收”。最终通过标准是实现完成、资源在器件范围内且 120 MHz
WNS 为正；RTL 仿真与 CModel 结果不能替代该门禁。

### 2026-09-30：复核首 token DMA 错误并重启端到端检查

随后使用同一个 32K prefetch 包和重新编译的 SoC DDR timing 仿真二次运行完整 ChatML “你好”前缀。
截至本记录时，仿真已通过此前报错的 command 290 `TRANSPOSE_2D` 检查，并继续发出后续 DMA COPY；
因此 command 290 `BAD_DESC` 当前未能复现，不能再当作已确认的当前故障。新的 3B-cycle 单 token
检查仍在运行，日志为
`.work/logs/qwen25_soc_chatml_nihao_1tok_3b_20260930.sim.log`。启动后已进入 30-token prefill，
尚无生成 token 或可计量的 SoC token 周期，故本次还不能作为 2 token/s 测量。

100 MHz 下 2 token/s 的验收定义保持不变：DDR timing 开启，按完整 UART 文字 token 的完成周期计量，
平均间隔不超过 50M SoC cycles；最终仍需做三轮中文对话和最多 32K KV 容量检查。目标 FPGA 为
`xc7a200tfbg484-3`，需同一最终 RTL 在 120 MHz 完成实现、资源合法且 setup WNS 为正。远端
`AreaOptimized_high` Vivado 作业仍未产出最终 utilization 或 timing 报告；当前状态仍是两项门槛均未验收。

新的诊断于 10M-cycle 检查点输出了完整遥测。DDR read 为 `4,799,141` 个 64-bit beat，即
`38,393,128 B`/10M cycles；等效 100 MHz 下平均 `383.9 MB/s`，约为 800 MB/s 峰值的 **48.0%**。
MIF active `5,102,127` cycles（51.0%），但 active window 的读速约 `752.5 MB/s`（94.1% 峰值），
所以当前检查点的主要损失仍是请求间空窗，不是 AXI burst 内的传输效率。Matrix compute window
为 `636,032` cycles（6.36%），窗口内 PE slot 利用率为 **100%**；Complex 活跃 `2,303,726` cycles，
DMA 活跃 `7,095,999` cycles，DMA/Matrix overlap `5,162,048` cycles。无 MIF 请求且仅 Complex
活跃（engine mask 4）的周期为 `1,719,278`，仅 DMA 活跃（mask 1）为 `1,067,480`，仅 Matrix 活跃
（mask 2）为 `989,226`；这些是应优先审查预取/执行队列能否覆盖的调度窗口。它们来自首轮
ChatML prefill 的早期片段，尚不能外推到 decode token 平均值。

仿真日志 `.work/logs/qwen25_soc_chatml_nihao_1tok_3b_20260930.sim.log` 当前仍在运行；首个
10M 周期约耗主机墙钟 594 秒，说明这是长时间检查。日志中的 command 290 transpose 已正常通过，
随后完成了多条外存 DMA；到此检查点尚无生成 token。三份远端 Vivado job 仍停在
`npu_vector_controller` FSM 编码，没有新报告。下一步需要保留这份真实输入运行，并以完整 UART
token 周期作吞吐验收；不能只根据 10M 周期流量窗口宣称 2 token/s 或 90% DDR 利用率。

仿真推进到 `20,000,000 cycles` 后，仍在首个 prompt position 的 prefill（`INPUT_READY index=0`）。
`10M→20M` 窗口新增 `4,788,701` 个 DDR read beat，即 `38,309,608 B`/0.1 s、`383.1 MB/s`，
为总线峰值的 **47.9%**；MIF active `5,089,145/10,000,000` cycles（50.9%），active-window
吞吐仍为峰值的 **94.1%**。无请求且仅 Complex 活跃为 `1,729,283` cycles，仅 DMA 活跃
`1,084,152`，仅 Matrix 活跃 `1,002,638`；Matrix compute window `624,256` cycles，PE slot
仍为 `2,497,024/2,497,024`。与前一个 10M 窗口近乎相同，说明可复现的短期问题是 MIF request
供给/跨引擎调度空档。该结果仍属 prompt prefill；实测 UART token 周期和 decode 吞吐尚未产生。

`20M→30M` 继续呈现同样的模式：DDR read `4,844,581` beat（`387.6 MB/s`，峰值 48.4%），MIF
active `5,148,116` cycles（51.5%），active-window 为峰值的 94.1%，MIF no-request 为 48.3%；
Matrix compute window `618,816` cycles，PE slot 利用率仍 100%。三个连续窗口的活跃 burst 速率
稳定而 request 空窗占比高，支持把后续调度优化集中到更早启动下一组 DDR DMA、并避免 DMA 本地
变换独占唯一 DMA 执行槽；当前还没有证据支持增加 PE。

远端 root 分区当前容量 300G、使用 294G，剩余约 2.8G；项目 `.work` 约 129G，其中量化模型与
部署包约 88G。活跃 SoC 仿真与 Vivado 作业均仍在运行，因此本轮未清除生成包或构建目录。所有
120 MHz 作业仍未更新报告，其中 `ENABLE_DDR_SIM=0` 是 FPGA synth 配置；需待作业产出最终资源和
时序报告后再判定当前 RTL 是否保持 120 MHz 可实现。

对照同一 package 的静态 DDR 读量 `268,489,776 B`（权重、KV、工作区以及 command/descriptor
fetch），100 MHz 下恰好 2 token/s 需要约 `537 MB/s` 平均读带宽。当前 MIF active-window 约
`752.5 MB/s`，因此达到 2 token/s 至少要把 MIF active 比例提高到约 **71.4%**；当前 10M 窗口约
51%。若要满足 90% 的整段 DDR 活跃目标，则在当前 active-window 速率下约需 `677 MB/s`，理想
读带宽上对应约 2.52 token/s。这区分了两个验收：2 token/s 是最低功能/性能线，90% DDR 活跃
是更高的流水供给目标；当前数据表明 burst 内吞吐已足够，主要需要减少 DMA 本地处理和计算
阶段之间未能及时提供 DDR 请求的空档。

目标重设后沿用 100 MHz 下至少 **2 token/s** 的门槛（平均每个完整 UART 文字 token 不超过
50M SoC cycles），并保留 `xc7a200tfbg484-3` 在 **120 MHz** 综合、资源和 setup 时序验收。
新的完整 ChatML “你好” SoC 运行推进到 `40,000,000 cycles` 时仍在 prefill，尚无 assistant
token；累计 host 仿真时间 `2,383.419 s`。`30M→40M` 窗口新增 `4,896,861` 个 DDR read beat
（`39,174,888 B`/0.1 s，约 `391.7 MB/s`，峰值的 `49.0%`）；MIF active 增加 `5,203,738`
cycles（`52.0%`），active-window 读速约 `752.9 MB/s`（峰值的 `94.1%`），no-request 增加
`4,772,703` cycles（`47.7%`）。DMA 本地 L1→L1 no-request 增加 `1,851,443` cycles
（`18.5%`）；Matrix compute window 增加 `638,400` cycles，窗口内 PE slots 仍为 `100%`。
这进一步确认 DDR burst 效率和计算窗口 PE 利用率都较高，但请求供给空档仍大；prefill 流量
比例不能替代 decode 的完整文字 token/s 验收。

另一份启用 `dmaread2` 的 32K ChatML“你好”单 token SoC 仿真在 `30M→40M` 周期的遥测与此一致：
新增 `4,896,306` 个 64-bit DDR read beat（`39,170,448 B`），总线峰值利用率 **48.96%**；MIF
active 为 `5,203,163/10,000,000` cycles（52.03%），有读请求时吞吐为峰值的 **94.10%**，而
no-request 为 47.73%。Matrix compute window 为 `638,336/10,000,000` cycles（6.38%），其中 PE
slot 利用率 `2,553,344/2,553,344=100%`；DMA、Matrix、Complex active 分别为 72.61%、63.26%、
22.12%，DMA/Matrix 同时 active 为 52.81%。本区间完成 12,843 条命令，DDR 写仅 1,280 beat，
因此这段 prefill 还不足以验证读写双向重叠或 decode token 吞吐。仿真累计到 40M cycles 仍未
输出首 token，程序尚未完成；最新记录是区间遥测，不是 token 周期。日志：
`.work/logs/qwen25_soc_dmaread2_nihao_1tok_20260930.sim.log`。

`50M→60M` 窗口流量上升：新增 `7,644,472` 个 DDR read beat，即 `61,155,776 B`/0.1 s，读总线
峰值利用率 **76.44%**；MIF active `8,056,618/10M` cycles（80.57%），active-window 传输仍约
95.0% 峰值，no-request 降至 19.10%。Matrix compute window 增加 `3,580,416/10M` cycles
（35.80%），PE slot 为 `14,321,664/14,321,664=100%`；DMA active 82.35%、Matrix active 64.74%、
两者 overlap 51.57%，Complex active 3.93%。这一阶段 DDR 利用率明显高于前两段，说明 token
prefill 中不同运算阶段的供数/计算占比变化很大，不能拿一个早期窗口代替整个 token 平均值。
本窗口 `axi_write_beats` 没有增加，仍不能验证 DMA 读写重叠；到 60M cycles 仍没有生成 token。

同一仿真后来推进到 `50M` cycles，`40M→50M` 窗口新增 `4,972,372` 个 64-bit DDR read beat，
即 `39,778,976 B`，总线峰值利用率 **49.72%**；MIF active `5,282,251/10M` cycles（52.82%），
active-window 读速保持峰值的 94.1%，no-request 占 46.94%。Matrix compute window 新增
`614,400/10M` cycles（6.14%），PE slots 仍为 100%；DMA/Matrix 同时 active 为 `5,372,206`
cycles（53.72%）。no-request 窗口中，DMA L1→L1 占 `1,752,630` cycles（17.53%），DMA DDR→L1
占 `202,133` cycles；其中 opcode `0x20`（COPY_1D）单独占 `1,579,969` no-request cycles，
`TRANSPOSE_2D` (`0x23`) 占 `139,483` cycles，`PACK`/`SPLIT` (`0x24/0x25`) 合计再占
`235,311` cycles。这表明外部带宽空闲部分并非单纯 DDR wait：大量时间花在 DMA 的本地 L1
搬运/变换操作上，且当前 DMA 只有一个活动控制通路，下一步应测量并消除这些操作阻塞后续
外存请求的程度。仿真仍未输出首 token，因此仍不能给出 token/s，也无法从 prefill 阶段证明
读写全双工重叠。

对同一次运行所用的 Q25FUL2 V31 结构包 `full-token.structure.npuasm.json` 做静态命令图盘点，
共 79,535 条静态操作，其中 DMA 命令包括 14,925 条 `COPY_1D`、3,072 条 `SPLIT`、480 条
`PACK` 和 384 条 `TRANSPOSE_2D`。按包 tensor 的地址空间字段筛选，能确定为 L1→L1 的有
1,488 条 `COPY_1D`、384 条 `TRANSPOSE_2D` 和 384 条 `SPLIT`；另有 2,688 条 `SPLIT` 与
384 条 `PACK` 的源张量没有直接标注地址空间，因此不归类成 L1 本地搬运。该命令图含有
context loop，以上均是静态程序中的命令条数，不能解释为每个 token 都完整执行一次。结合
40M→50M 遥测中 COPY_1D 的 `1.58M` no-request cycles，这些具体 L1→L1 操作值得优先检查能否
并行化或由编译器直接生成目标布局。硬件侧需要让本地搬运使用独立的调度槽，同时继续复用
现有 L1 客户端/标准 FIFO；实现前必须补齐跨引擎依赖、完成事件、abort/quiescence 和 L1 冲突
验证。当前尚未作此 RTL/编译器改动，也未声称其已提高 SoC 吞吐。

进一步按 tensor dtype 与操作名拆分这 1,488 条本地 `COPY_1D`：1,248 条把 MQR4 的 INT16
epilogue 中间结果扩展为 INT32，随后供 Complex `FP32_MUL_SCALE` 消费；其余 240 条是 dynamic
state 的快照或跨投影复用。因而仅增设同宽 L1-copy 并行通道无法消除主要流量。优先候选应是
让 Complex FP32 scale 流水直接读取并符号扩展 INT16，或让 Matrix epilogue 直接产生消费者需要的
数值格式；两者都须与 CModel、descriptor dtype 校验及 F2I 输出精度合同一致后，才能改导出图。
此分析基于静态命令图，尚未证明这些转换各自占据多少实测周期，也不把它们等同于可全部删除的
命令。

### 2026-10-01：INT16 epilogue 展宽路径的硬件合同核查

对照 RTL、descriptor decoder、assembler 和 CModel 后确认，不能只把这 1,248 条 DMA 的源/目标
dtype 改成 INT16 来移除展宽：现有 `FP32_MUL_SCALE` 的公开合同要求 INT32 source/destination，
`src0_i32=1` 表示其每个 32-bit source lane 是数值型有符号整数，再由 FP32 MAC 流水转换为 binary32。
对应的 `npu_complex_fp32_mac_stream` 每次给双 lane 计算槽读取一个 64-bit source beat，按每元素
4 bytes 计算 block 和地址；INT16 source 则一个 beat 有四个元素，且当前 FP16 SIMD 模式把这些
16-bit word 当作 binary16，不能用于有符号整数转换。未经设计新的 packed-INT16 mode 就切换 dtype
会导致验证拒绝或把整数码错误解释为 half-float。

若保留 Complex epilogue，新增模式至少要一起定义：INT16 source / INT32 raw-FP32 destination 的
opcode dtype 组合、descriptor 的 integer-conversion 标志、4×INT16/beat 的元素地址和尾部掩码、
双 FMA lane 对四个 packed element 的发射/持有策略、progress 计数、L1 越界/重叠检查，以及 RTL、
CModel、assembler 和数值回归。由于结果仍经 FP32 再 `F2I` 回目标量化格式，它能减少搬运，却
保留了浮点 round-trip 的计算与舍入边界。

更直接的候选是把 MQR4 的动态输出指数、静态目标量化比例和编译期 bias 合并到 Matrix FINAL：
对每列使用共享定点 multiplier/shift，将 wide 累加值一次 RNE、饱和后直接输出目标 INT16/INT8。
这样可以同时去掉 INT16→INT32 DMA、Complex FP32 scale、FP32→INT32 `F2I` 和最后的 DMA 回写；但
只有在量化误差、bias 舍入、异常/饱和语义及流水吞吐通过同一组 CPU/CModel/RTL 门禁后才成立。
优先级应是先精确定义并验证这个 Matrix epilogue 数值合同，再决定是否实现 packed-INT16 Complex
兼容路径，不能单独将其宣称为可删除的 1,248 条操作。

### 2026-10-01：L1 本地 COPY 与 DDR DMA 的任务槽隔离审查

当前 RTL 已将满足对齐条件的 L1→L1 COPY 搬到独立 `npu_dma_l1_copy_pipeline`，内部以深度 2 的
64-bit FIFO 和最多 2 笔读/写 outstanding 流水读写；这是小型控制暂存，不是大型 LUTRAM。
但静态控制路径确认它仍占用 `npu_dma_controller` 唯一任务状态：`task_ready_o` 只在
`state_q == ST_IDLE` 时有效；L1 COPY 从 `ST_FAST_SELECT` 进入 `ST_L1_COPY_RUN`，直到子流水
`done` 才回到完成状态。因此当前改动只让一笔 COPY 内部读写重叠，没有让它与下一笔 DDR→L1
权重/KV DMA 并行，也没有消除 L1 COPY 占住 DMA task slot 的问题。

这与此前遥测中无 DDR 请求且 DMA 执行 L1→L1 操作的长窗口吻合，但现有计数仍不足以量出拆分任务槽
可隐藏多少周期。要继续逼近 90% DDR 请求活跃度，下一项硬件候选应让 local-copy 与 external-DMA
拥有独立的任务接收/完成槽，同时共用既有 L1 1R1W bank 接口并受同一地址冲突/abort/drain 规则约束；
不能通过增大 payload FIFO 或 LUTRAM 实现。编译器只在两项传输地址区间、L1 bank 冲突和生产/消费
依赖已证明独立时才允许并发，并需将完成事件分别绑定回原 command ID。验证需覆盖同一周期 local
copy 与 DDR 读、DDR 写、Matrix 访问和 Complex 访问的读写握手；统计以 DDR beat/cycle、MIF
no-request、DMA 本地转换周期、PE slot 与完整 UART token 周期为准。当前尚未实现任务槽拆分，也没有
新的吞吐或时序结果。

### 2026-10-01：Scheduler 并行派发能力核验

进一步沿 `npu_task_scheduler` 的 RTL 握手核对后，确认 Matrix 与 Complex 顶层并行不是缺少独立 dispatch valid 的问题：`dma_dispatch_valid_q`、`matrix_dispatch_valid_q`、`vector_dispatch_valid_q`、`complex_dispatch_valid_q` 分别保持；`dispatch_engine_available()` 对各引擎独立检查空槽，Matrix 还允许两个 active entry。四个 `*_task_valid_o` 也各自直接由对应 dispatch valid 和本引擎容量生成。因此 scheduler 可以同时保持 Matrix 与 Complex 的有效任务，不能把其单个 decoder 每轮扫描一个 READY slot 简化成“所有引擎串行执行”。

当前可由源码证实的串行瓶颈更窄：同一 DMA 引擎只有一个活动 controller slot；`npu_dma_controller.task_ready_o` 限定为 `state_q == ST_IDLE`，L1 COPY 持续占用状态到子流水完成。Scheduler 侧应继续生成可跨引擎重叠的依赖图；硬件下一阶段重点在 DMA local-copy slot 与 DDR external-DMA slot 分离。MIF master 当前握手已核实，具体边界见下节。拆槽仍需补 owner/tag 路由和 L1 1R1W 冲突规则，当前不宣称已经实现并行或提升带宽。

### 2026-10-01：AXI MIF 读写重叠边界核验

静态追踪 `npu_dma_controller` → MIF arbiter/FIFO → `npu_axi_mif_master` 后，确认 AXI master 已有有限全双工能力：读环可保留最多 `READ_OUTSTANDING` 笔突发（SoC 默认 8）；一笔单 beat 写由独立 `write_active_q` 上下文驱动 AW/W，并可在读地址/读数据状态中接受新的读请求。写请求只在没有活动写和待退休写响应时接受，因此它不是多写并发引擎。写 B 响应可先存入 `write_response_pending_q`，但共用的上层响应口优先返回读队列，读队列清空后才退休写响应。结论是 AXI 通道层允许一笔写与读环重叠，但请求仲裁、单写槽和响应退休仍有序列化边界；不能据此宣称实际 SoC DDR 带宽已达到 90%。

DMA controller 的限制更直接：`task_ready_o = (state_q == ST_IDLE)`，一次任务从 `ST_CHECK` 到 `ST_DONE` 期间不会接收另一项 DMA；L1 COPY 还会一直占用该 slot 到 `l1_copy_pipeline_done`。此外 `npu_single_core_top` 在 DMA、program fetch、descriptor fetch 之间有两级 MIF arbiter 和深度 2 的请求 FIFO。下一项吞吐优化应先利用现有 MIF 读环/一写上下文能力，在 DMA 层拆出互不冲突的 local-copy 与外部 DMA 任务槽，并给请求/响应附上 owner/tag；再以同一 DDR 仿真的 `AR/AW/W/R/B` 握手计数验证 overlap、排队、读响应背压与 inter-request idle。必须保留 L1 bank 冲突检查和写响应归属，不能只放宽 `req_ready` 或扩大 FIFO。

继续核对 scheduler 完成归属后，发现它对 DMA 仅保留一个 `dma_active_q/dma_active_slot_q`，所有 DMA completion 均以 `dma_done_command_id_i` 对比这一活动 task 的 command ID，再写回其结果槽。scheduler 可在该任务活动期间暂存下一条 `dma_dispatch_valid_q`，但 engine 只有一个 `dma_task_valid_o`/`dma_done_valid_i` 通道，不能让 local COPY 和外部 DMA 同时进入运行态。若新增 copy lane，接口与状态至少应拆成 `copy_dispatch/active/done` 和 `external_dma_dispatch/active/done` 两组，分别携带 command ID、故障地址、进度和 abort/drain 状态；完成顺序可以与提交顺序不同，结果必须按 ID 回到原 task slot。Compiler 只应将源/目标地址区间无别名、无数据依赖且 L1 bank 资源不冲突的两条搬运标记为可并发，默认仍维持原依赖顺序。该拆分尚未实现，当前结论来自 RTL 静态接口审查。

对当前本地流水的资格条件逐项核实后，它只接收 `COPY_1D`、rank=1、src/dst 都在 L1、dtype 相同、无转换、读写地址 8-byte 对齐、byte 数非零且为 8 的倍数、源/目标 region 均完整覆盖传输范围、地址落在 1 MiB L1 内，并且 `dp_fast_candidate_i` 为真。该资格判断在 DMA controller 的 `ST_FAST_SELECT` 执行；eligible 时才进入 `ST_L1_COPY_RUN`。因此并行 lane 不应把任意 `COPY_1D` 直接旁路给流水，而应由 compiler 用相同静态约束标注候选、硬件再次验证，不满足时按普通 DMA 路径执行或明确报错，不能错误地截短尾部或绕过 region 检查。

端口分配也有明确的增量：目前 SoC 的 `L1_CLIENTS=6`，client 1 承担主 DMA 的 L1 读写，client 5 是 copy pipeline 独立写端口；copy 的源读仍共用 client 1。要在 copy 执行期间启动外部 DMA，copy 源读需迁到新增的 L1 client 6（`L1_CLIENTS=7`），copy 写继续用 client 5，普通 DMA 继续用 client 1。`npu_l1buf_bank` 本体仍维持每 bank 一读一写 BRAM 端口，因此没有复制或多端口化大容量存储；同 bank 的读写冲突仍由现有 per-bank 仲裁处理。新增代价集中在一组浅请求/响应队列和仲裁控制，其 LUT/时序增量必须做 OOC 与全 SoC A/B，不能预设为零。

调度层候选采用显式 local-copy dispatch class，而不是仅按 DMA opcode 自动拆分：task/result RAM 中分别保存 local-copy 与 DDR-DMA 的活动槽，完成按 command ID 回写原 task；保留一个 pending dispatch 槽，避免第二组 descriptor 读取阻塞入口。只有源/目标与同时运行的 DDR DMA、Matrix、Complex 访问在依赖图上无冲突时才允许并发。测试必须实测 `copy_active && ddr_dma_active`、L1 bank 冲突/停顿、DMA read/write handshake、completion 顺序和 abort/drain；当前只有资格/接口分析，没有 RTL 修改或性能结果。

该局部优化不能单独视为 90% DDR 目标的完整方案。以 `40M→50M` 窗口为例，MIF active 为 52.82%，no-request 为 46.94%；COPY_1D 占整个窗口 1.58M cycles（15.8%）。即使理想化地把这些 COPY cycles 全部藏在原本 no-request 的周期内，MIF active 上限也仅约 68.6%，距离 90% 仍差 21.4 个百分点。实际增益还会受外部 DMA 可提前排队量、L1 同 bank 冲突和真实数据依赖限制。因此 DMA 双槽应与消除 INT16→INT32→FP32→INT32 回环、缩短 Matrix epilogue 等操作图优化配合；最终必须以整段 decode DDR active/request 指标确认，而不能用“copy 与 DMA 曾同时 active”代替目标验收。

### 2026-10-01：32K-capacity 三轮 SoC 对话运行中的相同周期遥测

远端仍在运行两份开启 DDR 时序模型的 Qwen2.5 三轮对话仿真，均为 `required_positions=343`、总生成上限 1,024，首轮 prompt 为 46 tokens、预期 61 tokens。对齐到 `sim_cycles=2,000,000,000` 的累计遥测：

| 运行 | MIF active / SoC cycles | MIF no-request / SoC cycles | Matrix PE slots | DMA-Matrix overlap / SoC cycles | AXI read beats |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout` | 47.63% | 52.15% | 794,452,992 / 794,452,992（100%） | 44.02% | 899,077,489 |
| `qwen25_soc_l1copy_three_turn_full_20260930.stdout` | 49.81% | 49.95% | 830,528,768 / 830,528,768（100%） | 46.05% | 940,313,815 |

MIF 活跃期间的读 beat 密度约 94.4%，说明 DDR 突发活跃时总线已接近饱和；全周期带宽不足主要来自没有外存请求的空洞。第二份运行在同一模拟周期处理了更多 PE slot、DMA 请求和 DDR read beats，但两个运行不是冻结 RTL/输入的严格 A/B，且都尚未出现首轮结束、token 计时或最终语义门禁标记，不能据此宣称 tokens/s 或因果优化收益。日志位于远端 `.work/logs/`，当前仍活跃。

因此下一步不增加 PE 数量：现有 Matrix 计算窗口的 PE 利用率已是 100%。应先把本地 L1 copy 从单 DMA 活动状态中解耦，让其与外部 DDR DMA 预取并行；并在同一个冻结包/输入上记录 copy-active 与 DDR request 同时成立的周期、MIF active、DDR bytes、Matrix/Complex 活跃交集和最终 token 周期。当前遥测没有 Matrix 与 Complex 同周期交集计数，不能声称二者已达到 95% 并行利用率。

### 2026-10-02：三轮 32K SoC 长测 2.93B-cycle 中期木桶快照

远端 `qwen25_soc_ddr_2tps_reusable_fix_20260930` 仍在运行，采样时已到 **2.93B SoC cycles**、host wall **162,059 s**，UART 尚未输出首个生成 token；这是仿真进度快照，不是完整 token 性能结果。累计遥测为：MIF active **1.356B cycles（46.27%）**，MIF no-request **1.568B（53.51%）**，读回 **1,279,660,520 个 64-bit beat**（10.24 GB，按 100 MHz/64-bit 单通道理论峰值折算为全周期 43.67%）。AXI AR stall 为 1,329 cycles，first-R wait 44.29M，R gap 23.01M；主要空档仍不是 AR 接收能力不足，而是 MIF 没有外存请求。

同一快照中 Matrix compute window 为 **282.23M cycles（总周期 9.63%）**，窗口内 PE slots 为 **1,128,908,288 / 1,128,908,288（100%）**；Matrix active 总计 1.496B。Complex active 为 722.48M（24.66%），其中 `ONLINE_SOFTMAX_PV` 312.10M、FP32 requant 233.64M；MQR4 ACCUM/PROFILE/REDUCE/FINAL 计数分别为 1,008.75M/187.69M/21.39M/141.27M。阶段计数是累计引擎活动量，不能简单相加当作互斥 wall-time。

host 按 DMA/Matrix/Complex active 位拆分的 MIF no-request mask 显示，1.568B 空档中约 **38.35%** 是仅 Complex active（mask 4，601.46M），**32.41%** 仅 DMA active（mask 1，508.19M），**15.14%** 仅 Matrix active（mask 2，237.36M）；三类引擎全 idle（mask 0）约 1.76%。其中 DMA active 并不代表在发 DDR 请求，可能是在做 L1 本地搬运；Complex-only/Matrix-only 也可能是在消费已驻留的 L1 数据。现有分桶尚未记录每类引擎的实际 issue/等待细分，因此下一步应将 DMA local-copy、MQR4 各阶段和 Complex opcode 的有效发射/回压周期与 MIF request 同周期采集，避免仅凭 active 信号判断计算不足。

此快照继续支持“当前 PE 数不足”的证据较弱：PE 一旦进入计算窗口便满发，但该窗口仅占总周期约 9.6%。优化顺序应先针对 MIF 请求空洞与指令依赖窗口、DMA local-copy 阻塞，以及 MQR4/Complex 活动期间是否存在可并行的独立请求；只有补充 issue/ready 计数证明计算引擎本身持续饱和并限制数据供给后，才评估加 PE。当前运行日志为远端 `.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout`；仍无 UART token、完整 decode 周期或 32K 语义结果，不能据此宣称吞吐目标通过。

### 2026-10-02：同一长测 2.97B-cycle 更新

同一远端进程 PID `62787` 在 00:56 仍为运行态；最新完整遥测记录于 00:53，达到 **2.97B SoC cycles**、host wall **164,249 s**。stdout 中有 297 条进度记录，但尚无 `SOC_QWEN25_CHAT_TOKEN`、`TURN_END` 或 `CHAT_EXIT`，因此当前仍不能计算端到端 token/s。累计值为 MIF active **1,371,841,327 cycles（46.19%）**、no-request **1,591,723,136 cycles（53.59%）**、读回 **1,294,801,719 个 64-bit beat**（10.36 GB；按全周期 800 MB/s 理论峰值折算约 **43.60%**）。AR stall 仍只有 1,329 cycles；first-R wait 44.82M、R gaps 23.28M。DDR burst 内带宽较高，限制仍主要是没有外存请求的周期。

Matrix compute window 为 **285.08M cycles（9.60% 总周期）**，其中 PE slots `1,140,311,296/1,140,311,296`（100%）；Matrix active 为 1.515B。Complex active 为 735.72M（24.77%），其中 online-softmax/PV 319.74M、FP32 requant 236.67M。DMA 与 Matrix active 同周期计数为 1.269B（42.73% 总周期）。MIF no-request 分桶中，Complex-only 为 613.07M（38.51%），DMA-only 为 514.79M（32.34%），Matrix-only 为 240.14M（15.09%），全 idle 为 28.26M（1.77%）。这些仍按 active 信号分桶，不能直接等同有效运算/等待周期；PE 数量不足的证据仍不成立，因为 PE 在有效计算窗口已满发，而计算窗口只覆盖总周期的 9.6%。

该检查点的 `accepted=3,077,038`、`matrix_done=1,957,699`、`complex_done=369,064`，长时间没有首个 UART token；据此目前无法满足“完整文字输出计时”门禁。下一步应对同一运行补足 Matrix/Complex `valid && ready` 发射、MQR4 阶段等待、DMA 外存请求有效和 program dependency wait 的互斥计数，再按首 token/prefill 与后续 decode 分窗。近期可先针对 53.6% MIF no-request 空洞和 Complex-only 区间找可提前发出的独立 DDR 预取；不应仅凭 active-mask 增加 PE。该日志是进行中快照，不是三轮语义、32K 对话或性能验收结果。

### 2026-10-02 02:06 CST：Q25FUL2 32K SoC 仿真 3.05B-cycle 检查点

远端 PID `62787` 仍运行，`qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout` 的最新进度为 3.05B SoC cycles、host wall 168,637.754 s；同文件没有 `SOC_QWEN25_CHAT_TOKEN`、`TURN_END` 或 `CHAT_EXIT` 记录，因而尚未形成首个可解码 UART token，不能计算完整文字输出 token/s。按 100 MHz 折算，累计模拟时间约 30.5 s；这不是 host 仿真 wall-time 与 FPGA 实时性能的等价换算。

该检查点 MIF active 为 1,404,456,416 cycles（46.05%），inter-request idle 为 1,642,216,313（53.84%），no-request 为 1,638,953,965（53.74%）；累计 AXI 读 1,325,572,539 个 64-bit beat，按 800 MB/s 理论总线峰值折算为全周期读带宽 43.46%。Matrix compute window 291,238,656 cycles（9.55%）；PE active/available slots 为 1,164,954,624/1,164,954,624（计算窗口内 100%）。Matrix active-step cycles 为 72,809,664；DMA-Matrix active overlap 为 1,300,153,949 cycles，但这两项按 active/phase 计数，不能替代矩阵发射率或 DDR AXI 同周期握手率。

快照与 2.97B-cycle 条目方向一致：PE 在有效发射槽内满发，DDR 空档仍以没有请求为主，AR stall 只有 1,329 cycles；因此当前数据不支持增加 PE 数量或扩大 AXI AR 能力。由于该运行自 2026-09-30 启动、仍未输出 token，且是旧构建/旧包长测，它只能用于定位症状，不作为当前 RTL 的正确性或性能验收。下一轮应冻结最新 RTL/软件/包后重跑短 prompt 的首 token，取得 UART token 与阶段周期，再执行三轮 32K 语义/性能验收。

### 2026-10-02 远端长仿真 10M 周期增量：PE 满载但单元未重叠

远端 PID `62787` 仍在同一个 `qwen25_soc_ddr_2tps_reusable_fix_20260930` 仿真中运行。对连续的
3.05B→3.06B 周期进度记录取差分，而不是使用累计平均值：10M 周期内 AXI 读取
7,743,035 个 64-bit beat（单读通道峰值的 **77.43%**），MIF active 8,160,097 周期（**81.60%**），
no-request 1,806,267 周期（**18.06%**），AR stall 为 0。忙时读 beat 密度约 94.9%，所以主要可见
缺口仍是没有发出 DDR 请求的周期，不是 AXI AR 接收阻塞。

同一窗口 Matrix compute window 为 3,642,688 周期，PE active/available slots 为
14,570,752/14,570,752（**100%**）；DMA-Matrix active overlap 为 5,012,382 周期。Matrix 与 Complex
同周期活动计数为 **0**，DDR 读写握手重叠也为 **0**。MIF no-request 的 engine-mask 增量中，
“仅 Matrix active”占 1,567,624/1,806,267（**86.8%**）；“仅 DMA active”80,512，“两者都不 active”
85,011。此处“仅 Matrix active”意味着现有计算正在消耗已驻留面板，而不是 PE 空转；它提示下一块
权重/激活预取没有覆盖全部矩阵计算窗口。10M 周期内 Complex active 仍有任务完成增量，但没有
与 Matrix 重叠。

因此此证据支持先优化编译器/搬运调度的前瞻性：尽量在当前矩阵 tile 运算期间发出下一 tile 的
DDR 读取，并验证 DMA local-copy 与 external-DMA 是否被同一 controller slot 阻塞；同时检查
生成指令图中可提前执行的 Complex 工作。不能据此宣称 90% DDR 或 95% Matrix/Complex 双引擎利用率
已达成，更不能单凭此窗口推断端到端 token/s。仿真仍未输出 `SOC_QWEN25_CHAT_TOKEN`，这是运行中
遥测而非完整 token 验收。

### 2026-10-02 MQR1/MQR4 缩放资源复用与吞吐匹配核验

检查 `npu_matrix_direct_array_controller` 与 `npu_matrix_mqr4_controller` 后，MQR1 与 MQR4
虽然都包含定点缩放，但其吞吐合同和实现结构不同，不能把“同属 Matrix 的乘法器”直接等同为
可互换资源：MQR1 的 `npu_matrix_requant_pipeline` 每拍接收并输出 **32 个 INT32 lane**；MQR4
则实例化 **4 个** `npu_matrix_mqr4_scale_mul`。MQR4 的窄输入路径把 24-bit 有效 Q31 系数按
3 个字节逐拍乘入累加器，再用两个收尾状态组合结果；控制器还按每批 4 列执行
`ACC_PREP → ACC_MUL_REQ → ACC_MUL_WAIT → ACC_COMMIT`。宽 64-bit REDUCE 路径还要处理高低
两个 32-bit limb。MQR4 的 4-lane 迭代器不能承接 MQR1 的 32-lane 每拍吞吐；直接共享会把
MQR1 降为多拍输出，违背现有吞吐合同。

该结构同时给出一个待实测的 MQR4 速率风险：每个 16 列输出块需分成 4 批，每批由 4 个缩放
lane 处理；每个窄乘法自身有 5 个算术/收尾周期，外加控制器准备、请求、提交状态。相比之下，
当前 4 个物理 PE、W4A8 每 PE 8 MAC/cycle 的阵列峰值为 32 MAC/cycle，K=128 的理想乘加发射
下界为 4 cycle。此对比只是 RTL 静态服务率估算，不是端到端实测，因为 MQR4 可以在当前 group
缩放时启动下一 group 的 Direct 子任务，实际遮蔽量取决于 `PIPE_WAIT`、L1 请求及 profile
依赖。下一步应增加互斥的 MQR4 计数：各 group 的 Direct issue/等待周期、缩放器 busy/ready、
ACC 状态周期和两者交叠周期；以同一 DDR timing SoC 包按 group 统计，确认其是否限制 PE 发射，
再评估把窄乘法改成 4-lane、II=1 的流水乘法。该流水候选必须保留独立的 64-bit REDUCE 语义，
并用完整 MQR4 数值回归、PE slot 统计、面积及 100/120 MHz 时序 A/B 验收。

因此，面积优化不以 MQR1/MQR4 直接共用缩放器为优先方案。MQR1 与 MQR4 面积分别优化，只有
实测发现两个执行路径存在空闲窗口、且共享不降低 32-lane MQR1 服务率时，才继续评估低层子算术
复用。当前没有修改 MQR1/MQR4 缩放 RTL，也没有新的吞吐或 LUT 收益数据；上述结论是 RTL
结构审查和服务率估算，需由下一轮计数验证。

随后在本机用独立 `.work/mqr4_overlap_probe_20261002/short_direct_pass/` 探针验证测试偏差：
保留原 group-pipeline test 的 descriptor、L1 backpressure、数值返回和 error/drain 场景，只把
正常场景 fake Direct child latency 由 64 改为 4 cycles，错误场景仍保持 64。短延迟场景全部
功能检查通过，4 个 group 的 task 为 368 cycles；Direct 启动间隔是 **7、76、76 cycles**，
Direct busy 与 MQR4 scale start 的交集为 **0 cycles**。原始 64-cycle fake latency 回归仍通过，
启动间隔为 **67、76、76 cycles**、交集 8 次。可见现有 overlap 门禁由 64-cycle fake child
延迟制造，不能作为 MQR4 与短 K group PE 可重叠的证据；短延迟模型中启动下一 group 后，后续
group 约每 76 cycles 才能启动一次。

该探针中的 4-cycle child 只是 W4A8、K=128、32 MAC/cycle 的理想算术服务时间，不包含真实
Direct controller 的 L1/operand/状态机开销；因此 76-cycle 间隔是对 MQR4 控制/scale 子系统的
压力结果，不是实际 SoC PE 发射间隔。它足以要求下一步给**真实 Direct Array + MQR4 controller**
做同样的 group timestamp/PE issue 计数：同一 descriptor 下分别记录真实 Direct 启动/完成、PE
valid-ready 发射、ACC scale busy/ready 和间隙。如果实测真实 Direct child 仍长于 76 cycles，
当前缩放可被隐藏；若短于该值，窄 scale II=1 化才能带来实际吞吐收益。该探针只存在于 `.work`，
没有改动生产 RTL 或原始回归文件，也没有据此声称 SoC 利用率提升。

### 2026-10-02 本机 Matrix Direct/MQR4 实际层级回归

对当前工作区 RTL 运行 `make -C rtl/engines matrix-direct-array`，全量通过。Qwen grouped-K
profile 的 PE slot 统计仍是满载：K=256、896、1024、1280、4864 时分别为
512/512、1,792/1,792、2,048/2,048、2,560/2,560、9,728/9,728。K=4864 案例总任务
3,547 cycles，其中 compute 2,090、compute drain 456、quant drain 710；所以 PE 在 compute
窗口内没有缺发射，但这不等价于 PE 占完整任务周期的 95%。下一步应优先找出 group 间尾部、量化排空
与下一组输入预取之间能否重叠。

另运行实际 `npu_matrix_engine` 集成的 `tb_npu_matrix_mqr4_engine`，覆盖 MQR4 v2/v3、
compact-wide、N=17 尾列、dense shift 和 Direct Array 复用，回归通过。测试中记录到 Direct
任务 4 次、`matrix_pe_issue` 64 次；v3 的 16 列 ACCUM 为 431 cycles，缓存后的 1 列 ACCUM 为
305 cycles，16 列 PROFILE/REDUCE/FINAL 分别为 132/139 cycles，N=17 尾列 FINAL 为 43 cycles。
这些周期包含测试平台单拍 L1 模型的服务延迟，不能外推为 DDR SoC 周期或 token/s；它们确认了功能
路径真实复用 Matrix Direct，并给后续统一 group timestamp/PE issue 计数提供基线。执行产物和日志在
`.work/mqr4_actual_probe_20261002/`，Direct Array 回归产物在
`.work/goal_progress_matrix_20261002/`。

### 2026-10-02 远端完整 SoC 仿真的 MIF 空闲归因快照

继续轮询远端 PID `62787` 的 `qwen25_soc_ddr_2tps_reusable_fix_20260930`。在累计
3.49B SoC cycles 时进程仍存活，统计窗口为该进程启动至当前的累计值，不能与前文 10M-cycle
局部窗口混用。累计 MIF active 为 1,591,763,124 cycles（**45.61%**），no-request idle 为
1,890,775,953 cycles（**54.18%**）；AXI 首拍等待 51,996,649（1.49%）、R beat gap
27,004,167（0.77%）、R backpressure 1,562,778（0.04%）。读通道没有明显持续 backpressure，当前
首要现象仍是大量周期没有 MIF 请求。

以 no-request 时刻的 `{DMA, Matrix, Complex}` active 位统计归因：仅 DMA 活跃 595,049,031
cycles（该 idle 集合的 31.47%），仅 Matrix 活跃 278,629,984（14.74%），仅 Complex 活跃
758,558,384（40.12%）；DMA+Matrix 活跃但 MIF 空闲为 132,298,353（7.00%），其余 mask 合计约
6.7%。这说明 MIF 空闲不是单一“Matrix PE 没算”：Complex-only 窗口占比最大，DMA-only 窗口也很大，
需结合对应指令是否只访问 L1、是否可提前发出下一权重读取再判定可回收量。

DMA 地址空间归因中，L1→L1 为 764,395,912 cycles（总 SoC cycles 的 21.90%），DDR→L1 为
52,918,877（1.52%），L1→DDR 为 459,850（0.01%），DDR→DDR 为 0。L1→L1 传输本身不产生 DDR
请求；它可能与计算重叠，因此这 764M cycles 不能直接视为可挽回的 DDR 空泡。当前 DMA 控制器在
`ST_L1_COPY_RUN` 独占一个 task slot，普通 DDR DMA 不能在该 slot 内执行；L1 copy read 和 write
分别占 DMA 常规 L1 client 与专用 copy-write client。若后续要并行化，需先增加独立的 copy-read
client/上下文并保留 L1 bank 仲裁及错误排空，不可只放开 `task_ready`。

同一累计快照中 Matrix compute window 为 332,543,616 cycles，PE slots
1,330,174,464/1,330,174,464（**compute window 内 100%**），但该窗口仅占总 SoC cycles 的
9.53%；DMA-Matrix active overlap 为 1,470,481,351 cycles。PE 在发射窗口不缺槽，端到端吞吐仍主要
需要靠跨任务预取与调度填充 MIF 无请求区间，而不是减少 PE 或把 MQR1/MQR4 运算移出硬件。这个累计
测试尚未出现 `SOC_QWEN25_CHAT_TOKEN` 标记，不能作为 token/s 或对话通过结果。日志为远端
`.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout`。

### 2026-10-02 远端长测 3.55B 周期快照

同一远端仿真 PID `62787` 仍在运行。最新完整遥测为 3.55B SoC cycles、host wall 196,309.954 s，
仍没有 `SOC_QWEN25_CHAT_TOKEN`。以 100 MHz 折算为 35.5 秒模拟时间，但这不是 token 延迟；长测尚未
完成首 token，因此不能报告 token/s。

累计 MIF active 为 1,613,077,288 cycles（45.44%），MIF no-request 为 1,929,357,893（54.35%）。
AXI AR stall 仅 1,562 cycles，first-R wait 52,701,841（1.48%），R beat gaps 27,376,726（0.77%），
R backpressure 1,592,406（0.045%）；数据返回通道不是当前主要阻塞点。读回 1,522,488,875 个 64-bit
beat，约 12.18 GB，相对 100 MHz、64-bit、35.5 秒的 28.4 GB 理论单通道数据量约为 42.9%。这表示
DDR 实际有效利用率仍远低于 90%，但不能把 MIF no-request 全部算成可回收 DDR 空泡，因为其中有些周期
是计算或 L1 内部流量。

PE 仍在矩阵 compute window 内满槽：1,340,441,088/1,340,441,088 个 PE slots；但 compute window
仅 335,110,272 cycles（总周期的 9.44%）。MQR4 累计 ACCUM 1,202,212,266 cycles（33.86%），其中
profile 223,684,258（6.30%）、final 168,344,121（4.74%）、Direct wait 114,227,939（3.22%）；
Complex online-softmax-PV 累计 433,768,052 cycles（12.22%）。DMA-Matrix 活跃重叠为
1,492,544,486 cycles（42.04%），说明已有较多并行，但仍无法把矩阵计算窗口扩展到整体任务的大部分
时间。

no-request 按 `{DMA, Matrix, Complex}` mask 归因后，DMA-only 为 605,524,523 cycles（no-request 的
31.39%），Matrix-only 为 282,268,115（14.63%），Complex-only 为 778,439,987（40.35%），
DMA+Matrix 为 134,655,565（6.98%），其余 mask 合计约 6.65%。Complex-only 最大，但这不表示 Complex
应当等待 DDR：需要按执行中的 opcode 和 L1/DDR 地址空间判断它是在消费本地数据还是存在权重缺供。
DMA-only 中 L1→L1 传输相关的 no-request 计数达 778,058,159 cycles（总周期 21.92%），应优先检查
是否有可与外部 DDR 传输并行的拷贝请求/上下文；简单增加 AXI 带宽对此类窗口无帮助。

当前结论仍是供给与调度/数据组织问题优先于 PE 数量不足：PE 的窗口内利用率为 100%，而外存有效带宽
约 42.9%、矩阵 compute window 约 9.44%。下一步须把上述 DMA-only 与 Complex-only 区间按静态命令和 DMA
地址范围映射，量出权重唯一读取量、重读量及 L1→L1 可并行区间，再调整编译器的 prefetch/weight
reuse 和 DMA copy 调度。现有日志 `.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout`
仍无 token 输出，当前证据不能证明 SoC 语义或性能验收通过。

### 2026-10-02 prefill 权重复读量与批处理缺口

上述 DDR 字节数与聊天软件的 prefill 调用结构相符。SoC 测试输入为 46 个 prompt token；在缓存未命中时，
`qwen25_static_full_chat.c` 对每个 token 都调用一次 `qwen25_full_run_token()`，即完整执行一次单位置
模型图，再将最后一个 prompt token 的输出作为首个生成 token。不会跨 prompt position 保留各 Linear 的
权重面板，因为 1 MiB L1 只够容纳当前投影工作集，完整 W4 权重镜像约 247 MB。

对相邻的 Q25FUL2 prefetch-fix 结构做静态 DMA 地址审计：单份图权重区间为 246,980,608 B，权重地址区间
没有图内重复读取；图内所有外部 DMA 为 267,198,400 B。将单图权重读量乘以本轮 46 个 prompt token，得到
11,361,107,968 B，约占 SoC 已观测 12,179,911,000 B DDR 读量的 93.3%。两者不是逐事务完全相同的镜像
（审计的是相邻结构版本、长测还包括 KV/输入与控制数据），但数量级与比例强烈支持“prompt prefill 每个
位置重复读全量权重”为首要流量来源。这个 93.3% 是基于静态图和输入长度的估算，不是地址级 SoC 总线
trace 的逐项证明；当前累计日志尚未输出首 token。

再用整张图的读量交叉核对：12,179,911,000 B / 46 个 prompt token = 264,780,674 B/token，和静态图
267,198,400 B/token 相差约 0.9%。截至 3.56B cycles 的 DDR 读量相当于约 45.58 张静态图；日志仍没有
token 输出，与 46-token prefill 正在逐位置执行的流程一致。这比只比较权重区间更支持“每个 prompt
位置重放一次完整图”的判断，但 SoC 端目前没有按 program invocation 输出地址级流量计数，精确归因仍待
下一轮 trace 验证。

已有硬件/编译器原语提供了一个可验证的减流量方向：MQR4 v4 descriptor 和
`build_mqr4_v2_tiled_document(batch_rows=2..4)` 支持同一权重面板服务多行输入，逐行保留 A8 scale、状态和
累加器；但 Qwen2.5 完整 token exporter 调用该 lowering 时仍使用默认 `batch_rows=1`。因此它目前只是一项
底层能力，不等于 prefill 已批处理。下一步应先对 4-token prompt chunk 构建 block-aware batched prefill
原型：跨行复用同一 QKV/MLP W4 面板，保留每行独立的 K/V 写入，并让 causal attention 对每行只看见此前
已提交及 chunk 内前序 K/V。验收需逐行对照现有单 token 图的量化输出、KV 内容及 next-token logits；若
Complex 的 causal attention 行批处理不成立，则退回 2 行或只批处理纯 Linear，不能跳过因果 mask。按
当前权重读量估算，理想 4 行批处理可把 prompt 权重搬运从约 11.36 GB 降至约 2.84 GB；实际收益还要扣除
批内中间激活、KV 和 descriptor 流量，不能直接换算成 4 倍端到端加速。

面积侧也暂不应用牺牲吞吐的 PE 削减：当前 M/V OOC 的三个最大层级仍是 PE array 25,923 LUT、MQR1
requant pipeline 25,801 LUT、MQR4 controller 16,988 LUT，合计占 94,032 LUT 的约 73%。已测的组合面积
候选可降到 89,767 LUT，但 100 MHz WNS 仍为 −0.229 ns，不能进入生产 RTL。故近期优先复用现有 batch
能力减少 prefill 权重复读；面积只继续评估能维持行吞吐并改善时序的 MQR1/PE 结构。

随后复查远端同一仿真：PID `62787` 仍存活，累计推进到 3.56B SoC cycles，stdout 的 token 和 turn-end
marker 仍均为 0。该进程没有被重启，日志仍为
`.work/logs/qwen25_soc_ddr_2tps_reusable_fix_20260930.stdout`；因此本节的重复权重估算仍是优化依据，
不是已经在 batched prefill 上验证过的收益。

该进程随后以 `SOC_QWEN25_FULL_FAIL step=2000 rc=5` 退出，终态不是卡死。`step=2000` 是首 token
oracle 检查点，`rc=5` 对应 `QWEN25_FULL_ETOKEN`；旧固件把输出 token 越界、首 token 与 oracle 不同、
以及 token 回调次序不一致都折叠成同一个错误码。退出前达到 3.57B SoC cycles、host wall
197,456.370 s，仍无有效 token/TURN_END 输出，故完整推理功能与吞吐门禁均未通过。已在 full-chat
固件的失败分支增加 expected/actual/result/oracle_mismatch/program_cycles 诊断字段；远端 RV64 `-O3`
固件构建通过。下一次 full SoC 复跑才能取得实际首 token 并区分数值误差与事件协议错误。

### 2026-10-02 修正 L1→L1 空闲计数口径

复核 `tb_npu_rv64_soc_chat.cpp` 后发现，既有 `dma_no_req_l1_l1` 是 MIF no-request 增量按采样时 DMA
源/目标 address-space 分类的累计值；它没有要求当前 DMA opcode 为 COPY_1D，因此不能直接表述为
“L1→L1 copy busy/stall cycles”。静态 Q25FUL2 图中实际的 L1→L1 `COPY_1D` 共 1,488 条，传输元素计数
合计 311,712 B/图；按 46 位置估算约 14.3 MB。这个字节量与此前将 780M no-request cycles 直接描述为
copy 活动之间不匹配，故不再用该旧计数判定 copy 是首要周期瓶颈。

仿真器新增 `dma_l1_l1_copy_active_cycles` 与 `dma_l1_l1_copy_no_request_cycles`，只在 DMA active、
opcode=`COPY_1D`、src/dst space 均为 L1 时计数。远端 `qwen25-soc-chat-build` 使用 O3/32 个构建任务
完成，随后 `qwen25-soc-chat-uart-smoke` 通过（42,694 SoC cycles，DDR timing model enabled）；构建与
smoke 日志为 `.work/logs/qwen25_soc_chat_instrumented_build_20261002.log` 和远端命令输出。当前 PID
`62787` 仍运行旧的完整测试二进制，因此新 opcode 计数只能用于下一次启动的 SoC profiling，不能回填
当前长测。

### 2026-10-02 远端 L1-copy 三轮长测进度快照

远端 PID `319680` 仍在运行，stdout 为
`.work/logs/qwen25_soc_l1copy_three_turn_full_20260930.stdout`。最近一次完整进度行达到
**3.00B SoC cycles / 169,523.8 host seconds**，程序图累计提交/完成为 **77,970/77,962**，
UART token marker 仍为 0；因此它尚未完成首 token 语义检查，不能计作性能通过。命令图总数为
79,535，当前接近图尾，但需等完整程序完成才能判断是否卡在最终依赖或 token 回调。
从 `/proc/319680/environ` 复核到该进程的 `NPU_SOC_PROGRESS_CYCLES=100000000`、
`NPU_SOC_MAX_CYCLES=20000000000000`；因此 stdout 的大检查点间隔来自启动配置，短时间 tail 无新行
不能单独作为卡死依据。当前进程仍约占用两个 CPU 核，保持原任务运行。

同一进度快照累计 DDR 读 **1,366,983,112 个 64-bit beat**，即 10.94 GB；按 100 MHz、64-bit
单通道的 800 MB/s 理论峰值和 30 s 仿真时间折算，全程平均读带宽约 **364.5 MB/s（45.6%）**。MIF
active 为 1.448B cycles（48.3%），no-request 为 1.545B cycles（51.5%），AXI AR stall 仅 1,399
cycles；现象仍指向请求供给空洞，而非地址通道拥塞。Matrix active 为 1.597B cycles，但有效
compute-window 约 302M cycles（10.1%）；PE slots 在 compute window 内为满占用。DMA 与 Matrix
active overlap 约 1.338B cycles，但这不是 DDR handshake overlap 的等价指标。新的精确 L1-copy
opcode 计数不在这个旧仿真二进制中，需下轮运行采集。

同一 PID `319680` 后续进度行达到 **3.10B SoC cycles / 175,162.3 host seconds**；在 2026-10-02 11:08 CST
复核时进程仍存活并使用约 2 个 CPU 核，但 stdout 自 10:43 CST 的该进度行后尚未再刷新，token/turn-end marker
仍为 0。按 100 MHz 折算仿真时间 31.0 s，累计 DDR 读为 **1,407,385,451 个 64-bit beat（11.26 GB）**，
等效平均约 **363.2 MB/s**，约为单通道 800 MB/s 理论峰值的 **45.4%**。MIF active 为 1.491B cycles
（48.1%），no-request 为 1.602B（51.7%）；AR stall 仅 1,469 cycles，R first-wait、R gaps 和 backpressure
分别约占全周期 1.57%、0.82% 和 0.05%。这些计数进一步说明瓶颈是请求未持续供给，而非 AXI 地址通道阻塞或 DDR
响应反压。Matrix compute window 为 311.0M cycles（10.0%），其中 PE slot 仍为 100%；DMA-Matrix active overlap
为 1.378B cycles（44.5%）。因此当前优先级仍是让下一组权重/参数在计算窗口前就绪、缩短 MQR4 profile/epilogue
与命令边界空洞，并提升 prefill 权重跨行复用；增加 PE 数不会修复该空洞。由于当前仿真二进制没有精确的
L1→L1 COPY_1D 计数，不能据 `dma_no_req_l1_l1` 推断 copy 占时，也不能把 active overlap 当成 DDR 读写握手重叠。

为取得可直接衡量全双工和 COPY_1D 的新数据，远端已用当前 `tb_npu_rv64_soc_chat.cpp` 构建交互式
Verilator 仿真器（O3、32 个 build jobs、2 个模拟线程），并启动 Q25FUL2 32K 包的真实“你好”首 token 运行，
最大生成 1 token。新 binary 已确认带有 `axi_read_write_overlap_cycles`、
`soc_ddr_read_write_overlap_cycles` 和 `dma_l1_l1_copy_active_cycles` 计数；当前运行停在 prefill，尚无 token
结果。stdout 为 `.work/logs/qwen25_soc_telemetry_nihao_1token_20261002.stdout`，详细仿真遥测为
`.work/logs/qwen25_soc_telemetry_nihao_1token_20261002.sim.log`，退出状态文件为同名 `.exit`。这组短输入测试
用于隔离一轮 prefill/decode 的吞吐和全双工计数，不替代 3 轮长对话验收。

旧二进制的 no-request engine mask 还能细分空闲成因：在 1.602B MIF no-request cycles 中，Complex 单独 active
（mask=4）为 **689.0M（43.0%）**，DMA 单独 active（mask=1）为 **409.3M（25.6%）**，Matrix 单独 active
（mask=2）为 **261.1M（16.3%）**，DMA+Matrix 同时 active（mask=3）为 **124.1M（7.8%）**；包含 Complex
的其他组合合计约 5.5%。这个 mask 表示 MIF 无请求时哪些 engine 的 active 信号为高，不代表对应 engine 正在
等待 DDR：尤其 Complex-only 很可能是在消费已驻留 L1 数据。要判断是否能利用该时间预取下一阶段输入，仍需结合
新测试的 `matrix_complex_overlap_cycles`、DDR read/write handshake overlap 和每个 opcode 的 L1 stall，而不能
仅凭 mask 做硬件修改。
# 2026-10-02 长测进程核验与 3.1B 周期遥测快照

按远端进程的 stdout 文件描述符核验后，当前有两条不同仿真，不能混用日志：PID `319680` 从
2026-09-30 运行三轮完整对话，实际输出为
`.work/logs/qwen25_soc_l1copy_three_turn_full_20260930.stdout`；PID `1209475` 于 2026-10-02
启动单轮 32K ChatML 诊断，实际 stdout 目前通过管道输出。之前按 `telemetry_nihao` 文件名将两者
关联的判断有误，该文件不是 PID `319680` 的输出。

PID `319680` 的最新遥测快照为 `sim_cycles=3,100,000,000`、`host_wall_seconds=175,162.291`
（仿真主机约 48.7 小时）。截至该快照，stdout 没有 `TOKEN`、`TURN_END`、`PASS` 或 `FAIL` 标记，
因此尚无完整输出 token/s 结果。仿真仍在运行，不能因当前无 token 就判定进程卡死。

该快照累计读取 `1,407,385,451` 个 64-bit DDR beat，约 11.26 GB；MIF active 为
`1,491,100,532` cycles（48.1%），no-request idle 为 `1,601,908,251` cycles（51.7%）。按
100 MHz 等效估算，平均读取约 363 MB/s；MIF 忙碌期间约 755 MB/s，接近 64-bit、100 MHz 接口
的 800 MB/s 峰值。主要缺口是供请求的周期不足，不是忙时 DDR 读带宽不够。

Matrix compute window 为 `311,037,760` cycles（总周期约 10.0%），其中记录的 PE active slots
与 available slots 均为 `1,244,151,040`，即该计数口径下计算窗口内为 100%。这不表示全运行期间
PE 维持 100% 活跃：Matrix active-step 为约 77.8M cycles，且 Matrix compute window 仅覆盖总周期
的一成。DMA 活跃约 2.112B cycles，DMA-Matrix overlap 约 1.378B cycles；Complex active 约
822.0M cycles。这个快照支持“先增加请求密度、减少权重/面板重复取数并提高 Matrix/Complex
跨阶段重叠”的方向，目前不支持增加 PE 数量。

PID `1209475` 设置了 `NPU_SOC_PROGRESS_CYCLES=100,000,000`，运行 36 分钟时仍低于首个进度打印
点属于正常观测窗口；它和 9 月 30 日长测是不同测试。后续性能报告应继续按各进程的实际 stdout
句柄与同一运行的 progress counter 关联，并以完整可见文字的 token 计时为准。

## 2026-10-02 最新长测遥测：3.2B 周期

再次确认 PID `319680` 仍是 9 月 30 日启动的三轮完整 SoC 对话仿真，进程存活；对应
`.work/logs/qwen25_soc_l1copy_three_turn_full_20260930.stdout`。最新检查点为
`sim_cycles=3,200,000,000`、`host_wall_seconds=180,735.726`。该 stdout 目前仍没有
`SOC_QWEN25_CHAT_TOKEN`、`TURN_END` 或 `EXIT` 标记，因此没有可报告的首 token 延迟或 token/s，
不能将这次长测判为语义或性能通过。

累计 DDR 读取为 `1,447,185,943` 个 64-bit beat，即约 **11.58 GB**。以 100 MHz 仿真时间
32 s 计算，平均读带宽约 **361.8 MB/s（理论 800 MB/s 的 45.2%）**。MIF active 为
`1,533,280,808` cycles（47.9%），无请求 idle 为 `1,659,529,389` cycles（51.9%）；DMA-Matrix
active overlap 为 `1,417,807,467` cycles（44.3%）。与 3.1B 检查点趋势一致：MIF 忙碌时吞吐已
接近接口能力，主要缺口仍是请求没有持续供给，故不应仅凭平均 DDR 带宽就加 PE。

本次矩阵计数为 compute window `319,236,224` cycles（总周期 10.0%）、active step
`79,809,056` cycles（总周期 2.49%）；在计数器的 available-slot 口径下，active/available PE
slots 为 `1,276,944,896 / 1,276,944,896`。这表示被计入矩阵 compute window 的 PE 槽位满占用，
不代表 PE 覆盖总 SoC 周期 95%。下一步诊断应把命令/descriptor 取指空洞、DMA 下一块请求启动、
MQR4 profile/epilogue 空档分别计周期，并以实际 DDR R/W handshake 重叠判断全双工效果。

## 2026-10-02 新遥测二进制的 200M-cycle ChatML prefill 检查点

远端 PID `1209475` 使用加入 DDR 读写握手重叠、Matrix/Complex 同周期和 L1-copy opcode 计数的
SoC 仿真器，加载已知可运行的 v31 Q25FUL2 包，输入完整 30-token ChatML“你好”前缀，限制生成 1 token。
进程仍在运行；最新 stdout 只到 `sim_cycles=200,000,000`，还没有生成 token 或 turn-end 标记，因此这不是
完整对话或吞吐验收结果。

该检查点有 805,173,360 B DDR 读流量。按 100 MHz、64-bit 单通道峰值 800 MB/s 和 2 s 仿真时间计算，
全窗口读带宽为 **402.6 MB/s（50.3% 峰值）**；MIF active 为 106,640,171 cycles（53.3%），忙时读带宽约
**755 MB/s（94.4% 峰值）**。这再次把主要缺口定位为 MIF 不活跃、没有持续请求的周期，而不是忙时 DDR
带宽不足。Matrix compute window 为 22,249,792 cycles（11.1%），PE slots 为
88,999,168/88,999,168（窗口内 100%）；Complex active 为 37,082,053 cycles（18.5%），但 Matrix 与
Complex 仅重叠 2,624,375 cycles（1.31%）。DMA-Matrix active overlap 为 98,718,182 cycles（49.4%），
但 DMA active 信号不等于外部 DDR 握手。`soc_ddr_read_write_overlap_cycles=0`，当前仅有 4,672 个写 beat，
所以这个早期 prefill 检查点尚不足以判断完整执行图的全双工能力。

同日的 compiler gate/up overlap 候选隔离测试也未通过：禁用新增 gate/up overlap helper 后导出的 v34 包，
完整 30-position CModel ChatML 回放已结束，**每个位置都输出 token `311`**，最终生成 `311`；这与 v31
首位输出 `38941` 及其“你好”轨迹不符。包 manifest 因 `full_24_layer_cmodel_numeric_validation` 失败而标记
`structural_compile_only`。该候选不应用于 SoC 性能测试。当前有效基线应继续使用经过 CModel 验证的 v31，
而编译器调度更改必须先通过整段 prompt teacher-forced 数值门禁，再做 SoC A/B。测试日志为远端
`.work/logs/qwen25_soc_telemetry_nihao_1token_20261002.sim.log` 与
`.work/logs/qwen25_cmodel_gateup_baseline_v34_nihao_1token.log`。进一步禁用
`_batch_mqr4_weight_prefetch` 的 v35 隔离包仍在前 9 个位置都输出 `311`，所以权重面板合并/环槽重排
不是该回归的充分解释；CModel 在第 9 位后停止以节省远端计算。v35 同样被 fail-closed，日志为
`.work/logs/qwen25_cmodel_unbatched_weights_v35_nihao.log`。下一项 A/B 正在使用 HEAD 版 reusable
attention builder，单独排除本地新加入的 KV chunk 预取和并行 PV 命令。

## 2026-10-02 v32 L1 索引修复包的 10M-cycle 早期检查点

远端 PID `1434138` 使用 v32 Q25FUL2 包和带 `SOC_NPU_GATHER_DIAG` 的 SoC 仿真器，输入两个 token，
检查动态 token 索引是否能连续经过两个位置。10M 周期检查点 `host_wall_seconds=550.806` 时，仿真仍在
第一个输入位置，尚未触达旧故障的第二位置；没有 MIF fault，因此只能说明首段运行尚未报错，不能作为
回归通过。该进程随后仍在运行，最终结论须等到 `INPUT_READY index=1` 或 fault/exit。stdout 为
`.work/logs/qwen25_soc_gather_fixed_l1_20261002.stdout`。

该检查点累计 DDR 读 `4,799,280` 个 64-bit beat，即 `38,394,240 B`；按 10M 个 100 MHz SoC 周期和
64-bit 单拍峰值 800 MB/s 计算，全窗口读带宽约 **383.9 MB/s（48.0% 峰值）**。MIF active 为
`5,103,030` cycles，按忙时窗口折算读速率约 **752.3 MB/s（94.0% 峰值）**。DDR 写只有 320 beats，
`soc_ddr_read_write_overlap_cycles=0`；写流量过少，当前样本不能判断读写全双工能力。

Matrix compute window 为 `629,568` cycles（总周期 6.30%），PE slot 为
`2,518,272/2,518,272`（窗口内 100%）；Matrix active 是 `6,165,340` cycles，Complex active 是
`2,299,701` cycles，二者同周期仅 `169,666`（总周期 1.70%）。DMA-Matrix active overlap 为
`5,136,910` cycles（51.37%）。因此该阶段 PE 计算窗口内没有观测到槽位空转，但计算窗口占比低；
单看 active 计数不能据此认定增加 PE 有益。

需要注意，仿真器输出的 `mif_no_req_maskN` 编码是引擎活动位掩码：bit 0=DMA active、bit 1=Matrix
active、bit 2=Complex active，并非 MIF client 编号。该样本中 mask 4（仅 Complex active）占
`1,750,775` cycles，mask 2（仅 Matrix active）占 `986,643` cycles；这些周期表示引擎在运行而 MIF
没有请求，不等同于请求被仲裁器或 DDR 阻塞。后续归因应结合 DMA opcode/state、L1 数据驻留和实际 DDR
握手判断，不能把“引擎 active + MIF idle”直接视为 DDR 请求供给不足。当前样本是单位置早期区间，
不能外推为完整 token 的 90% 带宽利用率或 1.9 token/s 结论。

同一进程推进至 20M 周期后，仍只有 `INPUT_READY index=0`，没有 fault。第二个 10M 周期窗口新增
`4,768,933` 个 DDR 读 beat（约 38.15 MB），按 0.1 s 仿真时间折算 **381.5 MB/s（47.7% 峰值）**；
MIF active 为 `5,070,055` cycles，忙时速率约 **752 MB/s（94.0% 峰值）**。新增 PE slot 为
`2,507,776/2,507,776`，Matrix compute window 为 `626,944` cycles（6.27%）；Matrix/Complex 重叠
`178,059` cycles（1.78%），DDR 读写同拍仍为零（本窗口仅新增 320 个写 beat）。与第一个 10M 窗口
基本一致：忙时数据通路接近峰值，窗口平均值偏低；当前证据仍是第一位置执行阶段，尚不能据此判断
长 token 下的最终瓶颈或 SoC token/s。

### 2026-10-02：v32 连续输入位置 GATHER 修复与完整两 token 计数

`qwen25_soc_gather_fixed_l1_20261002.stdout` 已终止并以 `VERILATOR_SOC_QWEN25_CHAT_PASS` 收尾，
输入位置 0、1 均到达 `INPUT_READY`，没有再出现此前第二位置触发的 `GATHER_ND` 越界地址。该包将
4-byte `full_token_index` 移至 1 MiB L1 末尾的保留槽；这证明修复后的两位置程序能完成连续 gather，
但输出 token `14, 16` 没有与 Python/AWQ oracle 做语义比对，因此不能作为回答正确性验收。

两个输出位置分别记录 **62,563,353** 和 **62,660,737 SoC cycles**，100 MHz 下约 **1.60 token/s**；
均比 1.9 token/s 门限 `52,631,579 cycles/token` 多约 9.9M cycles（约 18.9%）。整段 DDR 读
800,617,960 B / 187,113,334 NPU cycles，平均约 **427.8 MB/s（53.5% 的 800 MB/s 峰值）**；
MIF active 为 106,127,498 cycles，忙时约 **754 MB/s（94.3% 峰值）**。MIF no-request 为
80,571,926 cycles（43.1%），说明主要损失出现在请求没有持续供给的空档，而不是忙时 DDR 数据通路。

Matrix compute window 22,158,336 cycles（11.8%），PE slots 为
88,633,344/88,633,344（计算窗口内 100%）；Matrix/Complex 同周期仅 2,656,105（1.42%），
DMA/Matrix 重叠为 96,342,019 cycles（51.5%），DDR 读写重叠为 0（写流量仅 36,864 B）。因此目前
不支持增加 PE 的判断：PE 在发射时已满用，但计算窗口只占总时间约 12%；优化优先级应放在让独立
Complex 阶段与 Matrix 工作重叠、减少外部 DMA 请求间空档，以及确认写回量增加时读写双向通道是否
实际并发。该两 token smoke 的输入很短且无语义 oracle，不能替代三轮、1024 token、32K KV 的完整
DDR SoC 验收。原始 UART 与逐周期统计位于远端
`.work/logs/qwen25_soc_gather_fixed_l1_20261002.stdout`。

对同一 v32 单位置命令图做了静态核对：共 `76,487` 条 operation，其中 Matrix `50,368`、DMA
`15,790`、Complex `9,475`、control `854`；Matrix 操作含 `38,184` 条 MQR4 GEMM/CONTINUE/INLINE。
依赖图里有大量 Matrix→DMA 与 DMA→Complex 边，而没有直接 Matrix→Complex 边，数据交接常经过
中间 DMA/COPY 阶段。编译器已经实现若干可验证的重叠：上一层 down 的最后一条 ACCUM 释放权重槽后，
下一层 Q 的首批权重可以在上一层 reduce/final 与 Complex epilogue 期间预取；同层 gate requant 也可与
up projection GEMM 并发。因此不能简单归结为“完全没有跨引擎调度”。

值得优先核实的是 Matrix→DMA→Complex 路径上的 COPY 是否都在做必要的格式/地址变换，还是仅把共享
L1 中已有的结果搬到另一处暂存区；若有可直接消费的 L1 结果，可尝试把消费者指向原结果区并延长其
生命周期，省掉搬运并允许 Complex 提前启动。此项必须以逐 tensor 地址/生命周期审计和 teacher-forced
数值回归确认，不能仅凭静态边数删除 DMA。另一个候选是把 MQR4 的 tile 命令开销与 Matrix active-step
窗口分开计数；命令图中 MQR4 tile 命令数量很大，但在没有 per-opcode 周期拆分前，不能据此断言减少
命令就会线性加速。

同一 v32 进程继续运行到 30M cycles：仍停在 `INPUT_READY index=0`，尚无 token 或 fault。20M→30M
窗口增加 4,803,545 个 DDR 读 beat，即约 38.43 MB/0.1 s、**384.3 MB/s（48.0% 峰值）**；MIF active
增加 5,106,162 cycles，忙时读速率约 **752.8 MB/s（94.1% 峰值）**。Matrix compute window 增加
618,304 cycles（6.18%），PE slots 2,493,216/2,493,216；Complex active 增加 2,339,046 cycles，
Matrix/Complex overlap 增加 172,152 cycles（1.72%）。DDR 写仍仅 320 beats，读写重叠为零，样本不足以
评估全双工。`program_processed` 增加 12,825 条命令，与前两个窗口的速率接近。连续三个窗口都呈现
“MIF 忙时接近峰值、全窗口平均约 48%、PE 活跃窗口满占用、Matrix/Complex 同周期约 1.7%”的模式；
因第一个输入位置尚未结束，这些数字仍是 prefill 中途遥测，不能当作完整 token 性能。下一步面积优化
继续以 PE 阵列与 MQR1 为主；吞吐优化则优先审计 L1 结果暂存/COPY 生命周期与命令阶段空档，而非增加
PE 数或加深 AXI outstanding。

对同一 v32 图继续做静态 L1 数据流检查，找到一个可验证的 Matrix→DMA→Complex 格式转换热点：每位置有
**1,248 条 `COPY_1D` 将 MQR4 INT16 bias-epilogue 输出符号扩展为 INT32**，共 304,128 个元素，源读取
608,256 B、目标写入 1,216,512 B，合计约 1.825 MB 的 L1 读写流量。后续 Complex `FP32_MAC`/
`FP32_MUL_SCALE` 使用 `src0_i32`，将该整数值转换为 FP32 后继续 scale/bias。当前命令还需经过这些
独立 DMA 任务；但其流量在图中仅约 0.7%，不能单独解释 DDR 平均利用率缺口，也不能宣称删掉后能达到
目标速度。

候选优化是在 Complex 输入格式中增加有明确 ABI 编码的 signed INT16 source 模式，由流式 L1 读取器
直接取半字并符号扩展，复用既有 INT32→FP32 转换和 FMA/scale 流水，从而去掉这 1,248 条 L1 widening
copy 与其调度依赖。由于 INT16 可被 FP32 精确表示，数值合同有望保持 bit-exact；仍须用全范围 INT16
差分证明 FP32 转换及输出逐 bit 一致，并跑 Complex RTL/CModel、assembler、Qwen teacher-forced 数值
回归。该项是尚未实现的融合候选；先检查命令字段能否内联表达、Complex L1 读带宽是否因此提升，再决定
是否需要硬件修改。

## 2026-10-02 gather-fixed-L1 SoC 两 token 完成结果

远端完整运行 `.work/logs/qwen25_soc_gather_fixed_l1_20261002.stdout` 已结束，仿真器返回
`VERILATOR_SOC_QWEN25_CHAT_PASS`，但这只是仿真流程无故障完成，不代表语言验收通过。输入两个 token 后
实际输出 token ID `14,16`；使用同目录 Qwen25 tokenizer 解码为 `/`、`1`，形成无 EOS 的错误响应。
该任务不得作为 SoC Chat 正确性或吞吐达标样本。

同一运行的完整模拟时间为 187,202,793 周期（100 MHz 下 1.872 s），两次 decode program 分别为
62,563,353 和 62,660,737 周期；以完整输入到两 token 的 wall 区间折算约 **1.07 token/s**，仅计 decode
区间约 **1.60 token/s**。Host 仿真用时 10,354.6 s；终端完整回答本身错误，因此这些周期只用于定位性能，
不能算通过目标语义下的性能验收。

遥测显示 DDR 读取 800,615,568 B，平均约 **428 MB/s**（64-bit、100 MHz 理论 800 MB/s 的 53.5%）；
MIF active 106,127,498 cycles，忙时约 **754 MB/s**（94.3% 理论峰值），inter-request idle 为
80,740,486 cycles（43.1% 总周期）。读写同拍重叠为 0；Matrix/Complex 同周期仅 2,656,105 cycles
（1.42%），DMA/Matrix overlap 为 96,342,019 cycles（51.4%）。Matrix compute window 内 PE slots 为
88,633,344/88,633,344（100%），但 compute window 仅占总周期 11.8%。这再次说明不能靠增加 PE 解决
整个 SoC 的低利用率；忙时 DDR 接近峰值，主要缺口是请求间隔以及 Matrix 与 Complex 的跨阶段串行。

因此该版本的下一道门禁是先恢复正确的完整 ChatML 输出，再计“UART 完整文字可见”的时间；同时应对
指令/descriptor 供给空洞和 Matrix→DMA→Complex 依赖链做逐周期审计。独立运行的 v31 完整 ChatML 单 token
仿真 PID `1209475` 在最近一次核验时仍在运行，推进到 600M SoC cycles，尚未看到 token 输出；它的 stdout
通过管道而非持久文件，运行结束前不把早期遥测外推为 token/s。

## 2026-10-03 gate/SiLU 与 up 投影重叠候选

新的 32K “你好”两 token SoC 基线使用 v31 包，远端运行 PID `1724415`。150M SoC cycles 时仿真器仍在运行，
UART 只有 `你> Qwen>` 提示，没有生成 token。该窗口读取 DDR `598,039,032 B`，平均约 `399 MB/s`，为
64-bit、100 MHz 理论 `800 MB/s` 的 `49.8%`；MIF active `79.28M/150M` cycles，忙时流量仍约
`754 MB/s`。Matrix/Complex 同时活跃 `1.93M/150M` cycles（`1.29%`），而 Matrix PE 发射槽位
`63.24M/63.24M`（`100%`）。这进一步把短板指向阶段间空档，而不是 PE 发射时的吞吐。

编译器候选将独立的 gate requant 与 SiLU 链移到 up 投影首个 MQR4 ACCUM 命令之前，并以 gate DMA 完成事件、
参数 DMA 完成事件和 SwiGLU 双输入依赖保护正确性。这样 Complex 可以先开始 gate 路径，后续 up Matrix
命令可并发进入；不改变算术或权重格式。`test_qwen25_static_full_token` 25 项、
`test_qwen25_static_full_token_mqr4_link` 7 项本机通过，修改已同步到远端。

候选包已从相同 AWQ checkpoint、composition、calibration 和 tokenizer 导出，目录为
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_gate_complex_early_20261003/`，包大小
`840,965,760 B`、命令数 `76,487`、SHA-256
`9930ef5be0e55381cdbc1c46bcef70ea90c91e237c8045246ee24a0b1c073028`。权重、embedding、calibration 的
SHA-256 与 v31 基线相同；包 manifest 仍为 `structural_compile_only=true`，所以不具备语义验收资格。
标准 Chat 前端按此标志拒绝启动。为了只测指令调度性能，改由相同 Verilator testbench 直接读取该 Q25FUL2，
并把“你好”的完整 ChatML 30-token 命令通过 UART host-command bridge 输入；候选运行 PID `1751085`，日志为
`.work/logs/qwen25_soc_gate_complex_early_nihao_2tok_20261003.sim.log`。截至记录时已报告 DDR timing、
`CHAT_TURN_BEGIN` 和首个 `CHAT_INPUT_READY`，仍在执行长 prefill，尚无周期进度点或生成 token。

候选仍**没有 SoC 性能 A/B 结果**，不能记为吞吐优化收益。运行结束后必须对齐两个仿真的输入提交点，比较首
token及完整输出周期、MIF/DDR 流量、Matrix/Complex overlap 和 PE active-slot 比例；若该候选数值或对话语义
不通过，则只保留为调度性能实验，不能进入正式包。

### 2026-10-03 gate/SiLU 候选 30M-cycle 遥测

远端候选仿真继续运行到 30M SoC cycles，日志为
`.work/logs/qwen25_soc_gate_complex_early_nihao_2tok_20261003.sim.log`。此时仍处于首个 prompt token
的程序执行中，没有 UART token 或 turn-end，因此这些是阶段遥测，不能作为 token/s 或正确性结果。该包的
manifest 标注 `structural_compile_only=true`，本仿真只用于计数器/调度诊断，不具备语义验收资格。

30M cycles 内 DDR 读取 115,268,784 B，按 100 MHz、64-bit 数据通路折合全窗口约 384.2 MB/s（理论
800 MB/s 的 48.0%）；MIF active 为 15,315,222 cycles，折合忙时约 752.6 MB/s（理论峰值的 94.1%）。
所以 DDR 在有读请求时已接近满速，主要损失是 MIF 没有请求的空档，而非忙时传输速度不足。Matrix active
为 18,268,508 cycles，Complex active 为 6,978,645 cycles，同周期重叠 471,388 cycles（全窗口 1.57%）。
PE active slots 为 7,509,760/7,509,760；但矩阵计算窗口仅 1,877,440 cycles（全窗口 6.26%）。因此 PE
发射期间满用与全 token 的 PE 时间占比是两种不同指标；当前更该减少阶段间等待和提高跨 Matrix/Complex
重叠，现有计数没有支持增 PE 的证据。

该 run 在 20M→30M 窗口的增长速率与此前窗口相近；gate/SiLU 提前后并未显示足以改变总体吞吐的重叠增益。
后续若保留该调度候选，必须与同一编译器源码生成的基线包对齐比较；当前旧 v31 包不是同源 A/B，不能据此
宣称优化有效。RTL sequencer 的运行时循环次数是 `ceil(runtime_valid_tokens/128)`，SoC 软件为每个位置传入
`absolute_position+1`（到 KV 容量后封顶），32K 容量本身不会让短 prompt 扫描 32K 个 token。

### 2026-10-03 DMA 空间遥测编码修正

检查 200M-cycle SoC trace 时发现 testbench 的两个专用 L1→L1 DMA 计数器把 `src_space/dst_space`
判断成 `1/1`。RTL 的编码实际是 `0=L1、1=DDR`；同一个 trace 的通用分桶计数器已正确把
`dma_no_req_l1_l1=40,750,018` cycles 归入 L1→L1，因此专用 `dma_l1_l1_copy_active_cycles` 与
`dma_l1_l1_copy_no_request_cycles` 报 0 是 testbench 统计缺陷，不是硬件没有执行 L1 copy。已将
`soc/sim/verilator/tb_npu_rv64_soc_chat.cpp` 两处比较改成 `0/0`。当前远端运行中的仿真器是旧二进制，
不会体现修正；需后续重新编译 SoC chat 仿真器后，才能用专用活跃计数验证 L1→L1 搬运是否占据 DMA
关键路径。

同一 32K 结构命令图静态包含 **2,736 条 L1→L1 `COPY_1D`，累计 615,840 B**，其中包括 MQR4 输出
格式变换与 Complex 输入准备。静态字节量不到 DDR 权重读流量的 0.3%，但命令数可能带来调度/握手成本；
不能由字节量推断周期成本。下一次遥测应把修正后的 L1→L1 active cycles、MIF no-request cycles、DMA
命令完成数按同一窗口采集，再决定是融合消费者格式还是合并小 copy 命令。

### 2026-10-03 长 ChatML prefill 进度快照

v31 SoC baseline 进程 `1724415` 到达 200M cycles 时仍没有任何 token 输出。UART 输入是 30-token 完整
ChatML 前缀；日志已出现 `INPUT_READY index=3`，即前三个 prompt token 对应的程序已运行、正在等待第 4 个，
而输出仍为 `你> Qwen>`。软件当前在 `qwen25_static_full_chat.c` 对每个 prompt token 顺序调用一次
`qwen25_full_run_token`，所以真实 prefill 的成本近似累加 30 次单位置程序。这一观测表明首 token 延迟是
独立于 decode token/s 的重要短板；它不应被隐藏在仅统计生成段的平均速度里。200M-cycle 截图不是完整
prefill 或 token 性能结果，也不能拿前三个位置的平均周期线性外推后续长上下文。

gate/SiLU 结构候选在 40M cycles 时仍没有输出，DDR 读取 154,636,664 B，全窗口约 386.6 MB/s；MIF active
20,545,435 cycles，忙时约 752.5 MB/s。Matrix/Complex overlap 为 637,167 cycles（1.59%），PE slots
10,070,016/10,070,016，计算窗口 2,517,504 cycles（6.29%）。其 20M→40M 数据与 30M 观察同向，没有显示
gate/SiLU 调度能显著改变系统利用率。该结构包仍不是数值可执行包，遥测只用于定位 schedule。

### 2026-10-03 60M 对齐调度快照与 230M prefill 瓶颈

重新从两条仍运行的 SoC 日志提取同一仿真周期点。60M-cycle 时，v31 baseline 的 DDR 读取为
230,723,528 B，MIF active/inter-request-idle 分别为 30,610,770/29,273,365 cycles；Matrix/Complex
active 为 34,665,016/11,833,713 cycles，重叠 827,776 cycles。gate/SiLU early 结构候选对应值为
255,272,776 B、33,845,367/26,032,514 cycles、37,279,653/11,826,533 active cycles，重叠
803,479 cycles。两者 PE active slots 都等于 available slots；候选没有增加重叠，且 DDR 流量和 Matrix
active 较高。由于 v31 baseline 使用旧编译图，且候选仍标记 `structural_compile_only=true`，这不是同源
A/B，也不能据此归因或验收候选；当前仅能判定没有正向调度证据。

v31 baseline 在 230M cycles 时仍处于 30-token ChatML prefill 的第 4 个输入位置，没有生成 token。累计
DDR 读取 875,422,288 B；MIF active 120,914,312 cycles、inter-request-idle 108,755,305 cycles，按
64-bit、100 MHz 峰值折算，忙时约 755 MB/s（约 94%），全窗口平均约 381 MB/s（约 48%）。Matrix/Complex
重叠 2,960,975 cycles（约 1.29%）；PE 发射槽位仍为满载。230M 快照中 Complex active 为 43,877,899
cycles，其中 `FP32_REQUANTIZE` 为 21,745,444 cycles，`ONLINE_SOFTMAX_PV` 为 5,985,068 cycles；表明
Complex 的浮点逐元素转换值得优先审查，但这些计数还不能把整个长上下文 token 的时间全部归因于该指令。

这组数据更新了优化优先级：当前 prefill 窗口的 DDR 忙时速度已接近模拟峰值，瓶颈表现为 MIF 无请求空档；
Matrix PE 在计算窗口内没有空槽，继续增 PE 缺少证据；跨引擎重叠仍很低。下一步应基于同一源码和相同输入
做调度 A/B，并单独确认 `FP32_REQUANTIZE` 是否可由现有流水及等价量化路径替换，再以首 token完整 UART
输出、长上下文 token 周期和 DDR 流量复验。当前进程仍未输出首 token，不能宣称性能目标已达成。

同一 32K、30-token ChatML SoC 仿真继续推进到 240M cycles（远端 PID `1724415`，日志
`.work/logs/qwen25_soc_mqr4_fast_scale_nihao_2tok_20261003.sim.log`）。此点累计 DDR 读取
947,255,744 B，按 100 MHz、64-bit 总线折算全窗口约 **395 MB/s（49.3% 峰值）**；MIF active
125,589,903 cycles，对应忙时约 **754 MB/s（94.3% 峰值）**，inter-request idle 为
114,069,431 cycles。Matrix compute window 为 24,545,344 cycles，PE slots
98,181,376/98,181,376（100%）；Matrix active 为 138,832,273 cycles。Complex active 为
46,045,194 cycles，其中 `FP32_REQUANTIZE` 为 22,756,860（49.4%），`ONLINE_SOFTMAX_PV`
为 6,366,719；Matrix/Complex overlap 仅 3,103,234 cycles（1.29% 总窗口），DDR 读写同拍
仍为 0。相较 230M 快照，各关键比例基本不变：读通道忙时近线速、整体平均约半峰值、PE 发射窗口满载，
而请求空档和引擎间串行仍占主导。因此目前仍没有增 PE 的依据；优先工作是提升 Complex 流式处理和
跨 Matrix/Complex 调度重叠，并减少 MIF 无请求周期。该窗口仍是 prefill 中途计数，不能折算成 decode
token/s 或长对话验收结果。

### 2026-10-03 vec4 SoC 三轮长对话在线快照

远端任务 `qwen25_soc_vec4_three_turn_20260929` 仍在运行，程序使用 32K KV、Q25FUL2 v31 包，
每轮最多生成 512 token，UART 直接输入三轮长对话。到 SoC 周期 `5.6B` 时只完成第一轮的第
14 个输出 token，`program_cycles=104,898,502`，折合 100 MHz 下 **0.953 token/s**；目标
1.9 token/s 对应 52,631,579 cycles/token，因此单 token 周期仍约为目标的 **1.99 倍**。
UART 已显示的响应片段为“查一次起自‘ID, 位属akt的别称”，存在明显乱码和事实混淆；这次长跑
还没有完成三轮，也不能作为语义通过。仿真器进程 `4107982` 当时仍以约 199% CPU 活跃运行，
并非停在固定周期。完整遥测与原始输出在远端 `.work/logs/qwen25_soc_vec4_three_turn_20260929.{sim.log,stdout}`。

同一 5.6B-cycle 快照累计 DDR 读 `1,975,556,362` beats，即 `15,804,450,896 B`。按 64-bit、
100 MHz 的 `800 MB/s` 峰值计算，窗口平均读带宽为 **282.2 MB/s（35.3%）**；MIF active
`2,093,061,555` cycles，占总周期 **37.38%**，忙时带宽 **755.1 MB/s（94.4%）**，
inter-request idle 为 `3,501,825,033` cycles（**62.53%**）。因此 DDR 数据通路有请求时接近
峰值，整体带宽缺口来自大段无请求周期；单纯增加 PE 不会填补这些空档。

Matrix compute window 为 `436,732,160` cycles（总周期 **7.80%**），对应 PE slots
`1,746,928,640/1,746,928,640`（窗口内 **100%**）。DMA 与 Matrix 重叠 `1,934,244,833`
cycles。无 MIF 请求时，遥测掩码中仅 DMA active 为 `1,638,367,452` cycles，仅 Matrix active
为 `366,378,905` cycles，仅 Complex active 为 `1,151,925,603` cycles，合计 `3,156,671,960`
cycles，即全窗口 **56.4%**、MIF 无请求周期的 **90.1%**。另外 mask 3（DMA+Matrix）为
`174,130,144`，mask 5（DMA+Complex）为 `76,455,067`，mask 6（Matrix+Complex）为
`4,112,381`，mask 7（三者同时 active）为 `42,580,167` cycles。引擎 active 不等于有可发
DDR 请求，也不等于 PE 正在有效计算；后续须结合各单元 issue/ready 和 DMA opcode/state 分解。
单独活跃桶均不能直接解释为跨单元依赖，但 Matrix-only 空档也不可忽略；应检查它是在 L1 上
完成计算、等 Complex/DMA，还是被调度依赖阻塞，再决定可否让独立工作重叠。

Complex 累计 active `1,338,497,020` cycles，其中 `ONLINE_SOFTMAX_PV` 为 `706,149,159`
（占 Complex active **52.8%**），`FP32_REQUANTIZE` 为 `359,811,242`（**26.9%**）。这些是
全仿真累计分类，不代表算子独立延迟；但说明后续需同时做 Complex 连续流水与编译器依赖调度，
以便 Complex 消费上一块结果时 Matrix/DMA 已启动下一块独立工作。该运行版本尚未输出
Matrix/Complex overlap 总计数，故不能定量宣称 overlap 已改善。最近一次可见 decode 速度仍低于
门限，下一次 A/B 必须以同一源码、同一包、同一对话输入比较每 token 周期、完整 UART 文本、
MIF no-request 分类、DDR 字节和 PE slots；不得把 busy-window 的 94.4% 误报为全 token DDR
利用率，也不得把错误回答的速度视为验收结果。

### 2026-10-03 online-softmax/PV 连续流水实验候选

为缩短 `ONLINE_SOFTMAX_PV` 每个 score 等待四个 value chunk 的串行阶段，在隔离工作区
`.work/complex_online_stream_candidate/` 实验把 64×32-bit 异步索引寄存器缓冲改为四个
16×32-bit 同步 SDP RAM bank。RAM 按 lane[1:0] 分 bank、lane[5:2] 编址；向量 FMA 采用
PRIME/ISSUE/WAIT 步序，发射当前四 lane 时同步预读下一 bank 地址。这样没有改变逐 chunk 的
online-softmax 权重更新和 PV 数学次序，也没有增加 L1 输入请求。

远端定向回归覆盖 128-score INIT/UPDATE/FINAL、INT16、非完整尾块、lane 非连续值以及非
8-byte 对齐状态，全部通过。128-score INIT 为 `78,666` cycles，UPDATE 为 `80,497` cycles；
当前 production 等价基线分别为 `139,850` 和 `141,681` cycles，约减少 **43.7%/43.2%**。
L1 请求数分别保持 `4,291/4,326`，输出与数值检查一致。同步 RAM 方案较最初寄存器缓冲候选
仅多 `256` cycles，约 0.3%，但避免了大规模动态选择寄存器阵列的推断风险。

该候选使用临时替换文件编译的 SoC Verilator binary 已构建成功，并启动相同 Q25FUL2 v31、
32K 上下文、ChatML“你好”两 token DDR-timing 测试，远端 simulator PID `1842954`，日志为
`.work/logs/qwen25_soc_complex_streamram_nihao_2tok_20261003.{sim.log,stdout}`。截至 2026-10-03
18:06 CST，进程仍以约 199% CPU 活跃；UART 仍在第 2 个输入 token 后等待首个输出，周期日志未到
100M 采样点。其环境变量确实设置 `NPU_SOC_PROGRESS_CYCLES=100000000`，所以日志安静本身不足以
判定卡死。现阶段只能确认局部算子周期改善和 SoC 集成编译通过，不能宣称 SoC token 周期或端到端
吞吐改善；待首个周期检查点及 UART 输出后，应与同输入基线比较 prefill/生成周期、DDR 字节、
Matrix/Complex overlap 和对话语义。

### 2026-10-03 FP32_REQUANTIZE 串行控制瓶颈定位

既有 vec4 完整运行的 5.6B-cycle 快照中，Complex 活跃 `1,338,497,020` cycles；其中
`FP32_REQUANTIZE=359,811,242` cycles，占 Complex 活跃 **26.9%**、全窗口 **6.4%**。与在线
Softmax/PV 一起，这两类功能已占 Complex 活跃时间的 79.7%。这使逐元素 FP32 重量化成为比
继续微调局部 PV bank 更大的已测热点。

代码检查确认 Q25FUL2 reusable-context 图在每个 attention context chunk 后发出
`FP32_REQUANTIZE`：`qwen25_static_full_token.py` 以
`prepare_qfp32_requant_parameters(context_scale, 0, "int8")` 生成标量参数。RTL 控制器先串行
计算一次 reciprocal；随后每个元素都经过共享 `MATH_MUL`、`ST_F2I_PREP`、`ALIGN`、`ROUND`、
`MAG`、`SIGN`、`OFFSET`、`FINISH`，再执行 L1 写请求/响应。每个元素等待前一元素的控制状态完成，
因此 Complex 已有的双 FP32 FMA lane 在这条路径上没有被利用。长上下文会重复扩大这段工作量。

可复用的硬件已有双 lane `npu_complex_fp32_mac_stream` 和 `npu_complex_mixed_fma_stream` 的
`F2I` 流。下一项应评估把“乘 reciprocal scale + RNE/饱和”映射到这些流水指令，使用 L1 临时区
保存中间 FP32 tile，再转换为 INT8；先以逐元素 bit-exact CPU/CModel 对照确认 NaN/Inf、负数
tie-to-even、饱和和 zero-point 语义，再比较 DDR-timing SoC 的 Complex cycles、L1 请求数、
Matrix/Complex overlap 与 token 周期。该拆分可能增加 L1 中间读写，只有测得的端到端周期下降才
接受；本节只是瓶颈定位，尚未改变编译图或声称有性能收益。

### 2026-10-03 online-softmax/PV SoC 仿真 100M 检查点

18:44 CST 重新检查实时仿真：远端 Verilator PID `1842954` 仍在运行，CPU 占用约 199%；日志
推进到 `sim_cycles=100,000,000`。ChatML“你好”30-token prefill 尚未输出首 token，SoC 未报告
NPU/program error。该点读取 DDR `389,480,256 B`，折算全窗口平均带宽 `389.5 MB/s`（64-bit、
100 MHz 理论峰值 800 MB/s 的 **48.7%**）；MIF active 为 `51,661,143 cycles`，请求忙时约
`754 MB/s`（峰值的 **94.3%**），no-request idle 为 `48,085,856 cycles`。Matrix compute
window 为 `9,384,576 cycles`（全窗口 **9.38%**），窗口内 PE slots 为
`37,538,304/37,538,304`（**100%**）；Complex active 为 `19,164,856 cycles`，Matrix/Complex
overlap 为 `1,346,524 cycles`（全窗口 **1.35%**）。此时 DDR 写入只有 `20,480 B`，读写重叠仍为
0。PE 在实际计算窗内没有空槽，但计算窗和跨引擎重叠都偏短；DDR 的 94.3% 是有请求时的效率，
不能当成整个 prefill/token 的利用率。仿真仍处于 prefill，尚无完整文字输出或 decode 周期，不能
用于宣称 token/s 达标。远端进程与日志路径保持不变：PID `1842954`，
`.work/logs/qwen25_soc_complex_streamram_nihao_2tok_20261003.{sim.log,stdout}`。

后续 SoC chat 遥测已增加 DMA no-request 的 `opcode × src/dst address-space` 交叉计数，覆盖
`COPY_1D`、`TRANSPOSE_2D`、`PACK`、`SPLIT`、`GATHER_ND`、`SCATTER_ND`。这样可分辨某一 DMA
操作是在 L1 内重排数据，还是本应发起 DDR 事务却形成空档。远端源文件与本机 SHA-256 一致，
使用现有 SoC Verilator 生成头文件执行 `g++ -fsyntax-only` 通过；当前 PID `1842954` 的旧二进制
不包含这些新字段，不能追溯更新其 100M 检查点。

### 2026-10-03 MQR4 输出 epilogue 的 L1 copy 热点

对远端保留的相邻 Q25FUL2 32K v32 NPUASM 静态图（76,487 条命令）按 tensor 的 `space` 字段统计，DMA 命令共 15,790 条，其中 1,488 条为 L1→L1 `COPY_1D`，源数据累计约 615,840 B。该图与当前运行的 v31 包不同，因此只能用于定位编译器结构候选，不能把命令数直接等同于 PID `1842954` 的运行计数。L1→L1 copy 中，1,248 条、608,256 B 是 MQR4 输出 bias epilogue 的 INT16→INT32 展宽；另有 96 条 6,144 B 动态 A8 owner-state snapshot，以及 144 条 1,440 B consumer runtime/ready 状态复制。

每个 epilogue 批次先由 Matrix 写 INT16 输出，再由 NPU DMA 转为 INT32 L1 缓冲，之后由 Complex `FP32_MAC`（带 bias）或 `FP32_MUL_SCALE`（无 bias）以 `src0_i32` 将整数转成 FP32 并完成 scale/偏置运算。这条 L1 本地展宽不产生 DDR 字节，却占用共享 DMA 控制通路；它与活跃仿真中的 `dma_l1_l1_copy_active_cycles=11,084,185`、`dma_l1_l1_copy_no_request_cycles=10,971,663` 方向一致，但运行包版本和遥测二进制不同，不能把这些周期归因到上述静态图命令。

直接把 Matrix 写回改为 INT32 可能省掉 DMA 展宽，但 Complex 的 FP32 scale、F2I 与最终回写仍保留，而且 Matrix 写回 beat 数会加倍，不能作为主要融合方案。更有价值的方向是让 MQR4 FINAL 合并动态输出指数、静态目标量化比例和编译期 bias，在 Matrix 内一次完成定点 scale、RNE 与饱和，直接生成后续需要的 INT16/INT8。它会改变舍入与饱和边界，必须先用 CPU/CModel 建立逐位参考，再验证 MQR4 tile 输出、RTL 流水吞吐、L1 仲裁和完整 SoC token 周期。保留 INT32 直写只作为 DMA 通路受阻时的对照候选；尚未实现或宣称任何收益。

### 2026-10-03 v31 远端运行检查与可执行图版本核对

远端 SoC ChatML“你好”v31 运行 PID `1724415` 仍在运行，日志推进到 `540,000,000` 个 SoC
周期，host wall `31,681.984 s`；终端还停在 `Qwen>`，没有首个 UART token，`program_error_status=0`。
因此它证明的是长时间无输出的 prefill 现象，不能作为 decode 吞吐或语义验收。该版本在本次检查点
读 DDR `2,144,053,224 B`，按 64-bit、100 MHz 的 800 MB/s 峰值折算，全窗口平均读带宽为
**397.0 MB/s（49.6%）**；MIF active `284,157,405 cycles`，忙时带宽约 **754.5 MB/s（94.3%）**，
no-request idle `254,506,066 cycles`。Matrix compute window 为 `59,257,472 cycles`（全窗口
**10.97%**），窗口 PE slots `237,029,888/237,029,888`（**100%**）；Complex active
`106,118,783 cycles`，Matrix/Complex overlap `6,656,214 cycles`（全窗口 **1.23%**）。DDR
读写重叠仍为 0。忙时 MIF 已接近峰值而全窗口只有约一半，PE 在矩阵计算窗口内也没有空槽；现有
证据支持优先消除跨阶段空洞、扩展 Matrix/Complex 可安全重叠区间，不支持直接增加 PE 数量。

同时核实了 SoC A/B 包的数值门禁：2026-10-02 生成的 v37 batch-prefetch 包有可运行的 package
manifest 和多 token CModel proof；v38 gate-glue 包仍标记
`full_24_layer_cmodel_numeric_validation`，SoC 前端拒绝启动。没有绕过该门禁。已在远端启动
同一 SoC 仿真器、同一 ChatML“你好”输入的 v37 两 token 对照，PID `1958177`，日志为
`.work/logs/qwen25_soc_v37_nihao_2tok_20261003.{sim.log,stdout}`；截至记录时还未到第一个周期
检查点。它将用于与 v31 对照 prefill 周期、DDR 活跃比例、Matrix/Complex overlap 和完整 UART
token 输出；在取得同阶段数据前，不把较新的静态图命令数变化解释成 SoC 加速。

静态图 A/B 也已对齐：v34 有 `76,487` 条 command，v37 有 `76,415` 条，减少 72 条；DMA
`COPY_1D` 从 `14,949` 降到 `14,925`，净少 24 条，模型权重/激活的字节总量没有因此改变。差异
主要是把每层相邻权重搬运合并（删除 48 条 DMA、增加 24 条批量 DMA），并重排了 context guard、
patch 与 event-rearm 控制命令。它只能减少 DMA/task 的启动开销，不能消除模型权重的重复读取；若
v37 的 SoC 周期没有下降，下一步应分析同一权重窗口的实际 DDR beat 重读量和跨层常驻命中，而不是
继续减少少量命令数。

### 2026-10-03 gate/SiLU 与 up Matrix 重叠候选

编译器候选 `qwen25_static_full_q25ful2_32k_gate_complex_early_20261003` 将 gate projection
完成后的 REQUANTIZE/SiLU 分块链移动到 up projection 的 Matrix ACCUM 之前，并把原全局
`ordered` 屏障改为 gate 输出、参数、块间和 SwiGLU join 的显式依赖。这样 Complex 可以在
Matrix 执行 up 的同时处理已经就绪的 gate 数据，指令 ABI 和运算公式不变。该依赖图改动有
对应顺序、event 和 join 单元测试；远端 `test_qwen25_static_full_token`、
`test_qwen25_static_full_package`、`test_qwen25_promote_reusable_package` 共 **35 项通过**。

远端 CModel 对完整 30-token ChatML“你好”前缀执行 8 个自回归位置，生成
`108386, 0, 104139, 26232, 99663, 26939, 87026, 11319`，与基准逐 token 一致并正常退出。
证明记录在
`.work/logs/qwen25_gate_complex_early_cmodel_multitoken_20261003.log`，多 token proof 已写入
候选包，SHA-256 为 `9930ef5be0e55381cdbc1c46bcef70ea90c91e237c8045246ee24a0b1c073028`。
每个完整图为 `38,124,074` 周期，折合 100 MHz 下 **2.6230 token/s**。相比 v32 基线
`38,112,434` 周期，本次 CModel 周期约慢 **0.03%**；因此目前只确认数值正确和调度依赖合法，
尚未确认端到端加速。release sampling 标志仍为 false，该证明不代表可交付的采样对话验收。

同一候选静态 DMA 图的流量审计为 DDR DMA `267,198,400 B`，其中权重
`246,980,608 B`、KV 选择器总量 `20,091,904 B`（KV ring 实际分类
`3,145,728 B`，其余为常量/状态）。按地址区间合并，唯一物理区间 `265,622,592 B`，重叠区间
`1,575,808 B`，没有大规模重复权重读取。含 program fetch/descriptor 的预测读取为
`268,489,776 B`。据此，按 64-bit、100 MHz 的 800 MB/s 峰值计算，若以静态图流量估算，
1.9 token/s 至少需要约 **508 MB/s（63.5% 峰值）**；目标 90% 则对应 720 MB/s。已有 SoC
遥测显示 burst 忙时约 754 MB/s、全窗口约 389 MB/s，优先工作仍是把 MIF 发请求覆盖率从约
52% 提高到至少约 68%，并在新的完整运行中验证 Complex/Matrix overlap 是否实际增加。

流量审计机器结果保存在 `.work/logs/qwen25_gate_complex_early_ddr_traffic_20261003.json`，
命令摘要保存在同名 `.txt`。

已以此候选和同一“你好”输入启动 DDR timing SoC 单 token诊断：
`.work/logs/qwen25_soc_gate_complex_early_nihao_1tok_20261003.{sim.log,stdout}`。截至记录时
程序已进入 UART 输入后的长 prefill 阶段，尚无周期检查点或输出 token；该后台运行不是性能结果。

### 2026-10-03 v31 SoC 700M 周期吞吐快照与 q4 调度候选

远端 v31 package 的完整 ChatML“你好”两 token DDR-timing 仿真在
`.work/logs/qwen25_soc_mqr4_fast_scale_nihao_2tok_20261003.sim.log` 推进到
`sim_cycles=700,000,000`（host wall `41,120.780 s`）。该进度点读 DDR
`2,718,908,272 B`，按 100 MHz 全窗口为 **393.4 MB/s（800 MB/s 峰值的 49.2%）**；MIF
active `360,355,059 cycles`，忙时约 **754.5 MB/s（峰值的 94.3%）**，MIF 无请求
`333,313,750 cycles（47.6%）`。DMA/Matrix/Complex 均有 active 计数，但 AXI 读写重叠仍为
0；总写流量仅 `126,464 B`，所以该用例没有足够的写流量验证全双工写回收益。

Matrix compute window 为 `75,241,088 cycles`（全 SoC 周期的 **10.75%**），窗口内 PE slot
计数为 `300,964,352/300,964,352`（计数口径下 **100%**）；因此现有证据没有显示 PE 阵列在
可计入的计算 slot 内空转，瓶颈更像是计算窗口只占整段执行的一小部分。Matrix/Complex overlap
为 `8,630,190 cycles`，约 **1.23%** 全窗口。MIF 无请求期间，当前遥测归类为 Complex-only
`110,146,519`、DMA-only
`103,861,454`、Matrix-only `62,574,739` cycles；它表明外存请求供给与引擎活动之间仍有大量
空档，但需要结合对应算子/地址空间确认哪些周期可被独立 DDR 预取覆盖，不能简单把全部 idle
都视为可消除。DMA 无请求按地址空间统计的 `L1→L1` 桶为 `140,359,898 cycles`，而 opcode
`COPY_1D` 桶为 `82,399,657 cycles`；目前遥测没有给出两者的交集，且独立的
`dma_l1_l1_copy_active_cycles` 计数仍为 0，因此不能把这两个桶直接归因为活跃的 L1 本地搬运。
应先修正/核对这组采样的周期对齐与交叉分类，再决定是否存在 DMA 控制通路被本地 copy 长时间占用。

另一个候选 `qwen25_static_full_q25ful2_32k_crosslayer_q4_20261003` 将跨层 Q 权重预取批数扩至
4。30-token ChatML 前缀后的 8 个 CModel 自回归输出与参考序列逐 token 完全一致，退出码 0；
多 token proof 已写入 package，SHA-256 为
`c10a13e3b9467cfdb2904f8e9bac9e5b45ede53b57d2d1ce55a83efbda5eba9a`，周期为
`38,195,006/token`（**2.6181 token/s @100 MHz**）。其静态外存流量与 2 批候选相同，没有减少
DDR 字节；CModel 周期也略慢，因此不能据此声称性能提升。已启动同输入、同 SoC RTL binary、
32K 容量、DDR timing、2-token 的 q4 对照，日志为
`.work/logs/qwen25_soc_crosslayer_q4_nihao_2tok_20261003.{sim.log,stdout}`。对照完成前，q4
候选不替代基线。

首个同周期 SoC 检查点（两边均为 `10,000,000 cycles`）已可比较：基线 host wall 为
`576.960 s`，q4 为 `805.445 s`，host wall 受多仿真并发影响，不能作为硬件周期比较。按 SoC 周期
归一化，q4 的 accepted command 数为 `13,045`，基线 `12,263`（+6.4%）；DDR 读字节为
`38,396,160 B` 对 `34,173,808 B`（+12.4%）；MIF active 为 `5,102,307/10M`（51.0%），
基线 `4,541,759/10M`（45.4%）；Matrix compute window 为 6.36% 对 5.72%，Matrix/Complex
overlap 为 1.56% 对 1.42%。两边已计入 PE slots 均为 100%。这说明 q4 调度在这段 prefill 早期
窗口提高了单位 SoC 周期内的任务和 DDR 请求覆盖率，值得继续验证；它尚未抵达 token 边界，且
早期命令前缀的相位差可能影响比例，不能直接推断整 token 延迟缩短。当前应等待相同输入下更长
周期窗口及首个 token，再比较同一位置的累计周期、DDR 字节、MIF busy/no-request 和 UART/NPU
overlap 标志。

两边随后均到达 `20,000,000 cycles`，可进一步检查 10M 初期差异是否延续。基线 accepted
command 为 `25,250`，q4 为 `25,892`（+2.54%）；Matrix done 为 `15,233` 对 `16,339`
（+7.26%），Complex done 为 `3,295` 对 `3,585`（+8.80%），但 DMA done 为 `6,603` 对
`5,841`（-11.54%）。DDR reads 为 `71,742,952 B` 对 `76,763,240 B`（+7.00%）。MIF active
分别为 `9,532,177 cycles`（47.66%）和 `10,199,987 cycles`（51.00%），MIF no-request
分别为 `10,407,362 cycles`（52.04%）和 `9,736,022 cycles`（48.68%）。Matrix compute
window 从 `1,168,448` 增至 `1,260,736 cycles`（占整窗 5.84%→6.30%），两边已计入的 PE
slot 都是 100%；Matrix/Complex overlap 仅从 `307,366` 增至 `314,916 cycles`（1.54%→
1.57%）。这一阶段 q4 的 DDR 请求覆盖和 Matrix/Complex 完成数继续略高，但 MIF 读间隙和
首拍等待也上升，DMA 完成数下降；同时仍没有 UART token。它支持“更多预取可扩大早期 MIF
忙窗”的判断，却还不能证明每个 token 更快。基线与 q4 的精确进度行分别取自上述两份
`.sim.log` 的 `sim_cycles=20000000` 记录；应继续以相同完整 token 边界的周期和 UART 输出做验收。

在 `30,000,000 cycles` 检查点，趋势相近但差距没有转化为 token 证据：q4 accepted command
`38,617`，基线 `37,398`（+3.26%）；Matrix done `24,349` 对 `22,414`（+8.63%），Complex
done `5,344` 对 `4,964`（+7.66%），DMA done `8,738` 对 `9,847`（-11.26%）。DDR read
bytes 为 `115,663,120 B` 对 `106,138,792 B`（+8.97%）。MIF active 占比为 q4 `51.23%`、
基线 `47.01%`；MIF no-request 为 `48.48%` 对 `52.72%`。Matrix compute window 占比为
`6.27%` 对 `5.79%`，PE slots 仍均为 100%；Matrix/Complex overlap 只占全窗 `1.55%` 对
`1.50%`。AXI read/write overlap 为 0，写流量仅数 KB。该检查点加强了“Q4 改善了早期访存覆盖、
但 DMA/Matrix/Complex 阶段并未全面均衡”的判断：MIF 仍有近一半周期无请求，矩阵计算窗仍不到
7%，引擎间 overlap 很低，而且尚未输出 token。它仍是同一 prefill 前缀的累计快照，不代表完整
token 周期或稳定吞吐。

进一步按 MIF 无请求时的活动引擎掩码拆分 30M 检查点（mask bit 0/1/2 分别表示 DMA/Matrix/
Complex active），纯引擎空闲 mask0 只有基线 `393,284 cycles`、q4 `374,813 cycles`，约占
全 SoC 周期 1.31% 和 1.25%。最大桶是 Complex-only：基线 `4,882,394 cycles`（16.27%）、
q4 `5,181,371 cycles`（17.27%）；DMA-only 从 `5,635,063`（18.78%）降至 `3,386,838`
（11.29%），Matrix-only 则从 8.02% 增至 9.91%。MIF arbiter 观察到的 client-valid-idle
计数仅为 DMA `30,645/33,916 cycles`、program `6,495/7,081 cycles`（基线/q4），远小于
MIF no-request 总量。因此主要现象不是有大量请求排队却被仲裁器挡住，而是引擎运行时大多没有
新的外存请求提交；Q4 主要减少 DMA-only 空档，没有消除 Complex-only 空档。掩码表示活动状态，
不能单独证明 Complex 阶段存在可独立预取的数据，也不表明数据依赖允许提前发起；下一步需把
Complex 活动区间与 compiler event/dependency、DMA 源/目的空间及缓冲区生命周期对齐，找出可安全
重叠的具体读事务，再评价调度或 RTL 请求队列改动。

当前性能判断：总线处于忙时效率接近峰值、全窗口利用率约一半；矩阵有效 PE slot 满载，但
Matrix compute window 占比和 Matrix/Complex 重叠仍低。下一步应优先用同一阶段的 v31/q4 SoC
计数比较预取隐藏效果，并针对可并行的独立 DDR fetch 与 Matrix/Complex/L1 本地操作安排调度；
暂不因带宽忙时或 PE slot 结果增加 PE 数量。该长仿真还未提供首个 UART token，不能作为语义、
完整对话或目标 token/s 验收证据。

### 2026-10-03 Complex 空闲周期按 opcode 与 L1 copy 复核

为定位 `Complex-only` MIF 空档的可调度窗口，SoC Verilator testbench 增加了
`mif_no_req_complex_opcode<ID>` 计数，并修正 L1→L1 `COPY_1D` 统计的地址空间判定（源、目的均为
L1）。远端以 32 个编译线程构建了独立 testbench，运行时仍限制 Verilator 线程数为 2；该遥测
改动不改变 RTL 和模型程序。新 profile 使用 Q25FUL2 32K cross-layer-Q4 包、DDR timing、完整
30-token ChatML“你好”前缀，日志为
`.work/logs/qwen25_soc_crosslayer_q4_opcode_profile_30m_20261003.sim.log`，stdout 为同名
`.stdout`。在 `10,000,000 cycles` 检查点，host wall 为 `902.607 s`，尚未输出 UART token；这是
prefill 中段的遥测采样，不是完整 token 延迟。

该窗口 DDR 读 `42,433,496 B`，按 100 MHz、64-bit 数据口的 800 MB/s 理论峰值折算，平均约
`424.3 MB/s`（理论带宽的 `53.0%`）；MIF active 为 `5,638,737/10M cycles`（`56.39%`），忙时
约 `752.5 MB/s`（`94.1%`）。Matrix compute window 占 `7.04%`，其窗口内 PE slots 为
`2,814,208/2,814,208`（`100%`）；Matrix/Complex overlap 为 `168,805 cycles`（全窗 `1.69%`）。
因此此处仍是窗口间供给/调度问题，不是活跃 Matrix 窗口中的 PE 空槽。

MIF no-request 总计 `4,318,053 cycles`（`43.18%`）。按活动掩码拆分，DMA-only 为 `1,292,094`
（`12.92%`），Matrix-only `1,114,284`（`11.14%`），Complex-only `801,408`（`8.01%`），纯
全引擎空闲仅 `168,041`（`1.68%`）。进一步按 Complex opcode 对齐时，Complex 活动且 MIF 无
请求的主要 opcode 为 `FP32_REQUANT (0x8c): 257,571`、`ONLINE_SOFTMAX_PV (0x90): 254,467`、
`F2I (0x85): 210,463`、`FP32_MUL_SCALE (0x92): 172,698` 周期。该 opcode 桶包含同时有其他
引擎活动的周期；其中 Complex-only 的 `801,408` 周期仍需与 DMA task 和 L1 bank 生命周期结合，
不能直接全算作可覆盖的 DDR 读取窗口。

修正后的 DMA 交叉计数显示 L1→L1 `COPY_1D` 在 `1,463,939 cycles` 内执行，其中
`1,449,176 cycles` 同时没有 MIF 请求；同一 no-request 采样内所有 L1→L1 DMA 操作合计
`2,011,145 cycles`。这确认早先某些遥测报告中 `dma_l1_l1_copy_active_cycles=0` 是 testbench
地址空间分类错误，而非不存在本地搬运。静态图审查已识别 MQR4 INT16 bias epilogue 展宽为主要
`COPY_1D` 候选，但本次运行包与那份 v32 静态图不同，不能把静态命令数直接等同到本运行周期。

当前证据支持两个后续动作：先在同一运行图中精确映射 L1 copy 的命令、字节和 MQR4/Complex
阶段；再评估把 INT16 展宽及其后续 scale/bias 合并进 Matrix FINAL 的定点输出路径，以释放共享
DMA 通路并减少 L1 往返。任何合并都必须先通过 CPU/CModel 逐位数值验证和 SoC 同周期 A/B；
`30M-cycle` opcode profile 仍在运行，完成前不宣称优化收益或完整对话通过。

### 2026-10-03 online-softmax/PV 候选 300M SoC 同周期复核

对同一 Q25FUL2 v31、32K 容量、ChatML“你好”两 token DDR timing 输入，基线
`.work/logs/qwen25_soc_mqr4_fast_scale_nihao_2tok_20261003.sim.log` 与
online-softmax/PV 同步 RAM 候选
`.work/logs/qwen25_soc_complex_streamram_nihao_2tok_20261003.sim.log` 均到达
`300,000,000 SoC cycles`。由于远端还有多个仿真并发，host wall `17,523.231 s` 与
`19,213.210 s` 不能用来比较硬件性能。按相同 SoC 周期计数，候选 accepted command 为
`361,453`，基线 `358,811`（+0.74%）；DDR read bytes 为 `1,196,993,816 B`，基线
`1,189,556,904 B`（+0.63%）；MIF active 为 `158,679,836/300M`（52.89%），基线
`157,691,962/300M`（52.56%）；Complex done 增加 0.82%，Complex active cycles 减少 2.81%。
Matrix compute window 占比为 10.54% 对 10.50%，窗口内 PE slot 两边均为 100%；Matrix/Complex
overlap 占全窗口 1.29% 对 1.28%。两边都没有 UART token，DDR 写入仅约 57 KB，读写 overlap 为
0。该 SoC 结果说明局部 ONLINE_SOFTMAX/PV 约 43% 的周期下降对全图有小幅正向效果，但端到端
提升仍不到 1%，首 token 与对话验收仍缺失；主要限制依然是 MIF 全窗口约一半时间无请求和
Matrix/Complex overlap 很低，而非矩阵计算窗内 PE 空槽。

### 2026-10-04：Matrix/Complex 活跃时间匹配与 PE 缩减门槛

本节把“引擎 active”与“计算 lane 真正发射”分开分析。SoC testbench 的 Matrix/Complex active 是任务从接受到完成的 busy 区间，可能包含 L1 交互和控制等待；Matrix 的 `compute_window` 和 `active_pe_slots/available_pe_slots` 才用于测 PE 发射。当前 Direct Array 用 4 个物理 PE，计数器每个可用计算周期记 4 个 PE 槽。因此 PE slot=100% 只说明有效计算窗口内四个 PE 没有空槽，不表示 Matrix 占满整个 token。Complex active 同样不是 FMA lane 利用率，不能据它单独决定削减浮点流水 lane。

可用的完整 SoC 中期样本来自旧 Q25FUL2 32K v31/v37 仿真，和当前禁用 W4A4、4×8 乘法叶的最终 RTL 不是同一冻结快照，故用于容量估算而非当前版本性能验收。3.05B-cycle 检查点 Matrix compute window 为 291.24M（9.55%），窗口内 PE slots 为 100%；同一时期 Complex active 约 24.7%，但 active-mask 没有给出同版本的 Matrix/Complex overlap。另一组 2026-10-03 同周期样本中，Matrix compute window 为 10.50–10.54%，PE slots 为 100%，Complex active 约 14.6%，Matrix/Complex overlap 约 1.28–1.29%。多组早期 profile 的 overlap 也大多只有约 1.3–1.7%。这些数据一致指向“有效计算窗口短、跨引擎重叠少”，而不是 Matrix 计算窗口内缺 PE；它们尚不能证明当前 4×8 RTL 的精确活跃比例。

面积层次来自当前最终 4×8 Matrix/Vector OOC：总计 80,998 LUT；Direct Array Engine 为 55,583 LUT。其 controller 子树 27,193 LUT（包含 20,262 LUT 的 MQR1 requant pipeline），datapath 子树 28,374 LUT（包含 22,097 LUT 的 array）；这几项有父子包含关系，不能直接相加。array 内四个物理 PE 分别约 4,572–4,678 LUT，合计约 18,500 LUT。简单按层级估算，移除一个 PE 的静态上限约为 4.6k LUT（Matrix/Vector 总量的 5.7%）；实际综合会因选择逻辑、累加归并和控制共享重新映射而变化。控制器和 datapath 的大头仍保留，故单纯减 PE 不足以解决 Matrix/Vector 面积超标。

吞吐代价可先用 PE 数近似估算：当前四 PE 的 W4A8 峰值是 32 MAC/cycle；减为三 PE 后是 24 MAC/cycle，峰值下降 25%，相同 Matrix 算术工作量的计算窗约乘以 `4/3`。若基线 Matrix compute window 为整段的 9.55–10.54%，多出的矩阵时间约为 3.18–3.51 个百分点。为了完整 token 总周期不增加，调度必须把至少同等的独立 Matrix 工作移入原 Complex-only 时段；按已有 1.28–1.29% 的重叠估算，目标 overlap 至少要提升到约 4.5–4.8% 的全窗口。该下界仍偏乐观，因为 PE 降低可能改变尾块、控制相位和 L1 面板节奏。

因此当前不削减 Complex FMA lane：Complex 的累计算子分类显示 `ONLINE_SOFTMAX_PV` 与 `FP32_REQUANTIZE` 合计约占 Complex active 的 79.7%，削减共享浮点通路会直接放大已测主要工作量。Matrix 3-PE 只适合作为性能保持型隔离实验，前置条件是先增加可解释的交叉遥测（Matrix issue/ready、Complex FMA lane valid/ready、L1 wait、opcode 分窗、同周期 overlap），并用 compiler DAG 把独立 Complex 工作与 Matrix tiles 并发发射。当前 gate/up 与 up projection 并发候选只在 CModel 8 个自回归位置验证数值，整体周期比基线慢约 0.03%，没有证明调度能够隐藏 3.2–3.5% 的矩阵增量。

是否保留 3-PE 候选以同一 RTL、同一 32K package、同一输入和 DDR timing SoC A/B 判定：首先完整输出 token 周期不得增加，其次三轮语义和 UART 可见文字必须一致；只有两项通过，且 OOC 确认 LUT 有净减、100/120 MHz 时序不退化，才可接受。测试必须同时报告 PE slots、Matrix compute window、Complex lane 发射率、两单元 overlap、MIF no-request 分类和 token 边界周期。未完成这些同源 A/B 前，不把 active 比例当作削减 PE 的充分证据，也不宣称性能保持。

### 2026-10-04：Q 权重预取窗口与 Matrix/Complex overlap 的 CModel A/B

为核实 FINAL/epilogue 重排能否增加单 token 窗口重叠，使用同一 Qwen2.5 AWQ 权重、W4A8 composition、校准参数、32K reusable KV 合同、1 MiB L1 与 position-0 输入 token `151644` 导出两份 Q25FUL2。对旧序排布的导出脚本做 no-op 对照后，两份实际命令图均为 76,487 条，命令 SHA-256 同为 `5f8fb2995f841007e6b8b74eaab3d33f420b47b9ab659fb3cc64461d877685fa`；CModel 输出均为 `38941`，周期及遥测逐项相同。这证明生产图原本就已按每 16 个 FINAL tile 后发当前批 epilogue 的顺序排列，本轮 reorder helper 没有改变真实命令流，也没有带来吞吐收益。不能把 synthetic fixture 的顺序单测视作性能改善。

随后以 `--cross-layer-q-prefetch-batches=4` 对比默认 2 批，命令图 hash 改变，但 command count、权重 image、参数 image、DDR 读取量和输出 token 保持不变。单位置 full-decoder CModel 结果如下：

| 指标 | 2 批基线 | 4 批候选 | 变化 |
| --- | ---: | ---: | ---: |
| 总周期 | 38,121,050 | 38,191,982 | +70,932（+0.186%） |
| DDR read bytes / transactions | 265,624,640 / 130,949 | 相同 | 0 |
| DMA active cycles | 35,034,736 | 相同 | 0 |
| DMA/compute overlap cycles | 15,907,322 | 15,836,390 | −70,932 |
| Matrix/Complex overlap cycles | 171,505 | 171,505 | 0 |
| Matrix active / Complex active cycles | 17,224,520 / 1,825,413 | 相同 | 0 |
| 输出 token | 38,941 | 38,941 | 一致 |

因此在当前调度与缓冲合同下扩大 Q 预取窗口没有减少 DMA 读量或提升 overlap，反而让这个 position-0 样本慢 0.186%；拒绝 4 批候选，保留默认 2 批。2 批包和 4 批包分别位于远端 `.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_eager_epilogue_20261004/` 与 `qwen25_static_full_q25ful2_qprefetch4_20261004/`，日志为 `.work/logs/qwen25_window_candidate_pos0_profiled_20261004.log` 与 `.work/logs/qwen25_qprefetch4_pos0_profiled_20261004.log`。这项 CModel 测试只覆盖 position 0、单个 BOS 输入和 full-decoder command graph；它不是完整 ChatML、长上下文、DDR timing SoC 或语义验收。

该样本的 Matrix/Complex overlap 为总周期的 **0.45%**，Complex active 为 4.79%，DMA active 为 91.9%，Matrix active 为 45.2%；DMA/compute overlap 则为 41.7%。它与旧 SoC 轮廓一致：当前可测的主要并行收益来自 DMA 与计算，Matrix/Complex 同周期并发仍不足以支持削减任一计算通路。下一轮调度分析应定位真实 DAG 中 Complex active 且 MIF 无请求的具体 opcode、依赖边和可独立 DMA，而不是增加预取批数或按 active 百分比盲目减 PE。

### 2026-10-04：MQR4 bias epilogue 常量预取候选

MQR4 带 bias 投影的每个 256-column epilogue batch 都要把一组 FP32 `1.0` 搬到专用 L1 scratch，供
`FP32_MAC` 实现 `accumulator × output_scale + bias`。旧图让这条 `COPY_1D` 等待第一个 Matrix FINAL
所依赖的 REDUCE 完成；但它的源是静态常量，目的地址 `MQR4_BATCH_ONES_L1` 与 Matrix state、FINAL
输出、bias、FP32 结果缓冲均不重叠，唯一真正需要它的消费者是相应 `FP32_MAC`。现在移除了 DMA 对
REDUCE 的依赖，保留每个 MAC 对常量装载事件的显式等待，允许 DMA 在 Matrix 执行尾部时先填充常量。

本机定向测试 `test_contiguous_final_batches_replace_per_tile_epilogue` 和
`test_preloaded_constants_add_no_dma_or_dependency` 通过，`test_qwen25_static_full_token` 的 26 项
测试也通过。远端组合测试中的 `test_qwen25_static_full_token` 26 项通过；同一命令下
`test_mqr4_bias_epilogue` 有 3 个 descriptor 断言因编译命令未携带 descriptor buffer 而失败。
随后远端 SSH 在 banner 阶段超时，远端工作区又缺少 Qwen composition、calibration 和 package，故本轮
没有完整模型 CModel 周期或 SoC token A/B。改动只验证了依赖图和功能单测，不宣称 overlap 或 token/s
已改善；需在完整模型同输入下比较 Matrix/Complex overlap、DMA active、总周期和输出 token 后，才可
接受为性能正向结果。本候选不减少 LUT，不计入面积优化收益。

同一轮又放宽了共享 per-token A8 的投影依赖。Q/K/V 和 gate/up 的下一消费者在前一个投影最后一个
MQR4 Matrix 命令完成后即可恢复 A8 状态并启动 ACCUM；它的首个 FINAL 仍等待前一投影最后一个
Complex bias epilogue MAC，因为两边暂时共用 FINAL 输出和 `output_scale` scratch。若事件池容量
迫使编译器在这条显式依赖前换池，`EVENT_REARM_RANGE` 会先排空旧池；候选回归确认没有 barrier 插在
前一 epilogue 与下一 Matrix ACCUM 之间，FINAL 边界则保留显式等待或受有序事件池 barrier 保护。
按真实 Qwen2.5 线性层尺寸构造的 7 投影命令图/事件池测试通过，且局部依赖不超过两个硬件等待事件。
本机和远端同版本静态编译器测试各 30 项通过。尚无可用 composition/package 执行
CModel 周期 A/B；因此目前只确认调度 DAG 有安全的并行窗口，未量化窗口长度，也未声称 token 周期
改善。该调度候选的目的，是先测出真实 Complex epilogue 与下一 Matrix ACCUM 的重叠，再决定是否有
足够余量支撑后续 PE 面积削减；当前 4-PE 结构保持不变。

同日复核：本机 Direct Array RTL 全回归通过，覆盖 W4A8 grouped-requant 的 K=896/1024/1280/4864，
这些有效计算窗口内 PE slots 均为 100%；MQR4 execution 回归通过 v2/v3/v4、双行 reduce、dense
shift 和 legacy-wide readback；Complex online Softmax/PV 回归通过；当前编译器调度与 epilogue 定向
测试共 30 项通过。它们验证功能和调度依赖，没有测量调度后的完整模型周期或 Matrix/Complex
overlap。工作区仅找到 2026-09-20 生成的旧 Q25FUL2 完整模型包，当前 composition/calibration 未找到，
该包不能代表当前 command DAG；因此不拿它冒充候选 A/B，也不据此削减 PE。

面积决策仍以同版本 XC7A200T OOC 为门禁：Matrix/Vector 80,998 LUT，120 MHz WNS −0.765 ns；
Complex compact-RNE 64,954 LUT，WNS −3.241 ns；二者合计 145,952 LUT，且尚未计 CPU/互连。已知大块
包括 Matrix PE array 22,097 LUT、MQR1 requant 20,262 LUT、Complex controller 17,313 LUT 和
Online Softmax/PV 7,801 LUT。没有本轮新增的综合 A/B 面积数字，故不记面积收益。下一轮只有在拿到
当前完整命令图并测出 token 周期、DMA/计算重叠和 Matrix/Complex 窗口后，才据此评估减少 MQR1
scale lane 或 PE 的可行性；任何候选都要求完整 token 周期不回退、语义一致，并复跑目标频率 OOC。

### 2026-10-04：MQR4 FINAL/scale 双缓冲窗口候选

为解除相邻 Q/K/V、gate/up 投影共用 FINAL 输出和 `output_scale` scratch 所形成的 FINAL 等待，编译器
候选把这两类值分配到两个 L1 bank：FINAL bank 为 `0xE1000` 与 `0xD9000`，scale bank 为
`0x374C0` 与 `0x37500`。相同 bank 的 FINAL 仍等待最后一个消费者的 Complex MAC；epilogue 的
`widened`/FP32 缓冲仍等待前一轮输出 DMA 完成，避免仅移动 FINAL 依赖后造成 scratch 覆写。所有新
L1 区间由导出器做对齐、边界和重叠验证。远端 32K Q25FUL2 结构导出成功，命令数保持 76,487，包
SHA-256 `5b72e5812a1cb60a6433a9c0bd57315f9baa0bfe434864f29a14482ed45fed36`；manifest 仍标记
`structural_compile_only=true`，所以导出本身不证明全模型数值正确。

在远端同一 CModel runner、同一完整 ChatML“你好”输入上，各跑 8 个生成 token。旧顺序、此前
shared-A8 overlap 和本次 ping-pong 三者输出文件 SHA-256 完全相同：
`a283a2df2113265e7b1d47589fe93e0a79b1472bd53f33e417dbce920d81f113`。本次候选末位置统计为
38,083,960 cycles，对比旧顺序 38,124,074（少 40,114，约 0.105%），对比此前 overlap 候选
38,092,456（少 8,496，约 0.022%）。DMA active/read workload 不变：35,034,736 DMA cycles、
265,624,640 DDR read bytes、130,949 read transactions、17,224,520 Matrix MAC cycles。DMA/计算
重叠从 15,907,322 增至 15,951,660；Matrix/Complex 重叠则从 171,505 降至 167,281，说明窗口
移动带来少量总周期收益，但没有提升 Matrix/Complex 并行时间。MQR4 hazard、operand 与 L1 bank
stall 计数均为 0。编译器完整测试 28 项通过，远端关键调度测试 3 项通过。

因此这只是无输出差异的调度候选，不能据 8-token A/B 宣称长对话或 SoC 性能通过；收益仅约
0.1%，Complex 重叠反而略降，也不能据此减少 PE。当前计数器没有给出 DDR 峰值带宽占用率或各
计算 PE 的周期级忙闲比例，90% DDR、95% PE 两项目标仍缺少直接证据。下一步应继续从事件时间轴
分析 prefetched weight/state、MQR4 FINAL 与 Complex epilogue 的真实读写区间，并以 3 轮完整 SoC
运行及 DDR 时序模型复测作为调度验收；双缓冲实现的长期收益待完整 SoC 周期数据决定。

### 2026-10-04：Q 权重预取批数的 770M SoC 同周期窗口

复核此前 2-batch 基线和 4-batch Q-prefetch 候选在同一 ChatML“你好”输入、同一 32K/DDR-timing
SoC 仿真中的 `770,000,000 cycles` 检查点。相对 2-batch，4-batch 的 accepted commands 为
`928,504` 对 `900,697`（+3.09%），DDR read bytes 为 `3,251,572,880 B` 对
`3,022,936,384 B`（+7.56%），MIF active 为 `430,956,575` 对 `400,658,394 cycles`
（55.97% 对 52.03%），MIF no-request idle 减少 `30,431,190 cycles`（−8.28%）。Matrix
compute window 增加 `6,788,992 cycles`（约 +8.21%），两边已计入的 Matrix PE slots 都为
100%；DMA/Matrix overlap 增加约 5.17%，Matrix/Complex overlap 增加约 2.95%。读字节除以整个
770M 周期窗分别约为 3.93 和 4.22 B/cycle；若以 64-bit、100 MHz 的 8 B/cycle 理论口径折算，
只相当于约 49.1% 和 52.8% 平均读带宽，距离 90% 仍有明显差距。

这组同周期遥测支持 4-batch 在该 prefill 窗口隐藏了一部分访存空档，MIF busy 与 Matrix compute
均增加；它仍不是完整 token 边界，两个 `.stdout` 在采样时都没有 UART token。该候选的 8-token
CModel 比 2-batch 慢约 0.186%，所以暂不把 4-batch 设为默认，也不以阶段性 command/byte 增长
宣称端到端加速。下一步应让两种 package 都跑到相同首个完整 UART token 边界，并再跑 decode
token 窗口，比较每 token SoC cycles、UART 可见文本、DDR bytes、MIF no-request 分类与 PE slots；
如果 4-batch 的新增请求最终被空转或重复执行吸收，应拒绝该策略。该对照还显示当前主要缺口是
未提交可并行 DDR 请求的窗口，而非 Matrix compute window 内的 PE 空槽；因此暂不削减 PE。

### 2026-10-04：第三组 FINAL/scale bank A/B 判定

为消除 V projection 复用 Q projection FINAL/scale bank 时的依赖，曾增加第三组 scratch：FINAL
地址 `0xDC000`（9,728 B）和 scale 地址 `0x37540`（16 B）。它们与已有双缓冲候选使用同一完整
ChatML“你好”输入、同一 32K Q25FUL2 静态程序及 8 个自回归位置，在远端 CModel 上完成对照。
三组 bank 与旧序、shared-A8 overlap、双缓冲版本的输出文件 SHA-256 全部相同：
`a283a2df2113265e7b1d47589fe93e0a79b1472bd53f33e417dbce920d81f113`；逐位置生成 token 也完全
一致。

第三组 bank 的末位置为 `38,083,960 cycles`，与双缓冲完全相同；DDR read 为
`265,624,640 B / 130,949 transactions`，DMA active `35,034,736 cycles`，Matrix MAC active
`17,224,520 cycles`，DMA/compute overlap `15,951,660 cycles`，Matrix/Complex overlap
`167,281 cycles`，hazard、operand 与 L1 bank stall 均为 0。双缓冲已实现的周期收益相对旧序为
40,114 cycles（0.105%），第三组 bank 对双缓冲没有额外周期或窗口收益，却额外占用约 9.5 KiB
FINAL scratch。故第三组 bank 判负，编译器恢复为 FINAL/scale 双缓冲分配；保留已有双缓冲候选。

恢复后的远端 `test_qwen25_static_full_token` 回归为 28 项通过。上述 A/B 是 CModel 的短生成段，
不包含 DDR timing SoC，也不证明完整长对话吞吐达标；第三组 bank 的结构导出包仅用于此次对照，
不作为后续部署包。面积方面这次没有 RTL 变化或综合面积下降，不计作面积优化成果。

### 2026-10-04：跨投影 epilogue scratch 双 bank 调度候选

当前 Q/K/V、O、gate/up、down 投影已经交替使用两组 Matrix FINAL 与 output-scale 地址，但 bias
epilogue 的 INT16→INT32 widen、FP32 输出和 F2I scratch 仍全部落在同一组 L1 地址。为保护这些
共享 scratch，层链接器此前让每个投影的首个 widen 等待上一投影的最终 DMA 完成；这条跨 bank
等待会阻止下一投影在前一投影 Complex MAC 期间提前写入自己的 widen 区。

候选为 epilogue scratch 配置第二组地址：widen/FP32 输出位于 `0xA4000`、`0xA9000`，与现有
`0xE4000`、`0xE9000` 分别配对；新增区域位于常驻 profile 结束地址 `0xA0000` 之后，且避开
`0xA0000..0xA4000` 的 attention probability panel。widen 与 FP32 目的 buffer 按 FINAL bank 奇偶
选址，F2I 写回同一 bank。链接器只要求复用相同 bank 的新 epilogue 等待其上次最终 DMA；共享 L1
目的地址上的 FP32 乘数向量则在上一 epilogue 最后一个 Complex MAC 读完后即可重载，不必等后续结果 DMA。这样分别
按 scratch 的真实最后写者和常量的真实最后读者建立依赖，不改变量化、舍入、bias 或输出字节。

远端 `compiler.tests.test_qwen25_static_full_token` 28 项通过，覆盖 QKV 双 bank 与同 bank 生命周期
依赖图。组合运行 `test_mqr4_bias_epilogue` 时发现测试把共享 opcode `0x47` 的 MQR4_GEMM、
MQR4_CONTINUE 和 MQR4_INLINE 都当作有 descriptor 的命令；后两类按 ABI 本来就没有 descriptor。
已将断言范围改为实际带 descriptor 的 GEMM 项，远端复测尚未完成。远端 Q25FUL2 候选导出未完成：Make 的
`conda run -n tf_2_18` 环境在远端不存在；改用远端 Miniforge 直跑之前 SSH relay 又在 banner 阶段
超时。因此本候选目前只有静态 DAG/单测证据，没有 CModel 周期、Matrix/Complex overlap 或 SoC
token A/B，不能宣称吞吐提高或纳入默认部署图。该改动仅重分配现有 1 MiB L1 中的暂存地址，不变更
BRAM 容量，且没有新的 LUT/时序综合结果；它不是已验收的面积优化。

### 2026-10-04：共享 epilogue 常量按最后读者重载

在双 bank 候选基础上继续检查 MQR4 bias epilogue 的事件图。每个投影的 FP32 编译期乘数向量由每个
批次的 `FP32_MAC` 读取，投影之间复用同一个 L1 目的地址；旧依赖却把下一次常量装载串在上一投影
最后一笔输出 DMA 后面。由于该 DMA 只写结果、不再读取乘数向量，这比真实生命周期多等待了一个
DMA 尾段。现在下一投影的装载只等待
前一投影最后一个 `bias_epilogue_mac_batch_*` 完成。每组 widen/FP32 scratch 的复用仍等待同 bank
上一组的最终输出 DMA，故没有放松结果缓冲的读写保护。

依赖图回归断言：新常量装载等待上一投影最后一个 MAC、但不等待最后输出 DMA；Q/K/V ping-pong
scratch 的 FINAL、widen、FP32、F2I 和同 bank 最终 DMA 保护仍成立。本机定向 Python 回归
`test_qwen25_static_full_token` 与 `test_mqr4_bias_epilogue` 共 36 项通过（10.45 s）。SSH relay
在 banner 握手阶段超时，因此本轮无法把修订同步后在远端复测，也未能生成同版本 CModel / DDR-timing
SoC A/B；当前证据证明的是依赖安全，不是周期收益。该改动不触及 RTL，因而不增加硬件面积；已有
Matrix/Vector、Complex OOC 面积热点和时序结果仍以《NPU面积优化日志》7.14 为准。

下一步需要在相同 32K Q25FUL2 与完整 ChatML 输入上对照输出 token、完整 token 周期、DMA/Matrix
overlap、Matrix/Complex overlap 和 DDR bytes。若常量 DMA 只是提前发射但被其他 DDR 请求阻塞，或让
关键输出窗口变慢，则撤回这一依赖放宽；只有完整 SoC 周期不退化且语义一致，才作为有效调度优化。

### 2026-10-04：当前远端 OOC 基线与窗口双缓冲候选状态

随后恢复远端同步并完成 Q25FUL2 epilogue 双 bank 候选的结构导出，SHA-256 为
`4a7fc905ce5a10abda978befc00a34ac71859d378fb6e948c50054604e3019a6`。导出包包含 32K KV 环、
76,487 条指令；导出阶段仍标记 `structural_compile_only=true`，不代表数值或 SoC 验收。远端
`test_qwen25_static_full_token` 与 `test_mqr4_bias_epilogue` 合计 37 项通过。

调度图候选把 Q/K/V 与后续投影的 FINAL/output-scale/widen/FP32 scratch 分成 ping-pong bank，
并让共享 FP32 乘数向量在上一投影的最后一个 MAC 读完后立即重载。独立的 widen/FP32 bank 仍等
待同 bank 上一轮最终 DMA 完成。该变化放松了真实最后读者之后的依赖，但还没有通过等价 token
周期 A/B。

当前远端 CModel 基线曾在 position 0 记录 `cycles=37,940,882`、DMA 活跃 `35,034,736`、Matrix
MAC 活跃 `17,224,520`、DMA/计算重叠 `16,108,802`、Matrix/Complex 重叠 `151,081` 周期，DDR
读取 `265,624,640` 字节。随后检查失败命令发现这是**无效输入下的诊断数据**：runner 把输入
token 写到 `0xFFFF0`，但这个旧 Q25FUL2 包的首条 embedding `GATHER_ND` 从命令字段解析出的索引
地址是 `0x10000`。所以 position 0 读到的是陈旧 L1 值，输出 `311` 不代表给定 ChatML 的 logits；
position 1 又把陈旧值作为索引，触发 `NPU_STATUS_ADDR_FAULT`（fault address 未捕获，为 0）。
这次运行未完成 prefill，也没有有效的周期、带宽或 token/s 结果。

失败命令原始字为 `lo=0x000100006000037f`、`hi=0x2c00ffffff119000`，opcode 字段解码为
`GATHER_ND`，其 index L1 reference 为 `0x1000`，按 16-byte 单位换算即 `0x10000`。batch-drain
运行出现同一地址错误，根因是 runner/package 的标量地址 ABI 不匹配，而非提交模式。runner 已改为
从 embedding GATHER 命令推导 token-index L1 地址，以兼容历史位置与新导出布局；需要远端重编译后
分别运行旧包和双 bank 候选，确认输入 token 正确、首 token logits 合理，再测窗口周期。

在地址错配被修复前，同一 baseline 的 feeder 对照如下。两种模式都读取了错误的 token index，并在
position 1 报地址故障；这些数值不作为性能验收结果。

| CModel feeder | position 0 cycles | DMA/计算 overlap | Matrix/Complex overlap | position 1 |
| --- | ---: | ---: | ---: | --- |
| 流式 submit | 37,940,882 | 16,108,802 | 151,081 | 地址故障 |
| batch-drain | 44,636,933 | 9,555,374 | 8,458 | 地址故障 |

错误输入下流式 feeder 与 drain 的差异仅供定位提交方式；它不能证明流式调度的有效性能收益，也
不能用于推断 Matrix/Complex 窗口重叠。修复地址 ABI 后需重新采集完整位置统计。

下一步先修复并定位跨位置的 CModel 地址故障，再在同一包、同一输入和相同线程数下运行基础图与
双 bank 图；比较每个位置的完整周期、DDR 读写字节、Matrix/Complex 并行周期和窗口预取等待。
只有结果 token 一致、运行完成且关键窗口等待下降，才保留调度候选。当前层级 OOC 面积和时序
见《资源面积分析与压缩》7.17；两者都是基线报告，尚无本候选的 LUT 面积 A/B。

### 2026-10-04：地址 ABI 修复后的完整 ChatML 前缀 A/B

runner 现从 embedding `GATHER_ND` 解出 token-index L1 地址，避免与包中的实际索引地址不一致。
在同一远端 CModel、2 线程、同一 30-token `你好` ChatML 前缀上，对旧 Q25FUL2 图和 epilogue
双 bank 候选各运行完整 prefill，并在末尾生成一个 token。两边均完整运行 30 个位置、每位置
执行 75,983 条命令，无地址错误；最终输出都为 token `108386`。候选保持数值结果一致，但周期
和窗口统计为负向：

| 指标 | 旧图 | 双 bank 候选 | 差值 |
| --- | ---: | ---: | ---: |
| position 0 cycles | 37,940,882 | 38,062,672 | +121,790（+0.321%） |
| position 29 cycles | 37,943,234 | 38,065,024 | +121,790（+0.321%） |
| DDR read bytes / transactions | 265,624,640 / 130,949 | 相同 | 0 |
| DMA active cycles | 35,034,736 | 相同 | 0 |
| DMA/compute overlap cycles | 16,108,802 | 15,971,028 | −137,774（−0.855%） |
| Matrix/Complex overlap cycles | 151,081 | 166,153 | +15,072（+9.98%，总周期约 +0.04 个百分点） |
| Matrix MAC active cycles | 17,224,520 | 相同 | 0 |
| 完整前缀后生成 token | `108386` | `108386` | 一致 |

因此该双 bank epilogue 图虽然增加了少量 Matrix/Complex 同周期活动，但削弱更多的 DMA/计算重叠，
使每位置总周期增加约 0.32%。本轮判定它没有性能收益，不能作为面积/吞吐优化保留依据；不能
只看 Matrix/Complex overlap 的相对百分比而忽略其绝对窗口很小。日志分别为
`.work/logs/q25ful2_baseline_nihao_fullprefill_20261004.log` 和
`.work/logs/q25ful2_epilogue_candidate_nihao_fullprefill_20261004.log`。

同时在通用编译器准入排序中尝试将“具有后续计算消费者的已就绪 DMA 预取”提前到无依赖的不同
计算引擎任务之前；刚就绪的跨引擎消费者和 Complex 原子分片组仍优先，任务依赖没有变化。远端
模型编译测试 74 项、CModel 指令流水测试 6 项通过，其中已有的权重预取流水用例仍观察到正的
DMA/Matrix overlap。这个策略目前只证明顺序合法和流水回归未破坏，不等于完整 Qwen 图的性能
改善；Q25FUL2 独立静态图也没有通过这项通用排序器生成。应先在真实包中量出窗口收益，再考虑用
其收益抵消 PE 缩减造成的计算窗增长。

### 2026-10-04：2-token SoC 交互仿真末次窗口的空窗分类

检查远端 `qwen25_soc_mqr4_fast_scale_nihao_2tok_20261003.sim.log` 的最后一条进度记录：
`sim_cycles=1,540,000,000`，随后日志停在 `SOC_QWEN25_CHAT_INPUT_READY index=22`；当前没有对应
仿真进程，`.stdout` 仍只有终端提示，没有 UART token 或 turn-end。该运行没有自然完成，以下数据仅作
调度遥测，不能换算 token/s，也不能作为语义或吞吐验收。

| 计数项 | 1.54B 周期快照 | 占总周期/窗口 |
| --- | ---: | ---: |
| DDR read bytes | 5,894,016,400 B | 平均约 382.7 MB/s，即 800 MB/s 峰值的 47.8% |
| MIF active | 781,137,377 cycles | 50.7% |
| MIF no-request idle | 755,203,114 cycles | 49.0% |
| MIF 活跃窗口内折算读带宽 | 约 754.5 MB/s | 约 94.3% 峰值 |
| Matrix compute window | 162,862,336 cycles | 10.6%；窗口内 PE slots 为 100% |
| Complex active | 348,084,312 cycles | 22.6% |
| Matrix/Complex overlap | 18,292,997 cycles | 1.19% |
| DMA active / DMA-Matrix overlap | 1,106,025,017 / 714,788,116 cycles | 71.8% / 46.4% |

按 testbench 的 engine mask 分类，no-request 周期中最大的类别是 **Complex-only 280,921,726**
(占全窗口 18.2%)、**DMA-only 219,922,158** (14.3%)、**Matrix-only 133,992,149** (8.7%)；
三者都没有活跃引擎的周期为 16,159,953 (1.05%)。因此可优先检查 Complex-only 区间能否提前启动
下一组权重/状态 DMA，以及 Matrix-only 区间是否在等待 Complex 结果或 DMA 面板；引擎 `active` 是任务
区间，不代表该区间内每拍都在发请求。DMA 与 Complex 的同周期重叠目前仅占全窗口约 1.84%，说明
Q-prefetch 加深之外还需要查实际 DAG 依赖和 L1 地址生命周期。

面积决策暂不削减 Matrix PE：虽然整个 SoC 的 Matrix compute window 只占 10.6%，但该窗口内四个 PE
槽位全满；若减 PE，额外计算窗是否能被上述 Complex-only/DMA-only 时间隐藏，尚无同源 A/B 证据。下轮
候选必须报告输入请求到达、DMA 首拍/末拍、Complex opcode、Matrix PE 发射和 token 边界周期；只有完整
输出周期不增加、结果一致，才将重叠收益用于支持面积折减。原始遥测路径为远端
`.work/logs/qwen25_soc_mqr4_fast_scale_nihao_2tok_20261003.sim.log`，UART 路径为同名 `.stdout`。

### 2026-10-05：预取准入排序与矩阵回归复核

编译器准入排序让已就绪、具有后续计算消费者的 DMA 预取先于无依赖的异引擎计算进入窗口；
刚就绪的直接消费者和 Complex 原子分片组仍然优先，数据依赖与资源冲突规则不变。远端
`test_direct_outer_schedule` 与 `test_instruction_pipeline_cmodel_e2e` 共 10 项通过，观测到
DMA→Matrix overlap 542 cycles、Matrix→Complex overlap 162 cycles、Direct Matrix→Complex
overlap 98 cycles、requant→activation overlap 528 cycles。它们证明这些指令序列可重叠执行，
但属于 CModel 微基准计数，不表示完整 Qwen token 的 DDR 利用率或总周期已经改善；仍需用同一
模型包、相同 DDR 时序和完整输出路径对照。

同时以远端 Verilator 对当前 Direct Array testbench 完成回归。W4A8 grouped requant 的 Qwen
`K=4864` 用例为 3,547 cycles，PE 活跃槽为 9,728/9,728；`K=896/1024/1280` 用例也均为
100% 的测试窗口槽占用。Direct Array 的通用 INT8/INT16 与边界用例同样通过。远端缺少
Icarus Verilog，原 Make 目标中的 Icarus 编译阶段无法运行，因此使用 Verilator 执行同一个
SystemVerilog testbench；矩阵削减 PE 的候选尚无完整 SoC 周期 A/B，不能假定额外周期可以被
DMA 或 Complex 窗口隐藏。

2026-10-06 在远端针对当前 W4A8 Direct Array 工作树重跑调度和 CModel pipeline 定向测试：
`test_direct_outer_schedule` 与 `test_instruction_pipeline_cmodel_e2e` 共 **10 项全部通过**。
短流水微基准报告 DMA→Matrix **542 cycles**、Matrix→Complex **162 cycles**、Direct
Matrix→Complex **98 cycles**、Direct requant→activation **528 cycles** 的并行窗口。测试只验证
任务顺序、数据依赖和短指令链可重叠；没有完整 Qwen 模型包、DDR-timed SoC 和完整 token 周期
A/B，因此不能据此宣称 overlap 或 token/s 相对基线提高。下一步要把该准入排序用于可执行完整图，
再比较同一输入的 token cycles、DDR bytes、PE slots 和跨引擎 overlap 后才决定保留收益。

### 2026-10-06：SoC 遥测口径复核与验收缺口

复核 `.work/logs/qwen25_soc_handshake_probe_20260920.log` 的 5,000,000-cycle 进度快照：
Matrix 有效 PE 槽为 `1,256,960 / 1,297,280 = 96.89%`，达到目标的局部窗口门槛；DMA active 为
4,362,714 cycles，Matrix active 为 3,909,868 cycles，二者重叠 3,632,473 cycles。该快照只有
509,942 个 Complex active cycles，说明当时 Matrix/Complex 并行占比仍有限。MIF active 为
3,274,715 cycles（65.49%）。AXI 已接收读 beat 为 3,076,104、写 beat 为 192；按该 SoC 64-bit
AXI、每周期一拍折算，读数据通道为 `3,076,104 / 5,000,000 = 61.52%`，写数据量相对很小。
该比例是早期 5M-cycle 快照中的 AXI beat 占用，不能冒充完整 token 的 DDR 带宽利用率。

同期 `mif_ar_stall=0`、`mif_r_backpressure=950`，但 `mif_inter_request_idle=1,681,348`，表明该
窗口的主要空闲更像是请求间没有可发工作，而不是 AXI 地址通道被持续反压。进一步区分 DMA、
Complex 与 Matrix 的 DAG 空窗，需要使用完整 token 的同源周期计数；这份探针日志没有 token
完成标志，不能据此判定端到端性能。

另一个独立的 SoC DDR 审计包 `.work/logs/qwen25_ddr_audit_v39_soc_20260920.json` 统计了
264,064,960 B 外部 DMA 流量，其中权重 246,980,608 B、KV 17,071,168 B，区间重复读取为 0。
它是编译包/命令流的字节审计，不是该 5M-cycle 仿真的总线实测值，二者不可拼接成吞吐率。
32K SoC semantic gate `.work/logs/qwen25_soc_q25ful2_v31_32k_semantic_gate_20260921_final.json`
仍为 `ready=false`：包虽声明 32K KV 容量和复用 command graph，manifest 却标记
`structural_compile_only=true`、`whole_token_executable=false`、`long_dialogue_executable=false`，
阻断点是完整 24 层 CModel 数值验证。因此，当前证据只支持“Matrix 局部 PE 利用率达到 95%”，
不支持“DDR 达到 90%”“32K 对话语义通过”或“SoC 达到 1.9 token/s”。

下一轮性能验收须从同一份可执行 32K 包、同一次 DDR-timed SoC 三轮运行中同时采集：完整 UART token
文本及时间、每轮/全程周期、每轮实际 AXI read/write bytes、可持续理论 beat 上限、MIF active/idle、
DMA 与 Matrix/Complex 的 busy-overlap、Matrix active/available PE slots，以及 Complex 各算术 lane
busy/available cycles。这样才能判定空窗来自软件依赖/调度、总线请求间隙或计算吞吐；当前不能因为
局部 PE 已满而增加 PE，也不能因为单个 MIF 窗口低于峰值而确认 DDR 是唯一瓶颈。


### 2026-10-08：供给空窗、带宽匹配和分块边界复核

当前四个物理 Matrix PE 的 W4A8 峰值为32 MAC/cycle，Complex 已让 Online PV 复用两条 FP32 FMA，普通八lane FP16合同仍保留。不能用任务busy时间代替算术发射率，也不能把DMA/Matrix重叠当成Matrix/Complex重叠。

对单行decode，若W4权重不重复读、不含metadata，每个权重byte对应2 MAC；64-bit、100 MHz、每周期一拍的读端达到90%时，只能供给`8×0.9×2=14.4 MAC/cycle`。若每128个W4权重另外含8 B配置，这是一个明确标注的估算假设，需求降为`8×0.9×128/(64+8)=12.8 MAC/cycle`；实际应以当前包的code/profile/KV审计计算，不能拿该metadata假设代替实测。四PE的32峰值足以覆盖这两个单行条件，两PE的16峰值只剩约11%无metadata余量，任何入阵气泡、尾块或MQR4输出占用都可能吃掉它。

prefill复用同一权重处理M行时，权重侧算术强度升为2M MAC/B，32MAC峰值与90%读带宽的交点为`M=32/(8×0.9×2)≈2.22`。因此“decode带宽受限”不能推导出“真实prefill也能无代价减PE”；应先让编译器批处理行并保持A8每行scale/因果依赖正确，再测完整前缀。同样，最大上下文32K是容量配置，不代表此次真实输入有32K token。

独立既有DDR字节审计的264,064,960 B，仅在假设它就是当前token全部外存流量、8 B/cycle物理容量且忽略读写切换时，给出：

| 时间口径 | 周期下界/上限（100 MHz） | 含义 |
| --- | ---: | --- |
| 理想纯搬运下界 | 33,008,120 | 没有DDR等待、计算或主机空窗 |
| 全token有效字节达到90% | 36,675,689 | 约2.73 token/s，严格假设条件下 |
| 2 token/s总预算 | 50,000,000 | 相对90%纯搬运还余13,324,311 cycles |
| 1.9 token/s总预算 | 52,631,579 | 相对90%纯搬运还余15,955,890 cycles |

这不是当前SoC已测速度。并且在固定264MB实际流量下，2token/s对应的全token有效DDR占用只有66.0%；要声称90%必须缩短整个token至约36.7Mcycles，不能通过重复搬运或把AXI读写端的独立峰值相加来凑比例。DDR物理读写共享带宽及方向切换成本应由时序模型计入。

分块流水只对已完成全部K累加、已确定输出scale的elementwise消费者提前释放。逐token absmax、MQR4全行动态INT16输出归一化、RMSNorm及Softmax需要全行/分片合并屏障，不可去掉事件依赖伪造重叠。应并行的是下一weight panel预取、已退休且不会再修改的输出tile消费和无地址冲突的写回；双缓冲槽的最后reader/writer退休事件负责回收。当前通用准入排序已有直接消费者优先、提前预取和有限预算防止DMA填满任务窗口，但Q25FUL2独立静态图没有自动经过同一排序器；微基准窗口收益不等于原生完整模型收益。

面积优先仍针对NPU。`29f5205`将Complex小查表拆成四单写bank，并寄存Online numerator物理读地址：Complex58,583→50,193 LUT，120 MHz setup+0.455ns；hold仍负。Matrix53,112与之求和103,305，尚高于70,000。改变存储描述比仅削减裸乘法器更有收益；没有修改CPU/SoC架构或其配置，也未用模型专用裁剪作为通用节省量。

另一项更强的风险证据是实际Online PV流水，而非单行GEMM的roofline。通用源
`qwen25_static_vertical_slice.py` 定义24层、14 query heads、64 head_dim，按128-token KV片调用Online PV、最后一次FINAL。把本轮寄存抽取候选的INT16 score=0/非均匀value微基准（INIT73,488、UPDATE74,111、FINAL655）代入

$$
C_{PV}(L)=24\times14\times[73488+(L/128-1)\times74111+655],\quad L\in128\mathbb{N},
$$

可得以下**限定于该指令序列和测试输入的外推**，尚未计入QK、权重GEMM、DMA、UART和CPU。

| 实际KV长度L | 单head的Online周期 | 24层14head总周期 | 100 MHz时间 |
| --- | ---: | ---: | ---: |
| 128 | 74,143 | 24,912,048 | 0.249120 s |
| 1024 | 592,920 | 199,221,120 | 1.992211 s |
| 32768 | 18,972,448 | 6,374,742,528 | 63.747425 s |

这不是完整token实测，也不是对所有score分布成立的严格下界；EXP范围/特殊值路径可能改变周期，未来不同映射更不能套用。它明确提示：当前Matrix权重流roofline合理，**不等于整个NPU已经与DDR匹配**。仅此Complex序列在1024实际KV下就外推接近2秒，低总线占用可来自EXP/score/value依赖供给空窗。下一步应把L1 value预取、score EXP和PV累加解耦成有限在途流水，并验证chunk级Matrix QK/Complex/PV槽所有权；不能再按`ceil(elements/cme_lanes)`把Online当作普通elementwise。当前CModel该分支仍是粗粒度cme_lanes加固定pipeline估计，未复现此逐score、两物理FMA、缓存及L1握手组织，不能用其低周期掩盖RTL瓶颈或宣称2.7token/s。


### 2026-10-08：驻留、吞吐与分块重叠的实测约束

缩小Mixed-FMA缓存容量不能仅看短向量回归：在beat/cycle L1、4row×256元素上，两slot虽保存全部结果，却将raw FP32/FP16/fixed FP16任务周期从3,475/1,112/3,177增到6,921/2,059/6,288。维持四slot。标准独立压力TB覆盖256/255尾片、全部1,024输出和受阻请求保持；该门禁后续必须与面积报告同时审查。

Compiler已有packed Direct tile的requant/unary consumer及有限Task Table跨engine准入排序，可让前一Complex tile与后一Matrix tile重叠，但**不能跨未完成的K归约或动态全row scale屏障**。通用编译器的排序入口位于`compiler/traditional/npu_model_compiler.py:schedule_parallel_admission`，Q25FUL2另有独立静态linker：目前其普通指令仍大多ordered，仅显式允许next-KV DMA与当前chunk的PV更新并行。没有把通用编译器的微基准收益冒充这个完整SoC图已自动重排。

进一步重叠应满足三项所有权条件：tile完成全部K后才向Complex发事件；双buffer在consumer退休前禁止覆盖；全row absmax/RMS/Softmax必须显式归约后才发最终输出。纯逐元素变换可以早消费，动态token scale不能为追求重叠改成局部tile scale而无量化语义验收。DMA读写AXI同时在途不等于DDR物理数据总线同时翻倍；请求利用率、真实有效byte/token和读写切换要分开计数。

新Online PV实验在同一score的SUB/EXP/sum期间预取value到已有四bank，既不增加算术lane也不改变最终RNE顺序。它改善供给等待，但共享FMA0的scalar recipe与向量运算仍有所有权排他（`npu_complex_engine.sv:fp_alu_req_ready`要求vector outstanding=0），因此还不是连续score级算术流水，更不能宣称PE95%已经满足。

总token层面的DDR90%与PE“时刻繁忙”需要区分窗口。单行W4 decode理想90% DDR只提供约14.4MAC/cycle，32MAC/cycle阵列若没有其它可用独立计算，其全token平均issue占比上限约45%；运算窗口95%并不矛盾。prefill M>2.22时权重复用可使算力成为瓶颈，不能用decode带宽结论直接砍PE。Attention的EXP/PV长分片则是独立瓶颈，单纯降低Matrix PE既不能填满它，也不能修复完整token期间的DDR空窗。


### 2026-10-08：精确profile带宽口径与Online数学链路瓶颈

检查当前`pack_mqr4_v3_profile`：W4 code以`q−8`存为signed INT4、zero以`zp−8`保留，二者差值不变；group的zero-point修正在MQR4应用sum(A)，没有用5bit权重损失W4A8峰值。compact v3 profile每tile为64B header+4B/group/output entry。忽略A、bias、KV、状态及DDR读写切换，对N=16、group K=128：

$$
B_W=64NG,\quad B_{profile}=64+4NG,\quad I=\frac{128NG}{68NG+64}\;\mathrm{MAC/B}.
$$

K896/G7时7,168+512=7,680 B、14,336 MAC，90%×8 B/cycle供给13.44MAC/cycle；K4864/G38时38,912+2,496=41,408 B、77,824 MAC，供给13.53MAC/cycle。四PE32MAC/cycle足以覆盖此单行理想供给，M-row权重复用时按M增加MAC/B，交点约M=2.36～2.38；prefill不应按decode结论无测量减PE。既有K4864/N16 MQR4基准4,631cycles（含供给/缩放/控制）与该90%字节搬运下界5,751.1cycles相比，仍有有限余量；不能把32→16峰值直接当作任务时间无损，也不能把此局部任务当作全token。

真实Online RTL阶段计数，128个INT16 zero score、64个非均匀value、原单在途L1 BFM、双FMA：INIT65,424cycles，其中SUB/EXP/sum51,456（78.65%）、vector13,056（19.96%）、value wait128、显式L1阶段777；physical FMA launch18,944/(2×65,424)=14.48%，L1 accepted2,179/65,424=3.33%。UPDATE也约78.52%数学阶段。这是**数学recipe/依赖/供给组织限制**，不是此测试中DDR不够快；request busy和任务busy不能当作PE发射率。数据见`.work/complex_pv_overlap_20261008/online_phase_profile.json`。这没有证明整个模型唯一瓶颈，因为Matrix、Online与其它Complex指令的工作量不同。

生产改为单physical FMA＋短scalar ADD并保持四slot。同一快速L1完整engine，Online128 INIT65,424→59,792、UPDATE66,047→60,351、FINAL655→648；双FMA＋短ADD可达50,064/50,579/607，但面积50,886LUT且该RAM tag候选hold变差，未作为面积优先生产选择。共享版46,610LUT、setup+0.455ns、hold−0.052ns，普通Mixed长流仍有2.8%～7.9%代价。独立FP16/两FMA测试能以1,024 requests/1,077cycles达到95.08%**L1请求拍占用**；共享版为1,024/1,180≈86.78%。不能用它们宣称whole-token DDR90%，更不能忽略实际FP16量化转换成本。

继续按24层/14heads、每128KV一片，仅把固定输入微基准代入现有调用序列：

$$
C_{PV}(L)=336[59792+(L/128-1)60351+648],\quad L\in128\mathbb{N}.
$$

128/1024/32768实际KV分别20,307,840/162,253,392/5,191,181,520cycles，即100MHz下0.2031/1.6225/51.9118s，**只是该score分布、该Online调用序列外推**，不是全token实测或任意输入严格下界。即便权重流与DDR匹配，该attention映射仍会阻碍长上下文目标。主要下一步应是分片内并行score math与PV递推的合法重组，并测数值等价，不能继续以多加裸FMA掩盖低issue。

编译调度按完整K归约已完成的输出tile、确定的输出scale与独立buffer槽生成事件链：`DMA(tile n+1) || Matrix(tile n) || Complex(retired tile n−1)`；仅后续tile消费者可提前准入，global token absmax/RMS/Softmax屏障仍保留。通用compiler已有consumer/earliest-use prefetch优先与有界DMA准入，Q25FUL2独立linker仍须显式接入同类事件图，当前没有完整模型的重叠率验收。最大32K容量与实际KV长度须分别记录；whole-token DDR byte、数学issue/available slots、Matrix/Complex overlap和UART完成时刻须来自同次可执行SoC测试，不能拿上述叶测试充当2token/s。

物理目标也必须区分窗口：单行90%DDR仅供给约13.5/32=42.3%的Matrix峰值工作量；“计算窗口PE95%”与“全token每周期所有PE95%”不是同一个要求。后者在固定外存供给、无额外独立工作时无法同时满足。优先填满可执行窗口、消除descriptor/准入/算子屏障之外的空窗，并确认unique bytes/token，避免通过重复DDR读取制造高占用。


对普通elementwise FMA，若A/B/C/Y都经同一个64-bit L1口，raw FP32每元素16B，对应理想0.5element/cycle，单physical FP32 FMA的1/cycle仍有两倍峰值余量；raw FP16每元素8B，理想1element/cycle，对应single mixed FMA的4FP16/cycle仍有四倍余量。这支持面积优先时减少重复算术，而不能保证握手、result joining或fixed转换没有气泡。共享FP16实测86.78% L1拍占用已显示剩余供给组织代价；fixed模式有额外转换算术，不得直接套用raw FMA字节roofline。


### 2026-10-08：Matrix计算窗口与完整任务的差距

四PE仍有32 W4A8 MAC/cycle。采用operand FIFO、四lane MQR1、MQR4 column捕获及寄存row pointer后，K4864/N16同一BFM完整MQR4为4333 ACCUM+119 REDUCE+233 FINAL=4685cycle；宽累加与最终一次RNE所有输出相同。38个group总PE窗口2470cycle，9728/9880有效物理slot=98.46%；Direct子任务总4028cycle，窗口之外1558cycle，即**计算窗口繁忙不等于整个任务繁忙**。每child106cycle中，A-cache填充32cycle、compute/drain等仍有依赖开销，panel等待0而scalar L1等待15；这定位了可继续隐藏的缓存填充/任务交接空窗，并非要增加裸乘法器。

此任务77824 MAC/4685cycle=16.61MAC/cycle；同一tile的W4+compact profile41,408B在90%×8B/cycle下至少5751.1cycle，表明当前四PE全任务速度有约22.8%局部余量。忽略工作量外的A/KV/状态/切换和真实burst效率，故仅是roofline匹配判断，不能推导整个模型达到目标。把PE减为两后虽峰值16仍高于13.53的字节供给率，但加上缓存/控制/scale后可能超过这个下界，必须实际测完整tile，不能用峰值比较宣称减PE无损。

普通Matrix→Complex行分块的CModel正向结果已由162→294 overlap/20,688→20,636cycle验证，128行则没有改善。DMA active占完整运行的大部分不是DDR beat利用率；CModel的MQR4/Online时间仍有粗粒度估算，不能把此模型计时当作最新RTL周期或2.7token/s证明。当前应并行考虑三条供给链：下一A/B group预取与当前compute；完整K、确定scale的输出tile发布与上一Complex consumer；score math/value intake/PV递推的合法有限在途流水。动态全row absmax、RMS、Softmax和最后RNE仍需显式屏障。

采用版Matrix/Vector120MHz OOC setup+0.146ns、50,838 LUT；hold仍负，整体Matrix+Complex预算97,448LUT超过70k。当前没有新的完整SoC DDR中文长对话速度/语义验收，whole-token DDR90%也未证明。下一阶段以真实unique bytes/token、read/write有效beat及turnaround、stage queue empty/full、physical launches、Matrix/Complex overlap和UART最后字符cycle为同一次测量口径；不能通过重复搬运“填满”DDR，也不能把最大KV容量32K等同实际KV长度32K。

### 2026-10-08：先消除结果往返和寿命别名，再决定是否削减 PE

4-PE W4A8峰值32MAC/cycle与M=1有效weights/profile的90%理想64-bit总线需求约13.44–13.53MAC/cycle相比有峰值余量，但当前完整MQR4 K4864任务仅16.61MAC/cycle；不能据峰值余量直接将PE减半。Prefill跨多行复用权重后计算密度升高，约M≥3时峰值计算已可能先于理想内存roofline受限。DDR模型还须计实际延迟/turnaround；低DDR利用率并不能单独证明只有计算瓶颈。

128/256行通用GEMM→SiLU证明另一个原因：完成块被写回DDR再加载，同时物理L1寿命过短。驻留转发、发布后立即消费、保留至下一Matrix的双块寿命，分别减少DDR有效载荷48.39%/49.14%，完整CModel周期29.14%/29.21%，且恢复131/393周期Matrix/Complex overlap；原64行路径不变。计算active不变，收益来自调度和流量消除，不是增加算力。全部输出逐位一致，远端89项测试通过，细节见《DMA访存专项优化记录》2026-10-08条目。

剩余瓶颈：静态小参数仍有reload、完整任务启动/输出控制开销、Complex Online依赖链、Q25FUL2独立有序LLM链接器。Matrix+Complex最新独立OOC合计97,448LUT，仍超70,000目标27,448；本轮编译器修改没有RTL面积收益，不将其宣称为面积达标。完整SoC DDR90%、compute-window PE95%、100MHz2token/s/三轮≥1.9及32K语义均须继续验收。

### 2026-10-08：减 PE 的必要条件及分块调度反例

当前 4 个 Matrix 物理 PE 的 W4A8 峰值32 MAC/cycle。K4864/N16 完整 MQR4 微基准为4685cycle、77824MAC，即16.61 MAC/cycle；已有采样 compute-window PE98.46%，说明不应只把窗口内忙碌当成整任务无空窗。compact profile+W4 41,408B，在假设64-bit每拍、90%利用率下搬运至少5751.1cycle（13.53 MAC/cycle）。四 PE 有局部余量，但总体工作量还包括 A/KV/state/方向切换，不能证明完整模型仅受 DDR 限制。

以理想计算2432cycle与完整任务4685之差2253cycle作不可隐藏开销，若 PE 从4减到2而这些开销保持，预测任务为4864+2253=7117cycle，即10.94 MAC/cycle，会低于上述 DDR 供给率。这只是受明确假设约束的估算，不是2PE RTL实测。要让2PE覆盖5751.1cycle预算，非计算开销必须降到约887cycle：约需隐藏或消除当前估计开销的60.6%。应先消除 A-cache填充、group启动、归约交接空窗，或证明它们能跨独立任务流水；当前不采用盲目砍半。多行 prefill 权重复用使MAC/B随行数增加，M≥3时四PE也可能转为计算瓶颈，不能套用M=1结论。

同样，分块更小不等于重叠更好。16行 staging publication 配对数值通过，却让128/256行 Matrix/Complex overlap从131/393降至67/201，任务15/29增至35/69；加参数驻留后128行甚至无重叠，候选不作默认。相反，保持原块大小、跨任务保留8B静态参数表，可让 overlap增至162/486并去掉1/3次reload，但总任务cycle仍96320/191996。说明调度依赖与实际搬运开销必须联合评估，而不能优化单一overlap计数。

Complex仍受Online score math/PV递推依赖链限制；raw FP32/FP16 FMA的共享64-bit L1口供给上界分别0.5/1 element/cycle，当前单物理FMA的1FP32/4FP16峰值已覆盖原始流量，但格式转换及归约不能套用普通elementwise roofline。新四slot地址指针布局净减503 LUT，周期不变。最新独立OOC Matrix50,838+Complex46,107合计96,945LUT，仍超70,000；setup正不等于hold/place/route闭合。

必须用同次真实SoC运行的有效byte/token、unique/re-read字节、AXI完成beat、读写turnaround、队列empty/full、physical arithmetic launches、跨engine重叠及UART最后字符cycle确认整机瓶颈。当前局部数据支持“先优化供给/发布/数学依赖链，再判断PE数量”，不能宣称whole-token DDR90%或100MHz2token/s已达成。全token所有PE95%与运算窗口PE95%须区别：M=1的13.53 MAC/cycle供给只能维持32MAC峰值的约42.3%，若无其它可执行工作，要求全token每拍所有PE都忙在数学上不成立。


### 2026-10-08：完整行归约流水及 DMA 并发边界

本轮以“完整K且完整feature的行块”为Matrix→Complex发布单元，新增RMSNorm、LayerNorm和无mask Softmax驻留转发；不是拆开同一行的统计。采用原行块大小，已完成块由Complex消费，下一块Matrix使用独立L1寿命区间；软件事件保持数据与gamma/beta加载的RAW/WAR/WAW。六组128/256行配对CModel全部逐位相同，总周期约−29%、DDR有效载荷约−48%，Matrix/Complex重叠0→411～1257cycle。数据、正确性修复与限制详《DMA访存专项优化记录》同日“完整行归约”条目。当前完整行能力≤256，不能将此局部通用收益当作896-wide LLM Norm、Online Attention或Q25FUL2完整图已经改善。

审计读写并发必须区分层级：

- `rtl/memory/npu_axi_mif_master.sv:164–198`：ordered read ring之外有一个独立write context，可在读窗口接受一个合法单拍写请求；这证明MIF具备局部AXI读写在途重叠，不代表任意写burst或两条DMA搬运可同时执行。
- `rtl/engines/dma/control/npu_dma_controller.sv:389`：`task_ready_o = state_q == ST_IDLE`；单task控制器在任务完成前不接受下一DMA任务。
- `rtl/control/scheduler/npu_task_scheduler.sv`：只有一份`dma_active_q`，每次DMA dispatch设置、对应done后清除。因此两条独立DDR→L1/L1→DDR DMA指令仍共享一个任务槽；L1本地变换也占用此DMA引擎。AXI端并行能力不能修复上游任务准入串行。

因此“DDR未满”不能简单归因于乘法器太少。当前还存在DMA任务单槽、Matrix group启动/缓存填充、Complex score数学链路以及全行scale/归约屏障。重构优先顺序为：消除中间DDR往返与重复参数装载；完成块发布并保留buffer至consumer退休；将下一panel供给与当前算术解耦；再验证是否需要分离DMA读/写执行上下文。若改为双上下文，必须同步任务完成tag/错误drain、MIF响应路由、L1仲裁和compiler事件，不可只删除`dma_active`互斥。

保留四PE的决定仍基于完整任务而非峰值：32MAC/cycle下MQR4实测16.61MAC/cycle，当前单行compact W4/profile的理想90%总线仅供给13.53MAC/cycle；若降为两PE且不隐藏原交接开销，估算仅10.94MAC/cycle，反而可能计算受限。Prefill跨行权重复用又提高MAC/B，约M≥3应重新测量。此次没有减PE，也未以局部CModel缩短周期声称whole-token DDR90%、SoC100MHz2token/s或面积收敛；Matrix+Complex最新独立OOC仍合计96,945LUT，setup正而hold未闭合。


### 2026-10-08：收窄低占空比输出路径，保留算术供给能力

本轮采用四PE不变、MQR1两lane、miss响应ready简化及Vector非法乘法拒绝。通用Matrix/Vector OOC为49,735LUT/120MHz setup+0.080ns，Complex46,107LUT，预算合计95,842，70k目标仍差25,842；hold未闭合。固定行结果mux及仅两lane候选虽省面积却setup负，不采用。

决定收窄的是MQR1 group尾部输出，而非每拍32MAC的Matrix算术。K4864 MQR1增加152cycle（4cycle/group，+4.11%）；MQR4完整任务仍4685cycle、77,824MAC＝16.61MAC/cycle，PE运算窗口仍98.46%。对同一41,408B compact W4/profile，90%×8B/cycle供给下界仍5751.1cycle、13.53MAC/cycle。该局部比较支持先压缩低占空比/控制逻辑，不能证明完整token仅受DDR限制，更不能把MQR1额外周期假定全部可被DMA遮蔽。

两PE方案若保留2253cycle非计算开销仍估计7117cycle（10.94MAC/cycle），不能匹配上述理想供给。多行prefill权重复用又提高MAC/B，因此当前保留四PE。下一步仍应减少group启动/归约/发布空窗，使完整K及输出scale完成的块在L1交给Complex，并对其退休事件保留buffer；不能在全行归约未结束时让消费者读部分数据。

DMA单任务准入与Complex Online逐score数学依赖链仍未消除；Q25FUL2独立有序链接器也未自动继承通用编译器的全部分块调度。本轮没有新的完整SoC DDR语义或token/s结果。DDR90%与运算窗口PE95%必须以同次完整运行的unique bytes/token、有效AXI beat、turnaround、队列empty/full、Matrix/Complex overlap和UART最后字符cycle验收。Matrix运算窗口98.46%不能替代whole-token供给率；本轮Vector拒绝修复仅防止非法请求卡住，不是LLM语义精度修复。
### 7.241  Matrix/Complex 连续流利用率审查（2026-10-10）

本轮将“每拍输出”和“计算单元利用率”分成计算核与完整访存任务两层测量。Matrix Direct Array 的现有联测中，M=1、N=16、K=511 的PE窗口为257拍，利用率99.6%；尾块为258拍、99.2%。全SoC历史统计的Matrix PE slot利用率约98.8%，但这不是整段token的忙碌率，不能用窗口统计推断DDR或全token已达到90%带宽利用率。

Complex mixed-FMA stream bench 增加了内部 eligible、issue、结果退休和外部结果间隔计数。恢复生产RTL后，FP32/FP16/fixed转换无回压流中，FMA有效输入周期全部被接受，结果数与输入数相等；FP32为1024/1024，FP16为512/512，fixed转换为2048/2048。FP32/FP16的外部结果最大间隔分别为20/18拍。强制回压下输入、内部结果仍一一对应，任务延长来自请求/响应与下游背压；因此“FMA核心在有效输入时满速”成立，“完整L1→输出路径每拍有结果”不成立。现有L1端口供数节拍与多算子读写竞争仍会形成空窗。

曾试验固定读优先、删除读写轮转状态：连续FP32/FP16任务分别快3.35%/3.36%，但Complex OOC面积从40,694 LUT增至40,777 LUT（+83），FF增7，setup WNS只从+2.147ns变为+2.157ns；不符合当前先压面积的约束，已撤回，不合入生产RTL。该反例说明微基准周期下降不等于面积/全token收益。证据与同源综合报告位于 `.work/complex_read_priority_20261010/`；当前连续流计数回归入口为 `make -C rtl/engines complex-shared-fma-stream`。

据此本轮不削减Matrix PE：计算窗口已接近满载，删PE会延长这些窗口；也不通过增加Complex lane掩盖供数间隙。下一步应在同一完整任务中联合采集unique DDR bytes、AXI有效beat/turnaround、L1请求队列空满、Matrix/Complex overlap、FMA有效输入和UART最后字符cycle，才能确定能否无损削减硬件。当前测量不能证明完整任务DDR利用率90%、全程每拍输出或SoC达到目标token/s。

### 7.242  四路 FP16 直通的端到端供数验证（2026-10-10）

为验证“FP16一次处理四个lane”是否能提高真实 Complex 输出节拍，临时旁路两相位 `npu_mixed_fma_word_pipeline`，让共享核接收完整64-bit请求。连续混合FMA流中，256个FP16 word的局部测试由1,219降至1,180拍；fixed转换由3,684降至3,437拍。对应核心输入/退休都一一匹配，核心在valid输入时能连续发射。

将同一候选放入完整 `npu_complex_engine` 后，FP16 4×256元素任务仍为1,190拍，与两相位生产路径完全相同；强回压从1,402降到1,398拍，变化约0.3%。因此额外FP16算术lane没有提高完整任务吞吐，L1请求/结果服务节拍才是该用例的限制。固定转换局部流的改善也没有传递到端到端任务。

矩阵侧的M=1、N=16、K=511联测计算窗口利用率为99.6%，尾块为99.2%；这说明PE供数窗口本身已充分利用，但不能据此推断全任务DDR利用率或所有周期无泡。现有证据不支持为了追求全路径逐拍输出而保留更大FP16核，也不支持削减Matrix PE。候选为判负实验，RTL已撤回；OOC面积与时序对照见《NPU面积优化日志》2026-10-10条目。

### 7.243  Matrix/Complex 输出节拍与可削减计算资源复核（2026-10-10）

本轮在远端重新运行 `matrix-direct-array-verilator` 和 `complex-shared-fma-stream`，两项均通过。Matrix Direct 的长 K/W4A8 测试仍报告 PE 计算窗口约 98.46%，M=1、N=16、K=511 窗口 99.6%，尾块 99.2%；Matrix requant 是固定级数的流水线，接收向量时可维持每拍一组输入/输出，不是当前可见的窗口瓶颈。Complex 共享 FMA 结果为：FP32、FP16、fixed 三类算术窗口分别 `1024/1024/1024`、`512/512/512`、`2048/2048/2048`（issue/eligible/result），活跃窗口均为 II=1；完整 L1 流任务最大结果间隔仍为 20、18、27 拍，强回压下为 19、21、24 拍。

因此“核心有有效输入时每拍出数、利用率至少95%”已由当前算术流水达到；“完整任务每拍都有结果”尚未达到，二者不能混为同一个指标。Complex 顶层只有一条 L1 请求通道，mixed stream 在该通道上仲裁读写；虽然 L1BUF bank 原语支持每 bank 1R+1W，单个 Complex 客户端仍只能每拍发一笔事务。FP16 一拍数据包含四个 half，但现行共享 FMA 将其拆成两个两元素运算；历史四 lane 旁路的完整任务只快约 1.8%（无回压）/0.3%（回压），却增加约 1,180 LUT 和 1,619 FF，故不能以该旁路作为默认实现。

当前决定：保留四个 Matrix PE 和面积较小的共享 FP16/FP32 FMA 实现，不为任务级气泡盲目加算术单元，也不据此削减已经达到95%窗口利用率的 PE。下一项值得实施的结构优化是给 Complex 建立独立的读、写请求/响应通道，使 L1BUF 的 1R+1W 能力真正同时服务同一个计算流；需要同时扩展 L1 客户端路由、响应归属与同 bank/同 row hazard 验证。该改动完成前，不能宣称完整路径逐拍输出、DDR 带宽利用率90%或端到端PE利用率95%。

### 7.244  独立 L1 读写通道合入后的复核（2026-10-10）

上述“下一项值得实施”的状态已由提交 `4ebb603 rtl(complex): pipeline full-duplex mixed-FMA stream` 改变：Complex Mixed-FMA 现在有独立读、写 request FIFO、response tag FIFO 和 L1 握手接口，矩阵/SoC 顶层路由允许同拍读取与写回。旧段落仍准确描述该提交之前的单端口限制，不应继续当作当前实现状态。

本机 Verilator 对当前提交运行 `complex-shared-fma-stream` 与完整 `complex-throughput`，正常及强回压均通过。Mixed 流统计为 FP32 `eligible/issue/result=1024/1024/1024`、FP16 `256/256/256`、fixed `1024/1024/1024`；读写同拍握手计数分别为正常 `1260` 和回压 `1134`。同一运行中的外部结果最大间隔为 18、13、24 拍；这包含请求发起、L1 响应、结果排队和合并，不表示 FMA 核有气泡。强回压情况下读写请求、FMA 结果和完成 drain 检查通过。

Matrix Direct Array 的 Verilator 全回归通过；K=4864 W4A8 grouped requant 计算窗为 2,470 拍、PE 活跃槽 `9,728/9,880=98.46%`，M=1、N=16、K=1024 用例为 `65,536/65,540`。Matrix requant 的 `valid` 固定级数流水在每拍有效输入时可保持 II=1；独立的 400-vector symmetric-A8 MQR1 对照也逐项通过。尝试把溢出检测从 64-bit sign-mismatch prefix 改成检查 arithmetic-shift quotient 的高位符号扩展，候选同样通过逐项功能回归，但 2-lane、W4A8 参数匹配的远端 Vivado OOC 从 791 增至 869 LUT（+78），WNS 均 +4.858 ns，因此已撤回，不作为生产面积优化。

当前证据支持“Matrix/Complex 算术计算窗能持续 II=1，Matrix PE 窗口超过95%”；不支持“整个任务每拍退休一个结果”。此前独立 SoC 快照中的 DDR 约47.8%、Matrix/Complex 同时 active 约1.19%，且MIF请求空闲接近49%，说明当时更像是有序任务供给/调度间隙，不是已饱和 DDR 下PE闲置。仍没有用同一份完整 DDR-timed SoC 对话测出 90% DDR 带宽、全程 95% PE 或目标 token/s；因此本轮不减少 Matrix PE，也不声称端到端性能已达标。
