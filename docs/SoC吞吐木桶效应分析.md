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
- `rtl/engines/dma/npu_dma_controller.sv:389`：`task_ready_o = state_q == ST_IDLE`；单task控制器在任务完成前不接受下一DMA任务。
- `rtl/control/scheduler/npu_task_scheduler.sv`：只有一份`dma_active_q`，每次DMA dispatch设置、对应done后清除。因此两条独立DDR→L1/L1→DDR DMA指令仍共享一个任务槽；L1本地变换也占用此DMA引擎。AXI端并行能力不能修复上游任务准入串行。

因此“DDR未满”不能简单归因于乘法器太少。当前还存在DMA任务单槽、Matrix group启动/缓存填充、Complex score数学链路以及全行scale/归约屏障。重构优先顺序为：消除中间DDR往返与重复参数装载；完成块发布并保留buffer至consumer退休；将下一panel供给与当前算术解耦；再验证是否需要分离DMA读/写执行上下文。若改为双上下文，必须同步任务完成tag/错误drain、MIF响应路由、L1仲裁和compiler事件，不可只删除`dma_active`互斥。

保留四PE的决定仍基于完整任务而非峰值：32MAC/cycle下MQR4实测16.61MAC/cycle，当前单行compact W4/profile的理想90%总线仅供给13.53MAC/cycle；若降为两PE且不隐藏原交接开销，估算仅10.94MAC/cycle，反而可能计算受限。Prefill跨行权重复用又提高MAC/B，约M≥3应重新测量。此次没有减PE，也未以局部CModel缩短周期声称whole-token DDR90%、SoC100MHz2token/s或面积收敛；Matrix+Complex最新独立OOC仍合计96,945LUT，setup正而hold未闭合。


### 2026-10-08：收窄低占空比输出路径，保留算术供给能力

本轮采用四PE不变、MQR1两lane、miss响应ready简化及Vector非法乘法拒绝。通用Matrix/Vector OOC为49,735LUT/120MHz setup+0.080ns，Complex46,107LUT，预算合计95,842，70k目标仍差25,842；hold未闭合。固定行结果mux及仅两lane候选虽省面积却setup负，不采用。

决定收窄的是MQR1 group尾部输出，而非每拍32MAC的Matrix算术。K4864 MQR1增加152cycle（4cycle/group，+4.11%）；MQR4完整任务仍4685cycle、77,824MAC＝16.61MAC/cycle，PE运算窗口仍98.46%。对同一41,408B compact W4/profile，90%×8B/cycle供给下界仍5751.1cycle、13.53MAC/cycle。该局部比较支持先压缩低占空比/控制逻辑，不能证明完整token仅受DDR限制，更不能把MQR1额外周期假定全部可被DMA遮蔽。

两PE方案若保留2253cycle非计算开销仍估计7117cycle（10.94MAC/cycle），不能匹配上述理想供给。多行prefill权重复用又提高MAC/B，因此当前保留四PE。下一步仍应减少group启动/归约/发布空窗，使完整K及输出scale完成的块在L1交给Complex，并对其退休事件保留buffer；不能在全行归约未结束时让消费者读部分数据。

DMA单任务准入与Complex Online逐score数学依赖链仍未消除；Q25FUL2独立有序链接器也未自动继承通用编译器的全部分块调度。本轮没有新的完整SoC DDR语义或token/s结果。DDR90%与运算窗口PE95%必须以同次完整运行的unique bytes/token、有效AXI beat、turnaround、队列empty/full、Matrix/Complex overlap和UART最后字符cycle验收。Matrix运算窗口98.46%不能替代whole-token供给率；本轮Vector拒绝修复仅防止非法请求卡住，不是LLM语义精度修复。
