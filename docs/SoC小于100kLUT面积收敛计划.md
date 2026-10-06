# SoC 小于 100k LUT 面积收敛计划

## 目标与基线

面积收敛的硬目标调整为完整 RV64 SoC post-synthesis **低于 100,000 LUT**；这是达到 FPGA 时序的必要条件，不等价于时序通过。最终仍须在同一 `xc7a200tfbg484-3` 配置下完成至少 100 MHz 的 setup/hold 与布局布线核验，并满足既有 BRAM/LUTRAM 门槛。

最新可复核 SoC `AreaOptimized_high` post-synthesis 快照为 **125,871 LUT**：Matrix/Vector 40,775、Complex 20,354、L1BUF 17,244，Matrix+Complex 合计 61,129 LUT。配置为 512 KiB L1、I-cache 2,048 项、D-cache 4,096 项、XC7A200T、100 MHz 约束。距 100,000 LUT 尚需净减 **25,871 LUT**。该快照有 2,206 LUT distributed RAM，超过 2,000 门槛；post-synth WNS 为 −10.247 ns，未通过时序且未进入布局布线，尚不满足部署条件。历史 512 KiB `AreaOptimized_high` profile 为 134,416 LUT；另一个 tiny-cache/default profile 为 147,417 LUT；不同缓存、RTL 与综合指令的结果不混为一组。

数据来自 [资源面积分析与压缩](资源面积分析与压缩.md) 的 2026-10-06 512 KiB/256 KiB SoC post-synth 记录。不同 cache 深度、Complex profile 或 L1 容量的报告不能拼成同一预算；每轮 A/B 必须冻结参数并保存 RTL SHA-256、Vivado 参数、层级 LUT/FF、RAMB/LUTRAM、DSP 和 timing 报告。

## 收敛原则

简化 RTL 表达应落到网表变化上：减少重复比较、宽位地址算术、冗余状态/暂存、重复乘法/移位网络，以及无法映射到 BRAM 的大数组。优先采用固定宽度向量、显式字段赋值、静态 `generate` 特化和共享窄算术通路；不以缩短源代码、OOC 局部 LUT 下降或综合属性代替同配置全 SoC 结果。

禁止把大数组改成 LUTRAM。对每项面积候选执行数值/RTL 回归，并检查 100 MHz timing；若改动涉及计算并行度、缓冲深度或预取节奏，还须运行同一个 SoC 对话包，比较完整 token cycles、PE 活跃周期、DDR 字节和正确输出。

## 热点和优先级

先以正在进行的全 SoC `AreaOptimized_high` 与 `Default` 综合报告建立同源基准，随后从层级最大的可裁剪逻辑依次做 OOC A/B：

1. Descriptor loader 与 scheduler：检查实际包的 descriptor/opcode 使用分布、事件池上界、表项与地址比较逻辑；仅在编译器能静态拒绝超范围程序、RTL 非法请求明确报错时，才采用更窄的容量/索引。
2. DMA 与 AXI 控制：窄化有界 burst/offset 计数器，复用互斥地址和长度计算；保留读写全双工及当前读写握手吞吐。
3. Matrix：优先检查 MQR1/MQR4 的宽乘法、舍入/饱和和控制译码是否重复；PE 数量和 issue 带宽只有完整 workload 证明性能不退化时才调整。
4. Complex：以 Qwen 实际 opcode profile 做静态 `generate` 裁剪，并检查可共享的迭代器、标签 FIFO 和算术流水；不得删除 RMSNorm、RoPE、Softmax/PV、量化和模型包实际使用的功能。
5. SoC cache/互连：只做 cache 深度和读写端口结构的同配置性能 A/B；已有 512 KiB→256 KiB 结果表明容量缩小本身没有 LUT 收益。

DMA stream-prefetch 地址偏移由 48-bit 乘加改为有界 10-bit beat 选择加单次地址加法，已完成 OOC：1,526→1,516 LUT、WNS +2.473→+2.851 ns，engine-test 通过。该 10 LUT 局部收益说明底层化写法有效，但与 34,417 LUT 缺口相比很小，不能单独推动全 SoC 收敛。

## 面积门禁

每个候选只有满足以下证据才进入正式 RTL：同配置 OOC 面积方向为正；功能回归通过；全 SoC post-synth LUT 下降且 LUTRAM 不超门槛；100 MHz setup/hold 达标或至少没有引入新的关键路径恶化；若可能影响运行时调度，则完整 Qwen 对话周期和语义无回退。所有正向正式面积修改同步记录到 `docs/NPU面积优化日志.md` 并单独提交。

100k 是系统级收敛目标，不能用“Matrix+Complex 合计达 80k”替代。以当前基线计，至少还需跨计算阵列、片上存储外围、descriptor/scheduler/DMA 以及 SoC cache/互连同时节省面积；若同功能合同下的底层写法优化无法提供足够收益，就必须用实验数据明确提出功能档位或并行度的取舍，而不能宣称仅靠风格改写可达标。

## 本轮补充实验（2026-10-06）

在另一份 512 KiB `AreaOptimized_high` 层级报告中，SoC 合计为 **129,248 LUT**，Matrix/Vector 为
44,165、Complex 为 20,392、L1BUF 为 17,196、SoC shell 为 23,782 LUT。该快照与上文 134,416 LUT
基线使用不同 profile，不能视作同条件优化结果；它用于拆分当前主要面积层级。Matrix/Vector 内部
Direct Array Engine 为 29,475 LUT（Controller 12,055、Datapath 17,400），MQR4 Controller 为
13,682 LUT。故后续面积目标应首先落到 Direct datapath/controller、MQR4 和 SoC interconnect/cache，
不能期待简化少量通用逻辑就填平约 29k 的整机缺口。

L1 bank 的 64-bit byte-enable 单 RAM 推断候选与当前 8 个 byte RAM 切片在 XC7A200T、8192 rows
下都映射到 **16 RAMB36、0 RAMB18、0 LUTRAM**；bank-only OOC Slice LUT 为 8 与 0，单看差值很小。
在实际 512 KiB L1、每 bank 4096 rows 的整块 L1BUF OOC 中，该写法将 LUT 从 17,545 降至 17,407
（−138），WNS 改善 0.569 ns，已进入 RTL。`l1-bank-test`、`memory-test` 和 SoC lint 均通过；
完整 SoC 面积尚待同配置复综合。实验与 OOC 报告位于
`.work/area_priority_20261006/l1_priority_shared/`。

将 MQR4 的 scale/requant lanes 从当前 2 路再减到 1 路，已有定向功能测试通过；但每批控制器 OOC
额外减少约 **2,347 LUT** 的同时，MQR4 v3/v4 周期增加约 **31.6%/32.3%**。在没有完整 SoC token
周期证明之前，这个候选不合入默认配置。对应临时实验位于 `.work/area_priority_20261006/` 的
MQR4 one-lane 实验目录。

当前可复核的整机基线为 512 KiB L1、100 MHz、两路 MQR4 scale/requant 的 **125,871 LUT**；
距 100,000 仍差 **25,871 LUT**，setup WNS 为 −10.247 ns，且 LUTRAM 为 2,206、超过 2,000 门槛。
远端 1 MiB SoC 综合 PID 2869037 当前仍在运行，日志位于
`.work/area_priority_20261006/soc_current_after_dma_narrow_j1/vivado.log`；最近状态仍在 MQR4
final-RNE FSM 阶段，尚未产出层级资源报告。本轮 L1 OOC 改写的 138 LUT 收益不能抵消整机缺口；
先等待该整机报告，再决定是否复跑包含最新 L1 RTL 的同配置综合，并推进 Matrix/Complex 与 SoC
shell 的大块裁剪或并行度取舍。

W4A8 专用 PE 候选完成严格远端 OOC A/B：同一输入源树中，仅 PE 文件分别使用提交基线与候选，
其余 RTL、Vivado 版本和 XC7A200T 目标保持一致。100 MHz 下候选从 44,832 LUT 降到 44,417 LUT，
同时减少 300 FF 和 8 BRAM tile；WNS/WHS 与基线分别同为 +1.166/+0.013 ns，setup/hold 失败端点
均为 0。此 415 LUT 收益只属于 Matrix/Vector OOC，不能直接从 SoC 快照扣减，也不足以证明整机
100k 收敛。候选在 120 MHz 单独综合为 WNS −0.501 ns，最差路径位于 MQR4 `red_overflow_q`，
所以 120 MHz 仍未通过。本轮详细记录见 `NPU面积优化日志.md` 7.84 节及远端目录
`.work/area_priority_20261006/pe_compact_candidate_100m/`。

随后将 W4A8 两个 subtotal 在累加前折叠为一个 25-bit contribution，PE context 从 64-bit 再压到
40-bit。100 MHz Matrix/Vector OOC 为 42,745 LUT、33,469 FF、17.5 BRAM tile、68 DSP；相对先前
64-bit context 版本再减 1,672 LUT、459 FF、16 BRAM tile，WNS/WHS 为 +1.315/+0.022 ns，K=4864
周期与 PE 利用率不变。该结果仍是 OOC；系统面积目标只认完整 SoC 同配置复综合。下一步验证完整
INT32 seed 与全 K 界限允许时，是否能把状态进一步压至 33-bit。详见 `NPU面积优化日志.md` 7.85 节。

33-bit 的进一步 OOC 尝试已判负：它相对 40-bit 增加 619 LUT、BRAM 数不变，且 WNS 从 +1.315 ns
降为 +0.816 ns，故 RTL 已恢复为 40-bit。下一轮重点转向 MQR4/SoC shell 等层级，而不是继续压缩
PE context 的数学最小宽度。

已启动包含 40-bit PE 的新一轮完整 SoC 综合：XC7A200T、100 MHz、`AreaOptimized_high`、1 MiB L1、
I-cache 2048 项、D-cache 4096 项、descriptor cache 512 项、Vivado 16 threads。远端 PID **3003424**，
工作目录/日志为 `.work/area_priority_20261006/soc_after_pe40_16t/`；最近日志仍在 Matrix MQR4 FSM
综合，post-synth LUT/层级/timing 报告尚未生成。原 PID 2869037 的单线程综合仍保留运行，不作为
本版 SoC 结果。
