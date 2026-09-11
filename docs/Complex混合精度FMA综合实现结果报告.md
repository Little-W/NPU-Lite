# Complex 混合精度 FMA 综合实现结果报告

## 文档信息

| 项目 | 内容 |
|---|---|
| 顶层模块 | `npu_complex_engine` |
| 工作分支 | `agent/complex-mixed-fma-20260911` |
| 工具 | Vivado 2024.2，Build 5239630 |
| 运行主机 | 远端 `servera437`，Ubuntu 24.04.4 LTS |
| 目标器件 | `xc7a200tfbg484-3`，speed grade -3 |
| 设计状态 | Out-of-Context 综合及完整布局布线 |
| 执行日期 | 2026-09-11 |

## 摘要

当前 RTL 使用均衡综合策略时，130 MHz setup WNS 为 `+0.078 ns`，满足用户提出的
“综合 WNS 转正后才进入实现”要求。实现仅从该正 WNS 综合检查点启动；布局布线及
后续物理优化完成后，setup WNS 为 `+0.117 ns`、TNS 为 `0.000 ns`，hold WHS 为
`+0.010 ns`、THS 为 `0.000 ns`，130 MHz setup 和 hold 均通过。

均衡实现使用 33,588 个 LUT。面积优先综合的最终结果为 29,976 个 LUT，首次低于
30,000 LUT 目标，其 setup WNS 为 `-1.546 ns`。因此面积目标和 130 MHz 时序分别
得到有效结果，但目前没有同一个检查点同时满足两项要求；该限制在后文单列。

## 约束与运行方法

| 约束项 | 数值 |
|---|---:|
| 时钟周期 | 7.692 ns |
| 名义频率 | 130.005 MHz |
| 时钟不确定度 | 0.200 ns |
| 输入延迟 | 1.000 ns |
| 输出延迟 | 1.000 ns |
| 综合线程上限 | 16 |
| 实现线程上限 | 16 |

综合和实现均在远端运行，本机未启动 Vivado。实现依次执行 `place_design -directive
Explore`、`phys_opt_design -directive AggressiveExplore`、`route_design -directive
AggressiveExplore` 和布线后 `phys_opt_design -directive AggressiveExplore`。

## 综合时序门禁

均衡综合检查点的数据如下：

| 指标 | 结果 |
|---|---:|
| setup WNS | +0.078 ns |
| setup TNS | 0.000 ns |
| setup 失败端点 | 0 |
| hold WHS | -0.041 ns |
| hold THS | -1.650 ns |
| hold 失败端点 | 112 |

综合后的最差 setup 路径从 `desc_route_q_reg[636]/C` 到
`u_controller/slice_total_count_q_reg[0]/CE`，共有 13 级逻辑，数据路径延迟
7.196 ns。该检查点的 setup WNS 已转正，因此才开始实现。综合阶段的 hold 数值
属于未布局估计；实现完成后 hold WHS 转为 `+0.010 ns`，没有 hold 失败端点。

## 资源结果

### 当前均衡策略

| 阶段 | Total LUT | Logic LUT | LUTRAM | FF | RAMB36 | RAMB18 | DSP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 综合 | 33,799 | 33,499 | 300 | 25,864 | 0 | 0 | 26 |
| 实现 | 33,588 | 33,288 | 300 | 26,047 | 0 | 0 | 26 |

实现阶段通过跨层 LUT 合并等优化，相比综合检查点减少 211 个 LUT。当前均衡结果
时序通过，但没有达到 30,000 LUT 以下的面积目标。

### 当前面积优先策略

| 阶段 | Total LUT | Logic LUT | LUTRAM | FF | RAMB36 | RAMB18 | DSP | setup WNS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 综合 | 29,976 | 29,788 | 188 | 25,652 | 2 | 1 | 29 | -1.546 ns |

面积优先结果用于检查 RTL 共享结构的面积下限，已经比 30,000 LUT 目标少 24 个
LUT。该检查点还有 551 个 setup 失败端点，TNS 为 `-194.480 ns`，因此它不替代
均衡策略的正 WNS 门禁检查点，也不能单独证明 130 MHz 时序通过。按照用户要求，
没有从这个负 WNS 检查点进入实现。

## 面积优化过程

下表给出主要迭代，数值来自对应阶段的 OOC 综合报告。不同策略会改变逻辑合并和
DSP 选择，因此相邻行用于观察趋势，不表示单个 RTL 修改的严格独立增量。

| 阶段 | Total LUT | setup WNS | 说明 |
|---|---:|---:|---|
| 初始完整 mixed FMA | 40,264 | 未作为最终门禁 | 两个 mixed FMA 与完整转换通路 |
| 共享逐 lane F2I | 38,925 | 未作为最终门禁 | 删除并行重复转换结构 |
| 位宽及标签收缩后的默认策略 | 34,774 | 未作为最终门禁 | 缩小指数、有效数和标签寄存 |
| 较早的面积优先试验 | 30,747 | -1.022 ns | 面积接近目标，时序未通过 |
| 当前均衡综合 | 33,799 | +0.078 ns | 当前 RTL 的正式综合门禁 |
| 均衡检查点追加 `ExploreArea` | 31,675 | -0.456 ns | 面积下降，但 setup WNS 转负 |
| 均衡检查点追加 `ExploreSequentialArea` | 33,799 | +0.078 ns | setup 保持，面积没有改善 |
| 当前均衡实现 | 33,588 | +0.117 ns | 完整布局布线及物理优化 |
| 当前面积优先综合 | 29,976 | -1.546 ns | 当前 RTL 的面积检查，未进入实现 |

当前 RTL 的主要面积措施包括四个 12×12 乘法 tile 在 FP32/FP16 间复用、单路
sticky 对齐移位器、FP16 lane 0 复用 FP32 宽移位网络、四级逐 lane F2I 流水、
33-bit F2I 左移、公共饱和结构、23-bit 标签、描述符公共检查，以及删除重复完成
计数和对应宽乘法。全部修改均由 RTL 结构和流水拆分实现，没有添加综合属性。

## 实现时序结果

| 指标 | 结果 |
|---|---:|
| setup WNS | +0.117 ns |
| setup TNS | 0.000 ns |
| setup 失败端点 | 0 / 57,507 |
| hold WHS | +0.010 ns |
| hold THS | 0.000 ns |
| hold 失败端点 | 0 / 57,507 |
| pulse-width WPWS | +2.796 ns |
| pulse-width 失败端点 | 0 / 26,618 |

最差实现 setup 路径从 `opcode_route_q_reg[3]/C` 到
`u_slow_math_request_fifo/g_two_entries.tail_q_reg[44]/D`，数据路径延迟 7.271 ns，
包含 11 级逻辑。按照用户意见，没有在 `opcode_route_q` 和任务发射之间增加额外
寄存周期；当前路径在完整布局布线后仍保持正裕量。

## 方法检查与 OOC 注意事项

实现日志没有 Error 或 Critical Warning。方法检查报告包含以下 Warning：

| 规则 | 数量 | 说明 |
|---|---:|---|
| DPIR-1 | 164 | 异步复位寄存器限制部分 DSP 内部寄存合并 |
| SYNTH-9 | 5 | 小乘法器提示 |
| SYNTH-10 | 4 | 宽乘法器提示 |
| XDCH-2 | 2,378 | OOC 端口最小和最大 I/O delay 相同 |

此外，OOC 运行提示顶层 `clk_i` 未设置 `HD.CLK_SRC`。这不会改变本报告中的模块级
数据，但整芯片集成时应由顶层时钟缓冲位置设置 `HD.CLK_SRC`，并在最终器件约束中
设置端口 LOC 或 `HD.PARTPIN_LOCS` 后重新检查时钟偏差和接口时序。

## 结果文件

提取到本地的文本报告位于：

```text
.work/remote_results_20260911/final5_balanced/
.work/remote_results_20260911/final5_balanced_impl/
.work/remote_results_20260911/final5_area/
```

大型 DCP 和构建目录只保留在远端 `/tmp/yusen_codex_mixed_fma_20260911/.work/`，
没有回传，以减少网络流量。

## 结论

当前 RTL 已通过 130 MHz 的综合 setup WNS 门禁，并在完整布局布线后同时通过
setup 与 hold。正式时序通过结果为 setup WNS `+0.117 ns`、hold WHS
`+0.010 ns`。面积优先综合结果为 29,976 LUT，达到 30,000 LUT 以下目标，但其
setup WNS 为 `-1.546 ns`，未进入实现。因而当前结果证明了设计可分别达到面积目标
和 130 MHz 时序目标，尚未证明单一检查点可同时达到二者；不能把两组数字合并为
同一实现结论。
