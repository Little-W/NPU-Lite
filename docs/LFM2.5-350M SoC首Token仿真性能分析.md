# LFM2.5-350M SoC 首 Token 仿真性能分析

## 1. 结论和适用范围

2026-09-09 完成了一次 LFM2.5-350M `QLT1` ordered 静态 decode 程序的 RTL SoC 全程仿真。token
program 的 **91,710 条命令均已提交并退休**，19 个编译器 stage 全部结束，DDR 未映射读写均为零，
UART 出现 `SOC_LFM2_STATIC_DECODE_PASS tokens=1` 和
`VERILATOR_SOC_LFM2_STATIC_FULL_PASS`。

这是一项完整静态程序的执行和调度证据，但不是正常对话首 token 的验证。该镜像固定为：

- 输入 token ID 为 **0**；
- `position=16`、`valid_tokens=17`；
- KV backing store 为全零；
- 只生成一个 token，不包含真实提示词编码、历史 KV 数值、连续 decode 或 EOS 处理。

旧版裸机镜像没有输出数值化 Argmax token ID。因此这次 PASS 独立证明了命令、DMA、任务退休、
DDR 映射和 UART 完成路径；它不能单独证明该静态探针的数值 token 已与 CModel 对齐，更不能作为
“输入你好后的完整对话”结论。数值 token 对照应由会话化 CModel 和带 raw-token 输出的 SoC 镜像
另行完成。

本次仿真设置 `DDR_SIM_ENABLE_TIMING=0`。下文所有“100 MHz 时间”和 token/s 都是将 RTL 调度
cycle 按 10 ns/cycle 换算的比较口径，**没有真实 DDR 控制器时延、板级 DDR 带宽或 FPGA 频率闭环**，
不得称为板级实测吞吐。

## 2. 可复核产物

| 项目 | 位置或数值 |
| --- | --- |
| 完整 SoC 日志 | `.work/logs/lfm2_static_qlt1_ordered_profile_full_detached_20260909_141324.log` |
| 解析性能报告 | `.work/lfm2_static_decode_t17_qlt1_ordered_20260909/qlt1_full_profile.md` |
| 静态 cmd128 | `.work/lfm2_static_decode_t17_qlt1_ordered_20260909/lfm2.decode_t17.cmd128.bin` |
| cmd128 SHA-256 | `efb11a58c639f69a704cc9d3be1ff382c633d6122e89e00d8b3e4d8acabcc215` |
| 静态 token 命令数 | 91,710 |
| SoC 结束 host wall time | 3,659.55 s；仅用于复现仿真成本，不用于 NPU 性能判断 |

解析命令如下，便于在同一日志上复算表格：

```sh
cd /media/proj_tmp/Transformer_NPU
python3 soc/tools/analyze_lfm2_static_profile.py \
  .work/logs/lfm2_static_qlt1_ordered_profile_full_detached_20260909_141324.log \
  --output .work/lfm2_static_decode_t17_qlt1_ordered_20260909/qlt1_full_profile.md
```

## 3. 完成性和正确性边界

| 检查项 | 结果 |
| --- | ---: |
| token program commands | 91,710 |
| token program submitted / completed | 91,710 / 91,710 |
| token task 成功退休 | DMA 39,777；Matrix 20,032；Vector 2,944；Complex 28,942；Control 15 |
| 编译器 stage | 19 / 19 |
| SoC 总 accepted | 91,720（含 state-init 的 10 条命令） |
| DDR read / write transactions | 33,150,187 / 768 |
| 未映射 DDR read / write byte | 0 / 0 |
| 完成标记 | UART `SOC_LFM2_STATIC_DECODE_PASS tokens=1`；`VERILATOR_SOC_LFM2_STATIC_FULL_PASS` |

`submitted==completed`、各类引擎的 task start/done 计数相等，以及未映射字节为零，共同排除了
本次运行中已知的命令悬挂、任务遗失和访问越界。它们不覆盖模型数值精度、真实聊天 prompt、动态
context length 或板级 DDR 行为。

## 4. 首 Token 时间线

| 区间 | Cycle | 100 MHz 换算（ms） |
| --- | ---: | ---: |
| reset release → state-init 完成 | 978,600 | 9.786 |
| state-init 完成 → decode launch | 2,264 | 0.023 |
| decode launch → 首条 token 命令提交 | 18 | 0.000 |
| token program launch → program done | 203,505,680 | 2,035.057 |
| program done → UART token | 347,838 | 3.478 |
| token profile launch → UART token | 203,853,518 | 2,038.535 |
| reset release → UART token | 204,834,382 | 2,048.344 |

性能比较采用 program 区间的 203,505,680 cycle：在 100 MHz 调度换算下为
**0.491387 token/s**。若以 2 token/s 的 50,000,000-cycle/token 为设计目标，当前 program
仍相差 **153,505,680 cycle**。这个差距是现有 ordered 静态程序在该 RTL 仿真配置下的调度差距，
不是实 DDR 板级性能差距。

## 5. Stage 分布

| Stage 类型 | Stage 数 | 命令数 | Cycle | 100 MHz 换算（ms） | program 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ShortConv | 10 | 43,955 | 95,870,576 | 958.706 | 47.11% |
| Attention | 6 | 26,987 | 59,877,784 | 598.778 | 29.42% |
| Final RMSNorm + Q6 LM Head + Argmax | 1 | 20,756 | 47,587,664 | 475.877 | 23.38% |
| Embedding | 1 | 11 | 169,599 | 1.696 | 0.08% |
| Static position fill | 1 | 1 | 56 | 0.001 | 0.00% |
| **合计** | **19** | **91,710** | **203,505,680** | **2,035.057** | **100.00%** |

19 个 stage retirement window 的原始和为 203,505,679 cycle；profile 将剩余的 1 cycle 记为
program tail drain。表中合计及性能计算采用 harness 报告的 `decode_program_cycles=203,505,680`。

按程序退休窗口看，10 个 ShortConv 层约占一半，6 个 Attention 层约占三成，最终 LM Head tail
单独占近四分之一。后续优化不能只盯 Matrix MAC；ShortConv/Complex 和 final tail 的 DMA/Complex
组合都必须进入流水设计。

## 6. 引擎占用、访存和并行度

| 计数项 | Cycle / byte | 占 token timeline |
| --- | ---: | ---: |
| NPU core active | 203,505,713 cycle | 99.83% |
| 任一 engine active 的并集 | 201,766,820 cycle | 98.98% |
| DMA active | 80,521,233 cycle | 39.50% |
| Matrix active | 29,854,848 cycle | 14.65% |
| Vector active | 562,304 cycle | 0.28% |
| Complex active | 90,828,435 cycle | 44.56% |
| MIF active | 69,949,296 cycle | 34.31% |
| AXI read / write traffic | 265,200,864 B / 6,144 B | — |
| Matrix PE issue-port active | 3,298,176 cycle | 1.62% of issue-or-idle counter |
| `matrix_two_inflight` | 0 cycle | 0.00% |

DMA、Matrix、Vector、Complex 的 active cycle 之和恰好等于 `any_engine_active` 的并集。这说明在
本次 ordered token program 的任务级遥测中，没有可观测的跨引擎 active-time 重叠；
`matrix_two_inflight=0` 也说明 Matrix 没有两个任务同时在飞。现有全局 ordered 依赖链是这一结果
的直接调度原因。

`matrix_pe_issue` 是阵列的**发射端口**计数，不是 16 个物理 PE、不同 bit-width 子 lane 或有效
MAC 的累计计数。因而 `3,298,176 / (3,298,176 + 200,543,566)` 不能被解释为 PE lane 利用率；
`matrix_pe_wait=0`、`pe_conflict=0` 同样不能证明满阵列计算。要报告阵列利用率，需要在 Matrix
engine 增加按有效 PE/lane、dtype 和 compute-window 统计的计数器，并以独立 benchmark 校准。

MIF 读侧记录 33,150,108 个 R beat 和 32,543,080 个 R-gap counter。它们用于定位 RTL 总线时序，
不是独占状态时间，不能与 token cycle 简单相除得到真实 DDR 带宽；尤其不能在
`DDR_SIM_ENABLE_TIMING=0` 时把 `265,200,864 B / token` 换算为板级带宽。

## 7. 面向 2 token/s 的下一步

1. **先取消全局 ordered 串行链。** 用精确的 L1 byte-range RAW/WAR/WAW 事件代替“所有后续任务等待
   所有前序任务”，先在一段 Q4 FFN 或 ShortConv panel 上验证 DMA 与 Matrix/Complex 的实际 overlap。
   验收条件是静态数值和命令完成性不变，同时 RTL profile 的 engine-active 并集小于各引擎 active
   时间之和。
2. **把权重、scale、KV 的预取做成双 buffer 流水。** 在当前 tile 被 Matrix 消费时，DMA 预取下一
   tile 到不同 L1 bank；输出 partial 或紧凑激活直接交给后续 Complex，避免回到外存或等待整层结束。
3. **把 Complex 改为连续 beat 流水。** ShortConv、RMSNorm、SiLU、Softmax 和 tail reduce 需要按片段
   持续读写，而不是让每个片段成为 DMA/Complex/DMA 串行边界。final tail 的 47,587,664 cycle 是首个
   必须量化验证的优化目标之一。
4. **在确认数据依赖重叠后优化 MIF。** 研究下一 AR 的提前发射、更多 outstanding 和读响应缓冲；不能
   只以本次 timing-disabled 日志中的 R-gap 推断板级带宽。
5. **建立可比较的端到端门禁。** 会话化 CModel 对真实 ChatML prompt 和 KV 状态输出 raw token；SoC
   使用同一输入、同一权重和同一 raw token 进行比对，然后再在 DDR timing 模型及 100 MHz 实现上复测。

这些步骤优先提高数据复用和 DMA/Matrix/Complex 并行度，而不是以减少模型计算或改变量化语义换取
表面 cycle 降低。
