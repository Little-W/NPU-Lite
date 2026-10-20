# RoPE 饱和监测与范围验证记录

## 2026-10-20：出口事件与双来源诊断

### 问题与实现

RoPE 的 signed32 乘积和 signed33 蝶形并未丢失有效位，但最终 INT16 出口可能饱和。原先
CModel 仅增加性能饱和计数，RTL 没有把该事件传给 LSC，无法区分旋转范围损失和 Matrix
重量化损失。本轮保持原有运算和任务成功语义，只扩展监测：

- 四级弹性流水将两个分量的 RNE 后饱和位与结果及地址一起寄存，背压时保持。
- legacy 和 stream 均按已接收的有效结果上报饱和分量数，排空丢弃不计数。stream 在每个
  pair 进入打包器时计数，不把四个 lane 的饱和误合并成仅最后一个 lane 的事件。
- Complex 接收任务时锁存命令 ID，事件引擎号为 4。LSC 接收独立 Matrix/Complex 两路旁带，
  同拍按类别相加；首次同类冲突时 Matrix 身份优先，另一来源的计数仍保留。
- 原有 `0x0380–0x03b0` CSR 及 W1C 语义不变。计数到 UINT32_MAX 后保持；清除与事件同拍时
  从新事件重新计数。不增加 IRQ，不改变原完成通知。
- CModel 在相同 Q15 RNE 后窄化处产生事件；功能/周期桥沿用通用数值事件通道。

设计、数学范围及计数点语义见 [数值精度与异常监测设计](../NPU数值精度与异常监测设计.md)。

### 远端工作区验证

主机 `ua437-tcp-relay`，Verilator 5.048。所有编译、仿真在远端执行，本机只编辑源码。

| 验证 | 结果与覆盖 |
| --- | --- |
| `make -C rtl rope-numeric-test` | 2,575 个 pair，与独立 64-bit 除法/余数 RNE oracle 一致；155 个分量饱和；最长连续输出 20 拍 |
| `numeric-precision-test` | 原 2,823 个最终重量化 RNE 向量、双来源同拍累计、类别身份、W1C+事件优先及计数上限通过 |
| `online-pv-engine-test` | 正常与 L1 stall 两次完整 Complex 回归通过；新增长度 4/8/128 的 legacy/stream RoPE、实际输出、锁存命令、保持 DONE、余量无饱和检查 |
| `numeric-lsc-test` | LSC 实际 CSR 读写、Matrix/Complex 同拍 18 个饱和元素、类别生产者和 W1C 回归通过 |
| `complex-rope-pipeline` | 既有连续输入、身份旋转和输出背压回归通过 |
| 全核 lint、模块行数 | 无 elaboration 错误；综合模块均不超过 1,000 非注释行 |
| CModel `rope_numeric` | 2,567 个 pair 与独立 RNE oracle 一致；包含范围边界、任意 Q1.15 系数、512 个留余量 pair、计数及命令身份 |
| CModel `single_core_cycle` | 实际执行 RoPE 后，经周期桥读取 LSC 饱和计数和 `0x4abc` 首命令，再经软件 W1C 清除，通过 |
| 全量 CModel | 47 项中 45 项通过；Vector 第 1407 行、inline 第 367 行保持先前基线失败，不据此声称全量通过 |

工作区证据位于远端 `/tmp/npu_precision_validation/rope/`：`rtl.log`、
`integration_retry.log`、`lsc.log`、`cmodel.log`。第一次完整引擎编译暴露远端未同步上一里程碑的
SUM `clear_i` 端口；显式同步该依赖后重跑通过，没有绕过跨片清除逻辑。计数器强制近上限测试
的首版 force/release 时序也已修正，没有为通过测试修改 DUT 的计数算法。

### 隔离提交候选复核

对暂存区单独导出源码快照到远端 `staged_sources/`，避免工作区已有的其他功能修改混入证据。
候选重新通过独立 RoPE、双来源计数、LSC CSR、正常/背压完整 Complex 和全核 lint；行数检查为
`modules=157 over_limit=0`。CModel 为同样的 45/47，新 RoPE 与周期桥测试通过，既有失败位置
不变。证据分别为 `staged_rtl.log`、`staged_cmodel.log`；502 个输入源码的 SHA-256 与暂存区
逐一核对，结果记录在 `source_hash_check.log`。工作区与候选的其他模块数量、PV 周期不同，
本轮不将二者混作同资源性能对照。

### 结论边界

本轮证明 Q15 RoPE 数据与诊断旁带的局部数值一致性，以及 RTL 双来源 CSR 和 CModel 实际
功能/周期桥。它不证明完整 SoC 软件、完整模型长对话或 token/s 达标，也未得到 VU13P 面积
或时序结果。stream 统计的是进入打包缓冲的算术输出；后续 L1 写回故障不回滚该事件。

任意 Q1.15 系数下，`|x|≤16383` 的保守输入界可证明不发生 INT16 饱和；单位圆系数可采用
更紧的表级界。现有部分 CPU 整数路径的 `23169` 输入余量不能代替 SoC 静态指令图核查。
后续仍须联动修复生产者 Q/K scale、RoPE、KV 存储及 QK/PV 消费者，不能在饱和之后只修改
输出指数。A8 裁剪与其他尚未接入的数值来源也不因本轮完成而视为已覆盖。

导出器初步核查确认 `_bind_qk_requant` 已将 Q/K 重量化置于首个 RoPE 之前，并非旋转后才缩放。
当前 scale 选择仍以校准值和原 Linear scale 为主，尚无对所有合法 INT16 输入的旋转范围保证；
后续应检查此处的量化参数以及真实 KV/QK 消费者，而不是重复插入已有的前置重量化。
