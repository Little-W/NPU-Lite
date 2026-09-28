# Qwen2.5 真实 Prefill 流水与性能优化设计

## 目标

本设计针对真实输入前缀的 SoC prefill。首阶段吞吐目标按 100 MHz 等效周期计为至少 1.5 token/s，即平均每个 prefill token 不超过 66,666,667 个 NPU/SoC 周期；最终必须以开启 DDR timing 的 SoC 对真实 ChatML 前缀测量。固定前缀 KV、position-0 单 token 和 CModel 估算均不能作为 prefill 验收。

## 当前执行合同与限制

当前 Q25FUL2 position 程序在每个位置执行整条 decoder 图。Qwen2.5 静态 full-token 生成器为每个 Linear 构造 tile-local MQR4 v3 图，MQR4 描述符的 `rows` 固定为 1；`npu_matrix_mqr4_desc_decode.sv` 的有效条件要求 `rows_o == 1`，RTL controller 丢弃该字段，激活和 wide-state 地址也只按单行计算。CModel validation 同样要求 `rows == 1`。这不是只放开一个字段就能启用的功能：activation scale/state、wide accumulators、common shifts、output scale 与 summaries 当前均为单行布局。

编译器已实现每 Linear 内的权重面板双缓冲、普通投影连续面板 batching、Linear 间首面板预取、SwiGLU 期间 down-projection 预取，以及 Matrix/Complex/DMA 事件依赖。它们改善单行图的重叠，但 position 循环仍会再次遍历各 Linear，并重新搬运其权重面板。不能把已有的 tile DMA overlap 等同于 prompt token 间权重复用。

## 观测到的 SoC 窗口

远端 2026-09-29 带 DDR timing 的真实“你好”输入仿真，在 `sim_cycles=100,000,000` 的遥测窗口累计：

| 指标 | 周期/计数 | 解释 |
| --- | ---: | --- |
| MIF 有效 | 37,603,103 cycles | 总窗口的 37.6% |
| MIF 无请求空闲 | 62,212,443 cycles | 主要空洞来自没有可发请求，不是 AR 通道容量不足 |
| DMA 活跃 | 73,064,440 cycles | 与 Matrix 重叠 35,101,362 cycles |
| Matrix 活跃 | 41,678,534 cycles | 矩阵计算窗口 7,656,512 cycles |
| Matrix PE slots | 30,626,048 / 30,626,048 | 在测得的计算窗口中现有 PE 已满载 |
| MQR4 ACCUM / profile / FINAL | 28,471,350 / 5,297,568 / 3,989,617 cycles | profile 与 MQR4 收尾也不可忽略 |
| Matrix L1 stalls | 0 cycles | 该窗口没有 Matrix 侧 L1 反压 |

来源：远端 `.work/logs/qwen25_soc_nihao_mif_idle_20260929.sim.log`。这是运行中的 100M-cycle 遥测快照，不是完整 prefill/token 验收；仿真器墙钟耗时也不能当作硬件 token/s。窗口中同时可见较高的 DMA/L1 stall，因此后续比较必须使用同一 package、输入、DDR 模型和遥测边界。

该数据不支持“先加 PE”的结论：PE 在计算窗口已满载，而 MIF 多数时间没有请求。首要工作是提高可并行的请求密度和减少每个 prompt token 重复取权重；之后再依据相同遥测判断计算是否变成瓶颈。

## 推荐的数据流重排

把 prefill 从 **position-major**（一个 token 跑完 24 层，再开始下一个 token）改成 **layer-major、有限批行**。每批建议从 4 行开始，必要时退回 2 行；一个批次不跨越 attention 的因果边界。

1. CPU 收齐并编码一个 prompt chunk，DMA 一次写入 chunk 的 token/embedding 数据。
2. 对当前 Transformer 层，逐行/逐 token 并行生成 RMSNorm 与 per-token dynamic A8 状态；Q/K/V 的 Linear 以同一批输入复用已加载的 W4 group panels。只为当前 chunk 生成 K/V，按位置写入现有 KV ring。
3. 对 chunk 内每行执行 causal attention：query 行 `r` 只能看到已提交历史和本 chunk 的 `0..r` 行。RoPE、mask、softmax 和 context 写回必须遵循当前 Complex 的数值合同。
4. O、gate、up、down 投影继续以有限行批次执行；批次复用同一 W4 面板，SwiGLU 与 residual 维持逐行 scale/state。下一层输入需保留到对应投影完成。
5. 所有 prompt token 完成全部层后，仅取最后一个有效位置的 logits 做首个生成 token；decode 继续使用当前 M=1 程序。

有限行数而不是整个 prompt 一次驻留，可控制 1 MiB L1 使用量。权重面板在一组行之间驻留，是减少 DDR 权重重复读取的关键；只把多条独立 M=1 描述符连续排队不能产生相同收益。

## 硬件与 ABI 变更边界

需要定义新的多行 MQR4 描述符版本，保留 v3 的 M=1 ABI。新版本至少显式描述 `rows`、row stride 或明确规定连续紧密布局、每行 A8 scale/state 地址、wide/shift/output 行步长、row summary/output-scale 大小，以及 batch 的首末标志。descriptor validator 必须做 64-bit 长度乘法和 L1 range 检查，拒绝超出最大批行数的 descriptor。

MQR4 Matrix 路径应按 `tile -> group -> row` 或能复用权重 panel 的等价顺序运行。每行拥有独立的 activation zero-point correction、wide accumulator 与最终 RNE；profile/weight 每个 tile 从 L1 装载一次后，连续服务 batch 的所有行。不得把不同 token 行的 scale、shift 或舍入结果混合。ACCUM、REDUCE、FINAL 各阶段都必须对相同行数合同工作。

Complex 需要提供对齐的行批量接口，至少覆盖 per-row DYNAMIC_A8/RMSNorm 输入、RoPE、causal softmax/context 和 SwiGLU。若单指令最大长度不足，应由静态编译程序分片；不得让 CPU 对完整 hidden/KV tensor 做搬运或逐元素运算。

CModel 必须用相同 descriptor、L1 访问和舍入顺序建模，作为 RTL golden；随后补充至少 2/4 行、尾块、行间不同 scale、非法 stride/range、causal mask 与跨 chunk KV 的 RTL/CModel 对照。

## 编译器调度与内存预算

编译器应从模型形状和可用 L1 自动选择批行数，并输出可审计 manifest：每个 chunk 的行数、每个 projection 的 weight/profile DDR bytes、权重加载次数、L1 峰值、KV 写入/读取 bytes、Matrix 与 Complex 命令数、依赖边和预计 overlap。权重 tile 预取只能在其 L1 槽位的最后消费者完成后执行；DMA/Matrix/Complex 可并行，但 event 生命周期和 CONTEXT_LOOP replay 必须保持安全。

采用 4 行批次时，理想权重流量上限相对 M=1 约降至四分之一（只针对可跨行复用的 Linear 权重；实际收益会被 KV、激活、profile、对齐和尾批影响）。因此首轮验收同时报告：实际 DDR read bytes/token、DDR 请求/有效周期比、MIF 无请求空闲、DMA-Matrix overlap、PE slots、prefill cycles/token、首 token 完整文字墙钟时间。不能仅报告带宽利用率或某一个阵列窗口利用率。

## 实施与验收顺序

1. 先新增 descriptor v4 数据合同和 CModel batch executor，并以手工小矩阵证明多行共享同一 W4 面板且数值逐行等于独立 M=1 执行。
2. 加入 synthesizable RTL 的 batch row sequencer；保持乘法/累加 datapath 与现有 PE 数不变，先用行时分方式验证权重只读一次，再测其吞吐及 BRAM/LUT/时序。
3. 加入 Complex 批行算子及 layer-major Qwen prefill 图，使用 2 行、4 行做同一输入的 SoC DDR timing A/B 测量。
4. 通过完整 ChatML “你好”首 token、多个真实 prompt、KV 跨 chunk 和语义检查后，才扩展长对话并调整批大小。
5. 达到 prefill 至少 1.5 token/s 后，再对完整首 token与 decode 长上下文分别计时；以 SoC 总周期和输出完整文字时间为准。

当前 RTL 仍是 v3 M=1；这份设计记录定义后续实施合同，不表示多行 MQR4、真实 prefill 加速或 1.5 token/s 已经实现。
