# Qwen2.5 真实 Prefill 流水与性能优化设计

## 目标

本设计针对真实输入前缀的 SoC prefill。当前验收目标按 100 MHz 等效周期计为至少 **2 token/s**，即平均每个完整输出 token 不超过 **50,000,000 个 SoC 周期**；计时必须覆盖生成完整文字所需的推理工作，并在开启 DDR timing 的 SoC 仿真中测量。固定前缀 KV、position-0 单 token 和 CModel 估算均不能作为验收。硬件修改还必须保持 `xc7a200tfbg484-3` 上 **120 MHz FPGA 综合/实现时序为正**；算子局部仿真收益不能代替整机频率与性能验收。

此前文中 1.5 token/s 门槛及其历史测量仅代表旧阶段目标，不再作为当前验收标准。新的周期门槛以完整输出 token 为单位，prefill position/s 只作为诊断指标，不能与 token/s 混用。

## 当前执行合同与限制

当前 Q25FUL2 position 程序在每个位置执行整条 decoder 图，因此真实 prefill 仍是 position-major。MQR4 v4 的 2–4 行执行原语已经落到 RTL、CModel、assembler 和通用编译器 lowering：描述符校验行数及每个 row-local state/accumulator 区间，controller 对每行保留独立量化与累加状态，并可复用已驻留的 weight/profile panel。通用 `build_mqr4_v2_tiled_document(..., batch_rows=2..4)` 已能生成该图。

这一能力尚未接入 Qwen2.5 完整导出程序：该导出器仍以 `rows=1` 生成每位置程序，SoC 驱动也逐个 prompt token 调用它。因此 MQR4 batch 原语的回归通过不等于端到端 prefill 已获得权重复用或吞吐提升。2-row CModel fixture 与 RTL controller test 均证明结果逐行匹配独立 M=1；当前缺的是 layer-major prefill 编译图、跨层 row buffer 生命周期、因果 attention/KV 提交和 SoC batch 调用协议。

编译器已实现每 Linear 内的权重面板双缓冲、普通投影连续面板 batching、Linear 间首面板预取、SwiGLU 期间 down-projection 预取，以及 Matrix/Complex/DMA 事件依赖。它们改善单行图的重叠，但 position 循环仍会再次遍历各 Linear，并重新搬运其权重面板。不能把已有的 tile DMA overlap 等同于 prompt token 间权重复用。

## 推荐的数据流重排

把 prefill 从 **position-major**（一个 token 跑完 24 层，再开始下一个 token）改成 **layer-major、有限批行**。每批建议从 4 行开始，必要时退回 2 行；一个批次不跨越 attention 的因果边界。

1. CPU 收齐并编码一个 prompt chunk，DMA 一次写入 chunk 的 token/embedding 数据。
2. 对当前 Transformer 层，逐行/逐 token 并行生成 RMSNorm 与 per-token dynamic A8 状态；Q/K/V 的 Linear 以同一批输入复用已加载的 W4 group panels。只为当前 chunk 生成 K/V，按位置写入现有 KV ring。
3. 对 chunk 内每行执行 causal attention：query 行 `r` 只能看到已提交历史和本 chunk 的 `0..r` 行。RoPE、mask、softmax 和 context 写回必须遵循当前 Complex 的数值合同。
4. O、gate、up、down 投影继续以有限行批次执行；批次复用同一 W4 面板，SwiGLU 与 residual 维持逐行 scale/state。下一层输入需保留到对应投影完成。
5. 所有 prompt token 完成全部层后，仅取最后一个有效位置的 logits 做首个生成 token；decode 继续使用当前 M=1 程序。

有限行数而不是整个 prompt 一次驻留，可控制 1 MiB L1 使用量。权重面板在一组行之间驻留，是减少 DDR 权重重复读取的关键；只把多条独立 M=1 描述符连续排队不能产生相同收益。

## 硬件与 ABI 变更边界

已有的多行 MQR4 描述符 v4 保留 v3 的 M=1 ABI，显式提供 `rows` 并规定对齐的 row stride；RTL/CModel validator 做 64-bit 长度与 L1 range 检查，当前最大行数为 4。后续扩展应继续沿用该 v4 合同，不另造一套 MQR4 格式；需要补齐的是 Qwen batch graph 的完整 row buffer、跨 chunk mask/KV 语义以及 SoC 的可变尾批执行。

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
5. 以真实 ChatML 输入在 DDR timing SoC 上完成完整对话，达到 100 MHz 等效至少 2 token/s；另在 `xc7a200tfbg484-3` 上完成 120 MHz 综合/实现并确认 WNS 为正。首 token、prefill position 和稳态 decode 分别计时，最终 token/s 以完整输出文字时间为准。

当前 MQR4 v4 通过的是局部 2-row 回归；Qwen2.5 仍走 M=1 position 程序。真实 prefill 的 batch 编译、DDR timing SoC 数值验收和当前 2 token/s 目标均未完成。本设计记录区分了已验证的矩阵原语和仍待实现的整模型数据流。

实验与实施记录见 [Qwen2.5真实Prefill流水与性能优化设计实验与验证记录.md](logs/Qwen2.5真实Prefill流水与性能优化设计实验与验证记录.md)。
