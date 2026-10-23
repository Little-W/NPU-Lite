# Qwen2.5真实Prefill流水与性能优化设计：实验与验证记录

原设计文档中按日期追加的实验和实施内容保存在此。记录描述当时版本，不代表当前验收状态。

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


## 2026-09-29 续测：SoC 真实 prefill 速率与 batch 原语回归

本机通过远端 `ua437-tcp-relay` 检查了 32K、DDR timing 开启、未注入固定前缀 KV 的完整 ChatML“你好”运行。v31 SoC 仿真在 `sim_cycles=1,000,000,000` 时刚准备到 `INPUT_READY index=8`，此前没有生成 token；按已处理的 prompt 位置估计，prefill 约为 **0.8 position/s**，约 **125M SoC cycles/position**（含启动阶段，属于窗口估算，不是完整 prompt 的稳态测量）。这里的 position/s 由 SoC 仿真周期折算，仿真器墙钟时间不作为硬件性能指标。与 1.5 position/s 的 66.7M cycles/position 门槛相比，仍需约 1.9× 降低周期。

同一 1B-cycle 快照读回 269,018,747 个 64-bit DDR beat，即 2.152 GB 总读取；约 8 个已推进位置对应约 269 MB/position，与重复读取约 267 MB 权重相符。MIF active 为 285,027,544 cycles（28.5%），`mif_no_request_idle` 为 713,630,688 cycles（71.4%）；AR stall 只有 303 cycles，first-R 等待约 0.93% 总周期，burst 间 gap 约 0.48%。因此当前主要问题仍是 MIF 空闲时没有可发出的数据请求，继续加 AXI outstanding 深度的收益有限。Matrix 计算窗口为 59,387,968 cycles，窗口内 PE slot 利用率 100%，但窗口只占总周期约 5.9%；Complex active 为 418,419,198 cycles，MQR4 ACCUM/profile/FINAL 分别累计约 211.9M/39.4M/29.7M cycles。当前证据仍优先支持减少跨 prompt position 的权重重读并提升 DMA 与算子重叠，不支持先增加 PE。

已在远端重跑：CModel 全套 **44 项通过**；编译器 lowering、assembler、Qwen static full token 共 **95 项通过**；`tb_npu_matrix_mqr4_group_pipeline`、Complex RTL regression 通过，其中两行 MQR4 以独立状态完成并报告正确 progress。联合命令里的 `matrix-mqr4-desc` 子目标因远端缺少 `iverilog` 未执行，不能记为通过。

一项将 F2I 直接窄写 INT16 的临时优化在 CModel 30-position 对比中从第 0 位起与原 F2I→DMA 窄化路径不同，已撤回并恢复原数值合同；它不进入任何推荐 package。当前注意力 chunk32 在先前同版本 CModel A/B 上减少约 4.17% position 周期，但这远小于目标缺口。远端 chunk32 SoC 候选日志在 position 1 出现 MIF 越界地址并停止，未产生 token；根因尚未定位，因此不能据此声称 SoC 加速或正确性通过。

下一项端到端实现是把现有 MQR4 v4 原语接入 layer-major 的 2-row prefill：先在同一 decoder layer 收集两行归一化输入，生成独立 A8 scale/state，再让各 projection 一次装入 W4 panel 服务两行；随后按行次序提交 K/V 并执行严格 causal attention，再进入下一层。先验收一个 batch 的每行 logits/KV 与 M=1 参考一致、每个 weight panel 的 DDR 读取次数减半，再测 DDR timing SoC 的每位置周期和 DDR bytes。不能把 CModel 单 Linear 的 batch 测试外推为整模型吞吐。

### 2026-09-29 续优化：修复普通投影四槽权重预取距离

审查 Qwen 单行图的 `_batch_mqr4_weight_prefetch` 后发现，编译器虽分配了四个 14 KiB 权重批次 L1 槽，调度却仍按两槽 ping-pong 计算释放点：首次使用的第 3、4 个批次分别被不必要地绑定到 ACCUM tile 1、3；环回后的批次也会比对应 L1 槽的真实最后消费者晚两个批次才发起。举例来说，批次 5 覆盖批次 1 使用的槽，实际只需等待 ACCUM tile 3，却原先等待到 tile 7。

调度现已按槽位环深计算释放依赖。前四个批次依次使用四个互不重叠的 L1 槽，批次 3、4 可在早期 Matrix tile 运行时进入 DMA 队列；之后批次 $b$ 仅等待同槽前一代批次 $b-4$ 的最后一个 ACCUM 消费者，即 tile $2(b-4+1)-1$。批次 DMA 仍保持串行依赖，避免向 DMA task 队列一次性注入过多任务；Matrix ACCUM 对所需权重批次的等待边不变。

远端 `ua437-tcp-relay` 回归通过：`test_qwen25_static_full_token` 22 项、`test_qwen25_static_full_token_mqr4_link` 与 `test_npu_assembler` 合计 65 项均通过。新增测试验证首次使用槽在 ACCUM tile 1 前入队，并验证环回只等待相同槽位的最后消费者。该改动修正了预取距离和权重 DMA/Matrix 的重叠机会，**尚未有 SoC DDR timing A/B 周期数据**；不能据此宣称已达到 1.5 token/s。对照测量会使用下文记录的同输入 v31 与新包，统计 MIF active/no-request、DMA-Matrix overlap 和每个 prompt position 周期。跨 token 的 layer-major 2-row/4-row 图仍是消除重复权重读取的主要工作。

同日已用 v31 对应的 AWQ 权重、composition、calibration、32K 容量和 128-token attention chunk 重新导出候选 Q25FUL2：`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_prefetchring_20260929/`，包 SHA-256 为 `25a0f9f0937c74b66bf18d2e768a3336959df87118f48183a659f1a11d17e7b2`。权重、embedding、calibration SHA、命令数与 v31 一致；SoC 32K 结构/RTL能力检查识别到有效 Q25FUL2、24 个 context loop、384 个 context patch 和 672 个 online Softmax/PV 操作。检查器同时明确指出 package manifest 仍为 `structural_compile_only`，完整数值/对话门禁未通过。

为评估命令依赖改动，远端已额外启动真实 ChatML“你好”输入、DDR timing 仿真的长跑：
`.work/logs/qwen25_soc_prefetchring_nihao_ddr_20260929.sim.log`，退出码文件为
`.work/logs/qwen25_soc_prefetchring_nihao_ddr_20260929.exit`。该运行上限为 5B SoC cycles，旧 v31 仿真保持运行以便比较。当前尚无足够周期数形成性能结论；待获得共同 100M-cycle 窗口后，先比 MIF 活跃/空闲、DMA-Matrix overlap 和每个 prompt position 周期，再以真实首 token 完整文字及正确性作为最终门禁。

## 命令流和 DDR 上限复核

对同一 v31 32K SoC 包的 manifest 与 1B-cycle 遥测作了交叉检查。完整单位置程序有 **79,535 条 cmd128 指令（1,272,560 B）**，其中 MQR4 continuation 37,680 条、MQR4 GEMM 38,184 条、完整 MQR4 descriptor 168 条、DYNAMIC_A8 96 条。权重图含 267,399,168 B 的共享 W4 权重；SoC 1B-cycle 窗口读取 269,018,747 个 64-bit DDR beat，即 2,152,149,976 B。若用 8 个已提交输入位置归一化，约为 **269 MB/位置**，与每次执行完整权重图相符。当前导出器逐位置重复执行该图，没有跨位置权重复用。

在该窗口里，MIF read-active 为 285,027,544/1,000,000,000 cycles（28.5%），无请求空闲为 713,630,688 cycles（71.4%），AR stall 只有 303 cycles；按 active 周期折算的读速率约 **0.76 GB/s**，接近该仿真接口的 64-bit、100 MHz 理论 0.8 GB/s。当前总时间折算的平均读速率约 0.215 GB/s。以实测流量不变，1.5 position/s 至少要求平均约 **0.404 GB/s**，也就是把 MIF active fraction 从 28.5% 提升到约 53.5%（按当前 active-rate 折算），同时不增加单位置总流量。若能让 DDR 持续达到 90% 理论带宽，单看这部分流量上限约为 2.68 position/s；但该算术上限不计计算、KV 和控制开销。

这将下一轮调度实验的验收条件收紧为：保持同一 DDR timing、prompt、包和完整文字边界；把窗口扩大到至少 8 个真实 prefill 位置；报告 read bytes/position、active 与 no-request cycles、请求突发间隔、各引擎活动以及端到端 cycles/position。不能用 AR stall 很低推出整个总线已充分利用，也不能把 read-active 百分比单独当成吞吐率。旧日志中的 `external_trap_cycles` 是由持久化的 `mcause` CSR 每周期计数得出，并非 trap-entry/cpu-stall 计数；该字段不用于性能归因。SoC 仿真 testbench 已改为记录 `external_irq_trap_entries`，按 CLINT trap assert 与 PLIC 电平的上升沿计数；远端 Verilator 重建及 UART smoke 均通过。后续 profile 才能使用这个事件数，不能把它解释成 CPU stall cycles。

当前可量化的 SoC 水平仍约为 0.8 prefill position/s，距离 1.5 的首阶段目标约差 1.9 倍。CModel 的 chunk32 仅节省约 4.17% cycles，SoC chunk32/prefetch 候选仍因 DDR 地址越界未通过，均不能计为 SoC 性能优化。核心工作仍是把 MQR4 多行执行真正编入跨位置的 layer-major prefill，并维持因果 KV 与逐行量化语义；仅调整 outstanding 深度或加入更多 PE 缺乏当前遥测支持。

### 2026-09-29 续优化：Online Softmax/PV 每个 score 只计算一次权重

检查 10M-cycle SoC Complex opcode 窗口后，`ONLINE_SOFTMAX_PV` 是 Complex 活动中的最大单项。原 RTL 先扫描 chunk 的 score 求最大值，然后以 **lane-major** 顺序遍历输出通道：每个 lane 都重新读取同一组 score、重复计算 `exp(score - merged_max)`，再读 value 并执行乘加；64 个输出 lane 对同一个 score 得到完全相同的指数权重。新实现保留 score 最大值预扫描和每个输出 lane 的 FP32 累加顺序，将循环改为 **score-major**：每个 score 的权重只计算一次，先按原有顺序更新 running sum，再把该权重依次用于 64 个 value lane。旧 numerator 的 rescale 仍逐 lane、旧 sum 的 scale 与 score 累加顺序不变，因此无需增加权重 SRAM 或计算 lane，也没有改动最终舍入路径。

同一 Verilator RTL testbench、相同 L1 响应延迟下的基线/候选测量如下。基线取优化前 RTL，并只补上下面提到的 FP32 奇数 score 地址修正，以隔离循环重排的影响；cycle 数由单元 testbench 在 Complex 操作期间逐周期计数。

| 有效 score 数 | 基线 INIT/UPDATE cycles | 新实现 cycles | 降幅 | 基线 L1 reads | 新实现 L1 reads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 53,222 | 6,482 | 8.21× | 327 | 199 |
| 3（4 长度尾块） | 79,722 | 9,622 | 8.28× | 457 | 265 |
| 128 | 3,392,222 | 402,122 | 8.44× | 16,707 | 8,515 |

`FINAL` 仍是 1,898 cycles，未受影响。功能回归检查 FP32、INT16、长度 4 中只有 3 个有效 score，以及 128-score 均匀输入；另加了非均匀 FP32 score 的数值范围断言。检查同时找到了一个原有 FP32 地址错误：score 地址按 8-byte pair 对齐，却没有加入 `index[0] * 4`，导致奇数索引再次选中前一个 score。RTL 已补齐该 byte offset；此前两个分数 `[0,1]` 会被读成 `[0,0]`，所以原测试虽然通过却没有检查 softmax 数值。CModel 也按 score-major 共享权重重排，逐 lane 仍使用相同的 saturating multiply/add 次序。

本机 `make -C rtl/engines complex-online-softmax-pv` 通过；CModel `make -C cmodel test` 为 **44 项通过**。以上是单 Complex 算子的可重复周期与 L1 请求优化，不等于整模 8×加速：10M-cycle 旧 SoC 窗口中该 opcode 约占总周期 12.3%，按静态 Amdahl 上限推算，整机最多约省 10.8% 周期，实际值需由新的 SoC DDR timing 测量确认。新 RTL/CModel 已同步远端并完成 SoC Verilator O3 构建；相同 v31 Q25FUL2、真实 ChatML 输入、32K KV、DDR timing 的候选运行已启动，日志及 100M-cycle 遥测对照待回填。跨 position 的权重重复读取仍是达到 1.5 prefill token/s 的主要剩余结构性工作。

### 2026-09-29 续试：放开 DMA 批次完成依赖（判负）

为了让首批四个互不重叠的权重 L1 槽更早进入 DMA task table，试验包移除了 weight batch 1–3 之间的完成依赖，同时仍让每个 Matrix ACCUM 等待对应批次。包 SHA-256 为 `f05a366799fb9808cd0fa47c8aa41c8714100808c8e2f6cfc823c5e7b6948a61`，命令数仍为 79,535。相关 22 项 full-token 编译器测试及 65 项 MQR4-link/assembler 测试通过。

该候选在 CModel 的真实 ChatML token 序列上第 0、1 个位置分别与 v31 输出 `38941`、`14` 相同，但第 2 个位置开始分叉：基线输出 `16`，无等待候选输出 `18493`。后续位置继续不一致，因此没有把这个候选提交到性能测量或保留在编译器实现中；对应的无等待调度代码已经撤回。候选 CModel 日志为 `.work/logs/qwen25_cmodel_asyncdma_nihao_20260929.log`，被终止的 SoC 候选日志为 `.work/logs/qwen25_soc_asyncdma_nihao_ddr_20260929.sim.log`。这一结果表明，仅凭 L1 地址不重叠不足以证明 DMA 可以独立入队；事件代际、任务派发顺序或描述符生命周期仍要求显式完成依赖，后续若要消掉依赖等待，应先在 RTL/CModel 中实现并验证有序 DMA 命令 FIFO。

保留依赖的四槽候选 `.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_prefetchring_20260929/` 在 30 个 prompt 位置上与 v31 的每位置 CModel 输出完全一致，均生成 token `108386`。它的首位置 CModel 周期为 `38,456,978`，v31 为 `38,418,646`，CModel 中约慢 `0.10%`；因此四槽释放点修复目前只证明数值安全和预取结构完整，仍没有 CModel 周期收益，也没有足够的 DDR SoC 遥测证明 SoC 提速。SoC 上的真实收益继续由已启动的 v31/四槽 DDR timing A/B 进程测量，结果到达前不把该候选称为性能优化。

### 2026-09-29 续试：跨层 Q 预取扩展到四个 L1 槽（判负）

尝试把下一层 Q 投影最初四个权重批次都提前到上一层 down projection 的末尾，并保留 DMA 完成依赖链。远端 87 项编译器/汇编回归通过；导出包 SHA-256 为 `79747074afd395b7441fc5151ccdf01a40fe5c4aa369dd2cc305a445a3c3c4b0`，命令数仍为 79,535。但 CModel 逐位置门禁在第 2 个位置即分叉：v31 输出 `16`，候选输出 `18493`，所以立即停止运行，没有启动该包的 SoC 性能仿真。

导出张量表显示，Q 的四个环槽地址为 `0x16000`、`0x38000`、`0x43000`、`0x47000`，与前一层 down 投影的九槽权重 L1 区间有交叠。仅从最后一个 ACCUM 完成推断这些槽均可复用是不充分的；MQR4 后续 REDUCE/FINAL 对权重/profile的实际读取和跨层事件生命周期必须共同纳入最后消费者判定。候选调度代码已撤回，默认仍只提前两个已经验证的批次。日志 `.work/logs/qwen25_cmodel_crosslayer_q4_nihao_20260929.log` 保留了前三个位置的对照；后续若继续增加跨层预取，必须先按地址区间和全部 Matrix 阶段建立槽位存活测试，再运行完整 30-position CModel。

将批次 2/3 改为等待上一层 down 的最后一个 FINAL 后再预取，仍在 CModel 第 2 个位置复现同一分叉（候选 `18493`、v31 `16`）；该候选包 SHA-256 为 `0f068dac3e9a7ffde11f1ab767e18143946d97809fce8b539908c8ef78639953`，日志 `.work/logs/qwen25_cmodel_crosslayer_q4late_nihao_20260929.log`。因此把 L1 写入推迟到最后 FINAL 之后也不足以安全扩展跨层 DMA 数量。两种“四批次跨层”安排都已撤回，现阶段将跨层 DMA 任务数保持在已经逐位置验证的两个权重批次；进一步优化需先定位任务表/event generation 对跨 layer lifetime 的约束并增加专项 RTL/CModel 测试，不能只靠编译器移动更多 DMA 描述符。

### 2026-09-29 续试：通用 lowering 四面板合并候选

通用 MQR4 tiled lowering 新增可选 `panel_batch_tiles=2..16`，默认仍为 1。启用时，编译器为交替的两个 L1 panel bank 分配连续子区间，并将同一批相邻 weight panel、profile panel 分别合并成单条 `COPY_1D`；Matrix ACCUM 仍按原 tile 顺序提交，下一批 DMA 等待同一 bank 上一代最后一个 ACCUM，保持槽位复用的显式生命周期。

远端 lowering/assembler 用 `K=256,N=128`、8 个 tile 的回归确认四面板模式会把 8 对逐 tile weight/profile DMA（16 条）缩成 2 对批次 DMA（4 条），每个 Matrix tile 指向预期的 bank 内偏移；生成的所有命令均可通过 assembler。lowering 还会拒绝超出 1 MiB L1 或相互重叠的四个权重/profile bank。远端编译器、MQR4-link 和 assembler 回归共 **104 项通过**，`git diff --check` 与 Python 语法检查也通过。

该模式目前是通用 lowering 的候选能力，**尚未接入 Qwen2.5 完整导出器，也没有 CModel 数值、DDR timing SoC 周期或真实 prefill 吞吐数据**。整模继续使用已经验证的两面板 ordinary projection ring 和 down-projection ring；不能把合成小图的 DMA 命令减少外推为端到端加速。还需要用与 SoC 一致的 L1 活跃区间、完整 profile/resident-profile 地址布局以及真实 AWQ 投影验证，之后才决定是否替换整模专用调度。

为定位此前 `complex_other` 计数的内部指令构成，SoC Verilator profile 输出扩展了 FP32_ADD/SUM/MAC、FP32_REDUCE_MAC、MIXED_FMA、ONLINE_SOFTMAX_PV、DYNAMIC_A8 和 FP32_MUL_SCALE 各 opcode 周期。独立遥测仿真使用 v31 包、DDR timing、2 个 Verilator runtime threads、上限 150M SoC cycles，日志为 `.work/logs/qwen25_soc_complex_opcode_profile_20260929.sim.log`。该运行仍在进行，尚未取得第一个统计窗口；收集到计数前不把 `complex_other` 归因于某个 Complex 算子。

### 2026-09-29：验收目标调整

当前目标已从历史阶段的 1.5 prefill position/s 调整为：开启 DDR timing 的完整 SoC 对话，在 100 MHz 等效频率下达到至少 **2 个完整输出 token/s**；测量边界覆盖生成对应完整文字的推理时间。SoC 周期需不高于平均 **50M cycles/output token**。prompt position/s 与完整输出 token/s 是不同指标，前者只用于分析 prefill，不能作为最终验收。

同时，所有 RTL 性能改动须保持 `xc7a200tfbg484-3` 的 **120 MHz** FPGA 综合/实现通过且 setup WNS 为正。当前 score-major Softmax/PV 已通过 RTL/CModel 功能与算子周期回归，新的 DDR SoC 完整 ChatML 运行和全 SoC 120 MHz Vivado 综合/实现仍在进行；两者完成前，2 token/s 与 120 MHz 均记为未验收。

2026-09-29 又把 Online Softmax/PV 的 value 加权和累加改为四 lane 两级流水，保持 FP32 乘法与
加法分开舍入。128-score 算子用例相对 word-cache 标量版本由 397,898 降到 139,850 cycles
（2.85×），L1 请求维持 4,291；四 lane 版本的计算/流水等待状态共 118,528 cycles。FP32、INT16、
有效尾块及逐 lane 交替值检查均通过，CModel 44 项回归通过。该算子局部收益仍需由完整 DDR timing
SoC 同输入运行验证；四套新增 FMA 的 120 MHz 综合和 setup WNS 也尚未确认。

2026-09-29 又把 Online Softmax/PV 的 value 加权和累加改为四 lane 两级流水，保持 FP32 乘法与
加法分开舍入。128-score 算子用例相对 word-cache 标量版本由 397,898 降到 139,850 cycles
（2.85×），算术状态周期由 376,576 降至 48,896，L1 请求维持 4,291；FP32/INT16 及有效尾块
RTL 检查、44 项 CModel 回归通过。该算子局部收益仍需用完整 DDR timing SoC 的同输入运行验证；
新增 FMA 资源的 120 MHz 综合与 setup WNS 也尚未确认，故不改变上述整机验收状态。

### 2026-09-30：把 KV 行收集与转置合并为一次 DMA

可复用 Attention 的 16 行 K tile 原先先以 `PACK` 将 16 个分散 KV 记录行收集到临时 L1，再以
`TRANSPOSE_2D` 转成 Direct B-panel。KV 记录跨度为 512 byte，K 的一行有效数据为 128 byte；在
`TRANSPOSE_2D` 增加可选源行跨度后，编译器可直接从 KV 环形缓冲区按 512-byte stride 转置到
32-byte panel 行跨度，临时 `PACK` 及其 L1 写读随之删除。内联命令以原保留的 payload `[5:0]`
存储 16-byte 单位，零值继续代表紧凑行，兼容既有连续源 ABI；RTL 与 CModel 均按
`(rows-1)×src_stride+source_row_bytes` 检查实际源跨度。本例源跨度是 7,808 byte，目标 panel
占 2,048 byte。

为隔离该改动，导出器保留了 `fuse_strided_kv_transpose=False` 的测试基线。两份 32K 包除 dense
tile 是否发出 `PACK` 外使用同一导出流程和权重：基线 `76,799` 条静态操作，候选 `76,415` 条，
每个 reusable layer graph 共少 `16` 条收集命令，24 层合计少 `384` 条。旧包 CModel 序列对照
30/30 位置输出完全相同；候选首位置 `37,940,882` cycles，相对旧包基线 `38,256,578` 少约
`0.82%`。为避免把旧包中其他图差异计入本优化，已重新导出关闭融合的同流程公平基线并正在重放
固定 ChatML 序列；精确周期差与完整输出一致性待该运行结束后回填。

验证方面，远端编译器 76 项测试通过，CModel 44 项测试通过；新增的内联 RTL smoke 验证
512-byte stride、7,808/2,048-byte 源/目标跨度和过小 stride 拒绝，均通过。整 SoC Verilator O3
构建通过。全量 `rtl control-test` 在 `tb_scheduler_join_fence` 的双释放/新任务准入断言处失败，
未到达 inline smoke；单独运行该 inline smoke 成功。远端正在运行的 DDR SoC 长对话仍使用旧
v31 包，300M 周期时停留在首轮 46-token prefill，没有生成 assistant token，因此这项 L1
搬运融合尚无 SoC 周期或完整文字性能数据。它是减少本地搬运的小幅优化，不足以证明达成
**100 MHz 下 2 token/s**。

当前验收预算按完整可见输出计算，每个 token 不超过 **50M SoC cycles**。120 MHz FPGA 综合/实现
和正 setup WNS 仍是硬门槛；正在运行的 Vivado 任务尚未产出最终时序与资源报告，且其综合快照早于
本次 stride decoder 更新，不能作为本次版本的时序结果。

### 2026-10-02：恢复 reusable attention 合同并隔离 MQR4 权重批量预取

为定位新 attention/context 调度导致的 CModel 恒定 token 回归，先在远端生成 v36：从已知正确的
HEAD 恢复 `_append_reusable_attention`，恢复 `TOKEN_INDEX_L1=0x10000`，暂时关闭 MQR4 多面板权重
批量预取和 gate/up 重叠。30 个固定 ChatML 位置均运行完成，首位置输出 `38941`，末位置输入 `198`
输出 `108386`；与历史“你好”首 token 基线相同。运行日志为
`.work/logs/qwen25_v36_manual_cmodel_nihao_20261002.log`，包位于
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_attention_baseline_v36/`。

随后只恢复 MQR4 权重批量预取、继续关闭 gate/up 重叠，导出 v37。v36 与 v37 的 30 项
`(input token, output token)` 轨迹逐项完全一致，生成 token 都是 `108386`。批量预取令静态命令数从
85,295 降至 76,415（−8,880，−10.4%）；CModel 实际执行命令数从 84,863 降至 75,983。首位置周期
从 38,044,532 降至 37,943,234（−0.27%），DMA 周期从 35,299,696 降至 35,034,736（−0.75%），
Matrix MAC 周期不变。v37 周期折算约 2.64 token/s，仍略低于 CModel 2.7 token/s 的 37.04M
cycles/token 门槛；这只是“你好”固定 ChatML 前缀重放，不是开放式长对话或 SoC 性能验收。

日志为 `.work/logs/qwen25_v37_batch_prefetch_cmodel_nihao_20261002.log`，包位于
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_batch_prefetch_v37/`，Q25FUL2 SHA-256
`42089a4b6a4dd103a49e7bb526686cac5c77472df68ac2056429fe148f2f3d4e`。导出器初始 manifest 标记
`structural_compile_only=true`；随后根据下方 30-position + 8-token CModel 证明，用官方 promotion
工具把该门禁升级。该数值证明仍不覆盖 SoC descriptor relocation、UART 输出和 32K 持久会话。

该实验支持保留批量权重预取作为数值安全的命令压缩候选，但不支持声称吞吐显著提高。当前 SoC
200M-cycle 遥测中 MIF active 约 53.3%，活跃期间约 0.755 GB/s（64-bit、100 MHz 理论读带宽的
94.4%）；`no-request-idle` 仍约占全周期 46.4%。Matrix 计算窗口内 PE slot 利用率为 100%，但窗口
仅约占总周期 11.1%；Complex 活跃约 18.5%，Matrix/Complex 同时活跃约 1.3%。下一步仍应优先消除
command/DMA 请求供给空档和引擎间调度空档；当前遥测不支持盲目增加 PE，也没有证明 DDR 读写真正
全双工重叠（该窗口仅观测到 4,672 个写 beat）。

按仓库的 promotion 合同，v37 随后又执行 30 个固定 prompt 位置和 8 个连续自回归生成位置，
生成序列 `108386, 0, 104139, 26232, 99663, 26939, 87026, 11319` 与 v31 oracle 完全一致。
`qwen25_promote_reusable_package.py` 已正式清除 structural-only 标志，并在 manifest 写入
37-position numeric proof；该证明末位置为 37,943,906 cycles，折算 2.6355 token/s。验证日志为
`.work/logs/qwen25_v37_cmodel_8token_promotion_20261002.log`。

对 Matrix/Complex 并行也作了隔离探针 v38：保持 v37 的 attention 实现、权重批量预取和 token-index
地址，只重新启用 gate requant/SiLU 与 up projection 的并行调度。命令数与 v37 同为 76,415；前
7 个 prompt 位置输出相同，但首位置为 38,109,410 cycles，比 v37 的 37,940,882 慢约 0.44%。
该探针因周期退化在第 6 位置后停止，没有进行 promotion，也没有启动 SoC；当前整模仍关闭这条
gate/up 重叠路径。日志为 `.work/logs/qwen25_v38_gate_glue_cmodel_8token_20261002.log`，未提升的包位于
`.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k_gate_glue_v38/`。

随后启动 v37 的 32K、DDR timing SoC 三轮交互测试（每轮最多 341 token）。仿真器已接受 promoted
Q25FUL2 包，启动输出确认 DDR timing enabled、KV capacity 32,768、第一轮 ChatML 输入 46 tokens；
截至本记录时第一轮尚未输出 token，不能据启动成功宣称 SoC 正确或达速。远端后台 wrapper PID
1370539、Verilator PID 1370582；可读终端输出为
`.work/logs/qwen25_soc_v37_three_turn_1023_20261002.stdout`，原始 UART/遥测日志为
`.work/logs/qwen25_soc_v37_three_turn_1023_20261002.sim.log`。32K preflight 仍因
`release_sampling_executable=false` 报告 long-dialogue gate 未通过；交互运行只通过 whole-token
promotion 门槛，后续仍需检查生成文字、三轮 KV 记忆和完整 token 周期。

2026-10-02 后台进度复查：同一 PID 仍在运行，40,000,000 SoC cycles 对应 host wall 2,413.558 s，
Verilator 持续使用约两个 CPU 核；UART 还没有 `SOC_QWEN25_CHAT_TOKEN` 或 `TURN_END`。因此这是慢速
但仍推进的仿真，不是卡死证据，也尚不能计算完整首 token 推理速度。日志的 10M-cycle 进度点约每
603 s 产生一次，仿真 host 速度约 16.6k SoC cycles/s；该速度是 RTL 仿真器执行速度，不能等同 FPGA
100 MHz 下的硬件 token/s。

## 2026-10-24：共享静态程序的安全 prefill 前缀

当前目标切换为 VU13P-2、200 MHz、256-bit AXI、32K KV 容量、10 token/s；旧
Artix-7 频率与速度仅为历史条件。此次不使用固定 prompt KV，也不改变权重和量化。

通用 `insert_prefill_barrier` 在 final norm 前插入零 weight/KV window 与全引擎
GLOBAL_FENCE；完整程序在屏障之后恢复该边界的 window。Q25FUL2 descriptor 保留
区用 `NPUPRF1` 版本扩展记录前缀长度，旧包仍回退完整执行。新的 runtime prefill
接口不读取 logits；原静默 `run_token` 仍完整计算。交互与批次 chat 都为非末尾
输入 token 调用新接口，最后输入位置及生成阶段执行完整程序。

程序等待取消按静态 command_count 或短时 submitted=completed 猜测结束：元数据
不创建任务，CONTEXT_LOOP 又会重复创建任务。保持中断唤醒，但只有 sticky DONE、
BUSY=0、submitted=completed 同时成立才确认程序完成，避免循环屏障处提前返回。
这不是用轮询绕过中断，也不是此次已证明整个 PLIC 链路通过。

首轮 32K 编译 fixture 发现入口检查过度保守：它把循环体内的无条件 window 写入
也记为未知。核对 `npu_program_sequencer`，零 valid_tokens 会报错，合法 loop 至少
执行一次，故无 GUARD 的常量写入可确定循环后状态。工具按此修复；GUARD 中的
写入仍未知，前缀切断 loop/guard、嵌套 loop 及非法扩展仍拒绝。

在远端从 `e4a09bc` 加本次独立 delta 导出干净源码，共 **51 项测试通过**：通用
入口、32K reusable 编译/真实 cmd128 footer、完整旧导出器回归、Q25FUL2 ABI/包、
runtime 和程序完成谓词。32K 编译检查证明前缀保留全部 decoder KV/Online 元数据，
没有 final norm/LM-head，command ID 仍循环于 0..1023。host runtime 只验证提交长度、
逻辑 KV 元数据和日志读取行为，不代表已经验证真实 tensor 数值。

日志为远端 `.work/logs/vu13p_timing_20261023/prefill_clean_compiler_runtime_final.log`。
最终干净源码归档 SHA-256 为
`da68ee1e351834216ee1973d80ddf32975ba2595bab0a324ba90687bd0d8f0e2`；
14 个覆盖文件与实际测试目录逐一 SHA 匹配。初期测试缺文件/旧 ABI 的导入失败已由
直接同步必要源码解决；失败日志保留，不计作功能失败或通过证据。

随后重链接远端已有真实模型，而非重新量化或上传模型：

| 项目 | 结果 |
| --- | --- |
| 旧/新完整指令数 | 76476 / 76481 |
| prefill 前缀指令数 | 65086 |
| 增量 | 5 条指令，section 对齐后包增长 128 byte |
| 需重定位的外部 descriptor | 265 条，静态参数基址随包布局增加 128 byte |
| 边界 window | weight=11、KV=1；前缀退出均为 0 |
| KV 初值/容量 | 全零，32768 token |
| 新包 SHA-256 | `9644e5160c2f2de5eb29f3a9c758e34804ecc56eade1bf72d203dfb5eab60ba1` |

旧 IR 重汇编首先与原 raw cmd128 逐字匹配；新命令除了 command ID、额外控制指令
及已验证的绝对 descriptor 重定位外，算术、事件、地址相对偏移、参数与量化不变。
重链接中的新增控制最初未分配 10-bit command ID，被 assembler 正确拒绝；修复为
统一按 index%1024 分配后成功。新包位于远端
`/tmp/npu_goal_20261024/prefill_entry_package/qwen25_static_full_q25ful2.bin`，
结构报告为同目录 `prefill_entry_link.json`。

远端新 SoC 任务前缀 `soc_overlap_prefill_chat_20261024_0035`，监督 PID 3671354，
采用已提交的 PV 准备重叠与独立 ADD，以及本次 prefill/完成判断固件，O3、32 路
构建、2 线程仿真、200 MHz/256-bit/DDR timing、三轮中文输入、每轮最多341 token。
其 `.build.log`、纯对话 `.stdout`、UART/遥测 `.sim.log`、配置/源码
`.manifest.json` 均在上述远端日志目录。启动构建时源码已冻结并检查摘要；仍需确认
实际 simulator 启动、完整回答与周期。该模型保留 NPU argmax 诊断，并非官方 sampling
验收包；不能将本次结构重链接或后台构建当作长对话语义、10 token/s 或 FPGA 时序通过。
