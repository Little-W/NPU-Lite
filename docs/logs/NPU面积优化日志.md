# NPU 面积优化日志

本文件**只**记录面积、资源映射、综合告警和静态时序收敛。RTL 功能、指令、编译器、Driver、CModel、SoC、模型导出和部署验证统一记录在 [NPU功能优化日志](NPU功能优化日志.md)。

## 记录规则

验收器件为 `xc7a200tfbg484-3`；时钟周期 10 ns，clock uncertainty 0.2 ns，I/O delay 1 ns。本阶段面积目标为 Matrix/Vector + Complex 的 Slice LUT 合计 ≤70,000，并以 SoC 层级报告最终验收。面积正向修改必须在同一顶层、约束、工具版本和参数下做冻结 A/B 综合；只有 LUT 净减且 WNS、吞吐约束不退化，才可作为正向优化提交。

记录必须包含综合范围、LUT/FF/BRAM/DSP、WNS（必要时 TNS/失败端点）、报告目录和已知局限。OOC 只能作为模块决策证据，不能代替全核 100 MHz 验收。功能回归是面积改动的前置门禁，其完整内容不在本文件重复。

2026-10-07 全 SoC 目标修订：SoC 总 Slice LUT 必须低于 **100,000**，优先做可综合、易映射的面积压缩；时序仍是 FPGA 部署门槛，不能把单纯挪用 BRAM/LUTRAM 或牺牲关键吞吐当作 LUT 收益。Matrix/Vector + Complex 的 80,000 LUT 子预算继续作为内部上限。

2026-10-05 面积目标修订：Matrix/Vector + Complex Slice LUT 上限调整为 **80,000**，优先实现 FPGA 可部署；此前 70,000 LUT 是已废止的更紧目标。Vivado post-synth
hierarchical report 现会分别读取 `u_matrix_vector_engine` 和 `u_complex_engine` 的父层 LUT 行并在
超限时停止后续布局布线。2026-10-04 的 OOC 估算为约 145,952 LUT，距离新目标至少需减少 65,952 LUT；该 OOC 估算不替代 SoC 顶层基线。历史
2026-09-29 基线为 234,595 LUT。禁止大型 LUTRAM；不可
通过把存储改成分布式 RAM 或 FF 阵列来伪造逻辑 LUT 改善。旧的 Matrix/Vector 25,000 LUT、全核
45,000 LUT 规划不再是本阶段验收线，面积比较以同一 SoC 顶层快照的层次综合报告为准。

2026-10-01 综合诊断改进：post-synth 流程先写出层次 utilization、120 MHz timing、RAM primitive
清单与 summary，再执行 Matrix/Vector + Complex 70k LUT 硬门禁。这样超限作业仍会留下可定位
LUTRAM/BRAM 映射和时序的报告；门槛数值、器件约束和资源验收标准未放宽。SoC L1 仍要求
256 RAMB36、零 RAMB18/LUTRAM/storage-FF。全设计 distributed RAM 的 2,000 LUT 是绝对拒收上限，
不是可分配的面积预算；不得用它实现权重、激活、KV、tile、部分和或 DMA 大缓冲。只允许确实
需要异步查找的小型控制/LUT 表，且必须单独核对实例容量与层次报告；例如 Complex 中 256×8
的激活查表是小 LUT 表，不得据此将更大的数据阵列改映射为 LUTRAM。超过上限或发现大容量
LUTRAM 实例时应直接拒收并改用 BRAM/重构存储访问。该 Tcl 调整尚待远端 Vivado 运行验证。

2026-10-01 Direct Array result-tile 窄化候选已撤下：候选虽可少存 4,096 个 tile payload bit，但把约
32 路输出侧的 INT48→INT32 饱和比较移至最多 256 个 tile 写入项，静态结构显示有复制 LUT 比较逻辑的风险，
而本阶段目标明确是 LUT 收敛。没有综合 A/B 证据，不记为面积收益，也不保留在 RTL。远端同步服务最近
成功于 01:46 CST；后续 SSH relay 无法获取运行中的 SoC 综合状态或新报告。网络诊断确认外层
`20.24.85.31:1194` TCP 可达且收到 SSH KEXINIT，但默认 sntrup、curve25519 与 ecdh-nistp256 三种
密钥交换都停在等待 `SSH2_MSG_KEX_ECDH_REPLY`；内层 `10.66.66.4:36123` 连接超时。同步守护进程仍在
运行并重试，没有重启或覆盖远端综合。Vivado hierarchy LUT 门禁过程已独立边界自测：69,999 放行，
70,001 拒绝；尚未用真实综合报告验证。

同轮 RTL 结构审查确认，Complex 中 FP32 ADD/MAC/SUM、mixed-FMA、dynamic-A8/RMS-A8 与慢速 math
已经复用两条 `npu_mixed_fma_pipeline` lane，且 ADD/MAC/SUM 会在需要时占用两 lane。故不再把“共享 Complex
FMA 算术”列为未做事项，也不减少两 lane 吞吐；待层级报告可访问后，面积切入点转向独立 opcode 流的
控制/地址生成/暂存以及 RoPE、LUT、argmax、quant、FP16 专用数据通路。

多位宽 PE 的面积筛选保持 16 个 4×4 基础乘法 leaf、共享重组和分段累加的方向；INT4/INT8/INT16 的目标吞吐及可配置阵列形状属于功能合同，见功能日志。INT4 是否映射 DSP 由综合器选择；任何候选不能依靠牺牲吞吐换取资源数字。

2026-10-01 05:08 CST 面积基线复核：旧 SoC 报告的 Matrix/Vector 164,867 LUT、Complex 69,728 LUT，合计 234,595 LUT；达到新 70,000 LUT 上限至少要净减 164,595 LUT（70.1%）。较早的 OOC 报告中 `npu_matrix_engine` 为 76,517 LUT（Direct 47,249、MQR4 controller 24,560、Scalar 4,699），Complex 为 19,257 LUT；这些报告源快照和综合边界不同，只能用于确定热点，不能当作当前 SoC 的可加总结果。面积阶段预算仍为 Matrix/Vector ≤52,000、Complex ≤18,000 LUT，均待同源层次报告验证。禁止通过大 LUTRAM 或降低计算吞吐达标。

当前 RTL 的远端 120 MHz AreaOptimized_high SoC 综合仍由 `.work/logs/area_70k_remote_launch_20261001.log` 中的后台 launcher 等待启动。自动同步最近成功时间为 2026-10-01 01:46 CST；截至 06:12 CST，同步守护进程与 launcher 均仍运行，最近同步轮次失败状态为 255（SSH banner exchange / UNKNOWN port 65535 timeout）。本机到 relay 的 TCP 端口可达，但经 relay 到内部 `10.66.66.4:36123` 的 SSH 连接超时；远端 Vivado 尚未启动。因此没有新的当前源码面积/时序结果，且没有把未综合 RTL 改动记为面积收益。远端连接恢复后先取得同一源 hash 的 hierarchy/primitive 报告，再按热点做功能等价的模块级 A/B；只有 Matrix/Vector + Complex 合计 ≤70,000 LUT 且吞吐与时序门槛保持时，才记录为达标。

2026-10-01 07:23 CST 再次检查：同步守护进程 PID 73270 和面积 launcher PID 658648 均存活，最近成功同步时间仍为 01:46 CST，最近失败状态仍为 255；本轮仍在 SSH banner/relay 处超时，`.work/logs/area_70k_remote_launch_20261001.log` 没有 Vivado 启动记录。源码审查发现低风险候选 `npu_reconfigurable_matrix_vector_array` 内每个 PE 的 64-entry 累加上下文：当前四个物理 PE 分别保存 64×(64-bit partial + 48-bit seed)，总状态为 28,672 bit；读出端按 phase 固定选择 4 个 16-context bank。候选将把动态 64-entry 访问显式拆成四个 16-entry phase bank，保留全部 FF、读写并行语义与每周期吞吐，不使用 LUTRAM；尚未修改 RTL，需待远端当前源基线综合后做冻结 A/B。

2026-10-01 07:34 CST 重新探测 `ua437-tcp-relay`，SSH 仍报 `Connection timed out during banner exchange`。同步服务与综合 launcher 进程仍在，但 `last_success_epoch` 仍为 01:46，launcher 没有 Vivado 启动记录；这次检查没有产生新的综合数据。L1 零 LUTRAM、Matrix/Vector+Complex 合计 LUTRAM≤512、全 SoC 分布式 RAM≤2,000 的拒收门槛已在 RTL 静态检查和 Vivado Tcl 中保留；在远端恢复前，不修改存储映射，也不把历史 OOC 面积相减后宣称满足 70k。

2026-10-01 07:55 CST Matrix 上下文 bank 选择候选：`npu_matrix_outer_pe` 的 64 个部分和/seed context 改为显式 4×16 bank 表达；4 个结果读端口都用各自 context 的高 2 位选 bank、低 4 位选 slot，不依赖固定 phase 地址。MAC 数、输入接受率、任意合法读上下文和写入语义不变；未改成 LUTRAM，也未减少 PE。首次代码检查发现读口固定选 bank 会破坏通用读地址语义，已修为完整 context 解码。`make -C rtl/engines matrix-direct-array matrix-cache-credit` 在修正后通过，Qwen `K=4864` grouped profile 中 `pe_active=pe_available=9,728`；随后 `make -C rtl/engines matrix` 完整 Verilator 回归也通过（含 scalar/direct INT4 边界、累加与量化用例）。该改动当前**没有 LUT/WNS 综合数据**，只作为待验证候选；不能记作正向面积结果。远端 SSH/同步仍在 banner 阶段超时，不能运行用户要求的远端 Vivado A/B。只有确认 mux/decode LUT 实际下降且 120 MHz 时序、PE 利用率不退化后，才可保留为正式面积优化。

2026-10-01 08:17 CST Matrix affine requant RNE 候选：每个 lane 原先构造 64-bit variable remainder mask、remainder 和 halfway，再做大小/相等比较；候选改为 `guard = magnitude[S-1]`、`sticky = |(magnitude << (65-S))`、`increment = guard && (sticky || quotient[0])`。S 合同为 1–63，数学上等价于 ties-to-even，并保留 32 lane/cycle 的 valid pipeline；`npu_matrix_requant_pipeline` 不再构造两个 64-bit 可变移位常量。独立 Python 对 shifts 0–63 的低位穷举及高位随机样本共 528,190 组比较通过；`make -C rtl/engines matrix-requant` 通过，`make -C rtl/engines matrix-direct-array` 全量 datatype/grouped-K 回归通过，随后完整 `make -C rtl/engines matrix` 通过。该 RTL 仍是待远端综合的面积候选：尚无 LUT/WNS 数字，不能断言面积下降；完整 SoC hierarchy A/B 仍等 SSH relay 恢复。

## 可追溯基线

| 日期 | 快照 | 综合范围 | LUT | FF | RAMB36 | RAMB18 | DSP | WNS/ns | 备注 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-09-05 | `.work/vivado_split_round_final_20260905/rtl_snapshot` | 全核 | 121,878 | 47,700 | 263 | 4 | 730 | -0.014 | INT4 恢复、L1 队列压缩前的可追溯全核基线。 |

## 已验证的正向面积/时序修改

| 日期 | 提交/快照 | 综合范围 | LUT 变化 | FF/DSP/存储 | WNS/ns | 结论与证据 |
| --- | --- | --- | ---: | --- | ---: | --- |
| 2026-09-05 | `439af9f` | 单个 Direct PE OOC | 660 → 635 (-25) | 115 FF, 0 DSP | +4.288 | 无符号 4×4 核加符号修正；`.work/outer_pe_probe_unsigned4_correction_20260905_1`。 |
| 2026-09-05 | `2a60d4b` | 单个 Direct PE OOC | 635 → 624 (-11) | 115 FF, 0 DSP | +4.288 | 5-bit 扩展输入直接乘法；`.work/outer_pe_probe_signed5_mul_20260905_1`。 |
| 2026-09-05 | `442bae5` | 单个 Direct PE OOC | 624 → 608 (-16) | 115 FF, 0 DSP | +4.288 | 固定符号组合特化；`.work/outer_pe_probe_specialized_mul4_20260905_1`。 |
| 2026-09-05 | `2bb952d` | 单个 Direct PE OOC | 608 → 603 (-5) | 115 FF, 0 DSP | +3.866 | 最终 24-bit 加法器复用；`.work/outer_pe_probe_shared_final_adder_20260905_1`。 |
| 2026-09-05 | `722c27f` | Direct datapath 前端 OOC | 2,334 → 1,626 (-708) | 1,024 FF, 0 DSP | — | 32-bit 行/列 operand cache；黑盒 OOC 无有效跨模块时序。 |
| 2026-09-05 | `e349a45` | Direct controller OOC | 129 → 126 (-3) | 150 FF, 0 DSP | +5.274 | 删除重复 1,024-bit 写数据寄存器。 |
| 2026-09-05 | `e235550` | Matrix/Vector OOC | 142,035 → 141,586 (-449) | 38,465 FF, 4 RAMB36, 9 DSP | -1.363 | Scalar 复用 Direct 阵列；仍有 `UTLZ-1` 和负 WNS。 |
| 2026-09-06 | `9d5eb16` | Matrix/Vector OOC | 141,586 → 139,395 (-2,191) | 38,120 FF, 4 RAMB36, 9 DSP | -1.347 | 取消基础乘法强制资源映射；仍未通过时序/器件容量。 |
| 2026-09-06 | scheduler descriptor | Scheduler OOC | 13,527 → 13,412 (-115) | 6,404 FF, 2 RAMB36+5 RAMB18, 4 DSP | -0.048 → +0.152 | 紧凑 descriptor 暂存；`.work/scheduler_area_agent_20260905_candidate1`。 |
| 2026-09-06 | scheduler result RAM | Scheduler OOC | 14,769 → 9,687 (-5,082) | 4,597 FF, 912 LUTRAM, BRAM/DSP 不变 | +0.435 → +0.770 | 四引擎结果迁入分 bank 浅 RAM。 |
| 2026-09-06 | scheduler status RAM | Scheduler OOC | 9,687 → 9,541 (-146) | 4,550 FF, 960 LUTRAM | +0.287 | 116-bit 持久结果记录；100 MHz OOC 通过。 |
| 2026-09-06 | scheduler fence shadow | Scheduler OOC | 9,541 → 9,525 (-16) | 4,527 FF, +16 LUTRAM | +0.287 → +0.374 | 删除生产态 status 阵列；9,412-LUT 中间候选因 -0.807 ns 淘汰。 |
| 2026-09-06 | Complex port narrow | Complex OOC | 9,544 → 9,440 (-104) | 5,496 FF, 0 BRAM, 6 DSP | +0.238 | 收窄私有端口与 descriptor；`.work/complex_port_narrow_20260905/`。 |
| 2026-09-06 | Complex qparam fit | Complex OOC | 9,440 → 8,791 (-649) | 5,507 FF, 0 BRAM, 6 DSP | +0.356 | 合并精确范围比较；`.work/complex_qparam_fit_20260906/`。 |
| 2026-09-06 | Complex FP threshold | Complex OOC | 8,791 → 8,774 (-17) | 5,508 FF, 0 BRAM, 6 DSP | +0.356 | 合并 FP32 幅值阈值；`.work/complex_fp_threshold_candidate_20260906/`。 |
| 2026-09-06 | L1BUF next-state | L1BUF OOC | 17,240 → 17,107 (-133) | 5,445 FF, 256 RAMB36, 0 DSP | -0.198 → +0.084 | 1 MiB 正常映射为 16 bank × 16 RAMB36；`.work/l1buf_candidate13_completion_nextstate_20260906/`。 |
| 2026-09-06 | Vector address | Vector OOC | 3,454 → 3,194 (-260) | 2,211 FF, 0 DSP | +1.035 | 单组地址加法器；`.work/vector_ooc_20260906/`。 |
| 2026-09-06 | Vector base payload | Vector OOC | 3,194 → 3,184 (-10) | 2,113 FF, 0 DSP | +1.040 | 删除仅跨 check 状态使用的 base 暂存。 |
| 2026-09-06 | Vector write lane | Vector OOC | 3,184 → 3,143 (-41) | 2,113 FF, 0 DSP | +1.107 | 有限复制/旋转替代可变 lane 插入网络。 |
| 2026-09-06 | scheduler lookup | Scheduler OOC | 8,520 → 8,230 (-290) | 4,481 FF, 2 RAMB36+4 RAMB18, 4 DSP | +0.136 | 平衡 command-ID 查询；`.work/candidate_d_actual/ooc_exact_candidate/`。 |
| 2026-09-06 | L1 panel pipeline | L1BUF OOC | 17,636 → 17,524 (-112) | 3,916 FF, 256 RAMB36 | -0.164 → +0.070 | BRAM 输出直作 panel response；`.work/l1_panel_pipeline_20260906/`。 |
| 2026-09-07 | FP32 shared arithmetic | 全核 post-synth | 114,973 → 111,264 (-3,709) | 74,597 FF, 264 RAMB36+4 RAMB18, 31 DSP | -3.883 → -3.395 | 复用 Complex FP32 算术入口；资源正向但全核仍未过 100 MHz。 |
| 2026-09-09 | MQR1 affine requant pipeline | Direct controller OOC（`synth_design`+`opt_design`） | 6,804 → 6,778 (-26) | 3,089 → 4,199 FF，24 → 22 DSP，0 BRAM | -5.008 → +0.370 | 将三项仿射校正、Q31 乘法、RNE 和输出偏置/饱和分为连续寄存器级；保持每周期接收/输出一条 32-lane 向量。报告：`.work/mqr1_vivado_100m_20260909/controller_round_ooc/`。 |
| 2026-09-30 | MQR4 descriptor decoder OOC | `npu_matrix_mqr4_desc_decode`：2,253 → 1,704 LUT（-549，-24.4%） | 0 FF、0 BRAM、0 DSP | 组合模块，无有效寄存器 WNS | L1 bounds 验证从 65-bit 求和/比较收窄为 21-bit 求和，并显式检查地址及长度高位为零；描述符回归覆盖精确到达 1 MiB 边界、越界和高位非零。相同 XC7A200T `synth_design`+`opt_design` OOC：`.work/ooc_mqr4_desc_decode_baseline_20260930/` → `.work/ooc_mqr4_desc_decode_candidate_20260930/`。两轮均包含相同工作区 v4 batch descriptor RTL；模块单独占 1.27% A200 LUT，但不能据此判定全 SoC 容量满足。 |
| 2026-09-30 | MQR4 v4 batch descriptor OOC | `npu_matrix_mqr4_desc_decode`：1,704 → 1,423 LUT（-281，-16.5%） | 0 FF、0 BRAM、0 DSP | 无寄存器，组合 OOC 未生成有意义的 WNS | 将 2–4 行区域长度乘法与比较由 64-bit 缩至足够覆盖 L1 区域和行数的 22-bit；v4 的 `n` 超出可由 L1 wide 区域表示的范围时拒绝，避免截断接受。Vivado 2024.2.1、`xc7a200tfbg484-3`，同一 `synth_design`+`opt_design` 流程；基线快照 `.work/ooc_mqr4_desc_v4_pre_narrow_20260930/`，候选 `.work/ooc_mqr4_desc_v4_current_20260930/`。`make -C rtl/engines matrix-mqr4-desc` 通过，覆盖 v2/v3/v4 与 L1 边界。OOC 占 A200 总 LUT 1.06%；本地 SoC 最新已完成报告仍约 362,285 LUT，远超 134,600 上限，此局部收益不代表整机可装入 FPGA。 |
| 2026-09-30 | MQR4 final-RNE saturation OOC | `npu_matrix_mqr4_final_rne`：680 → 620 LUT（-60，-8.8%） | FF 220 不变，CARRY4 75 → 52，0 BRAM、0 DSP | WNS +3.830 → +3.967 ns，TNS 0 | 将 96-bit magnitude 与 16-bit 饱和值的比较拆成高位归约和低位阈值比较，保持正饱和值 32767、负饱和值 32768 与 ties-to-even 行为不变。Vivado 2024.2.1、`xc7a200tfbg484-3`，10 ns、0.2 ns uncertainty，`synth_design`+`opt_design` OOC；快照 `.work/ooc_matrix_mqr4_final_rne_20260930/` → `.work/ooc_mqr4_final_rne_saturation_candidate_20260930/`。`matrix-mqr4-wide`、`matrix-mqr4-group-pipeline`、`matrix-mqr4-exec` 均通过。该 OOC 改善尚未替代完整 Matrix/SoC 综合。 |
| 2026-10-01 | Direct result tile narrow candidate | 静态审查后撤下 | 未综合；不计收益 | 未测 | capture 时对最多 256 个结果做 INT48→INT32 saturation，可能将原输出侧约 32 路比较/选择逻辑扩展成逐 tile 项逻辑。由于 LUT 是当前硬目标，撤下候选，恢复 48-bit tile 与输出饱和结构；该结论是架构风险判断，不是测得的综合回退。 |
| 2026-10-01 | MQR4 final-RNE 16-bit quotient candidate | `npu_matrix_mqr4_final_rne`，待远端 OOC A/B | 未测；不计为 LUT 收益 | 三拍延迟和四 lane 不变；本机轻量 Icarus 回归通过 | 将 95-bit 高位 shift 后寄存的 quotient 缩为 16-bit，并保留单独 upper-overflow 标志；以 16-bit chunk 的 prefix/suffix OR 复用 sticky 与溢出归约。独立 Python 模型通过 0–126 shift 边界向量、150,000 个 round-to-even 随机用例及 250,000 个 chunk/prefix/suffix 随机用例；`make -C rtl/engines matrix-mqr4-wide` 通过，覆盖 ties、饱和及 16/32/48/64/79/80/94/95/96/126 位移。远端 SSH 不可用期间使用本机 Icarus 做功能回归；仍等待远端 `synth_design`+`opt_design` 对比 LUT/CARRY/WNS。 |
| 2026-10-01 | MQR1 affine-correction INT8 narrowing candidate | `npu_matrix_requant_pipeline`，待远端 OOC A/B | 未测；不计为 LUT 收益 | 32-lane 接收率、6 级 valid 延迟与 PE 计算吞吐不变；Matrix Direct Array Icarus 回归通过 | Direct controller 已强制验证 input zero point 为 sign-extended INT8。利用此合同，把 `z_a×sum(W)` 从 32×16 收窄为 8×16，把公共 `K×z_a` 收窄为 13×8，再以 21×8 逐 lane 计算 `K×z_a×z_b`；原 32-bit port 保留。含未改变的 `z_b×sum(A)` 在内，三项 affine 校正的部分积位对数估算由 49,408 降至 17,768（-64.0%，非 LUT 预测）。Python 随机验证 1,000,000 组 INT8/INT16/K13 合同内输入及 245 组极值组合；RTL 测试补入 `K=8191, z_a=z_b=-128, sum(W)=-32768` 极值并通过，保持 32-lane/周期连续响应。`make -C rtl/engines matrix-direct-array` 通过；Qwen grouped-K256/K896/K1024/K1280/K4864 均为 `pe_active=pe_available`。远端 SSH 不可用期间使用本机轻量回归；仍等待同设置 OOC A/B，未实测前不计面积收益。 |
| 2026-10-01 | MQR1 signed-RNE pipelining | `npu_matrix_requant_pipeline` OOC，XC7A200T，8.333 ns | 27,497 → 22,733 LUT (-4,764，-17.3%) | FF 15,528 → 18,729 (+3,201)；257 DSP、0 BRAM 不变 | WNS -4.726 → +1.651 ns | 用有符号算术右移及 guard/sticky 实现 ties-to-even，删除每 lane 的 64-bit 绝对值/符号恢复网络；将商移位与舍入/饱和拆成流水级，延迟增加 1 拍、仍每周期接收一组 32-lane 结果。远端 Verilator 1,000 组×32 lane 差分、requant 专项测试、完整 Matrix engine 测试和 Direct Array 全回归通过。OOC A/B 报告在远端 `/tmp/npu_matrix_area_20261001/ooc_signed_pipe/`；集成 M/V OOC 复测待完成，因此暂不把单模块 LUT 节省直接外推为全引擎收益。 |

## 面积/时序筛选与负向结果

| 模块/候选 | 资源与时序结果 | 判定 |
| --- | --- | --- |
| 完整 packed PE 功能参考 | 单 PE 1,112 LUT、262 FF、0 DSP、WNS +3.627；线性复制 256 PE 约 284,672 LUT。 | 不进入生产 RTL；不能以单 PE 线性估计宣称可收敛。 |
| 显式 row/column dtype 预解码 | 4×4 实阵列 13,803 LUT，对照直接分组 13,615 LUT。 | 增加 188 LUT，淘汰。 |
| 5-bit sign-extended digit | PE 核心 808 LUT，对照 777 LUT。 | 增加 31 LUT，淘汰。 |
| Tile-local CSA2 | 局部收益不能穿透完整 PE；组合后面积/布线不利。 | 不采用，所有跨 PE 共享须至少 4×4 成对综合。 |
| packed INT4 生产 Matrix 基线 | Matrix OOC 277,521 LUT、51,600 FF、4 RAMB36、9 DSP，WNS -1.552，PE array 253,896 LUT。 | 只作资源数量级与时序风险基线，未通过器件/100 MHz。 |
| unsigned recursive fusion | 16,679 → 18,740 LUT（+2,061），WNS -1.184 → -1.355。 | LUT 和 setup 同时退化，淘汰。 |
| unified stream frontend P0 | M=2/4/8 为 2,669/5,439/10,227 LUT；M=4 WNS -0.144。 | 只作风险探针，不能计入生产净节省。 |
| 16-PE product-cut pipeline | 17,049 → 16,107 LUT（-942），FF +1,056，WNS -0.332 → +1.555。 | 通过该 OOC 的 100 MHz 门槛；仍需全核验证。 |
| A/B 双缓冲阵列 | 17,660 → 18,182 LUT（+522），FF +1,284，WNS +1.555 不变。 | 功能/吞吐隔离增加面积，不记正向面积收益。 |
| Scheduler Vector 重解码 | 8,189 → 8,405 LUT（+216），FF -368，WNS +0.141。 | 组合重解码成本高于宽寄存器，淘汰。 |
| Complex 宽端口/低精度流水功能扩展 | 当时未形成同口径 Vivado A/B。 | 不得写入面积收益或时序通过结论。 |
| 2026-09-29 SoC A200 120 MHz（Vivado 2024.2，完整 `npu_rv64_soc_top`） | 349,033 LUT（器件上限 134,600）；306,328 Logic LUT、23,644 LUTRAM；363 RAMB36 + 4 RAMB18；WNS -15.049 ns、TNS -151,225.172 ns、154,079 个 setup 失败端点。层级：Matrix/Vector 164,867 LUT、Complex 69,728 LUT、L1BUF 40,483 LUT。 | 失败，不可作为 A200 实现；综合 gate 在布线前拒绝。报告目录：`.work/vivado_soc_xc7a200t_120mhz_ramv2/`；详细审查见 [XC7A200T SoC 120 MHz 综合审查](<XC7A200T SoC 120MHz综合审查.md>)。 |
| unsigned-product + signed-correction leaf | `npu_matrix_outer_pe` OOC：10,708 → 10,782 LUT（+74，+0.69%）；FF 均 7,306、0 BRAM、0 DSP；WNS 均 +0.885 ns。 | 同一 PE、segmented adder 与约束，只替换 `npu_matrix_base_mul4.sv`。无符号 4×4 乘积后加高半字节符号修正会增加 LUT，时序不变，候选淘汰。快照 `.work/ooc_matrix_outer_pe_base_signedcorr_20260930/`、`.work/ooc_matrix_outer_pe_candidate_signedcorr_20260930/`；不进入生产 RTL。 |
| MQR4 scale-multiplier limb candidate | OOC：642 → 643 LUT（+1）；FF 447 → 448；DSP 均为 2。 | 把 Q31 的 24-bit significand 分成 8-bit limb、时分复用乘法器未减少 LUT，且没有减少 DSP；不能作为面积收益。报告 `.work/ooc_mqr4_scale_mul_current_20260930/utilization.rpt`、`.work/ooc_mqr4_scale_mul_shift_candidate_20260930/utilization.rpt`。后续若保留，只能基于可验证的时序收益，而非面积理由。 |

2026-10-01 新硬目标：Matrix/Vector 与 Complex 合计不超过 **70,000 LUT**。以上历史层次和为
234,595 LUT，要求净减至少 164,595 LUT（70.1%）；尚无满足该目标的综合报告。新候选不允许通过
大型 LUTRAM/memory-as-FF 迁移存储成本，也不能减少用户要求的矩阵乘法吞吐。当前远端 full SoC
综合命令为 `make -C soc/vivado synth JOBS=8 SYNTH_DIRECTIVE=AreaOptimized_high`，运行快照
`.work/vivado_soc_xc7a200t_120mhz_bramgate_20261001/`。远端同步服务最近成功时间为 2026-10-01
01:46 CST；之后 SSH 中继多次在 banner 阶段超时，当前无法确认 Vivado 进程是否仍在运行，也无法取得
新资源报告。该运行不是对新 result-tile 候选的综合结果。

2026-10-01 LUTRAM 限制收紧：SoC 综合脚本新增 Matrix/Vector + Complex 分项 LUTRAM 合计上限
512 LUT，超限时在 post-synth 报告已保存后拒绝继续布局布线；原全 SoC 分布式 RAM 2,000 LUT
绝对门槛和 L1 的 256 RAMB36/零 LUTRAM 条件继续生效。历史同源 SoC hierarchy 样本显示 Complex
约 300 LUTRAM、Matrix/Vector 为 0，说明新门槛仍允许现有小型查表，但不能用大 LUTRAM 换面积。
这是综合验收门禁收紧，不是面积优化结果；需要远端 Vivado 验证 Tcl 读取层次报告的行为。

2026-10-01 MQR4 scale-align shared-shifter candidate：ACCUM 既有值/新乘积、TILE_MAX、FIN_ALIGN 和 RED3 的 80-bit 对齐只在互斥状态发生，改为每 lane 一条共享变量移位通路；`ACC_PREP` 提前寄存既有值/溢出，未增 FSM 状态或延迟。`make -C rtl/engines matrix-mqr4-exec` 通过，v2/v3、dense shift、多 tile reduction、N=17 覆盖通过且 phase 周期与修改前一致，日志 `.work/logs/mqr4_shared_shifter_regression_final_20261001.log`。同一当前源码快照的 XC7A200T OOC A/B（Vivado 2024.2、`synth_design` + `opt_design`、8.333 ns、0.2 ns uncertainty）结果：基线 LUT 19,270 → 候选 16,493（−2,777，−14.4%）；FF 9,606 → 9,623（+17）；两边均 16 DSP、0.5 BRAM tile、0 LUTRAM；WNS −2.160 ns → −2.031 ns（改善 0.129 ns，但两者仍未达到 120 MHz 正时序）。候选源 SHA-256 `b76b112d88effb1a8a34a7ff023c105b963cd406660869b6bfa9d689c070049d`，临时基线为同一当前控制器仅撤回共享移位后的 SHA-256 `df334ff9167a9105f9d77058a9170dd8c8d8f0f47687975e5181a2e8558d1340`；远端报告目录分别为 `.work/ooc_mqr4_shared_shift_current_20261001/` 与 `.work/ooc_mqr4_shared_shift_baseline_20261001/`。这是正向 OOC 面积结果，尚未证明 full Matrix/Vector 或 SoC 同幅度下降；当前候选 SoC `AreaOptimized_high`/8.333 ns 全核综合仍在 `.work/vivado_soc_area_baseline_20261001/`，需检查 hierarchy LUT、LUTRAM、WNS 后再核验 70k 总线。

2026-10-01 当前 Matrix/Vector OOC 快照复核：远端 `.work/ooc_matrix_vector_requant_40bit_20261001/` 的 M/V top 为 147,246 LUT、82,112 FF、341 DSP、5 RAMB36+1 RAMB18；100 MHz WNS −4.738 ns、TNS −2,980.764 ns、1,158 setup 失败端点。层次热点为 MQR1 55,742 LUT/317 DSP、Direct controller local 20,450 LUT、Direct datapath 42,491 LUT（其中 PE 阵列 36,706 LUT）、MQR4 17,286 LUT；Vector 为 3,065 LUT。该综合目录记录的 MQR1 source hash 是 `0542ff258ef7ba831835e91576cbdd24014ab5fe114257e2c009637f676a2732`。这是当前设计快照，不与早先不同源码/综合边界的 156,578-LUT 报告作净变化比较。

MQR1 独立 OOC 候选筛选（器件 `xc7a200tfbg484-3`，8.333 ns）：sticky-bit 分组前缀归约 LUT 20,217→16,933（−3,284），FF 17,705→17,719，DSP 317→320，但 WNS −0.387→−1.192 ns，因时序变差而拒收。仿射修正并行预加/合并 LUT 20,217→22,089，FF 不变，DSP 317→257，WNS −0.387→+1.651 ns；时序改善但 LUT 增加，单独拒收。两者组合版通过 1,000 组随机逐拍等价仿真；完整 M/V OOC A/B 又显示 LUT 147,246→156,624（+9,378，+6.4%）、FF 82,112→82,086、DSP 341→281，WNS −4.738→−4.918 ns，TNS −2,980.765→−3,057.723 ns，因此组合候选也因顶层面积和时序均变差而拒收。候选层级中 Direct controller 为 76,192→80,771 LUT、Direct datapath 为 42,491→47,355 LUT；不能仅凭 MQR1 DSP 减少判断面积收益。报告位于 `.work/mqr1_sticky_ab_20261001/out/`、`.work/mqr1_corr_ab_20261001/out/` 和 `.work/mqr1_combined_full_mv_ab_20261001/`。

## 当前资源结论与下一步

1. 历史全核基线仍为 121,878 LUT、WNS -0.014 ns；FP32 算术复用后的 111,264 LUT 只是 post-synth 候选且 WNS -3.395 ns，不能称为全核 100 MHz 通过。
2. 1 MiB L1BUF 的存储本体应保持 256 RAMB36；外围请求、panel 和仲裁逻辑才是 LUT/FF 压缩对象。任一 BRAM 映射变化必须重新核对 bank 数、RAMB36 数和读写语义。
3. Matrix/Vector 的主要风险仍是多位宽 PE 阵列、动态符号/重组和跨层控制路径。应先在完整阵列、再在全核做冻结成对综合；避免用单 PE、black-box 或局部模块数字外推全核结果。
4. 后续正向提交需附独立 Vivado 报告、资源分布、WNS/TNS、告警/DRC 对比和明确的功能回归链接。功能、编译器、CModel、SoC 与部署事实只追加到 [NPU功能优化日志](NPU功能优化日志.md)。
5. 2026-09-09 MQR1 结果是 `npu_matrix_direct_array_controller` 的 OOC 综合和 `opt_design` 后静态时序，器件为 `xc7a200tfbg484-3`，时钟 10 ns、uncertainty 0.2 ns。最终资源为 6,778 LUT、4,199 FF、22 DSP、0 BRAM，WNS +0.370 ns、TNS 0、setup 失败端点 0。Direct Matrix Icarus 回归和独立 requant 回归均通过；流水只增加量化收尾的排空延迟，阵列计算阶段、32-lane 接收带宽和输出带宽不变。尚未替代完整 Direct engine 的布局布线或 SoC 全局时序验收。

2026-10-01 MQR1 affine-correction 与 RNE 合并优化：将 affine correction 拆成并行的 `(accumulator - activation_correction)` 与 `(group_correction - weight_correction)` 两支，在原有流水级寄存后合并；把 64-bit 可变 sticky-window 改为 8 组前缀 OR 与局部 sticky 检查。接口、6 级有效延迟和每周期 32-lane 吞吐不变。远端 XC7A200T 独立模块 OOC A/B（Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns、0.2 ns uncertainty、`synth_design`+`opt_design`）：LUT 20,217→18,356（−1,861，−9.2%），FF 均 17,705，DSP 317→257，WNS −0.387→+2.142 ns，TNS 0。远端随机逐拍差分 1,000 cycles×32 lanes、`tb_npu_matrix_requant_pipeline` 和完整 Direct Array 回归均通过；Qwen grouped K=1280/4864 场景 `pe_active=pe_available`。但将该候选纳入完整 Matrix/Vector OOC 后，顶层 LUT 147,246→156,624（+6.4%），WNS −4.738→−4.918 ns，故不作为全 M/V 面积优化合入。完整 A/B 报告 `.work/mqr1_combined_full_mv_ab_20261001/`；独立模块报告 `.work/mqr1_combined_ab_20261001/out/`，回归日志 `.work/mqr1_candidate_verify_20261001/`。

2026-10-01 MQR1 affine-correction factorization (rejected)：将每 lane 的 `zb*sum(A)` 与 `K*za*zb` 合并为 `(sum(A)-K*za)*zb`，并把 activation delta 从 32 扩展到 33 bit、全乘积保留 41 bit，保证任意 INT32 activation sum 的等价性。随机差分 2,000 cycles×32 lanes（含 valid gap、全范围 INT32 sum、INT8 zero point 与不同 K）、`matrix-requant` 和完整 `matrix-direct-array` 回归通过；32-lane 每周期接收率和流水延迟不变。完整 M/V 冻结 A/B（远端 Vivado 2024.2、`xc7a200tfbg484-3`、10 ns、uncertainty 0.2 ns、`synth_design`+`opt_design`）：基线 138,817 LUT、59,705 FF、53 RAMB36、341 DSP、WNS −4.738 ns、TNS −2,985.373 ns、1,304 个 setup 失败端点；候选 142,836 LUT（+4,019，+2.9%）、59,346 FF、53 RAMB36、249 DSP（−92）、WNS −4.950 ns、TNS −3,080.269 ns、1,311 个失败端点。MQR1 层 LUT 55,741→58,812，Direct controller local LUT 20,648→22,488。候选 DRC 为 0 error，但 LUT、WNS/TNS 均退化，判负并已从生产 RTL 撤回；候选源 SHA-256 `89842c5d771341bdd0251dd3fa310f0a72b15b4fef464d62a24138ae5ea97feb` 留在本机 `.work/mqr1_affine_factor_rejected_20261001.sv`。报告目录 `ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mv_mqr1_factor_integration_ab_20261001/`。该结果再次表明 DSP 减少不能代替 LUT 与时序验收。

2026-10-01 MQR1 窄位宽舍入寄存器候选（rejected）：将 64-bit 商寄存器压缩为 35-bit 低位商、范围标志与符号标志，保留 RNE 和饱和语义。独立 MQR1 OOC 从 20,217 LUT/17,705 FF 降至 19,826 LUT/16,855 FF（−391 LUT、−850 FF），但完整 Matrix/Vector 冻结 A/B 反转该收益：基线 138,817 LUT、59,705 FF、53 RAMB36、341 DSP；候选 143,938 LUT（+5,121）、58,845 FF、53 RAMB36、342 DSP。WNS −4.738→−4.739 ns，TNS −2,985.372→−2,567.733 ns，setup 失败端点 1,304→1,245；候选仍有 LUT over-utilization DRC error，判退且未进入生产 RTL。候选通过随机逐拍差分 2,000 cycles×32 lanes；完整 Direct Array Icarus 回归维持通过。结果说明本地 OOC 的 LUT 节省不能外推到顶层映射，候选在组合控制锥中的合成反而增加资源。远端报告：`.work/mv_mqr1_narrow_integration_ab_20261001/`；候选源快照：本机 `.work/mqr1_narrow_quotient_candidate.sv`。

2026-10-01 Direct Matrix 输出打包逻辑压缩：非 compact-row 的量化结果原先依据 `quant_response_count_q` 对 1024-bit 行缓存做动态 variable part-select 写入；现按 INT4/8/16/32 固定宽度将新结果对插到高位、历史结果移位到低位，维持输出顺序、有效元素填零和接收节拍。候选 SHA-256 `4c40763abfadc972deaae27cb0a0a65a541cbbd83704615c4002d646ad43130e`。远端 Verilator `tb_npu_matrix_direct_array_engine` 全量回归通过，覆盖各数据类型、M=1/M>1、累加、尾块和长 K；另外对非 compact 多输出量化打包做 INT4/8/16/32 顺序定向检查。相同 Matrix/Vector OOC 快照、Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz/0.2 ns uncertainty、`synth_design`+`opt_design`：LUT 138,817→95,094（−43,723，−31.5%），FF 59,705→59,699，RAMB36 53、DSP 341 不变；WNS −4.738→−0.732 ns、TNS −2,985.373→−60.593 ns，setup 失败端点 1,304→302。资源已低于器件 134,600 LUT 上限，但 40,000 LUT 目标仍差 55,094 LUT，且时序尚未通过。层次报告中 Direct controller（含 MQR1）33,117 LUT，PE array 26,983 LUT，MQR4 controller 16,990 LUT，Vector 3,062 LUT；剩余优先压缩 PE array 与 MQR4，控制器本次优化不能解释为 PE 算力下降。报告：`ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mv_matrix_controller_pack_corrected_20261001/`；回归日志：`ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/engine_verilator/matrix-direct-array-vlt/test.log`。

2026-10-01 MQR1 INT32 saturation comparator candidate (rejected): 将每 lane 的 40-bit 校正结果双向大小比较替换为“高 8 位是否等于 bit31 符号扩展”的精确判定。远端 Verilator MQR1 专项与完整 Direct Array 回归均通过。相同当前 RTL 树、同一 `npu_matrix_vector_engine` OOC（Vivado 2024.2、`xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、`synth_design`+`opt_design`）：原始 MQR1 baseline 为 95,094 LUT、59,699 FF、341 DSP，WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点；候选为 94,436 LUT（−658，−0.7%）、59,317 FF、345 DSP，WNS −0.732 ns、TNS −63.478 ns、320 个失败端点。面积增益较小且 TNS/失败端点变差，候选已撤回，没有提交到生产 RTL。A/B 层级与时序报告分别在远端 `.work/ooc_mqr1_signext_baseline_20261001/` 和 `.work/ooc_mqr1_signext_clamp_20261001/`；回归构建与日志在 `.work/area_candidate_verify_20261001/`。这次结果不足以把 MQR1 宣称为已解决热点，后续继续优先探索 PE 阵列和 MQR4 的结构面积。

2026-10-01 Matrix A/B 双缓冲循环队列压缩：给通用 `npu_sync_fifo` 增加默认关闭的 `CIRCULAR_DEPTH2` 选项，只在 16×64-bit A、B 两个 operand FIFO 启用。深度仍为 2，满队列 push/pop 同拍仍可接收替换；循环 head/tail 不再把完整 1024-bit tail 项复制进 head 寄存器。远端 Verilator FIFO 随机队列模型（1024-bit、10,000 周期，含满队列替换/停顿/clear）和完整 `tb_npu_matrix_direct_array_engine` 通过，测试覆盖 INT4/8/16、M=1/M>1、尾块、长 K、回压及 PE 利用率统计。Vivado 2024.2 完整 M/V OOC 同树冻结 A/B，`xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、`synth_design`+`opt_design`：LUT 95,094→94,032（−1,062，−1.12%），FF 59,699→59,682（−17），RAMB/DSP 不变（53 RAMB36、341 DSP），WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点均不变。A/B 层级报告和 DCP：`ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mv_circular_fifo_candidate_20261001/{baseline,candidate}/`；远端 FIFO 回归 `.work/matrix_circular_fifo_common/fifo/`，Direct Array 回归 `.work/matrix_circular_fifo_array_test/direct_array/`。功能保持且面积下降，无时序回退，作为正向优化保留。

2026-10-02 MQR1 Q31→M24 窄乘数探索（暂缓合入）：在隔离副本中将三处每 lane 的 32-bit multiplier 暂存和 `INT32×Q31` 乘积改为 24-bit mantissa 运算，移位相应减 7；吞吐和流水级数未变。限定输入合同为 `multiplier[6:0]==0` 且 `shift>=7`。远端 Vivado 2024.2 独立 OOC（`xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、`synth_design`+`opt_design`）Slice LUT 20,217→18,880（−1,337，−6.6%），FF 17,705→17,881（+176），DSP 317→255（−62），两者 WNS 均 +1.280 ns。Verilator 120 组精确有理数差分和完整 Direct Array RTL 回归通过，测试覆盖当前受限的 M24 profile。候选 SHA-256 `66baff6946249df276cefa8f9c46b2b9be597bc167b65751121d047d1dba623d`，候选、回归及 Vivado 报告保存在本机 `.work/mqr1_m24_candidate_20261002/` 与 `.work/logs/mqr1_m24_area_20261002/`。当前通用 MQR1 ABI 允许任意正 31-bit multiplier、shift 1～63，编译器也未保证上述窄格式；因此不能直接替换通用流水。本候选尚未做完整 M/V OOC A/B，数字仅是独立模块结果，不计入生产面积收益；需先版本化/校验 profile 合同，并在真实导出包和完整 M/V OOC 上验证后再决定是否合入。

2026-10-02 MQR1 affine correction-context sharing（拒收）：尝试将 32-lane 的 weight-sum 与 group-zero-point 校正乘法器压缩到 16 个 context，普通 16×16 模式按 lane 奇偶复用，M=1 compact 模式映射 16 个有效输出列。远端 Verilator 完整 Direct Array 回归通过，覆盖 W4A4/W4A8、grouped-K、K=4864 down projection 和 compact M=1；独立 OOC 使用 Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns、0.2 ns uncertainty、相同 `synth_design`+`opt_design`：基线 20,217 LUT/17,705 FF/317 DSP，候选 22,517 LUT/18,647 FF/231 DSP；WNS −0.387→+0.524 ns，TNS −48.514→0。尽管少 86 DSP 且时序转正，LUT 增加 2,300（+11.4%），不满足压缩 LUT 的目标，候选已撤回，未合入生产 RTL。完整阵列回归日志和 OOC 报告在远端 `.work/mqr1_context_share_ooc_20261002/`、`.work/engine_verilator/matrix-direct-array-requant-share-vlt/` 和 `.work/engine_verilator/matrix-requant-vlt/`。下一优先热点为 PE array；面积对比应继续关注结果选择、累加上下文读写 mux 和寄存复制，并保持既有 MAC 吞吐。

2026-10-02 PE 四路结果归一化共享候选（拒收）：将每个 `npu_matrix_outer_pe` 中并列的 INT4/INT8/INT16 四路结果归约和 seed 加法尝试按当前 dtype 共享。候选通过远端 Verilator 400,000-cycle PE 差分和完整 Direct Array 回归，包含长 K、分组量化、compact M=1 与 PE active-cycle 检查。相同完整 M/V OOC（Vivado 2024.2、`xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、相同源码集及 `synth_design`+`opt_design`）：94,032→94,053 LUT（+21），59,682→59,683 FF，53 RAMB36、341 DSP 不变；WNS 均 −0.732 ns，TNS −60.593→−60.540 ns。PE array 层级 LUT 25,923→25,944（+21）。候选虽功能正确、无显著时序变化，但没有 LUT 收益，已拒收且未进入生产 RTL。冻结 A/B 报告位于远端 `.work/mv_pe_normshare_{baseline,candidate}_20261002/`；PE 与 Direct Array 回归位于 `.work/engine_verilator/{pe-shared-normalizer-vlt,matrix-direct-array-pe-normalizer-vlt}/`。

2026-10-02 MQR1 M24 multiplier 完整 M/V OOC（拒收）：隔离候选把 Q31 系数低 7 位作为隐含零位，将 32×32 缩放乘法改为 32×24，并把 shift 减 7；候选要求 `multiplier[6:0]==0` 且 `shift>=7`。同一完整 `npu_matrix_vector_engine`、Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz、`synth_design`+`opt_design` A/B：基线 94,032 LUT、59,682 FF、53 RAMB36、17 RAMB18、341 DSP，WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点；M24 候选 92,846 LUT（−1,186，−1.26%）、59,429 FF、BRAM 不变、279 DSP（−62），但 WNS 降至 −1.859 ns、TNS 降至 −208.683 ns、失败端点增至 392。候选最差路径转为 MQR4 的 `common_shift_q` 到 `status_q`，路径延迟 73.4% 来自布线；面积收益伴随时序明显恶化，故拒收，不进入 RTL 或编译器默认路径。通用 MQR1 ABI 还允许任意正 31-bit multiplier 与 shift 1–63，候选格式并未覆盖通用输入。A/B 报告：远端 `.work/mv_ooc_current_20261002/` 与 `.work/mv_m24_candidate_20261002/xc7a200t/`。

2026-10-02 Matrix segmented-adder 4×16-bit carry-skip candidate（拒收）：把现有 64-bit 原生加法拆为 4 个 16-bit 局部和，并由块 generate/propagate 计算跨块进位，lane sign-bit mask 与 modulo 语义保持不变。远端 Verilator `tb_npu_matrix_segmented_adder64` 通过 300,000 组随机向量和 lane-carry 边界；完整 `tb_npu_matrix_direct_array_engine` 也通过，计算/PE 活跃统计与原有用例保持一致。完整 M/V OOC 同源 A/B（Vivado 2024.2、`xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、`synth_design`+`opt_design`）：当前基线 94,032 LUT、59,682 FF、341 DSP，WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点；carry-skip 候选 94,232 LUT（+200）、FF/DSP/BRAM 不变，WNS −2.562 ns、TNS −995.809 ns、失败端点 1,086。最差路径仍为 PE `product_dtype_q` 到上下文 BRAM 写数据，逻辑级 23；手写块进位没有改善映射并使布线/时序显著恶化，候选拒收，不改生产 adder。候选 HDL、Verilator 日志和 OOC 报告在远端 `.work/segmented_adder_carryskip_20261002/` 与 `.work/mv_segmented_adder_carryskip_20261002/xc7a200t/`。

2026-10-02 PE dtype 预译码候选（保留为时序探针，拒绝作为面积优化）：将 `product_dtype_q` 的 INT4/INT8 比较结果随乘积一起寄存，后级用 `product_int4_q/product_int8_q` 选择 group term 和 contribution，流水延迟与 II=1 不变。Direct Array Verilator 回归通过。完整 Matrix/Vector OOC 基线为 94,032 LUT、59,682 FF、341 DSP、53 RAMB36、17 RAMB18；候选为 94,096 LUT（+64）、59,691 FF（+9），BRAM/DSP 不变。100 MHz WNS 从 −0.732 改善到 −0.474 ns、TNS 从 −60.593 改善到 −28.914 ns，setup 失败端点 302 降至 158；最差路径转到 MQR4 `common_shift_q`→`state_q`，其中路由占 71.4%。预译码能缓解 PE dtype 控制关键路径，但增加 LUT 且仍未达到正时序，因此未合入生产 RTL，也不计面积收益。远端候选与报告位于 `.work/pe_dtype_predecode_20261002/`、`.work/mv_pe_dtype_predecode_20261002/xc7a200t/`。

2026-10-02 MQR1 sticky-prefix + MQR4 alignment/profile-check pipeline + PE dtype predecode 完整 M/V OOC（面积候选，尚拒绝合入）：MQR1 把可变 64-bit sticky-window 移位/归约替换为前缀 OR 与位选；MQR4 将 tile 对齐运算分段，并在 VALIDATE 阶段预计算 compact/legacy profile byte count；PE 使用已单独通过 Direct Array 回归的 dtype 预译码候选。MQR4 完整引擎 Verilator 回归通过，覆盖 v2/v3、compact-wide、N=17 尾列和 dense shift；profile byte count 另对 group=1..38、tile_cols=1..16 两种布局穷举等价。远端 XC7A200T、100 MHz 完整 M/V OOC：94,032→90,377 LUT（−3,655，−3.89%），FF 59,682→60,901，DSP 341→345，BRAM 53 RAMB36+17 RAMB18 不变，LUTRAM 为 0。WNS −0.732→−0.614 ns，TNS −60.593→−17.686 ns，失败端点 302→75；仍未达到 100 MHz 正时序，故不合入生产 RTL。关键路径从 PE dtype→context BRAM 写端转到 MQR4 `common_shift_q` 经 ACC 既有值对齐/溢出判断到状态更新，逻辑 17 级、布线约 73.8%；下一步应把 ACC 路径的 shift/overflow 检查也与宽移位分拍，并利用已有 profile/scratch 等等待窗口隐藏额外计算周期。功能与 OOC 报告在远端 `.work/mqr1_sticky_prefix_20261002/engine_test/`、`.work/mqr1_sticky_prefix_20261002/mv_ooc_profilefix/`、`.work/mqr1_sticky_prefix_20261002/mv_ooc_predecode_profilefix/`。

2026-10-02 MQR4 对齐移位量收窄候选（拒收）：在 MQR4 合法移位差仅为 0–15、超过范围必须报告 numeric exception 的合同下，将共享 80-bit 移位器输入控制从 8-bit 移位量收窄为 4-bit；所有异常范围比较仍保留完整 8-bit，ACC/MQR4 行为没有通过饱和或截断隐藏错误。候选通过完整 MQR4 engine Verilator 回归，覆盖 v2/v3、compact-wide、N=17 尾块和 shift 边界。相对同源 `sticky-prefix + MQR4 pipeline/profilefix + PE dtype-predecode` 完整 M/V OOC，LUT 90,377→90,089（−288，−0.32%），FF 60,901→60,900、DSP 345 不变；但 WNS −0.614→−0.702 ns、TNS −17.686→−48.620 ns、setup 失败端点 75→82，故候选拒收且未改生产 RTL。新最差路径为 `weight_shift_q[12][0]`→`global_max_q[0]/CE`，穿过共享 ACC/RED 对齐结果与 64-bit max 更新，数据延迟 10.284 ns、布线约 66.8%；说明仅限制 barrel-shifter 级数不能打断跨状态共享算术和 64-bit 比较的关键路径。候选 RTL、Verilator 构建和 OOC 报告位于远端 `.work/mqr1_sticky_prefix_20261002/mqr4_shift4_candidate.sv`、`mqr4_shift4_vlt/`、`mv_ooc_shift4_candidate/`。

2026-10-02 MQR4 RED summary 对齐预计算候选（OOC 结果见后续综合条目）：利用 RED2 读取 summary value 后、RED3 读取 summary flags 前已有的访存等待窗口，把指数对齐及 overflow 结果寄存，RED3 只比较寄存后的 64-bit 值并更新全局最大值；未新增 tile 级控制周期。该候选基于窄移位实验分支，MQR4 engine 与 group-pipeline Verilator 回归均通过，覆盖 summary reduction、batch rows 和 MQR4 v2/v3 执行。完整 M/V OOC 报告目录 `.work/mqr1_sticky_prefix_20261002/mv_ooc_redprep_candidate/`，日志 `.work/mqr1_sticky_prefix_20261002/mv_ooc_redprep_candidate.log`；综合结果和时序结论记录在紧邻的后续条目。

2026-10-02 MQR1 sticky-prefix + 4-bit RED 对齐预计算 + PE dtype 预译码完整 M/V OOC（面积正向，仍未过时序）：远端 Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz、0.2 ns uncertainty、相同 M/V 顶层和 `synth_design`+`opt_design` 对照，基线为 94,032 LUT、59,682 FF、53 RAMB36+17 RAMB18、341 DSP，WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点；组合候选为 **89,767 LUT（−4,265，−4.54%）**、61,039 FF、BRAM 不变、345 DSP，WNS **−0.229 ns**、TNS **−3.751 ns**、19 个失败端点。层次 LUT：MQR1 `u_requant_pipeline` 25,801→22,942（−2,859），PE `u_array` 25,923→25,042（−881），MQR4 controller 16,988→16,459（−529）。面积收益明确，但候选仍未达到 100 MHz 正时序，不能并入生产实现或作为时序通过结果。最差路径为 PE `product_int4_q` 到 context BRAM `DIADI[27]`：9.381 ns、25 级逻辑（4.631 ns logic / 4.750 ns route），功能路径为 INT4 contribution 选择、64-bit 累加及 BRAM 写数据。下一轮优先将 PE 累加写路径切短，同时维持 4 个 PE、现有位宽吞吐与每拍接收能力；不能通过减少 PE 或降吞吐换取面积。OOC hierarchy/timing/utilization 与 DCP 在远端 `.work/mqr1_sticky_prefix_20261002/mv_ooc_redprep_candidate/`，候选 RTL 和 Tcl 在本机 `.work/mqr1_sticky_prefix_20261002/`；MQR4 功能回归日志在 `.work/mqr1_sticky_prefix_20261002/engine_test/` 与 `engine_test` 对应远端目录。

2026-10-02 PE 输出归一化公共 seed 加法候选（拒收）：对四个并行 context 输出先按 dtype 选择 INT4/INT8/INT16 partial，再共享每个输出的 seed 加法，避免不同精度分支各自执行宽加法。远端 Verilator `tb_npu_matrix_outer_pe_packed` 40 万周期差分通过，但同一完整 M/V OOC 对照组合基线 89,767 LUT 后，候选为 **89,772 LUT（+5）**、FF +1，DSP/BRAM 不变；WNS 均 −0.229 ns、TNS −3.751→−3.692 ns，setup 失败端点 19→17。最差路径仍为 PE INT4 product→context BRAM 写数据（9.381 ns）。没有 LUT 收益，候选留在 `.work/pe_output_common_add_candidate.sv`，不进入生产 RTL。完整报告位于远端 `.work/mv_ooc_peoutshare_candidate/`，回归日志 `.work/pe_output_common_add_vlt/build.log`。

2026-10-02 MQR1 窄商值/溢出标志候选（面积正向、时序未通过）：在现有 sticky-prefix + MQR4 RED 对齐预计算 + PE dtype 预译码组合上，将 64-bit 可变右移的完整 quotient 改为 35-bit 低位商值，并流水传递符号与饱和溢出标志；比较 35 位之外的被丢弃位是否等于符号位，以保持有符号饱和语义。Verilator 逐拍差分覆盖 1,000 组×32 lane、shift=1..63，通过。完整 M/V OOC 相对同组合 89,767 LUT 基线降至 **88,869 LUT（−898，−1.00%）**，FF 61,039→60,120（−919），BRAM 53 RAMB36+17 RAMB18 不变，DSP 345 不变；WNS 均为 −0.229 ns，TNS −3.751→−3.720 ns，失败端点 19→18。候选减少了 quotient 相关逻辑与寄存器，但独立收益较小且仍未达到 100 MHz 正时序，因此暂不合入生产 RTL。报告位于远端 `.work/mv_ooc_mqr1_quotient_narrow/`，差分测试位于 `.work/mqr1_quotient_narrow_vlt/`；不可将该组合候选面积误报为当前生产基线。

2026-10-02 MQR1 正 Q31 系数收窄到 31-bit 的追加候选（拒收）：保持 32-bit multiplier 输入 ABI 和每周期 32-lane 吞吐，仅在入口验证最高位为 0 后，不再将该冗余位经过各流水级。组合版完整 M/V OOC 为 88,686 LUT、60,112 FF、53 RAMB36+17 RAMB18、344 DSP，WNS −0.229 ns、TNS −3.720 ns；对应层级中的 requant pipeline 为 21,071 LUT、13,974 FF、320 DSP。相较同一候选基础的前一层级报告，仅减少约 1 LUT/1 DSP，收益不足以进入生产 RTL；常规 `tb_npu_matrix_requant_pipeline` 两个响应 smoke 通过，但未以此替代完整 M/V 功能验收。该全顶层快照含 MQR4 与 PE 实验候选，不代表生产基线，也不据此声称 183 LUT 的可归因净收益。报告位于远端 `.work/mv_ooc_mqr1_quotient_mult31/`，RTL 和报告均只作候选记录。

2026-10-02 MQR1 chunk-sticky 通用移位候选（面积下降、时序拒收）：保持通用 shift=1..63 的数值合同，把 64-bit variable sticky-window shift/OR 改为 8 个 byte-prefix OR、byte select 和局部 mask。MQR1 定向测试覆盖 7,424 个有效 pipeline lane 样本，所有 shift 通过；M/V 同源 OOC 固定 PE pair-reduction、MQR4 RED-precompute 及其余文件，只替换 MQR1：组合基线 93,272 LUT、60,128 FF、341 DSP、WNS −0.038 ns、TNS −0.061 ns、3 个 setup 失败端点；候选 **90,849 LUT（−2,423，−2.60%）**、60,118 FF、344 DSP，BRAM 53 RAMB36+17 RAMB18 不变，但 WNS 恶化至 **−0.442 ns**、TNS −0.863 ns、6 个失败端点。MQR1 层级减少 3,503 LUT（25,800→22,297），而阵列与 MQR4 层级分别增加约 71 和 503 LUT，说明局部层级节省会被跨层重映射抵消。最差路径位于 MQR4 的 `weight_shift_q`→`accum_error_q`，30 级逻辑、数据延迟 10.201 ns，路由占 57.8%；因此 MQR1 省面积并未解决全阵列时序，候选不合入生产 RTL。候选及 Vivado 报告在远端 `.work/mv_area_chunksticky_pairreduce_redprep_20261002/`，隔离 RTL 为本机 `.work/mqr1_chunksticky_candidate_20261002.sv`。

2026-10-02 M/V 层级热点细分：生产 OOC 中 PE array 为 25,923 LUT、MQR1 为 25,801 LUT、MQR4 controller 为 16,988 LUT。继续查看 `u_array` 子层级，两个 1024-bit、depth-2 circular A/B root FIFO 分别映射约 2,326/1,522 LUT 与 2,059 FF；这部分已经包含在 PE array 25,923 LUT 内，不能重复加到顶层。基础 `npu_matrix_base_mul4` 叶子通常仅 0–16 LUT，说明简单 4×4 叶乘法器不是主要 LUT 消耗点。后续面积实验应优先保留两个 root 缓冲的重叠能力，检查 FIFO 的宽向量 head mux、PE 部分积归约/累加与 MQR1 通路；不得以减小 FIFO 深度、删除 PE 或降低每拍吞吐换取面积。该层级细分是定位信息，尚未形成净面积优化，也不更改生产 RTL。报告：远端 `.work/mv_ooc_current_20261002/utilization_hier.rpt`。

2026-10-02 MQR4 Q31 scale lane 并行乘积候选（面积正向、暂缓合入）：隔离版以两个并行 `32×24` limb 乘积替代每 lane 复用一个 `32×8` 乘法器的逐字节迭代，保持 Q31 `M24<<7` 精确数值、四个 scale lane、窄/宽输入校验和控制器握手；运算结果流水延迟缩短。参考实现与候选对照 2,010 组输入（含正负极值、窄/宽值及非法合同）逐项完全一致，完整 MQR4 engine Verilator 回归通过。远端完整 Matrix/Vector OOC（Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz、0.2 ns uncertainty、`synth_design`+`opt_design`）相对当前生产基线 **94,032→92,852 LUT（−1,180，−1.25%）**，FF 59,682→59,108（−574），RAMB36/RAMB18 不变（53/17），DSP 341→349（+8）；WNS −0.732 ns 未变，TNS −60.593→−50.023 ns，失败端点 302→224。MQR4 hierarchy 为 16,988→15,810 LUT，其中四个 scale lane 合计 LUT 明显下降；完整 M/V 最差路径仍不满足 100 MHz 正 WNS，因此候选暂不进入生产 RTL。该结果指出 MQR4 串行乘法控制有可压缩空间，但它不是当前最大的两个块；后续面积主攻仍为 PE 阵列与 MQR1 requant。候选源码 SHA-256 `02cadd4a4fd1cf8643d6e45148ba9d9653d7bb024f42af7504696b2bf42186dc`；远端层级/时序/利用率报告位于 `ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mv_mqr4_parallel_scale_20261002/out/`，引擎回归日志为 `.work/mqr4_parallel_scale_20261002/engine_test.log`。

2026-10-02 MQR1 sticky-prefix 单模块替换 A/B（拒绝合入）：仅在隔离副本中将每 lane 的动态 `64-bit` sticky-window 左移和归约改成低位前缀 OR，guard、RNE、饱和、32-lane 每拍吞吐和接口不变。远端 Verilator `tb_npu_matrix_requant_pipeline` smoke 与 `tb_npu_matrix_direct_array_engine`（含 `+panel_gaps`）均通过。对同一当前源码、同一 M/V OOC Tcl 做完整 A/B：基线为 94,032 LUT、59,682 FF、53 RAMB36+17 RAMB18、341 DSP、WNS −0.732 ns、TNS −60.593 ns、302 个失败端点；候选为 90,373 LUT（−3,659，−3.89%）、60,604 FF、BRAM 不变、345 DSP，WNS −0.966 ns、TNS −46.747 ns、222 个失败端点。面积与 TNS 有收益，但 WNS 退化 0.234 ns，仍未达到 100 MHz 正时序，故候选不进入生产 RTL。综合 hierarchy 中 `u_requant_pipeline` 为 22,942 LUT；该顶层候选还出现 `u_array` 25,923→24,980 LUT 的跨层映射变化，不能把全部总面积差额归因于 MQR1。报告、候选和回归日志位于远端 `.work/mqr1_sticky_only_20261002/{ooc,ooc_baseline,direct_array*,vlt*}`；候选原件为 `.work/mqr1_sticky_prefix_20261002/matrix_pipeline_candidate.sv`。

2026-10-02 PE pairwise partial-reduction 候选（面积拒收、时序探针）：针对 PE `product_int4_q`→部分积重组→累加器→context BRAM 写口关键路径，把 16 个 4×4 叶乘积的分组两两和提前放入原有乘积寄存边界，下一周期完成组内最后一级求和和累加写回；不增加流水周期、逻辑发射间隔或 PE 数量。远端完整 Direct Array Verilator 回归通过，覆盖 W4A8、INT4/8/16、长 K、尾块、累加和 PE 活跃统计；标量 PE 400k-cycle 回归也通过。XC7A200T 完整 M/V OOC（Vivado 2024.2、10 ns、0.2 ns uncertainty、`synth_design`+`opt_design`）对照当前基线 94,032 LUT、59,682 FF、WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点，候选为 **94,098 LUT（+66）**、59,708 FF、BRAM/DSP 不变；`u_array` 为 25,983 LUT（+60）。WNS 改善至 −0.474 ns、TNS −25.254 ns、失败端点降至 142，但未降低面积且时序仍为负，故拒收、不改生产 RTL。最差路径迁移至 MQR4 `common_shift_q`→`state_q`（10.047 ns，route 7.178 ns，占 71.4%）。候选 SHA-256 `ceca676dc3b14b0b83095ff3ad59f2f309963bc5ccc44178c2740e8f62a633e5`；隔离源、Tcl、回归与远端 OOC 报告位于 `.work/pe_pairreduce_candidate.sv`、`.work/pe_pairreduce_ooc.tcl`、远端 `.work/pe_pairreduce_{direct_vlt,ooc}/`。


2026-10-02 PE INT4 并行 4×16-bit 累加器候选（拒收）：针对组合面积候选的 PE 累加 BRAM 写路径，给 W4A4 的四个独立 16-bit lane 单独建立并行 carry chain，W4A8/W6A8/INT8/INT16 继续使用既有共享加法路径；不改变 PE 数、延迟、II 或指令合同。300,000 组分段加法随机测试以及完整 Direct Array 两次回归（含 `+panel_gaps`）通过，`run.log` 在远端 `.work/pe_int4_parallel_adder_vlt/`。同一完整 M/V OOC 对照组合候选 89,767 LUT、WNS −0.229 ns，当前候选为 **90,036 LUT（+269）**、61,041 FF、53 RAMB36+17 RAMB18、345 DSP；WNS **−0.245 ns**、TNS −4.007 ns，关键路径仍为 `product_int4_q` 到 context BRAM 写口。面积增加且时序略差，候选拒收，不改生产 RTL。候选源 `.work/npu_matrix_segmented_adder64_int4_parallel_candidate.sv`，完整报告在远端 `.work/mv_pe_int4_parallel_20261002/xc7a200t/`。

2026-10-02 PE INT4 局部译码副本候选（拒收）：为降低 INT4 dtype 标志驱动四个部分积组时的扇出，在流水级寄存四个相同的 INT4 标志副本，并在各组独立选择 INT4 归约分支；保持 PE 数、吞吐、延迟和功能接口不变。远端 Direct Array 正常与 `+panel_gaps` 回归通过。完整 M/V OOC 候选为 **89,998 LUT、61,056 FF、53 RAMB36+17 RAMB18、345 DSP**；相对相同组合基线 **89,767 LUT、WNS −0.229 ns**，候选增加 231 LUT，WNS/TNS 退化至 **−0.304/−4.951 ns**（19 个失败端点）。PE 局部逻辑虽减少，但阵列与其他层综合映射抵消后总面积上升，时序也恶化，因此拒收，不改生产 RTL。候选 `.work/npu_matrix_outer_pe_local_decode_candidate.sv`，OOC 报告在远端 `.work/mv_pe_local_decode_20261002/xc7a200t/`，回归日志在 `.work/pe_local_decode_vlt/run.log`。

2026-10-02 MQR4 Q31 scale lane 并行乘法与 RED 预计算组合候选（有 LUT 收益，未合入）：在同一 `sticky-prefix MQR1 + PE dtype predecode + MQR4 RED 对齐预计算` 候选基线上，仅将四条 MQR4 scale lane 的逐字节串行乘法换为两个并行 `32×24` limb 乘积。基线 89,767 LUT、61,039 FF、345 DSP、WNS −0.229 ns、TNS −3.751 ns、19 个 setup 失败端点；组合候选 **88,720 LUT（−1,047，−1.17%）**、60,492 FF（−547）、353 DSP（+8）、BRAM 53 RAMB36+17 RAMB18 不变，WNS −0.229 ns 不变，但 TNS −3.908 ns、失败端点 20，未达到正时序门槛。MQR4 层级从 16,459 降至 15,422 LUT。候选 MQR4 engine Verilator 回归通过，覆盖 v2/v3、分组/尾列、legacy-wide、dense shift 及 readback；由于组合 OOC 的 TNS 和失败端点轻微退化且 WNS 仍为负，不进入生产 RTL。冻结 OOC 报告与日志在远端 `.work/mv_area_top3_redprep_parallel_20261002/xc7a200t/`、`.work/mv_area_top3_redprep_parallel_20261002.log`，候选组合脚本为 `.work/mv_area_top3_plus_mqr4_parallel_20261002.tcl`。

2026-10-02 PE pair-reduction + MQR1 sticky-prefix + MQR4 RED-precompute 组合 OOC（面积正向、接近时序门槛但仍拒绝合入）：为针对上一个组合候选的 PE→context-BRAM 写回关键路径，以已通过 Direct Array 差分的 `pe_pairreduce_candidate.sv` 替代 dtype-predecode PE，同时保留 MQR1 sticky-prefix 和 MQR4 RED 对齐预计算。远端完整 M/V OOC 为 **89,771 LUT、61,055 FF、53 RAMB36+17 RAMB18、345 DSP**；相对生产基线 94,032 LUT 减少 **4,261（−4.53%）**。层次 LUT 为 PE array 25,040、MQR1 requant 22,942、MQR4 controller 16,458。100 MHz WNS −0.038 ns、TNS −0.091 ns，仍有 3 个 setup 端点失败，故尚未达到正时序门槛，未改生产 RTL。最差路径已从 PE 内部转为 PE BRAM read→Scalar `accum_q`，24 级逻辑，其中 18 个 CARRY4；后续应检查该跨路径的累加/结果捕获边界，避免单纯加宽手写进位逻辑增加 LUT。候选 Tcl、报告和 DCP 位于远端 `.work/mv_area_focus_pairreduce_20261002/`，组合只使用隔离文件 `.work/pe_pairreduce_candidate.sv`、`.work/mqr1_sticky_prefix_20261002/matrix_pipeline_candidate.sv`、`.work/mqr1_sticky_prefix_20261002/mqr4_redprep_candidate.sv`，没有修改生产 RTL。

2026-10-02 Scalar 64-bit carry-select 累加候选（拒收）：为跟进 PE context BRAM→Scalar accumulator 的跨层关键路径，把 Scalar MAC 的 64-bit 加法拆为四段 16-bit carry-select，组合候选使用预计算的 carry-in=0/1 和段间 generate/propagate，不增加延迟或改变 II。独立 100,000 组随机向量差分测试通过。远端 XC7A200T 完整 M/V OOC（此轮隔离快照同时采用 PE pair-reduction、MQR1 sticky-prefix、MQR4 RED-precompute）为 **91,724 LUT、61,041 FF、53 RAMB36+17 RAMB18、345 DSP**；主要层次 `u_array` 26,379 LUT、MQR1 22,954 LUT、MQR4 controller 16,476 LUT。WNS **−2.129 ns**、TNS **−46.589 ns**、32 个 setup 失败端点。最差路径仍从 PE context BRAM 读口到 Scalar `accum_q`，28 级逻辑、17 个 CARRY4；该写法没有切断跨层累加路径，时序不达标，且缺少同一源快照下替换前的 A/B，因此拒收、不改生产 RTL，也不将它与此前 89,771 LUT 的候选作面积差分。100k 算术差分、OOC 利用率/层次/时序报告与 DCP 位于 `.work/mv_area_focus_pairreduce_20261002_scalar/`，隔离 RTL 为 `.work/mv_area_focus_pairreduce_20261002/scalar_carryselect_candidate.sv`。

2026-10-02 MQR1 M24 × PE pair-reduction × MQR4 RED-precompute 同源完整 M/V OOC A/B（面积改善、时序仍未通过）：在同一 RTL 快照中固定 PE pair-reduction、MQR4 RED-precompute 和其他全部文件，只把 MQR1 从通用 32-bit Q31 候选替换为隔离的 M24 候选。基线为 **93,272 LUT、60,128 FF、53 RAMB36+17 RAMB18、341 DSP**，WNS −0.038 ns、TNS −0.061 ns、3 个 setup 失败端点；M24 候选为 **92,346 LUT（−926，−0.99%）、59,895 FF、BRAM 不变、279 DSP（−62）**，WNS −0.048 ns、TNS −0.107 ns、仍为 3 个失败端点。层级对照中 MQR1 `u_requant_pipeline` 为 25,800→24,158 LUT（−1,642），但 PE array 为 25,983→26,480、MQR4 controller 为 16,160→16,678；跨层综合映射抵消了部分收益。候选关键路径仍在 MQR4 `weight_shift_q`→RED 对齐/scale 累加，数据路径 9.807 ns、29 级逻辑，布线占 57%。

该候选只对 `multiplier[6:0]==0` 且 `shift>=7` 的 M24 profile 数学等价；当前通用 MQR1 ABI 和编译器并未对所有调用保证该合同，且 100 MHz WNS 为负。因此结果仅用于定位和后续 profile/时序联合设计，不合入生产 RTL，也不能据此宣称达到 40k LUT。完整同源 A/B Tcl、日志和报告位于远端 `.work/mv_area_m24_pairreduce_redprep_20261002/`；本机 Tcl 为 `.work/mv_area_m24_pairreduce_redprep_20261002.tcl` 与 `_baseline.tcl`。

2026-10-03 A/B operand FIFO BRAM 化尝试（拒收）：把两个 1024-bit depth-2 FIFO 换成同步 BRAM payload、弹出时预取下一项。随机 FIFO/背压/满队列同拍替换和 Direct Array 回归通过，稳态吞吐未变；但远端同源码 M/V OOC 从 89,238 增至 89,521 LUT，FF 从 58,280 降至 56,243，BRAM tile 从 61.5 增至 90.5，DSP 仍为 281，100 MHz WNS 从 +0.067 降至 −0.326 ns。28 RAMB36+2 RAMB18 映射正常且 LUTRAM 为 0，但 LUT 和时序都退化，RTL 候选已撤回。详细对照及报告路径见《资源面积分析与压缩》7.13；面积主攻维持 PE 组合部分积/选择网络、MQR1 32-lane requant 和 MQR4 controller，Vector 不是优先对象。

2026-10-02 MQR1 分组 sticky-prefix 舍入候选（面积下降、时序退化，拒绝合入）：在隔离副本中以 8 组 8-bit 前缀 OR、组选择及局部掩码替换每 lane 的 64-bit 动态左移 sticky-window；保持 guard、RNE、饱和语义、MQR1 延迟和 32-lane 每拍吞吐。Icarus 对 shift=1..63、32 lane 共 2,016 个输入与独立定点参考结果逐项一致，含可表示的 ties-to-even 边界。使用远端同一源码树、相同 OOC Tcl/器件/10 ns 约束完成完整 Matrix/Vector A/B：baseline 为 **94,032 LUT、59,682 FF、53 RAMB36+17 RAMB18、341 DSP**，WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点；候选为 **91,385 LUT（−2,647，−2.8%）、59,650 FF、BRAM 不变、343 DSP**，WNS −0.948 ns、TNS −90.432 ns、289 个失败端点。MQR1 层级由 25,801 降至 22,081 LUT；PE array 层级为 25,923→26,191 LUT。最差路径仍在 MQR4，由 `wide_q` 经对齐/溢出算术到 `status_q`，27 级逻辑、数据延迟 10.530 ns，说明此 MQR1 改动没有解决全单元关键路径，且整体 WNS/TNS 进一步恶化，因此候选不进入生产 RTL。隔离源码、2,016 项测试和同源 OOC 报告位于 `.work/mqr1_group_prefix_20261002/`，远端日志在同目录 `ooc_{baseline,candidate}/vivado.log`。

2026-10-02 MQR4 64-bit absolute-magnitude grouped-prefix 候选（拒收）：针对 `wide_q→status_q` 路径，把负数绝对值中的 64-bit `~x+1` 进位链替换为 8×8-bit 分组前缀 OR 与按位条件翻转，不改状态数、延迟或吞吐。远端 Matrix MQR4 Verilator 回归通过，覆盖 v2/v3、dense shift、两行归约、N=17 和 legacy-wide readback。完整 Matrix/Vector OOC 的隔离候选为 **94,449 LUT、59,687 FF、53 RAMB36+17 RAMB18、341 DSP**；相对同源码基线 **94,032 LUT 增加 417（+0.44%）**。WNS −0.732→−0.751 ns，TNS −60.593→−47.113 ns，失败端点 302→223；最差路径转为 `common_shift_q→status_q`，路由延迟占 74.4%。尽管 TNS/失败端点减少，LUT 与 WNS 均退化且关键移位/状态路径仍未收敛，因此候选不进入生产 RTL。候选及报告位于 `.work/mqr4_prefix_abs_20261002/`，远端 Vivado 2024.2，器件 `xc7a200tfbg484-3`，10 ns、0.2 ns uncertainty。

2026-10-02 MQR1 激活和精确位宽收窄候选（面积下降、时序 WNS 持平，暂不合入）：Direct Array 对 INT8 激活的组和受 `K≤8191` 限制，精确范围为 `[-128K,127K]`，因此可用有符号 21 bit 表示；乘以 INT8 weight-zero-point 后用 29 bit 精确保存。基于参数化 MQR1 候选只在 Direct Array 实例采用 `ACTIVATION_SUM_BITS=21`，并将校正和收窄为 33 bit；默认 standalone 参数仍为 32 bit。加入的仿真范围断言在完整 Direct Array Verilator 回归中通过，覆盖 K=1280/4864、W4A8 分组、INT4/8/16 常规模式、尾块和 backpressure；Qwen grouped profile 的 `pe_active=pe_available`。远端完整 M/V OOC 对比 94,032 LUT/59,682 FF/341 DSP/53 RAMB36+17 RAMB18，候选为 **93,222 LUT（−810，−0.86%）/56,860 FF（−2,822）/281 DSP（−60）/BRAM 不变**。MQR1 层级由 25,801 降到 24,192 LUT；PE 阵列层级因跨层映射从 25,923 增至 26,550 LUT。WNS 保持 −0.732 ns，TNS −60.593→−51.125 ns，失败端点 302→222；关键路径仍为 PE dtype 到 context BRAM 写口。虽保持全吞吐且面积/时序统计总体向好，100 MHz WNS 仍未转正，故候选暂不进入生产 RTL。候选源、范围断言、回归日志及 OOC 报告位于 `.work/mqr1_activation_sum_narrow_20261002/`，远端 `ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mqr1_activation_sum_narrow_20261002/`。

2026-10-02 MQR1 Q35 商宽收窄候选（集成面积反增，拒收）：目标是利用最终饱和器只需 35-bit 有符号商的事实，将每 lane 的 64-bit 商寄存器收窄为 35-bit，并保存正/负溢出标志。第一种独立溢出探测引入了额外移位网络：模块 OOC 从 17,621 增到 19,155 LUT（+1,534），虽少 878 FF 且 WNS 改善，不采用。第二种复用现有 64-bit 商移位器，单模块 OOC 降至 17,090 LUT（−531），FF 少 864、WNS 不变。4,000 个连续向量、每向量 32 lane 的差分测试覆盖 shift 1–63、随机累加器/激活和/权重和/零点/prior，修正负商 bit34 判定后与基线逐 lane 一致。但完整 `npu_matrix_vector_engine` OOC 中该候选为 **89,367 LUT**，相对生产基线 **89,238 LUT 反增 129**；FF 减少 905，DSP/BRAM 不变，WNS 从 +0.067 降至 +0.054 ns。因此即使局部模块省 LUT，跨层映射仍抵消收益，候选不进入生产 RTL。报告在远端 `.work/requant_q35_ooc/`、`.work/mv_area_ooc_q35_shared_20261002/`；实验源和差分测试留在本机 `.work/requant_narrow_q35_candidate.sv`、`.work/tb_requant_q35_equiv.sv`。

2026-10-02 PE pair-reduction + MQR1 sticky-prefix/21-bit activation sum + MQR4 RED-precompute 组合复核（面积正向，时序未过，不合入）：在上一组 89,771 LUT 的完整 M/V OOC 组合基线上，把 Direct Array 限定范围内的 INT8 激活求和由 32 bit 缩窄至精确的 21 bit，并将零点校正和收窄为 33 bit；PE 数量、逻辑接口、每组四相位调度与吞吐不变。远端完整 `npu_matrix_vector_engine` OOC（Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz、0.2 ns uncertainty）得到 **89,222 LUT（−549，−0.61%）、58,247 FF（−2,808）、281 DSP（−64）、53 RAMB36+17 RAMB18**；LUT as Memory 为 0。层次报告中 MQR1 由 22,942 降至 21,495 LUT，MQR4 由 16,458 降至 16,137 LUT；PE 阵列因跨层映射由 25,040 增至 26,375 LUT，故总面积净省 549 LUT。完整 Direct Array Verilator 回归（含 panel gaps、类型/尾块/长 K/backpressure）通过。OOC `synth_design` 无 error/critical warning，`opt_design` 成功；DRC OOC 报告为器件属性、DSP pipelining 和 BRAM async-control 警告，无 DRC error。100 MHz WNS **仍为 −0.038 ns**，TNS −0.091→−0.060 ns，setup 失败端点 3→2；最差路径为 PE context BRAM 读出，经 PE `result_tile` 32-bit carry 链，再跨层进入 Scalar 64-bit `accum_q`，延迟 9.861 ns、24 个逻辑级（18 个 CARRY4），因此该候选虽满足面积方向且无吞吐损失，仍未满足正时序门槛，不改生产 RTL。下一步应处理 PE→Scalar 的跨层累加捕获边界，保持 II/PE 数不变，并针对 MQR4 的宽对齐/状态路径单独做同源 A/B。功能日志、综合脚本/候选源码及 `utilization.rpt`、`utilization_hier.rpt`、`timing.rpt`、`drc.rpt` 位于 `.work/mqr1_activation_sum_narrow_20261002/ooc_combo/`；远端 OOC 日志位于 `ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mqr1_activation_sum_narrow_20261002/ooc_combo/vivado.log`。

2026-10-02 PE/MQR1/MQR4/Scalar 组合候选与热点优先级：层次报告显示 PE array 为 **26,378 LUT（29.6%）**、MQR1 requant 为 **21,494 LUT（24.1%）**、MQR4 controller 为 **16,185 LUT（18.1%）**，三项占该 OOC 顶层 LUT 的 **71.8%**；Vector engine 仅 3,057 LUT（3.4%）。`npu_matrix_base_mul4` 每个叶实例通常只有 0–16 LUT，主要成本在 PE 的多位宽重组/归约及周边选择网络，而非 4×4 乘法器本身。PE array 层级还包含 A/B 两个 1024-bit、depth-2 双缓冲 FIFO（合计 4,442 LUT、4,118 FF）；它们保证并行输入，不可通过缩深度或把资源转成大 LUTRAM 消减面积。

把 Scalar PE 响应捕获后移一拍并由提交状态更新累加器后，PE pair-reduction、MQR1 signed sticky-prefix/21-bit activation sum 和 MQR4 RED-precompute 的完整 M/V 隔离 OOC 组合为 **89,238 LUT、58,280 FF、281 DSP、53 RAMB36+17 RAMB18**；相对 94,032 LUT 基线减少 4,794 LUT（−5.1%），PE 数及 Direct Array 吞吐接口不变。层级面积为 PE array 26,378、MQR1 21,494、MQR4 16,185 LUT。100 MHz setup WNS **+0.067 ns**、TNS 0、setup failing endpoints 0；hold 最差 −0.011 ns、16 个 hold 端点仍需实现阶段处理。该结果是 OOC `synth_design`+`opt_design`，不是布局布线或全 SoC 时序通过。报告在 `.work/pe_scalar_pipeline_20261002/ooc/`。当前工作树已应用该候选；本机 Direct Array、MQR1、MQR4 engine 和 Matrix stream 回归均通过。Matrix stream 12 项任务全部完成，task gap=0、L1 request wait=0；其 `shared_mac_duty_x1000=68` 是混合 Scalar/Direct 合成 testbench 的窗口统计，未启用 DDR timing，不能作为 Qwen/SoC PE 利用率结论。随后远端源码 SHA-256 与本机一致，并在远端以 Vivado 2024.2 对生产 RTL 重跑完整 `npu_matrix_vector_engine` OOC；结果仍为 **89,238 LUT、58,280 FF、281 DSP、53 RAMB36+17 RAMB18**，LUTRAM 为 0，setup WNS **+0.067 ns**、TNS 0、setup failing endpoints 0，hold 仍有 16 个轻微失败端点。远端报告位于 `.work/mv_area_ooc_current_20261002/`。远端缺少 Icarus Verilog，故 RTL 仿真仍依据本机 Direct Array、MQR1、MQR4 engine 和 Matrix stream 回归结果。该组合距 40,000 LUT 目标仍差 49,238 LUT，后续应继续压缩 PE 阵列自身及其接口选择逻辑。

2026-10-03 PE / MQR1 / MQR4 底层化 A/B：PE 将动态多层格式 case 与循环 part-select 改为一次模式译码、常量 nibble 切片和 one-hot 掩码；16 个 4×4 乘法叶、不同 dtype 的 MAC 并行度与流水边界均不变。远端 XC7A200T 完整 M/V OOC 从 **89,238 LUT / 58,280 FF / 281 DSP** 降至 **89,047 LUT / 58,250 FF / 281 DSP**（−191 LUT，−0.21%；BRAM 53 RAMB36+17 RAMB18 不变）；`u_array` 从 26,378 降至 26,240 LUT。setup WNS 保持 **+0.067 ns**、0 个 setup 失败端点；WHS/TNS 与基线相同（−0.011/−0.171 ns，16 个 hold 端点），OOC DRC 0 error。PE 400,000-cycle packed test 与完整 Direct Array 覆盖测试通过。该小幅但确定的 LUT 收益保留并提交。

同轮 MQR1 试验把 33/40-bit corrected 值的两路范围比较改成符号扩展一致性判断。按实际 `ACTIVATION_SUM_BITS=21` 的远端 OOC，LUT **16,113→16,281（+168）**，FF 16,855→16,319，DSP 均为 257，WNS +2.414→+3.013 ns；虽然减少 FF 且改善 WNS，但 LUT 增加，故拒收并恢复原 RTL。MQR4 试验把 L1 请求地址/数据/写掩码的优先级选择改为 one-hot 掩码 OR；完整 MQR4 v2/v3 engine 仿真通过，但 controller OOC LUT **15,346→15,733（+387）**，FF 10,048→10,045，DSP 16 不变，WNS +0.407→+0.618 ns，故同样拒收。实验 RTL 与同配置 Vivado 2024.2 报告保存在远端 `.work/mqr1_signext_20261003/out21/`、`.work/mqr4_onehot_mux_20261003/out/`；只有 PE 选择逻辑进入生产 RTL。

2026-10-03 MQR4 output-scale 127 阈值扫描底层化候选（面积显著下降、时序恶化，拒收）：`npu_matrix_mqr4_summary_reduce` 原先对 0–126 每个输出 shift 比较一次 `max_abs_q <= 32767<<shift`，再选最小合法 shift。隔离候选改为 16×8 分层最高位编码，令初始 shift=`max(0, highest_bit-14)`，并并行检测最高位起 15 个连续 1 且其下低位非零的边界条件，以决定是否再加 1；未改变 INT16 输出上限及 scale exponent 语义。Icarus 差分覆盖 0、所有单比特位置、各个 32767 左移阈值及相邻值和 10,000 组随机 128-bit 输入，输出 shift/scale 与原模块一致。远端 Vivado 2024.2、`xc7a200tfbg484-3`、10 ns OOC：summary-reduce 从 **9,396 LUT 降至 2,800 LUT（−70.2%）**，140 FF 不变、无 BRAM/DSP；但 WNS 从 **−1.197 ns 恶化至 −1.843 ns**，TNS −294.768→−395.024 ns。最差路径仍是 `row_shift_q` 到 `max_abs_q` 更新，候选数据延迟 11.425 ns/41 级；新编码对 `max_abs_q` 的额外扇出也扩大了该路径。功能正确和局部面积收益不足以抵消时序退化，候选不进入生产 RTL。差分测试与 Vivado 报告保存在 `.work/mqr4_summary_lzc_20261003/`，远端 OOC 日志/报告位于同名目录。

2026-10-03 PE→MQR1→MQR4 底层运算 A/B 补充：PE 的模式译码与常量 nibble 切片已在本轮之前以 `26699c4` 合入，完整 M/V OOC 减少 191 LUT 且 WNS +0.067 ns 不变。MQR1 候选把 `−zb×activation_sum + group_size×za×zb` 因式分解为 `zb×(group_size×za−activation_sum)`，32-lane/cycle 接口与七级输出流水保持；1,000 个随机向量、每向量 32 lane 的候选/基线并行逐位比较通过。按最新 PE RTL 的完整 M/V OOC 基线 **89,047 LUT / 58,250 FF / 281 DSP / WNS +0.067 ns**，MQR1 因式分解候选为 **89,347 LUT（+300）/58,213 FF/249 DSP/WNS +0.050 ns**；MQR1 局部为 21,494→21,444 LUT（−50）。默认 32-bit 与生产 21-bit activation-sum 参数都通过 1,000 向量差分。总 LUT 反增，候选拒收。MQR4 scale 候选将 Q31 的 24-bit 有效尾数从串行 byte-reuse 改为双 `32×24` limb 乘法流水；完整 MQR4 engine Verilator 回归通过。相同最新 PE RTL 的完整 M/V OOC 为 **87,873 LUT（−1,174）/57,670 FF/289 DSP（+8）**，但 WNS 降至 **−0.618 ns**、TNS −31.179 ns、88 个 setup 失败端点，最差路径在 MQR4 descriptor 到 L1 bypass-cache 请求控制链。候选节省 LUT 并缩短 scale 服务，但没有满足正时序门槛，故不合入。MQR1 差分与候选保存在 `.work/tb_mqr1_factored_differential.sv`、`.work/npu_matrix_requant_pipeline_factored_candidate.sv`；MQR4 A/B 综合与回归位于远端 `.work/mv_mqr{1_factor,mqr4_parallel_scale}_current_20261003/`。这组实验表明后续应保留 PE 写法，MQR1 需寻找真正减少 LUT 的零点校正/舍入结构，MQR4 则需先缩短 descriptor 到 L1 请求的扇出路径，再复核其面积候选。

2026-10-03 MQR4 scale 与 descriptor 控制联合底层化（合入）：在每次接受 MQR4 命令时同步捕获 executor 所需字段，descriptor 合法性检查仍读取原始 descriptor；将旧的 24-bit Q31 mantissa byte-serial 乘法改为双 `32×24` limb 乘法，并保留精确的 `M24<<7` 数值、符号、窄/宽输入合同及四 lane 接口。完整 MQR4 v2/v3/v4 engine、group pipeline、profile stream Verilator 回归通过。远端 Vivado 2024.2、器件 `xc7a200tfbg484-3`、100 MHz OOC 与当前 PE/MQR1 基线同源比较：完整 M/V 为 **89,047→87,939 LUT（−1,108，−1.24%）**、FF **58,250→58,194**、DSP **281→289**，BRAM **53 RAMB36+17 RAMB18** 不变、LUTRAM 为 0；setup WNS **+0.067→+0.213 ns**，TNS 0、setup 失败端点 0。hold 仍为 −0.011 ns/16 端点，和基线相同。descriptor 到 L1 bypass-cache 请求路径不再是最差路径，当前最差 setup 路径为 MQR4 `common_shift_q→accum_error_q`。这是 OOC `synth_design`+`opt_design` 结果，不代表布局布线或全 SoC 时序通过。报告及 engine 日志位于远端 `.work/mv_mqr4_desc_capture_current_20261003/`、`.work/mqr4_promoted_rtl_20261003/`。


2026-10-03 PE/MQR1/MQR4 底层化复核（仅 PE 索引窄化合入）：将可重构阵列每个 PE 的索引从 32-bit `integer` 改成 4-bit `logic`，用 PE 常量编号和拼接直接生成 4×4、2×8、elementwise 拓扑地址，去掉 `/`、`%`、乘法和宽度扩展；PE 数、乘法器、相位调度、并行度及周期不变。远端 Vivado 2024.2、`xc7a200tfbg484-3`、完整 `npu_matrix_vector_engine`、100 MHz OOC（`synth_design`+`opt_design`）从当前基线 **87,939 LUT / 58,194 FF / 289 DSP / 53 RAMB36+17 RAMB18** 降为 **87,421 LUT / 58,170 FF / 289 DSP / BRAM 不变**，少 **518 LUT（0.59%）**；setup WNS 保持 **+0.213 ns**、TNS 0、setup 失败端点 0，hold 仍为 −0.011 ns/16 端点，OOC DRC 0 error。远端 Verilator 使用候选 PE 索引完成完整 Direct Array 回归（W4A4/W4A8、INT8/16、grouped requant、长 K、尾块、backpressure、panel gaps），全部通过。

同时验证了两个不合入候选：MQR1 将 64-bit sticky 前缀 OR 改成 byte-any 前缀并按 shift 选择局部字节，远端逐位差分 320 cycles/269 responses 通过，完整 M/V OOC 为 87,255 LUT（−684），但 setup WNS −0.100 ns，拒收；PE+MQR1 组合为 86,760 LUT（−1,179），WNS 仍 −0.100 ns。MQR4 将符号绝对值乘法换成 signed-high/unsigned-low limb 乘法后，PE+MQR1+MQR4 组合达到 86,415 LUT（−1,524），但 WNS −0.262 ns，关键路径落在 MQR4 `common_shift_q→accum_error_q`，拒收。故生产 RTL 只保留 PE 索引窄化，MQR1/MQR4 算术候选留在 `.work/area_lowering_20261003/` 作为失败实验。另修正 MQR4 scale 单元测试中已过期的固定延迟断言：当前窄、宽输入都为 4 cycles；远端当前实现 1,013 个边界/随机样例通过。该 OOC 结果不等同于全 SoC 布局布线时序。

2026-10-03 MQR1 sticky 归约与 MQR4 L1 请求选择联合优化（合入）：MQR1 将 64-bit sticky 前缀链改为 7 个字节非零标志的前缀，再按舍入 shift 选择当前字节与局部低位；最高字节前缀显式覆盖低 7 个字节。MQR4 将 L1 请求地址/数据/byte-enable 的状态优先 mux 改为互斥状态译码和 masked-OR，缩短宽请求 payload 的选择链。两处不改变指令、运算结果、lane 并行度或吞吐。MQR1 对照基线的定向随机测试将零点校正和输出偏移设为零，避免饱和掩盖舍入差异；覆盖 shift 1–63，共 320 cycles、269 个有效响应，结果逐位一致。最终生产源的完整 MQR4 engine Verilator 回归通过 v2/v3/v4 路径，包含宽累加、两行累加归约、长短列及 readback。远端 Vivado 2024.2、`xc7a200tfbg484-3`、当前完整 `npu_matrix_vector_engine`、100 MHz OOC（`synth_design`+`opt_design`）：Matrix/Vector 从 **87,421 LUT / 58,170 FF / 289 DSP** 降到 **85,905 LUT / 57,161 FF / 289 DSP**，减少 **1,516 LUT（1.73%）**；BRAM 保持 **53 RAMB36+17 RAMB18**，LUTRAM 为 0。setup WNS **+0.213→+0.115 ns**、TNS 0、setup 失败端点 0；hold 为 −0.011 ns/16 端点。综合/opt_design 成功，DRC 0 error。单独 MQR1 sticky 候选虽更省面积但 WNS 为负，因此只合入与 MQR4 one-hot 请求选择联合后仍满足正 setup 时序的版本。远端结果位于 `.work/area_lowering_20261003/ooc_current_production_synced/`，差分测试与 MQR4 引擎回归日志位于 `.work/area_lowering_20261003/`。这是 OOC 综合结果，不代表布局布线或全 SoC 时序验收。

2026-10-03 PE 4×4 动态符号修正候选（拒收）：尝试将动态有符号 4×4 乘法改成一个无符号 `a*b`，再按 `a_signed·a[3]`、`b_signed·b[3]` 从乘积高半部减去窄符号修正；模 256 数值等价，因为交叉项是 256 的倍数。`make -C rtl/engines base-mul outer-pe-packed matrix-direct-array` 全部通过，base-mul 覆盖 1,024 个符号/操作数组合，PE packed test 覆盖 400,000 cycles，Direct Array 覆盖 W4A4/W4A8、INT8/INT16、分组量化及长 K。远端 Vivado 2024.2、`xc7a200tfbg484-3`、10 ns PE OOC：基线 1,047 LUT / 227 FF、WNS +1.325 ns；候选 1,113 LUT / 227 FF、WNS +1.061 ns。候选多 66 LUT（+6.3%），故仅恢复 `npu_matrix_base_mul4.sv` 到生产写法，不合入。基线与候选报告在远端 `.work/area_base_mul_signed_correction_20261003/{baseline,candidate}/`。

2026-10-03 PE nibble 选择 mux-tree 候选（拒收）：在当前生产 PE 的 dtype 预译码与常量 nibble 切片上，尝试把 16 个 4×4 叶的 one-hot AND/OR 操作数选择改写成显式 `case`/优先 mux，以验证更直接的综合表达是否能减少重复掩码。`make -C rtl/engines base-mul outer-pe-packed` 通过，覆盖 1,024 组叶乘积输入和 400,000-cycle packed PE 向量。远端 Vivado 2024.2、`xc7a200tfbg484-3`、同一 `probe_outer_pe.tcl` OOC：one-hot 基线 **1,047 LUT / 227 FF，WNS +1.325 ns**；显式 mux 候选 **1,086 LUT / 227 FF，WNS +1.262 ns**。候选增加 39 LUT，故恢复 one-hot 写法。该探针将 context 读地址绑定到单一 context，只用于组合 PE 候选筛选；不把其 LUT 数外推至完整阵列。日志及快照位于远端 `/dev/shm/pe_area_ab/{baseline,candidate,case_mux}/`。

2026-10-03 MQR4 激活 group-sum 收窄候选（拒收）：W4A8 每组 K=128 个有符号 A8 值的和可由 signed15 精确表示；候选将 MQR4 activation-sum cache 从 64×32 收窄为 64×15，并将每个 8-byte beat 的平衡求和拆成 9/10/11-bit 层级。MQR4 完整 engine Verilator 回归通过，controller OOC 从 **14,510 LUT / 9,986 FF / 1 RAMB18 / 24 DSP、WNS −0.322 ns** 降至 **14,211 LUT / 9,858 FF / 0 RAMB18 / 20 DSP、WNS +0.678 ns**。但同源完整 Matrix/Vector OOC 出现反转：基线 **85,905 LUT / 57,161 FF / 53 RAMB36+17 RAMB18 / 289 DSP、setup WNS +0.115 ns**；候选 **86,296 LUT / 57,124 FF / 53 RAMB36+16 RAMB18 / 285 DSP、setup WNS −0.026 ns**，并将 960-bit cache 映射成 15 个 RAM64X1S。顶层净增 **391 LUT**、setup 转负，故不合入；controller 局部 LUT 收益不能外推为完整引擎收益。远端报告位于 `.work/mqr4_act_sum_fullmv_ooc/`，隔离候选源码位于 `.work/mqr4_act_sum_narrow_ooc/`。

2026-10-03 MQR4 执行描述符寄存器精确收窄（合入）：保持原 2048-bit descriptor 与 validator 接口不变，只将验证后用于执行的副本按 descriptor 已证明的范围收窄：N/tile base 20 bit、K 13 bit、tile columns 5 bit、rows 3 bit、summary tile count 15 bit；profile entry count 由 11 bit 收到 10 bit。MQR4 对 summary 元数据的 tile-cols/tile-base 仍按 ABI 的高 32/低 32 位写入，显式补零，避免窄化后拼接位置改变。远端 `make -C rtl/engines matrix-mqr4-exec` 通过，覆盖 v2/v3/v4、单列尾块、两行 batch、宽累加、dense shift 和 legacy-wide readback。Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz 完整 `npu_matrix_vector_engine` OOC：相对当前生产基线 85,905 LUT / 57,161 FF / 289 DSP / 53 RAMB36+17 RAMB18，候选为 **85,800 LUT（−105，−0.12%）/57,000 FF（−161）/289 DSP/BRAM 不变**，LUTRAM 仍为 0；setup WNS **+0.115→+0.026 ns**、TNS 0、setup 失败端点 0。hold 为 −0.011 ns/16 端点，与基线持平。综合/opt_design 成功，DRC 无 error；报告仍有器件配置、DSP pipeline 与 BRAM 异步控制类 warning。该结果为 OOC `synth_design`+`opt_design`，不等同于布局布线或全 SoC 时序。完整报告保存在 `.work/mqr4_desc_narrow_20261003/ooc_full/`，controller OOC A/B 在 `.work/mqr4_desc_narrow_20261003/ooc_controller/`。

2026-10-03 Matrix W4A4 支持裁剪 OOC 评估（未合入）：隔离候选在 Direct controller 拒绝 A4×W4 descriptor，并从 PE 移除 W4A4 专用叶选择、四路 signed16 部分和贡献及输出归并；W4A8 所需共享 4×4 乘法叶、packed INT4 权重/输出和 Vector INT4 未裁剪。以当前完整 `npu_matrix_vector_engine`、Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz、相同 `synth_design`+`opt_design` OOC 对照，基线 **85,800 LUT / 57,000 FF / 289 DSP / 53 RAMB36+17 RAMB18**，候选 **84,390 LUT / 55,951 FF / 289 DSP / BRAM 不变**，减少 **1,410 LUT（1.64%）**、1,049 FF；LUTRAM 仍为 0。setup WNS **+0.026→+0.143 ns**、setup 失败端点均为 0，hold 仍为 −0.011 ns/16 端点。隔离候选 PE 的 400,000-cycle Verilator 回归覆盖 W4A8、W6A8、INT8、INT16，通过；该回归刻意不包含已裁掉的 W4A4，全 Direct Array/编译器/CModel/SoC 兼容性未验。裁剪能带来可测但有限的面积收益，同时移除 W4A4 的 64 MAC/cycle 能力，因此不进入生产 RTL；保留作面积取舍依据。候选源、Tcl、综合报告和 PE 回归位于 `.work/w4a4_prune_20261003/`，远端原始综合报告位于 `ua437-tcp-relay:/dev/shm/w4a4_prune_20261003/full_candidate/`。

2026-10-03 MQR1 quotient 暂存收窄（合入）：将每 lane 的 64-bit quotient 寄存器改为 35-bit 低位、符号和溢出标志；溢出判定保持原 signed-35 饱和语义，舍入仍在同一级、逐周期吞吐和接口延迟不变。逐周期参考差分 **5,012 cycles / 3,906 个有效响应**逐位通过；完整 Direct Array 回归通过，含 W4A4/W4A8、INT8/INT16、多组 K、尾块、长 K 与 PE 活跃周期计数（测试中 `pe_active=pe_available`）。以当前生产 RTL 的同一 `npu_matrix_vector_engine` OOC、Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz 与相同 `synth_design`+`opt_design` 对照：基线 **85,800 LUT / 57,000 FF / 289 DSP / 53 RAMB36+17 RAMB18**，候选 **85,297 LUT / 56,169 FF / 289 DSP / BRAM 不变**；减少 **503 LUT（0.59%）**与 831 FF，LUTRAM 不增加。Setup WNS **+0.026→+0.025 ns**，两者 TNS 为 0 且 setup 失败端点为 0；hold 报告两者均为 −0.011 ns、16 个端点，不因候选变化。OOC 结果证明 100 MHz setup slack 保持正值，但余量仅 25 ps；全 SoC 综合仍在运行，未据此宣称 FPGA 全 SoC 已通过。报告和可执行回归位于远端 `/dev/shm/mqr1_quotient_compress_current_20261003/{baseline,candidate}/` 与 `/dev/shm/mqr1_quotient_compress_20261003/`。

2026-10-04 Complex 大型归约缓存改 BRAM OOC 候选（面积正向、时序拒收）：将 sliced INT16 RMSNorm 的 4K×32 源缓存改用同步单读单写 RAM，避免异步数组综合成 LUTRAM；同时把每 beat 的四 lane RMS max/sumsq 归约改成平衡树。远端 Complex OOC（Vivado 2024.2、`xc7a200tfbg484-3`、120 MHz、`synth_design`+`opt_design`）相对同日旧结构从 **77,088 LUT / 3,298 LUTRAM / 8 RAMB36 / 45,053 FF** 降到 **73,858 LUT / 482 LUTRAM / 12 RAMB36 / 45,039 FF**，减少 **3,230 LUT**，其中 4 个 RAMB36 承载 4K×32 源缓存。功能回归 `make -C rtl/engines complex` 通过。但 setup WNS 仅从 **−5.598 ns 改善到 −5.171 ns**，仍有 656 个失败端点，故不能作为满足时序的生产优化提交；最差路径转至 FP32→INT8 量化和输出 FIFO 写入。尝试在该边界增加结果寄存级后面积升至 **74,419 LUT（+561）**，WNS 为 **−5.078 ns**，改进不足且面积反增，已撤销该尝试。OOC 报告保存在远端 `/dev/shm/complex_ooc_pipe5_20261004/`（BRAM 映射候选）与 `/dev/shm/complex_ooc_pipe6_20261004/`（额外流水的拒收候选）。

2026-10-04 Complex Softmax/PV 存储与 A8 RNE 后续 OOC（面积正向、120 MHz 时序仍拒收）：在四组 16×32 synchronous BRAM 中缓存 PV lane 向量，替换 64×32 lane-number 寄存器阵列，并将 QMul 输入预先寄存；随后把 FP32→INT8 RNE 改成按 FP32 指数范围选择的窄 8-bit guard/sticky 舍入，避免 32-bit 可变移位和宽 remainder 比较。远端 `make -C rtl/engines complex` 通过；分指数随机模型覆盖 768,000 个 binary32 bit pattern 和舍入/饱和边界。Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns、`synth_design`+`opt_design`：相对 2026-10-04 Complex 基线 **73,858 LUT / 45,039 FF / 12 RAMB36 / 482 LUTRAM / 100 DSP、WNS −5.206 ns**，最终候选为 **64,954 LUT（−8,904，−12.1%）/ 41,331 FF（−3,708）/ 12 RAMB36 / 578 LUTRAM / 100 DSP**，setup WNS **−3.241 ns**、261 个失败端点，hold WNS −0.076 ns、328 个失败端点。面积下降明显且 slack 有改善，但仍不能满足 120 MHz。关键路径已由 A8 转换迁移到在线 Softmax/PV bank 地址/归约控制（`dst_base_q` 至 `chunk_max_q` CE，20 级逻辑、11.121 ns 数据延迟，路由估计占 66.9%）；需优化地址/控制扇出或将比较控制分级，并重验任务周期后才能接受。`npu_complex_quant_stream` 的 QMul 预流水曾导致 QADD/QMUL/REQUANT 任务总周期分别增加 96/32/32 拍（256 元素），每个 8 元素块约增加 1 拍；虽保持 lane pipeline 每拍接收，端到端任务吞吐有回退，不能据此宣称整体性能不变。报告与 DCP 位于远端 `.work/complex_area_compact_rne_20261004/`，前序 RAM 与 QMul OOC 分别位于 `.work/complex_area_lane_ram_pipe_20261004/` 和 `.work/complex_area_qmul_pipe_20261004/`。该候选仅作实验，不作为时序验收或正式通过结果。

2026-10-04 MQR4 累加关键路径寄存拆分（面积目标拒收、时序局部改善）：当前完整 Matrix/Vector 120 MHz OOC 基线 **85,109 LUT / 58,206 FF / 53 RAMB36+17 RAMB18 / 225 DSP**，setup WNS **−1.330 ns**、TNS −279.815 ns、1,661 个失败端点；关键路径为 `common_shift_q` 经过 MQR4 乘积对齐、累加与溢出检测。候选在乘法结果后暂存对齐乘积，再单独执行累加，保留四个并行 scale lane；MQR4 engine 回归覆盖 v2/v3/v4、双行 reduce、dense shift 与 legacy-wide readback，通过。完整 M/V OOC 变为 **85,161 LUT（+52）/58,449 FF（+243）/BRAM、DSP 不变**，WNS **−1.307 ns**、TNS −243.018 ns、1,610 个失败端点。MQR4 原关键路径已移除，但总引擎 slack 只改善 23 ps，瓶颈转到 Direct controller 到 8-entry L1 bypass-cache 更新路径（高扇出、路由占主导）。该改动没有面积收益，且当前 OOC 仍未达 120 MHz，因此不作为面积优化合入；后续应先处理 bypass-cache 更新控制并评估整条矩阵通路，而不是继续增加累加寄存器。报告位于远端 `.work/mv_area_current_20261004/` 与 `.work/mv_area_accpost_pipe_20261004/`。

### 2026-10-04：W4A4 移除与 4×8 物理乘法叶 OOC 候选（暂不验收）

在 `xc7a200tfbg484-3` 上远端运行 Matrix/Vector OOC（Vivado 2024.2，8.333 ns 约束，`synth_design`+`opt_design`）。4×8 候选报告：**82,140 Slice LUT、57,298 FF、61.5 BRAM tile、225 DSP**；setup WNS **−0.474 ns**，85 个失败端点。对照 2026-10-04 W4A4-disabled/4×4 参考的 82,394 LUT，LUT 仅减少 254（约 **0.3%**），FF 减少 218（57,516→57,298），但 WNS 退化 202 ps（−0.272→−0.474 ns）。因此这次映射没有达到可接受的面积收敛幅度，且时序更差；不能作为已验收的正向面积优化或据此提交。报告位于远端 `.work/mv_area_4x8_min_20261004/{utilization.rpt,timing.rpt,paths.rpt}`；参考位于 `.work/mv_area_no_w4a4_20261004/`。随后又清除了 Direct 控制器中已不可达的 INT4 activation 缓存/求和分支，因此上述数字对应分支清理前的候选快照，不能代表当前工作树；远端复测待网络恢复后补做。下一步需针对 4×8 选择/符号扩展 mux 与部分积压缩树继续优化，并用同一 Vivado flow 重测。

### 2026-10-04：W4A4 移除与 4×8 物理乘法叶最终快照 OOC（时序未通过）

对清除 Direct INT4 activation 死分支后的当前 RTL，在 `xc7a200tfbg484-3`、Vivado 2024.2、8.333 ns（120 MHz）约束下完成 `synth_design`+`opt_design`。Matrix/Vector OOC 为 **80,998 LUT / 57,231 FF / 53 RAMB36+17 RAMB18 / 225 DSP**，LUTRAM 为 0；setup WNS **−0.765 ns**、TNS −105.155 ns、211 个失败端点，hold WHS −0.046 ns、32 个失败端点。最差 setup 路径从 MQR4 descriptor K 经 tile 地址/边界算术、fault/hold-address 更新到 L1 hold 地址寄存器，16 级逻辑、估算数据延迟 8.822 ns。该数值对应最终清理快照；上一条 82,140 LUT / −0.474 ns 是死分支清理前候选，不能直接作为同源 A/B。当前快照未满足 120 MHz，且没有匹配的最终基线，因此不宣称面积优化收益，也不作为已验收 FPGA 实现。报告和 DCP 位于远端 `/media/proj_tmp/Transformer_NPU/.work/mv_area_4x8_clean_20261004/`。

### 2026-10-04：Matrix/Vector 与 Complex 当前 OOC 面积分布复核

按当前最终 RTL 的同器件 OOC 层次报告复核，Matrix/Vector 为 **80,998 LUT**、Complex compact-RNE 为 **64,954 LUT**；两者合计 **145,952 LUT**，尚未计 SoC CPU、互连和外设，已高于 XC7A200T 约 133.8k LUT 的器件总量。Matrix Engine 自身为 74,895 LUT，Direct Array Engine 为 55,583 LUT（全模块 68.62%）。Direct Array 的 controller 子树为 27,193 LUT，其中 controller 本体 6,931、MQR1 requant pipeline 20,262；datapath 子树为 28,374 LUT，其中 datapath 本体 6,189、PE array 22,097。PE array 占 Matrix/Vector 总量 27.28%、datapath 子树 77.88%，四个物理 PE 各约 4.6k LUT。另有 Scalar datapath 2,221 LUT、Vector controller 2,061 LUT、Vector datapath 869 LUT。父子层次不可重复相加。

### 2026-10-05：MQR1 行重量化通路减半（OOC 面积正向，时序仍待收敛）

Matrix Direct 控制器已限制所有重量化 descriptor 为 W4A8、M=1、compact-C，输出恰为一个 16 列向量；控制器原来却实例化 32-lane MQR1。将 Direct MQR1 实例收窄为 16 lane，保留同一周期的完整 16 列结果通路，不改变 PE 数量或非重量化矩阵路径。Direct Array 回归通过：W4A8 requant、累加、compact MQR2/MQR3、分组 profile K=256/896/1024/1280/4864，以及 INT8/INT16 与不同矩阵形状均通过；Qwen down projection K=4864 的分组测试为 3,547 cycles，`pe_active=pe_available=9728`，与改动前测试周期一致。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns OOC 比较：Matrix/Vector 从 80,860 降至 **73,917 LUT（−6,943，−8.6%）**，FF 从 57,236 降至 52,753，DSP 从 225 降至 129；MQR1 层级从 20,262 降至 **12,190 LUT（−8,072）**。setup WNS 从 −0.730 ns 改善至 **−0.515 ns**，TNS 从 −103.078 ns 改善至 −43.260 ns，但仍有 155 个 setup 失败端点；hold WNS −0.046 ns、32 个失败端点。因此本次是面积和时序方向均正向的候选，尚未满足 120 MHz FPGA 时序验收。

与当前 Complex OOC 65,066 LUT 相加，Matrix/Vector + Complex 的独立 OOC 估算为 **138,983 LUT**，距离 80,000 LUT 目标仍差 58,983 LUT；独立 OOC 相加不代表全 SoC flatten 结果。报告位于远端 `.work/matrix_complex_80k_20261005/mv_requant16/`。下一步继续压缩控制器/MQR4 与 Complex 的高占用通路，并保持以同一 Vivado OOC 和代表性算子周期回归做门禁。

Complex OOC 的主要直接子模块为：controller 17,313 LUT（26.65%）、Online Softmax/PV 7,801（12.01%）、dynamic A8 stream 4,481（6.90%）、RMS/A8 stream 3,940（6.07%）、quant stream 3,495（5.38%）、mixed-FMA stream 5,348（8.23%），另有两条 mixed-FMA lane 各 4,947（各 7.62%）；FP32 MAC stream 1,728、RoPE stream 1,431、FP32 sum stream 686、FP16 sum stream 634、INT8 argmax 542 LUT。Complex 同一 OOC 的 setup WNS 为 −3.241 ns，Matrix/Vector 当前 120 MHz OOC setup WNS 为 −0.765 ns；因此当前生产快照尚未通过 120 MHz，面积候选必须同时解决时序，不能仅凭局部 LUT 下降合入。Matrix/Vector 报告位于远端 `.work/mv_area_4x8_clean_20261004/`，Complex 报告位于 `.work/complex_area_compact_rne_20261004/`。

### 2026-10-04：Matrix/Vector 与 Complex 独立 OOC 复核（当前层级面积基线）

在远端以 Vivado 2024.2 分别综合 `npu_matrix_vector_engine` 与 `npu_complex_engine`，目标器件
`xc7a200tfbg484-3`，8.333 ns 时钟约束，报告取 `synth_design` 和 `opt_design` 后层级。Matrix/Vector
为 **80,998 LUT、57,231 FF、53 RAMB36+17 RAMB18、225 DSP、0 LUTRAM**；setup WNS −0.765 ns、TNS
−105.155 ns，211 个失败端点。Direct Array 子树 55,583 LUT，占顶层 68.62%；其中 PE array 为
22,097 LUT（顶层 27.28%），Direct controller 子树 27,193 LUT（顶层 33.57%），内含
`npu_matrix_requant_pipeline` 20,262 LUT（顶层 25.02%）。MQR4 controller 子树为 14,788 LUT
（顶层 18.26%）。这些值按父子层级报告，父项已包含子项，不能相加。

Complex 为 **64,929 LUT、41,649 FF、12 RAMB36、100 DSP**，其中 LUTRAM 578；setup WNS −0.790 ns、
TNS −32.376 ns，263 个失败端点。直接子模块面积靠前的是 controller 17,283 LUT（26.62%）、
Online Softmax/PV 7,768（11.96%）、mixed-FMA stream 5,283（8.14%）、dynamic A8 stream 4,499
（6.93%）、RMS/A8 stream 3,886（5.98%）和 quant stream 3,494（5.38%）。Matrix/Vector 与 Complex
OOC 合计 145,927 LUT，已超过 XC7A200T 标称约 133.8k LUT，且尚未加入 CPU、互连和外设；因此面积
主攻应先落在 MQR1 requant、PE array、Complex controller 与 Softmax/PV 的结构优化。两个 OOC 的
WNS 都是负值，当前综合不满足 120 MHz；这轮没有改变 RTL 面积，不记录面积收益。报告与 DCP：
远端 `.work/area_recheck_20261004/{mv,complex}/`。

### 7.26 Complex Softmax/PV 复用全局 FMA lane（2026-10-05，面积正向但时序拒收）

尝试把 `ONLINE_SOFTMAX_PV` 内的四条 32-bit 向量 FMA 改接 Complex 全局 lane 0–3，目标是移除 Online 子模块重复实例化的乘加流水。独立 Online Softmax/PV 与完整 Complex engine Verilator 回归通过；完整 Complex OOC 同源 A/B 使用远端 Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns 约束，基线（本地四 lane）为 **65,066 LUT / 41,677 FF / 12 RAMB36 / 100 DSP**，共享候选为 **62,533 LUT（−2,533，−3.9%）/ 39,202 FF / 12 RAMB36 / 92 DSP**。LUTRAM 均为 578。

面积下降没有通过时序门禁：setup WNS 从 **−0.813 ns 恶化至 −1.012 ns**，TNS 从 −27.179 ns 恶化至 −100.469 ns，失败端点从 84 增至 255；WHS 均为 −0.076 ns。最差路径仍在 Online PV buffer/read-kind 控制，逻辑深度从 12 增至 14 级。当前 SoC 生产实例因此恢复为本地 FMA lane，共享模式保留为实验接口，不计为已接受优化、不提交该面积候选。候选与基线 OOC 报告、DCP、层级利用率及时序报告在远端 `.work/area_fma_share_20261005/{candidate,baseline}/`；两组 Complex 仿真日志在同目录 `sim/`。

这次结果表明 FMA lane 共享确实消除了重复算术面积，但全局仲裁/响应所有权控制成为 timing 代价，不能直接在全局层级合并。后续面积主线应优先拆分可静态裁剪的 opcode 数据通路，并以真实 Qwen 指令图验证 feature profile；对任何 lane/PE 折减，先测完整 token 周期，再做器件 OOC，要求结果正确、吞吐不退且 120 MHz setup WNS 为正。当前 M/V+Complex OOC 合计仍约 145,952 LUT，距 80,000 上限约 65,952 LUT；本轮没有可接受的面积收益。

补充的“两条 lane 外接、两条保留本地”折中候选保持四 lane 并行数，但完整 Complex engine Verilator 在仿真时间 341,465,000 ns 触发任务完成超时，未通过功能门禁，因此没有运行 OOC；随后已将生产实例恢复为 `EXTERNAL_FMA_MASK=4'b0000`。该失败说明部分 lane 混用仍存在共享响应归属或状态推进问题，不能仅凭 lane 数和模块级回归推定可替换。

### 7.27 SoC W4A8 专用 PE 数据通路裁剪（2026-10-05，OOC 正向）

对 Qwen SoC 的 Direct Array PE 增加编译期 `W4A8_ONLY` 专用模式：固定选择既有 4×8 乘法叶的 W4A8 路径，综合时移除 PE 内 INT8、INT16 的 operand 选择与归约模式。四个物理 PE、乘法器数量、流水级和 Direct Array/MQR4 接口均不变；通用 RTL 默认仍保留原多位宽路径，SoC 顶层提供 W4A8 专用配置。它只适用于 Matrix 命令被编译器约束为 INT8 dtype + W4A8 标志的模型包。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、同一 Matrix/Vector 顶层 OOC 对照中，Scalar/Vector fallback 均关闭，120 MHz setup 约束为 8.333 ns、uncertainty 0.235 ns：

| 配置 | Slice LUT | FF | BRAM tile | DSP | 120 MHz WNS / TNS | setup 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 通用多位宽 PE | 64,952 | 44,838 | 57.5 | 121 | −0.515 / −36.549 ns | 160 |
| W4A8 专用 PE | 63,045 | 44,752 | 57.5 | 121 | −0.176 / −12.640 ns | 72 |

净减少 **1,907 LUT（2.94%）**，阵列子树由 22,376 降至 20,467 LUT；FF 减少 86，BRAM、DSP 和 PE 发射吞吐不变。120 MHz WNS 仍为负，不能据此声称 120 MHz 收敛。对两份同一综合 checkpoint 重新应用 10.0 ns 约束后，100 MHz WNS 分别为 **+1.152 ns** 与 **+1.491 ns**，均无 setup/hold 失败端点。

Direct Array 覆盖 W4A8 重量化、MQR2/MQR3 compact 输出、Qwen K=256/896/1024/1280/4864 和 INT8/INT16 通用基线路径回归通过；独立 W4A8 专用 PE 测试通过；远端 SoC `lint-integration` 通过。上述验证没有替代完整 Qwen SoC 对话验收。该步是同一吞吐下的小幅面积进展，但 Matrix/Complex 80,000 LUT 总目标尚未接近；后续需优先压缩 MQR1 requant（12,190 LUT）、MQR4 controller（14,332 LUT）和 Complex 的浮点/控制复用。

同一远端机器另对当前 Complex 源码执行了独立 OOC，结果为 **62,533 LUT / 39,202 FF / 12 BRAM tile / 92 DSP / 578 LUTRAM**；120 MHz setup WNS **−1.012 ns**、hold WHS **−0.076 ns**。在 100 MHz 重定时下 setup WNS 为 **+0.655 ns**，但 hold 仍有 328 个失败端点、WHS **−0.076 ns**。与上述 W4A8 专用 Matrix/Vector 合计 **125,578 LUT**，高于 80,000 上限 **45,578 LUT**，也只比 XC7A200T 标称 134,600 Slice LUT 少约 9,022 LUT，尚未计 CPU、SoC interconnect 和外设。故本轮只能记录为 Matrix/Vector 局部正向进展，不能声称全 SoC 已可部署；Complex 还需修复 hold 与减少 LUT。Complex OOC 报告位于远端 `.work/complex_current_20261005/`，100 MHz 重定时报告为 `.work/complex_current_20261005_100_timing.rpt`。

Matrix/Vector 专用参数相关源文件与远端 OOC 源码 SHA-256 一致。本次相关 RTL、OOC 脚本与面积记录已单独提交为 `f281fd4`；工作树中仍有其他模块的既有未提交改动，没有纳入该提交。

### 7.28 RoPE 输出 FIFO 改为显式寄存器项（2026-10-05，微小 LUT 改善，时序仍未过）

Complex RoPE 输出 FIFO 的 4×168-bit payload 原先推断为 LUTRAM，最短 hold 路径从 RoPE 流水输出触及该 FIFO 存储端。为避免地址/写控制直接落在 RAMD32 输入并减少 LUTRAM，`npu_sync_fifo` 增加默认关闭的 `REGISTER_STORAGE` 选项；逐项常量索引写使能和显式读 mux 确保 Vivado 不会再次将寄存器数组推断成 LUTRAM。该选项只用于 RoPE 输出 FIFO，其他 FIFO 的默认推断方式保持不变。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、相同 Complex OOC 顶层和 8.333 ns 约束对照结果：Slice LUT **62,533→62,483（−50）**，LUTRAM **578→466（−112）**，FF **38,875→39,521（+646）**，BRAM tile 12、DSP 92 不变。120 MHz setup WNS 仍为 **−1.012 ns**；hold WHS 从 **−0.076 改善到 −0.064 ns**，失败端点从 328 减至 294，尚未修复。相同 checkpoint 在 10.0 ns 下 setup WNS 为 **+0.655 ns**，但 hold 仍为 −0.064 ns、294 个失败端点。`make -C rtl/common test`、`make -C rtl/engines complex-rope-stream` 与完整 `make -C rtl/engines complex` 均通过；FIFO 深度、握手和每拍吞吐合同不变。候选 OOC 报告位于远端 `.work/complex_rope_regfifo_explicit_20261005/`。与 Matrix/Vector 的 63,045 LUT 合计为 **125,528 LUT**，距 80,000 仍差 **45,528 LUT**。这是净 LUT 小幅下降和 LUTRAM 减少，不代表时序或 SoC FPGA 部署验收。
# 2026-10-05：MQR1 对称 A8 零点专用化候选

MQR1 通用路径需要支持非零 activation zero point，因此每个输出 lane 都保留 `za × weight_sum` 修正，另有 `group_size × za` 项从 activation sum 中扣除。新增 `ASSUME_ZERO_INPUT_ZERO_POINT` 静态参数后，对称 per-token A8 profile 可在 elaboration 时消除这两类零点修正；参数默认关闭，非对称量化与既有集成行为不变。仿真模式下专用分支遇到非零 `za` 会立即报错，避免错误包静默使用该优化。

以 `xc7a200tfbg484-3`、Vivado 2024.2、LANES=16、ACTIVATION_SUM_BITS=21、8.333 ns 时钟及 0.235 ns uncertainty 对同一 MQR1 RTL 做 OOC A/B。通用版为 **7,525 LUT / 8,311 FF / 97 DSP**，专用版为 **7,397 LUT / 8,311 FF / 80 DSP**：减少 **128 LUT（1.70%）和 17 DSP**。两者 WNS 均为 **+2.161 ns**、WHS 均为 **+0.029 ns**，约束均通过。400 个连续有效周期、16 lane 的 Verilator 差分回归逐拍比较了 valid 与结果，全部一致。

该收益只针对 MQR1 子模块；专用参数尚未接入默认 Matrix/SoC profile，所以不能折算为当前 Matrix+Complex 总 LUT 节省。启用前还需由编译器/包格式证明该 profile 的每条 MQR1 指令均使用 `za=0`，并完成完整 Matrix 与 SoC 综合和对话回归。当前 Matrix+Complex 约 **125,528 LUT**，距 80,000 上限约 **45,528 LUT**；本候选只是低风险局部改进，不改变总目标的可达性判断。

### 7.29 MQR1 Q31 乘数低位静态裁剪（2026-10-05）

标准 MQR1 multiplier 使用归一化正 Q31 格式：`M[30]=1`、`M[31]=0`，低 7 位恒为零。因此
`accumulator × M` 可精确改写成 `accumulator × {1'b0, M[30:7]} << 7`。新增默认关闭的
`ASSUME_Q31_LOW7_ZERO` 静态参数；Direct Array 的 AWQ requant 配置启用该分支，仿真断言检查
归一化位和低 7 位合同。它不改累加、最终移位/RNE、饱和或流水级，只将每 lane 的乘数缩窄为
24-bit significand，常规 affine 参数仍保留通用 32-bit 路径。

同一 Vivado 2024.2 / `xc7a200tfbg484-3` / 16-lane MQR1 affine OOC A/B（8.333 ns、0.235 ns
uncertainty）由 **7,525 LUT / 8,311 FF / 97 DSP** 降至 **6,949 LUT / 7,911 FF / 65 DSP**，
节省 **576 LUT、400 FF、32 DSP**；WNS 从 +2.161 ns 改善至 +2.773 ns，WHS 均为 +0.029 ns。
400 个连续有效周期、16 lane 差分检查逐拍验证通用与窄乘数结果及 valid 时序相同；Direct Array
Verilator 回归也通过，包括 W4A8 与 INT8/INT16 的 MQR2/MQR3 覆盖。

完整 Matrix/Vector OOC 的通用 W4A8 专用基线为 **63,045 LUT / 44,752 FF / 121 DSP**；接入 Q31
缩窄后的当前候选为 **61,345 LUT / 44,554 FF / 89 DSP**，净减 **1,700 LUT（2.7%）、198 FF、
32 DSP**。层级面积仍以阵列 **20,735 LUT**、Direct datapath **27,648 LUT**、requant pipeline
**10,964 LUT** 为主；后续压缩应继续针对这些实测大块。120 MHz OOC WNS 从基线 −0.176 ns
变为 −0.992 ns，候选未通过 120 MHz 门禁。对候选 OOC DCP 重新施加 10.0 ns 时钟后，WNS 为
+0.675 ns、WHS 为 +0.013 ns、setup/hold 失败端点均为 0；这说明 Matrix/Vector OOC 在 100 MHz
满足时序，但并不替代全 SoC 时序验收。Matrix+Complex 当前约 **123,878 LUT**，比 80,000 上限多约 **43,878 LUT**，
且不含 SoC 其余逻辑。候选报告和波形在远端 `.work/ooc_mqr1_q31_affine_20261005/`、
`.work/ooc_q31_20261005/mv/` 与 `.work/logs/mqr1_q31_equiv_20261005.log`。

### 7.30 Complex 控制/缓存和流式算术复用（2026-10-05）

Complex 候选将切片 INT16 RMSNorm 的 4K×32 源缓存明确映射到同步 BRAM，避免控制器内部的大型
异步数组落入 LUTRAM；同时让 Dynamic-A8、RMS-A8、Online Softmax/PV 共用 math sequencer，重排
流式结果暂存和量化阶段，并保留完整 Complex 命令路由。Online Softmax/PV 的 64-lane 分组缓存
与控制也一并按 score/value 流重构。该候选在 `rtl/engines` 全 Complex 回归中通过，覆盖新接入
engine router 的 Online Softmax/PV INIT/FINAL 状态、输出和进度；`complex-online-softmax-pv`、
`matrix-mqr4-group-pipeline`、`matrix-mqr4-exec` 均通过。

使用 Vivado 2024.2、`xc7a200tfbg484-3`、相同 Complex OOC Tcl 与 8.333 ns 约束，对干净基线
`2cc7f1b` 和当前候选做综合加 `opt_design` 比较。Complex 从 **70,330 LUT / 39,857 FF / 8 RAMB36 /
3,146 LUTRAM / 88 DSP** 降到 **62,483 LUT / 39,521 FF / 12 RAMB36 / 466 LUTRAM / 92 DSP**：净减
**7,847 LUT（11.2%）**、2,680 LUTRAM 和 336 FF，增加 4 个 RAMB36 与 4 DSP。120 MHz setup WNS
从 **−13.688 ns** 改善到 **−1.012 ns**，失败端点从 996 降到 255；hold WHS 从 −0.067 改善到
−0.064 ns，hold 失败端点由 2,344 降到 294。候选 DCP 改施加 10.0 ns 约束后 setup WNS 为
**+0.655 ns**，但 OOC hold 仍未过，需完整 SoC 实现再确认物理 hold 修复。

当前 Complex `make complex` 对照基线测试通过。部分 INT8/INT16 QADD/QMUL/REQUANT 任务周期增加
约 **5–11%**，RMS-A8 896 元素用例增加 12 cycles；因此这是面积/时序向好的候选，不可视为完全
无性能代价。Matrix/Vector 在相同 OOC 条件为 **61,345 LUT**，两者合计 **123,828 LUT**，距
80,000 LUT 上限仍差 **43,828 LUT**；SoC 其余模块尚未计入。本候选改善 FPGA 收敛余量，但不代表
全 SoC 已达到面积门槛或部署验收。报告和测试日志在远端
`.work/ooc_refresh_20261005/complex/`、`.work/ooc_baseline_2cc7f1b/complex/`、
`.work/logs/rtl_parallel_area_candidate_tests_20261005.log` 和
`.work/logs/complex_baseline_2cc7f1b_sim.log`。

### 7.31 Matrix/Vector 精简 profile 与 SoC 全层级综合（2026-10-05）

为避免把可选算子误算为生产面积，在相同的当前 RTL 快照、Vivado 2024.2、
`xc7a200tfbg484-3`、8.333 ns OOC 约束下，对 W4A8-only Matrix/Vector 做配置 A/B。
关闭 Scalar 与独立 Vector 后为 **61,345 LUT / 44,554 FF / 49 RAMB36 / 17 RAMB18 / 89 DSP**；
两者都打开时为 **70,021 LUT / 52,453 FF / 53 RAMB36 / 17 RAMB18 / 97 DSP**，净增
**8,676 LUT**。层级差异主要来自 Scalar 4,490 LUT、Vector 3,004 LUT 和 L1/顶层路由开销。
SoC 顶层当前默认 `NPU_MATRIX_SCALAR_ENABLE=0`、`NPU_VECTOR_ENABLE=0`，所以生产 profile 已经
采用较小配置；这组对照用于确认参数配置，不把关闭已默认关闭的单元重复记成新面积收益。

两个 OOC 配置都没有通过 120 MHz：关闭 Scalar/Vector 时 WNS **−0.992 ns**、WHS **+0.013 ns**；
都打开时 WNS **−0.729 ns**、WHS **−0.046 ns**。关闭配置的同一 DCP 在 10.0 ns 重约束后，
此前测得 setup/hold 均通过（WNS +0.675 ns、WHS +0.013 ns）；这只证明 Matrix/Vector OOC 的
100 MHz 收敛，不是 SoC 部署通过。对应详细报告保存于远端
`.work/area_priority_20261005/mv_matrixonly/` 与 `.work/area_priority_20261005/mv_full/`，本机副本在
`.work/area_priority_20261005/remote_results/`。

按当前已完成的生产配置 OOC，Matrix/Vector 61,345 LUT 与 Complex 62,483 LUT 合计 **123,828 LUT**，
仍高于 80,000 LUT 上限 **43,828 LUT**。为获得 SoC flatten 后的实际层级与器件总量，远端并行运行
两种 120 MHz 全 SoC 综合：`AreaOptimized_high`（32 threads，目录
`.work/area_priority_20261005/soc_area/`）和 `Default`（8 threads，目录
`.work/area_priority_20261005/soc_default/`），两者均关闭 Scalar/Vector。2026-10-05 07:07 CST
复查时前者已运行约 45 分钟，主进程仍活跃但综合日志自 MQR4 final-RNE FSM 阶段后未刷新；后者运行约
11 分钟，已完成综合映射和 XDC 约束并进入 timing optimization，`.Xil` 时序数据库仍在更新。两者均
尚未生成顶层 utilization/timing 报告，因此当前仍不能宣称 SoC 面积达标或 FPGA 部署通过。

### 7.32 SoC 级资源复核与 PE 上下文存储实验（2026-10-05）

远端 Vivado 2024.2 对当前 SoC 默认综合到 `opt_design`，得到 post-synth 层级表和时序报告；
此报告来自 `xc7a200tfbg484-3`、120 MHz 约束，尚未进入布局布线。顶层为 **280,976 LUT**，
其中逻辑 LUT **213,904**、LUTRAM **66,804**；Matrix/Vector 为 **60,221 LUT**，Complex 为
**64,998 LUT**，两者合计 **125,219 LUT**，超出 80,000 上限 **45,219 LUT**。Complex LUTRAM
466、Matrix/Vector LUTRAM 720。SoC top 的 LUTRAM 大部分来自 L1BUF：**100,156 LUT**，其中
**62,976 LUTRAM**；L1BUF 当前只有 **174 RAMB36**，其余 5 个完整 bank 和一个部分 bank 被映射
为 LUTRAM。全 SoC 已用 **353 RAMB36 + 21 RAMB18**，接近器件 365 个 RAMB36 等效容量，说明
1 MiB L1 与其它 NPU/SoC BRAM 需求相冲突，不能只靠约束脚本要求 256 个 L1 RAMB36 解决。

同一 post-synth 报告的 120 MHz setup WNS 为 **−15.379 ns**，TNS **−598,192.875 ns**，
494,327 个失败 endpoint；最差路径从 `u_npu/u_dma_engine/u_controller/desc_q_reg[516]`
到 descriptor MIF arbiter 的 `responses_remaining_q_reg[11]`，逻辑 57 级、数据延迟 23.398 ns。
这还不是 route timing，但已经证明当前默认全 SoC 在面积与时序上都不能通过部署门禁。

Vivado 2024.2 改变了 utilization report 格式，不再输出旧版 `LUT as Distributed RAM` 汇总行，
导致旧 Tcl 在报表生成后误报“缺少 LUTRAM 行”并提前退出。现在 `assert_distributed_ram_budget`
从层级表顶层 `LUTRAMs` 列读取总量；针对这份报告的小型 `tclsh` 检查读回 66,804。下一次全 SoC
运行将继续执行明确的 LUT、LUTRAM、L1 BRAM 与 WNS 门禁。

为检查小型 PE 上下文表是否挤占 L1 BRAM，曾将每个 PE 的 16×112-bit、双同步读上下文表强制
映射为寄存器。Direct Array Verilator 功能回归通过，Qwen K=4864 用例为 3,547 cycles，计算窗口
PE 槽位 9,728/9,728；但 Matrix/Vector OOC LUT 从 **61,345 增至 76,387**，FF 从 **44,554 增至
76,812**，RAMB36/RAMB18 从 **49/17 降至 1/1**，120 MHz WNS 仍为 −0.992 ns。该候选通过了
功能与吞吐检查，但 LUT 面积增加 15,042，和本轮 M+C 面积目标冲突，故已撤回，不进入主实现。

随后完成 **distributed-RAM 上下文表**实验。它保留同步双读和写语义，将 16×112-bit PE 上下文表
从 block RAM 改为分布式 RAM。相同 Matrix/Vector OOC 条件下，Slice LUT 从 **61,345 增至 64,999**
（+3,654），其中 LUTRAM 从 0 增至 3,584；RAMB36/RAMB18 从 **49/17 降至 1/1**。120 MHz setup
WNS 仍为 **−0.992 ns**，没有时序收益。该折中能释放约 56.5 个 RAMB36 等效块，但会增加 Matrix LUT，
与 M+C 80k 硬门槛冲突，因此已撤回，生产 RTL 恢复 block RAM 推断。OOC 报告位于
`.work/area_priority_20261005/remote_results/mv_distributed_context_{utilization,timing}.rpt`；该实验
说明 L1 BRAM 映射问题不能用增加计算引擎 LUTRAM 的方式解决。当前 M+C 面积目标和 SoC FPGA 部署
均未达成。

### 7.33 Matrix/Complex OOC 面积热点与综合状态（2026-10-05）

当前 W4A8-only、关闭 Scalar/Vector 的 Matrix/Vector OOC hierarchy 为 **61,345 LUT**：Direct Array
子树约 **44,934 LUT**，其中 PE 阵列 **20,735 LUT**、Direct controller **17,261 LUT**（MQR1 requant
pipeline 占 **10,964 LUT**）；独立 MQR4 子树约 **14,477 LUT**。因此面积优化要同时覆盖 PE 数据路、MQR1
舍入/缩放流水和 MQR4 控制，单改乘法叶无法提供所需的 35% 降幅。

当前 Complex OOC hierarchy 为 **62,483 LUT**：`npu_complex_controller` **17,251 LUT**；四条 mixed-FMA
lane 合计约 **12,516 LUT**；Dynamic-A8 **4,608 LUT**、RMS-A8 **3,982 LUT**、quant **3,492 LUT**、Online
Softmax/PV **2,421 LUT**。其中控制器和 FMA lane 是首要热点；共享 FMA 的历史候选虽省 2,533 LUT，
却使 WNS 从 −0.813 ns 恶化到 −1.012 ns，未通过时序门禁，不能作为当前方案。

这两份同 profile OOC 合计 **123,828 LUT**，要满足 80,000 上限需再减 **43,828 LUT（35.4%）**。
2026-10-05 的 SoC post-synth 则为 Matrix/Vector **60,221 LUT**、Complex **64,998 LUT**、全 SoC
**280,976 LUT**；与 XC7A200T 的 134,600 Slice LUT 容量相比，全 SoC 仍约为器件容量的 **2.09 倍**。
L1BUF 当前溢出的约 62,976 LUTRAM、BRAM 使用 353 RAMB36+21 RAMB18，以及 −15.379 ns 的 SoC setup
WNS，均需与 M+C 面积一起处理。远端 `AreaOptimized_high` SoC 综合进程仍占用约一个 CPU 核，但
`vivado.log` 自 06:26 CST 起超过一小时没有刷新，尚无新报告；保留后台作业供后续检查，不把未完成结果
视为面积优化或时序通过。

### 7.34 Qwen SoC 静态裁剪 FP32/FP16 SUM（2026-10-05）

32K reusable Q25FUL2 指令图共 2,638,007 条命令；按 `rtl/npu_rtl_pkg.sv` 的 Complex opcode 字段解析，FP32_SUM/FP16_SUM 对应字段 39 的出现次数为 0。给 `npu_complex_engine` 新增 `ENABLE_GENERIC_SUM_STREAMS` elaboration 参数，通用引擎与 `npu_single_core_top` 默认保持开启；Qwen SoC profile 默认关闭，并允许通过 `NPU_COMPLEX_GENERIC_SUM_STREAMS=1` 恢复通用归约支持。关闭后两个 SUM stream 在综合层级中消失，未改动 Online Softmax/PV 共用的四条 FMA lane，也没有裁掉 Matrix/Complex 实际使用的其它 Qwen opcode。

使用同一源码、Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns 时钟、0.235 ns uncertainty、相同 OOC 脚本做 generic-enabled/disabled A/B。关闭 SUM 后 Complex 从 **62,483 LUT / 39,521 FF / 466 LUTRAM / 12 RAMB36 / 92 DSP** 降至 **60,676 LUT / 38,117 FF / 450 LUTRAM / 12 RAMB36 / 92 DSP**，减少 **1,807 LUT（2.9%）**、1,404 FF 和 16 LUTRAM。120 MHz setup WNS 两边均为 **−1.012 ns**；TNS 从 −100.469 ns 改善到 −23.817 ns，失败端点 255 降至 72。WHS −0.064→−0.066 ns 有 0.002 ns 小幅变化。该优化降低面积且没有 setup WNS 回退，但 Complex 仍未通过 120 MHz 正时序，不能称作 FPGA 时序验收。

验证方面，默认 generic `make -C rtl/engines complex` 全回归通过；SoC `make -C soc lint-integration` 通过；32K Q25FUL2 包字段计数确认裁剪 opcode 为零。`ENABLE_GENERIC_SUM_STREAMS=0` 的 profile testbench 跳过两项 SUM 指令后，Complex 其余完整用例全部通过。日志为 `.work/area_priority_20261005/complex_qwen_profile_test/build.log`。该裁剪不改变 SoC 对话指令路径；若未来模型需要 FP32_SUM/FP16_SUM，必须显式开启参数并重新综合。

面积收敛距离仍大：按本轮刷新后的 Matrix/Vector 61,345 LUT 与本次 Complex 60,676 LUT 估算合计约 **122,021 LUT**，仍高于 80,000 LUT 上限约 **42,021 LUT**；OOC 综合结果也不代表 SoC 全局时序或 FPGA 部署通过。报告与临时回归文件保存在本机 `.work/area_priority_20261005/complex_{generic_baseline,qwen_profile}/`。


### 7.35 MQR1 零点特化收益与当前 Matrix OOC 复核（2026-10-05）

为评估 MQR1 的对称 A8 零点特化，先对独立 `npu_matrix_requant_pipeline` 做 Vivado 2024.2 OOC A/B：LANES=16、ACTIVATION_SUM_BITS=21、Q31 low-7 specialization 开启；generic `ASSUME_ZERO_INPUT_ZERO_POINT=0` 为 **6,949 LUT / 7,911 FF / 65 DSP**、WNS +2.773 ns，特化为 1 后为 **6,901 LUT / 7,911 FF / 48 DSP**、WNS +3.079 ns。该特化仅节省 **48 LUT**，主要收益是少用 17 DSP，不能有效推动本轮 LUT 上限目标，因此没有接入 RTL。

同时直接扫描 32K Q25FUL2 的 42,208,080-byte cmd128 指令图（2,638,005 条记录），按 assembler 的 opcode/profile 位域统计出 697,624 条 DIRECT_GEMM，其中 688,128 条 profile=0，另有 **9,496 条带非零 Matrix requant profile**。因此 Qwen 部署确实会经过 Direct 的 MQR1/MQR2/MQR3 epilogue；不能基于“主要输出 int32”就把整个 MQR1 requant 流水删除。可继续研究紧凑 profile 的硬件专用化或降低其并行 lane 数，但必须连同 compiler ABI、结果吞吐和整模型周期验证。

远端重新综合当前 Matrix/Vector 精简配置（Vivado 2024.2、xc7a200tfbg484-3、8.333 ns、Scalar/Vector 关闭、W4A8_ONLY 开启）再次得到 **61,345 LUT / 44,554 FF / 49 RAMB36 / 17 RAMB18 / 89 DSP**，setup WNS **−0.992 ns**、TNS **−88.886 ns**，仍不满足 120 MHz。结合 7.34 节 Complex Qwen profile 的 60,676 LUT，最新 M+C OOC 估算为 **122,021 LUT**，距 80,000 上限 **42,021 LUT**。Matrix 报告在 `.work/area_priority_20261005/mv_current_20261005_2/`；MQR1 A/B 在 `.work/area_priority_20261005/mqr1_zero_point_ab/`。

### 7.36 Qwen Complex 未用 Softmax/Stat 路径裁剪评估与 MQR1 并行度边界（2026-10-05）

为了确认 Complex 慢路径能否因指令图裁剪而明显缩小，直接解析 32K Q25FUL2 cmd128 流：通用
`SOFTMAX` 和 `STAT` 都是 **0**，专用 `ONLINE_SOFTMAX_PV` 为 **86,352** 条。曾临时给
Complex controller 增加 SoC 专用开关，并对同一 Vivado 2024.2 / `xc7a200tfbg484-3` / 8.333 ns
OOC 快照做 A/B；Matrix 及其它 Complex 参数不变，FP32/FP16 SUM 在两组中都关闭。

| Complex 配置 | LUT | FF | DSP | WNS @120 MHz | TNS | 失败 endpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| generic SOFTMAX/STAT 开启 | 60,301 | 38,115 | 92 | −0.994 ns | −34.661 ns | 289 |
| Qwen profile 关闭 | 60,184 | 38,032 | 92 | −0.712 ns | −23.190 ns | 74 |

裁剪只减少 **117 LUT（0.19%）**，控制器层级反而增加 458 LUT；WNS 改善约 0.282 ns，但仍未通过
120 MHz。这个精简不够推动 80k LUT 目标，因此已撤回参数和控制器 RTL 修改，通用路径仍按原设计
保留。OOC 报告与综合日志位于 `.work/area_priority_20261005/complex_softmax_stat_ab/`。

同日对独立 MQR1 做 `LANES=16/8/4` 参数扫描，面积分别为 **6,949/3,477/1,741 LUT**，FF 为
**7,911/4,247/2,415**，DSP 为 **65/33/17**，三者 WNS 均为 +2.773 ns。这只验证了流水数据宽度
近似线性影响面积；Direct controller 每次当前发射 16 个 MQR1 输入值，实际降低 lane 数需要扩展
量化分批/背压状态，会增加 MQR1 epilogue 周期。本次没有把孤立模块结果当作可直接替换的矩阵配置，
也未更改量化吞吐合同。报告位于 `.work/area_priority_20261005/lanes{16,8,4}_*.rpt`。

当前精简配置 OOC 基线为 Matrix/Vector **61,345 LUT** 加 Complex **60,301 LUT**，合计 **121,646 LUT**，
距 M+C 80,000 LUT 上限还差 **41,646 LUT（34.2%）**；这一目标无法靠删除少量通用指令路径达到。
关于缩 PE 的门槛，SoC 吞吐分析记录的中期 profile 里 PE 发射窗口内利用率为 100%，但 Matrix/Complex
重叠仅约 **1.2%**；已测调度重排目前只有微基准上的跨引擎重叠证据。完整对话周期尚未证明能隐藏
降 PE 引入的额外矩阵周期，因此本轮没有为换 LUT 而降低峰值 PE 并行度。下一步面积主攻应转向
Matrix Direct/MQR4 与 Complex 控制/算术结构的成组重构，并用同一 32K package、DDR 仿真和 SoC
token 边界计时门禁验证调度收益；不能将小幅 OOC 收益或 issue overlap 微基准等同于性能保持。

### 7.37 MQR1 8-lane 分两批输出候选（功能拒收，未综合）

为降低 M=1 紧凑行 requant 的复制乘法器数量，曾将 MQR1 从 16 lane 改成 8 lane，按列 0–7、8–15
分两次 issue，并让同一条 8-lane pipeline 处理两半。独立流水历史 OOC 数据为 16/8 lane 分别
6,949/3,477 LUT；因此只能把约 3,472 LUT 视为该子模块的理想上限，不能外推成完整 Direct 或
Matrix OOC 的面积收益。

该候选通过了普通 W4A8 requant、MQR2/MQR3 和 grouped K=256 用例，但在 Qwen down-projection
形状 K=896 的 grouped requant 中，后续 group 的列 0 部分和偏离参考（最终得到 62，期望 −19）。
故候选已撤回，恢复 16-lane 一拍处理；恢复后的 `make -C rtl/engines matrix-direct-array`
完整回归通过。未运行 Vivado OOC，也不计入面积节省。当前多批执行会改变 MQR1 epilogue 与
profile/A-cache 预取窗口的交错关系；后续若再尝试缩 lane，必须先将 profile 和激活和缓存的
预取生命周期与分批输出握手明确解耦，再同时通过全部 grouped K 回归和同源完整 M/V OOC。

### 7.38 W4A8-only PE seed 窄化（2026-10-05）

SoC 的 `MATRIX_W4A8_ONLY=1` 配置只接受 INT8/W4A8 运算；Direct Array 把 L1 中每个 INT32 的 C 值
符号扩展到 PE 的 48-bit seed 接口。PE 的 64-bit 分段累加状态保持不变，只把该 profile 的 seed
存储从 48 bit 收到 32 bit，并在 PE 输出端符号扩展回 48 bit；通用多位宽配置仍保留原 48-bit seed
合同。四个 PE、全部 64 个 context、每拍产品接受率和 MQR 输出路径都没有改变。

远端同源码集 Vivado 2024.2 OOC A/B（`xc7a200tfbg484-3`、Scalar/Vector 关闭、W4A8-only 开启）：
Matrix/Vector 从 **61,345 LUT / 44,554 FF / 49 RAMB36 / 17 RAMB18 / 89 DSP** 降至
**55,674 LUT / 40,749 FF / 49 RAMB36 / 1 RAMB18 / 89 DSP**。即减少 **5,671 LUT（9.24%）**、
3,805 FF 和 16 个 RAMB18；Direct Engine 从 44,934 LUT 降至 39,263 LUT，MQR1 量化流水和 PE 数量
未变。120 MHz（8.333 ns）下两者 setup WNS 都是 −0.992 ns，候选 TNS 为 −91.751 ns、104 个失败
端点，基线为 −88.886 ns、100 个失败端点；最差 setup 没有变化，但仍未通过 120 MHz。相同候选
单独按 100 MHz（10 ns）约束综合，setup WNS 为 **+0.675 ns**、TNS 0、失败端点 0。以上是
Matrix/Vector OOC，不代表完整 SoC 已通过 FPGA 综合。

新增的 `tb_npu_matrix_outer_pe_w4a8_seed.sv` 用 64-context/BRAM 配置验证负 seed、接近 INT32 上限的
seed、W4A8 乘加以及跨 bank 读出；远端 Verilator 输出 `TB_NPU_MATRIX_OUTER_PE_W4A8_SEED_PASS`。
OOC 基线/候选分别保存在远端 `.work/area_priority_20261005/mv_current_20261005_2/` 与
`.work/area_priority_20261005/mv_seed32_candidate/`；100 MHz 报告在
`.work/area_priority_20261005/mv_seed32_candidate_100m/`。

按已特化的 Complex **60,676 LUT** 估算，M+Complex 合计从 122,021 降至 **116,350 LUT**，仍比
80,000 上限高 **36,350 LUT**。该窄化保留为正向面积改动；面积目标尚未达成。调度方面，本轮没有
接受新的窗口重排：同一完整 ChatML 前缀上的 epilogue 双 bank 候选慢 0.32%，4-batch 预取候选的
短 CModel 生成段慢 0.186%；现有优先级调整仅有微基准 overlap 计数，不能据此削减 PE。后续调度
改动须以相同 DDR 时序模型下完整 UART token 周期与输出一致作为门禁。

### 7.39 W4A8-only PE 双累加 lane 窄化（2026-10-05）

继续压缩 PE context RAM 时，把 W4A8-only 配置中每个 packed INT32 子和从 32 bit 收到 24 bit，
通用多位宽配置保持两条原 32-bit lane。依据是 descriptor 的 K 字段为 13 bit，最大 K=8191；
有符号 A8×W4 单项范围为 `[-1016, 1024]`，因此按字段上界计算，每个 lane 的全 K 极值为 `−8,322,056`
和 `+8,387,584`，都在 signed 24-bit 范围 `[-8,388,608, 8,388,607]` 内。32-bit C seed
仍独立保存并在结果端与两条 24-bit lane 合并；不会把 C seed 计入窄累加范围。
当前 Direct W4A8 descriptor validator 进一步限制合法 K≤4864；K=8191 是覆盖编码字段上界的
保守 PE 极值测试，不代表编译器可以发射该非法 descriptor。

远端 Verilator 以四个物理 bank 轮转，分别覆盖 K=8191 下的正、负极值以及之前的负 seed、
接近 INT32 上限 seed 和 W4A8 乘加，输出 `TB_NPU_MATRIX_OUTER_PE_W4A8_SEED_PASS`；
原通用 packed PE 400,000-cycle 回归也通过。该仿真保持原 pipeline 发射节奏和每拍接收能力，
没有减少 PE 数或吞吐。

Vivado 2024.2、`xc7a200tfbg484-3`、相同 W4A8-only Matrix/Vector OOC 在 seed32 基线上继续
比较：候选从 **55,674 LUT / 40,749 FF / 49 RAMB36 + 1 RAMB18 / 89 DSP** 降至
**55,135 LUT / 40,214 FF / 33 RAMB36 + 17 RAMB18 / 89 DSP**。即减少 **539 LUT**、535 FF，
BRAM tile 等价数从 49.5 降至 41.5（少 8 tile）。120 MHz setup WNS 两边均为 **−0.992 ns**；
TNS 从 −91.751 改善到 −89.585 ns，失败 endpoint 104→101。面积压缩未扩大最差时序路径，
但 OOC 仍未通过 120 MHz；不能作为完整 SoC FPGA 时序通过的证据。报告在远端
`.work/area_priority_20261005/mv_accum24_ooc/`。

结合 Qwen Complex profile **60,676 LUT**，当前 M+Complex OOC 合计估算为 **115,811 LUT**，
距离 80,000 LUT 上限还差 **35,811 LUT**。PE issue 窗口利用率约 98.8%，所以没有通过削减
矩阵 PE 换面积；目前调度基线显示 DMA/Matrix overlap 为 66.08%，DDR/MIF inter-request idle
约 31.19%，更值得继续压缩的是发起间隙和重复读取。此前两个预取/epilogue 重排候选分别慢
0.186% 和 0.32%，均没有获得可接受的端到端窗口重叠收益。本轮不宣称调度已改善；后续需要以
相同 DDR-timed SoC token 测试证明 overlap 增加且 token 周期不退化。

### 7.40 Complex Softmax/PV 共享 FMA 按 100 MHz 目标复核（2026-10-05）

当前 Complex 生产实例已由提交 `cfe11b7` 将 `ONLINE_SOFTMAX_PV` 的四条向量 FMA 接到 Complex 全局
四条 FMA 流水（`EXTERNAL_FMA_MASK=4'b1111`）。旧的 7.26 记录按当时 120 MHz OOC 门槛拒收该结构；
本项目当前目标为 100 MHz，因此重新以同一份保留 DCP、Vivado 2024.2、`xc7a200tfbg484-3` 和
0.2 ns uncertainty，在 10 ns 时钟下重算 timing。100 MHz setup WNS：共享候选 **+0.690 ns**、
本地 FMA 基线 **+0.889 ns**，两者 setup violation 均为 0。Hold WNS 都是 **−0.041 ns**；共享候选
hold failing endpoints 为 105、TNS −1.615 ns，基线为 108、TNS −1.632 ns。共享没有恶化 hold，
但 OOC DCP 的 hold slack 仍略负，需由 SoC 实际 implementation/hold repair 验收，不能把 OOC
setup 通过称为全 FPGA 部署通过。

同源 Complex OOC 的共享候选为 **62,533 LUT / 39,202 FF / 12 RAMB36 / 92 DSP**，本地 FMA
基线为 **65,066 LUT / 41,677 FF / 12 RAMB36 / 100 DSP**：净减 **2,533 LUT（3.9%）**、
2,475 FF 和 8 DSP。远端重新执行 `make -C rtl/engines complex`，完整 Complex Verilator 回归以
`tb_npu_complex_engine PASS` 结束。共享由 Complex 单任务入口仲裁，Online PV 与外部 Mixed-FMA
不会作为两个独立 Complex task 同时执行；因此资源共用没有缩减任一内部逐拍 FMA lane 接收宽度，
仍须以长 SoC token 周期确认跨任务控制没有引入额外等待。

报告和复核 DCP 位于远端 `.work/area_fma_share_20261005/{baseline,candidate}/`，100 MHz timing
重算位于 `.work/area_priority_20261005/fma_{baseline,share}_100m_timing.rpt`，回归日志为
`.work/area_priority_20261005/complex_shared_fma_regression.log`。按现有 Qwen Complex profile
60,676 LUT、Matrix/Vector 55,135 LUT 的不同 OOC 快照粗估，Matrix+Complex 仍约 **115,811 LUT**，
距 80,000 上限约 **35,811 LUT**；不同 OOC 顶层简单相加只用于面积量级判断，最终仍需同一源码
快照的 SoC post-synth 与 implementation 结果。

### 7.41 Complex FMA 结果 FIFO 环形双项存储（2026-10-05）

四条 Complex FMA 结果边界均为 87-bit、深度 2，原 FIFO 在满项 pop 时需要把 tail 数据搬到 head。
将它们改为 `CIRCULAR_DEPTH2` 后，宽 payload 保持驻留，只轮转读写指针；`CUT_READY`、队列深度及
每拍接受/返回能力不变。远端 `make -C rtl/engines complex` 完整回归通过，输出
`tb_npu_complex_engine PASS`，覆盖 Online Softmax/PV、RMS-A8、Mixed-FMA 与量化用例。

Vivado 2024.2、`xc7a200tfbg484-3`、Qwen Complex profile（generic sum streams disabled）的同源
OOC A/B 显示 LUT 从 **60,676** 降至 **60,512**（−164，−0.27%），FF 为 **38,117→38,118**，
BRAM tile **12**、DSP **92** 不变。10 ns/100 MHz 下 setup WNS 为 **+0.672 ns**、setup violation
为 0；保持检查 WHS 为 **−0.017 ns**，48 个 hold endpoints 失败，较先前共享 FMA DCP 的 −0.041 ns
有所改善。该项维持 FMA FIFO 的深度和吞吐，不会因该结构本身增加任务周期；仍需由 SoC
implementation 进行 hold repair 与真实 token 周期验收。

该局部改动保留为正向面积优化；当前 Matrix/Vector **55,135 LUT** 与本次 Complex **60,512 LUT**
相加约 **115,647 LUT**，仍比 80,000 LUT 上限多 **35,647 LUT**。OOC 合计不是 SoC 最终 LUT 数，
也不代表 FPGA 整机部署验收。

### 7.42 W4A8 对称 A8 重定量专用化（2026-10-05）

Qwen W4A8 的动态 per-token A8 输入 zero-point 固定为 0。此前 Direct Matrix 仍为通用 affine
输入 zero-point 保留每个输出 lane 的 `za × weight_sum` 修正乘法和公共 `K × za` 计算。现将
`W4A8_ONLY` 参数传至 Direct 控制器和 16-lane requant pipeline：该配置选择 zero-point=0 的精确
数据通路，继续保留权重 zero-point 修正、16-lane 接收节奏、Q31 multiplier、舍入、输出 zero-point
及饱和；descriptor 验证同时拒绝非零输入 zero-point。通用 Matrix 配置仍使用原 affine 通路。

同一组 Matrix RTL 更新移除了 W4A4 执行描述符，最小乘法模式为 4×8 的 W4A8；W4A4 descriptor
在 inline decoder 和执行回归中被拒绝。MQR4 scale multiply/error check 与 TILE_MAX 四路归约分别
增加寄存阶段，以控制组合深度；group-pipeline 回归仍测得 Direct/scale intervals 为
67/72/72 cycles，未减少 W4A8 PE 数或每拍 MAC 数。下面的面积 A/B 专门隔离 zero-point=0
特化，不能把其他结构改动的面积收益混算进该数字。

重定量 testbench 对非零输入 zero-point 的通用路径执行两组原有定点检查，并对 zero-point=0 的
输入并行比较通用/专用路径的 32 lane 输出，三项均通过。Matrix 引擎、MQR4 engine 与 MQR4 group
pipeline 的远端 Verilator 回归通过；`iverilog` 专用测试因远端未安装 Icarus 而改用 Verilator 运行。

Vivado 2024.2 `xc7a200tfbg484-3`、相同 100 MHz OOC 参数（Matrix/Vector，Scalar/Vector 关闭，
W4A8-only）比较中，Matrix LUT 从 **55,135** 降至 **53,775**（−**1,360 LUT / 2.47%**），DSP
从 **89** 降至 **72**；FF 为 **40,214→40,250**，BRAM tile 等效数保持 **41.5**。100 MHz setup
WNS 保持 **+0.675 ns**，setup/hold 失败 endpoint 均为 0。报告位于远端
`.work/area_priority_20261005/matrix_a8_symmetric_requant_ooc/`，回归记录位于
`.work/area_priority_20261005/matrix_w4a4_off_tests/`。

结合同日 Complex OOC **60,512 LUT**，当前 Matrix+Complex 估算为 **114,287 LUT**，距 80,000 上限
仍差 **34,287 LUT**；本项是保持计算 lane 吞吐的局部压缩，不代表总面积目标已经达成。完整 SoC
实现和 token 性能仍待同一源码版本验证。

### 7.43 W4A8 M=1 重定量流水改为 8 lane 双拍复用（2026-10-05）

Qwen 的 compact-row/M=1 W4A8 任务仍输出最多 16 列，但其 MQR1 量化尾段没有必要同时复制 16 条乘法流水。本候选把 W4A8-only profile 的 requant lane 收到 8 条，同一条流水连续处理列 0–7 和列 8–15；通用 profile 仍使用 16 lane。PE 数、每拍 MAC 数、A/B 面板读取和计算发射节奏均未改变。第二拍写回使用常量列索引分支，避免宽移位选择网络。

远端同源码集 Vivado 2024.2、`xc7a200tfbg484-3`、Scalar/Vector 关闭、`MATRIX_W4A8_ONLY=1`、8.333 ns 时钟和 0.235 ns uncertainty 的 Matrix/Vector OOC A/B：

| 配置 | LUT | FF | BRAM tile | DSP | 120 MHz setup WNS / failing endpoints | hold WHS / failing endpoints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16-lane 基线 | 53,775 | 40,250 | 41.5 | 72 | −0.992 ns / 148 | +0.013 ns / 0 |
| 8-lane 双拍候选 | 51,641 | 36,088 | 41.5 | 48 | +0.158 ns / 0 | +0.013 ns / 0 |

净减 **2,134 LUT（3.97%）**、4,162 FF 和 24 DSP，BRAM 映射不变；同时 120 MHz OOC setup 从不通过变为正 slack。层级上 Direct Array engine 为 37,450→35,127 LUT；其中控制器及 MQR1 pipeline 为 17,188→14,136 LUT，requant pipeline 为 10,556→7,760 LUT。完整 SoC 实现尚未用这份候选重新验收，故这里仅记录 Matrix/Vector OOC 结果。

远端 Icarus 回归启用真实 `W4A8_ONLY` engine 参数，K=256、896、1024、1280、4864 全部通过；普通 16-lane profile 下 Direct Array 全回归也通过，SoC `lint-integration` 通过。PE 计算窗口在分组用例中保持 100% active。量化尾段多一拍/每组：K=896 为 664→671 cycles（+1.05%），K=4864 为 3547→3585 cycles（+1.07%）；其他测试形状增幅约 1.0%。这是一项有限且已量化的尾段代价，不改变阵列计算吞吐。

profile 回归同时发现 task-ready 对 `W4A8_ONLY` 使用上一条任务的锁存 dtype 判断新任务，导致复位后的第一条合法 W4A8 描述符被拒绝。接收判断现直接检查当前 descriptor 的 A/B dtype 字段；通用 profile 行为不变。

本候选 Matrix/Vector 51,641 LUT 与 Complex 当前 OOC 60,512 LUT 合计约 **112,153 LUT**，仍比 Matrix+Complex 80,000 LUT 上限高 **32,153 LUT**。目标尚未达到；后续面积工作应针对更大层级的数据通路和 Complex 逻辑继续压缩，并以同一 DDR 时序模型的完整 token 测试守住吞吐。OOC 日志、层级资源、时序报告和 DCP 位于远端 `.work/area_mqr1_lanes8_ooc_final/`。

### 7.44 Qwen profile 静态裁剪通用 Softmax/STAT 控制分支（2026-10-05）

对两份 32K Q25FUL2 指令图按 128-bit 指令 opcode 字段统计，`NPU_COMPLEX_SOFTMAX` 与
`NPU_COMPLEX_STAT` 均为 0 条，而专用 `NPU_COMPLEX_ONLINE_SOFTMAX_PV` 为 86,352 条。因此为 Complex
controller 增加 `ENABLE_GENERIC_SOFTMAX_STAT` 编译期参数：通用模块默认保留全部功能；SoC 的 Qwen
profile 默认关闭通用 Softmax/STAT，并将相关状态分支的比较条件一并参数化，使静态综合可删除其
不可达控制逻辑。Online Softmax/PV 路径及 RMSNorm、RoPE 等其他操作保持开启。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、相同 Complex OOC 脚本和 8.333 ns 时钟约束，同一源码
版本 A/B（均关闭未使用的 generic SUM streams）：

| 配置 | LUT | FF | DSP | Setup WNS / 失败端点 |
| --- | ---: | ---: | ---: | ---: |
| 通用 Softmax/STAT 开启 | 60,215 | 38,111 | 92 | −0.796 ns / 294 |
| Qwen profile 静态关闭 | 60,085 | 38,031 | 92 | −0.712 ns / 74 |

净减 **130 LUT（0.22%）** 与 80 FF，setup slack 改善 84 ps，未增加 MQR/PE 计算周期。Complex testbench
通用默认配置回归通过，`make -C soc lint-integration` 通过。SoC 参数默认使用 Qwen profile，但其他应用
可重新打开这两类指令。该变化只有小幅净收益，不能据此宣称大面积目标已经接近；120 MHz OOC
setup 仍为负，当前 Complex 尚未满足 FPGA 时序部署门槛。

与同日 Matrix/Vector 51,641 LUT OOC 合计约 **111,726 LUT**，仍高于 80,000 上限 **31,726 LUT**；此处
只合计两个 OOC 模块，不能替代 SoC 全局综合/实现。报告目录为远端
`.work/complex_qwen_base_gated_20261005/` 与 `.work/complex_qwen_gated_20261005/`。

### 7.45 ONLINE Softmax/PV INT16 转换器窄化候选判负（2026-10-05）

尝试将 `int16_to_fp32_scaled` 的 16 位最高位检测改为 `casez`、把归一化变量移位从 32 位收窄为
16 位，并依据 INT16 与有符号 4/6 位指数的范围删除不可达 FP32 underflow/overflow 分支。其数学范围
为最高位 `0..15`、无偏指数 `-32..46`。原 RTL 全部指数编码和 INT16 归一化边界的直接函数等价测试
通过，Complex 全回归及 SoC lint 也通过。

为隔离量化该结构，在远端使用同一 Qwen Complex OOC 配置（generic SUM、Softmax/STAT 均关闭）、相同
Vivado 2024.2、`xc7a200tfbg484-3` 与 8.333 ns 约束，对 HEAD 原函数和窄化候选重新综合。原函数为
**60,085 LUT / 38,031 FF / 92 DSP**，候选为 **60,164 LUT / 38,027 FF / 92 DSP**：LUT 反而增加
79，setup WNS 均为 **−0.712 ns**，失败端点由 74 增至 296，TNS 由 −23.190 ns 恶化至 −28.909 ns。
两边最差 setup 路径都在 RMS-A8 的平方部分和 33 位累加器，与本次转换器无关。因此该候选判负，已
从工作源码撤回；不计作面积收益。远端 A/B 报告保留于
`.work/area_priority_20261005/complex_lzc_{baseline,candidate}/`。

### 7.46 MQR4 两路 scale lane 面积候选判负（2026-10-05）

为评估用两个复用的 scale multiplier 替代四个并行 lane，将 MQR4 控制器候选的 lane 数设为 2，
并相应调整列步进、最后一批列数和输出写回边界。远端 Vivado 2024.2、`xc7a200tfbg484-3`、
Matrix/Vector W4A8-only OOC 得 **47,859 LUT**，相对同配置的 4-lane 基线 **51,641 LUT**，表面
减少 **3,782 LUT（7.33%）**。但 8.333 ns/120 MHz setup WNS 为 **−0.325 ns**，有 75 个失败端点；
4-lane 基线 WNS 为 **+0.158 ns** 且无失败端点，因此候选时序不达标。

此外，远端 Verilator 的 `tb_npu_matrix_mqr4_group_pipeline` 在检查跨组 Direct/context 预取时失败：
`Direct/context L1 overlap missing requests=0`。这表明减少 lane 数破坏了现有 group-pipeline 重叠
合同；面积收益不能独立验收。该候选没有进入 RTL，也未纳入 80k 预算。综合和仿真材料位于远端
`.work/area_priority_20261005/mqr4_two_scale_lane_candidate/`。后续若重做，需先修复并通过 context
预取/结果一致性回归，再比较 120 MHz 时序和 DDR-timed 完整 token 周期；当前 4-lane 设计保持不变。

### 7.47 Qwen Complex FP16 mixed-pipeline 静态裁剪候选（2026-10-05，面积正向但时序未通过）

Qwen25 的 32K 静态指令图不包含 packed-FP16 mixed FMA/MAC/SUM 指令，但通用 Complex 必须保留这些
能力。为模型专用 FPGA profile 增加 `ENABLE_FP16_MIXED_PIPELINE`，通用 Complex 默认开启；SoC Qwen
profile 可关闭，并在被关闭时拒绝 FP16 mixed 命令，避免软件误发后静默按 FP32 执行。关闭后综合可
从两个共享 mixed-FMA 流水中删除半精度分支。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、Qwen Complex OOC（generic SUM 与通用 Softmax/STAT 已关闭）、
8.333 ns 时钟约束的原型 A/B 结果：

| 配置 | LUT | FF | BRAM36 | DSP | Setup WNS / 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 mixed 开启 | 60,085 | 38,031 | 12 | 92 | −0.712 ns / 74 |
| FP16 mixed 关闭 | 52,454 | 31,361 | 12 | 90 | −1.012 ns / 62 |

候选净减 **7,631 LUT（12.70%）** 与 6,670 FF，BRAM 映射不变；但最差 setup slack 恶化 0.300 ns，仍
未达到 120 MHz 的正 WNS 部署门槛。关闭分支后最差路径落在 Online Softmax/PV 响应选择，原型报告在
远端 `.work/area_priority_20261005/fp16_prune_candidate/`。当前工作树已把原型参数名统一为
`ENABLE_FP16_MIXED_PIPELINE` 并接入 SoC 参数；此处面积数字来自同逻辑的前一版原型命名，精确当前
源码的 SoC 综合和时序仍须复跑。因此这项先列为**面积候选、FPGA 时序未验收**，不作为已完成的部署
收益，也不抵扣最终 80k 指标。

按该 OOC 面积与已验收 Matrix/Vector W4A8-only OOC **51,641 LUT** 粗略相加，候选仍约
**104,095 LUT**，比 Matrix+Complex 80,000 LUT 上限高 **24,095 LUT**。为修复 FP16 裁剪后恶化的时序，
RMS-A8 将 4 个源 lane 的平方乘法先寄存，再在 gamma 响应周期做归约；Online Softmax/PV 将状态 magic
响应先寄存再判断。Complex 全量 Verilator 回归通过，包含 7 元素尾块，RMS-A8 7 元素为 1,057 cycles、
896 元素为 2,389 cycles，流式吞吐未增加任务周期。当前源码 Qwen OOC 重综合将 WNS 从
**−1.012 ns 改善到 −0.417 ns**，最差路径已从 RMS 平方/归约转移至 Q31 quant stream 的
`q31_input_center0_q → q31_s0_value_q`（2 个 DSP48E1、3 级 CARRY4）；LUT 从 52,454 增至 52,875，
FF 从 31,361 增至 31,522。面积仍较 FP16 开启基线低 7,210 LUT，但 WNS 仍为负，因此当前不能将
FP16 裁剪列作已验收 FPGA 配置，也不提交该候选。报告与 DCP 位于远端
`.work/area_priority_20261005/complex_current_rtl_exact/out/pruned_retime/`；回归命令为
`make -C rtl/engines complex`，SoC lint `make -C soc lint-integration` 退出码为 0。

随后用 QMul 的 ABI 范围把中心化乘数试收窄到 16×16，QMul INT8/INT16 回归均通过，但 OOC LUT
**52,875→52,978（+103）**、FF 31,522→31,458（−64）、DSP 90→86；WNS **−0.417→−0.493 ns**，
最差路径转到 `opcode_q → q31_input_value_q` 的 18 级逻辑。它节省了 4 个 DSP，却增加 LUT 且没有
修复时序，故已撤回，不进入默认 RTL。候选报告保留在远端
`.work/area_priority_20261005/complex_current_rtl_exact/out/pruned_qmul16/`。

下一步先切短 Complex quant 的 opcode/输入选择路径，再重新综合确认时序；面积方面仍需在 Matrix PE array、
requant 和 Complex controller 上寻找更大级别可归因压缩。当前统一快照尚未完成 Matrix+Complex 同顶层
综合，不能声称 80,000 LUT 目标达成。历史 SoC 遥测中的 Matrix/Complex 同周期重叠约 1.2–1.7%，
Matrix 窗口 PE slots 满载；因此不能仅凭 Complex-only 区间削减 PE，必须用完整 DDR-timed token A/B
证明 token 周期不增加。已有预取窗口扩大实验也没有缩短同一 position 的完整周期，调度优化继续以
完整 DDR-timed token A/B 为准。

### 7.48 SoC 实际 W4A8-only Matrix/Vector OOC 与计数器重写候选（2026-10-05）

为避免使用通用 Matrix 参数误判部署面积，本轮按 SoC 当前参数
`SCALAR_ENABLE=0, VECTOR_ENABLE=0, MATRIX_W4A8_ONLY=1` 重新运行远端 OOC。当前 Matrix/Vector 为
**51,641 LUT / 48 RAMB36+17 RAMB18 / 48 DSP**，WNS **+0.158 ns**，setup 无失败端点。层级热点为：
Matrix engine 49,700 LUT；MQR4 controller 14,559 LUT；Direct array 35,127 LUT，其中 PE 阵列
16,705、MQR1 requant pipeline 7,760、Direct controller 自身 6,376 LUT。报告位于远端
`.work/area_priority_20261005/mv_countdown_soc_profile/`。该配置没有 LUTRAM，主要状态阵列成功映射到
BRAM。

与当前 Qwen Complex 精确 profile 的 **52,875 LUT** 相加，两个 OOC block 为 **104,516 LUT**，比
Matrix+Complex 的 80,000 LUT 上限多 **24,516 LUT**。Complex 当前 WNS 为 −0.417 ns，因此组合目标
仍未达到；OOC 加和只用于分块预算，不等价于全 SoC 实现结果。

针对 Direct controller 的 group-index carry/compare 扇出，曾试验用 `groups_remaining` 倒数计数替代
`group_index + 1 < group_count`，避免该判断经过高扇出预取、L1 ready 和 bypass-cache 更新控制。对应
`matrix-direct-array` 全回归通过，K=256、896、1024、1280、4864 的 grouped W4A8 case 计算周期与 PE
窗口统计均未改变，PE 活跃窗口为 100%。但实际 SoC W4A8-only OOC 仍为 **51,641 LUT / +0.158 ns**，
没有可测面积收益；因此已撤回 RTL 和测试中的计数器改名，不保留为优化提交。通用参数的 OOC 数值
不用于 A/B，因为它与 SoC 参数和旧报告快照不一致。

面积预算结论：小型控制比较优化不足以闭合 24.5k 缺口。后续优先验证 MQR4、PE context/读取网络、
Complex controller 的结构级裁剪；任何减少 PE/lane 的方案都要同时通过矩阵窗口重叠、group 预取、
120 MHz 正 WNS 和 DDR-timed token A/B，不以单模块 LUT 下降作为验收。

### 7.49 W4A8 MQR1 四 lane 面积候选与时序拒收（2026-10-05）

尝试把 SoC 专用 W4A8 compact-C 的 MQR1 从 8 个结果 lane 减为 4 个，每拍完成 4 列、16 列分四拍。
为避免动态输出 bit-slice 产生大写回 mux，候选再将四 lane 响应展开到固定 16 列位置，以固定 bit-slice
更新结果和部分和。远端 Vivado OOC 在同一当前源码快照、`SCALAR=0/VECTOR=0/W4A8_ONLY=1`、
`xc7a200tfbg484-3`、8.333 ns 下进行了 8-lane 基线与 4-lane A/B：

| 配置 | LUT | FF | RAMB36 + RAMB18 | DSP | Setup WNS / 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 lane 基线 | 51,641 | 36,088 | 33 + 17 | 36 | +0.158 ns / 0 |
| 4 lane，动态索引回写 | 52,617 | 34,425 | 33 + 17 | 36 | +0.012 ns / 0 |
| 4 lane，固定列展开 | 49,458 | 34,273 | 33 + 17 | 36 | −0.327 ns / 74 |

固定列版本净省 **2,183 LUT（4.23%）**，但最差路径转至 MQR4 的 `common_shift_q → accum_shift/align_overflow`
网络，setup WNS 为负，因此不能作为 FPGA 部署实现。功能仿真中 grouped W4A8 的 K=256/896/1024/1280/4864
结果全部通过；PE 窗口仍为 100%。K=4864 用例由 3,585 增至 3,661 cycles（+76，+2.12%），增加量是每个
AWQ group 的两拍额外 MQR1 发射。该变体未通过时序，未保留在工作 RTL；不提交为正向面积优化。

固定列版本 OOC 报告在 `.work/area_priority_20261005/mv_4lane_staticexpand/`，同快照基线在
`.work/area_priority_20261005/mv_8lane_baseline_current/`。该实验显示，仅缩窄 MQR1 lane 并不足以降低
部署面积：必须把固定列写回节省的 LUT 与 MQR4 路径时序一起处理，并重新核验 group prefetch 和整 token
延时，方可重试。

### 7.50 MQR4 共享左移器收窄到 64 bit 的反例（2026-10-05）

尝试把 MQR4 多用途缩放通路的 80-bit 变量左移器、左移结果寄存器和部分和对齐寄存器改为 64 bit，
另加按 shift amount 选择的 signed/unsigned 溢出检测，避免把 64-bit 有效数据连同 16-bit 扩展位一起移位。
完整 MQR4 engine、wide reduce、profile stream、group pipeline 和 descriptor 回归均通过，输出及现有
流水周期保持不变。

远端 `xc7a200tfbg484-3` W4A8-only Matrix/Vector OOC 结果为 **52,485 LUT / 36,095 FF / 33 RAMB36 +
17 RAMB18 / 48 DSP**，setup WNS **+0.151 ns**、setup/hold 失败端点均为 0。相同当前快照 80-bit 基线
为 **51,641 LUT / 36,088 FF / 33 RAMB36 + 17 RAMB18 / 48 DSP**，WNS **+0.158 ns**。该改写反而增加
**844 LUT（1.63%）**，时序余量也少 0.007 ns，说明溢出检测逻辑抵消了缩窄 shifter 的收益。候选已撤回，
不作为面积优化提交。报告保留在远端 `.work/area_priority_20261005/mqr4_64bit_shift/`。

### 7.51 Qwen Complex 慢控制器裁剪的功能下界与时序复核（2026-10-05）

Q25FUL2 指令图中 `NORM` 仅有 8 条，均属于最终 RMSNorm 的分段 reduction/output；其余 Complex
工作由流式算术、RoPE、RMS-A8、在线 Softmax/PV、argmax 和量化通路承担。当前 Qwen OOC profile
关闭通用 SUM、通用 Softmax/STAT 和 FP16 mixed pipeline，并只保留慢控制器的 NORM 路径。远端
Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns / 0.235 ns uncertainty 的 OOC 为 **48,629 LUT、
31,170 FF、12 RAMB36、90 DSP、450 LUTRAM**。Setup WNS **−0.600 ns**、TNS **−5.033 ns**、220
个失败端点；hold WHS **−0.052 ns**、177 个失败端点。因此当前 NORM-only 控制器既未达到
120 MHz，也不能作为可部署 profile。

同一候选中慢控制器层级为 12,751 LUT，Complex datapath 为 2,548 LUT，RoPE 专用通路为 195 LUT，
控制请求 FIFO 另占约 365 LUT。彻底移除慢控制器的对照只有 **29,223 LUT**，但会拒绝上述 8 条
最终 Norm 指令，属于不具备模型功能的面积下界；不能作为正向优化。当前 W4A8-only Matrix/Vector
OOC 为 **51,641 LUT / WNS +0.158 ns**，与功能保留的 NORM-only Complex 候选相加仍为
**100,270 LUT**，比 Matrix+Complex 80,000 LUT 上限高 **20,270 LUT**。两者是独立 OOC 数字，不
替代 SoC 顶层报告。

这次结果否决“直接关掉通用慢控制器即可满足面积目标”的判断。后续裁剪需要先把最终 Norm 改为
已有流水算子或专用小控制通路，并在相同输入、gamma、epsilon、量化参数和输出舍入合同下完成
CModel/RTL 对照；只有其功能等价后才重新测 Complex OOC。矩阵侧仍需对 MQR4 控制/缩放网络和
Direct/MQR1 大层级做结构重构；不能以单独删 lane、降低峰值或未通过时序的 4-lane MQR1 版本充当
已完成面积收益。本节记录的是未通过的筛选证据，没有产生可接受的面积提交。

### 7.52 Qwen NORM 专用 profile 裁掉 raw FP32 NORM 分支（2026-10-05，收益有限）

Qwen25 静态图的 `NORM` 使用切片参数合同；raw FP32 NORM 是通用控制器兼容 ABI，不在该图中发射。本轮给 `npu_complex_controller` 增加默认开启的 `ENABLE_RAW_FP32_NORM` 参数，并只在 SoC Qwen NORM-only controller profile 中关闭。通用/default Complex 保持原行为，非法/不支持的操作仍按现有 profile 检查拒绝。

同一远端 Vivado OOC 源快照、`xc7a200tfbg484-3`、8.333 ns 约束下，裁剪前后结果为：

| Qwen NORM-only Complex | LUT | FF | RAMB36 | DSP | Setup WNS / 失败端点 | Hold WHS / 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw FP32 NORM 保留 | 48,629 | 31,170 | 12 | 90 | −0.600 ns / 220 | −0.052 ns / 177 |
| raw FP32 NORM 裁剪 | 48,335 | 31,177 | 12 | 90 | −0.600 ns / 246 | −0.025 ns / 114 |

该特化净减 **294 LUT（0.60%）**，setup 最差 slack 未变化，hold slack 改善 0.027 ns；但 setup 失败端点反而增加 26 个，仍不能通过 120 MHz，故它只是模型 profile 的小幅静态裁剪，不构成 FPGA 部署验收。复用现有 `make -C rtl/engines complex` 与 SoC integration lint 检查通过；综合报告位于远端 `.work/area_priority_20261005/complex_norm_no_raw_fp32/`。

按匹配的 W4A8-only Matrix/Vector OOC 51,641 LUT 与该 Complex profile 48,335 LUT 相加为 **99,976 LUT**，比 Matrix+Complex 80,000 LUT 预算多 **19,976 LUT**。这是两个独立 OOC 模块面积的阶段性估算，不代表 SoC 顶层结果；当前主要任务必须转向 MQR4/MQR1、PE 操作数与上下文外围、以及 Complex NORM 专用控制路径的结构级压缩。后续面积候选应同时报告功能回归、矩阵/Complex 活跃窗口和 120 MHz 时序，不能把本次 294 LUT 作为目标已收敛。

### 7.53 MQR4 缩放/RNE lane 4→2 的快速拒收（2026-10-05）

为估算裁掉一半 MQR4 scale-multiply/final-RNE 并行资源的代价，临时把
`npu_matrix_mqr4_controller` 的 `SCALE_LANES/SCALE_LANE_COUNT` 从 4 改为 2，并只运行 MQR4 execution、group-pipeline、descriptor 三组 RTL 回归。仿真在 `FINAL0 col=14` 立即出现错误（输出 0，期望 −960），因此说明目前四 lane 合同还存在固定 lane 映射/写回假设，不能只改并行宽度。该试验未进入综合，代码已恢复到四 lane；不把面积下降或吞吐保持作为已验证结论。若以后要继续，必须先把 lane mask、列索引、写回和尾块都参数化，再完成完整 MQR4 与 Direct Array 回归，并测完整 SoC DDR-timed token 周期后才综合。

### 7.54 W4A8 PE 累加状态合并（2026-10-05，OOC 正向）

W4A8 PE 的八个 4×8 乘积树先形成两组 24-bit 部分和；两组只为乘法器排布服务，输出边界本来就要相加。本轮在每个 PE 的上下文 RAM 写回前合并两组部分和，保留一个 24-bit dot-product 状态，并仍将 32-bit C seed 单独保存，因此每项状态由 80 bit 降为 56 bit。合法 Direct W4A8 的 K 上限为 4864，最坏绝对点积不超过 `4864×8×128=4,980,736 < 2^23`，24-bit 有符号状态足够；C seed 未并入该界限，仍保持原 32-bit 精度。此改写没有减少乘法器、lane、相位或每拍 MAC 数。

本地回归通过：`make -C rtl/engines matrix-direct-array`、`matrix-direct-array-w4a8-profile`、`matrix-mqr4-exec`、`matrix-mqr4-group-pipeline`、`matrix-mqr4-desc`；代表性 Qwen K=4864 分组 GEMM 仍为 3,585 cycles，PE active/available 均为 9,728。SoC `make -C soc lint-integration` 退出码为 0（工具仍报告既有宽度/命名等 lint warning）。远端 Vivado 2024.2、`xc7a200tfbg484-3`、W4A8-only Matrix/Vector OOC、8.333 ns 时钟与相同脚本对比如下：

| PE context 状态 | LUT | FF | BRAM tile | DSP | Setup WNS | WHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 两个 24-bit partial + 32-bit seed（基线） | 51,641 | 36,088 | 41.5 | 48 | +0.158 ns | +0.013 ns |
| 合并为一个 24-bit partial + 32-bit seed | 50,864 | 35,689 | 33.5 | 48 | +0.158 ns | +0.013 ns |

结果净减 **777 LUT（1.50%）**、399 FF 与 8 BRAM tile，setup/hold slack 与基线相同；Direct 计算窗口周期和 PE 利用率未变。报告位于远端 `.work/area_priority_20261005/mv_w4a8_single_accum/`。它是正向 Matrix OOC 面积点，但尚非 SoC 顶层实现验收。按 Qwen Complex 48,335 LUT 的 OOC 数字相加，Matrix+Complex 为 **99,199 LUT**，离 80,000 上限仍差 **19,199 LUT**；下阶段继续压缩 PE context外围和 Complex 慢控制器，同时保留 DDR 计时性能合同。

### 7.55 W4A8 C seed 与点积状态合并候选拒收（2026-10-05）

在 7.54 的单个 24-bit dot 状态上继续尝试把 INT32 C seed 并入 33-bit 累加状态。PE 定向仿真覆盖负/正非零 seed、四个上下文 bank 与 K=8191 正负累加边界，结果通过；W4A8 profile 的 K=4864 周期及 PE active/available 计数不变。

远端相同 Vivado 2024.2、`xc7a200tfbg484-3`、W4A8-only OOC、8.333 ns 约束下，候选为 **48,745 LUT / 35,296 FF / 17 RAMB36 + 1 RAMB18**，相对 7.54 的 50,864 LUT 减少 2,119 LUT（4.17%）、393 FF 和 16 个 RAMB36 tile。可是 setup WNS 从 `+0.158 ns` 降至 `−0.159 ns`，出现 1 个失败端点；关键路径落在 MQR4 scale 对齐控制而非 PE 累加器。候选 placement/phys-opt 的未完整 SoC 估算也未显示正时序。

因此该候选虽有明显存储与 LUT 收益，仍不满足 FPGA 可部署优先条件，已从生产 RTL 撤回；`npu_matrix_outer_pe.sv` 保持 7.54 的 56-bit context。综合和放置报告保存在远端 `.work/area_priority_20261005/mv_w4a8_folded_c33/`。后续若要恢复该优化，应先拆短 MQR4 对齐路径，再用同一顶层/约束完成正时序和功能验收；不能把该候选计入当前面积目标进度。

### 7.56 W4A8 PE 状态合并回归撤销（2026-10-05）

补充边界复核后，7.54 的“两个 24-bit partial 合并为一个 24-bit 状态”并不满足全输入范围的数值合同，7.54 的面积收益不能计入有效结果。将 C seed 保持独立并不能规避 PE 自身累加器边界：K=8191 的正累加定向用例在合并版得到 −2,048，期望值为 16,775,168；W4A8 grouped profile 也出现中间值不符（−16,777,252 对 −36）。进一步尝试扩为 26-bit 合并状态及调整符号扩展后，grouped/boundary 检查仍分别出现不匹配，最后一个负边界用例差 1。故不保留这些候选，也不以未通过完整功能合同的综合数字宣称面积优化。

生产 RTL 已恢复为两个 24-bit partial 累加 lane 加独立 32-bit C seed。恢复后运行 `make -C rtl/engines outer-pe-w4a8-compact matrix-direct-array-w4a8-profile matrix-direct-array`：PE seed 定向检查通过；W4A8 grouped K=256/896/1024/1280/4864 全部通过，K=4864 为 3,547 cycles、PE active/available 均为 9,728；通用 Direct Array 回归通过。当前有效 Matrix OOC 回到 **51,641 LUT / 36,088 FF / 41.5 BRAM tile / 48 DSP**，8.333 ns 下 setup WNS **+0.158 ns**、WHS **+0.013 ns**。与 Qwen Complex 48,335 LUT OOC 合计 **99,976 LUT**，比 80,000 上限高 **19,976 LUT**。7.54 与 7.55 的候选记录仅作失败实验历史，不能作为当前面积/时序状态；下轮应从有效基线继续寻找不改变 MAC 吞吐及位精确语义的结构级收益。

### 7.57 W4A8 FPGA profile 将 4×8 leaf 乘法映射到 DSP（2026-10-05，OOC 正向）

Matrix/Vector OOC 的 4 个物理 PE 共包含 32 个 4×8 乘法 leaf。新增参数 `FPGA_DSP_ENABLE`，默认关闭；仅由 `W4A8_ONLY` FPGA profile 打开。在该部署 profile 中，leaf 的乘法仍由普通 `*` 表达式描述，并通过 Vivado `use_dsp` 属性把 32 个 leaf 映射到 DSP48，减少 LUT 乘法逻辑。通用多位宽路径和默认综合配置仍走原有综合器选择。该映射不改变 PE 数、乘积位宽、流水寄存器、发射间隔或每周期 MAC 数；它是 FPGA 资源映射选项，不代表 ASIC 门级面积结论。

本地回归命令 `make -C rtl/engines outer-pe-w4a8-compact matrix-direct-array-w4a8-profile matrix-direct-array` 退出码为 0。W4A8 K=4864 grouped case 仍为 3,547 cycles，PE active/available 均为 9,728；通用 INT8/INT16 与 Direct Array 回归也通过。远端 Vivado 2024.2、`xc7a200tfbg484-3`、`SCALAR_ENABLE=0/VECTOR_ENABLE=0/MATRIX_W4A8_ONLY=1`、8.333 ns 时钟及相同 OOC 脚本的 A/B 为：

| Matrix/Vector W4A8-only | LUT | FF | RAMB36 + RAMB18 | DSP | Setup WNS / 失败端点 | Hold WHS / 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DSP 映射关闭 | 51,641 | 36,088 | 33 + 17 | 48 | +0.158 ns / 0 | +0.013 ns / 0 |
| 32 个 4×8 leaf 映射 DSP48 | 50,344 | 36,085 | 33 + 17 | 80 | +0.107 ns / 0 | +0.013 ns / 0 |

净减 **1,297 LUT（2.51%）**，FF 少 3，BRAM 不变；增加 32 个 DSP48（器件总量 740），setup slack 减少 0.051 ns 但仍为正，hold slack 不变。候选报告位于远端 `.work/area_priority_20261005/mv_w4a8_leaf_dsp_profile/`，功能回归记录在本地 `.work/area_priority_20261005/rtl_regression.log`。

该局部收益不足以闭合 80,000 LUT 目标：与 Qwen NORM-only Complex 的 48,335 LUT OOC 相加为 **98,679 LUT**，仍高出 **18,679 LUT**；这是独立 OOC 加和，不是 SoC 最终面积。相同候选 RTL 的 SoC 120 MHz 综合已在远端后台启动，PID `1458913`，日志 `.work/logs/soc_w4a8_dsp_profile_synth_20261005.log`；须以其 Matrix/Vector、Complex 层级 LUT 与时序报告确认是否可部署。未获得 SoC 报告前，本项仅作为已通过 OOC 的 FPGA profile 面积优化，不宣称全 SoC 达标。

### 7.58 W4A8-only 结果缓存缩至 33 bit（2026-10-05，Matrix OOC 正向）

W4A8-only 部署 profile 中，Direct Array 的 256 项 `result_tile_q` 原按通用路径保存 48-bit 值。该 profile 的 K 上限为 16,384；有符号 INT8 激活与中心化 affine INT4 权重满足单项乘积绝对值不超过 `128×15`，完整点积上界为 `16,384×128×15 = 31,457,280 < 2^25`。初始 C 保持独立的有符号 INT32 值，因此结果暂存保留一位保护位，共 33 bit；输出端按 bit[32:31] 做 INT32 饱和。非 W4A8 profile 仍使用原 48-bit 存储和输出逻辑，PE 数量、MAC 数、分组顺序和发射周期不变。

Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz、`SCALAR_ENABLE=0/VECTOR_ENABLE=0/MATRIX_W4A8_ONLY=1` 的同脚本 OOC A/B：48-bit 基线为 **50,344 LUT / 36,085 FF / 41.5 BRAM tile / 80 DSP**，33-bit 候选为 **48,356 LUT / 36,059 FF / 41.5 BRAM tile / 80 DSP**。净减 **1,988 LUT（3.95%）**、26 FF；Setup WNS 从 `+0.107 ns` 到 `+0.137 ns`，WHS 均为 `+0.013 ns`，无 setup/hold 失败端点。报告分别在 `.work/area_priority_20261005/mv_baseline48_20261005/` 与 `.work/area_priority_20261005/mv_narrow33_20261005/`。

功能检查方面，通用 Matrix Direct Array 全回归通过；W4A8-only `+only_grouped_profile` 的 Qwen K=256/896/1024/1280/4864 用例全部通过，K=4864 的 PE active/available 均为 9,728；窄结果正负饱和、INT32 边界和 MQR partial 定向检查也通过。全套 W4A8-only engine bench 仍有非分组 requant 场景报 `status=2/state=23`；以 HEAD 48-bit datapath 重跑会复现，属于基线已有的 profile/bench 不兼容。故目前证明了部署相关分组场景通过，但不能宣称全套 W4A8 profile 回归通过。

与 Qwen Complex OOC **47,649 LUT** 相加，当前两单元约 **96,005 LUT**，仍超出 80,000 上限 **16,005 LUT**；这是 OOC 估算和，不是 SoC 顶层综合结果。下一步优先检查 Matrix 控制器与 MQR4 requant 的重复译码/并行乘法资源，再评估 Complex NORM 控制路径；每个候选均以同配置 OOC 面积、100 MHz 时序和有效功能合同共同验收。

### 7.59 Dynamic A8 INT8 RNE 缩窄（2026-10-05，Complex OOC 正向）

`npu_complex_dynamic_a8_stream` 原先为每个 lane 构造完整 40-bit quotient、remainder、halfway，舍入后还递增 40-bit 商；但最终输出是有符号 INT8 饱和值。本轮将该路径改为 8-bit 商、一个溢出标志、guard/sticky 位和 8-bit RNE 增量。sticky 前缀只描述乘积低位，移位量采用小索引，避免大位宽可变掩码和全宽进位链。饱和判定同时检查舍入前溢出与舍入后的 INT8 边界。移位大于 40 时按 RNE 数学合同输出零，修正了旧实现把任意非零乘积误舍入为 1 的边界错误。

完整 Complex 仿真 `make -C rtl/engines complex OBJ_ROOT=.work/area_priority_20261005/complex_dynamic_a8_rne_candidate` 通过；额外加入 2,048 组 40-bit 乘积/移位对照，覆盖全部 0–255 移位值，并与独立宽商、余数及 halfway 参考逐项比对。该改动不增减流水级或指令周期。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、Qwen Complex OOC、8.333 ns 时钟下，与同一配置基线比较：

| Complex Qwen OOC | LUT | FF | RAMB36 | DSP | Setup WNS / 失败端点 | Hold WHS / 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 47,649 | 31,134 | 12 | 90 | −0.099 ns / 6 | −0.052 ns / 177 |
| Dynamic A8 RNE 缩窄 | 46,501 | 31,142 | 12 | 90 | +0.115 ns / 0 | −0.052 ns / 177 |

净减 **1,148 LUT（2.41%）**；其中 Dynamic A8 stream 从 **4,491 降至 3,346 LUT**。Setup slack 改善 0.214 ns 且无 setup 失败端点，原有 OOC hold 失败数和最差值未恶化。报告位于远端 `.work/area_priority_20261005/complex_dynamic_a8_rne_20261005/`。该 OOC 为综合与 `opt_design` 结果，hold 仍需 SoC 放置布线确认，不能据此宣称 FPGA 顶层时序已验收。

以当前 Matrix/Vector W4A8-only OOC **48,356 LUT** 相加，Matrix+Complex 约 **94,857 LUT**，仍高于 80,000 LUT 目标 **14,857 LUT**。因此本项是有效的局部面积与 setup 收益，不代表总面积收敛；继续优化必须保护 W4A8 MAC 吞吐，并用同一 DDR-timed 完整 token 对比确认调度/窗口重叠没有退化。

### 7.60 Qwen RMSNorm function 常量化候选拒收（2026-10-05）

尝试在 Qwen NORM-only 慢控制器中把内部 function 选择固定为 RMSNorm function 6，同时保留对 descriptor 原始 function 字段的合法性检查。此候选对默认通用 Complex 的功能回归没有影响，但只运行默认参数的全量 Complex 仿真不能覆盖 Qwen 专用参数组合，因此不把该回归作为 profile 特化的完整功能证明。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、Qwen Complex OOC、8.333 ns 下，候选相对 7.59 基线从 **46,501 LUT / 31,142 FF** 降为 **46,203 LUT / 30,884 FF**，少 298 LUT 与 258 FF；但 Setup WNS 从 **+0.115 ns** 降到 **−0.217 ns**，setup 失败端点从 0 增为 32。Hold 从 177 个失败端点、WHS −0.052 ns 改善到 114 个、WHS −0.025 ns，仍未通过。最差 setup 路径位于 Online Softmax/PV 的地址/cache 响应选择链，与被裁剪的 Norm function 分支无关，说明共享布局扰动带来了时序回归，有限的 LUT 收益不足以接受该结果。

故此常量化特化已从工作 RTL 撤回，不进入部署 profile。报告保留在远端 `.work/area_priority_20261005/complex_norm_const_candidate_20261005/`。后续如再试，应先解决 Online Softmax/PV 关键路径，且需加入 Qwen 专用 function-6/非法 function descriptor 的定向 RTL 测试；面积收益必须和正 Setup WNS、SoC 放置布线时序共同验收。

### 7.61 Qwen stream-only Complex 面积下界与部署门槛（2026-10-06）

使用相同 Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns / 0.235 ns uncertainty 的 OOC 脚本，对当前 SoC Qwen profile 复测：Matrix/Vector `SCALAR_ENABLE=0, VECTOR_ENABLE=0, MATRIX_W4A8_ONLY=1` 为 **48,356 LUT**，Setup WNS **+0.137 ns**、Hold WHS **+0.013 ns**，setup/hold 均无失败端点；Complex `qwen` profile 为 **46,501 LUT**，Setup WNS **+0.115 ns**、无 setup 失败端点。按独立 OOC 加和为 **94,857 LUT**，距离 Matrix+Complex 80,000 LUT 限额还差 **14,857 LUT**。这是两模块 OOC 估算，不是 SoC 顶层实现结果。

为量出裁掉 NORM-only 慢控制器的收益，对 `qwen_stream` profile 进行综合：初版 Complex 为 **30,294 LUT**，相对 Qwen NORM-only profile 减少 **16,207 LUT**；与 W4A8-only Matrix 相加为 **78,650 LUT**。初版存在 Setup WNS **−0.206 ns**、1 个失败端点，Hold WHS **−0.016 ns**、136 个失败端点。

随后针对 `u_online_softmax_pv` 做了两项时序和面积调整：NUM 累加器缓存命中改为比较目标基址与 32-bit lane-pair 索引，命中数据由 lane 奇偶选择 64-bit 字的高/低半字；INT16 chunk 最大值的规格转换结果先寄存，再在下一状态与历史最大值比较，隔开 leading-bit 归一化、FP32 比较和选择路径。完整 `make -C rtl/engines complex` 回归通过。重新对 `qwen_stream` profile 执行 OOC 后，Complex 为 **30,162 LUT**，比初版减少 **132 LUT**；Setup WNS **+0.573 ns**，setup 失败端点为 0；Matrix/Vector 仍为 **48,356 LUT**，两者独立 OOC 加和为 **78,518 LUT**，比 80,000 上限低 **1,482 LUT**。最差 setup 路径已转移到 `u_dynamic_a8_stream` 的 INT8 absmax 部分归约（11 级，数据路径 7.484 ns，路由估算 5.238 ns）。OOC Hold WHS 仍为 **−0.016 ns**、136 个端点，必须以完整 SoC 实现/布线结果确认 hold 修复，不能据此宣称 FPGA 时序全通过。结果文件在 `.work/area_priority_20261006/complex_qwen_stream_chunkmax_pipe/`。

该 profile 仍有明确功能缺口：当前 Qwen 导出器仍生成 8 条分片最终 `NORM`，再执行 `REQUANTIZE`（`qwen25_static_full_token.py` 的 `full.final_norm.*` 序列）；`qwen_stream` 关闭 NORM controller 后会拒绝这些命令。因此 **78,518 LUT 是未覆盖最终 Norm 的功能下界，不是可部署结果**，也不能代表 SoC 顶层综合面积。完整 Qwen/SoC 功能包与 120 MHz SoC 综合通过前，不改变生产参数、不将 80,000 LUT 目标标记为达成。

后续应先把最终 RMSNorm 与 per-token A8 输出融合到现有 `RMS_A8` 流水通路，逐位比较完整 hidden row 的归一化/量化结果及 MQR4 消费状态；同时拆分 Softmax/PV 的地址/cache-hit 关键组合链，再重跑 Complex OOC、完整 Qwen 指令回归和 SoC 120 MHz 综合。流式最终 Norm 还可减少 8 条 NORM 与 4 条 REQUANT 指令的尾部窗口，只有完整对话 token 周期不回退、输出一致、Matrix PE 发射率不下降时，才以窗口重叠收益支持移除慢控制器。

### 7.62 最终 RMS_A8 静态输出 scale 与 stream-only SoC 综合候选（2026-10-06）

按 7.61 的面积下界实施了最终 `RMS_A8` 静态输出 scale 模式：Qwen 尾段把 8 条 `NORM` 与
4 条 `REQUANTIZE` 合并为 1 条 `RMS_A8`，M4TS `flags=2` 从 QNorm 读取编译期确定的 INT8
输出 scale。由此可让 SoC 综合选择 `COMPLEX_QWEN_PROFILE=2`，同时移除 legacy 与 NORM-only
控制器；图级回归确认完整 Qwen Complex opcode 集中没有剩余 `NORM`，其余量化、RoPE、Softmax、
ArgMax 与 MQR4 通路保留。此模式仍须配套新导出包，未改变默认综合 profile。

当前工作树的独立 OOC 已复核：Matrix/Vector **48,356 LUT**、Complex `qwen_stream`
**29,636 LUT**，合计 **77,992 LUT**，比 80,000 上限少 **2,008 LUT**。Matrix 为
`SCALAR_ENABLE=0/VECTOR_ENABLE=0/MATRIX_W4A8_ONLY=1`，Setup WNS **+0.137 ns**、Hold WHS
**+0.013 ns**，setup/hold 均无失败端点；Complex 为 `qwen_stream`，Setup WNS **+0.573 ns**、
setup 无失败端点，但 OOC Hold WHS **−0.016 ns**、136 个失败端点。报告位于远端
`.work/area_priority_20261006/mv_ooc_current/` 和
`.work/area_priority_20261006/complex_ooc_current/`。因此 OOC LUT 合计已低于门槛，但 Complex
hold 仍未通过，且 OOC 相加不能证明 SoC 顶层可部署。远端仍在运行 `COMPLEX_QWEN_PROFILE=2`
的完整 SoC `AreaOptimized_high` 综合/布线：
`.work/logs/soc_area_stream_only_20261006.log`，构建目录
`.work/area_priority_20261006/soc_stream_only/`。截至本记录，Vivado 尚处于 flattened
`Iterative Area Optimization`，没有产生 utilization/WNS 报告；所以 80k 与 120 MHz 仍未验收，
该候选暂不列为已达标实现。CModel 44 项、Complex RTL 和 compiler 58 项回归通过；32K SoC
语义与新包 token 周期对比仍未完成。

### 7.63 SoC post-synth 面积与 BRAM 溢出实测（2026-10-06）

同一 `soc_stream_only` 快照的 Vivado post-synth 报告已生成。Matrix/Vector 为 **45,529 LUT**，
Complex stream-only 为 **25,054 LUT**，合计 **70,583 LUT**，比 80,000 上限低 **9,417 LUT**；
因此当前主要 SoC 面积瓶颈已经不在两个计算引擎，而在存储和 SoC 其余逻辑。全 SoC post-synth
为 **208,773 LUT**（157,171 logic LUT、51,334 LUTRAM LUT、268 SRL），超过
XC7A200T 的 134,600 LUT 容量。仅 `u_l1buf` 就占 **89,681 LUT**，其中 47,616 为 LUTRAM、
41,799 为逻辑 LUT。

1 MiB L1 设计目标为 256 个 RAMB36，但本次网表只映射到 194 个 RAMB36，另有 **47,616 LUTRAM LUT**
承接溢出的 L1 存储；SoC 总计使用 353 个 RAMB36 与 21 个 RAMB18，而器件只有 365 个 RAMB36。
L1 的 16 个 bank 中，bank 0–2 完全落入 LUTRAM，bank 3 部分落入 LUTRAM；bank 4–15 映射到
BRAM。直接给 L1 阵列强制 `ram_style="block"` 会要求额外 62 个 RAMB36，超过器件剩余容量，
不是单独可接受的修复。报告还显示 post-synth setup WNS **−15.316 ns**、378,486 个违例端点；
脚本因 LUTRAM 总量 51,334 超过 2,000 的硬门禁退出，尚未执行 place/route，不能当作最终时序结论。

最差路径从 DMA descriptor FIFO 的 `desc_q_reg[516]` 到 `rmw_beat_q_reg[0]/CE`，跨越
L1-copy FIFO 的 fast-row 计数、`fast_remaining_elements` 和 `beats_q` 相关组合逻辑；报告为
57 级、23.122 ns 数据延迟（9.092 ns 逻辑、14.030 ns 未布局路由估算）。该路径尚未布局，
但已指明后续要把 DMA 的行剩余量/beat 限制分阶段寄存，保持每拍请求率而缩短控制关键链。

BRAM 占用的主要非 L1 使用者为 Matrix/Vector 32 RAMB36、Complex 8、SoC IMEM 32、DMEM 16、
NPU external descriptor cache 29、task scheduler descriptor table 28、AXI D-cache 8、I-cache 4，
另有少量控制存储。当前优化重点据此转向 descriptor 数据的重复驻留：task scheduler 的每槽
2048-bit descriptor 表与 external descriptor cache 同时保存大 descriptor，二者合计占约 57 个
RAMB36。后续评估用缓存项索引/固定指针替代 scheduler 内的宽 descriptor 副本，并确保缓存项在
任务待发期间不被替换；这样可以避免额外 descriptor DDR fetch，同时释放 BRAM 给完整 L1。任何
缓存压缩都须通过多任务依赖、并发读写、descriptor eviction 定向回归，再重跑全 SoC 报告。

并行启动了 512 KiB L1 的独立 SoC 综合候选，保持 Matrix/Complex 配置及 RTL 不变，仅把 L1 行深减半，
并将该候选的 L1 BRAM 期望数调整为 128。远端 Vivado 任务 PID `1754756`，日志
`.work/logs/soc_area_l1_512k_20261006.log`，构建目录
`.work/area_priority_20261006/soc_l1_512k/`。本次只用于判断 512 KiB 是否能通过 LUT/BRAM/时序门禁；
容量变更是否可接受还要用同一完整对话包实测 DMA 流量、PE 活跃率和 token 周期。

同一远端 Q25FUL2 32K manifest 显示 `l1_bytes=1,048,576`、`max_l1_declared_region_end=1,048,576`，
descriptor 基址为 `0xFFFF0`；常用 `layer_output_l1=0xD7C00`、`argmax_result_l1=0xE0000`。
因此 512 KiB 硬件候选不能直接运行现有包，必须在编译期重排/压缩 L1 生命周期布局并重定位 descriptor、
输出与 ArgMax 暂存。该 manifest 标记 `whole_token_executable=false`，这里只用它确认当前 ABI 的地址上界，
不把它当作可执行性证据。512 KiB 综合若通过，也只说明硬件资源映射可行；后续必须导出紧凑布局包并在同一
DDR 时序 SoC 仿真中验证 token 正确、窗口统计和完整周期，才能接受容量折减。

当前 FPGA 可部署门槛仍未满足：L1 不能有大 LUTRAM 溢出，全 SoC LUT 必须不超过器件容量，
120 MHz setup/hold 需在 placement/route 后通过。不得把 70,583 LUT 的引擎子树结果误报为完整
SoC 面积收敛。

### 7.64 面积优先级与 80k/FPGA 双门槛（2026-10-06）

本阶段将面积设为首要约束：Matrix+Complex 不超过 80,000 LUT，且必须能在 XC7A200T 上部署；
任何裁减都要先通过功能回归，并以同一 DDR-timed 完整 token 的周期与窗口统计检查性能代价。
“矩阵/Complex 子树低于 80k”只是必要条件，不能替代全 SoC LUT、BRAM、LUTRAM 与 120 MHz
实现时序门禁。

当前同一 SoC post-synth 快照的 Matrix/Vector 为 **45,529 LUT**，Complex stream-only 为
**25,054 LUT**，合计 **70,583 LUT**，距 80k 还剩 **9,417 LUT** 余量。Matrix+Complex 预算
已经满足；不应为了继续压低这两个模块而先削减正在满载的 MAC lane。独立 OOC 快照中 Matrix
为 **48,356 LUT**，Complex stream-only 为 **29,636 LUT**，加和 **77,992 LUT**；OOC 与 SoC
post-synth 的统计边界不同，分别保留原始口径，不将两组数字混算。Complex OOC 运行于
`xc7a200tfbg484-3`、8.333 ns 时钟，Setup WNS **+0.573 ns**、无 setup 失败；Hold WHS
**−0.016 ns**、136 个失败端点，因此还需整机物理实现确认 hold 修复。报告在远端
`.work/area_priority_20261006/complex_stream_current/`。

整机 post-synth 为 **208,773 LUT**，高于器件 134,600 LUT 容量；其中 `u_l1buf` 为 **89,681
LUT**，含 **47,616 LUTRAM**。因此当前面积收敛工作的主攻点转到片上存储映射、L1 容量和 SoC
其他非计算逻辑，Matrix+Complex 只接受不破坏既有吞吐合同的局部整理。512 KiB L1 SoC 候选现已
取得 post-synth 报告，实测值和失败项见下方 7.65；它通过了 L1→BRAM 与 M+C 80k 检查，但在
整机 LUT、LUTRAM 和 setup WNS 门槛失败，未执行 P&R。当前 32K Q25 包仍声明 1 MiB L1，descriptor
基址 `0xFFFF0`，因此该硬件候选还必须配套编译器 L1 生命周期压紧和地址重定位，并在 SoC 仿真
验证后才有部署意义。

调度与面积的验收也统一到完整 token：只在完整 SoC 快照上比较 DDR 读写字节、DMA/Matrix/Complex
窗口重叠、PE active/available 和 token wall cycles。历史样本显示 PE 计算窗口利用率可达 100%，
但 Matrix/Complex overlap 仅约 1–2%；更深预取和 epilogue 双缓冲曾增加完整位置周期。故不能
仅为“提高重叠率”增加缓存/控制逻辑，也不能依据不同版本的局部活跃比例削减 PE；若必须让出
计算资源换面积，应明确记录峰值吞吐损失，并确认完整对话性能仍满足项目门槛。

按层级报告复核，L1 溢出的面积不只是 47,616 LUTRAM：bank 0–2 各有约 6.4k 额外逻辑 LUT，
bank 3 也有约 6.1k 逻辑 LUT 与 LUTRAM 混合映射；完整 BRAM bank 的对应逻辑约为 0.6–0.9k LUT。
因此“只减掉 LUTRAM”的 161,157 LUT 估算过于保守。独立 512 KiB L1 OOC 预估的 136,323 LUT
已被同源 SoC post-synth 实测 134,615 LUT 取代；实测比 XC7A200T 上限多 15 LUT，且全设计
distributed RAM 为 2,230 LUT，超过 2,000 门槛 230。512 KiB L1 实际占 17,227 LUT、128 RAMB36，
没有 LUTRAM 或 memory FF。Matrix/Vector 为 44,628 LUT，Complex 为 24,809 LUT，合计 69,437 LUT，
比 80k 限额低 10,563。该候选尚未通过 post-synth 门禁，也未进入 P&R；RTL 的 16-bank 与 32-lane
panel 接口承担带宽合同，不能只为面积直接裁掉。

该 post-synth 快照的 WNS 为 −15.317 ns，最差未布局路径是 DMA fast burst/remaining-beat 控制经
L1-copy payload FIFO 和 RMW 数据选择，到 `rmw_beat_q_reg[0]/CE`，57 级、23.123 ns（9.092 ns
逻辑、14.031 ns 估算路由）。后续需先对 DMA 区域边界和 burst-limit 计算做分阶段寄存，同时保持
每拍发起能力与读写并行；不得以限速/插气泡伪造时序改善。全芯片 distributed RAM 的层级归因约为
SoC 1,778 LUT（cache tag/valid 等双组合读表）和 NPU 452 LUT（scheduler result store 304、Complex
stream FIFO/tag 148）。下一项 A/B 应评估 cache tag 的同步 BRAM 双读组织或缩小 cache 参数，并
用缓存命中率/完整 token 周期判定是否保留。此处是失败候选分析，不是正向面积优化或部署通过记录。

编译器侧也不能只改容量常量：`qwen25_static_full_token.py` 当前固定 `L1_BYTES=1 MiB`，且将
MQR4 参数、共享动态状态、输出 scratch 和 panel ring 放在多个固定 L1 地址，最高使用到 `0xF...`。
512 KiB 包需先完成统一的静态生命周期布局、地址重定位与冲突验证；布局和完整可执行 token 包
未验收前，不能把缩小后的 RTL 记为可部署配置。

### 7.65 512 KiB L1 SoC post-synth 实测与缓存 LUTRAM 收敛候选（2026-10-06）

在 `xc7a200tfbg484-3`、8.333 ns、Vivado 2024.2、`AreaOptimized_high`、Matrix scalar disabled、
Qwen stream-only 条件下，512 KiB L1 的完整 SoC post-synth 报告得到：整机 134,615 LUT、101,755 FF、
296 RAMB36、35 RAMB18、185 DSP；Matrix/Vector 44,628 LUT，Complex 24,809 LUT，合计 69,437 LUT，
低于 80,000 上限。L1 为 17,227 LUT、128 RAMB36、零 LUTRAM、零 memory FF，说明半容量 L1 能在本次
综合约束下完整映射 BRAM。

该网表仍未通过部署门槛：整机 LUT 比 A200 可用的 134,600 多 15；distributed RAM 为 2,230 LUT，
比 2,000 门槛多 230。Tcl 因 LUTRAM 门禁退出，未运行 place/route。Post-synth setup WNS −15.317 ns，
最差估算路径为 DMA descriptor/fast burst limit 经 `u_copy_payload_fifo` 和 RMW 控制后到
`rmw_beat_q_reg[0]/CE`，57 级、23.123 ns（9.092 ns cell delay、14.031 ns estimated net delay）。
这属于未布局报告，不能当作最终布线 WNS；下一轮需拆开 burst 限制和 beat 状态更新，并在可通过
面积门禁后继续到物理实现验证。

LUTRAM 层级归因显示 SoC 约 1,778 LUT，主要为 I/D cache tag/valid 的双组合读阵列；NPU 约 452 LUT，
其中 scheduler result store 304 LUT、Complex stream FIFOs/tag 148 LUT。已在远端启动参数隔离候选：
L1 保持 512 KiB，`ICACHE_ENTRIES=1024`、`DCACHE_ENTRIES=2048`，其他功能参数不变，作业 PID
`1858959`，日志 `.work/logs/soc_area_l1_512k_smallcache_20261006.log`，构建目录
`.work/area_priority_20261006/soc_l1_512k_smallcache/`。该候选用于测量是否能同时收回至少 15 个
logic LUT 与 230 个分布式 RAM LUT；cache 缩小可能改变 CPU miss 行为，面积结果只能作为 A/B 候选，
须再用同一 SoC 对话包评估完整 token 周期后才可接受。此记录是实测基线与在途实验，不是正向优化提交。

### 7.66 DMA 两项 payload FIFO 环形实现 OOC 优化（2026-10-06）

将 `npu_dma_l1_copy_pipeline` 的 64-bit、深度 2 payload FIFO 切换到已有的
`CIRCULAR_DEPTH2` 存储组织。XC7A200T (`xc7a200tfbg484-3`) 远端 Vivado OOC A/B 在相同
FIFO 端口和参数下，普通实现为 **70 LUT / 130 FF**，环形实现为 **39 LUT / 132 FF**，节省
**31 LUT（44.3%）**，增加 2 个控制 FF。远端 `make -C rtl engine-test` 通过，L1 copy 64 B 用时
61 cycles，1 KiB 用时 241 cycles（4 B/cycle），读写重叠标志保持为 1，未观察到接口吞吐下降。

这是 FIFO 局部综合和功能回归结果；完整 SoC 面积及时序 A/B 尚在运行，尚不能把 31 LUT 直接等同
为 SoC 净收益。DMA 最差路径报告的算术/状态逻辑深度仍需独立处理；当前改动只针对 payload FIFO
存储面积，不声称修复 DMA fast-burst timing。

### 7.67 SoC LUT 门禁统一到 Vivado 利用率报告（2026-10-06）

复核 512 KiB L1、小缓存 SoC 候选时发现，同一份 post-synth 网表的 `report_utilization -hierarchical`
顶层报告为 **134,126 LUT**，Matrix/Vector 为 **44,615 LUT**、Complex 为 **24,809 LUT**；而 Tcl
对 `get_cells -hierarchical -filter {REF_NAME =~ LUT*}` 的计数返回 **155,240**。该 cell 查询和器件
资源报告口径冲突，会错误触发 XC7A200T 的 LUT 上限门禁，因此候选在 place/route 前就退出。

SoC 综合脚本现改为从顶层层级利用率行提取 post-synth 与 post-route LUT 数；全芯片和
Matrix+Complex 预算因此统一使用 Vivado `report_utilization` 的同一口径。Tcl 解析器已用样例及远端
真实报告核验，读回顶层 **134,126**、Matrix **44,615**、Complex **24,809**。这项修改只修正资源
统计和门禁，不代表面积下降或 FPGA 部署通过。该快照的 post-synth WNS 仍为 **−15.317 ns**，当前
环形 FIFO SoC A/B 还在综合；必须待其报告完成后再判断面积净收益，并继续修复 DMA 控制关键路径。

为给完整 SoC 留出更多布局余量，已在远端追加 512 KiB L1、`ICACHE_ENTRIES=512`、
`DCACHE_ENTRIES=1024` 的面积隔离综合，保留 4-PE Matrix 和 Qwen stream Complex 配置。作业 PID
`1963856`，日志 `.work/logs/soc_area_l1_512k_tinycache_20261006.log`，目录
`.work/area_priority_20261006/soc_l1_512k_tinycache/`。该候选只用于量出 LUT/LUTRAM 下降幅度；若面积改善，
还需在同一 SoC DDR 对话中检查 CPU cache miss 对 DMA 提交节奏和完整 token 周期的影响，才能决定是否保留。

### 7.68 512 KiB L1 tiny-cache SoC post-synth 更新（2026-10-06）

远端 `soc_l1_512k_tinycache` 报告已生成，配置为 XC7A200T、120 MHz、512 KiB L1、
`ICACHE_ENTRIES=512`、`DCACHE_ENTRIES=1024`、Matrix W4A8-only、Qwen stream-only Complex。
同一 Vivado 层级口径下，SoC 为 **133,838 LUT**（131,865 logic LUT、1,702 LUTRAM、271 SRL）、
101,744 FF、288 RAMB36、35 RAMB18、185 DSP；Matrix/Vector 为 **44,634 LUT**，Complex 为
**24,809 LUT**，合计 **69,443 LUT**。因此 M+C 低于 80,000 限额 10,557 LUT，SoC 综合 LUT
低于 XC7A200T 的 134,600 上限 762 LUT，LUTRAM 低于 2,000 的工作门槛 298 LUT。

该结果相较 512 KiB、小缓存上一份 post-synth 快照的 134,126 LUT 少 **288 LUT**、LUTRAM 少
**208**；Matrix+Complex 净增 6 LUT，说明本轮主要收益来自 CPU cache 面积，而不是计算引擎。
PE 阵列仍保持 4 个有效 PE 配置，不以裁减计算并行度换面积。以上是 post-synth 统计，尚无布局布线
结果，余量也很窄，暂不能宣称达到 FPGA 部署条件。

时序仍是当前硬阻塞：post-synth setup WNS **−15.317 ns**，9,000 个端点失败；最差路径从 DMA
描述符 `desc_q_reg[516]` 到 RMW beat 寄存器的 CE，经过 57 个逻辑级，估算数据延迟 23.123 ns
（逻辑 9.092 ns、未布局路由 14.031 ns）。在增加更多面积实验前，先完成已运行的
`same_space` DMA 预解码 OOC A/B，确认候选的 LUT、WNS 与逻辑深度；随后对 fast-burst/remaining-beat
计算做分段流水，保持每拍接受能力和 DMA 读写重叠，再推进物理实现。当前远端报告位于
`.work/area_priority_20261006/soc_l1_512k_tinycache/{utilization_post_synth.rpt,timing_post_synth.rpt}`。

当前 M+C 子树的下一处面积复核点是 direct-array controller（11,595 LUT，其中 requant pipeline
6,659 LUT）和 PE/datapath（约 18,005 LUT）。后续面积候选必须保留 W4A8 的 4-PE 有效吞吐，并用
同一冻结包检查完整 token 周期及引擎窗口；不因局部 LUT 下降就裁减正在饱和的 PE 或把阶段改成串行。

### 7.69 DMA `same_space` 预解码 OOC A/B（2026-10-06，面积候选拒收）

为减少 L1-copy RMW 读取路径中的实时空间比较，候选在 `ST_CHECK` 锁存 `src_space == dst_space`，
并在读响应阶段消费该标志。XC7A200T、Vivado 2024.2、相同 OOC 约束下，基线为 **5,281 LUT**、
WNS **−0.061 ns**、16 个 setup 失败端点；候选为 **5,284 LUT**、WNS **+0.078 ns**、setup 失败
端点为 0。两边关键路径均为 `desc_i` 到 `fast_dst_region_limit_q`，逻辑级数同为 30；这说明
0.139 ns 的局部变化并非关键路径逻辑级数缩短，且候选增加 3 LUT。

同一候选已包含在 tiny-cache SoC post-synth 快照中，但 SoC 最差路径仍为 DMA descriptor 到 RMW
beat 控制的 57 级路径、WNS −15.317 ns。因此该 A/B 不能解释为整机时序修复，也不是正向面积
优化；暂不为它单独提交面积收益，后续应直接拆分 burst/remaining-beat 组合计算并重新做整机门禁。
OOC 文件位于远端 `.work/area_priority_20261006/dma_same_space_predecode_ab/{baseline,candidate}/`。

### 7.70 1 MiB L1 下 Complex 精简配置与 RMS-A8 缓存缩容（2026-10-06）

将 Qwen stream-only Complex 的 RMS-A8 双缓存从固定 2,048 beat 改为编译期可配置；Qwen hidden
width 896 使用 256 beat（每缓存 2 KiB，容量覆盖 896 个 INT16 元素），generic 配置仍保留
2,048 beat。缓存描述符超过所选容量时返回 `BAD_DESC`，避免静默越界。Complex 配置同时关闭
Qwen 指令流未使用的 legacy slow controller 和 FP16 mixed-FMA 路径；独立 Complex 回归使用
256-beat cache 跑完整 K=896 RMS-A8 数据向量，结果为 **2,389 cycles**，与原有吞吐路径一致；
远端 `make -C rtl/engines complex` 全部通过。

远端 XC7A200T、Vivado 2024.2、`Default`、120 MHz 约束、1 MiB L1、Matrix scalar disabled、
`COMPLEX_QWEN_PROFILE=2`、512/1024 项 I/D cache 的 post-synth hierarchy 报告为：

| 区域 | 总 LUT | Logic LUT | LUTRAM |
| --- | ---: | ---: | ---: |
| Matrix/Vector | 48,398 | 47,678 | 720 |
| Complex | 28,350 | 27,266 | 1,084 |
| Matrix/Vector + Complex | **76,748** | 74,944 | 1,804 |

计算子系统低于 80,000 LUT 上限 3,252。与此前 1 MiB stream-only 2,048-beat 缓存快照的
Matrix/Vector 48,409、Complex 34,527 相比，Matrix 减 11 LUT，Complex 减 6,177 LUT，合计减
6,188 LUT。缓存缩容与 Complex 精简配置使这次 M+C 子目标首次收敛到预算内。

该结果仍**不满足整机 FPGA 部署门槛**。完整 SoC post-synth 为 **164,955 LUT**（148,517 logic、
16,170 LUTRAM）、105,397 FF、356 RAMB36、17 RAMB18、178 DSP；L1 为 28,285 LUT，其中一个
bank 仍有 7,680 LUTRAM，仅映射 6 个 RAMB36，其他 15 个 bank 各映射 16 个 RAMB36。两块
256×64 RMS 缓存也仍由 RAM64M 推断为 LUTRAM，故不能把 `ram_style=block` 属性记作 BRAM 映射
成功。SoC 总 LUT 超出 XC7A200T 的 134,600 上限 30,355，distributed RAM 为 16,170，超过
2,000 门槛；post-synth setup WNS **−14.705 ns**，75,396 个失败端点。Tcl 在 distributed-RAM
门禁停止，未进入 place/route，不能宣称 FPGA 可部署或 120 MHz 通过。

远端综合目录为 `.work/area_priority_20261006/soc_l1_1m_stream_cache256_bram_default/`，层级报告
为 `utilization_post_synth.rpt`、`memory_primitives_post_synth.rpt` 和 `timing_post_synth.rpt`；完整
控制台日志为 `.work/area_priority_20261006/soc_l1_1m_stream_cache256_bram_default.log`。本轮
编译器窗口调度未作未经数值门禁的变更；direct-outer 调度单元测试 4 项通过。现有实测中 DMA
覆盖 Matrix 活跃窗口约 90.86%，跨 chunk Q cache 候选因后续 token 数值错误已回退；下一步应
先从统一 Vivado 层级报告中削减 NPU 控制/存储开销，并解决 BRAM 容量竞争与 DMA 关键路径，再
用同一 DDR 对话 workload 证明窗口重叠提升没有增加 token 周期。

### 7.71 512 KiB L1 SoC 面积档位复测（2026-10-06，未达到器件资源门槛）

为评估保留现有 4-PE Matrix 与 Qwen stream Complex 时 L1 容量能否作为系统面积旋钮，Vivado
入口新增 `NPU_L1_BYTES` 参数，默认仍为 1 MiB；512 KiB 与 256 KiB 均可单独综合，不改变 RTL
默认配置。L1 BRAM 门禁同步改为按容量检查 RAMB36/RAMB18 等价块数，并禁止 L1 LUTRAM 与存储 FF，
避免低容量实验仍被 1 MiB 固定门禁误判。512 KiB 候选使用 XC7A200T、120 MHz、Matrix scalar disabled、Complex stream-only、
RMS-A8 cache 256 beat、I/D cache 512/1024 项，并在远端运行完整 SoC post-synth。

512 KiB 层级面积为 **147,417 LUT**（145,044 logic LUT、2,102 LUTRAM）、102,622 FF、277 RAMB36、
26 RAMB18、178 DSP；Matrix/Vector **47,515 LUT**，Complex **27,505 LUT**，合计 **75,020 LUT**，
满足 Matrix+Complex 80,000 LUT 子预算，余量 4,980 LUT。L1 为 18,035 LUT、128 RAMB36；与 1 MiB
同 profile 的 164,955 LUT 比，总面积减少 17,538 LUT，M+C 保持在预算内。

512 KiB 仍不能用于 FPGA 部署：整机超过 134,600 LUT 上限 **12,817 LUT**，LUTRAM 也超过 2,000
门槛 **102 LUT**；post-synth setup WNS **−14.705 ns**。综合门禁在分布式 RAM检查处退出，未进行
place/route。结果证明单纯把 L1 减半有显著面积收益，但不足以同时满足资源与时序目标；256 KiB
当前正在作为进一步的面积可行性候选综合，尚无结果。容量降低可能增加权重/中间数据的 DDR 重读，
只有后续用固定长对话包验证 token 周期、DDR 字节数和引擎窗口后才能考虑采纳。

512 KiB 远端报告位于 `.work/area_priority_20261006/soc_l1_512k_stream_cache256/`，控制台日志同名
`.log`。本次仅增加可配置综合参数，不改默认 1 MiB 容量。

### 7.72 256 KiB L1 进一步缩容对照（2026-10-06，LUT 无收益）

以 512 KiB 同一综合配置将 `NPU_L1_BYTES` 再减半到 256 KiB。远端 XC7A200T post-synth 顶层为
**147,571 LUT**（145,198 logic LUT、2,102 LUTRAM）、102,629 FF、149 RAMB36、154 RAMB18、
178 DSP；Matrix/Vector **47,497 LUT**、Complex **27,509 LUT**，M+C **75,006 LUT**。对照 512 KiB
的 147,417 LUT，256 KiB 反而多 **154 LUT**，distributed RAM 数量完全相同；WNS 仍为
**−14.705 ns**，TNS −41,525.840 ns。门禁在 LUTRAM 数量超过 2,000 时退出，未进行布局布线。

256 KiB 将存储器资源从 512 KiB 的 277 RAMB36 + 26 RAMB18 降到 149 RAMB36 + 154 RAMB18，减少
BRAM36 等价用量约 64 块，但 LUT 与时序没有改善。相比之下，512 KiB 保留较大的片上驻留空间，
BRAM 也未到 XC7A200T 的上限；因此不继续缩 L1 来换取无用 LUT 面积，优先保留 512 KiB 作为后续
性能与资源对照基线。当前 SoC 仍比 134,600 LUT 上限高 12,971，下一轮面积工作应转向逻辑本身，
重点审查 external descriptor loader（7,703 LUT）、scheduler（7,914 LUT）、DMA（7,612 LUT）和
AXI interconnect（6,041 LUT），再用同一 workload 做吞吐回归。

远端报告在 `.work/area_priority_20261006/soc_l1_256k_stream_cache256/`，控制台日志同名 `.log`。

### 7.73 DMA 控制器预取偏移窄化（2026-10-06，OOC 正向）

DMA stream-prefetch 地址原先由 48-bit 源地址连续经过 beat offset 加法、issued-burst 乘法和第二次 48-bit 加法生成。look-ahead 最多只有两笔，因此改为先在 10-bit beat 域按 0/1/2 笔选择并组合偏移，再移位成 byte offset，最后只做一次 48-bit 地址加法；L1-copy 命令的 packed struct 字段也改为逐字段赋值，减少对字段拼接顺序的隐式依赖。

远端 Vivado 2024.2、XC7A200T `xc7a200tfbg484-3`、相同 OOC 源文件与 10 ns 时钟约束下，对照 `HEAD` 和当前控制器：总 LUT 从 **1,526 降至 1,516**（−10，−0.66%），FF 均为 **2,374**，LUTRAM/BRAM/DSP 均为 0。setup WNS 从 **+2.473 ns** 增至 **+2.851 ns**，两边均无 setup failing endpoint。此结果仅覆盖 DMA controller 与 L1-copy 子模块的 OOC，不等价于整机 LUT/WNS 改善，也尚未证明完整 SoC 的 <100,000 LUT 目标。

远端 `make -C rtl engine-test` 通过，日志 `.work/area_priority_20261006/dma_engine_test_20261006.log`；L1-copy 64 B 为 61 cycles，1 KiB 为 241 cycles（4 B/cycle），读写重叠标志为 1。当前控制器 RTL SHA-256 为 `25aa3833071ef769c6b1e1615f99d2a1b44d565cb2928ad98746bc41dfa224b3`，OOC 报告分别在 `.work/area_priority_20261006/dma_controller_ooc_retry/` 与 `dma_controller_ooc_head_retry/`。全 SoC 的 AreaOptimized_high 与 Default A/B 仍在 timing/synthesis 阶段，最终层级面积及时序待其报告完成后核验。

### 7.74 Scheduler 事件表容量窄化 OOC（2026-10-06，收益不足并恶化 setup）

为检查静态事件 ID 池是否值得从默认 255 项缩小，对当前 scheduler 做临时 OOC A/B：SoC 对应的 `TASK_SLOTS=8` 固定，分别综合 `EVENT_COUNT=255` 与 64；只改 wrapper 参数，没有修改生产 RTL 或编译器 ABI。XC7A200T、Vivado 2024.2、10 ns 约束下，LUT 从 **8,504 降到 8,497（−7）**，FF 从 12,017 降到 12,013（−4），BRAM tile、RAMB18、LUTRAM 与 DSP 均不变。事件表子层仅由 1,164 LUT 降到 1,124 LUT；事件存储仍映射为 4 RAMB18。

setup WNS 从 **−0.454 ns 恶化到 −0.828 ns**，两版各有一个 setup 失败端点。7 LUT 收益远小于全 SoC 47k LUT 缺口，且出现时序退化，因此不接入 SoC 参数，不增加编译器事件上界限制。报告位于远端 `.work/area_priority_20261006/scheduler_event_sweep/event_{255,64}/`；总日志为 `.work/area_priority_20261006/scheduler_event_sweep.log`。

### 7.75 Matrix/Vector 宽面板 FIFO 循环读写（2026-10-06）

`npu_matrix_vector_engine` 的 panel 请求 FIFO 深度为 2、每项 1,107 bit。原 FIFO 用移位方式移除队首，综合出 **1,392 LUT、2,234 FF**。改用 `npu_sync_fifo` 已有的 `CIRCULAR_DEPTH2` 实现后，同一层级变为 **867 LUT、2,226 FF**，减少 **525 LUT**，FIFO 延迟和深度合同不变。

远端同配置 `xc7a200tfbg484-3`、512 KiB L1、I-cache 2,048 项、D-cache 4,096 项、Complex profile 2、`AreaOptimized_high` 的 SoC post-synth 总量从 **134,416 LUT** 降至 **134,295 LUT**；Matrix/Vector 从 **45,123** 降至 **44,645 LUT**。post-synth WNS 从 **−16.538 ns** 改善至 **−11.914 ns**。SoC 综合仍因 LUTRAM 为 **2,230** 超过 2,000 的门槛而未通过；这一项是局部面积和时序正收益，不代表达到 100k LUT 或完成 SoC 时序验收。

远端 `tb_npu_matrix_stream` 通过 12 个任务，accepted/dispatched/done 均为 12，`total task gaps=0`，L1 wait=0；完整运行日志为 `.work/area_priority_20261006/matrix_stream_fifo_circular.log`。同配置原始 SoC 报告位于远端 `.work/area_priority_20261006/soc_512k_dma_offset/`，循环 FIFO 候选位于 `.work/area_priority_20261006/soc_panel_fifo_circular/`。

### 7.76 Qwen SoC profile 剪除未使用的 `MIXED_FMA` 命令流（2026-10-06，Complex OOC 正向）

检查 Qwen2.5 导出的静态指令图后，未发现 `COMPLEX_MIXED_FMA`（opcode 47）；实际 Qwen 图使用 `FP32_MAC`、RoPE、RMS-A8、动态 A8、在线 Softmax/PV 等路径。原 SoC 仍例化了完整 `npu_complex_mixed_fma_stream`，其中包含独立的 descriptor/访存控制、tag FIFO 和多路结果握手。新增 `ENABLE_MIXED_FMA_STREAM` elaboration 参数：通用 Complex 与 `npu_single_core_top` 默认仍开启，仅 Qwen SoC 默认关闭；关断时 opcode 47 沿现有 unsupported-opcode 路径明确返回 `ILLEGAL_OPCODE`。FP32 MAC、共享 FMA lane、FP16 配置开关以及其他 Complex stream 不变。

远端 Vivado 2024.2、XC7A200T、8.333 ns OOC、与 SoC 相同 Complex profile（generic SUM/Softmax、legacy controller 和 FP16 mixed 关闭，Norm fallback 保留，RMS-A8 cache 256 beat）A/B：

| Qwen Complex 配置 | Slice LUT | Logic LUT | LUTRAM | DSP | Setup WNS | Hold WHS / 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed stream 保留 | 27,962 | 27,566 | 396 | 78 | +0.769 ns | −0.016 ns / 104 |
| mixed stream 剪除 | 22,459 | 22,087 | 372 | 78 | +0.769 ns | −0.016 ns / 64 |

本配置 OOC 减少 **5,503 LUT（19.7%）**；setup WNS 不变，hold 失败端点减少 40。通用 `make -C rtl/engines complex` 回归通过，SoC `make -C soc lint-integration` 退出码为 0。随后以 XC7A200T、512 KiB L1、I-cache 2,048 项、D-cache 4,096 项、descriptor cache 256 项、Complex profile 2、`AreaOptimized_high` 完成完整 SoC post-synth：**129,248 LUT**（126,771 Logic LUT、2,206 LUTRAM）、98,337 FF、290 RAMB36、19 RAMB18、185 DSP；Matrix/Vector **44,165 LUT**，Complex **20,392 LUT**，合计 **64,557 LUT**，低于 Matrix+Complex 80k 子预算 15,443 LUT。相较此前记录的 134,295 LUT 快照总量低 5,047 LUT，但当前测量时工作区还有其他已同步的 Matrix/PE RTL 修改，不能把整段差值全部归因于本次 Complex 剪枝；可归因的单模块 OOC 数仍为 5,503 LUT。

整机 post-synth setup WNS 为 **−11.914 ns**，8,665 个失败端点；distributed RAM 为 2,206 LUT，超过既有 2,000 LUT 门槛 206。因此综合在 RAM 门禁处停止，未进入 place/route，既未满足 100,000 LUT 整机目标，也未满足 FPGA 时序门槛。整机层级报告位于远端 `.work/area_priority_20261006/soc_mixed_fma_pruned/`；OOC 对照报告在 `.work/area_priority_20261006/complex_soc_{base,nomixed}/`。

### 7.77 W4A8-only 下静态屏蔽 W6A8 descriptor（2026-10-06，判负并撤回）

尝试在 `W4A8_ONLY=1` 时将 direct-array controller 的 `incoming_w6a8` 译码条件常量化为 0，保留
通用参数关闭时的 W6A8 路径。完整 `matrix-direct-array` 与 `matrix-direct-array-w4a8-profile` 仿真
均通过，但相同 Vivado OOC 配置 `SCALAR_ENABLE=0`、`VECTOR_ENABLE=0`、`MATRIX_W4A8_ONLY=1` 下，
候选从 **47,341 增至 49,541 LUT**（+2,200）；controller 层从 13,987 增至 15,005 LUT，PE 层也
出现少量网表增长。setup WNS 从 **+0.137 ns 降至 −0.531 ns**。因此仅把未由 SoC 包使用的 W6
译码写成参数常量没有减少网表，且恶化 OOC setup；候选已撤回，当前 RTL 保留原行为。

候选和基线报告分别在远端 `.work/area_priority_20261006/matrix_w6_candidate/` 与
`matrix_w6_base/`。该结果提示 W4A8 专用化要围绕 PE、控制状态和 descriptor 合同整体裁剪并作
层级 A/B，局部常量布尔条件不能作为面积收益的替代证据。

### 7.78 L1BUF 同 bank 读写冲突比较窄化（2026-10-06，面积收益不足且 setup 恶化，撤回）

尝试删除所有客户端两两生成的 `request_same_row` 比较矩阵，改为在读写仲裁选出获胜客户端后只比较
两条获胜请求的行地址。`make -C rtl l1-bank-test` 通过，覆盖同 bank 读写、同地址冲突、随机访问和
响应反压。远端 Vivado 2024.2、XC7A200T、512 KiB L1、16 bank、6 clients、8.333 ns OOC 的同源 A/B
结果为：LUT **17,545→17,450（−95，−0.54%）**，FF **3,894→3,891**，BRAM 均为 128 RAMB36，
LUTRAM/SRL 资源不变；setup WNS **−2.462→−2.974 ns**，setup 失败端点 **1,502→829**，hold
WHS 均为 **−0.037 ns**、18 个端点。虽然失败端点计数减少，但最差 setup slack 恶化 0.512 ns，
且 95 LUT 不足以推动全 SoC 100k LUT 收敛，因此撤回 RTL，不作为面积优化合入。两份报告在远端
`.work/area_priority_20261006/l1_alias_ooc/{baseline_run,candidate_run}/`，综合日志为
`.work/area_priority_20261006/l1_alias_ooc/logs/ab.log`。

### 7.79 External descriptor profile-byte 乘法器窄化试验（2026-10-06，LUT 增加，撤回）

尝试将 MQR4 CONTINUE/INLINE profile 字节数计算中的 32-bit 表达式改为 ABI 范围内的
`6×8` 位乘法。集成回归 `external-desc-integration-test` 通过，覆盖外部描述符、CONTINUE、INLINE
与矩阵 descriptor 解码。远端 Vivado 2024.2、XC7A200T、`DESC_CACHE_ENTRIES=256`、8.333 ns 的
同配置 OOC 基线为 **7,712 LUT、4,167 FF、6 DSP、30 RAMB36**，setup WNS **−9.689 ns**、34 个
失败端点。共享乘法器候选为 **8,394 LUT、4,164 FF、0 DSP、30 RAMB36**，setup WNS **−5.472 ns**、
11 个失败端点；保留两条窄乘法支路的候选为 **8,444 LUT、4,181 FF、0 DSP、30 RAMB36**，setup
WNS **−4.273 ns**、11 个失败端点。两候选都将原本可被 Vivado 映射到 6 个 DSP 的乘法网络改为
LUT 实现，导致 LUT 多 **682/732**；尽管 OOC slack 改善，DSP 资源尚有余量，故这两个候选均不满足
本阶段的 LUT 优先门槛，RTL 已撤回。

同一 129,248-LUT SoC 层级报告进一步表明，全 SoC 距 100,000 LUT 仍差 **29,248 LUT**：计算单元
Matrix/Vector 44,165、Complex 20,392（合计 64,557）；L1BUF 17,196、DMA 7,127、external
descriptor loader 5,835、scheduler 5,149；SoC subtree 23,782，其中 CPU core 12,431、AXI
interconnect 6,329。后续不能把零散的十至数百 LUT 编码风格收益当作收敛路径；需要重点量化 PE
上下文读端口/累加存储复制、MQR4 的四路 requant 并行资源以及 SoC 内存互连的实际可裁剪并行度，
再以同一整机 profile 做 OOC 与 SoC A/B。基线和候选报告位于远端
`.work/area_priority_20261006/desc_profile_mul_ooc/{baseline_run,candidate_run,candidate2_run}/`，
日志为 `logs/ab.log` 和 `logs/candidate2.log`。

### 7.80 MQR4 scale/requant 并行 lane 减半（2026-10-06，SoC 100 MHz A/B 待整机报告）

为降低 Matrix/Vector 主面积，尝试将 MQR4 scale、tile-max 和最终 requant 的并行 lane 从 4 路减到
2 路；矩阵乘法 PE 数、输入输出 ABI 和计算结果不变，较宽输出按每批 2 列推进。控制器中的列边界
判断同步使用 lane 数，tile-max 仅对有效的两路做比较。矩阵功能和 MQR4 执行测试通过。

远端 Vivado 2024.2、XC7A200T 的 Matrix/Vector OOC A/B（W4A8 profile、8.333 ns）显示，LUT
**47,341→44,417（−2,924，−6.18%）**，FF **35,749→33,928（−1,821）**，DSP **80→68**；setup WNS
**+0.137→−0.501 ns**，候选有 74 个 setup failing endpoints。MQR4 phase microtest 中，v3 为
**702→814 cycles（+16.0%）**，v4 为 **1,367→1,585 cycles（+16.0%）**。因此该方法以控制器/后处理吞吐
换取可观的 Matrix OOC 面积，不能声称保持了 120 MHz 时序或完整模型性能。

整机候选综合正在远端执行，目标约束为 10.000 ns；只有整机 post-synth LUT、LUTRAM 和 WNS 报告生成后，
才能决定是否保留。第一次临时脚本误用了 8.333 ns XDC，未作为 100 MHz 证据，已终止；正确的 10 ns
运行目录为 `.work/area_priority_20261006/soc_mqr4_2lane_100mhz_corrected/`。3-lane 中间候选已撤回：
其 OOC 面积 **48,909 LUT**，大于 4-lane 基线，MQR4 microtest 也慢约 6.7%，不进入 RTL。

### 7.81 两路 MQR4 候选的 SoC 100 MHz 综合门禁（2026-10-06）

正确使用 10.000 ns 时钟约束完成 XC7A200T SoC 综合，并生成 post-synthesis utilization 与 timing
报告。全 SoC 为 **125,871 LUT**（123,394 logic LUT、2,206 LUTRAM）、96,499 FF、290 RAMB36、19
RAMB18、173 DSP；其中 Matrix/Vector 为 **40,775 LUT**，Complex 为 **20,354 LUT**，二者合计
**61,129 LUT**。L1BUF 为 17,244 LUT，DMA 为 7,127 LUT，任务调度器为 5,155 LUT。相对 100,000
LUT 总目标仍差 **25,871 LUT**，因此这版还没有达到 FPGA 部署面积目标。

该轮报告没有通过现有 **2,000 LUTRAM** 门槛：实现了 2,206 LUTRAM，超出 206。L1BUF 的 512 KiB
存储映射为 128 RAMB36，没有 L1 数据存储映射成 LUTRAM；LUTRAM 主要需要继续从小型 FIFO/控制表中
排查。由于门禁在综合后停止，未运行 place/route，不能据此宣称 100 MHz 时序通过。

Post-synthesis setup WNS 为 **−10.247 ns**，TNS 为 −8,014.374 ns，有 6,552 个失败端点。最差路径
位于 DMA 快速预取控制：`fast_src_region_limit_q_reg[0]` 到
`fast_after_three_prefetch_row_has_more_q_reg/D`，组合延迟 19.933 ns、50 级逻辑，其中 32 个
CARRY4。该证据将当前时序首要问题定位到 burst/prefetch 限额和行边界判断的宽位串行算术，而非
Matrix PE。本节面积数据是 post-synthesis 结果，不等同于布局后可部署资源；报告和 DCP 保存在远端
`.work/area_priority_20261006/soc_mqr4_2lane_100mhz_corrected/`。

本轮结论：Matrix/Vector+Complex 已处于 80,000 LUT 子目标以内，但全 SoC 距 100,000 LUT 仍有明显
差距。下一步优先检查 DMA、L1 周边控制、descriptor loader、scheduler 与 CPU/互连中可删减或可复用的
逻辑，同时分别压缩面积和拆分 DMA 关键组合链；任何候选都需复跑完整 SoC 层级综合，不能仅凭局部
OOC 面积判定通过。

### 7.82 DMA 预取行边界比较收窄（2026-10-06）

DMA 的三组预取边界原先分别计算 `inner_index + burst + n*prefetch`，综合形成多段 32-bit 加法和比较。
这里改为先共享计算行剩余元素数，再把 burst 与 prefetch 的元素数限制在 12 bit、组合成 13/14-bit
阈值后与剩余量比较；另外显式处理 `inner_index` 越界，避免减法下溢产生错误的“行还有数据”结果。
这不改变 burst 上限、地址窗口或预取数量。

同时将 fast-path 中由 `ST_FAST_SELECT` 确定的 burst/prefetch 标志和 prefetch 数量寄存，避免后续
输出组合路径重新展开行边界算术；在 `ST_CHECK` 锁存源/目的地址空间相同标志，供后续 read response
路径复用。DMA engine 与 stream 回归通过：8 KiB 基准仍为 burst16 **3,911 cycles**、burst256
**3,167 cycles**，DMA system-to-L1 error-drain 和 AXIS RX 测试也通过。相同 Vivado
2024.2/XC7A200T/10 ns OOC 流程中，以提交版 datapath 为基线，DMA engine LUT **7,807→7,666
(−141，−1.81%)**，其中 datapath **3,449→3,419（−30）**；FF **4,209→4,225（+16）**。setup WNS
从 **−10.806 ns** 小幅改善至 **−10.770 ns**，仍未达到时序要求。报告位于远端
`.work/area_priority_20261006/dma_{baseline,narrow_row_compare}/`。

这是已验证的小幅面积进展，不代表 SoC 100 MHz 通过；剩余宽位串行链还包含 burst limit 选择和
prefetch-limit 计算，后续应以分阶段计算或可证明的更窄计数边界继续压缩，并复跑 SoC 报告。

### 7.83 L1 bank 改用单个 64-bit byte-enable BRAM（2026-10-06，OOC 小幅正向）

将每个 L1 bank 内 8 个 `npu_sync_sdp_ram(WIDTH=8)` wrapper 改写为一个 64-bit 同步 1R1W
BRAM 数组，在写口显式列出 8 个 byte strobe。数据仍只存一份，保留独立读写端口、字节写入和同步
read-first 行为；未增加复制 RAM 或 LUTRAM。

Verilator 的 `l1-bank-test`、`memory-test` 与 SoC `lint-integration` 均通过。XC7A200T、512 KiB
L1（每 bank 4096 rows）的 L1BUF OOC A/B 中，总量从 **17,545 降至 17,407 LUT（−138，−0.79%）**，
FF **3,894→3,896**，RAMB36 均为 **128**，LUTRAM 均为 **402**；setup WNS 从 **−2.462 ns** 改善至
**−1.893 ns**，失败端点从 1,502 降至 545。bank-only 4096-row 对照是 8→0 LUT、8 RAMB36 不变；
该局部结果本身很小，整块 L1BUF OOC 的 138 LUT 才是本次采用依据。

本项只证明 L1BUF OOC 的净收益，尚未获得包含该 RTL 的完整 SoC post-synth A/B，不能把 138 LUT
直接计入整机结果。综合报告和 Verilator 构建保存在 `.work/area_priority_20261006/l1_priority_shared/`。
同时测了两种 L1 仲裁扁平化候选：从 one-hot grant 重新编码银行选择的版本多 **203 LUT**；将 64-bit
银行数据改为 one-hot AND/OR 归约的版本多 **1,785 LUT**，均不进入正式 RTL。

### 7.84 W4A8-only PE 合并 seed 与部分和（2026-10-06，100 MHz OOC 正向）

在 `W4A8_ONLY && ACCUM_CONTEXTS==64 && PIPELINED_PRODUCT` 静态配置下，把独立 INT32 seed 并入
64-bit context word：低 40 bit 保存有符号 seed 与低部分和，高 24 bit 保存第二个部分和。W4A8
描述符校验将 K 限制为 4864；单条部分和的绝对值最多为 `4864×8×128=4,980,736`，40-bit 合并
状态可同时容纳该部分和与完整 INT32 seed。通用多位宽配置仍使用原状态布局。没有减少 PE、乘法器、
发射相位或每周期 MAC 数。

`make -C rtl outer-pe-test direct-array-test` 与
`make -C rtl/engines outer-pe-w4a8-compact matrix-direct-array-w4a8-profile` 均通过；Qwen
`K=4864` 分组用例为 **3,585 cycles**，`pe_active=pe_available=9,728`。远端 Vivado 2024.2、
`xc7a200tfbg484-3`、`SCALAR_ENABLE=0/VECTOR_ENABLE=0/MATRIX_W4A8_ONLY=1`、相同 RTL 其余文件、
`synth_design+opt_design` 的 100 MHz OOC A/B：基线 **44,832 LUT / 34,228 FF / 41.5 BRAM tile**；
候选 **44,417 LUT / 33,928 FF / 33.5 BRAM tile**。减少 **415 LUT（0.93%）**、300 FF 和 8 BRAM
tile；WNS 都为 **+1.166 ns**，WHS 都为 **+0.013 ns**，setup/hold 失败端点均为 0。该 A/B 证明
本次修改没有恶化 100 MHz OOC 时序。候选单独在 120 MHz 约束下 WNS 为 **−0.501 ns**，最差路径
落在 MQR4 `red_overflow_q`，因此它不是 120 MHz 时序通过证明；整机 SoC 综合仍在运行。报告保存在
远端 `.work/area_priority_20261006/pe_compact_candidate_100m/{ooc_100m,ooc_100m_base,ooc_120m}/`。

这是局部 OOC 的面积收益，不抵扣 100k SoC 缺口 25,871 LUT。合入后仍须以相同 1 MiB SoC 配置
复综合，并继续压缩 MQR1/MQR4、Complex 与 SoC shell。

### 7.85 W4A8 双部分和折叠为单 40-bit 累加态（2026-10-06，100 MHz OOC 正向）

在同一个 W4A8 静态配置下，将每拍两个有符号 24-bit subtotal 先相加为有符号 25-bit contribution，
再累加到每个 context 的 40-bit 状态。INT32 C/partial seed 符号扩展后直接装入该状态；读出时直接
符号扩展，不再将两条独立累加 lane 相加。W4A8 每个 PE 每个 K 最多处理 8 个 4×8 MAC，绝对点积
上界为 `4864×8×1024=39,845,888`；加上完整 signed INT32 seed 仍远在 signed 40-bit 范围内。描述符
校验继续限制 `K<=4864`。乘法器数量、每周期 MAC 发射量、累加 context 数和 Direct Array 指令均不变。

`make -C rtl outer-pe-test direct-array-test` 与
`make -C rtl/engines outer-pe-w4a8-compact matrix-direct-array-w4a8-profile` 通过。`K=4864` 分组
测试仍为 **3,585 cycles**，`pe_active=pe_available=9,728`。远端 Vivado 2024.2，XC7A200T、
`MATRIX_W4A8_ONLY=1`，Matrix/Vector OOC 同源基线为 44,417 LUT、33,928 FF、33.5 BRAM tile、68 DSP；
本候选为 **42,745 LUT、33,469 FF、17.5 BRAM tile、68 DSP**，净减 **1,672 LUT（3.76%）**、459 FF
及 16 BRAM tile。100 MHz WNS/WHS 从 +1.166/+0.013 ns 改善到 **+1.315/+0.022 ns**，setup/hold
失败端点均为 0。相对 80-bit seed+partial 原始基线，累计节省 2,087 LUT 与 24 BRAM tile。报告位于
远端 `.work/area_priority_20261006/pe_singleaccum_candidate_100m/ooc/`。

这是 Matrix/Vector OOC 结果，尚未复跑同配置完整 SoC；当前 SoC 综合任务在本候选改动前已开始，
不能用其结果代表本版。后续可以验证 33-bit 最小有符号状态：由 `8×1024×4864` 点积界限与
INT32 seed 推导后，signed 33-bit 已覆盖总和，但须重新通过全 K 边界与 OOC setup/hold 门禁。

### 7.86 W4A8 33-bit 状态缩窄候选（2026-10-06，拒绝）

按 signed 范围，W4A8 最大点积与 signed INT32 seed 可放入 33-bit；因此试将 40-bit context/累加器
再缩为 33-bit。PE、Direct Array 与 Qwen `K=4864` profile 回归均通过，周期仍为 **3,585**，
`pe_active=pe_available=9,728`。但远端同条件 100 MHz Matrix/Vector OOC 从 40-bit 版本的
**42,745 LUT / 33,469 FF / 17.5 BRAM tile** 变为 **43,364 LUT / 33,451 FF / 17.5 BRAM tile**：
LUT 多 **619**，BRAM 不变；WNS 从 **+1.315 ns** 降为 **+0.816 ns**，WHS 均为 +0.022 ns。
因此窄化没有带来物理存储块收益，反而增加 LUT 并减小 setup 余量。候选 RTL 已撤回，继续采用
40-bit context。报告位于远端 `.work/area_priority_20261006/pe_singleaccum33_candidate_100m/ooc/`。

### 7.87 MQR4 缩放乘法器时分复用试验（2026-10-06，LUT收益不足，撤回）

为减少 64-bit 定点缩放器的乘法硬件，试将两套并行的 32×24 limb product 改为一套 32×24 乘法器，先算低 32 位、再算高 32 位，然后拼接为原 88-bit magnitude product；signed95 输出、Q31 的 `M[6:0]==0` 合同和 RNE 数值均保持不变。代价是每次缩放结果增加一拍。

XC7A200T/Vivado 2024.2/10 ns 独立 OOC A/B 中，scale multiplier 从 **322 LUT、305 FF、4 DSP** 变为 **320 LUT、383 FF、2 DSP**；WNS 从 **+4.599 ns** 降为 **+3.400 ns**，两者 setup/hold 均通过。单位逻辑节省只有 2 LUT，新增 78 FF；即便 DSP 减半，也没有满足本轮 LUT 优先目标，且增加 MQR4 缩放延迟。因此候选 RTL 与延迟测试改动均已撤回，不计为面积优化。报告在远端 `.work/area_priority_20261006/mqr4_scale_mul_serial_ab/`。该试验说明应优先定位 MQR4 控制器/数据对齐逻辑和更大块的复制逻辑，不再单凭乘法器数量减少判断 LUT 会下降。

### 7.88 MQR4 descriptor 保留区压缩试验（2026-10-06，LUT 增加，撤回）

MQR4 controller 仅逐字段检查 descriptor 的前 216 bytes，尾部 40 bytes 只要求全零。候选将尾部 320 个 descriptor FF 改为十个 32-bit 非零摘要，保持解码器的 256-byte 接口及全零语义。controller OOC 中 FF **8,458→8,144（−314）**，但 LUT **10,310→10,350（+40）**；100 MHz setup WNS **+1.413→+1.533 ns**，两版均无 setup/hold 失败。`matrix-mqr4-desc` 与完整 `matrix-mqr4-exec` 功能测试通过，但 LUT 净增，因此恢复原 RTL，不合入。该结果表明小型保留区 FF 压缩会增加输入摘要/比较逻辑，后续应把重点放在控制器重复的 64/80-bit 运算和多 lane 复制电路上。报告位于远端 `.work/area_priority_20261006/mqr4_desc_reg_ab/`。

### 7.89 MQR4 scale/requant lane 从 2 路减为 1 路（2026-10-06，面积正向并通过 100 MHz OOC）

为优先降低 SoC LUT，MQR4 控制器把每轮并行处理的输出列从 2 列改为 1 列，并将其对应的 80-bit 对齐、乘法和最终 RNE lane 一起减半。Direct PE 阵列数量、MAC 发射宽度和 K 方向读取不变；代价是 MQR4 输出缩放/收尾工作串行化。

`make -C rtl/engines matrix-mqr4-exec matrix-mqr4-profile` 通过，v2/v3/v4、双行状态归约、边界 shift、profile 错误 drain 均覆盖。代表性 MQR4 phase 周期变化：v3 phase1 `513→665`（+29.6%），v4 双行 phase1 `1022→1326`（+29.7%）；v3 phase3 `171→275`（+60.8%），v4 phase3 `338→546`（+61.5%）。PE issue 计数保持不变。全模型 token 性能影响尚未测得，不能据此推断端到端 token/s。

远端 Vivado 2024.2、XC7A200T、10 ns standalone MQR4 controller OOC（同一 committed 2-lane baseline 对比 1-lane candidate）：LUT **10,310→7,929（−2,381，−23.1%）**，FF **8,458→7,544（−914）**，DSP **12→6**，BRAM tile 均为 0.5；setup WNS **+1.413→+0.990 ns**，WHS 均为 +0.008 ns，均无 setup/hold failing endpoint。OOC 证明该候选在 100 MHz 有正 slack；尚不等于全 SoC WNS 或 <100k LUT 验收。报告在远端 `.work/area_priority_20261006/mqr4_scale_lanes_ab/lane1/`。

### 7.90 L1 响应移位队列缩至 3 项试验（2026-10-06，SRL 未推断且 LUT 增加，撤回）

每个普通 L1 客户端的响应 credit 上限为 3，尝试把逐 bit 的 4 级响应 shift register 缩成 3 级。`make -C rtl l1-bank-test memory-test` 功能回归通过，但 XC7A200T、512 KiB L1、16 bank 的 Vivado 2024.2 OOC 显示，4 项基线为 **17,407 LUT（其中 402 个 SRL/LUT）/3,896 FF**；3 项候选没有继续推断 SRL，改为 **17,761 LUT/5,080 FF**，多 **354 LUT 和 1,184 FF**，BRAM 仍为 128。候选因此撤回。该综合结果说明浅于工具 SRL 推断阈值的移位链会把节省的 SRL 展开为触发器和选择逻辑；不能仅按队列最大占用缩窄 RTL 向量。A/B 报告在 `.work/area_priority_20261006/l1_rsp_depth_ab/`。

### 7.91 外部 descriptor cache 容量 OOC 扫描（2026-10-06，缩小后 LUT 增加，保留 512 项）

为评估 cache 是否能成为全 SoC 的 LUT 压缩点，用同一 Vivado 2024.2、XC7A200T、10 ns OOC 源码扫描 `DESC_CACHE_ENTRIES=64/128/512`。LUT 分别为 **8,221/8,398/7,939**，BRAM Tile 均为 **30**；64/128 项分别比 512 项多 **282/459 LUT**，只少 421/372 FF。由于 2,048-bit descriptor 的宽存储使 BRAM 横向切片数不随深度明显变化，单纯缩小直接映射容量没有省下 BRAM，反而增加 LUT。SoC 默认 512 项保持不变；报告位于 `.work/area_priority_20261006/desc_cache_sweep/entries{64,128,512}/`。

### 7.92 Descriptor continuation 中间算术窄化（2026-10-06，功能通过但 LUT 增加，撤回）

Continuation tile 最多处理 16 列，试着把列数和 profile group count 从 32 bit 显式收窄，并把 profile 字节计算改写为 25×5 bit 乘法后左移 3 位。`make -C rtl external-desc-integration-test` 通过，新增位宽告警已消除；但同一外部 descriptor loader、Vivado 2024.2/XC7A200T/10 ns OOC 中，LUT **7,939→8,133（+194）**、FF **4,406→4,426（+20）**、BRAM Tile 均为 30。候选撤回。原始 32-bit 表达式已由综合器得到更小实现，显式收窄并没有转化成更低成本的乘法网络。A/B 报告位于 `.work/area_priority_20261006/desc_width_ab/`。

### 7.93 Scheduler 事件表缩容试验（2026-10-06，收益无效且不兼容 Qwen 程序）

以同一 `npu_task_scheduler_actual_wrapper` 做 Vivado 2024.2/XC7A200T OOC，比较 `EVENT_COUNT=255`
和 `EVENT_COUNT=64`。总 LUT 仅从 **8,504 降至 8,497（−7）**，FF 从 12,017 降至 12,013，
RAMB36 tile 保持 30、RAMB18 保持 5；scheduler 本体只少 11 LUT，事件表少 40 LUT，但 result store
多 9 LUT。10 ns OOC WNS 由 **−0.454 ns** 恶化到 **−0.828 ns**，两版各有 1 个 setup failing
endpoint。

该缩容也不满足现有模型指令 ABI：生成的 Qwen2.5 32k 与 full-token assembler 清单实际分配到
event ID **252–254**，故 64 项配置会截断合法依赖。它既没有有效面积收益，也破坏当前程序可执行性，
不进入 RTL。报告位于远端 `.work/area_priority_20261006/scheduler_event_sweep_run/event_{255,64}/`。
后续 scheduler 面积工作应集中在 2048-bit task descriptor 存储的 BRAM 切片效率和地址/控制逻辑，
而不是减少 event ID 空间。

### 7.94 L1BUF 1 MiB BRAM 字节写分解试验（2026-10-06，LUT 增加，撤回）

Vivado 在 16-bank、每 bank 8192 行的 1 MiB 配置下报告 byte-write-enable 深度超过其推荐阈值，提示试用
`ram_decomp=power`。只在 bank RAM 上增加该综合属性后，XC7A200T OOC 的 BRAM 仍为 256 RAMB36，
但 LUT **17,359→20,915（+3,556，+20.5%）**，FF **3,927→3,980**；10 ns WNS 从 **+0.042 ns**
降为 **−0.389 ns**，setup 失败端点从 0 增至 27，hold 仍有 18 个失败端点。虽然 byte-write 映射
警告从 17 条降为 0，面积和时序均变差，故该属性不进入 RTL。

同轮评估将 16 个逻辑 bank 直接改为 32 个也不可仅靠参数完成：SoC 面板端固定 16×64-bit 写数据，
而生成旋转网络会静态访问不存在的第 17–32 个写 lane；Vivado OOC 报越界 part-select 并拒绝综合。
临时放宽仿真断言后的 32-bank随机读写测试通过，但不能覆盖综合越界语义，也不能作为硬件有效证据。
若未来采用 32 bank，必须先重构面板 lane/旋转接口，再做功能、性能与综合完整验证；当前保留 16-bank
结构。报告位于远端 `.work/area_priority_20261006/l1_bank_count_ooc/{banks16,banks32,ram_decomp_power}/`。

### 7.95 SoC 综合加入 100,000 LUT 目标硬门禁（2026-10-06）

`run_xc7a200t_soc_120mhz.tcl` 过去只在 SoC LUT 超过器件可用的 134,600 时停止；这会让超过项目
100,000 LUT 目标的网表继续进入昂贵的布局布线，且容易把“可放入器件”和“达到面积目标”混为一谈。
脚本现将 **100,000 LUT** 作为独立整机综合门禁，写入 summary，并保留 134,600 LUT 器件上限及
Matrix/Vector+Complex 80,000 LUT 子系统门禁。Tcl 完整性检查和 `git diff --check` 通过；该门禁只
保证结果会被明确判定，不改变当前 RTL 面积。正在运行的旧 Vivado 任务使用启动时已读取的脚本，需由
后续新运行应用此门禁。

### 7.96 全 SoC 100,000 LUT 收敛约束与 descriptor 剪枝检查（2026-10-07）

最新完成的同类全 SoC post-synth 仍是 512 KiB L1、MQR4 双 scale lane 快照：**125,871 LUT**，距离
100,000 目标还差 **25,871 LUT**。其中 Matrix/Vector+Complex 为 61,129 LUT；L1BUF 17,244、DMA
7,127、Scheduler 5,155 LUT，剩余面积还包含 descriptor/program path、RV64 CPU、AXI 与外设。
因此 80,000 LUT 的 Matrix+Complex 子预算不能代表全 SoC 已接近目标，后续面积 A/B 必须以整机层级
报告为准。

当前 SoC 源码已经采用 MQR4 单 scale lane；相对双 lane 的 controller OOC，之前实测减少 2,381 LUT，
但没有同一源码、同一 1 MiB 配置的完整 SoC post-synth 结果，不能把 OOC 数值外推为全机最终面积。
2026-10-06 启动的 1 MiB、MQR4 单 lane SoC Vivado 任务在 2026-10-07 00:14 CST 复查时仍为
PID `3048369`，CPU 使用率约 103%；日志停留在综合 FSM 编码阶段，尚无 utilization/timing 报告。
它仍在运行，保留该任务，不以日志静止判定失败，也不据此宣称面积或时序通过。

为判断是否可删除 external descriptor loader，直接统计当前 Q25FUL2 32K 包的 2,637,671 条命令：
其中 opcode 48 `MQR4_GEMM` 有 168 条、opcode 50 external `COMPLEX_DYNAMIC_A8/RMS_A8` 有 96 条；
同时有 86,352 条 opcode 49 online Softmax/PV。外部 descriptor fetch 是当前模型的真实执行依赖，不能
靠关掉 loader 获得约 5.8k LUT 的表面节省。面积剪枝应保持这些功能，转向减少 loader 内地址/缓存控制
逻辑、SoC shell 与运算通路中的实际重复逻辑；任何剪枝需先对这份包通过 opcode 覆盖检查，再做 OOC
和完整 SoC 综合。

### 7.97 L1BUF 获胜行号直接比较复测（2026-10-07，面积及时序均变差，撤回）

为减少每 bank 对读写 grant 的两两比较，试过使用已选中的 `normal_read_client` 和
`normal_write_client` 索引 `request_row`，只比较两个获胜行号。`make -C rtl l1-bank-test memory-test`
通过，包含 L1BUF bank 与直连物理地址 AXI MIF 测试；但同一 Vivado 2024.2、XC7A200T、1 MiB L1、
16 bank、6 clients、32 panel lanes、8.333 ns 的 OOC A/B 显示，LUT 从 **17,359 增至 17,422**（+63），
FF 从 **3,927 增至 3,980**（+53），BRAM 均为 256 RAMB36。setup WNS 从 **−1.625 ns 恶化到
−3.317 ns**，setup 失败端点由 **2,651 增至 6,924**。原因是按动态客户端编号索引行号综合出较大的
多路选择网络；源码更短并不等于映射面积更低。已撤回此 RTL 改写，保留逐对行比较的原实现。

基线和候选报告保存在 `.work/l1_alias_grant_ooc/{baseline,candidate}/`。这是一组 1 MiB L1 的
OOC 复测，不能与 512 KiB OOC 数值直接相减，也不能推导为完整 SoC LUT 变化。

### 7.98 MQR4 progress counter 位宽收窄（2026-10-07，LUT 增加，拒绝）

按 W4A8 descriptor 边界，最大单命令进度为 `4 × 32767 × 16 = 2,097,088`，可用 21 bit
计数；尝试把 controller 的内部 64-bit `progress_q` 收窄为 21 bit，并保留 64-bit 状态输出的零扩展。
engine v2/v3/v4、batched row、dense shift 和 legacy-wide 定向测试通过。

同一 Vivado 2024.2、XC7A200T、10 ns MQR4 controller OOC A/B 中，LUT **7,929→8,152（+223）**，
FF **7,544→7,513（−31）**，BRAM/DSP 均为 1 RAMB18 / 6 DSP；WNS **+1.040→+1.378 ns**，
两版 setup/hold 均无失败端点。Vivado 将窄位宽版本映射成更大的控制/舍入逻辑，故恢复 64-bit
计数器，不合入。报告与源快照保存在 `.work/mqr4_progress_width_ab/{baseline,candidate}/`。

本轮核对到的完整 SoC post-synth 报告来自 1 MiB L1、XC7A200T、Vivado 2024.2 快照：总 LUT
**129,248**（其中逻辑 LUT 126,771、LUTRAM 2,206、SRL 271），距 100,000 目标 **29,248**。
层级主要项为 Matrix/Vector **44,165**、Complex **20,392**、L1BUF **17,196**、DMA **7,127**、
Scheduler **5,149** LUT；Matrix/Vector+Complex 为 64,557 LUT。由此后续优先检查 Direct controller
及 PE/context RAM 外围逻辑、Complex 多算术 lane 的实际并行需求，以及 SoC/NPU 前端和 DMA 的控制锥；
不得把单模块短 RTL、OOC FF 减少或 BRAM/LUTRAM 转移当作整机 LUT 收益。报告为
`.work/area_priority_20261006/soc_mixed_fma_pruned/utilization_post_synth.rpt`；它尚不证明
当前工作树的 100 MHz 时序或完整 SoC 100k 门禁。

### 7.99  当前 1 MiB SoC 层级基线与 MQR4 描述符寄存裁剪（2026-10-07，候选拒收）

远端 XC7A200T/Vivado 2024.2 SoC stream-profile 综合得到 **125,901 LUT**：逻辑 LUT 120,039、
LUTRAM 5,594、SRL 268；1 MiB L1 映射为 256 RAMB36。该次时钟约束为 8.333 ns（120 MHz），
post-synth WNS 为 **−11.511 ns**、TNS −30,868.152 ns、19,139 个 setup 失败端点，因此既未满足
100 MHz，也不能作为 DDR 仿真下性能结果。主要层级为 Matrix/Vector **38,266 LUT**、Complex
**20,632**、L1BUF **17,168**、DMA **7,353**、Scheduler **6,837**、program sequencer **1,852**；
Matrix/Vector+Complex 合计 58,898 LUT。NPU 子树本身为 101,649 LUT，已经高于整机 100,000 LUT
目标，故整机收敛必须同时覆盖 L1BUF、Scheduler、DMA/命令前端与计算通路。SoC 层级报告在远端
`.work/area_100k_stream_profile_20261007/utilization_post_synth.rpt`，时序报告在同目录
`timing_post_synth.rpt`。该 run 的 DDR 仿真模型关闭，时钟为 120 MHz，不能和目标工作点混用。

另对 MQR4 controller 做同脚本 120 MHz OOC A/B，尝试去除重复锁存的完整 256-byte descriptor，
在 task 接受时直接锁存 decoder 结果及执行字段。MQR4 descriptor、profile、v2/v3/v4 engine 的
Verilator 回归通过，SoC `lint-integration` 退出码为 0；但 controller LUT 仅从 **7,649 降到
7,620（−29）**，FF 从 7,141 降至 5,453（−1,688），setup WNS 从 **−1.304 ns 恶化至 −1.544 ns**，
失败端点从 6 增至 47。主要时序链不变，仍由 `common_shift_q` 经 MQR4 对齐/溢出路径驱动。LUT
收益过小且时序变差，故已撤回 RTL，不计入优化结果。A/B 报告保存在远端
`.work/area_100k_mqr4_desc_register_ab/{baseline,candidate}/`。

### 7.100 W4A8 B/C bank 旋转简化（2026-10-07，L1 面积正向、整机未通过）

1 MiB L1BUF 的 16-bank panel 读写旋转是明显的外围逻辑热点。编译器 Direct W4A8 布局保证 B
group、tile C 和 C pair 起址按 64B 对齐，但 compact-A 的 group 步长随 M 变化：M=1 时只有
8B。因此不能对 A 也施加 64B 对齐要求，也不能把所有 panel 旋转都替换成半阵列交换。

候选 `PANEL_BC_64B_ALIGNED` 保留 A 的通用读 barrel；对已按 ABI 对齐的 B 读和 C 写，bank 起点只
可能为 0/8，改用一组半阵列交换。SoC W4A8 profile 打开该综合参数，并在 L1BUF 对活动 B/C 地址
执行 64B 校验；未打开参数的通用 profile 保持所有 16 个起始 bank 的原行为。compact-A 可继续从
任意 8B 对齐 bank 起址读取。

远端 Verilator 通用地址/仲裁回归、专用 B/C 对齐与 compact-A 全 16 bank 定向回归均通过；SoC
`lint-integration` 通过。1 MiB、XC7A200T、100 MHz L1BUF OOC A/B 中，LUT 从 **17,359 降至
15,805（−1,554，−9.0%）**，FF 从 3,927 降至 3,875，RAMB36 均为 256。OOC setup WNS 从
**+0.077ns 变为 −0.791ns**，失败端点由 0 增至 30；最坏路径位于普通 bank 仲裁/请求计数，未经过
panel 旋转。因此此 OOC 数据证明面积收益，但尚不接受时序结论。

符合 compact-A 合同的完整 SoC post-synth 已结束，远端目录为
`.work/soc_l1_bc_aligned_20261007/`。结果为 **122,182 LUT**（116,320 logic LUT、5,594 LUTRAM、
268 SRL）、96,572 FF、364 RAMB36、1 RAMB18、167 DSP；NPU 子系统为 97,930 LUT。L1BUF 层级为
**13,585 LUT**，相对同表旧基线 17,168 LUT 减少 **3,583 LUT（20.9%）**。但全 SoC setup WNS
**−11.511 ns**、19,121 个失败端点；综合脚本还因 LUTRAM **5,594 > 2,000** 的整机门槛拒绝，
未进入 post-route。1 MiB L1BUF 的 BRAM 映射检查通过（256 RAMB36、该层级没有 LUTRAM），因此超限
来自 SoC 其它存储/逻辑，不能归咎于 L1 主存阵列。该候选的 L1 局部 LUT 收益和地址合同回归有效，
但当前整机配置仍不满足 FPGA 资源与时序要求；后续需按 `memory_primitives_post_synth.rpt` 清理
其它 LUTRAM 映射，并继续降低整机关键路径和 LUT 总量。此前一版“所有面板 64B 对齐”的候选已停止，
不计入结果。

随后尝试将每个 bank 的宽地址/写数据选择由已编码的 client index mux 改成 one-hot grant 掩码 OR，
仲裁、公平轮转和握手状态均保持不变。通用、对齐 B/C 和 bank 仲裁 Verilator 回归都通过，但同一
XC7A200T、10 ns L1BUF OOC A/B 证明此写法不适合目标器件：已提交的半阵列旋转版本为 **15,805 LUT /
3,875 FF / 256 RAMB36，WNS −0.591 ns，30 个 setup 失败端点**；one-hot 候选为 **16,876 LUT /
3,911 FF / 256 RAMB36，WNS −0.667 ns，4,565 个 setup 失败端点**。宽 6:1 mux 原本可利用 FPGA LUT
及 MUXF 结构，手写掩码 OR 反而增加复制的掩码和归约逻辑；候选已撤回，不进入 SoC 配置。

对同一 125,901 LUT 基线的层级表继续下钻后，Matrix/Vector 的面积热点可分为：Direct controller
12,358 LUT（其中 requant pipeline 7,019、其余 controller 5,339），datapath 16,844（A-root cache
880、PE array 12,637、datapath 本层逻辑 3,327）。PE array 已是 4 个物理 PE、每 PE 8 个 4×8
乘法单元；乘法器主要映射到 DSP，阵列的 12.6k LUT 主要落在 4-bank/64-context 累加存储、端口
选择与控制逻辑，不能简单把它归因于乘法器。后续 PE 面积实验应优先针对上下文 RAM 周边的地址、
读旁路和写控制，保持四 PE 与现有每周期吞吐合同；requant pipeline 则要保留与 MAC 输出匹配的并行
度。该分解来自基线报告，不代表新候选综合结果。

### 7.101 DMA prefetch 边界计数饱和窄化（2026-10-07，DMA OOC 正向）

DMA fast-prefetch 原先在 `fast_remaining_elements`、区域剩余拍数与三段 lookahead 标志之间传播
32/46-bit 减法和比较。最大预取边界为三个 256-beat burst，即 768 beats；超过该范围的剩余容量
只需饱和，不必保留全宽数值。候选先计算 burst 后的行拍数，再将行/区域容量饱和到 10 bit，
repeat/triple 阈值分别限制在 512/768 beats；burst 后行剩余计算缩至 11 bit，并保留 INT4/8/16
尾元素标志，以免非整拍行长的边界语义变化。

远端 Verilator `dma-engine`、`dma-stream`、`dma-stream-prefetch` 均通过。DMA engine 基准仍为
8 KiB、burst16 **3,911 cycles**、burst256 **3,167 cycles**；三级预取仍为 768 beats、1,538 cycles。
SoC `lint-integration` 退出码为 0；该流程仍报告其他模块的既有 warning。相同 Vivado 2024.2、
XC7A200T、8.333 ns OOC A/B 中，DMA engine LUT 从 **7,656 降至 7,373（−283，−3.7%）**，
FF 从 4,225 增至 4,226，BRAM/DSP 均为 0。最差路径仍到达 `fast_after_three_prefetch_row_has_more_q`，
但数据路径由 **20.620 ns / 52 级**降至 **16.460 ns / 35 级**，WNS 从 **−12.563 ns 改善至
−8.403 ns**；setup failing endpoints 为 490→572，TNS 为 −719.165→−944.196 ns。因此 OOC 已证明
面积与最差 slack 正向，但仍未满足时序，亦未证明全 SoC LUT 改善幅度。

A/B 报告位于远端 `.work/dma_datapath_narrow_ooc_ab/{baseline,candidate}/`；datapath 基线与候选
SHA-256 分别为 `77d95872c713fa7e07dc3438decd8698bf7c6501c12c04c91b52e371b2615a4a` 和
`e88fa067299ee5e605306ed0732a5a665d0fbaf665e2b78777831fb1e9a76e21`。完整 SoC 综合仍需在
当前相同源码快照下复测，再决定这项优化是否进入整机配置；100,000 LUT 总目标尚未达到。

### 7.102 调度器事件表强制 BRAM 映射试验（2026-10-07，LUT 未下降，拒绝）

针对 SoC 中 scheduler 约 1,976 LUTRAM 的观测，为五份 255×19 同步事件表增加 `ram_style="block"`，尝试把复制读口存储移入 BRAM。远端 Vivado 2024.2、XC7A200T OOC 确认候选确实映射到块 RAM：`u_event_table` 使用 4 个 RAMB36 tile，层级报告为 2,101 个 Logic LUT、0 LUTRAM；整块 scheduler OOC 为 11,015 Slice LUT、30 RAMB36 与 5 RAMB18，setup WNS −0.881 ns、1 个失败端点。当前 SoC 的 BRAM 已接近 XC7A200T 上限，而事件表总 LUT 未显示下降，不能把 LUTRAM→BRAM 的资源转移算成 LUT 优化，因此恢复原 RTL 属性，不合入候选。

`make -C rtl control-test` 通过，覆盖 descriptor/scheduler 集成、预取派发、等待扫描参数、join fence、双 Matrix 调度及 inline scheduler。为使后续 OOC 与生产设计一致，`probe_scheduler_actual.tcl` 补齐现行 descriptor RAM 源文件，wrapper 补齐 descriptor 输入口并将默认 `TASK_SLOTS` 对齐为 SoC 的 8。实验报告在远端 `.work/area_event_bram_20261007_r3/`。结论：这条显式属性路径只改变存储资源种类，没有达到当前的总 LUT 压缩目标。

### 7.103 Scheduler 任务槽 8→4 OOC 对照（2026-10-07，候选暂不合入）

为量化降低最大未完成任务数对调度器面积的影响，给 `probe_scheduler_actual.tcl` 增加可选
`TASK_SLOTS` 参数，并在远端对同一 RTL 快照、同一 OOC wrapper、同一器件与 10 ns 时钟约束分别
综合 8 槽和 4 槽。4 槽 OOC 为 **7,635 LUT、11,681 FF、28 RAMB36+5 RAMB18**；8 槽为
**8,504 LUT、12,017 FF、30 RAMB36+5 RAMB18**。局部节省 **869 LUT（10.2%）**、336 FF 和
2 个 RAMB36。主要差异来自 scheduler 控制逻辑及槽深相关存储，不能直接外推为完整 SoC 等量
下降；尤其该 wrapper 下 descriptor RAM 映射为 BRAM，而现有 SoC hierarchy 报告曾显示其部分
存储映射为 LUTRAM。

4 槽的 OOC setup WNS 为 **−0.866 ns**，8 槽为 **−0.496 ns**，两者均未达到 100 MHz 正时序，4
槽还退化 0.370 ns。远端 `make -C rtl scheduler-param-test-4` 的依赖扫描用例通过；但将
`tb_scheduler_dual_matrix` 参数化后以 4 槽运行，命令 `0x023` 因 admission timeout 失败。该场景
需要在两条 Matrix 指令同时 active 后继续接收第三条 Matrix work，说明 4 槽会提前耗尽可用任务
窗口，直接损害现有并行行为。因此不把生产 `TASK_SLOTS` 从 8 改为 4。

远端报告位于 `.work/area_scheduler_slots4_20261007/` 与 `.work/area_scheduler_slots8_20261007/`；
参数化双 Matrix 测试使用 `.work/rtl_verilator/control_scheduler_dual_matrix_slots4/`。该候选面积
收益真实但功能并行窗口不足、时序也更差，故拒收；后续优先级仍应放在保持调度窗口的
datapath/controller 与 RAM 外围选择逻辑上。

### 7.104 外置描述符 profile 字节乘法窄化（2026-10-07，OOC 正向）

`npu_external_desc_loader` 在 MQR4 continuation 与 inline 两条路径中都计算
`64 + (K >> 7) * (columns 或 ceil(columns/2)) * 8`。原代码把有效 25-bit 分组数和最多
5-bit 列字数扩展为 32-bit 通用乘法。改写后显式取 `K[31:7]`，把列字数限制为 5 bit，乘积限制为
29 bit，再拼接三个低零位得到字节数。对合法 descriptor（列数 1–16）数学结果保持精确；32-bit
字节字段的边界值也不回绕。MQR4 descriptor 布局、命令 ABI、地址校验和请求时序均未改变。

远端 Verilator `external-desc-integration-test` 通过，覆盖 MQR4 v2/v3 外部 descriptor、v3
continuation/inline REDUCE/FINAL 及 Dynamic-A8 descriptor 路径。候选未新增位宽告警；日志中剩余的
`WIDTHEXPAND` 来自 scheduler 的既有连接。相同 XC7A200T、Vivado 2024.2、10 ns、同一顶层和约束的
loader OOC A/B 结果：LUT **7,939→7,779（−160，−2.0%）**，FF **4,406→4,395**，RAMB36 均为
29，DSP48E1 **6→2**。setup WNS **−7.785→−5.807 ns**、TNS **−104.442→−41.290 ns**，失败端点
33→30；两版均有负 slack，因此 OOC 的时序改善不能代替模块级时序收敛。完整 SoC 尚未用此快照
重综合：最近完整 SoC post-synth 基线为 122,182 LUT，本项的 160 LUT 不能解决约 22k LUT 缺口，
且不得将 OOC 结果直接从 SoC 总量中扣除。

基线与候选 RTL SHA-256 分别为
`c7ab4503057192c4792dc7beaf978f3aed4df10313dd38508b135498c42e799d` 和
`f183523ff2221b26cfc12956d80ea6ce0f214ea0134b0b07d30a2862d713933c`。远端 OOC 报告位于
`.work/external_desc_area_ab/{baseline_run,candidate_run}/`。该项作为一个低风险面积点保留；后续
仍优先寻找千级 LUT 的结构收益，不能用大量零碎改写替代 SoC 100k 门禁。

### 7.105 Scheduler 描述符存储的 OOC/SoC 映射差异（2026-10-07，未合入）

1 MiB SoC hierarchy 中 `u_task_desc_mem` 为 8×2048-bit 同步存储，使用 **1,441 LUT**，其中
**1,348 LUTRAM**。隔离 OOC wrapper 中给该阵列添加 `ram_style="block"` 后，描述符阵列映射为
**28 RAMB36 + 1 RAMB18**。但同参数的既有 8-slot OOC wrapper 在没有该属性时也已把它推断为块 RAM，
所以这个 OOC 对照不能证明属性本身带来变化，也不能外推为 SoC 的 LUT 节省；它揭示的是 OOC 与
完整 SoC 的综合上下文存在映射差异。

若完整 SoC 中强制该映射，按 OOC 的切片形状估算将额外需要约 **28.5 个 RAMB36 等价块**；当前
整机基线已使用 **364 RAMB36 + 1 RAMB18**，明显无法承载。尚未对带属性的完整 SoC 候选做综合，
因此不把推测记作实测收益，也未修改生产 RTL。要处理这 1,348 LUTRAM，下一步须先减小实际存储字段
或改变 descriptor ABI，同时验证 RAM 映射和引擎接口，而不能仅靠综合属性。

隔离候选与 OOC 报告在 `.work/sched_desc_bram_candidate/`。远端现行 RTL 的
`external-desc-integration-test`、`scheduler-dual-matrix-test` 和 `scheduler-result-store-test`
均通过；这些回归只确认未修改的生产基线行为。

### 7.106 Scheduler 任务槽 8→6 的功能与 OOC 筛选（2026-10-07，拒绝）

为避免 8→4 对双 Matrix admission 的破坏，尝试 6-slot 参数。远端
`tb_scheduler_dual_matrix` 在双 Matrix active 后继续压入后续工作时，command `0x032` admission
超时，说明 6 槽仍不足以满足该并行窗口，候选不合入。单独 OOC 为 **8,230 LUT、11,798 FF、
30 RAMB36 + 5 RAMB18**，相对此前同 wrapper 的 8-slot **8,504 LUT、12,017 FF、30 RAMB36 +
5 RAMB18** 只节省 **274 LUT（3.2%）**；setup WNS 从 **−0.496 ns** 退化到 **−0.866 ns**，两版均
未达到 100 MHz 正时序。该面积收益不足以补偿已实测的 admission 失败与时序恶化，保留生产 8-slot
配置。6-slot RTL/OOC 报告及回归产物位于 `.work/area_scheduler_slots6_20261007/`。

### 7.107 W4A8-only Direct Array 面板解包静态化（OOC 正向，待整机复综合）

SoC 的 `MATRIX_W4A8_ONLY=1` 配置下，Direct Array 入口只接受 INT8 activation + INT4 weight 的 W4A8 descriptor。面板解包原先仍按运行时 dtype、W4A8 标志和 compact-A 形态选择通用 INT8/INT16/W4A8 布线。本次在 `W4A8_ONLY` 参数分支中直接解出固定 W4A8 A/B panel 格式；通用参数分支保持原实现。PE 数、缓冲深度、计算周期及吞吐接口均未改变。

Icarus Direct Array 回归覆盖通用 INT8/INT16、W4A8、requant、compact/MQR2/MQR3 与分组 profile；独立 `W4A8_ONLY` 分组 profile 覆盖 Qwen K=256/896/1024/1280/4864。全部通过，K=4864 为 3,547 cycles，PE active/available 均为 9,728。远端 Vivado 2024.2、XC7A200T、100 MHz、同一 OOC 源集 A/B：Direct Array datapath 从 **19,081 LUT** 降至 **18,461 LUT（−620，−3.25%）**，寄存器 15,705→15,703，LUTRAM 均为 0；setup WNS **+0.239→+0.188 ns**，TNS 均为 0、setup fail 均为 0，hold WNS 均为 +0.029 ns。OOC DRC 零错误。OOC 面积约省整机 22,182 LUT 缺口的 2.8%，因此只是小幅收益。

生产 RTL 已保留此参数化分支。整机 post-synthesis 面积尚未验证，不能把 620 LUT 直接从 SoC 基线扣除；需待当前同配置整机综合结束后，以包含此改动的 RTL 复综合确认。源文件 SHA-256 为 `282533157214aa4588bc74f368bc0e4a5fda0415fdc8e1a359459d636dcac0a5`，OOC A/B、层次面积、时序与路径报告位于 `.work/matrix_panel_w4a8_specialize_20261007/{baseline_run,candidate_run}/`。

### 7.108 MQR1 requant 裁剪候选被 Qwen 指令图门禁拒绝（2026-10-07）

本轮曾尝试通过 `MQR1_REQUANT_ENABLE=0` 在 Qwen SoC profile 删除 Direct Array 的 MQR1 requant 流水。隔离 OOC 显示 W4A8 Direct Array Engine 从 **30,504 LUT** 降至 **22,517 LUT（−7,987）**，120 MHz setup WNS 从 **+0.149 ns** 变为 **+0.107 ns**，两版 setup/hold 均无失败端点；关闭配置下 MQR4 v2/v3/v4 测试也通过。

随后复核真实 32K Q25FUL2 cmd128 指令图发现共有 697,624 条 DIRECT_GEMM，其中 **9,496 条带非零 Matrix requant profile**，对应 MQR1/MQR2/MQR3 epilogue。MQR4 回归没有覆盖这些 requant 命令，不能作为关闭 MQR1 的充分证据。因此该面积候选对当前 Qwen SoC **功能不完整，拒绝作为默认配置**；SoC 和 Vivado Tcl 默认已恢复 `NPU_MATRIX_MQR1_REQUANT_ENABLE=1`。MQR1 参数化裁剪只适用于经完整指令扫描证明不含非零 Matrix requant profile 的其他模型包。

关闭 MQR1 的完整 SoC 综合任务在生成层级/时序报告前停止；不计作 SoC 面积结果。隔离 OOC 报告位于 `.work/mqr1_requant_prune_20261007/{baseline_run,pruned_run}/`。后续应针对实际 Qwen requant 配置优化共享乘法/舍入通路或评估低并行 lane 候选，并同时做 9,496 条真实描述符覆盖、端到端周期和语义门禁。

### 7.109 MQR1 W4A8 requant 8 路降至 4 路的候选拒绝（2026-10-07）

保留 MQR1 功能，只将 W4A8 紧凑行 epilogue 从每拍处理 8 列改为 4 列、每行分 4 拍处理；PE 的 4 路计算和输入/输出 ABI 不变。W4A8 专项 Direct Array 回归及通用 Direct Array 全回归通过。Qwen K=4864 profile 从 3,585 拍变为 3,661 拍（+76，约 +2.1%），PE 有效计算拍数保持 9,728/9,728。

同一 XC7A200T、Vivado 2024.2、W4A8_ONLY=1、MQR1 enabled、100 MHz OOC A/B 否定了该候选：Direct Array Engine 从 **30,504 LUT 增至 38,373 LUT（+7,869）**，FF 从 22,800 降至 21,514，DSP 从 56 降至 44，BRAM tile 均为 25；setup WNS **+1.816→+1.809 ns**，hold WNS **+0.023→+0.019 ns**。层级报告显示 requant pipeline 从 7,721 增至 12,742 LUT，controller 本体从 4,832 增至 7,632 LUT。面积增加远超可接受范围，不能以减少 DSP/FF 作为 LUT 收益，因此恢复 8 路生产结构，不合入 RTL。

该结果说明减少流水 lane 并不必然降低 LUT；当前候选中运行时 chunk 索引和更窄 pipeline 参数还导致综合映射明显变差。OOC 报告与源 SHA 位于远端 `.work/mqr1_lane4_ooc_20261007/{baseline,candidate}/`。下一步针对 MQR1 优先检查流水内部常量乘法/舍入的 LUT 映射与多位宽共享，再对 scheduler、descriptor 和 SoC shell 做层级 OOC；全 SoC 100k 门槛仍以同配置整机综合为准。

### 7.110 Scheduler 等待者活跃判定共享（OOC 正向，收益很小）

Scheduler 的事件等待者查询会对每个任务槽重复判断“非 FREE 且非终态”。将这组状态译码提取为共享 `task_waiter_active` 向量，供等待者搜索复用；任务状态转移、8 槽容量、255 项事件表和双 Matrix 并行接口均未改变。Scheduler 双 Matrix 调度、派发预取及结果存储回归通过。

远端 Vivado 2024.2、XC7A200T、8 槽/255 事件、相同 wrapper 与 100 MHz OOC A/B：Slice LUT 从 **8,504 降至 8,496（−8，约 −0.09%）**，FF 从 12,017 降至 12,016；BRAM/DSP 未变。setup WNS 两版均为 **−0.454 ns**，hold WNS 均为 **+0.048 ns**。这是可重复的轻微 OOC 收益，没有时序回退，但不足以对 122,182 LUT SoC 的约 22,182 LUT 缺口产生可见影响，不能外推或抵扣整机面积。RTL 仅因该项收益保留；后续需要转向千级 LUT 的描述符/控制存储与 SoC 外围结构，且保留 100 MHz 正时序门禁。A/B 利用率、层级和时序报告位于远端 `.work/scheduler_waiter_share_20261007/{baseline,candidate}/`。

### 7.111 MQR1 将 Q31 乘积寄存器缩到 56 位的候选拒收（2026-10-07）

隔离候选利用 Q31 multiplier 的 7 个低零位，把有符号 `INT32×M24` product 从 64 位保存改为 56 位，并将这些低零位折入 shift。低位宽专用流水与通用流水逐位差分覆盖 32 lane、随机输入和 shift 1–63；Direct Array 全回归通过。Qwen K=4864 与未改流水同为 **3,586 cycles**、PE active/available 均为 **9,728/9,728**。

同一 Direct Array Engine、XC7A200T、Vivado 2024.2、100 MHz OOC A/B 结果拒绝此写法：Slice LUT **30,504→31,913（+1,409）**，FF **22,800→22,813**，DSP 56、BRAM 17 均不变；setup WNS **+1.816→+1.915 ns**，hold WNS 均为 +0.023 ns。乘积寄存器虽然缩窄，但候选仍将其扩展到 64 位进入动态移位，并增加 shift<7 的左移回退，导致选择/移位网络抵消并超过寄存器节省。候选仅保存在 `.work/mqr1_product_width_20261007/ooc/`，未修改生产 RTL。下一轮若继续利用 M24，应以实际 profile 的 shift≥7 合同直接缩窄 quotient/舍入锥并验证真实 32K profile；仍须完整 Matrix/Vector 和 SoC OOC 面积时序门禁，不能只凭乘法器位宽推断收益。

同日追加的“Q31 shift≥7 专用窄 quotient”候选在通用 Direct Array 回归中失败：合法 W4A8 requant 向量使用小于 7 的 shift，结果从参考 `−19` 错到饱和值 `127`。由于 MQR1 公共 ABI 允许 shift 1–63，当前通用硬件不能把 Qwen profile 的窄范围当全局前提。该隔离候选在取得 OOC 报告前终止；结论为功能合同不足、无生产 RTL 修改，也不计面积收益。完整 Direct Array 日志位于 `.work/mqr1_product_width_20261007/direct_array_v2_run.log`。

### 7.112 MQR1 byte 选择显式 case 化的候选拒收（2026-10-07）

尝试将 RNE guard/sticky 路径中按 `round_byte_index` 选择 64-bit product 字节的变量右移，改写为 8 路静态 byte-slice `case`。MQR1 随机舍入等价回归与完整 Direct Array 回归通过；K=4864 仍为 3,586 cycles，PE active/available 9,728/9,728。

远端同一 Direct Array Engine、XC7A200T、Vivado 2024.2、100 MHz OOC A/B 显示 LUT **30,504→30,787（+283）**，FF **22,800→22,823**，DSP/BRAM 不变；setup WNS **+1.816→+1.873 ns**，hold 两版均 +0.023 ns。显式 case 提高了 slack，却增加 LUT，因此不符合当前面积首要目标，生产 RTL 保持原始可变 byte-select 写法。报告位于远端 `.work/mqr1_byte_mux_20261007/ooc/candidate/`，回归日志位于 `.work/mqr1_byte_mux_20261007/direct_array_run.log`。


### 7.113 Scheduler 任务槽降容候选拒收（2026-10-07）

为检验控制通路能否用更小的表项数量直接压面积，在 `tb_scheduler_dual_matrix` 上分别以
`TASK_SLOTS=4/6` 运行回归。4 槽候选在提交到 command 23 时超时；6 槽候选在 command 32 时超时。
这说明现有双矩阵并行回归需要至少 8 槽的接纳余量，不能只凭调度器能容纳两个 active Matrix
任务就把队列深度砍半。两次均为隔离 Verilator 参数覆盖，没有修改生产 RTL。

远端 Vivado 2024.2、XC7A200T、相同 `npu_task_scheduler_actual_wrapper` OOC 的已有 4/8 槽对照中，
4 槽为 **7,635 LUT / 11,681 FF / 30.5 BRAM tile / 744 LUTRAM**，8 槽为
**8,504 LUT / 12,017 FF / 32.5 BRAM tile / 656 LUTRAM**。虽然逻辑 LUT 少 869、FF 少 336、
BRAM tile 少 2，4 槽 LUTRAM 反而多 88，而且功能回归已失败；因此该容量缩减不能作为可接受的
面积优化，生产 SoC 维持 8 槽。回归日志在远端 `.work/area_scheduler_slots{4,6}_regression_20261007/`，
4/8 槽 OOC 报告在 `.work/area_scheduler_slots{4,8}_20261007/`。

同日完成的 1 MiB SoC stream-profile post-synth 快照为 **125,901 LUT**，其中 120,039 logic LUT、
5,594 LUTRAM LUT、268 SRL；层级为 Matrix/Vector **38,266**、Complex **20,632**、L1BUF
**17,168**、DMA **7,353**、Scheduler **6,837**、External Descriptor Loader **6,262**、SoC
shell **23,820 LUT**。该快照的 LUTRAM 超过 2,000 门槛，post-synth setup 也未通过；另有同源
基线及 cache-half/DMA-narrow 全 SoC 任务仍在运行，完成前不把其中任何候选外推为可部署结果。
该层级快照说明降 Scheduler 槽数不能同时满足功能与并行调度，后续应优先在 SoC shell、DMA
控制锥及可综合存储结构上找可等价化简的重复逻辑，或者明确评估保性能的微架构重组。

### 7.114 SoC I/D cache tag BRAM 映射可行性探针（2026-10-07，未合入）

为定位 SoC post-synth 中 5,594 LUTRAM 的来源，在 XC7A200T、Vivado 2024.2、100 MHz 下单独综合了当前异步 tag 阵列及同步 BRAM 1R1W 候选。探针使用 I-cache 2-way/2,048-entry、D-cache 2-way/4,096-entry 的实际几何，比较的 tag+valid 总量为 3,328 LUTRAM 和 764 逻辑 LUT；将 tag 存储改为同步 BRAM 后，存储映射为 4 RAMB36 + 2 RAMB18，tag 模块控制逻辑为 4 LUT，OOC 可少用约 4,088 LUT。

该探针只综合了 tag 存储，不是 cache/SoC 集成结果。I-cache 控制器需要将同步 tag 输出与数据 BRAM 返回拍对齐；D-cache 还通过独立读口执行写探测，不能直接套用单读口 BRAM。当前整机 BRAM 约 364.5/365 RAMB36 等效块，原 cache 容量下增加 tag BRAM 会超资源；与半容量 I/D cache 配置组合时，新增 tag BRAM 有机会由缩小 data RAM 释放的块数覆盖。后续增加了双读口/同步流水候选，见 7.115。

### 7.115 I/D cache tag 同步 BRAM 双读候选（2026-10-07，待整机资源门禁）

将 tag/valid 改成两个同步 BRAM 副本：I-cache 使用一个同步读口，D-cache 的读命中查询和写探测分别使用独立读副本；写入及失效清零广播到副本。对应控制器改为用请求接收沿锁存的 tag/index，在下一拍比较同步 tag/data BRAM 输出，保持 hit 响应一拍延迟。

远端 Vivado 2024.2、XC7A200T 的双读 OOC A/B 顶层同时保留异步基线和同步候选：总量为 **6,722 LUT**，其中基线 tag 为 **6,718 LUT**（5,504 LUTRAM、1,214 logic LUT），同步候选为 **4 LUT**；候选额外使用 **6 RAMB36 + 4 RAMB18**，约 8 个 RAMB36 等效块。按 I-cache 2-way/2,048-entry、D-cache 2-way/4,096-entry 几何估算，tag/valid 逻辑约可回收 6.7k LUT。BRAM 代价不可忽略：当前 1 MiB SoC 快照使用 364 RAMB36 + 1 RAMB18，接近器件 365 个 tile 上限；原 cache 容量下不能直接启用该候选，需与减半 I/D cache 配置一起重新跑整机综合。

远端 Verilator 通过同步双读 RAM 的独立地址读写测试、D-cache 两个 tag 读副本的不同地址并行测试，以及 2-way I-cache 同组冲突下的 miss、refill、两路 hit 小型集成仿真；hit 不再发出外部 AR 且返回数据正确。`make -C soc lint-alkaid lint-integration` 通过。SoC bare-metal smoke 因远端预期 GCC 安装缺少 `string.h`，未能进入软件编译/仿真，不能记为通过。半容量 I/D cache 与此 tag 候选的整机 post-synth 已在远端启动，8 线程，PID `3693011`，构建目录 `.work/area100k_tagbram_cachehalf_20261007/`，启动日志 `.work/area100k_tagbram_cachehalf_20261007.launch.log`。在报告产出前不视为整机 LUT/BRAM/时序验收；候选仍待资源门禁。

### 7.116 SoC 当前面积分布与 100k 缺口（2026-10-07）

当前最近一份 1 MiB、AreaOptimized_high post-synth 报告为 `.work/soc_l1_bc_aligned_20261007/`：总计 **122,182 LUT**，距 100,000 目标 **22,182 LUT**；Matrix/Vector **36,805**（其中 Matrix **35,805**）、Complex **20,632**、L1BUF **13,585**、External Descriptor Loader **6,261**、DMA **7,355**、Scheduler **8,160**、Program Sequencer **1,852**、SoC shell **23,820 LUT**。L1BUF 的 1 MiB 主存已映射为 256 RAMB36，没有 L1 LUTRAM；全芯片当前使用 364 RAMB36 + 1 RAMB18，BRAM 余量极小。post-synth setup WNS 为 **−11.511 ns**，所以面积目标和时序目标都未通过。

该报告仍使用分布式 tag RAM，不能把 7.115 的局部节省从 122,182 直接扣成整机结果。即使全几何 6.7k LUT tag 节省完整兑现，仍至少有约 **15.5k LUT** 需要从其他模块收敛；而半缓存下 tag 基线规模也会随 entry 数下降。后续优先级是等待当前半容量+同步 tag 整机报告，随后从 6.3k LUT 的 descriptor loader、Scheduler/descriptor 控制存储、Matrix requant 与 SoC shell 中筛选千级 LUT 级候选；每项需做同配置 OOC A/B 和功能门禁，不凭写法“更底层”推定面积必然下降。

### 7.117 L1 compact-A 64B 对齐半交换候选（OOC 正向，等待 ABI/整机验证）

当前 compact-A 的每个 K-group 按 `align_up(M * root_bytes, 8)` 紧凑存放，W4A8 的 M=1 每组仅 8 字节；L1BUF 因此要为 A 保留 16-bank 通用旋转网络。临时候选要求每组 A 起始地址对齐到 64 字节，使 A/B/C 都只需选择 bank 两半交换。远端 XC7A200T、Vivado 2024.2、1 MiB L1BUF、相同的 `PANEL_BC_64B_ALIGNED=1` OOC A/B 得到：基线 **15,805 LUT**，候选 **12,377 LUT**，减少 **3,428 LUT（21.7%）**；FF 均为 3,875、LUTRAM 均为 402、BRAM 均为 256 tile。100 MHz setup WNS 从 **−0.791 ns** 改善到 **−0.122 ns**，失败端点从 30 减为 10；局部时序仍未转正。候选 Verilator panel 地址回归通过，覆盖 compact A、对齐 B/C、W4A8/W4A4 及地址错误。

此结果来自隔离参数和临时 RTL，不代表当前 SoC 已使用这条数据布局，也不可以直接将 3,428 LUT 从整机报告扣减。要启用它，compiler packer、L1 scratch 分配和 Direct Array controller 的 `compact_a_group_bytes` 必须共同改成 64B group stride；每组填充会增加激活面板空间和搬运量，尤其 M=1 W4A8 的单组占用从 8B 增至 64B。因此下一步必须先核实当前模型所有 compact-A producer/consumer、评估 DDR/L1 搬运增长，再做编译器包回归和同配置完整 SoC 综合。未通过这些门禁前，不改变生产 ABI/参数。脚本、临时 RTL、仿真和远端 OOC 报告位于 `.work/l1_a64_aligned_ooc_20261007/`。

对保留的 Q25FUL2 32K 结构图（2026-09-20，`whole_token_executable=false`，仅用于布局代价静态估算）统计，697,624 条 compact-A DIRECT_GEMM 全为 M=1：688,128 条 INT16×INT16、9,496 条 W4A8；A 组步长均为 8B。按每组 64B 地址步长推算，逻辑 group span 从约 360.8 MB 增到 2,886.6 MB，8.0 倍；不同 source tensor 的区域和从 8.52 MB 增到 68.17 MB。该数字是展开指令图上的 L1 地址/逻辑跨度，不是 DDR 实际传输量，且结构图不是可执行 release 包；但足以说明全局 64B padding 会显著扩大 A 布局和 L1 周转压力。该候选暂不进入生产，后续只在不扩大紧凑数据布局的方案上继续压缩旋转网络。

### 7.118 Compact-A barrel 旋转改为共享 one-hot 选择（OOC 拒绝，2026-10-07）

为避免 64B 填充导致 compact-A 数据布局扩张，另测了共享 start-bank 译码、16 路 one-hot AND/OR 的任意 bank 旋转。Verilator 全 bank 地址回归通过，但 XC7A200T、Vivado 2024.2、1 MiB L1BUF、B/C aligned OOC 得到 **21,716 LUT**，相同源基线 **15,805 LUT**，增加 **5,911 LUT（37.4%）**；FF 基本不变，BRAM 仍为 256 tile。setup WNS 为 −0.183 ns，优于基线 −0.791 ns，但面积显著恶化，故拒绝该写法，不进入生产 RTL。报告和临时文件位于 `.work/l1_onehot_rotate_ooc_20261007/`。

### 7.119 外部描述符任务上下文收窄至 1728 bit（OOC 正向，SoC 综合待完成，2026-10-07）

当前外部描述符只由 opcode 48 的 MQR4 和 opcode 50 的 Dynamic-A8 Complex 使用。MQR4 解码器要求
`[2047:1728]` 为零，最后一个定义字段 `summary_stride` 位于 byte `0xd4..0xd7`；Complex 引擎只消费
低 1632 bit。由此将软件/DDR 记录保持为 256 byte、32-beat burst 不变，只把 loader 内部 cache、模板和
暂存宽度参数化；1728-bit SoC profile 在每次 MQR4 读取时仍检查被省略的 5 个尾 beat 为零，输出到
Scheduler/engine 时零扩展回 2048 bit。通用 `npu_single_core_top` 的默认仍为 2048 bit，SoC 的 Qwen
profile 可用 `NPU_DESC_CONTEXT_W=2048` 恢复完整上下文。

远端 Verilator `external-desc-integration-test` 与新增的 `external-desc-context-narrow-test` 均通过，后者
显式注入非零 MQR4 reserved-tail 并确认在 dispatch 前拒绝，同时覆盖 Complex 已定义字段、缓存命中及
DDR 不重复读取；SoC integration lint 通过。相同 Vivado 2024.2/XC7A200T/10 ns loader OOC A/B：
2048-bit 为 **7,852 LUT、4,446 FF、30 BRAM tile**；1728-bit 为 **6,922 LUT、3,786 FF、25.5 BRAM
tile**，分别减少 **930 LUT（11.8%）、660 FF 和 4.5 BRAM tile**。两者 setup 都未通过，WNS 为
−5.402 ns 与 −5.128 ns；候选不能视为时序收敛。

SoC Qwen 参数、Vivado generic 和 Make 入口现已接入 `NPU_DESC_CONTEXT_W`，默认 1728，并允许通用构建
恢复到 2048。含 1 MiB L1、I/D cache 各减半的完整 SoC 综合在远端运行：
`.work/area100k_cachehalf_desc1728_20261007/`；同配置但未收窄 descriptor 的前一轮仍在
`.work/area100k_tagbram_cachehalf_20261007/`。在整机 LUT/BRAM 与时序报告生成前，不将 930 LUT OOC
差值外推为整机收益，也不宣称达到 100k 目标。

### 7.120 通用 Matrix/Vector 与 Complex OOC 当前基线（2026-10-07）

为给后续通用 NPU 面积优化建立同工具、同器件的对照，在远端 Vivado 2024.2、
`xc7a200tfbg484-3` 上分别综合当前工作树的 `npu_matrix_vector_engine` 和
`npu_complex_engine`，未启用 Qwen-only 参数裁剪。Matrix/Vector OOC 使用 10 ns 时钟；Complex OOC
使用 8.333 ns 时钟，因此面积可作层级热点参考，时序数值需按各自约束理解。

| OOC 顶层 | Slice LUT | FF | RAMB36 + RAMB18 | DSP | setup WNS | hold WHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix/Vector | 65,678 | 50,169 | 53 + 17 | 79 | +0.994 ns @ 100 MHz | −0.011 ns，16 endpoints |
| Complex | 61,296 | 39,945 | 12 + 0 | 92 | +0.365 ns @ 120 MHz | −0.025 ns，146 endpoints |

Matrix/Vector 层级中，`npu_matrix_engine` 为 60,123 LUT，Vector engine 为 3,009 LUT；Matrix Direct
Array 为 46,828 LUT，其中 controller 17,251、requant pipeline 10,962、PE 阵列
`npu_reconfigurable_matrix_vector_array` 为 23,641 LUT。Scalar 控制路径约 4,492 LUT。Complex
层级中 controller 为 17,451 LUT，RMS-A8 stream 为 4,211 LUT，Dynamic-A8 stream 为
3,250 LUT，Online Softmax/PV 为 2,623 LUT；四条混合 FMA 流水合计约 12,514 LUT。

按 Matrix engine（不含 Vector ALU）加 Complex 计算，当前通用 OOC 合计约 **121,419 LUT**，比
80,000 LUT 上限高 **41,419 LUT**；若按完整 Matrix/Vector 顶层计，则合计 **126,974 LUT**。
两项 OOC 的 setup slack 为正，但 hold 均有少量失败；这不是 SoC 综合或 FPGA 部署通过结论。
下一步面积实验优先针对 Matrix Direct Array 控制与 requant 数据通路和 Complex controller/FMA
共享结构，保留通用命令语义；每个候选都需同参数 OOC A/B、功能回归及 setup/hold 检查。

报告与日志位于远端 `.work/npu_area_baseline_20261007/mv_retry/` 和
`.work/npu_area_baseline_20261007/complex/`。Matrix OOC 首次尝试因临时脚本遗漏
`npu_matrix_base_mul4x8.sv` 失败；修正文件列表后完成综合，本文只引用修正后的结果。

### 7.121 MQR1 低 7 位折叠乘积候选（OOC 拒绝，2026-10-07）

针对 requant pipeline 的 Q31 乘积尝试不物化乘积低 7 个零位，并将这 7 位折入 shift；shift 1–6
走左移支路，shift 7–63 走右移支路。与通用 MQR1 RTL 的 99 组 lane 向量差分回归通过，覆盖
随机正负累加值、zero point 及完整 shift 范围。但 XC7A200T、Vivado 2024.2、32 lane 独立 OOC
显示候选为 **21,783 LUT**，基线为 **15,397 LUT**，增加 **6,386 LUT（41.5%）**；FF 均为
18,009，DSP 均为 161，100 MHz setup WNS 均为 +3.096 ns。额外的 shift 分支和宽左移选择网络抵消
了 8 个乘积位的节省，因此候选拒绝，不进入生产 RTL。

Direct Array 集成 OOC 暂未完成：基线与候选都被 controller 第 219 行的常量 part-select
`desc_i[384 +: 20]` 触发 Vivado `[Synth 8-525] part-select width could not be resolved to a constant`。
该失败与候选数据通路无关；后续集成 A/B 需在不改变描述符功能的前提下修正综合兼容写法，再运行同配置测试。
独立综合报告和隔离候选位于远端 `.work/mqr1_foldshift_20261007/pipeline_baseline/`、
`.work/mqr1_foldshift_20261007/pipeline_candidate/`；候选源码只保存在 `.work`，未改动正式 RTL。

### 7.122 PE 模式输入互斥选择（面积正向，2026-10-07）

PE 的 W4A8、INT8 和 INT16 三种模式由 dtype 与 W4A8 标志互斥。原实现对每个 multiplier 的 A/B
输入分别生成三路 AND 掩码后 OR 合并；改为互斥 `if/else` 选择，并将 INT8 两个等价的 B signed
条件化简为 `mode_int8`。乘法器、累加器、吞吐和指令接口均保持不变。

远端 Verilator 的 3,000 周期双实例随机差分通过；正式 PE 的 `outer-pe-packed` 400,000-cycle、
`outer-pe-w4a8-compact` 测试以及 Direct Array 全回归通过，覆盖 W4A8、INT8、INT16、W6A8、
MQR1/MQR2/MQR3、累加、长 K 和多 tile。Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz 同参数 OOC
A/B：单 PE **2,270→2,166 LUT（−104，−4.6%）**；Direct Array **47,123→47,016 LUT（−107，
0.23%）**，FF **32,385→32,379**，RAMB36/RAMB18 **49/16**、DSP **65** 均不变。Direct Array
setup WNS **+1.152→+1.291 ns**，hold WHS **+0.013 ns** 不变，均无失败端点。独立 PE 与 Direct
Array 报告位于远端 `.work/matrix_pe_mode_mux_20261007/`。

Direct Array A/B 两边使用了同一临时 controller 副本，将 `desc_i[384 +: 20]` 改写为等价的
`desc_i[403:384]`，只为绕过 Vivado 对原 part-select 的解析错误；该 controller 改写没有进入正式
RTL，因而 A/B 差异仅来自 PE 模式选择。面积收益较小，但已在集成层确认且时序未退化。

### 7.123 Matrix requant 范围校验改为符号扩展检查（OOC 拒绝，2026-10-07）

尝试用“高位均为目标符号位”替代 INT4/8/16 的 signed min/max 比较，以减少 requant 参数范围
校验逻辑。功能上与原合法范围等价，候选 Direct Array Verilator 全回归通过；但 XC7A200T、
Vivado 2024.2、100 MHz 完整 Direct Array OOC 中，基线 **47,016 LUT / 32,379 FF**，候选
**48,076 LUT / 32,425 FF**，增加 **1,060 LUT** 与 46 FF，DSP、BRAM 不变。setup WNS 从
**+1.291 ns** 变为 **+1.328 ns**，两者 hold WHS 均为 +0.013 ns；面积增量明显，候选拒绝，未改
正式 RTL。范围比较器由常量界限改成宽符号位比较并未带来 LUT 节省。

A/B 都以相同临时 controller 语法副本将 `desc_i[384 +: 20]` 写成 `desc_i[403:384]`，用来绕开
Vivado 解析问题；其余唯一差异是三个有符号范围校验。日志和隔离候选位于远端
`.work/matrix_controller_signedfit_20261007/`。

### 7.124 阵列级共享 A 操作数选择（OOC 拒绝，2026-10-07）

观察到 4×4/2×8 拓扑中四个物理 PE 每相位使用相同的 A root，尝试把 A 的动态选择器从 PE 局部
提到阵列层共享；elementwise 仍保留 PE 独立索引。通用 Direct Array 与 W4A8 分组功能回归均通过，
包括 K=4864 用例，PE 活跃周期统计不变。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、10 ns、`W4A8_ONLY=1` 的同脚本阵列 OOC A/B 否定了
该写法：基线 **4,958 LUT / 4,783 FF**，候选 **5,840 LUT / 4,783 FF**，增加 **882 LUT（17.8%）**；
RAMB36/RAMB18 均为 16/16，DSP 均为 32。setup WNS 从 **+1.936 ns** 降为 **+1.381 ns**，hold
WHS 为 **+0.105→+0.107 ns**，无 setup/hold 失败端点。显式建立共享选择器造成额外的选择/拓扑
门控逻辑，综合器原先已能较好地共享等价部分。候选 RTL 已撤回，未进入生产设计。A/B 报告位于
远端 `.work/matrix_shared_a_20261007/{baseline,candidate}/`。

### 7.125 Requant 合并 prior-result 与 output-zero-point（OOC 无面积收益，2026-10-07）

尝试在 MQR1 输入级把每 lane 的 `prior_result + output_zero_point` 预先合成有符号 33-bit 值，
沿现有流水传递，末级从三个操作数相加变成两个操作数相加，并移除各级重复延迟的公共
output-zero-point 寄存器。该变换保持两项 INT32 相加的完整 33-bit 精度，不改 valid latency 或
LANES 吞吐。远端 Verilator baseline/candidate 双实例对照接受 800 个连续向量，逐周期比较 valid
和 16 lane 输出均一致。

远端 Vivado 2024.2、`xc7a200tfbg484-3`、10 ns OOC，按 SoC W4A8 参数（8 lane、21-bit activation
sum、zero-A、Q31 low-7）综合，baseline 和 candidate 都是 **3,453 LUT / 4,247 FF / 24 DSP**；
setup WNS 均为 **+4.781 ns**，hold WHS 均为 **+0.064 ns**。映射器已把原三操作数末级加法和新
预加结构映射成相同资源规模，候选无 LUT/FF 收益，已撤回。独立 OOC 报告位于远端
`.work/mqr_prior_zp_combine_20261007/{baseline,candidate}/`。本机 Icarus `matrix-requant` 目标在
原始基线 RTL 上也触发 VVP 内部断言，因此该目标不能用于判断此候选；等价性以远端 Verilator
双实例对照为准。

### 7.126 INT8 字节和缩窄到 12 位（OOC 拒绝，2026-10-07）

`sum_int8_word` 将 8 个有符号字节相加，其数学范围为 −1024…1016，理论上 12 位有符号数足够。
尝试把函数内部 32 位累加收窄至 12 位，最后再符号扩展回原 32 位接口；Direct Array 候选通过
Verilator 回归，包括 W4A8 grouped requant、panel gaps、反压以及矩阵 datatype 用例，计算周期和
PE 活跃统计保持一致。

但远端 Vivado 2024.2、`xc7a200tfbg484-3`、10 ns controller OOC 表明这一改写破坏了工具对该求和与
`activation_sum_q` 更新的跨表达式合并：基线 **15,529 LUT / 11,479 FF / 65 DSP**，候选
**16,682 LUT / 11,498 FF / 65 DSP**，增加 **1,153 LUT**。controller 自身从 3,317 LUT 增至
4,537 LUT；MQR1 子树变化为 12,212→12,145 LUT。setup WNS 从 **+1.906 ns** 降至 **+1.609 ns**，
WHS 均为 **+0.055 ns**。虽然窄归约本身从 9 输入 32 位变成 8 输入 12 位，最终结构却更大，
因此已撤回，不进入生产 RTL。

功能日志显示全量 Direct Array 用例通过。A/B 源快照 SHA-256 分别为基线
`abc5c9a4745c2faf70bf62c47bf6742cd50db322721ddc64c7485aedd472f993`、候选
`a2501b2654513487e9a69447c3421d6b224f54173c7129d9a3e92807c9c558ad`；远端报告位于
`.work/matrix_controller_sum12_ab_20261007/{baseline,candidate_correct}/`。该结果说明局部最小位宽
并不保证 LUT 更低，后续算术改写必须以完整表达式锥的综合结果为准。

### 7.127 W4A8-only 面板解码专用化（OOC 正向，2026-10-07）

Direct Array datapath 的通用面板解码支持 INT4/INT8/INT16、W4A8、Q6 及紧凑/兼容 A 排布。
在 `W4A8_ONLY=1` 的专用构建中，这些运行时选择已由参数固定；提交 `0b0567a`
（`Specialize W4A8 direct-array panel decode`）为该参数分支直接映射 16 路 A root 和 16 路 packed
W4 权重 root，保留默认 `W4A8_ONLY=0` 的通用实现与接口。

XC7A200T、Vivado 2024.2、同一 Direct Array datapath OOC、`W4A8_ONLY=1`、8.333 ns A/B：基线
**19,081 LUT / 15,705 FF**，候选 **18,461 LUT / 15,703 FF**，减少 **620 LUT（3.25%）**、2 FF；
RAMB36/RAMB18 为 **17/16**、DSP 为 **32**，均不变。setup WNS **+0.239→+0.188 ns**，hold WHS
均为 **+0.029 ns**，均无失败端点。候选不会改变通用默认参数下的实现面积，也不是完整 Matrix 或 SoC
面积结果。

当前 `make -C rtl direct-array-test` 全回归通过；另对基线与候选的 `W4A8_ONLY=1` 面板 A/B 做了
1,000 组随机 2,048-bit 输入差分，`panel_a_roots` 与 `panel_b_roots` 每组完全一致。OOC 文件位于
`.work/matrix_panel_w4a8_specialize_20261007/{baseline_run,candidate_run}/`，差分测试位于
`.work/panel_decode_equiv_20261007/`。此项面积收益仅在构建显式选择 W4A8-only profile 时成立；通用
构建仍保留全部受支持的数据模式。

### 7.128 Requant header 保留字段寄存器压缩（OOC 拒绝，2026-10-07）

Direct Array controller 原先将 512-bit requant header 全部寄存，但格式只使用低 288 bit；高
224 bit 仅用于验证必须为零。候选把 header 寄存器缩到 288 bit，并增加一个标志寄存器保存高位
全零检查结果。候选通过本地 `make -C rtl direct-array-test` 对应的 Verilator 全回归，覆盖默认
及 panel gap 场景。

远端 Vivado 2024.2、XC7A200T、10 ns OOC A/B 以同一生产 controller 基线源码
`abc5c9a4745c2faf70bf62c47bf6742cd50db322721ddc64c7485aedd472f993` 综合。基线为 **15,529 LUT /
11,479 FF / 65 DSP**；候选 `2573ab777ff73abfac4e945fdc93952fb7a4f13e93836b30d19a2c167eacf6d3` 为
**16,366 LUT / 11,267 FF / 65 DSP**。虽然减少 212 FF，LUT 反增 **837（5.39%）**；setup WNS
`+1.906→+2.147 ns`，hold WHS `+0.055→+0.065 ns`，均无失败端点。综合为高位检查及其状态标志增加的组合逻辑
超过了寄存器压缩收益，因此候选未进入生产 RTL。候选和报告留在 `.work/mqr_header_224red_20261007/`。

### 7.129 MQR1 固定 shift 窗口专用移位器（面积正向但合同不适用，拒绝合入，2026-10-07）

为测量 MQR1 最后的商移位与舍入网络，建立了 `shift=32..42` 的 compile-time 专用候选：商从
乘积高 32 bit 做最多 10 bit 右移，guard/sticky 只检查对应的 11-bit 窗口；默认通用实现仍支持
全部合法 shift。针对 8-lane、21-bit activation sum、zero-A、Q31 low-7 的 3,000 组连续随机向量，
候选与通用 RTL 逐周期比较，valid 延迟、输出结果全部相同。

远端 Vivado 2024.2、XC7A200T、8.333 ns 同 wrapper OOC：通用路径为 **3,453 LUT / 4,247 FF /
24 DSP**，候选为 **2,189 LUT / 4,207 FF / 24 DSP**，减少 1,264 LUT（36.6%）和 40 FF；setup
WNS 均为 **+3.114 ns**，hold WHS 均为 **+0.064 ns**，无失败端点。该数字仅适用于 shift 已由
编译期合同保证落在 32..42 的专用实例。

当前通用 MQR1 ABI 明确允许 shift **1..63**，MQR3 的 compact 编码范围则为 **23..38**；两者均不
能证明 32..42 的假设对所有任务成立。故该实验不能用于当前 NPU 通用 requant 通路，不修改生产 RTL，
也不计入实际面积收益。只有未来出现独立、可验证的全任务 shift 范围合同后，才重新评估专用实例。
候选、逐拍差分 bench 和远端 OOC 报告位于 `.work/mqr_shift32_42_20261007/`。

### 7.130 MQR1 符号前缀溢出检测与故障地址窄加法（OOC 正向，2026-10-07）

MQR1 原本先对 64 位乘积做可变算术右移，再比较商的高位是否为符号扩展。候选用乘积符号失配位的前缀 OR
直接判断 35 位商是否溢出，保留 1..63 的通用 shift 合同、舍入结果和饱和语义。Direct Array controller
的 AXI/L1 故障地址计算也按实际操作数宽度收窄：一般 base+offset 用 21 位，requant 地址、profile
记录长度及 128-byte 偏移的三项和用 22 位，最终仍零扩展到 48 位故障地址。后者避免原 48 位加法器
进入控制状态判定关键路径。

以 XC7A200T、Vivado 2024.2、Direct Array controller OOC，在 120 MHz（8.333 ns，uncertainty 0.2 ns）
进行 A/B 综合。基线为 **15,529 LUT / 11,479 FF / 65 DSP**；组合候选为 **15,319 LUT / 11,294 FF /
65 DSP**，减少 **210 LUT（1.35%）和 185 FF（1.61%）**。WNS 从 **+0.239 ns** 增至 **+0.587 ns**，WHS
从 **+0.055 ns** 增至 **+0.065 ns**，两者均无失败端点。层级报告中 MQR1 子树减少 237 LUT、192 FF；
控制器自身增加 27 LUT、7 FF，整体仍有净收益。

组合 RTL 通过 `make -C rtl direct-array-test`，覆盖 grouped W4A8 requant、MQR2/MQR3、不同矩阵位宽、
panel gaps、backpressure 及多种 tile 形状；测试输出 `TB_NPU_MATRIX_DIRECT_ARRAY_ENGINE_PASS`。
远端 A/B 报告位于 `.work/mqr_sign_prefix_20261007/combined_120/`。这是 controller OOC 结果，不代表
完整 Matrix/Vector 或 SoC 面积及时序；完整模块及 SoC 综合仍需分别验证。
### 7.131 MQR4 scale multiplier 改为直接有符号乘法（controller OOC 拒绝，2026-10-07）

为减少原 64-bit 绝对值转换、两段 32×24 乘积及末端符号恢复，实验以 64-bit signed value 乘以
零扩展的 24-bit Q31 significand，并保留原 3 级 valid 延迟、非法 multiplier/narrow 合同和 95-bit
结果接口。MQR4 scale-mul testbench 的 1,013 项随机、边界及非法合同用例全部通过。独立子模块 OOC
（XC7A200T、120 MHz、uncertainty 0.2 ns）从 **322 LUT / 305 FF / 4 DSP** 降至
**127 LUT / 304 FF / 4 DSP**，WNS 均为 +3.064 ns。

但同设置的完整 MQR4 controller OOC 中，基线 **7,929 LUT / 7,544 FF / 6 DSP**，候选为
**8,173 LUT / 7,179 FF / 6 DSP**：尽管少 365 FF，实际只少 38 个 scale 子模块 LUT，而 controller
整体反增 **244 LUT**。WNS 从 −0.611 ns 改善到 +0.061 ns，WHS 为 +0.061 ns 与 +0.055 ns，候选时序
改善但面积方向不符本阶段首要目标，因此不进入生产 RTL。结论是 standalone multiplier OOC 的
面积收益不能代表完整 MQR4 综合；必须用完整 controller 的层级结果作面积门禁。候选和 A/B 报告在
`.work/mqr4_signed_product_ooc_20261007/`。

### 7.132 MQR4 末级移位前移以减少流水寄存器（controller OOC 拒绝，2026-10-07）

在 7.131 的直接有符号乘法基础上，第二版候选把 95-bit 结果移位从第三级输出组合路径移到第一级，
移除中间的 95-bit `result_shift_q`，同时保持 `result_valid_o` 对消费者可见的周期不变。scale-mul
testbench 的 1,013 项随机、边界及非法合同用例继续全部通过。独立 scale-mul OOC 从基线
**322 LUT / 305 FF / 4 DSP** 降至 **120 LUT / 216 FF / 4 DSP**，WNS 均为 +3.064 ns。

完整 MQR4 controller OOC 则未达到面积正收益：基线 **7,929 LUT / 7,544 FF / 6 DSP**，候选
**7,945 LUT / 7,468 FF / 6 DSP**，减少 76 FF 但增加 16 LUT。层级结果显示 scale-mul 子树减少
352 LUT、89 FF，`final_rne` 增加 118 LUT，controller 自身增加 249 LUT；局部寄存器/乘法器优化
的收益被相邻组合逻辑映射抵消。WNS 从 −0.611 ns 改善至 −0.273 ns，但仍未通过 120 MHz；setup
失败端点从 5 个降至 2 个，hold WHS 从 +0.061 ns 变为 +0.055 ns。

该候选既没有降低完整 controller LUT，也未达到目标时序，因此不进入生产 RTL。此结果再次说明面积门禁
应以实际层级集成结果为准；不把独立算术单元的显著收益直接外推到 NPU 总面积。A/B 报告及候选保存在
`.work/mqr4_signed_product_ooc_20261007/controller_ooc_v2/`，生产 RTL 未改动。

### 7.133 MQR1 Q31 multiplier 流水寄存压缩（Direct Array OOC 拒绝，2026-10-07）

Q31 multiplier 的 7 个低位在 `ASSUME_Q31_LOW7_ZERO=1` 路径不参与乘法，候选将流水中的 32-bit multiplier
寄存表示改成存储 `[30:7]` 的 24-bit significand，并在乘法点恢复原数值。原版与候选的 16-lane
symmetric-A8 等价测试连续输入 400 组随机向量，输出和 valid 延迟逐拍一致。

远端 Vivado 2024.2、XC7A200T、Direct Array Engine、`W4A8_ONLY=1`、`MQR1_REQUANT_ENABLE=1`，
8.333 ns 时钟及 0.2 ns uncertainty 的 OOC A/B 显示：基线 **30,417 LUT / 22,825 FF / 56 DSP /
25 BRAM tile**，候选 **30,501 LUT / 22,789 FF / 56 DSP / 25 BRAM tile**。候选少 36 FF，但增加
84 LUT；requant pipeline 子树 LUT **7,049→7,181（+132）**。WNS **+0.241→+0.184 ns**，WHS 均为
**+0.048 ns**，setup/hold 均无失败端点。寄存器窄化没有变成 LUT 收益，且略损时序，因此不合入。

差分 bench、同步的 OOC 源和报告位于 `.work/mqr1_q31_register_pack_20261007/`。该实验也说明，
RTL 中显式缩短寄存字段可能改变分段/符号扩展映射；后续必须检查完整流水层级资源，而不能把理论 FF
位数差直接当成 LUT 面积改进。

### 7.134 PE context RAM 写后读旁路移入 RAM（BRAM 推断失败，拒绝，2026-10-07）

尝试把 context RAM 的同址写后读行为移动到 RAM 模块内部，并删除 PE 每个 bank 的最近写旁路寄存器，
希望减少分散在 PE 外部的旁路控制。候选没有修改生产 RTL。Direct Array testbench 的默认场景与
`+panel_gaps` 场景均通过，覆盖 W4A8 requant、MQR2/MQR3、K=4864、INT8/INT16 和 backpressure。

但 XC7A200T、Vivado 2024.2、8.333 ns 下的 Direct Array OOC 显示，基线为 **45,542 LUT / 32,186 FF /
49 RAMB36 + 16 RAMB18 / 65 DSP**，候选为 **50,740 LUT / 33,926 FF / 1 RAMB36 / 3,584 LUTRAM /
65 DSP**。Vivado 报告 `ram_style="block"` 不可满足并回退到 LUTRAM；WNS 也由 **−0.251 ns** 降至
**−0.440 ns**。虽然功能测试通过，BRAM 映射破坏、LUT 增加 5,198 且时序变差，因此拒绝该写法，
保留原 RAM 模块模板。候选和 OOC 报告位于 `.work/pe_writefirst_ram_20261007/`。

### 7.135 PE 四 bank 最近写旁路合并为单份寄存器（Direct Array OOC 拒绝，2026-10-07）

在保留原 `npu_matrix_pe_context_ram` BRAM 推断模板的前提下，将每个 PE 的 4 份最近写入数据/槽位旁路
改为一份全局最近写记录（数据、bank、slot、valid）。四个 context bank 的同步 RAM、读延迟和有效位管理均
保持不变。Direct Array testbench 默认与 `+panel_gaps` 两种运行均通过，覆盖 grouped W4A8 requant、MQR2/MQR3、
K=4864、INT8/INT16、backpressure 和多 tile 序列。

远端 XC7A200T、Vivado 2024.2、`W4A8_ONLY=0 MQR1_REQUANT_ENABLE=1`、8.333 ns OOC A/B：基线为
**45,542 LUT / 32,186 FF / 49 RAMB36 + 16 RAMB18 / 65 DSP**；候选为 **45,797 LUT / 30,790 FF /
49 RAMB36 + 16 RAMB18 / 65 DSP**。FF 减少 1,396，但 LUT 增加 255；WNS 从 **−0.251 ns** 降至
**−0.313 ns**，hold WHS 均为 +0.058 ns，setup 失败端点均为 83。BRAM 映射正常，但本项目当前以 LUT 面积
收敛为首要门槛，该候选净 LUT 面积变差且 setup 略差，因此不合入。候选与 OOC 报告位于
`.work/pe_global_lastwrite_20261007/`。

### 7.136 深 2 宽 FIFO 改回顺序 head/tail 存储（独立 FIFO OOC 拒绝，2026-10-07）

针对 A/B operand FIFO 的宽浅结构，比较 `npu_sync_fifo` 的 `CIRCULAR_DEPTH2=1` 与标准 head/tail
实现。宽度 1024、深度 2 的 XC7A200T Vivado 2024.2 OOC 结果：标准 head/tail 为 **1,048 LUT / 2,068 FF**，
循环存储为 **519 LUT / 2,052 FF**；WNS 分别为 +6.229 ns 和 +6.359 ns。顺序版本约多一倍 LUT，setup 也
略差，确认当前循环 head-select 结构更适合宽浅 operand FIFO。本轮只做独立 FIFO 映射比较，没有改 RTL；
报告位于 `.work/pe_global_lastwrite_20261007/fifo_probe/`。

### 7.137 PE 位宽输入选择改为 one-hot 掩码 OR（Direct Array OOC 拒绝，2026-10-07）

将 W4A8、INT8/W6A8、INT16 互斥数据选择从优先级 `if/else` 改成掩码后 OR，保持 4×8 cell 配置、符号规则、
流水边界和输出合同不变。Direct Array 默认与 `+panel_gaps` 功能仿真均通过，但远端 XC7A200T、Vivado 2024.2、
`W4A8_ONLY=0 MQR1_REQUANT_ENABLE=1`、8.333 ns OOC 显示 LUT **45,542→45,608（+66）**，FF **32,186→32,194**，
BRAM/DSP 不变；PE[0] 组合核 LUT **3,260→3,537（+277）**。WNS **−0.251→−0.446 ns**，setup 失败端点均为 83。
因此综合器已能更好地处理原优先级选择，这种手工 one-hot 写法反而扩大逻辑并损失时序，不合入。实验位于
`.work/pe_onehot_select_20261007/`。

### 7.138 PE 输出归一化 INT8/INT16 加法器共享（PE OOC 拒绝，2026-10-07）

尝试将四个并行输出的 INT8“两个 32-bit lane 合并后加 seed”与 INT16“48-bit 累加值加 seed”改成共享
48-bit 加法器：按 dtype 先选择待加数，再与 seed 相加；保留 compact W4A8 分支。Direct Array 默认与
`+panel_gaps` 功能仿真通过。远端 XC7A200T、Vivado 2024.2、单 PE（64 contexts、流水乘积、通用位宽）OOC
中，基线 **2,166 LUT / 621 FF / 12 RAMB36**，候选 **2,232 LUT / 621 FF / 12 RAMB36**；WNS 均为
+0.942 ns。候选增加 66 LUT，故不进入整阵列综合和生产 RTL。差分 RTL、测试和报告位于
`.work/pe_output_add_share_20261007/`。

### 7.139 MQR1 prior-result 与 output-zero-point 预加窄化（requant OOC 拒绝，2026-10-07）

针对末级 `rounded + prior_result + output_zero_point`，尝试先将两个 INT32 偏置合成精确 33-bit 和，再与
rounded 值做 36-bit 相加，保持完整 signed range 与 saturate 语义。Verilator 的 generic/symmetric requant
testbench 通过。远端 XC7A200T、Vivado 2024.2、16 lanes、21-bit activation sum、通用 affine correction、Q31
low-7、8.333 ns OOC：基线 **6,484 LUT / 7,911 FF / 65 DSP**，候选 **7,023 LUT / 7,911 FF / 65 DSP**；
WNS +2.781→+2.808 ns。候选增加 539 LUT，说明原三操作数表达式映射更紧凑；不合入。Icarus 在原 baseline
testbench 上也触发运行时内部断言，因此本轮功能验证采用 Verilator。候选与报告位于
`.work/mqr_offset_add_narrow_20261007/`。

### 7.140 MQR1 符号扩展饱和检测（Direct Array 集成拒绝，2026-10-07）

为替换 33/40-bit corrected value 对 INT32 上下界的比较，候选改用高位是否全部等于 bit31 的符号扩展检测，
不改变饱和结果。generic/symmetric requant testbench 和另加的正负 corrected-overflow 边界用例均通过。
16-lane MQR standalone OOC 为 **6,484→6,421 LUT（−63）**、FF **7,911→7,639（−272）**、65 DSP 不变，
WNS +2.781→+3.430 ns。

但同配置 Direct Array Engine 全部展开综合中，基线 **45,542 LUT / 32,186 FF / 49 RAMB36 + 16 RAMB18 /
65 DSP，WNS −0.251 ns，83 个 setup 失败端点**；候选为 **45,792 LUT / 32,231 FF / 相同 BRAM 与 DSP，
WNS −0.341 ns，88 个 setup 失败端点**。MQR 子树 LUT 下降 76，但全阵列反增 250 LUT；该结构替换不合入。
实验说明局部比较器节省不能替代集成层级资源验证。测试与报告位于
`.work/mqr_saturation_signextend_20261007/`。

### 7.141 Matrix/Vector bypass cache 改为通用直映索引（OOC 正向，2026-10-07）

`npu_mv_bypass_cache` 原先对所有缓存项并行比较 tag，再按命中项、空项或轮换指针选择填充位置；lookup 和写入选择逻辑形成较大的比较/优先级网络。候选使用对齐 beat 地址的低位选择固定 cache slot，保留完整 tag 比较、逐字节有效掩码、外部/Vector 写失效和 Matrix 写后读一致性。它不依赖模型或算子类型；`ENTRIES` 必须为 2 的幂，现有默认 8-entry 和 SoC 的 2-entry 配置均满足。

缓存定向 Icarus 测试通过。完整 `tb_npu_matrix_vector_engine` 在候选和 HEAD 基线都于同一 `Packed INT4 Vector context completion mismatch` 断言失败，因此该失败归属当前测试基线，不能作为本候选的通过证据；其他 NPU 功能仍需后续修复该基线用例后再做整机回归。

远端 XC7A200T、Vivado 2024.2、8.333 ns OOC、`ENTRIES=8` 的 A/B 综合结果为：基线 **1,848 LUT / 723 FF**，候选 **1,305 LUT / 720 FF**，减少 **543 LUT（29.4%）**、3 FF；无 BRAM/DSP。WNS 从 **−2.349 ns** 改善到 **+2.004 ns**，候选没有 setup/hold 失败端点。综合脚本及报告位于 `.work/mv_bypass_directmap_20261007/`。

直映会比原 8-way associative cache 更容易发生冲突替换，可能降低某些访问序列的旁路命中率；容量和数据一致性语义不变，冲突只导致回到 L1 读。面积收益明确，但吞吐影响尚未用完整模型流量量化，因此保留为通用面积优化并记录该性能限制，不把这项 OOC 收益外推为 Matrix/Vector 整体同幅度下降。

随后对集成顶层 `npu_matrix_vector_engine` 做同约束 OOC A/B（XC7A200T、8.333 ns、相同源码快照）确认综合器中的实际收益：全模块 LUT 从 **66,928** 降至 **66,445**（−483，约 **0.72%**），FF 从 **50,170** 降至 **50,164**；层级报告中的 `u_bypass_cache` 从 **1,692 LUT** 降至 **1,267 LUT**（−425）。集成级综合/优化估算 WNS 从 **−2.124 ns** 改善至 **−0.758 ns**，但仍未满足 120 MHz；因此此项没有恶化时序，且缩短了关键路径，仍不能据此宣称 Matrix/Vector 已达到 120 MHz。完整报告为 `.work/mv_bypass_directmap_20261007/engine_{baseline,candidate}_{utilization,utilization_hier,timing}.rpt`。

### 7.142 PE dtype 操作数选择改为掩码 OR（Direct Array OOC 拒绝，2026-10-07）

尝试把每个共享 4×8 乘法单元的 dtype 优先 mux 改为 mutually-exclusive mode mask 与按位 OR，意图缩短选择链并减少 LUT。PE 400,000-cycle 和 W4A8 compact seed 测试通过，Direct Array 默认及 `+panel_gaps` 测试也通过；但同条件完整 Direct Array OOC 中 LUT **45,542→45,608（+66）**、FF **32,186→32,194（+8）**，setup WNS **−0.251→−0.446 ns**，失败端点均为 83，hold WNS 均为 +0.058 ns。逻辑等价但综合映射更差，故不保留 RTL 改动。A/B 源码和 Vivado 报告在 `.work/pe_onehot_select_20261007/`。

### 7.143 Matrix/Vector 旁路缓存省略可由索引隐含的 tag 位（集成 OOC 正向，2026-10-07）

在通用直映缓存中，slot index 已由对齐 beat 地址的低 `ENTRY_IDX_W` 位唯一确定；原缓存仍在每项 tag 中重复保存这些位。候选只保存高位 tag，并在外部写、Vector 写和 Matrix 请求写的 snoop/失效匹配中同时验证索引位，因此不改变命中地址、逐字节有效掩码或写后读一致性语义。改动适用于任意合法的 2 的幂 `ENTRIES`，没有模型专用逻辑。

`make -C rtl/engines mv-bypass-cache` 定向仿真通过。远端 Vivado 2024.2、XC7A200T、8.333 ns OOC A/B 中，8-entry 缓存单体从 **1,305 LUT / 720 FF** 降至 **1,257 LUT / 696 FF**（−48 LUT、−24 FF），WNS **+2.004→+1.815 ns**，仍为正。集成 `npu_matrix_vector_engine` 的同源 A/B 综合确认全模块从 **66,445 LUT / 50,164 FF** 降至 **66,422 LUT / 50,137 FF**（−23 LUT、−27 FF）；层级缓存从 **1,267 LUT / 720 FF** 降至 **1,217 LUT / 696 FF**。集成 WNS 均为 **−0.758 ns**，但 TNS 从 **−117.634 ns** 变为 **−127.170 ns**，因此该修改有小幅 LUT 收益且 WNS 未变，不能据此声称时序改善或达到目标频率。

报告与 A/B RTL 快照位于 `.work/mv_cache_tag_compress_20261007/`。该收益较小，但无需牺牲功能或性能并已在集成层确认，故保留为通用面积优化。

### 7.144 Complex `element_addr` 先选偏移再统一加基址（集成 OOC 拒绝，2026-10-07）

针对 Complex controller 中按 dtype 分支重复书写 `row_base + scaled_col` 的地址函数，试验先依据 INT8/INT16/INT32 选择 21-bit 字节偏移，再统一执行一次 `row_base + byte_offset`，算术结果保持模 $2^{21}$ 等价。候选不改生产 RTL，文件快照为 `.work/complex_addr_share_20261007/npu_complex_controller_candidate.sv`。

远端 XC7A200T、Vivado 2024.2、8.333 ns OOC 中，controller 子树 LUT 从 **17,451 降至 17,211**（−240），综合统计的 21-bit 加法器从 42 个降至 37 个；但跨层映射后 Complex 顶层 LUT **61,296 增至 61,441**（+145），FF **39,945 降至 39,933**。WNS 从 **+0.365 ns 改善至 +0.445 ns**，BRAM/DSP 不变。由于用户关注的顶层 LUT 反而增加，该改写拒绝合入；controller 子树的局部节省不能代表 NPU 顶层面积收益。基线报告在 `.work/npu_area_complex_20261007/`，候选报告在 `.work/complex_addr_share_20261007/`。

### 7.145 Complex mixed-FMA 请求标签复用互斥字段（OOC 正向，2026-10-07）

Mixed-FMA 的每个 L1 请求标签原先为 29 bit：20-bit fault address、读写标志、2-bit 槽位、3-bit 读 stream，以及仅写请求使用的 3-bit lane count。读 stream 和写 lane count 由请求方向互斥选择，候选将其合并为一个 3-bit `tag_aux`，标签 FIFO 从 29 bit 缩为 26 bit；fault address、槽位编号、错误返回和进度计数语义不变。

远端 XC7A200T、Vivado 2024.2、generic Complex OOC 的同源 A/B 已重复验证。两轮基线/候选结果相同：Complex 顶层 **61,296→60,748 LUT（−548，约 −0.89%）**、FF **39,945→39,922（−23）**，12 RAMB36、92 DSP 不变；WNS **+0.365→+0.370 ns**。层级统计中 mixed-FMA stream 从 4,929 降至 4,815 LUT；FIFO 单体 LUT 计数受综合映射变化影响并未下降，因此面积结论只按完整 Complex 顶层 A/B 统计，不把 bit 数减少直接等同于 FIFO LUT 收益。

使用候选 stream 的 `tb_npu_complex_engine` Verilator 仿真通过，覆盖 FP32/FP16 Mixed-FMA 计算与写回；候选 RTL lint 通过。综合报告与复跑日志位于 `.work/complex_tag_compact_20261007/`。此项是通用标签编码压缩，不依赖模型或 workload。

### 7.146 MQR4 删除冗余整条描述符寄存器（Matrix/Vector OOC 正向，2026-10-07）

MQR4 接收描述符时已经把执行所需字段分别锁存到窄寄存器，但又把完整 2048-bit `desc_i` 保存到 `desc_q`，供下一周期的描述符校验器读取。候选让校验器直接检查握手周期的 `desc_i`，并在握手时锁存 `desc_valid`；后续执行仍使用原先锁存的字段，接口、描述符 ABI、执行周期与错误状态语义不变，移除 `desc_q` 的 2048-bit 寄存器。

`make -C rtl/engines matrix-mqr4-scale` 的 1,013 项算术用例通过，`make -C rtl/engines matrix-mqr4-exec` 的 MQR4 v2/v3/v4、compact-wide、两行归约、尾列和 readback 回归通过。远端 Vivado 2024.2、XC7A200T、100 MHz、0.2 ns uncertainty 的 MQR4 controller OOC：LUT **7,929→7,919（−10）**，FF **7,544→5,558（−1,986）**，setup slack **+1.040→+0.904 ns**。集成 `npu_matrix_vector_engine` 同源 OOC A/B：LUT **66,445→66,404（−41）**，FF **50,164→48,177（−1,987）**；setup slack **+0.909→+0.893 ns**，hold slack 两边均为 **−0.011 ns**。因此收益以删除约 2K 个 FF 为主，同时有小幅 LUT 减少；没有改变 PE 数、吞吐或执行延迟。该优化适用于通用 MQR4 描述符，不依赖 Qwen 或特定模型。

集成报告与候选源码保存在 `.work/mqr4_desc_reg_20261007/`，远端完整 OOC 报告目录为 `ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mqr4_desc_reg_20261007/mv_{baseline,candidate}/`。

同轮探索的状态机 `FSM_ENCODING="sequential"` 对当前自动综合结果没有面积变化；把 Q31 乘法改成有符号高 limb 与无符号低 limb后，MQR4 controller OOC 增加 **87 LUT**（7,929→8,016），故两项均不进入生产 RTL。


### 7.147 INT16 PE 乘积结果显式收窄至 32 bit（Matrix/Vector OOC 微幅正向，2026-10-07）

16×16 有符号乘积的精确结果范围可由 32-bit signed 表示。PE 原先把分解后的乘积和保留为 34 bit，再将其符号扩展到 64 bit；候选通过显式 32-bit sized cast 保留模 2³² 结果，并以 bit31 符号扩展。这样去掉了不参与输出的高位逻辑，INT8、W4A8、W6A8 分支、累加器、接口和流水节拍不变。显式 cast 同时消除了候选表达式的 Verilator `WIDTHTRUNC` 警告。

`make -C rtl/engines outer-pe-packed` 与 `make -C rtl/engines matrix-direct-array` 均通过；后者覆盖 W4A8、INT8、INT16、累加、尾块和长 K。远端 Vivado 2024.2、XC7A200T、100 MHz、0.2 ns uncertainty 的同源 Matrix/Vector OOC A/B 中，LUT **66,445→66,437（−8）**、FF **50,164→50,164**，BRAM/DSP 不变；setup slack **+0.909 ns**、hold slack **−0.011 ns** 均与基线相同，DRC 成功。PE[0] 层级 LUT 为 **4,674→4,672**。收益很小，但功能、吞吐和时序保持，故作为 PE 的微小通用面积优化保留，不据此推断阵列面积已显著收敛。

A/B 综合报告位于 `.work/mv_pe_int16_width_20261007/{baseline,candidate}/`。

### 7.148 通用 INT8 PE 合并部分和并复用宽累加状态（Matrix/Vector OOC 正向，2026-10-07）

通用模式下，每个 PE 原先把 INT8 的两组 4×8 部分和分别保存在 32-bit 累加 lane，读取四个并行结果时再分别合并两 lane。候选在每拍先将两组有符号部分和精确合并为 19-bit 贡献，并复用 PE 的 64-bit 累加状态；输出直接读取该状态低 48 bit，再与 seed 相加。W4A8_ONLY 的 compact 累加布局保持原样，因此此项不改变其 W4A8 执行路径，也不减少 PE 数或每拍 MAC 数。

`outer-pe-packed` Verilator 回归通过，覆盖 400,000 个测试周期；`matrix-direct-array` Icarus 回归通过，覆盖 generic INT8、INT16、W4A8、累加、尾块、长 K 和背压；`matrix-direct-array-w4a8-profile` 分组吞吐回归通过，K=4,864 仍为 3,585 周期、PE active/available 均为 9,728/9,728。远端 XC7A200T、Vivado 2024.2、100 MHz、0.2 ns uncertainty 的同源 `npu_matrix_vector_engine` OOC 综合中，顶层 LUT **66,437→65,331（−1,106，−1.66%）**，FF **50,164→49,901（−263）**，BRAM 保持 **53 RAMB36 + 17 RAMB18**，DSP 保持 **79**。Setup slack **+0.909→+0.261 ns**，仍为正且无 setup failing endpoint；hold slack 两边均 **−0.011 ns**（16 个端点），DRC 为 0 error。该候选降低面积但消耗了约 0.65 ns setup 裕量，后续完整 SoC 时序仍需单独验证。

集成 OOC 报告位于 `.work/mv_pe_int8_fold_ooc_20261007/{baseline,candidate}/`，远端综合日志记录 0 errors、0 critical warnings。该变更适用于通用矩阵 INT8 累加，不针对特定模型；W4A8 compact 特例及其周期数保持不变。

### 7.149 W4A8 compact PE 累加状态由 40 bit 收窄至 33 bit（Matrix/Vector OOC 正向，2026-10-07）

W4A8-only PE 的 compact context RAM 原先以 40-bit signed 状态同时保存 INT32 seed 和逐拍合并后的 W4A8 部分和。合法 reduction 长度上限为 K=4,864；每个乘积的最大绝对值为 `8×128=1,024`，因此最坏点积绝对值不超过 `4,864×1,024=4,980,736`。与任意 signed INT32 seed 相加仍可由 33-bit signed 表示，因此把 context 状态及读出符号扩展收窄为 33 bit；接口、每拍 MAC 数、上下文数和运算节拍不变。RAM 的深度/宽度仍映射为 4 个 RAMB36，本次未减少 BRAM。

定向 Verilator 测试验证四个 context bank 中 INT32 最大/最小 seed 分别与正、负 W4A8 边界部分和组合，结果均匹配；`matrix-direct-array-w4a8-profile` 与完整 `matrix-direct-array` 回归通过，K=4,864 profile 保持 3,547 cycles，PE active/available 为 9,728/9,728。远端 XC7A200T、Vivado 2024.2、W4A8-only `npu_matrix_vector_engine` OOC 同源 A/B：LUT **39,469→39,147（−322，−0.82%）**，FF **30,556→30,546（−10）**，BRAM **17 RAMB36 + 1 RAMB18**、DSP **62** 均不变。120 MHz setup WNS **−0.658→−0.663 ns**，仅差 −5 ps；两边关键路径相同，均为 Matrix MQR4 grant 到 bypass-cache 数据寄存器，候选路径延迟 8.720 ns、逻辑 18 级，故本项没有解决既有时序违例，也没有显著改变其关键路径。DRC 报告均无错误；已有的 activation-sum RAM async-control 警告两边相同。

面积收益为集成层级确认的正向结果，故保留。报告位于远端 `.work/pe_w4a8_state33_20261007/{baseline,candidate}/`；本地边界测试和综合快照位于 `.work/pe_w4a8_state33_20261007/`。该收益幅度有限，后续面积工作仍需优先找可减少大规模重复算术/选择逻辑或存储外围逻辑的通用改动。

### 7.150 四 bank PE 写后读旁路合并为单份寄存器（W4A8-only 集成 OOC 拒绝，2026-10-07）

四个 accumulator context bank 同一拍最多只有一个 bank 写入，因此试验将每 bank 各自保存的最近写入数据、bank/slot 和 valid 合并成一份共享旁路寄存器。候选只在 `.work/pe_w4a8_global_lastwrite_20261007/`，没有改动生产 RTL。

候选 PE 的 INT32 seed 正负端点及 W4A8 正负部分和测试通过；W4A8 K=4,864 分组 profile 与通用 Direct Array 全回归通过，周期和 PE active/available 与基线相同（3,547 cycles、9,728/9,728）。但远端 XC7A200T、Vivado 2024.2、W4A8-only `npu_matrix_vector_engine` OOC 中，LUT **39,147→39,311（+164）**，FF **30,546→30,105（−441）**，BRAM/DSP 不变；120 MHz setup WNS **−0.663→−0.879 ns**。共享 bank/slot 判定与跨 bank 数据选择的 LUT 成本超过了寄存器节省，而且关键路径 slack 恶化，因此按 LUT 面积目标拒绝该候选。

### 7.151 MQR1 溢出检测复用算术右移结果（requant OOC 拒绝，2026-10-07）

MQR1 当前对每 lane 的 64-bit 乘积建立符号不匹配向量和 64-bit 前缀 OR，再按 `shift+34` 选择溢出标志。候选直接复用本级已有的算术右移商，检查其 `[63:35]` 是否等于 bit 34 的符号扩展；随机差分仿真连续 5,000 周期、32 lane 逐拍比较 valid 和输出，覆盖通用 affine 校正、Q31 low-7 及 shift 1–63，结果完全一致。

远端 Vivado 2024.2、XC7A200T、16-lane、`ACTIVATION_SUM_BITS=21`、Q31 low-7、8.333 ns OOC：LUT **6,484→6,949（+465，+7.2%）**，FF **7,911→7,911**，DSP 均为 **65**；WNS **+2.781→+2.808 ns**，WHS 均为 **+0.064 ns**，两版 setup/hold 均通过，DRC 均为 0 error。算术商高位比较引入的逻辑高于原前缀检测映射成本，故该候选拒绝，不修改生产 RTL。差分 bench、候选快照和 Vivado 报告位于 `.work/mqr1_overflow_quotient_compare_20261007/`。

### 7.152 Scalar fallback 构建开关的通用 Matrix/Vector 面积对照（2026-10-07）

使用当前生产 Matrix RTL，仅把既有 `SCALAR_ENABLE` 从 1 改为 0，其他参数保持默认，未修改生产配置。远端 Vivado 2024.2、XC7A200T、10 ns clock、0.2 ns uncertainty，同一 Tcl 的完整 Matrix/Vector OOC 中，LUT **63,059→58,572（−4,487，−7.12%）**，FF **47,678→43,760（−3,918）**，BRAM **61.5→57.5 tiles**，DSP **79→71**。Setup WNS 两边均为 **+0.899 ns**；hold slack **−0.011→+0.048 ns**，关闭 fallback 的候选 setup/hold 均为正。此处是新的同源参数对照，不能与不同试验脚本/快照的历史总数相减。

关闭 fallback 会让未被 Direct/MQR4 接收的 Matrix 任务返回 BAD_DESC，因此属于可选能力裁剪，不能称为完全等价的 RTL 优化。现有 SoC 配置已经选择关闭 Scalar；本轮没有修改 CPU/SoC 默认参数，也没有把这一收益重复计入已部署配置。保留通用 NPU 的 Scalar 开关，后续应按编译包实际使用的指令能力决定配置。该裁剪幅度仍远不足以独立达到 Matrix + Complex 70K LUT 的目标。

报告位于 `.work/matrix_no_scalar_path_20261007/{ooc,candidate_ooc}/`。其中 `ooc` 是 SCALAR_ENABLE=1 基线，`candidate_ooc` 是 SCALAR_ENABLE=0；该实验没有新增 RTL 功能回归，故只能报告面积/时序及明确的能力影响。

### 7.153 Mixed FMA 前导位检测采用平衡树（Complex 集成 OOC 正向，2026-10-07）

将 mixed FMA 中 24/11-bit LZC、54/28-bit 前导位查找的逐位优先扫描改为共享的 `leading32_tree` 常量切片二分检测。保留零输入结果、FP32/四路 FP16、定点转换的数值合同、寄存器边界和 valid/ready 流水；不减少计算 lane，也不引入模型特化。20,000 周期随机差分覆盖取消、subnormal、clear 和 backpressure，11,727 个有效响应与原实现逐拍完全一致；原 `tb_npu_mixed_fma_pipeline` 单元回归通过。

远端 Vivado 2024.2、XC7A200T、8.333 ns OOC：单 FMA、TAG_WIDTH=23、0.2 ns uncertainty 时，LUT **5,018→4,941（−77）**、FF **5,098→5,099**、DSP **5→5**，setup **+0.762→+0.762 ns**、hold **+0.048→+0.048 ns**。完整通用 Complex 使用相同 22 个文件快照、仅替换 FMA、0.235 ns uncertainty，LUT **60,748→60,441（−307）**，FF **39,922→39,920（−2）**，BRAM **12 tiles**、DSP **92** 不变。Setup WNS 两边 **+0.370 ns**；hold WHS 两边 **−0.025 ns**，142 个 failing endpoint、THS −1.577 ns 均不变。因此是功能/吞吐保持的面积收益，尚未解决原有 hold 违例，不能据此宣称完整 FPGA 时序通过。

报告与源码快照位于 `.work/complex_fma_tree_leading_20261007/`：`baseline/candidate` 为单 FMA，`complex_baseline/complex_candidate` 为完整 Complex，`snapshot_hashes.json` 固定其他文件版本。生产仅合入 FMA 检测逻辑；实验中的其他既有工作区修改不随本提交合入。

### 7.154 通用 MQR1 复用八路重量化流水（Matrix/Vector 集成 OOC 正向，2026-10-07）

将 Direct controller 的通用 16-lane MQR1 改为八路、每逻辑行两拍 issue，并复用原 W4A8 compact-row 的半行选择、响应关联和组间 partial 保存逻辑。`HALF_ROW_REQUANT=1` 为默认，可在 controller 诊断实例中选 0 保留十六路比较；`W4A8_ONLY` 仍只决定输入类型能力与零点算术裁剪，**通用八路仍支持非零 activation/weight/output zero-point**。所有原有 MQR1/2/3 功能保留，PE 数和 MAC 峰值不变，没有影响独立 MQR4 scale 流水。

远端 Verilator 同源通用 Direct 全回归 A/B 均通过，追加 N=1/7/8/9/15 的 affine requant、续算、MQR2/MQR3 尾列回归通过。通用 affine 任务周期 **40→41**，续算 **49→50**；分组 K=4,864 **3,547→3,585（+38，+1.07%）**，PE active/available 保持 **9,728/9,728**。原 W4A8-only 已为八路，同源 `+only_grouped_profile` A/B 的 K=256/896/1024/1280/4864 周期分别为 **201/671/765/953/3585**，全部保持不变。初次误用 W4A8-only 配置执行全通用 bench，在不支持的 INT8 micro-op 阶段失败；随后采用正式 profile 入口，仅执行其合法分组任务，两版均通过，此失败不能隐去或当成重量化缺陷。

完整通用 Matrix/Vector 的远端 Vivado 2024.2、XC7A200T、10 ns、0.2 ns uncertainty 同源 OOC：LUT **63,059→61,159（−1,900，−3.01%）**，FF **47,678→43,682（−3,996）**，DSP **79→47（−32）**，BRAM **53 RAMB36 + 17 RAMB18** 不变、LUTRAM 均为 0。Setup WNS **+0.899→+0.988 ns**，hold WHS 两边 **−0.011 ns**、16 failing endpoint、THS −0.171 ns 不变，DRC 0 errors。因此正向面积已确认，完整 FPGA 时序仍未完成。Generic 路径以约 1% 分组周期增加换取资源减少，已使用 RTL 实测明确列出，不能将它称为零性能代价。

报告、A/B 代码和测试位于 `.work/mqr1_generic_eight_lanes_20261007/`。CModel 的功能计算合同未变化；其原 Direct 周期估算并未逐项模拟 MQR1 issue/drain，不能拿该估算替代本轮 RTL 周期或宣称完整 token/s 达标。后续完整 SoC 模型性能比较应使用相同 DDR 特性与量化包。

### 7.155 Mixed FMA 操作数缓冲固定 word 读写重构（集成面积判负，2026-10-07）

候选将四 slot×六 word 的操作数缓冲动态二维索引改为固定 word 更新、slot 比较使能与共享 compute-word 选择，保留 L1/FMA 同拍写入优先级、四个在途块、FP32/FP16/定点转换能力及流水节拍。远端完整 `tb_npu_complex_engine` 通过，包括 SIMD8 FP16 ADD/FMA、FP32 和固定输入输出转换。

远端 XC7A200T、8.333 ns、0.235 ns uncertainty 的前端独立 OOC 为 LUT **6,209→5,811（−398）**、FF **3,189→3,187**，setup **+1.591→+1.845 ns**，hold 两边 **−0.009 ns**。但完整通用 Complex 集成、与上轮源快照逐项核对一致且已包含树形 FMA 检测时，LUT **60,441→60,610（+169）**、FF **39,920→39,922**，BRAM **12 tiles**、DSP **92** 不变，setup **+0.370 ns**、hold **−0.025 ns** 两边相同。前端本身在集成层级从 4,815 降到 4,198 LUT，但其他层级的映射/共享变化抵消了收益；不能把子模块减少值直接累加为全引擎节省。

按最终引擎面积目标拒绝组合候选，生产 mixed-FMA stream 保持不变。代码、源 SHA-256 清单、功能日志及两层级报告位于 `.work/complex_operand_slots_20261007/`；`baseline_provenance.json` 说明复用上轮完整 Complex 报告的逐源一致性（FMA 实验文件等于当前生产版本）。该实验再次证明易于综合的写法必须经过真实集成综合决定是否合入。


### 7.156 Mixed FMA 缓冲读/写拆分独立复核（完整 Complex 均判负，2026-10-07）

将 7.155 的组合候选拆为两条独立实验：仅共享 compute-word 读选择，或仅固定 word 写使能；二者都保留原 FMA、四在途 slot、流水边界和通用能力。远端完整 `tb_npu_complex_engine` 两版均通过。与逐源校验一致的 60,441 LUT 基线相比，完整通用 Complex 的只改读选择版为 **61,389 LUT（+948）**、39,936 FF、setup **+0.365 ns**；只改写使能版为 **60,694 LUT（+253）**、39,928 FF、setup **+0.370 ns**。BRAM/DSP 仍为 12 tiles/92，hold 均为 **−0.025 ns**，原 142 个 failing endpoints 未解决。

两条独立候选均未取得集成面积收益，因此不合入生产 RTL，也不把子层级减少视为完整引擎正向优化。代码、功能日志和报告在 `.work/complex_operand_slots_20261007/complex_readonly` 与 `complex_writeonly`；基线及 provenance 与 7.155 相同。


### 7.157 FMA 结果 FIFO 改用 head/tail 两项结构（面积/hold 判负，2026-10-07）

仅将完整 Complex 中四个结果 FIFO 的 `CIRCULAR_DEPTH2` 从 1 改为 0，保持 DEPTH=2、WIDTH=87、CUT_READY=1、注册握手边界及通用功能，比较相同标准 FIFO 的 stationary-slot 与 head/tail 实现。完整引擎功能回归通过。远端同源 XC7A200T、8.333 ns、0.235 ns uncertainty OOC：LUT **60,441→60,509（+68）**，FF **39,920→39,919**，BRAM/DSP 不变；setup 两版均 **+0.370 ns**，hold **−0.025→−0.064 ns**，failing endpoint **142→227**，THS **−1.577→−3.934 ns**。面积与 hold 均退化，拒绝候选，生产注册边界和 circular FIFO 不变。报告与代码在 `.work/complex_result_fifo_20261007/`。


### 7.158 Complex FP32→整数共享对齐右移网络（集成面积/时序判负，2026-10-07）

候选将通用 controller 的 F2I_ALIGN 商右移、余数掩码和半值阈值生成合并为一个 57-bit 右移网络，余数转成公共分数域；保持原状态周期、有效输出、限幅及四种舍入判断。远端差分覆盖指数 −140..140、零/边界 significand、异常与限幅输入和正负四种舍入，共 **292,240** 项通过；完整 Complex engine 回归通过。这里保持现有舍入合同，未借面积实验改变数值语义。

但完整通用 Complex 的同源 XC7A200T、8.333 ns、0.235 ns uncertainty OOC：LUT **60,441→60,827（+386）**、FF **39,920→39,911（−9）**，BRAM 12 tiles、DSP 92、LUTRAM 466 不变；setup **+0.370→+0.067 ns**，hold **−0.025→−0.052 ns**，failing hold endpoints **142→205**、THS **−1.577→−3.964 ns**。共享控制/移位写法没有取得集成收益且时序退化，因此候选拒绝，生产 RTL 不变。实验源码、差分与完整功能日志、完整引擎报告位于 `.work/complex_f2i_shared_shift_20261007/`，其余源使用 7.155 的冻结快照。该结果不等于所有共享移位架构都不可用，只说明本次同状态替换不成立。


### 7.159 MQR4 单 scale lane 的摘要归约去冗余（面积与周期正向，2026-10-07）

当前 SCALE_LANES 为 1，TILE_MAX 仍保留两级多路归约和三个 64-bit 中间寄存器，并引用不存在的 aligned_magnitude_q[1]。本轮删除两级归约、pair/batch 寄存器和越界引用，保留 SHIFT_PREP→PREP→COMMIT 的移位、溢出检查与注册边界。每列减少两拍，不改变 W4 code/zero-point、group scale、一次最终 RNE、动态 output scale、PE 数或有效输出。

远端冻结源码、Vivado 2024.2、XC7A200T 的完整通用 Matrix/Vector OOC：LUT **61,159→61,015（−144）**，FF **43,682→43,539（−143）**，DSP 47、BRAM 53 RAMB36+17 RAMB18、LUTRAM 0 均不变；100 MHz/0.2 ns uncertainty 下 setup **+0.988 ns**、hold **−0.011 ns**、16 failing endpoint、THS −0.171 ns 两边相同。MQR4 controller 子树 LUT 8,804→8,666；父子不可相加为额外收益。对同一综合 DCP 改为 8.333 ns/0.235 ns uncertainty 复核，120 MHz setup 两版均 **−0.714 ns**，hold **−0.046 ns**；TNS −41.336→−26.309 ns、failing setup endpoints 125→95。这是未布局 OOC 的约束复核，不是全 FPGA 120 MHz 时序通过。

实际 Matrix engine 回归覆盖 v2 legacy-wide、v3 compact-wide、v4 双行、尾列、dense shift 与 reduce/final，全部输出/状态检查通过。K=256/N=16 的 v3 ACCUM **665→633 cycles（−4.81%）**，v4 双行 **1326→1262（−4.83%）**；1 列 ACCUM 307→305，REDUCE/FINAL 不变。Profile 的连续供给与非法头部排空检查通过。256-cycle Direct mock A/B 保持组间隔 259/260/260、scale overlap=32、context overlap=48；全任务 1333→1301，Direct error、context error 后在途 child 排空与独立 batch-row state 检查通过。

**64-cycle Direct mock 两版都失败**（context_overlap=0），暴露单 lane scale/context 供给不能匹配理想 PE 节拍；不把此失败隐藏或将较慢 mock 冒充峰值吞吐。生产数值变更不依赖 mock 延迟，完整 Matrix 回归验证了真实输出；尚未完成全 SoC/完整对话性能验收。实验源码、35 文件 SHA-256 快照、日志和 OOC/120 MHz 报告位于 `.work/mqr4_single_lane_summary_20261007/`。


### 7.160 MQR4 列流水的面积与时序选型（2026-10-07）

以下均为冻结同源完整通用 Matrix/Vector（SCALAR_ENABLE=1）、Vivado 2024.2、XC7A200T、未布局 OOC。100 MHz 约束为 10 ns/0.2 ns uncertainty，120 MHz 为同一 DCP 的 8.333 ns/0.235 ns 约束复核；不能视为全 FPGA 时序通过。

| 结构 | LUT | FF | DSP | BRAM36/18 | LUTRAM | 100 MHz setup WNS |
|---|---:|---:|---:|---:|---:|---:|
| 7.159 生产基线 | 61,015 | 43,539 | 47 | 53/17 | 0 | +0.988 ns |
| 原始列 issue/retire | 61,275 | 43,839 | 47 | 53/17 | 0 | −0.212 ns |
| profile 提前释放 + RED 对齐注册（选中） | 61,457 | 43,841 | 47 | 53/17 | 0 | +0.978 ns |
| parent 暂存宽和、18-bit metadata | 61,336 | 43,655 | 47 | 53/17 | 0 | +0.377 ns |
| 选中流水 + bounded sum/zero | 61,431 | 43,774 | 45 | 53/16 | 15 | +0.890 ns |
| 原串行 controller + bounded sum/zero | 60,948 | 43,462 | 45 | 53/16 | 15 | +0.988 ns |

选中流水是面积 **+442 LUT（+0.72%）** 的吞吐折中，不写成面积下降。其 120 MHz setup −0.724 ns、TNS −37.002 ns/115 endpoints；hold −0.046 ns/32 endpoints，与基线相同 hold，仍需修复 setup。原始流水的 state→shared shift→overflow 路径超时，拒绝；parent 暂存虽比选中方案省 121 LUT/186 FF，却使 100 MHz setup 余量减少 0.601 ns，拒绝。bounded 组合仅省 26 LUT，120 MHz setup −0.812 ns/TNS −72.377 ns/255 endpoints、hold −0.046 ns/62 endpoints，不为该微小面积收益牺牲时序，未采用。其 15 LUTRAM 仅为 64×15 activation sum 小表，不是大 LUTRAM；原 32-bit 端口保留但高位被裁剪，一颗 RAMB18 与两个 DSP 被优化掉。

bounded 独立候选的依据是 MQR4 固定 128 个 signed INT8，sum(A)∈[−16384,16256]，一个 8-byte beat 的 sum∈[−1024,1016]，合法 zero∈[−8,7]。15-bit sum/11-bit beat/4-bit zero 足够，4×15 修正产品为 19 bit，33-bit corrected partial 仍保留。该候选单独面积 −67 LUT/−77 FF，不改变长 K 周期；只作为独立可继续评估项，生产未切换。第一版 helper 中 unsigned concat 导致负数错误，经独立数值 TB 检出，修正显式 signed extension 后重跑才得到表中报告，错误版报告不用作收益证据。

选中版本 MQR4 controller 子树 9,098 LUT，其中 controller 自身 6,118、scale mul 650、accum pipeline 2,007（含 metadata FIFO 598）、final RNE 170、activation-sum RAM 周边 153；hierarchical 数字不可重复相加到全核。实际 Matrix/Vector 61,457 与通用 Complex 60,441 合计 **121,898 LUT**，仍远超 70,000 目标。Direct 子树 42,328 LUT 内，datapath 28,842、controller 13,472；PE array 22,226 的大量逻辑位于 context RAM 周边，而不是基本 4×8 multiplier。继续面积压缩应优先检查这些周边控制/读写选择与 Complex，不能仅凭裸乘法器数削减算力。

功能/周期证据单独记入《NPU功能优化日志》和《NPU计算与访存平衡及分块重叠设计》第 10 节。实验目录：`.work/mqr4_scale_issue_pipeline_20261007/`、`.work/mqr4_scale_context_pipeline_20261007/`、`.work/mqr4_scale_psum_reuse_20261007/`、`.work/mqr4_bounded_correction_20261007/`。


### 7.161 PE context 旁路缓存写法的同源判负（2026-10-07）

目标是缩减 64-context PE 的四 bank 输出旁路外围，保留四物理 PE、全部通用 datatype、112-bit context word、同步 BRAM、MAC issue 与输出时序。冻结生产 `048096e` 的 Matrix/Vector 其余源码，Vivado 2024.2、XC7A200T、完整通用 OOC、8.333 ns/0.235 ns uncertainty；以下时序均是未布局 120 MHz 报告。

| 候选 | LUT | FF | DSP | BRAM36/18 | LUTRAM | Setup WNS / TNS / failing endpoints |
|---|---:|---:|---:|---:|---:|---|
| 生产基线 | 61,457 | 43,841 | 47 | 53/17 | 0 | −0.724 / −37.002 ns / 115 |
| 每 bank 的旁路 valid 改为单拍 | 61,689 | 43,842 | 47 | 53/17 | 0 | −0.724 / −37.002 ns / 115 |
| 共享 product/seed payload、注册碰撞标记 | 61,557 | 42,771 | 47 | 53/17 | 0 | −0.724 / −29.406 ns / 101 |
| RAM/seed/product 的互斥 mask 提前注册 | 61,578 | 42,771 | 47 | 53/17 | 0 | −0.724 / −29.406 ns / 101 |

三个候选分别增加 232、100、121 LUT，因此全部不切换生产；共享 payload 的 −1,070 FF 和 TNS 改善不能替代面积下降，更不能宣称 120 MHz 通过。hold 均为 −0.046 ns/32 endpoints。保留原 RAM 模板，没有用 LUTRAM 取代 context BRAM，也没有降低 PE 数或输出精度。

通用 context payload 只有四 PE×64×112 bit = 3,584 B，却因四 bank 的双读路径配置占用 48 RAMB36+16 RAMB18，等效 56 个 BRAM36 tile；外围选择逻辑和读取组织才是下一阶段重点，不能仅删除旁路寄存器。真实面积与 BRAM 数必须在完整模块上复核，不把 hierarchy 下吸收的上游逻辑当作 RAM 位单元面积。基线与候选均通过 12,000-cycle 随机 context 对照，以及完整阵列、Direct 默认/握手空窗、Matrix MQR4 回归；功能证据另记功能日志。冻结源哈希、候选及报告位于远端/本机实验目录 `.work/pe_context_mapping_20261007/`。生产 PE RTL 保持不变。


### 7.162 Direct 结果缓存固定槽写入与饱和标志编码（通用面积正向，2026-10-07）

保留四物理 PE、所有通用 datatype、48/64-bit PE 累加精度和输出节拍。将 Direct 256-slot 结果缓存的十六路变量索引写入改为每槽固定 source lane、按 topology/group 解码写使能，消除冗余全缓存写选择。普通消费者只使用 INT32 饱和值，MQR4 使用未饱和的低 INT32 字，因此将缓存的 48-bit 原值编码为低 32 bit 加正/负溢出标志，共 34 bit；W4A8-only 的原 33-bit 格式不变。不是将 PE accumulator 降为 INT32，也没有改变 MQR4 的宽域组累加。

本轮完整通用 Matrix/Vector OOC 在 **synth_design 前读取 8.333 ns/0.235 ns 的时钟 XDC**，Vivado 2024.2、XC7A200T、其余 35 文件冻结。早期日志在综合后才加时钟，不能混用其 61,457 LUT 基线。此次同流程结果：

| 同源结构 | LUT | FF | DSP | RAMB36/18 | LUTRAM | 120 MHz setup WNS |
|---|---:|---:|---:|---:|---:|---:|
| 原结果缓存 | 61,652 | 43,828 | 47 | 53/17 | 0 | −0.890 ns |
| 固定写入 + 拆分读选择 | 59,610 | 43,901 | 47 | 53/17 | 0 | −1.305 ns |
| 固定写入 + 34-bit 编码（选中） | **54,063** | **40,213** | 47 | 53/17 | 0 | −1.040 ns |

选中版本减少 **7,589 LUT（12.31%）**、**3,615 FF**，没有新增 DSP/BRAM 或 LUTRAM。同一 DCP 改为 10 ns/0.2 ns 复核，setup **+0.812→+0.662 ns**；hold 两版均 **−0.011 ns/16 endpoints**。120 MHz TNS **−30.890→−34.844 ns**、failing endpoints **111→112**，hold 均 **−0.046 ns/32 endpoints**。这次面积收益有 0.150 ns setup 余量代价，**120 MHz 和 hold 尚未达标**；不将面积下降写成 FPGA 时序通过。最长路径仍来自 MQR4 parent state→shared shift→accum overflow，下一阶段继续修复。

生产 RTL 已用远端默认、panel_gaps、saturate_int16 的独立 Direct 数值检查及完整 Matrix v2/v3/v4/tail/dense 回归复核。A/B 旧 15 项 Direct、18 项 MQR4 phase 和新增 19 项 Direct 边界记录完全同周期；正/负 seeded overflow 既检查普通饱和输出，也检查 raw low-word 不受饱和污染。测试证据另记功能日志。快照、源哈希、同源报告与周期 JSON 位于 `.work/direct_result_decode_20261007/`。

通用 Matrix/Vector 54,063 与上一轮通用 Complex 60,441 合计 **114,504 LUT**，仍高于 70,000 预算；两个模块不是本轮全 SoC 同时综合的资源总数。未削减 PE、未修改 CPU/SoC 配置、未以 Qwen 特化替代通用实现。


### 7.163 MQR4 FINAL 整块预取与固定 shift 槽写入（面积/吞吐正向，2026-10-08）

FINAL 原来逐列重复读取 packed shift，并在每个缩放结果后重启宽域读请求。改为一次读取不超过 16 列的完整 tile：compact 取 16 个 64-bit beat，legacy 取 32 beat 并检查高字符号扩展；8-byte 对齐的 shift 一次最多两 beat，固定写入已有 16 个槽。仍共享原 multiplier/RNE 和缓存，没有增加输出 lane 或削减 PE。

同源完整通用 Matrix/Vector、综合前约束 8.333 ns/0.235 ns、Vivado 2024.2、XC7A200T：LUT **54,063→53,971（−92）**，FF **40,213→39,713（−500）**，DSP 47、RAMB36/18 53/17、LUTRAM 0 不变。120 MHz setup WNS **−1.040→−0.669 ns**、TNS **−34.844→−28.338 ns**、失败端点 **112→108**；hold 均 −0.046 ns/32 endpoints。相同 DCP 按 100 MHz/0.2 ns 复核，setup **+0.662→+1.033 ns**，hold 仍 −0.011 ns/16 endpoints。**120 MHz 和 hold 尚未通过**，不是布局布线验收。

额外注册 ACCUM arithmetic ownership 的组合候选为 54,086 LUT、40,231 FF、120 MHz setup −0.477 ns/TNS −19.044 ns/95 endpoints。相对整块预取多 115 LUT/518 FF，暂保留为时序实验，未替换本项生产版本。原源快照、candidate SHA-256、utilization/timing 报告位于 `.work/mqr4_final_prefetch_20261007/`。面积比较仅使用冻结且同源的快照；远端生产目录曾含旧 16-lane requant controller 的 57,366 LUT 报告不是当前代码基线，已识别并完成源码校正后的重新综合：生产报告同为 53,971 LUT/39,713 FF/47 DSP，120 MHz WNS −0.669 ns，31 个输入 RTL SHA-256 与本机匹配。

功能/周期回归证据另记功能日志；不将 FINAL 的阶段收益宣称为整个模型 token 收益。通用 Matrix/Vector 53,971 加前次 Complex 60,441 为 114,412 LUT，仍未满足计算单元总预算，也不等于同次全 SoC 资源报告。


### 7.164 通用 PE 初值合入 64-bit context，消除重复读端加法（2026-10-08）

通用 64-context、pipelined PE 的 INT8/W4A8/W6A8 contribution 已折叠为带符号整数，实际使用完整 64-bit 加法；INT16 同样如此。旧结构仍将 48-bit seed 与 64-bit sum 分开存储，并在四个读取端各执行一次 48-bit 加法。新结构在 LOAD/SHIFT 时将完整 signed 48-bit seed 符号扩展到 64 bit，随后累加，读取低 48 bit。由模加法结合律，该变换保持全部公开输出，包括 seed 超过 INT32 的值和低 48-bit 回绕；不缩减累加器、PE 或吞吐。W4A8-only 33-bit 模式和其它 context 数配置不变。

同源通用 Matrix/Vector OOC，Vivado 2024.2、XC7A200T、综合前 8.333 ns/0.235 ns 约束：

| 指标 | 生产基线 | seed 合入状态 |
|---|---:|---:|
| LUT | 53,971 | **52,087（−1,884，−3.49%）** |
| FF | 39,713 | **38,995（−718）** |
| DSP | 47 | 47 |
| RAMB36 / RAMB18 | 53 / 17 | **37 / 1** |
| BRAM tile | 61.5 | **37.5（−24）** |
| LUTRAM | 0 | 0 |
| 120 MHz setup WNS / TNS / failing endpoints | −0.669 / −28.338 / 108 | −0.669 / −28.162 / 108 |
| 120 MHz hold WHS / failing endpoints | −0.046 / 32 | −0.046 / 32 |
| 100 MHz setup WNS | +1.033 | +1.033 |
| 100 MHz hold WHS / failing endpoints | −0.011 / 16 | −0.011 / 16 |

每个 BRAM context word 从 112 降到 64 bit；四 PE×四 bank 的状态载荷从 3,584 降到 2,048 B，标准 context RAM 端口、深度及读延迟保持。减少的 FPGA tile 主要来自浅 RAM 的宽度映射，并不表示 L1 缩容。没有引入 LUTRAM、额外 DSP、CPU/SoC 配置变化或模型特化。

远端逐拍旧/新对照 12,000 拍和独立全 48-bit seed/overflow/W4A8/W8A8/W6A8/W16A16/SHIFT oracle 384 项通过；Direct 默认、panel_gaps、INT16 饱和、阵列及完整 MQR4 回归通过，长 K256/896/4864 周期均不变。功能和供给实验另记功能日志。快照、脚本、源 SHA-256、报告和原始日志位于 `.work/pe_seed_fold_20261008/`。

新 Matrix/Vector 加旧通用 Complex 60,441 为 **112,528 LUT**，仍高于计算单元预算；Complex 旧报告是在综合后加 clock 的口径，不能据此宣称当前同源全 SoC 或 120 MHz FPGA 已通过。Complex 正在以综合前约束重新建立通用基线，不将 profile 裁剪作为通用面积收益。


### 7.165 Complex 通用 OOC 改为综合前约束，并记录真实源文件（2026-10-08）

此前脚本在 `synth_design` 后才建立 clock；其 60,441 LUT 报告不能与 Matrix 的综合前 120 MHz 口径直接比较。`run_complex_ooc_xc7a200t.tcl` 现在提前读入 8.333 ns/0.235 ns XDC，并保存 21 个输入源 SHA-256 和 profile/threads 配置。未修改 CPU/SoC RTL，也未选择模型特化 profile。

当前工作区 Complex 的完整通用快照，Vivado 2024.2、XC7A200T、generic profile、threads=2：**60,975 LUT（logic 60,509，distributed RAM 466）、39,900 FF、120 MHz setup +0.176 ns、hold −0.052 ns/205 endpoints/THS −3.964 ns**。报告保留当前工作区既有 controller/quant-stream 改动，源文件由 manifest 固定；本项不将这些未由本轮提交的 RTL 归入优化收益。与旧综合后约束报告的差值属于基线/约束差异，**不是面积优化结果**；setup 为正亦不代表 hold 或完整 FPGA 实现通过。

面积优先级仍为 slow controller、mixed-FMA stream 前端和共享 FMA 周边/量化供给，不能只缩减几个 4×8 乘法单元期待解决整个预算。新报告/快照在 `.work/complex_constrained_baseline_20261008/`；后续候选必须与这一明确口径做同源对照。Matrix 52,087 + 本项 Complex 60,975 = 113,062 LUT，仅用于预算，非同一次全 SoC 综合总数。


### 7.166 私有结果直通的面积/时序对照与最终折中（2026-10-08）

MQR4 父模块已通过注册结果总线接收部分和，Direct child 仍向 L1 scratch 重复写回。本轮增加内部 result-only 任务属性，并试验缩放控制权/列选择组织；外部 ISA、量化合同、四 PE 与 CPU/SoC 配置保持。周期与功能记录在功能日志及《NPU计算与访存平衡及分块重叠设计》，本节仅记录综合取舍。

同一 31 个源、Scalar=1/Vector=1/W4A8-only=0、Vivado2024.2/XC7A200T、综合前 120 MHz 约束：

| 实现 | LUT | FF | 120 MHz setup WNS / TNS | 100 MHz setup WNS | 决定 |
|---|---:|---:|---:|---:|---|
| 本轮初始 | 53,971 | 39,713 | −0.669 / −28.338 | +1.033 | 对照 |
| 已合入 seed-fold | 52,087 | 38,995 | −0.669 / −28.162 | +1.033 | 面积收益保留 |
| 仅跳过私有 scratch 写回 | 52,436 | 39,575 | −1.264 / −27.372 | +0.438 | 时序判负，不合入 |
| 加独立注册算术控制权 | 52,922 | 39,587 | −0.807 / −58.660 | +0.895 | 面积/时序不合入 |
| 再分离 ACCUM 与 FINAL/summary 列索引 | **53,112** | **39,529** | **−0.384 / −12.737** | **+1.318** | 吞吐/时序折中合入 |

最终版本较 seed-fold 回增 **1,025 LUT / 534 FF**，不能归为该子步的纯面积压缩；相对本轮初始仍少 **859 LUT / 184 FF**。DSP 47、37 RAMB36+1 RAMB18、37.5 BRAM tile、LUTRAM=0 保持，初始的 61.5 BRAM tile 收益未退回。120 MHz setup failing endpoints 143、hold −0.046 ns/32 endpoints/THS −1.002 ns；100 MHz hold −0.011 ns/16 endpoints/THS −0.171 ns，**120 MHz 与 hold 尚未通过**。

最终列索引候选输出严格一致、核心长 K 周期减少 11.61%；因此采用小幅面积回增换吞吐与 setup 改善，不以关闭通用算子伪造面积收益。通用 Complex 同口径基线 60,975，规划和为 **114,087 LUT**，仍未满足计算单元面积预算，亦非全 SoC 同次综合面积。报告/快照/哈希/判负分支在 `.work/mqr4_private_result_20261008/`；31 个生产 RTL 与最终 OOC 源哈希逐项一致。


### 7.167  通用 Complex：Online PV 四逻辑端口复用两物理 FMA（2026-10-08）

远端同源 generic OOC，xc7a200tfbg484-3、综合前 8.333 ns clock/0.235 ns uncertainty、Vivado 2024.2/threads=2。删除 Online PV 独立 FP32 FMA2/3 及其响应 FIFO，97行通用 pair-share 模块把四个原子逻辑请求按两 pair 映射到现有 mixed FMA0/1，保持 opcode/FP32/FP16/量化/归约布局。普通两 FP32/八 FP16 lane 不变；Online vector峰值四→二 FP32/cycle，明确保留该局部性能代价。未采用模型裁剪。

| 指标 | 通用基线 | 修正握手共享候选 |
| --- | ---: | ---: |
| Slice LUT | 60,975 | **58,702（−2,273，−3.73%）** |
| FF | 39,900 | 36,858 |
| DSP | 92 | 84 |
| BRAM tile / LUTRAM | 12 / 466 | 12 / 466 |
| 120 MHz setup WNS / TNS | +0.176 / 0 ns | +0.063 / 0 ns |
| hold WHS / violating endpoints | −0.052 / 205 | −0.052 / 205 |

setup为正，hold仍失败，不宣称完整120MHz时序或全SoC验收。随机独立两物理ready/响应延迟、四路消费停顿、飞行clear和稳态连续发射通过；96 quad稳态192 pair为194 cycles（含启动），匹配两FMA/cycle下界。完整 engine A/B、全64-lane非均匀INT16 INIT/UPDATE/FINAL通过。握手修复前跳列的负例保留，不以初次均匀TB替代验收。

INT16单任务 INIT 827→861、UPDATE 2,743→2,777、FINAL 1,946→1,946；该面积里程碑自身不是吞吐提升。后续复用banked buffer的状态缩放流水是另一个候选，尚待综合。Matrix 53,112 与本Complex OOC预算和为111,814，仍超过现行80,000；OOC求和不是全SoC报告。日志 `.work/complex_pair_share_20261008/validated_ooc/`、`baseline.handshake.run.log`、`candidate.handshake.run.log`、`pair_steady.random.log` / `steady.log`，22源hash与生产全部一致：`validated_production_match.json`。


### 7.168  Complex 状态缩放复用向量通路、删除过期 scalar 控制（2026-10-08）

在7.167共享算术基础上，Online PV UPDATE的64个旧numerator乘old-scale及FINAL的64个reciprocal multiply，改为已有四bank PV→vector MUL→lane-num bank→既有输出流；移除不再可达的scalar缩放context/寄存器，不添加乘法器或大LUTRAM。相同generic22源、综合前120MHz约束，远端OOC从58,702进一步降到 **58,547 LUT（再减155）**，36,824 FF、84 DSP、12 BRAM tile；LUTRAM466不变。120MHz setup +0.063 ns/TNS0，hold−0.052 ns/205 endpoints仍未解决。相对通用原基线60,975净减2,428 LUT（3.98%），不能把OOC当全SoC资源。

完整engine、全64-lane正负/零、INT16 INIT/UPDATE/FINAL、FP32最大值由0增至ln2的解析oracle通过；后者旧state权重约1/2而非恒1。UPDATE 2,743→1,484、FINAL1,946→655cycles，是单任务/单请求L1微基准，不是完整DDR/token/s结果。源hash22/22吻合 `pipeline_production_match.json`；日志 `pipeline_ooc/`、`candidate.pipeline_final.run.log`。

复核既有叶模块时另发现4字节对齐state的numerator缓存错误命中；顶层指令限定64字节对齐，以上顶层数值/面积不受影响。叶模块物理beat-key修复另行回归和综合，不能用本报告代替其源身份。当前Matrix53,112+本Complex58,547预算和111,659，仍超过80,000，不宣称部署门槛已达成。


### 7.169  Online PV 缓存物理 beat 修复后的最终通用 OOC（2026-10-08）

既有叶模块允许4字节对齐state，原numerator缓存按逻辑lane-pair命中会跨越两个物理64-bit beat。改为`read_addr[19:3]`缓存key、`read_addr[2]`选择半字；顶层ISA原64字节对齐合同不变。数值修复详见功能日志，不将此子步36 LUT回增写成纯面积收益。

最终22源generic OOC：**58,583 LUT、36,824 FF、84 DSP、12 BRAM tile、466 LUTRAM**；120MHz setup WNS **+0.062 ns/TNS0**，hold **−0.052 ns/205 endpoints/THS−3.879 ns**。相对初始通用60,975 LUT净减 **2,392（3.92%）**。setup为正仍不代表hold或全FPGA通过。Matrix53,112+Complex58,583预算和 **111,695 LUT**，距80,000仍差31,695；非全SoC综合。

四FMA/双FMA同输入128-score、64非均匀lane回归全部通过。共享流水完整INIT→UPDATE→FINAL从162,614增到168,734周期（+3.76%），明确记录长切片性能代价；不能用单score状态缩放加速宣称完整模型更快。最终报告与22/22生产hash核对在`.work/complex_pair_share_20261008/cache_reports/`、`cache_production_match.json`，协议/叶模块/完整engine及128-score日志同目录保留。


### 7.170  Complex 四byte bank查表及Online地址指针：通用面积/时序双收益（2026-10-08）

前述generic Complex58,583 LUT的slow controller仍占17,089 LUT/5,128 FF。256-byte INT8表用一个byte写加四个动态索引word预加载写、九个组合读描述，综合后没有成为RAM；四写端口描述使小表变成寄存器及大选择网络。本轮提取34行通用`npu_byte_lookup_table`：四bank×64行×8bit，各bank一个同步写口，保持八向量读+一个标量读；每拍byte更新或32-bit预加载，不改变ISA、opcode、数值或查表延迟。不用模型裁剪。浅表读副本为432 LUTRAM，逻辑容量仍只有256 B；这不是把L1或大数据FIFO迁入LUTRAM。

同源Vivado2024.2/xc7a200tfbg484-3/threads2、综合前120MHz clock8.333ns/uncertainty0.235ns：

| 实现 | LUT | FF | DSP / BRAM tile | LUTRAM | setup WNS / TNS | hold WHS / endpoints |
| --- | ---: | ---: | --- | ---: | --- | --- |
| 生产缓存修复基线 | 58,583 | 36,824 | 84 / 12 | 466 | +0.062 / 0ns | −0.052 / 205 |
| 仅四bank查表 | 50,279 | 34,771 | 84 / 12 | 898 | **−0.366 / −4.156ns** | −0.052 / 205 |
| 加numerator递增寄存地址 | **50,193** | **34,785** | 84 / 12 | 898 | **+0.455 / 0ns** | −0.052 / 205 |

仅bank版省8,304 LUT却让既有Online PV `dst_base→两次地址相加→num cache-hit→请求FIFO`成为负setup路径，未直接合入。新增20-bit numerator读地址寄存器：task初始化state+16，每个成功退休元素递增4 B，去掉cache命中判断前的base/offset相加；没有增加状态或访问周期。最终较基线净减 **8,390 LUT（14.32%）/2,039 FF**，较仅bank版再减86 LUT；setup改善0.393ns。最终slow controller8,838 LUT/3,076 FF，其中table767 LUT（335 logic+432 RAM）、0 FF；Online叶2,142 LUT。父子包含关系不得叠加。hold THS仍−3.964ns，未通过全部时序，更非完整FPGA部署通过。

四bank单元74,304次独立oracle比较、1/9端口严格lint、完整engine/全部256INT8码、静态表预加载/生成缓存/最大值变化UPDATE、128-score全64-lane全部通过；37条任务周期/结果记录与基线完全相同。额外叶模块4-byte对齐、尾片及周期性反压通过，确认1,745受阻请求周期的地址/载荷保持。证据`.work/complex_lut_banks_20261008/`，第一版`reports/`保留判负时序，最终`pointer_reports/`、`production_match.json`证明23/23生产RTL与OOC源一致。两个controller默认开启配置接口已由engine引用，本轮补齐其提交；generic A/B均开启，没有把关闭Norm/LayerNorm作为面积收益。

Matrix53,112+Complex50,193的OOC预算和为 **103,305 LUT**。当前续跑目标为70,000，仍差33,305；此前80,000口径历史原样保留。相对通用最初Complex60,975净减10,782，但OOC求和不能代替同次SoC报告，未宣称DDR90%、PE95%或对话token/s目标完成。CPU/SoC设计和Matrix PE数量保持，SoC仅更新RTL依赖列表。


### 7.171  Online value拍内并行与寄存边界：面积/时序取舍（2026-10-08）

比较通用同源Complex、Vivado2024.2/threads2、xc7a200tfbg484-3、synthesis前8.333ns clock/0.235ns uncertainty。保持两FP32/八FP16物理算术、公开指令和全部legacy能力。

| 实现 | LUT | FF | DSP / BRAM tile | setup WNS/TNS | hold WHS/失败端点 |
| --- | ---: | ---: | ---: | --- | --- |
| `29f5205`供给基线 | 50,193 | 34,785 | 84 / 12 | +0.455/0ns | −0.052/205 |
| 整拍转换，仍保留value cache（leaf数值失败） | 50,747 | 34,776 | 84 / 12 | −1.279/−74.916ns | −0.052/205 |
| 去value cache，无抽取寄存 | 50,656 | 34,699 | 84 / 12 | +0.256/0ns | −0.052/205 |
| **去cache，寄存抽取后转换** | **50,297** | **34,793** | **84 / 12** | **+0.455/0ns** | −0.052/205 |

选中版相对基线+104LUT/+8FF，**不是单独的面积压缩收益**；相对无寄存并行版−359LUT/+94FF，并保留同等setup余量。Online叶2,512LUT/1,306FF，相对原2,142/1,286有所增加，顶层映射的变化不能用叶面积相加代替。LUTRAM898不变，仍无大数据LUTRAM。相对本轮查表优化前58,583仍净减8,286LUT（约14.14%）。Matrix53,112+Complex50,297预算和103,409，当前70,000目标未达成。

寄存抽取切开format/byte-offset选择→INT16幅度/LZC/移位→RAM写口的长逻辑；一拍最多写四独立小bank，payload寄存不复位，状态控制有效期。供给比原逐lane缓存握手少周期，128-score三任务−12.14%，详见功能日志；该局部性能不能替代完整DDR对话验收。三种candidate各自冻结，最终production_match23/23。setup正、hold THS−3.964ns仍负，未完成FPGA时序闭合。OOC报告`.work/complex_value_beat_20261008/{first,fixed,pipeline}_reports/`。


### 7.172  两个resident slot候选：面积下降但长流吞吐不合格，未采用（2026-10-08）

仅将通用Mixed-FMA stream的四个private resident slot缩为两个，物理FMA、FP16x8/FP32x2算术、tag FIFO深度和ISA均保持。与整拍Online value流水组合后，generic Complex OOC为 **47,514 LUT/33,608FF/84DSP/12BRAM tile/898 LUTRAM**，相对生产50,297减少2,783（5.53%）；120MHz setup +0.455ns/TNS0，hold−0.052ns/205 endpoints。独立旧Online基线的46,953LUT不能替代组合报告。

普通单在途BFM及快速L1原完整engine全部通过，33计时条目没有Mixed长流指标，因此不能用短回归证明性能保持。补充4row×256元素的完整engine压力测试后：

| Mixed任务、同一beat/cycle L1 | 四slot生产 | 两slot候选 | 周期代价 |
| --- | ---: | ---: | ---: |
| raw FP32 FMA | 3,475 | 6,921 | +99.17% |
| raw FP16 SIMD8 FMA | 1,112 | 2,059 | +85.16% |
| fixed-Q FP16 FMA/输出转换 | 3,177 | 6,288 | +97.92% |

标准叶模块压力测试独立复现：四/两slot的raw FP32为3,215/6,405、raw FP16为1,045/1,927、fixed FP16为3,010/5,964；每项均检查所有1,024个输出。另测length255×4row尾元素保持和可变L1反压。驻留不足使read→compute→write占用无法重叠，是明确供给瓶颈，**判负，保留四slot生产实现**。不以减少面积换取近一半流吞吐。

远端证据`.work/complex_two_slots_20261008/combined_reports/`、`long_fast.{baseline,candidate,combined}.run.log`、`mixed_leaf.{baseline,candidate}{,.stall}.run.log`；23-source组合快照冻结，未复制候选RTL到主工程。新标准回归入口`make -C rtl/engines complex-mixed-fma-stream`防止以后只依赖短向量通过；此命令必须按当前执行约定在远端运行。


### 7.173  Online EXP/value读取并行：小面积开销与长分片供给收益（2026-10-08）

同一score的scalar SUB/EXP/sum与独立value请求、转换、四bank写入重叠，仅一个value请求在途，没有增加FMA或大型存储；故障必须drain已接受的scalar recipe，再返回done。与四slotMixed-FMA旧地址组织组合、generic全部功能开启，23源hash与生产一一一致：**50,368 LUT、34,798FF、84DSP、12BRAM tile、898LUTRAM**。对生产50,297增加71 LUT/5FF；120MHz setup仍 **+0.455ns/TNS0**，hold **−0.052ns/205 endpoints/THS−3.964ns**。不是单独面积节省，也不是SoC完整时序闭合。

128-score INT16 INIT73,488→65,424、UPDATE74,111→66,047、FINAL655不变；合计148,254→132,126（−10.88%），相对早先逐lane供给168,734减少21.70%。四slot及两物理FMA均保留，scalar/quad次数和所有64-lane数值合同不变。错误注入/无reset恢复、17组word/符号/指数边界、4,885受阻周期payload保持以及全部engine通过。功能细节记功能日志，未通过SoC完整DDR token性能验收。

另外同时尝试Mixed-FMA的6-bit受阻选择保持和“先选slot后统一地址译码”。该组合虽降到50,050 LUT/34,576FF/950LUTRAM，120MHz却为 **−1.144ns/TNS−14.155/32 endpoints**；critical为read-ready/slot选择→异步小地址RAM→加8→顶层L1 request FIFO，共15级。该分支不合入，已冻结`final_snapshot`/`final_reports`；面积下降不能优先于时序。后续改用标准两项request FIFO切断路径，单独重新回归/OOC，不改CPU/SoC。

生产报告`.work/complex_pv_overlap_20261008/recovery_reports/`、`pv_production_match.json`。Matrix53,112加Complex50,368的OOC预算和 **103,480 LUT**，仍超70,000，不把OOC和当作全核同一次报告。


### 7.174  Mixed-FMA 请求捕获与小tag FIFO寄存化（2026-10-08）

保持两物理FMA、四resident slot与全部通用ISA。read/write仲裁结果、地址、payload、mask及slot/aux共98 bit由标准深度1 request FIFO一次捕获；slot推进以queue admission为准，外部L1响应由tag FIFO跟踪。反压期间不再重选载荷；错误停止新准入并drain已入队请求，done等待request/tag均空。16×26 bit response tags仅416 bit，改用标准FIFO的REGISTER_STORAGE，避免request寄存器直接驱动RAMD32的短hold路径，没有增加大LUTRAM。

同源generic Complex OOC、Vivado2024.2/threads2、xc7a200tfbg484-3、预设8.333ns/0.235ns：50,368→**50,213 LUT**（−155）、34,798→35,267FF；84DSP/12BRAM tile，LUTRAM898→878。120MHz setup保持+0.455ns/TNS0；hold−0.052ns，失败端点205→169、THS−3.964→−3.655ns，仍未闭合全部时序。深度1 request + 原RAM tags虽为50,079LUT却恶化hold至−0.076ns/233端点；标准head深度2为50,552LUT且hold仍−0.076ns，因此均不采用。

远端完整引擎、Online叶、Mixed普通/反压/ADDR_FAULT drain/无reset恢复均通过。普通4row×256叶rawFP32/rawFP16/fixedFP16为3,344/1,077/3,043cycles，相对原不稳定请求版3,215/1,045/3,010有1.1%～4.0%代价，不能宣称其单独提速。FP16的1,024个64bit请求/1,077cycles约95.08%是**该L1微基准请求占用**，不是DDR利用率。证据`.work/complex_pv_overlap_20261008/tag_register_reports/`与`tag_register_production_match.json`（23/23同源）。Matrix53,112+Complex50,213预算和103,325，70,000目标仍未达成。


### 7.175  共享单FMA与短标量加法流水：面积优先的通用重构（2026-10-08）

将两条logical mixed-FMA request stream收敛到一个物理mixed FMA，两侧各使用标准两项stationary FIFO，owner bit随tag通过流水；后端反压时锁定选中owner，既有两路result FIFO保证成对消费者不会互相等待。四resident slots保留。原scalar ADD/SUB经`FMA(a,1,b)`，改用已有五级`npu_fp32_add_pipeline`；MUL仍复用mixed FMA。标量数学保持单在途，防止新响应抢占旧owner；浮点±0修正与既有FMA合同一致。新增模块75行，没有DSP专用wrapper或Qwen功能裁剪。

同源generic OOC、全部默认功能开启、Vivado2024.2/threads2、xc7a200tfbg484-3、8.333ns/0.235ns：

| 结构 | LUT | FF | DSP / BRAM tile | setup WNS/TNS | hold WHS / 端点 |
| --- | ---: | ---: | ---: | --- | --- |
| `5e663e7`两FMA生产 | 50,368 | 34,798 | 84 / 12 | +0.455/0ns | −0.052/205 |
| `b9b3110`请求捕获+register tags | 50,213 | 35,267 | 84 / 12 | +0.455/0ns | −0.052/169 |
| 两FMA+短ADD，head request FIFO2 / RAM tags | 50,886 | 35,366 | 84 / 12 | +0.455/0ns | −0.076/233 |
| 单FMA+短ADD，head request FIFO2 / RAM tags | 46,761 | 31,188 | 79 / 12 | +0.455/0ns | −0.076/233 |
| **单FMA+短ADD，request FIFO1 / register tags** | **46,610** | **31,480** | **79 / 12** | **+0.455/0ns** | **−0.052/169** |

最终相对`b9b3110`净减3,603 LUT（7.18%）、3,787FF、5DSP；相对`5e663e7`净减3,758LUT（7.46%）。LUTRAM878、hold THS−3.655ns，setup余量保持但仍未完成hold/SoC时序闭合。层级为shared FMA子树5,354LUT（其中实际FMA4,945）、短ADD454、Mixed frontend5,111、Online2,672、slow controller8,746；父子不能相加。

同一beat/cycle L1、4row×256全元素、128-score/64lane数值测试：

| 实现 | Online INIT / UPDATE / FINAL | raw FP32 / raw FP16 / fixed FP16长流 |
| --- | --- | --- |
| 两FMA、无短ADD，已捕获request | 65,424 / 66,047 / 655 | 3,604 / 1,158 / 3,210 |
| 两FMA+短ADD | 50,064 / 50,579 / 607 | 3,604 / 1,158 / 3,210 |
| **单FMA+短ADD** | **59,792 / 60,351 / 648** | **3,860 / 1,190 / 3,464** |

选中版Online128 INIT降8.61%、UPDATE降8.62%，但普通长流分别增加7.10%/2.76%/7.91%；选择理由是当前面积优先且scalar recipe延迟是主要瓶颈，**不是无损减PE或全部算子提速**。mixed算术物理峰值从2FP32/8FP16变为1FP32/4FP16 FMA/cycle；公开向量长度、两logical端口、既有转换/量化与generic指令保留。两slot减法曾造成近一倍周期，仍判负。

远端生产`complex-throughput`全engine普通/+stall、`complex-mixed-fma-stream`双后端、`complex-shared-fma-stream`共享后端、`complex-scalar-add-equivalence`20,000随机/特殊值均PASS；共享后端3,616个blocked周期与L1/后端payload稳定，故障drain和无reset下一任务通过。原生短ADD最初存在(+0)+(−0)差异，修正后20,000次bit-exact FMA对照无差异。生产RTL与冻结OOC源25/25 hash一致；SoC仅补NPU RTL依赖，不改CPU/SoC架构配置。证据`.work/complex_scalar_add_20261008/{final_reports,production.test.log,production_match.json,area_throughput_comparison.json}`。

Matrix53,112+Complex46,610的OOC预算和为**99,722 LUT**，当前70,000目标仍差29,722；这不是同次全SoC资源报告，也不是DDR90%/PE95%/2token/s验收完成。CModel旧mixed/Online计时模型还不能准确反映新资源和scalar recipe，应继续以RTL周期作瓶颈判断，不能用粗粒度估计冒充性能达标。


### 7.176  Matrix operand/scale流水与并行cache有效位：面积下降并恢复120MHz setup（2026-10-08）

保留四物理PE、32 W4A8/16 W8A8或W6A8/4 W16A16 MAC/cycle、16逻辑lane及所有既有generic Matrix能力。MQR1 compact row使用四个物理requant lane替代八个；phase/topology operand mux之后以标准深度1 FIFO捕获四PE输入；MQR4增加column输入捕获，cached-A/Vector旁路有效位改为每byte并行布尔更新，行地址改为CHECK预计算stride、完成一行后递增寄存指针。没有新增大LUTRAM或扩大缓存，没有CPU/SoC配置改动。

同一31源generic OOC（SCALAR=1、VECTOR=1、W4A8_ONLY=0）、Vivado2024.2/threads2、xc7a200tfbg484-3、synth之前8.333ns/0.235ns约束：

| 候选 | LUT | FF | DSP | setup WNS / TNS / 失败端点 |
| --- | ---: | ---: | ---: | --- |
| 原基线 | 53,112 | 39,529 | 47 | −0.384 / −12.737 / 143 |
| 仅MQR1四lane | 51,761 | 37,714 | 31 | −0.529 / −16.781 / 79 |
| 加operand捕获 | 50,771 | 38,132 | 31 | −0.599 / −43.611 / 78 |
| 加并行byte-valid | 51,047 | 38,139 | 31 | −0.205 / −0.465 / 5 |
| 加MQR4 column捕获 | 51,520 | 38,310 | 31 | −0.149 / −3.474 / 25 |
| **再改寄存行指针，采用版** | **50,838** | **38,413** | **31** | **+0.146 / 0 / 0** |

采用版相对基线净减**2,274 LUT（4.28%）、1,116FF、16DSP**。所有候选均37 RAMB36+1RAMB18（37.5 tile），LUTRAM为0；hold仍−0.046ns/THS−1.002ns/32端点，未place/route，不能称完整120MHz FPGA时序闭合。两个只节省面积却恶化setup的中间组合不单独合入。最差路径先由PE operand选择转到cache有效位串行链，再到MQR4选择/移位及row×stride+故障地址的连续加法；按报告逐项切断，而非笼统增加流水寄存器。

K4864/N16的完整MQR4三个阶段4,631→4,685cycles（+1.17%）；MQR1 grouped长K的3,585→3,699（+3.18%）。这些是明确的时序/面积折中，不能写成吞吐完全无损；32MAC物理峰值和group稳态107～108cycles未降低。数值、反压、cache新旧随机等价及四行指针回归见功能日志。

证据`.work/core_balance_20261008/{rtl_balance_comparison.json,row_pointers_reports,row_pointers_production_match.json}`；生产RTL与采用版OOC **31/31 SHA-256一致**。当前Matrix50,838+Complex46,610的独立OOC预算和为**97,448 LUT**，仍比70,000目标多27,448；不是全SoC同次报告。后续应继续压缩控制/上下文/算子recipe开销，不能仅依据decode roofline无测量砍半Matrix PE。

### 7.177  Complex 流水槽使用寄存读写指针，保持吞吐压缩地址选择逻辑（2026-10-08）

`npu_complex_mixed_fma_stream` 的四个 resident slot 各自保存下一次读取地址。在请求进入 FIFO 时推进该 slot 指针，L1 仲裁只选择已经登记的地址，不再为每个候选 slot 重复组合 FP32/FP16、ADD/FMA/转换的 stream 解码及地址加法。FP16 第二拍写回地址同样在第一拍请求准入后推进。FIFO 保留已准入的原地址、数据和 tag；推进条件不是外部 ready 的假设，反压期间 payload 不变。四槽、共享 FMA、转换合同及算术发射能力未裁剪。

同一 25 源通用配置、Vivado 2024.2、threads=2、xc7a200tfbg484-3，综合前施加 8.333 ns/0.235 ns 约束，综合后 opt_design：

| 实现 | LUT | FF | DSP | BRAM tile | LUTRAM | setup WNS / TNS | hold WHS / THS / 失败端点 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 改动前 | 46,610 | 31,480 | 79 | 12 | 878 | +0.455 / 0 ns | −0.052 / −3.655 ns / 169 |
| 寄存 slot 指针 | **46,107** | **31,454** | 79 | 12 | 878 | +0.455 / 0 ns | −0.052 / −3.655 ns / 169 |

净减 503 LUT（1.08%）、26 FF，无新增 RAM/DSP。完整 engine 与 mixed-stream 两类测试分别运行正常及反压配置，90 项配对周期测量全部相同，数值/尾片/故障 drain/下一任务无 reset 检查通过。raw FP32/FP16/fixed FP16 的 4×256 元素周期仍为 3,860/1,190/3,464；地址逻辑优化不能写成算术性能提升。

证据：`.work/core_overlap_20261008/complex_{baseline,pointer}_reports`、`complex_pointer_cycle_comparison.json`、`complex_pointer_production_match.json`。生产源与候选 25/25 SHA-256 相同。该报告为 OOC setup 结果，hold 尚未闭合，未进行全 SoC place/route。Matrix 50,838 + Complex 46,107 的独立 OOC 面积预算合计 **96,945 LUT**，距离 70,000 目标仍差 26,945；继续压缩 NPU 控制及数据组织，不以 CPU/SoC 裁剪或模型专用开关冒充节省量。


### 7.178  两路 MQR1 与 cache-miss 响应控制简化：保持四 PE 的面积折中（2026-10-08）

保持四物理 PE、32 W4A8/16 W8A8或W6A8/4 W16A16 MAC/cycle，以及通用 Matrix/Vector 配置。MQR1 compact-row 的物理输出 lane 从四路收窄为两路，16 逻辑输出分八拍处理；MQR4 的独立宽累加及最终输出通路不变。Scalar fallback 的 cache hit 在 REQ 状态已直接完成，因此 RSP 只能属于已发出的 miss。删除 RSP 中重复的 64-bit cache 比较、数据选择及本地 capture 分支，response ready 仅由状态译码产生；仿真断言验证该状态不变量。没有新增大 LUTRAM、裁剪 CPU/SoC 或模型专用功能。

同一31源、全部通用功能开启（SCALAR=1、VECTOR=1、W4A8_ONLY=0），远端 Vivado2024.2/threads2、xc7a200tfbg484-3、综合前8.333ns/0.235ns约束，synth后opt_design：

| 候选 | LUT | FF | DSP | setup WNS / TNS / 失败端点 |
| --- | ---: | ---: | ---: | --- |
| 生产基线 | 50,838 | 38,413 | 31 | +0.146 / 0 / 0 |
| 固定行结果选择改写 | 50,522 | 38,386 | 31 | −0.316 / −2.695 / 9 |
| 上项加两路MQR1 | 49,685 | 37,467 | 23 | −0.911 / −7.582 / 26 |
| 仅两路MQR1 | 49,030 | 37,472 | 23 | −0.308 / −8.347 / 33 |
| 仅cache-miss响应简化 | 50,546 | 38,424 | 31 | +0.247 / 0 / 0 |
| 两路MQR1＋响应简化 | 49,678 | 37,503 | 23 | +0.214 / 0 / 0 |
| **再修复Vector非法乘法准入，采用版** | **49,735** | **37,514** | **23** | **+0.080 / 0 / 0** |

采用版净减 **1,103 LUT（2.17%）、899 FF、8 DSP**。各版均37RAMB36+1RAMB18、0LUTRAM；hold仍 **−0.046ns/THS−1.002ns/32端点**，未place/route，不能称完整120MHz FPGA时序闭合。面积更低但setup负的分支不采用。另一个“寄存旁路cache fill＋非投机credit”候选为48,983LUT/+0.139ns；其冻结版完整MV测试被已有非法W4A4请求卡住，尚未完成覆盖写/反压/数值全门禁，因此不合入，也不把它作为当前面积。

两路MQR1每group增加4cycle：K4864为3699→3851（+4.11%），K256为207→215；峰值算术未裁剪，不能宣称全部任务无损。完整MQR4 K4864/N16仍4333 ACCUM＋119 REDUCE＋233 FINAL＝4685cycle，physical PE slot为9728/9880＝98.46%。Direct普通/间断panel/饱和、MQR4完整及K256/896/4864、Matrix fallback、MV正常及非法MUL/FMA/标量广播回归通过。功能边界及CModel/汇编器同步见功能日志。

证据`.work/core_result_read_mux_20261008/{comparison.json,final_reports,final_production_match.json}`；生产RTL与最终OOC **31/31 SHA-256一致**。Complex仍46,107LUT，独立OOC预算和为 **95,842 LUT**，距70,000仍差25,842；不是同次全SoC报告，也未达到whole-token DDR90%或长对话速度验收。

### 7.179  Matrix 完成写入旁路填充流水：面积优先选择（2026-10-08）

将 Matrix 成功写响应的地址、数据及 byte mask 捕获到一级寄存器，再更新可选的 Matrix→Vector bypass cache。准入时若遇到 clear、外部写或新 Matrix/Vector 写覆盖则丢弃旧填充；待插入的同 beat 数据阻止 Vector 提前命中旧缓存。Matrix response 不经该寄存器，原始请求、完成顺序、反压和四物理 PE 保留。metadata 满时仅靠占用数提供 credit，删除满队列响应组合回馈。

相同31源通用配置、Vivado2024.2、threads=2、xc7a200tfbg484-3，综合前8.333ns/0.235ns约束、synth后opt_design：

| 版本 | LUT | FF | DSP | RAMB36 / RAMB18 | LUTRAM | setup WNS / TNS | hold WHS / THS |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| 基线 | 49,735 | 37,514 | 23 | 37 / 1 | 0 | +0.080 / 0 ns | −0.046 / −1.002 ns |
| **寄存 fill，采用版** | **49,437** | **37,576** | 23 | 37 / 1 | 0 | **+0.025 / 0 ns** | −0.046 / −1.002 ns |
| 再加两深请求 FIFO，暂不采用 | 50,757 | 37,711 | 23 | 37 / 1 | 0 | +0.226 / 0 ns | −0.046 / −1.002 ns |

采用版净减298 LUT（0.60%），增加62 FF；完整 MV 以及 K256/896/4864 的 MQR4 context-memory 测试周期和数值与基线相同。depth2/8 的完成覆盖写、部分 byte 更新、错误响应、clear、L1/response反压、16拍有序读取均PASS。扩大入口 FIFO 虽将 K4864 context-memory 三阶段合计4880→4233周期（−13.26%），但较生产基线增加1022 LUT，当前面积优先不合入；不能把它的提速记到采用版。

证据 `.work/core_result_read_mux_20261008/{fill_current_reports,fill_fifo_reports,fill_current_context_tests.exit,fill_memory_stream_tests.exit,fill_supply_tests.exit,fill_supply_stall_tests.exit}`。Matrix49,437+Complex46,107的独立OOC预算和为95,544 LUT，仍未达到70,000目标。OOC hold尚负，以上不是全SoC 100MHz部署通过；下一步以冻结的通用全SoC综合检查真实资源和时序。

### 7.180  全 SoC 100 MHz 通用配置综合与资源门禁（2026-10-08）

本轮优先项改为 XC7A200T 上至少100MHz的全SoC综合/实现。综合脚本支持 `TARGET_CLK_MHZ=100`，在 synth_design 前生成10ns/0.200ns clock约束；历史120MHz仍使用8.333ns。默认 Vivado threads=2。综合/route阶段均保存 min/max timing、primitive inventory和LUT/FF/DSP/BRAM容量报告；post-route新增hold门禁。器件容量为134600LUT/269200FF/740DSP/365BRAM36-equivalent，项目面积门槛仍是全SoC100000LUT、Matrix+Complex70000LUT。新版收集全部门禁失败原因，不让首个LUTRAM错误遮住同次时序与容量证据。

`SOC_NPU_PROFILE=generic` 显式开启 Matrix scalar、多位宽、Vector、Complex SUM/SOFTMAX/STAT、FP16/mixed-FMA及完整2048-bit descriptor context；过去只设置 Complex profile=0仍继承SoC顶层其他裁剪项，不能代表通用设计。CPU cache/pingpong采用当前已经关闭的参数，CPU/SoC RTL保持当前源树。配置测试验证NPU覆盖项不改CPU参数、没有重复generic、错误时钟/各器件超限/负hold拒绝，以及全部失败门禁留痕；真实182源filelist和10ns-before-synthesis preflight也通过。

已在远端 `ua437-tcp-relay` 启动两个同NPU/CPU RTL快照的全SoC100MHz任务：

- Default：`.work/soc_fpga_100mhz_20261008/launch.log`，源码identity `26c81855195c342d28c86f780e4b784205390c296201763106a007e0d93dc3f5`；
- AreaOptimized_high：`.work/soc_fpga_100mhz_area_20261008/launch.log`，源码identity `942892b4de502699d0762f2d842d489db5b4d6330a83446b3931d345064084d1`。两者仅综合directive和诊断脚本修订不同，304个文件冻结，源清单及配置单独保存；不会因后台源码同步而改变正在运行的版本。

上述任务目前仍在综合，**未取得当前全SoC资源或100MHz通过结果**。Matrix采用版49,437LUT/+0.025ns@120MHz仍只是OOC，不能当作全SoC结果。此前1MiB全SoC122,182LUT/5,594LUTRAM/−11.511ns为裁剪NPU且cache开启的旧配置；与本轮通用NPU、cache关闭配置不相同，不能直接相减。L1 `ram_decomp=power` 已在7.94判负（+3556LUT、setup变负），没有为消警告重复采用。

本流程仍为外部DDR AXI可观察的SoC shell；A200实际板级IO、MIG/DDR PHY及时钟约束须在板级实现阶段核验。现有K325T board XDC不可套用到A200。最终验收包括资源未超限、L1完全BRAM映射、布线后setup/hold和板级接口，而不是仅改目标频率或拿OOC正WNS宣称可部署。复现入口见 `soc/vivado/README.md`。

### 7.181  通用全 SoC 100 MHz 首轮结果：资源和时序仍未通过（2026-10-09）

远端对冻结源 `26c81855195c342d28c86f780e4b784205390c296201763106a007e0d93dc3f5` 执行 Vivado 2024.2、Default、`general.maxThreads=2`，器件 `xc7a200tfbg484-3`，综合前约束 10 ns / 0.200 ns。使用通用 NPU：Matrix 标量控制与 Vector、INT16、Complex 通用归约/Softmax、FP16/shared FMA 和 legacy 算子均启用，descriptor context 2048 bit；CPU I/D cache 与 AXI pingpong 按既有配置关闭，L1 为 1 MiB。该结果不能和历史裁剪算子/启用 CPU cache 的 SoC 报告直接相减。

| 模块 | LUT | LUTRAM | RAMB36 | RAMB18 | DSP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全 SoC | 171,174 | 10,700 | 364 | 1 | 118 |
| NPU | 150,146 | 9,818 | 316 | 1 | 114 |
| Matrix/Vector | 51,534 | 3,264 | 22 | 0 | 23 |
| Complex | 49,129 | 3,694 | 8 | 0 | 79 |
| L1BUF | 16,955 | 0 | 256 | 0 | 0 |
| Scheduler | 11,294 | 2,144 | 0 | 0 | 8 |
| 外部 descriptor loader | 8,158 | 496 | 28 | 1 | 2 |
| DMA | 7,252 | 44 | 0 | 0 | 0 |
| CPU/SoC 子系统 | 20,578 | 882 | 48 | 0 | 4 |

全 SoC LUT 为器件 134,600 LUT 的 **127.17%**，超过 36,574；Matrix+Complex 合计 **100,663 LUT**，超过当前 70,000 预算 30,663。BRAM 为 364.5 / 365 tile（99.86%）。L1 的 512 个 RAMB18-equivalent 检查通过，无 L1 LUTRAM 或 memory FF，但其他存储出现大量 LUTRAM：Complex norm source cache 2,816、Matrix scalar psum 2,048、Scheduler descriptor RAM 1,348。OOC 中能映射到 BRAM 的存储，在全核中未保持相同映射；不可据 OOC 小于器件上限就宣称全核可放下，也不可通过放宽 LUTRAM 门禁掩盖问题。

综合后 `opt_design` 的 **WNS = −8.744 ns、TNS = −3576.858 ns，2606 个 setup 失败端点**；未布局 hold 为 −0.171 ns，需后续布线评估。最差路径位于 DMA `fast_src_region_limit_q → fast_after_three_prefetch_row_has_more_q`，包含当前 burst 的多级 min、后继容量减法、第二次 min 与预取计数比较，39 级逻辑、18.394 ns 数据路径。其次为 sequencer loop iteration 到错误/停止/命令寄存器使能的长链，最差 −7.152 ns。应优先隔开预取元数据的级联组合计算，再处理 sequencer 的算术与验证链；NPU 之外 RTL 不作为本轮修改对象。

该任务耗时 1632.38 s，因 10,700 > 2000 LUTRAM 门禁停止，**未进入布局布线，不构成 100 MHz 部署通过**。原始层级、时序、100 条路径与内存 primitive 报告位于远端 `.work/soc_fpga_100mhz_20261008/reports/`，本机仅回收文本到同目录的 `downloaded_reports/`。源相同的 `AreaOptimized_high` 对照仍在运行。外部 AXI SoC shell 存在 154 个输入和 240 个输出无 I/O delay；实际 A200 板卡的管脚、DDR/MIG 与 I/O 约束仍须补齐，不能复用 K325T 板级约束宣称上板成功。

### 7.182  Sequencer 指令修补流水：面积减少且 100 MHz OOC 通过（2026-10-09）

针对通用全 SoC 中 `loop_iteration → patch arithmetic → address overflow → command/error enable` 的 −7.152 ns 长路径，将普通指令的修补拆为位置/valid-length 计算、W32×W16 位移乘法、地址验证与合并三个寄存阶段。未修补的指令仍保持原调度路径；guard、loop、barrier、任务完成与中断合同不变。源文件仍为一个 1,100 行以内的 NPU sequencer，没有 CPU/SoC RTL 修改。此前工作区中的同步 BRAM 指令环和注册头部读取一并经此次完整回归验证纳入提交。

远端同源 A/B 使用 Vivado 2024.2、A200-3、Default、2 threads、综合前 10 ns / 0.200 ns、OOC 后 opt。基线 **2,025 LUT / 678 FF / 2 RAMB36 + 1 RAMB18 / 2 DSP，WNS −6.533 ns、TNS −1200.610 ns**；候选 **1,897 LUT / 761 FF / 相同 BRAM 与 DSP，WNS +0.927 ns、TNS 0**。净减少 **128 LUT（6.32%）**，增加 83 FF，OOC hold +0.101 ns。报告在 `.work/sequencer_patch_pipeline_20261009/{baseline,candidate}_ooc/`，这不是全 SoC 布局布线时序结论。

原 sequencer 功能回归通过；追加实际 256 次分块循环指令流，对 32,768 与 32,767 token 的每个 chunk 检查运行时 AREF、128/127 尾片 valid-length 和 ONLINE 更新标志。两次均提交/完成 **513 条指令**且循环正确退出，完整指令环回归还覆盖 1032 条命令与 ID wrap。每个需要 patch 的指令增加三拍准备时间；本实验没有执行完整 LLM，不宣称 32K 对话语义或 token/s 已通过。正向修改纳入主仓库，后续全核需重新核实其跨模块时序。

### 7.183  DMA 预取计算流水与 L1-copy 准入寄存：100 MHz OOC 通过（2026-10-09）

对全 SoC −8.744 ns 的最差 DMA 预取组合链，改为平衡 min tree，依次登记当前 burst、后继 row/region/page 剩余容量、预取长度、repeat/triple 与尾片标志。只在 DDR→L1 的流式路径增加三个准备周期；L1-copy eligibility 在既有 FAST_LIMITS 状态寄存，下一状态启动标准 FIFO，切断 descriptor range 判定到 FIFO clear 的长路径。DMA 原有读写 stream、burst 计数、边界和错误语义保留，没有改变 PE 或 CPU/SoC RTL。

远端同源 DMA engine OOC（Vivado 2024.2、A200-3、Default、2 threads、综合前 10 ns / 0.200 ns、opt）从 **7,340 LUT / 4,225 FF / 0 DSP / 0 BRAM / 44 LUTRAM、WNS −7.727 ns / TNS −69.772 ns**，降为 **7,080 LUT / 4,278 FF / 相同其他资源、WNS +0.982 ns / TNS 0**：减少 **260 LUT（3.54%）**，增加 53 FF。OOC hold −0.021 ns / THS −1.676 ns / 108 端点不变，仍须在全核布线后验收。两拍中间候选 WNS −3.250 ns，三拍但未寄存 L1-copy eligibility 的候选 WNS −0.392 ns；两者不作为最终实现。

完整 DMA 回归通过。拆分前后 6,000 组 dtype、burst 1..256、row/region 容量、部分元素与 4 KiB 边界的预取元数据逐位一致。64 B L1-copy **61 周期**、aligned PACK/SPLIT **67 周期**、unaligned PACK **211 周期**均不变。包含 first-response 12 cycles 和 tCCD 2 cycles 的 8 KiB DDR 单元 bench：16-beat **3911→3959**，256-beat **3167→3173**（+6，0.19%），AR 请求仍为 64/4 次，所有输出字节一致。这是单元测试，不代替 DDR SoC token/s。证据 `.work/dma_prefetch_pipeline_20261009/{baseline,candidate_fit}_ooc/`、`candidate_fit_test.log` 和 `equivalence_final.log`；正式采用 candidate_fit 的两模块，继续全核资源和时序验证。

### 7.184  Complex INT16 RMSNorm 回放缓存按原生位宽存储（2026-10-09）

回放缓存只在 sliced INT16 RMSNorm 的归约与输出阶段启用，原实现每项储存 32 bit，后 16 bit 是重复符号扩展。改为 16-bit × 4096 同步 1R1W BRAM，读取后恢复符号位，地址、容量、读延迟和归约语义不变；显式 BLOCK_RAM 防止全核因资源竞争把大缓存映射为 LUTRAM。FP32 与其他 Complex 算子不经过该回放缓存。

远端 Vivado 2024.2、A200-3、Default、2 threads、综合前 10 ns / 0.200 ns 的通用 Complex 同源 A/B：**45,898 → 45,573 LUT（−325，0.71%）**，FF **31,454 → 31,437**，RAMB36 **12 → 10**，DSP 79、LUTRAM 878 不变；两版 setup WNS 均 **+2.157 ns / TNS 0**，未布局 hold 均 −0.017 ns。对照源是同一时刻工作区，不和历史 120MHz OOC 直接相减。完整 normal / +stall 回归两版均 PASS；新增 −32768/−16384/16384/32767 分片 INT16 RMSNorm 独立结果检查为 −5/−3/3/5，覆盖符号恢复和两阶段回放。

证据 `.work/complex_norm_cache16_20261009/{baseline,candidate}_ooc/` 及 `{baseline,candidate}_{normal,stall}.log`。这是单模块正向结果，当前全核资源仍超限，尚不构成 FPGA 部署通过。另试 L1 64-bit 数据以 8×9-bit byte lane 存储，叶模块仍为 16 LUT / 16 RAMB36，与原写法完全相同，判定无收益，未修改生产 L1。

### 7.185  通用 PE 按公开 48-bit 数值合同收窄状态（2026-10-09）

64-context、pipelined 通用 PE 的所有公开结果最多读取低 48 bit；此前折叠 seed 后仍保存 64-bit 状态。由 `(a+b) mod 2^48 = ((a mod 2^48)+(b mod 2^48)) mod 2^48`，LOAD/SHIFT/MAC 的高 16 bit 对所有公开结果不可观察。将这一配置的状态和加法收至 48 bit；其他 context 配置和 W4A8-only 的 33-bit 路径不变。完整 48-bit seed 与输出回绕保留，MQR4 宽域累加不变，不减少 PE 或 MAC 吞吐。

远端通用 Matrix/Vector 同源 A/B（Vivado 2024.2、A200-3、Default、threads=2、综合前 10 ns / 0.200 ns、synth+opt）：**49,404 → 49,039 LUT（−365）**，FF **37,576 → 37,716**，DSP 23、LUTRAM 0 不变；BRAM 从 **37 RAMB36+1 RAMB18（37.5 tiles）**降为 **21 RAMB36+17 RAMB18（29.5 tiles）**，释放 **8 tiles**；setup **+1.717 → +1.823 ns / TNS 0**。两版未布局 hold −0.011 ns / THS −0.171 ns / 16 端点，最终须全核布线验证。独立 PE leaf −122 LUT / −2 BRAM tile，不能将 leaf 与父模块收益重复相加。

12,000 拍新旧逐位 miter、384 项独立全 48-bit seed/overflow/多位宽/SHIFT 检查、阵列与 Direct 完整回归、MQR4 执行及 K256/896/4864 的宽域一次 RNE 结果均 PASS。长 K=4864 仍有 608 个 PE issue，ACCUM/FINAL/output 为 4333/119/233 周期，没有因本项面积优化增加周期。证据 `.work/pe_public_width_20261009/`。Matrix49,039+Complex45,573的 100MHz OOC 预算和仍为 **94,612 LUT**，尚未达到 70,000 预算，也不表示全 SoC 可部署。

### 7.186  DMA/Sequencer 流水化后的全 SoC 100MHz 复核（2026-10-09）

冻结源 identity `a8fed817b70ea76efc45eaf5d5e0afe42236297e87a0b8865a3147060ff9f1f5`，仍为通用 NPU、1MiB L1、cache/pingpong 已关闭的 CPU/SoC 配置，A200-3、Default、2 threads、综合前 10ns/0.200ns。全核 **165,756 LUT**，较同配置前轮 171,174 减少 **5,418**；setup **−8.744 → −4.718 ns**。这是全核重新优化后的净变化，不能按各 OOC 收益简单相加。Matrix/Vector49,023、Complex49,126、DMA7,394、Sequencer1,807 LUT，二计算引擎合计98,149。该冻结源尚不含7.184/7.185的缓存/PE状态压缩。

全核仍超过134,600 LUT器件容量 **31,156**，LUTRAM10,700、BRAM364.5 tiles仍与前轮相同，未进入布局布线。最差setup转为 descriptor loader 的 `base → columns → group words → profile multiply → byte length → boundary validation`（25级、14.367ns），其次为 Sequencer取指长度经MIF仲裁/ready传播到DMA（−2.432ns），CPU AXI→LSU路径也见−1.542ns。CPU/SoC RTL不改；先修NPU内部剩余组合链，再以资源可放下的全核做布局布线，不能用OOC正WNS替代100MHz部署结论。报告远端`.work/soc_fpga_100mhz_pipelined_20261009/reports/`，本机仅回收文本至`downloaded_reports/`。

### 7.187  MQR4 cached descriptor 续块算术流水与共享乘法（2026-10-09）

将 MQR4_INLINE/CONTINUE 的缓存描述符生成拆成 base、columns、group×words 和验证/组装四个寄存阶段，两种命令共用一个静态profile长度乘法器；仍复用原缓存描述符，不新增DDR访问、指令字段或运行时浮点计算。命令由CFE保持到Scheduler接收。普通外部描述符命中/未命中、DYNAMIC_A8_INLINE 和 abort drain 路径保持原调度。

远端同源 loader OOC，A200-3/Default/threads2/综合前10ns/.200ns，DESC_CONTEXT_W=2048、DESC_CACHE_ENTRIES=512：**7,745 → 7,203 LUT（−542，7.00%）**，FF **4,369 → 4,413**，DSP **2 → 1**，30 BRAM tiles / 0 LUTRAM不变；setup **−4.505 → +3.250ns**、TNS −40.866→0，hold +0.074→+0.048ns均正。2048及1728 context的完整外部descriptor/Scheduler集成测试两版均PASS，覆盖4KiB拆burst、cache tag别名、MQR4继续/INLINE REDUCE/FINAL、DYNAMIC_A8及reserved tail拒绝。INLINE/CONTINUE每条增加4个准备周期，descriptor DDR请求仍为零；这不是token/s测量。证据`.work/desc_continuation_pipeline_20261009/`。

同时排除了 PE context register-storage：相同48-bit状态的leaf从1356→3160 LUT（+1804），FF365→3821，虽然释放6 BRAM tiles且setup+2.921→+4.113ns，但面积退化，未采用。大存储继续按RAM组织，不将BRAM压力转成大量寄存器与选择器。

### 7.188  Sequencer 取指批长度寄存：修复跨 MIF 的组合传播（2026-10-09）

7.186 全核中，total_count减法、两级min、buffer空间比较串联到MIF request-valid，再经仲裁/ready返回DMA FIFO控制，出现−2.432ns setup。新增FETCH_PLAN，先登记已预留的batch长度，再从FETCH_REQUEST发送稳定burst。请求等待期间不存在另一活动burst，dispatcher只会释放buffer槽；abort/guard/loop仍取消或drain已有请求。每burst增加一拍准备，不改变命令顺序、4KiB边界或最大并行任务数。

同源100MHz OOC：**1897 → 1948 LUT（+51）**、FF **761 → 766**，2RAMB36+1RAMB18/2DSP不变，setup **+0.927 → +1.020ns**，hold +0.101ns相同。本项是必要时序边界，明确不是面积正向收益；跨模块时序最终仍以全核报告核验。远端1032命令/id-wrap及32768/32767 context分块指令回归两版PASS，完整bench模拟长度约245→251us，不能将这项增加一拍的取指流水宣称为token加速。证据`.work/sequencer_fetch_plan_20261009/`。

另试Complex QMUL原生16×16输入乘法（INT16无offset、INT8 centered值在±255内），同源完整Complex OOC45,573→45,666 LUT（+93）、FF31,437→31,350、DSP79→75，setup+2.157ns不变。normal/+stall回归及QMUL-256周期559/975不变，但不利LUT预算，判负不采用；生产量化流保持原实现。


### 7.189  INT16 replay cache 与 48-bit PE 状态的全 SoC 复核（2026-10-09）

远端冻结源 `77ccd1c678f2e38d10a63b885670617324af5b6be3ff24452d7e9bf1b323e297`（HEAD cfca60b 的工作树），A200-3、通用 NPU、1MiB L1、CPU cache/pingpong 已关闭、Default/threads2、综合前10ns/.200ns。全核 **161262 LUT**，较7.186的165756减少 **4494**；Matrix/Vector **47607**，Complex **45360**，合计 **92967**。LUTRAM10700→7676；BRAM357 RAMB36+14 RAMB18=364 tiles，DSP118。Norm source cache 在全核中由2816 LUTRAM恢复为 **2 BRAM / 0 LUTRAM**，说明7.184的原生16-bit缓存压缩确实解决了该处映射。

全核仍超器件134600 LUT容量 **26662**，大存储LUTRAM仍包括scalar psum2048和其他Scheduler/Matrix缓存，全部部署门禁尚未通过。setup **−5.055ns**，冻结源尚不含7.187描述符算术流水及7.188取指寄存边界，不能把该值记成新流水的失败。未进入布局布线。报告远端 `.work/soc_fpga_100mhz_storage_20261009/reports/`，本机仅回收文本到 `downloaded_reports/`。

描述符缓存另做64-bit word RAM实验：同512-entry容量，7203→8514 LUT，30→33.5 BRAM tiles，setup+3.250→+2.856ns；减少至64-entry时8842 LUT/5.5 tiles/+3.148ns。集成2048/1728 context回归虽通过，但额外的独立动态写入网络增加LUT，同容量版本还增加BRAM，故该初版不合入；正在隔离共享字插入通路的候选收益。不可只报告64-entry BRAM节省而遗漏LUT和命中延时退化。


### 7.190  共享字插入的 descriptor replay RAM：采用（2026-10-09）

缓存payload改为标准64-bit同步1R1W RAM，每个descriptor占32 words；DDR miss每beat写RAM，hit按原context宽度逐字组装。DDR/缓存读复用一个64-bit数据选择与constant-select写口，删除双重可变part-select的大选择网络。miss在覆盖任何word前清除set valid，完整读取、校验和Scheduler接收后才置valid；tag/opcode仍全宽比较，不缓存动态数据。原始指令、2048-bit context、1728-bit兼容、4KiB拆burst和INLINE/CONTINUE语义保留。

同源loader OOC（10ns/.200ns before synth、A200-3、Default、threads2）：

| 版本 | entry | LUT | FF | BRAM tiles | DSP | setup WNS | hold WHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.187宽payload基线 | 512 | 7203 | 4413 | 30 | 1 | +3.250ns | +0.048ns |
| 共享字插入，相同容量 | 512 | **4981** | 4395 | 33.5 | 1 | **+3.192ns** | +0.048ns |
| A200综合默认配置 | 64 | **4417** | 3918 | **5.5** | 1 | **+3.345ns** | +0.048ns |

相同512-entry架构净减 **2222 LUT**，但BRAM增加3.5 tiles；64-entry相对宽基线净减2786 LUT、24.5 tiles。后者是容量与实现共同变化，不能都归因于写口优化。通用RTL默认仍512，A200综合Makefile默认64，不裁剪opcode或descriptor字段；只改变可容纳的缓存记录数。2048-bit hit额外33个组装周期、1728-bit额外28周期；hit无DDR读，miss带宽不变，容量减少可能增加miss，尚无完整token吞吐验收。

2048/1728完整集成回归PASS，补测同set冲突miss先成功4words再SLVERR、随后访问旧tag：必须重新取得正确完整payload，不得将半覆盖数据作为旧cache命中。恢复测试使用独立reset场景，避免16-slot Scheduler中故意保留的BAD_DESC状态占满；该测试修正不能计作硬件死锁修复。最初双独立写口候选8514/8842 LUT判负，仍未采用。证据`.work/descriptor_word_cache_20261009/{shared64_ooc,shared512_ooc,shared_insert_tests.json}`（远端）。全核资源收益与setup须下一次冻结综合核验。

当前源码尚不含本项的Default/AreaOptimized_medium两路全SoC已在远端运行，冻结identity `2971b7cbade1b69849afde10371f44823da1e2d4a9a4b9dbd91e2c7471c49482`，包含7.187/7.188的时序流水。旧AreaOptimized_high任务运行两小时仍CPU活跃，但源已过时；明确标记为被新任务取代并终止，未将其认定为卡死或综合失败。


### 7.191  100MHz全核后续快照与无收益 FSM 编码实验（2026-10-09）

新冻结源 identity `8321130075e6bfc516cd0aae32999c233a57b2f92cb1a6b632155788488a6b54` 已在远端启动 `.work/soc_fpga_100mhz_wordcache_20261009/launch.log`，通用NPU/2048context/1MiB L1、A200-3、100MHz/Default/threads2。它含7.190的64-entry descriptor RAM，并实验性强制scalar psum和A-root cache使用block RAM；这两项mapping attribute尚未合入生产，须查看全核primitive及资源收益。不改CPU/SoC RTL，不因缓存容量减少删除指令功能。它与前两路最新流水快照并行运行，结果未完成。

Complex legacy controller尝试 `fsm_encoding="sequential"`：同源完整Complex OOC两版均45573 LUT、31437 FF、79DSP、10BRAM、878LUTRAM、setup+2.157ns及hold−.017ns。Vivado未产生资源变化，normal/+stall回归均PASS，故该属性不合入、不宣称收益。实验`.work/complex_fsm_sequential_20261009/`。面积优化不能仅靠换语法或添加属性推定有效，仍以全功能回归及相同约束A/B报告决定。


### 7.192  Descriptor OOC 入口统一综合前 100MHz 约束（2026-10-09）

正式 `probe_external_desc_loader.tcl` 以前在综合后才创建时钟，不能作为100MHz时序驱动综合的入口。本轮在 `synth_design` 前写入并读取10ns/.200ns XDC，保留原输入/输出1ns delay与综合后HD.CLK_SRC检查；标准RAM依赖已经在7.190加入。远端使用暂存区的实际脚本和当前通用512-entry word-cache loader完成复核：**4981 LUT / 4395 FF / 33.5 BRAM tiles / 1 DSP / 0 LUTRAM**，setup **+2.210ns**、hold **+0.055ns**、TNS/THS均0，170.86秒完成。这个probe包含1ns端口delay，不能将其WNS与7.190无端口delay的内部OOC直接相减。本项统一测量入口，不是新增面积收益。证据`.work/descriptor_probe_clock_20261009/reports/`（远端）。A200综合README同步为64-entry默认及word-hit延时，通用RTL仍512。


### 7.193  通用多位宽 PE 的 FPGA 乘法映射（2026-10-09）

4×8共享基本乘法器此前仅W4A8-only档开启DSP映射，通用W4A8/W6A8/W8A8/W16A16路径仍由LUT完成。将通用PE也使用现有leaf的FPGA乘法映射，不新增强调DSP的模块或wrapper，不减少PE、context、公开48-bit结果或scalar/vector功能。ASIC仍为相同普通乘法表达式；本项不声称ASIC面积收益。

同源完整通用Matrix/Vector OOC（A200-3、Default、2threads、综合前10ns/.200ns、scalar/vector开启、W4A8_ONLY=0）：**49039→48014 LUT（−1025）**，FF37716→37717，DSP23→71（+48），BRAM29.5tiles及LUTRAM0不变。setup两版均 **+1.823ns / TNS0**；未布局hold两版均−.011ns / THS−.171ns /16端点，仍须全核布线修复。不能把OOC正setup记为FPGA部署完成。

远端PE seed/overflow、array context、Direct、MQR4执行及K=4864长group回归PASS；另补完整Matrix/Vector engine与通用Matrix scalar/direct功能回归PASS。数值和周期边界不改；映射属性在Verilator中不替代FPGA时序检查。证据`.work/matrix_generic_mul_mapping_20261009/{baseline_mv_ooc,candidate_mv_ooc,mv_tests.json,mv_engine_test.log}`。

### 7.194  剩余100MHz全核路径与面积门禁（2026-10-09）

包含7.187/7.188、尚无word-cache和通用PE DSP映射的冻结源identity `2971b7cbade1b69849afde10371f44823da1e2d4a9a4b9dbd91e2c7471c49482` 完成：**163002 LUT /109808 FF /117 DSP /364 BRAM tiles**，Matrix47654、Complex46019，合计93673。setup **−1.463ns**，较7.189−5.055ns明显改善，但LUT仍超器件容量28402、不能布局布线；时序流水变化不应包装成面积正向收益。

最差路径从外部loader phase选择→共享inline decoder→Scheduler admission（20级、11.151ns）；L1跨client仲裁/reservation约−1.024ns；现有CPU AXI→LSU内部约−.950ns。继续切断NPU数据输出的无效phase mux并压缩资源，CPU/SoC RTL保持冻结。全核报告远端`.work/soc_fpga_100mhz_latest_20261009/reports/`，本机回收仅文本到`downloaded_reports/`。新word-cache/BRAM映射全核仍在运行，未宣称通过。


### 7.195  Descriptor 输出按 valid 限定去除宽 phase mux（2026-10-09）

CFE命令在loader最终`cmd_ready_o`握手之前保持不变。因此materialized命令输出不再将当前CFE与保存副本按LOAD_OUTPUT做128-bit选择；内部缓存tag/template仍使用保存副本。descriptor payload始终来自登记的descriptor_q，只有desc_present/valid和cmd_valid限定其可见性，删除此前2048-bit输出置零网络。这符合原握手合同，不改变正常/错误命令、cache延时或DDR访问；无valid时的payload为don't-care。它直接针对7.194中loader phase进入inline地址算术的20级路径。

同64-entry、2048context、A200-3、Default、threads2、综合前10ns/.200ns、端口delay1ns的loader A/B：**4417→2611 LUT（−1806，40.89%）**，FF3918→3839；5.5 BRAM tiles/1DSP/0LUTRAM不变，setup **+2.210→+2.338ns**，hold两版+.055ns，TNS/THS均0。2048及1728完整descriptor/Scheduler回归两版均PASS，含CFE等待/4KiB burst/cache别名/SLVERR半覆盖恢复及MQR4、动态A8内联。证据`.work/descriptor_output_mux_20261009/`。能否在全核消除该负路径仍须冻结源重新综合，OOC结果不能代替SoC100MHz部署。


### 7.196  全核 descriptor word-cache 与 Matrix 存储恢复 BRAM（2026-10-09）

冻结源 `8321130075e6bfc516cd0aae32999c233a57b2f92cb1a6b632155788488a6b54` 完成通用全 SoC 综合：A200-3、100MHz/0.200ns综合前约束、Default/threads2、2048-bit descriptor、1MiB L1、既定CPU cache/pingpong关闭配置。**155672 LUT /108576 FF /117 DSP /351 BRAM tiles（342 RAMB36+18 RAMB18）/4132 LUTRAM**；Matrix/Vector **45326**、Complex **45312**，合计90638。相对7.194全核净减 **7330 LUT /13 BRAM tiles**，但变化同时包含descriptor缓存结构/容量与Matrix RAM映射，不能全部归因于某一属性。仍超134600 LUT容量 **21072**，setup **−2.589ns**，未布局布线、未达到100MHz部署。

本轮正式采用两个存储映射修正：scalar local psum指定`ram_style="block"`，同步A-root cache指定标准RAM的`BLOCK_RAM=1`。端口、容量、read-first语义及读延时不变，不裁剪通用scalar指令。全核scalar psum **2359→167 LUT /2048→0 LUTRAM /0→4 BRAM**；A-root cache **832→88 LUT /688→0 LUTRAM /0→1 BRAM**；Matrix/Vector LUTRAM由3056降至32。这里是两次全核的具体存储实例对比；总体净收益仍以上述全核差值为准。远端完整Matrix scalar/local-psum、Direct grouped/cache及Matrix/Vector并发回归PASS，43.35秒；初次测试因远端无Icarus工具退出，后改用已存在的Verilator完整回归，不将工具缺失记成硬件失败。

最差路径转为Matrix AWQ group控制→panel response ready→L1 bank仲裁/普通请求计数，共20级、12.239ns。descriptor输出去phase-mux与通用PE乘法映射（7.193/7.195）尚不在此冻结源中，将纳入下一轮。证据远端`.work/soc_fpga_100mhz_wordcache_20261009/reports/`及`.work/matrix_ram_mapping_20261009/{test_status.json,test.log}`。

### 7.197  判负：Complex sticky-prefix 和 L1 浅队列改写（2026-10-09）

同源100MHz OOC将RMS-A8的逐bit sticky判定改成prefix-OR加动态索引：Complex **45573→45982 LUT（+409）**，FF31437→31464，79DSP/10BRAM/878LUTRAM不变。normal/+stall功能两版PASS，但面积退化，不合入。证据`.work/complex_rms_prefix_sticky_20261009/`。

L1普通写口把动态client mux改成grant one-hot masked-OR：**15372→17106 LUT（+1734）**，故不合入。另一候选仅移除两entry请求payload的异步reset：15372→15358 LUT仅减14，FF3923→2774，但LUTRAM402→810、setup−.092→−.153ns；不利当前LUTRAM和时序预算，同样不合入。这些是独立L1 OOC，不与全核L1面积直接相减；证据`.work/l1_request_mux_20261009/`。大面积问题不能靠语法改写推定收益。


### 7.198  Matrix result capture 按拓扑共享数据选择（2026-10-09）

原256个结果寄存槽分别把4×4、2×8、1×16拓扑选择与写使能嵌套。新实现先对重复的row-class/column选择64组数据，寄存槽只保留位置写使能。结果容量、34-bit结果、拓扑、PE数、各数据类型和写回周期保持不变，不借助额外LUTRAM。

同源完整通用Matrix/Vector OOC，A200-3、Default、threads2、综合前10ns/.200ns：**48014→43497 LUT（−4517，9.41%）**，FF37717→37702，71DSP/29.5BRAM/0LUTRAM不变。setup **+1.823→+1.755ns**，TNS均0；未布局hold两版−.011ns/THS−.171ns/16端点不变，仍需全核布线核验，不能作为SoC部署通过。远端完整PE、array/context、Direct、MQR4和K=4864回归PASS（43.02秒）。初次OOC/编译因远端系统盘满退出，保存initial_storage_failure.json，释放可再生编译产物后重新运行，两次OOC均正常完成；不得将存储故障计为硬件失败。证据`.work/matrix_result_capture_share_20261009/{baseline_mv_ooc,candidate_mv_ooc,mv_tests.json}`。

另试Complex mixed-FMA把异号的两个减法和同号加法写成显式major/minor、取反进位公共加法链。20000-cycle随机stall/特殊值miter及normal/+stall全Complex回归PASS，但同源Complex OOC **45573→45843 LUT（+270）**、setup+2.157→+1.842ns，故判负不合入。浮点表达式在Vivado中已能共享部分逻辑，手写加减复用不保证面积更优。证据`.work/complex_fma_shared_adder_20261009/`。


### 7.199  AWQ group 边界判定寄存，移出 L1 ready 组合链（2026-10-09）

7.196的全核关键路径从awq_group_index的加法/比较开始，继续经过panel ready和L1普通队列仲裁。下一group存在与否只在命令接收或group推进时改变，改为该两处登记1-bit谓词；group推进的比较使用7-bit扩展，避免计数回绕。不增加状态、流水拍或panel请求，不变更K/group上限、MQR1/MQR4语义和吞吐。

独立同源通用Matrix/Vector OOC，以7.193的48014 LUT为基线、尚不含7.198的capture共享：**48014→46322 LUT（−1692）**、FF37717→37651，71DSP/29.5BRAM/0LUTRAM不变。setup **+1.823→+1.983ns**，TNS0；未布局hold−.011ns/THS−.171ns/16端点不变。远端PE/array/Direct/MQR4和K=4864完整回归PASS，93.63秒。本项与7.198独立测量，不能把−1692和−4517相加当作实际联合收益；合并后须再次OOC及全核综合。证据`.work/matrix_group_predicate_20261009/{candidate_mv_ooc,mv_tests.json}`。


### 7.200  全 SoC 默认入口切换为100MHz部署目标（2026-10-09）

按照当前优先级，`soc/vivado/Makefile`及公共时钟函数的默认值从120MHz改为100MHz；默认BUILD_DIR包含频率，防止把10ns结果放到120MHz命名的目录。显式120MHz仍使用历史8.333ns。约束仍在综合前应用，CPU/SoC RTL、缓存容量、通用NPU配置、硬件资源和面积/存储门禁不变。远端配置与资源/hold门禁回归`SOC_FPGA_ACCEPTANCE_TEST_PASS`。这是入口配置修正，不是面积或时序通过记录。

含7.198/7.199的冻结源identity `2785a25c0dd3873b2cd35ae1c3de3e01f978b8c3a7de313c47e30243a4a09a0e` 已启动远端全SoC `.work/soc_fpga_100mhz_resultshare_20261009/launch.log`；联合Matrix功能回归PASS（78.69秒），联合OOC及全核结果尚未完成。旧AreaOptimized_medium全核源不含这些修改，已标记superseded并停止；仍CPU活跃，不以运行时间推断卡死或时序失败。

额外使用7.196的原始post_synth checkpoint分别试`opt_design -directive ExploreArea/ExploreSequentialArea`，证据`.work/soc_netlist_area_20261009/`。AMD Vivado2024.2官方定义分别为逻辑面积重综合、顺序面积重综合；两版均保留原10ns约束并单独记录输入DCP SHA及源identity，不能包装为当前联合源的结果。[官方命令说明](https://docs.amd.com/r/2024.2-English/ug835-vivado-tcl-commands/opt_design)。最终是否采用取决于实际资源、全核setup/hold与完整功能，不预先声称可部署。


### 7.201  联合 Matrix OOC 与最新全核实测（2026-10-09）

7.198/7.199合并后的完整通用Matrix/Vector OOC为 **42337 LUT /37686 FF /71 DSP /29.5 BRAM tiles /0 LUTRAM**，相对48014基线实际净减 **5677 LUT（11.82%）**，不能把两个独立实验的下降直接相加。setup **+1.588ns /TNS0**，未布局hold−.011ns/THS−.171ns/16端点；完整PE、context、Direct、MQR4/K=4864回归PASS（78.69秒）。证据远端`.work/matrix_capture_group_combined_20261009/`，其对应全核仍在综合。

另一个不含上述两项的全核冻结源 `5afb292dabdc519c6f64a78a9107633e5ca84985df5485974dfbdb8f59f3a0e2`（含BRAM映射、PE自动DSP和descriptor输出共享）已完成：**156521 LUT /108595 FF /165 DSP /351 BRAM tiles /4132 LUTRAM**，Matrix/Vector45162、Complex46218，合计91380；setup **−1.531ns /TNS−111.437ns /209失败端点**。这比7.196增加849 LUT，不能将各个OOC收益当成全核收益。仍超器件134600 LUT容量21921，也未达100k面积预算；综合门禁退出2，未进入布局布线。最差路径从Scheduler dispatch_decode_cmd寄存器经过共享inline decoder的profile范围算术进入cmd_admit_static_valid，共20级、11.181ns；CPU/SoC RTL保持冻结。证据远端`.work/soc_fpga_100mhz_bram_dsp_desc_20261009/reports/`。

两项Complex实验判负：移除read请求的无效wdata置零网络，完整normal/+stall回归PASS，但 **45573→45775 LUT（+202）**；显式`synth_design -resource_sharing on`则保持45573 LUT、setup+2.157ns完全不变，未提供资源收益，不合入。MQR4把wide寄存器的两处写口归并成共享data/地址、每列独立FF写使能，功能回归PASS但联合MV **42337→42600 LUT（+263）**，也不合入。证据分别为`.work/complex_read_payload_20261009/`、`.work/complex_resource_share_20261009/`、`.work/matrix_mqr4_wide_write_20261009/`。所有结果均在相同100MHz/0.200ns综合前约束下测量。


### 7.202  MQR4 profile 公共数据选择与每列写使能（2026-10-09）

compact/legacy profile共享两个奇偶归一化payload，16列仅保留固定列写使能。weight multiplier/shift/zero寄存器从主FSM的变量索引写改为独立每列FF；保持复位、成功响应/错误验证、compact尾列和两个profile格式。不增拍、不改变乘数或计算顺序。

以上述42337 LUT联合实现为基线，完整通用Matrix/Vector OOC **41901 LUT（−436） /37669 FF /71 DSP /29.5 BRAM /0 LUTRAM**；setup **+1.588→+2.008ns**，TNS0；未布局hold保持−.011ns/THS−.171ns/16端点。PE/array/context/Direct/MQR4和K=4864完整回归PASS（76.53秒）。证据远端`.work/matrix_mqr4_profile_write_20261009/`。本项尚未全核验证，不把OOC正setup视为部署通过。


### 7.203  Inline AWQ profile 范围验证的有界算术（2026-10-09）

Direct inline的AWQ验证原以32-bit减法/乘法检查profile末端。合法分支已要求K在256..4864且128整除，因此tail group可用7 bit、profile跨度9 bit、末端加法11 bit表示；无效K检查保留并独立合取，不能通过截断把非法K变成合法命令。三个profile布局、参数L1基址、所有descriptor输出和命令字段不变。

远端原版/候选decode miter逐一覆盖所有K=1..16384、三种flag组合、八个profile边界，再加入100000随机完整命令与48-bit基址，**493216组 valid/engine/opcode/2048-bit descriptor完全一致**。输入/输出均登记的同源decode probe（100MHz/.200ns预约束）**2810→2786 LUT（−24） /1110→1116 FF /8 DSP /0 BRAM /0 LUTRAM**，setup **+.289→+1.425ns**，hold两版+.064ns，TNS/THS0。面积收益小，但直接缩短7.201中Scheduler admission关键算术链；仍须当前源全核核验。证据`.work/inline_profile_bounds_20261009/`。


### 7.204  Matrix capture/group 联合修改的全 SoC 收益与否决实验（2026-10-09）

冻结源 `2785a25c0dd3873b2cd35ae1c3de3e01f978b8c3a7de313c47e30243a4a09a0e` 完成100MHz通用全核综合：**148612 LUT /108514 FF /165 DSP /351 BRAM tiles /4132 LUTRAM**；Matrix/Vector **38624**、Complex **45616**，合计 **84240**，L1BUF16645。相对7.201的156521 LUT下降 **7909**；这是全核实测收益，不能用OOC差值代替。仍超A200的134600 LUT **14012**，也未达100k/compute70k/LUTRAM预算。setup **−1.531ns /TNS−200.270ns /835失败端点**，未布局hold−.171ns/THS−2575.345ns/55762端点；综合门禁退出2，未进入布局布线，不能声称100MHz可部署。最差路径仍为Scheduler dispatch_decode_cmd→inline范围检查→cmd_admit_static_valid，11.181ns/20级。本源尚不包含7.202/7.203，新冻结源已另行启动。证据远端`.work/soc_fpga_100mhz_resultshare_20261009/reports/`，本机仅拉取文本报告。

对7.196的旧checkpoint执行面积重综合：ExploreArea **155672→152780 LUT（−2892）**，但WNS−2.589→−3.236ns，TNS−3878.640→−4124.864ns；ExploreSequentialArea **154170 LUT（−1502）**、FF108576→107562，WNS略升至−2.475ns，但TNS恶化至−4063.998ns，失败端点7671→7713。两者均未达到资源/时序要求，当前不采用；不能把旧网表结果包装成当前RTL结果。证据`.work/soc_netlist_area_20261009/`。

L1将普通口alias冲突的全局client-pair行比较改成每bank的已选读写行比较，bank/address/aligned回归PASS，但同约束OOC **15372→15359 LUT仅减13**，setup **−.092→−1.452ns /TNS−.745→−274.155ns**，FF3923→3933，256BRAM/0LUTRAM不变；判负，不合入。证据`.work/l1_alias_selected_rows_20261009/`。面积和时序需同时实测，不能仅凭比较器数量判断优化。


### 7.205  Inline/MQR4 联合源全 SoC：100MHz仍未通过（2026-10-09）

冻结源 `6a03733899994cec2761e905bda8206479889750651656c49c6e9ffffceef98b` 含7.202/7.203，远端Default/threads2、100MHz/.200ns综合前约束、通用完整ISA、1MiB L1、CPU cache/pingpong关闭。全核 **149315 LUT /108477 FF /165 DSP /351 BRAM tiles /4132 LUTRAM**；Matrix/Vector **38241**、Complex **46201**，合计84442，L1BUF17436。相对7.204，Matrix减少383但全核增加703，不把局部收益包装成全核收益。超134600 LUT器件容量14715；100k/compute70k/LUTRAM预算也未通过。

setup **−.967ns /TNS−97.282ns /387失败端点**，相对−1.531ns有所改善；关键路径转为L1 client3 request-head选择→bank arbitration/alias冲突→client2 reserved-count，16级、10.617ns，其中逻辑2.000ns、估计路由8.617ns。未布局hold−.171ns/THS−2568.398ns/56025端点。门禁退出2，未布局布线，仍不满足100MHz部署。证据远端`.work/soc_fpga_100mhz_profilebounds_20261009/reports/`，源清单、命令和退出状态独立保存，本机仅同步文本报告。

### 7.206  Mixed FMA 整数转换阶段有界移位（2026-10-09）

保持FP32、4-lane FP16、整数转浮点、valid/tag/stall/clear和流水级数，仅将转换阶段32-bit integer移位控制与指数差改为其数学范围对应的位宽：INT32右移量1..8用4 bit；INT16 exponent在−31..15、shift在−24..7用signed6 bit；normal左移最多10、subnormal分支最多9，均用4-bit控制。移位前分支判定及RNE sticky/halfway不变，不裁剪数据精度或ISA。

同源完整Complex OOC **45573→45216 LUT（−357） /31437→31475 FF /79 DSP /10 BRAM /878 LUTRAM**。100MHz/.200ns约束下setup **+2.157ns /TNS0**不变，未布局hold−.017ns/THS−.549ns/48端点不变。完整normal/+stall Complex回归两版PASS；20000-cycle FP32/FP16/整数模式、随机clear/stall miter PASS；随后穷举 **65536种INT16位模式×32种fraction_bits**，baseline与候选输出/tag/握手逐拍完全一致（另含此前随机序列）。不增加计算延时或减少并行度。证据远端`.work/complex_fma_convert_bounds_20261009/{candidate_ooc,exhaustive.json,exhaustive.log,miter.json,candidate_test.json}`。全核收益尚待联合源复核。

### 7.207  否决及保留的面积实验（2026-10-09）

MQR4 partial寄存器写口从FSM拆成每列固定使能，Matrix完整回归PASS但 **41901→41930 LUT（+29）**，不合入；首次因冻结源缺少context文件退出，补齐同源文件后重跑，保留初次工具失败日志。证据`.work/matrix_mqr4_partial_write_20261009/`。QMUL centered operand缩为16 bit的实验normal/+stall PASS，但Complex **45573→45666 LUT（+93），DSP79→75**，重复确认7.188的负结果，不采用。证据`.work/complex_qmul_operand_width_20261009/`。

Complex量化两lane减为一lane虽完整normal/+stall PASS，**45573→44843 LUT（−730），FF31437→31189，DSP79→72**，但256元素QADD-INT8 **1199→1583 cycles**、QMUL-INT8 **559→687**、INT32→INT8 requant **623→751**。节省不足以抵消吞吐损失，当前保留两lane，不以功能PASS代替性能等价。证据`.work/complex_quant_single_lane_20261009/`。

L1每bank 64-bit byte-enable RAM改为八个独立byte RAM，bank/address/aligned功能回归PASS；OOC **15372→15149 LUT（−223）**、FF3923→3918、256BRAM/0LUTRAM不变，但setup **−.092→−.114ns**、TNS−.745→−1.091ns，未改善当前关键时序，暂不合入。仅增加RAM_DECOMP=area则面积、时序完全不变。证据`.work/l1_byte_memory_mapping_20261009/`。上述均为独立OOC，不直接从全SoC面积扣减。


### 7.208  L1请求元数据在入口预解码（2026-10-09）

普通请求进入两entry队列时，一同保存已验证status和one-hot bank mask；bank仲裁读取队列中的元数据，避免每个bank重复对request-head之后的地址做范围/对齐/相等比较。request row/payload、1MiB容量、16个1R1W bank、仲裁公平性、错误优先级、队列credit和读响应延时均不变。非法地址仍先报alignment再报range，预解码使用完整21-bit输入，不能通过截断合法化。

同源100MHz/.200ns L1 OOC **15372→14983 LUT（−389） /256 BRAM /0 LUTRAM**，另有402 SRL计入utilization的LUT-as-memory；setup **−.092→−.053ns**、失败端点21→16，但TNS−.745→−.844ns，仍需全核核验，不能称时序闭合。hold−.002ns/THS−.015ns/6端点不变。bank并发/同bank冲突/随机backpressure/非法地址、generic和64B-aligned panel地址完整回归PASS（27.77秒）。证据远端`.work/l1_predecoded_request_20261009/`。

其他L1候选均不合入：ring-head改成固定head/tail虽回归PASS，面积仅 **15372→15331（−41）**，setup恶化到−.734ns/TNS−503.990ns；8192-row bank分成两个4096-row RAM后，完整bank 8192行与100000随机读写/byte-enable miter及panel回归PASS，但面积 **15617（+245）**、setup−.153ns/TNS−2.200ns。证据`.work/l1_head_tail_20261009/`及`.work/l1_bram_depth_partition_20261009/`。RAM写法需以综合与时序实测决定，不能仅因减少选择器推断收益。

### 7.209  综合候选复核：无收益修改不合入（2026-10-09）

以7.208的14983 LUT L1为基线，RR索引改成thermometer仲裁掩码虽bank/address回归PASS，却变成 **15124 LUT（+141）**、setup **−.249ns /TNS−6.769ns /35端点**，不采用。8192-row RAM采用RAM_DECOMP=power则 **18625 LUT（相对原15372增加3253）**，setup仅改善到−.032ns；同样不采用。证据`.work/l1_rr_mask_20261009/`、`.work/l1_byte_memory_mapping_20261009/`。

QACT查表的9路同步BRAM候选保留完整256-entry、byte更新和row preload，并增加一拍vector响应流水。首版额外scalar WAIT状态 **45573→45977 LUT（+404）**，setup+2.157→+1.285ns。去掉WAIT、直接取operand响应时，曾误接metadata响应而非缓存后的operand，完整回归发现lookup错误；修正为datapath的实际source_response_element后，normal/+stall和随机9-port查表miter通过，但仍为 **45888 LUT（+315） /31489 FF /79 DSP /14.5 BRAM /446 LUTRAM**，setup+2.157ns不变，未布局hold−.041ns/THS−.708ns。功能修正不能掩盖面积增加；这些候选均不进入主RTL。证据`.work/complex_qact_{sync,response,operand}_bram_20261009/`。

在7.206的45216 LUT基线上，再收窄FMA round阶段指数控制，200000-cycle随机miter和完整Complex回归PASS，但 **45643 LUT（+427）**，不采用。显式指定Complex controller/math_seq和Matrix Direct/MQR4 controller的sequential FSM encoding后，完整回归PASS，但各自OOC资源及时序与基线完全相同：Complex45216、Matrix41901 LUT；工具原来已采用相应编码，不能把增加属性当作优化成果。证据`.work/complex_fma_round_bounds_20261009/`、`.work/complex_dense_fsm_20261009/`、`.work/matrix_dense_fsm_20261009/`。

### 7.210  全核层级归属与描述符存储实验（2026-10-09）

7.205的重建层级网表中，L1 bank[0]含有来自Direct datapath的`accum_load_data_q`选择逻辑，查询可见LUT2/3/4/5/6、CARRY4以及16 RAMB36；这些逻辑的层级归属受flatten/rebuild影响，不能把bank的全部LUT解释成纯BRAM外置控制，也不能直接与独立bank/OOC差值相加。全核总LUT仍是面积验收依据。证据`.work/l1_netlist_mapping_20261009/counts.txt`。

Scheduler描述符存储候选保持完整2048-bit descriptor，改为8×256-bit BRAM字、显式write/read ready和read done；普通inline命令不等待descriptor读取，外部descriptor在数据组装完成后才进入decode。独立测试覆盖所有task slot、随机payload、调用方立即改变输入、读写中途clear；external descriptor→scheduler→Matrix decode集成原版/候选PASS，现有inline/prefetch/双Matrix/1、3、5-slot测试亦通过。一个force双ACK的join/fence断言在原版和候选均失败，另两次集成工具失败分别因初版冻结清单漏loader以及重试脚本引号丢失，均保留失败日志，补齐源文件后集成通过；不能跳过或掩盖基线问题。

同源100MHz/.200ns预约束的Scheduler OOC **8276→8354 LUT（+78） /12025→16143 FF /32.5→8 BRAM /656 LUTRAM /8 DSP**，setup **+.751→+.775ns /TNS0**、hold+.055ns不变。OOC原版宽descriptor实际映射28.5 BRAM，而7.205的全核因总体BRAM压力映射1348 LUTRAM（整个Scheduler共2144 LUTRAM），故本实验主要是限制BRAM需求、避免全核spill，尚不能宣称全核正向面积收益。候选仍只保存在隔离实验源中；主RTL不因OOC省BRAM而自动改动。证据`.work/scheduler_desc_chunk_bram_20261009/`。

已冻结含7.206/7.208的304份源文件，identity `e21471b4be666a97e3e5c45e83438adcb644a735ed8632093d23844c2306364c`，在远端启动Default、threads2的100MHz通用全SoC综合，沿用1MiB L1、完整ISA、CPU cache/pingpong关闭及原资源门禁。路径`.work/soc_fpga_100mhz_joint_current_20261009/`。此前AreaOptimized_medium探索在同一综合阶段运行超过3小时，已取消并保留独立cancel_status，不能据此推断时序数值。当前完成的最新全核结果仍是7.205的149315 LUT、setup−.967ns，尚未部署通过。


### 7.211  Complex 结果缓冲的固定 lane 写使能（2026-10-09）

混合 FMA stream 保留四个 resident slot、两组64-bit结果、FP32/FP16/定点转换、stall/tag/clear和原流水拍数。将变量slot/变量part-select的结果写入拆成固定slot/word/16-bit lane使能，饱和与符号处理仍共用一个组合数据源；quant pack与FMA同拍时保持原quant写优先级。payload不新增reset，控制状态继续按原规则复位，不减少并行计算单元。

以7.206的45216 LUT为基线，同源100MHz/.200ns完整Complex OOC **44680 LUT（−536） /31452 FF /79 DSP /10 BRAM /878 LUTRAM**；setup **+2.157ns /TNS0**、未布局hold **−.017ns /THS−.549ns /48端点**与原版一致。完整normal/+stall两版功能回归PASS（37.86秒），覆盖FMA、整数转换、定点输出、非线性与归约，打印的运算周期相同。证据远端`.work/complex_result_fixed_writes_20261009/`；不以OOC结果推算全核面积或宣称布局布线通过。

### 7.212  Matrix 累加器初值共用行选择（2026-10-09）

Direct datapath将4×4、2×8、1×16三种拓扑的累加器初值选择统一为四组64-bit行选择及固定列拆分，避免在每lane重复大MUX、符号扩展和mask数据门控。load mask、context映射及写握手保持不变；mask为0的数据允许非零，但阵列/PE写使能仍由mask屏蔽。1024-bit payload改为仅握手写入的无reset寄存器，active/control寄存器保持复位，未valid的数据不能进入PE。

以7.202的41901 LUT为基线，同源100MHz/.200ns通用Matrix/Vector OOC **41780 LUT（−121） /37418 FF（−251） /71 DSP /29.5 BRAM /0 LUTRAM**；setup **+2.008→+1.712ns /TNS0**，仍有正裕量，未布局hold **−.011ns /THS−.171ns /16端点**不变。PE/array/context/Direct/MQR4及K=4864完整功能回归PASS（56.04秒），阵列规模与流水拍数不变。初版文本替换误删半个if/else而导致elaboration失败，修正后重新完整回归和综合，初次失败日志独立保留。证据远端`.work/matrix_accum_load_rows_20261009/`。本项须与其他已提交修改一起复核全SoC100MHz。

### 7.213  三组全 SoC 100MHz 实测：局部收益不能替代部署验收（2026-10-09）

三组均为 xc7a200tfbg484-3、Default/maxThreads=2、综合前10ns/.200ns约束、完整通用ISA、1MiB L1、CPU cache/pingpong关闭；未修改CPU/SoC RTL。资源门禁均退出2，未进入布局布线。

| 冻结源 | 全核 LUT | Matrix/Vector | Complex | 二者合计 | FF | DSP | BRAM36等价 | LUTRAM | setup WNS/TNS (ns) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 含7.206/7.208，7.211前 | 148161 | 38105 | 45811 | 83916 | 108644 | 165 | 351 | 4132 | −.102 / −18.670 |
| 上行加descriptor分块BRAM候选 | 146718 | 37746 | 45861 | 83607 | 110586 | 165 | 359 | 2528 | −1.258 / −398.179 |
| 主仓库b63163e，含7.211/7.212 | 146975 | 38603 | 44807 | 83410 | 108421 | 165 | 351 | 4132 | −2.026 / −672.068 |

对应源identity依次为 `e21471b4be666a97e3e5c45e83438adcb644a735ed8632093d23844c2306364c`、`c211a43a88b7b9c3d03cc01d6d6482a9f846239f0ea05908067c4d9457ff3de7`、`cf6d62d1ba7b9c2022d4dcc1854f3851340b924e68f409cef9ee88adac308e57`。第一组manifest的head/directive元数据沿用旧探索值，实际run.py命令为Default，冻结文件hash对应7.206/7.208；不把它解释为AreaOptimized_medium结果。远端证据目录依次为`.work/soc_fpga_100mhz_joint_current_20261009/`、`.work/soc_fpga_100mhz_desc_bram_20261009/`、`.work/soc_fpga_100mhz_fixed_writes_20261009/`；本机仅下载文本报告。

主仓库版本相对第一组净减1186 LUT，但仍超过器件134600 LUT容量12375、Matrix+Complex的70k预算13410，也未达到100k全核预算和LUTRAM限制。综合后未布局hold分别为−.171ns，THS为−2684.340/−2275.525/−2586.960ns，不能声称hold闭合。描述符候选虽减少1443 LUT和1604 LUTRAM，却增加8 BRAM且setup恶化，仍不合入。

最新主仓库最差路径从Matrix B双缓冲计数经Direct panel response ready，进入L1 bank RR/alias仲裁，最后到普通请求队列计数：19级、11.676ns，其中估计路由9.390ns。当前优先验证利用已有panel RAM输出保持能力切断组合回压；须同时检查真实Matrix流式功能、周期数和全核时序，不能仅凭独立OOC正裕量判断部署通过。

### 7.214  Complex operand固定写使能实验判负（2026-10-09）

在7.211的44680 LUT基线上，进一步将operand slot的L1/FMA变量写入口改为固定slot/word写使能，保留同拍FMA覆盖L1的原优先级及错误状态。normal/+stall基线与候选完整回归PASS，但OOC为45005 LUT（增加325）、31451 FF、79 DSP、10 BRAM、878 LUTRAM，setup+2.157ns与hold不变。修改不进入主RTL。证据远端`.work/complex_operand_fixed_writes_20261009/`。固定索引写法并不保证面积降低，必须以实测决定。

### 7.215  三项没有收益的候选不合入（2026-10-09）

L1普通口bank payload从binary owner选择改成one-hot grant掩码归并，bank/address回归PASS，但OOC **14983→15365 LUT（+382）**，256 BRAM/0 LUTRAM不变，setup **−.053→−.607ns /TNS−241.713ns**；不采用。证据`.work/l1_onehot_bank_payload_20261009/`。

Matrix MQR1输出从2 lane缩为1 lane，修正奇偶列选择后PE/array/context/Direct/MQR4/K=4864回归PASS；OOC **41780→41724 LUT（仅−56） /37418→36892 FF /71→67 DSP**，setup+1.991ns，但MQR1输出发射速率减半。面积节省过小，不采用。MQR4 K=4864的4028总周期、2470 PE窗口、608 issue保持原值不能证明MQR1吞吐等价。证据`.work/matrix_single_requant_lane_20261009/`。

Complex L1请求payload改成精确保持原优先级的one-hot选择，normal/+stall完整回归PASS、运算周期相同，但OOC **44680→44843 LUT（+163） /31449 FF /79 DSP /10 BRAM /878 LUTRAM**，setup+2.157ns不变；不采用。证据`.work/complex_onehot_request_payload_20261009/`。减少表面上的优先MUX不等于减少综合后的LUT。

### 7.216  L1 panel响应释放与下一次RAM读取分拍（2026-10-09）

保持1MiB、16个1R1W bank、普通队列、全部panel格式及RAM输出作为响应缓冲。最后一个panel响应被接受后，下一次RAM读取在随后一拍发起；普通bank冲突保护仅依赖已寄存的capture状态，去掉Matrix panel ready穿过L1 grant/alias到普通请求队列的组合路径。不增加2048-bit缓冲，也不增加存储端口。代价是B-only请求最短间隔1→2拍，双阶段A/B请求2→4拍；不是零代价的时序修复。

bank/generic/aligned panel功能与随机backpressure回归PASS。完整scheduler+Matrix+真实L1的12任务流式对照中，所有结果、prefetch和零dispatch-gap检查通过，窗口 **1029308→1029372周期（+64，约0.0062%）**，L1读74752/写1024不变。原版和候选均触发仓库现有1010000周期上限，原始失败日志保留；隔离诊断仅把这一个性能断言改成报表以收集其余指标，未修改主仓库测试门禁，不能宣称整个性能回归PASS。首次GCC15 O3编译大型生成函数超过40分钟后取消并保存状态；重新用output-split-cfuncs=500切分生成函数，仍用O3，构建及运行18–19秒完成。

独立L1 OOC **14983→15003 LUT（+20）**、256BRAM/0LUTRAM，setup−.053→−.162ns；全SoC同源实测则 **146975→146041 LUT（−934） /108368 FF /165 DSP /351 BRAM36等价 /4132 LUTRAM**，Matrix38512、Complex44347，合计82859。100MHz setup **−2.026→−.116ns /TNS−672.068→−3.580ns /失败端点1256→38**，最差路径变成L1 request地址经alias/grant到另一client request计数（14级、9.766ns）。未布局hold−.171ns/THS−2682.611ns/55975端点。资源门禁退出2、未布局布线，仍超134600 LUT器件容量11441及其他预算，不能宣称部署通过。

本项作为面积和全核时序的正向中间修改合入；双阶段读取吞吐限制须继续在Direct工作负载中核验，不以旧stream测试的极小差值代替所有模型的性能验收。源identity `8531b5588e81bbe86f5f89d782589a2fa52431e59d18d56d136978406502a180`，远端`.work/soc_fpga_100mhz_panel_boundary_20261009/`、`.work/l1_panel_backpressure_boundary_20261009/`，本机同步文本报告及诊断日志。

### 7.217  Complex operand以规范BRAM保存，RAM输出直接作为请求寄存器（2026-10-09）

保持四个resident slot、全部FP16/FP32/定点输入输出和原有共享FMA。将4×6×64-bit operand寄存器阵列改为六个64-bit×4行的`npu_sync_sdp_ram`，每个bank只有一个同步读口和一个同步写口，不使用大LUTRAM。L1返回与输入转换返回共享写口：发生转换写入时仅暂停普通读响应，写完成响应仍可通过。RAM读输出和同步保留的phase/slot tag组成FMA请求，在原请求被接受时允许读取下一slot，避免再复制384-bit payload或增加一层固定流水延时。valid/reset/任务边界保护未初始化RAM，payload不复位。

第一版加独立read-pending/request复制级，OOC **44680→43248 LUT（−1432）**，但正常长FP32 FMA3860→3988、定点转换3464→3602周期，未采用。最终直接使用RAM输出版OOC **43196 LUT（相对7.211减1484，约3.32%） /29533 FF（减1919） /79 DSP /16 BRAM36等价 /878 LUTRAM**。实际增加6个BRAM36，不能把六个64-bit bank误算成3个BRAM。100MHz/.200ns setup **+2.157ns /TNS0**及未布局hold−.017ns/THS−.549ns/48端点不变。

两版完整normal/+stall回归PASS，功能结果正确。四行×256元素长测试：FP32 FMA正常3860→3860、stall4130→4130；FP16 ADD正常1190→1190、stall1398→1398；混合定点转换正常3464→3473（+9，约0.26%）、stall3667→3668（+1）。因此只宣称FMA/ADD周期等价，转换写口冲突有已测的小幅代价；不把OOC setup正裕量解释成全SoC/布局布线时序通过。

最终实现合入主仓库。证据远端`.work/complex_operand_bram_direct_20261009/`，首版`.work/complex_operand_bram_20261009/`；本机仅同步候选源、文本报告和功能日志。新增BRAM对全SoC余量及Scheduler自动映射的影响需要联合综合核验，禁止直接从全核LUT扣减1484后宣称已满足器件容量。

### 7.218  Operand BRAM联合全SoC与四task-slot对照（2026-10-09）

在7.216基础上合入7.217后，主仓库daf2fcf冻结304份源码，identity为`180d70f0417aa47979ebe52f1296c05e1d62c41d2efe3b15cf20862a299889d9`。xc7a200tfbg484-3、Default/maxThreads=2、综合前10ns/.200ns约束、完整通用ISA、1MiB L1及CPU cache/pingpong关闭，与前述全核保持同口径；未修改CPU/SoC RTL。

全SoC **144423 LUT（相对146041减1618，仍比器件134600多9823） /106456 FF /165 DSP /357 BRAM36等价 /4132 LUTRAM**。Matrix/Vector38578、Complex42604，合计81182；L1BUF16424、Scheduler10674（其中2144 LUTRAM）。新增六个operand BRAM后实际为348 RAMB36+18 RAMB18，尚有8 BRAM36等价器件余量，但不能将此余量误认为布局布线已可通过。100MHz setup **−.243ns /TNS−6.904ns /60失败端点**，未布局hold−.171ns/THS−2698.430ns/55784端点。六项门禁失败：器件LUT、全核100k、计算70k、全核LUTRAM2000、计算LUTRAM512、setup；综合退出2，未进入布局布线。Complex的独立OOC节省在全核得到确认，但时序从−.116变为−.243ns，不能宣称时序改善或部署完成。

最差setup路径变为L1 client1响应计数经响应SRL、external descriptor loader握手，到descriptor MIF arbiter的`responses_remaining_q[11]`。共17级、9.929ns，其中逻辑2.726ns、估算路由7.203ns。后续需将晚到的response-ready与响应credit算术解耦，并检查同拍read/write/request/response及错误释放语义，不能靠减少outstanding或插入无验证的轮询规避。

另做隔离4-task-slot全核对照（仅NPU顶层TASK_SLOTS=8→4，不改主RTL），identity`0fd61281238713d79b3b50a0ac03fa0632293a07c1118c095bdce84bdb5a619c`。结果 **144376 LUT（仅减47） /105974 FF /165 DSP /357 BRAM /4132 LUTRAM**，setup **−.760ns /TNS−571.559ns /1092失败端点**，计算两单元合计81396；面积收益不足且时序明显恶化，判负，保留8槽。

补充澄清早期四槽双Matrix测试：原测试将ACK绑0，连续提交六项任务会保留已完成slot并耗尽四槽，不能仅据此判定四槽无法同时执行两任务。隔离测试在每批查询后握手ACK释放slot，并验证ACK后查询not-found，原8槽及4槽均PASS。初版测试未在改变ACK id后等待组合ready稳定，产生两版一致的ACK21超时；已保留初次失败日志，修正测试采样后通过。本澄清不替代上面的全核面积/时序判负，不据此采用四槽。

全核证据远端`.work/soc_fpga_100mhz_operand_bram_joint_20261009/`与`.work/soc_fpga_100mhz_four_task_slots_20261009/`；ACK澄清证据`.work/scheduler_four_slot_ack_20261009/`。本机仅同步文本报告。当前目标仍是全SoC资源合规、100MHz正setup及布局布线setup/hold/DRC闭合，尚未达成。

### 7.219  Complex进度计数器按指令内部上界收窄（2026-10-09）

仅压缩七个模块的内部`progress_q`及其加法器，不改变任何数据算术位宽、resident slot、吞吐、ISA或64-bit软件结果。普通controller每条命令进度由row/column界限决定，分片归约另有跨slice计数，内部用16 bit；FP32/FP16 SUM、FP32 MAC、RoPE和mixed FMA的输入计数器为6-bit rows、9-bit length，即便按每行packed tail向512取整，上界63×512=32256，15 bit足够；RMS+A8的13-bit单行长度最多8191，按group取整最多8192，14 bit足够。所有公开done progress显式零扩展至64 bit，任务开始仍清零，错误不推进。

同源完整Complex OOC：**43196→42583 LUT（−613） /29533→29192 FF（−341） /79 DSP /16 BRAM /878 LUTRAM**，100MHz/.200ns setup **+2.157ns /TNS0**，未布局hold−.017ns/THS−.549ns/48端点与基线相同。基线与候选完整normal/+stall回归均PASS，打印的计算周期相同。候选合入主仓库；不将上述OOC差值直接扣减全SoC资源，也不声称全核setup/hold通过。证据远端与本机文本`.work/complex_bounded_progress_20261009/`。

### 7.220  MIF响应计数算术提前与100MHz关键路径修复候选（2026-10-09）

针对7.218的late response-ready→响应credit carry链，显式提前计算push、push+pop、pop三个计数结果；握手只选择既有结果，不加入新请求周期、响应流水或复制计数状态。三个组合结果保留网边界，避免综合资源共享把晚到的握手重新移入carry chain。READ_OUTSTANDING=8、客户端公平性、DMA独立写回、错误状态/ADDR终止及同时接收新burst和退休旧response完全不变。

同源100MHz/.200ns独立arbiter OOC **219→219 LUT /19→19 FF**，setup **+4.949→+5.464ns**，hold **+.123→+.208ns**。既有完整ownership/fairness/full-duplex测试PASS；另以原RTL为golden，对全部请求/响应输出及credit/owner内部状态进行200000-cycle随机miter，包含backpressure、最大burst长度、任意错误status与周期reset，逐拍一致。原始脚本在未打开design时直接create_clock导致两版一致的工具失败；保留初次日志，改为综合前read_xdc后重新综合通过，不能把脚本修复计作RTL收益。

此项保持面积、改善独立时序后合入，用于下一轮冻结全SoC验证；上述OOC裕量不能证明7.218的整条跨模块路径已经通过。证据远端与本机文本`.work/mif_credit_precompute_20261009/`。

### 7.221  L1容量与A gather隔离实验（2026-10-09）

4-task-slot源上仅把L1综合参数1MiB→512KiB，全SoC得到 **142128 LUT /103883 FF /165 DSP /261 BRAM36等价 /4132 LUTRAM**，setup−.704ns/TNS−7.102ns/35端点，未布局hold−.171ns/THS−2028.894ns。相对相同4-slot的144376只省2248 LUT，仍超器件容量7528；释放96 BRAM36等价没有消除现有LUTRAM。容量变化会要求重做模型内存规划、数据复用和DMA性能验证，且四槽本身已判负，因此本容量候选不采用，主设计继续1MiB。证据`.work/soc_fpga_100mhz_half_l1_experiment_20261009/`。

保持16个1R1W bank、1MiB与compact-A布局的隔离候选，将64B-aligned B/C分支中A的16-word全barrel gather改为四个共享bank选择器、四拍写入既有gather寄存器。B/C整拍处理和任意对齐通用分支不变，不增加payload缓存或存储端口。相同PANEL_BC_64B_ALIGNED=1的OOC **15545→13200 LUT（−2345） /4044→4065 FF /256 BRAM /0 LUTRAM**，setup **+.004→−.049ns /TNS−.780ns /16端点**，未布局hold−.002ns不变。bank、generic/aligned panel地址与随机回压回归PASS，但增加A读取间隔；还没有整体Direct吞吐/全SoC实测，故仅保留实验，不合入生产RTL。证据`.work/l1_serial_a_gather_20261009/`。不能为了省面积把负时序或未知吞吐代价当作部署完成。


### 7.222  MQR4 宽部分和固定列写入及 payload 无复位（2026-10-09）

将 ACCUM commit 与 FINAL 低字读取两个互斥写入口先归并为一个 64-bit payload 和列号，再用16个固定列写使能保存宽部分和，取消数据阵列 reset。控制/valid/state仍复位；每个有效输出列在 first-group ACCUM 或 FINAL 低字读取后才会被消费，非法列不发射。未改变W4 code/zp、宽累加数值合同、一次RNE、ISA、阵列规模或流水拍数。

同源通用 Matrix/Vector、xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2 OOC **41780→41677 LUT（−103） /37418→37402 FF（−16） /71 DSP /29.5 BRAM /0 LUTRAM**。setup **+1.712→+2.048ns /TNS0**；未布局hold **−.011ns /THS−.171ns /16端点**与基线相同。PE seed、array context、Direct、MQR4和K=4864完整回归PASS；长K仍为4028任务周期、2470 PE窗口、608 issue，38 group间隔总和3995周期。

首次候选带一个无效空else，清理后重新完整测试（36.84秒）及综合（632.84秒），上述结果来自最终干净源码。中途一次Vivado139退出发生于远端磁盘耗尽，失败记录单独保存；清理可重建缓存后重跑成功，不把该环境失败视为RTL时序问题。实现合入主仓库，证据`.work/matrix_wide_fixed_storage_20261009/`；OOC改善不能直接换算全SoC节省或替代布局布线验收。

### 7.223  L1 alias 与 Complex QPARAM 固定写入反例（2026-10-09）

在保持1MiB、16个1R1W bank和普通请求公平性的L1隔离实验中，用已选中的reader/writer索引查询行号相等表，OOC **15545→14331 LUT（−1214） /4044→4040 FF /256 BRAM /0 LUTRAM**，但100MHz setup **+.004→−.042ns /TNS−1.157ns /30端点**，因此不合入。直接比较选中请求行号的另一版为14420 LUT、4051 FF，setup−1.472ns/TNS−296.067ns/565端点，判负。三组bank、generic/aligned panel和随机回压测试均通过，只说明功能成立。证据`.work/l1_selected_alias_20261009/`、`.work/l1_selected_row_20261009/`。

随后将每对client的四种队列slot行号关系在入队时缓存，尝试移除grant后的地址比较；100000-cycle原RTL逐拍miter通过（含并发入队、slot复用、普通/panel混合、回压及reset），但OOC **15612 LUT（相对15545增加67） /4125 FF /256 BRAM /0 LUTRAM**，setup−.371ns/TNS−9.400ns/68端点，同样判负。证据`.work/l1_slot_alias_predecode_20261009/`。行号预计算不保证工具能减少最终grant/panel冲突组合锥。

Complex QPARAM 16-word寄存器动态写入改为固定word使能，完整normal/+stall回归PASS；相同冻结当前源码基线为42852 LUT/29153 FF，候选 **43331 LUT（+479） /29165 FF /79 DSP /16 BRAM /878 LUTRAM**，setup **+2.157→+1.872ns**，不合入。证据`.work/complex_qparam_fixed_20261009/`、同源baseline`.work/complex_qact_bram_current_20261009/baseline_ooc/`。后续源码核对发现该实验的远端基线尚未同步主仓库的mixed-FMA bounded-shift实现，不能把其与7.219的269 LUT差异归因于说明注释。该候选与它自己的基线使用同一旧FMA，局部判负有效，但不代表最新主仓库版本；保留原始数字和源文件，禁止跨版本扣减面积。

远端磁盘耗尽同时影响L1、QACT、QPARAM和全SoC任务，失败报告/退出状态存入各实验`space_failure/`；仅清理已结束实验可重建的.Xil和Verilator obj缓存，释放约28.5 GiB，未删除源码、模型、报告或日志。清理清单为`.work/fpga_cleanup_20261009.json`和`.work/fpga_cleanup_old_20261009.json`。中止的旧源AreaOptimized_high任务不作为面积/时序结论，当前全SoC f67a8a5冻结源仍在重跑，资源门禁不放宽。

### 7.224  QACT 查表改为同步 1R1W BRAM（2026-10-09）

保留通用查表的byte写入、32-bit row预装载、九路独立读取及read-first语义。Complex的八个向量读口和一个标量读口各使用一份普通单读单写BRAM；不使用真多端口RAM。同步输出以read-enable保持，向量流增加一个可回压的valid/index级，允许每拍接收一组八字节；标量在源数据响应握手时读取查表，与原SRC0_RSP→COMPUTE拍数匹配。控制/valid复位，RAM payload不复位。公共模块保留默认异步接口以兼容独立小表，生产Complex显式选用同步BRAM。

针对最新主仓库bounded-FMA源进行严格同源对照：除了四个QACT实现文件外，其余HDL hash完全一致。xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2完整Complex OOC **42583→42484 LUT（−99） /29192→29239 FF（+47） /79 DSP /16→20.5 BRAM36等价 /878→446 LUTRAM（−432）**。setup **+2.157ns/TNS0**不变；未布局hold **−.017→−.041ns /THS−.549→−.708ns /48→54端点**，需在布局布线阶段修复，不能称为全时序通过。

基线与候选完整normal/+stall测试均PASS（37.95/42.92秒）。缓存命中的256元素查表正常均为71周期，静态表路径均2926周期；全功能测试包含未命中建表、标量fallback、错误处理、Softmax、Norm与混合FMA。新增10000-cycle九读口随机对照覆盖row/byte写入、读写同址旧值、输出保持和回压，公共异步/同步测试及lint远端通过。面积与LUTRAM收益作为正向修改提交；新增4.5 BRAM必须在整机确认，不能从独立报告推算整机余量。证据`.work/complex_qact_bram_canonical_20261009/`，联合整机在`.work/soc_fpga_100mhz_qact_wide_joint_20261009/`。

本轮同时发现远端项目根目录部分HDL落后于主仓库，已用压缩rsync直接同步225份必要源码（约3.94MB），未传模型或生成物。先前Matrix scale-payload实验混入旧PE等文件的52501 LUT结果作废并保留于`source_mismatch_run/`，不能归因于单项修改。新增`verify_source_pair.py`逐文件SHA-256比较、仅允许声明的精确修改路径，空输入、缺失文件和未声明差异均拒绝；其远端单元测试通过。既有全SoC冻结源经核对没有混入这些旧文件，其报告继续有效。

### 7.225  Bounded progress 与 MIF credit 联合整机仍未闭合（2026-10-09）

7.219与7.220联合冻结源identity为`8e0d60c8eec14ee616a340e556447983afb7f9d4fb920305e18f840ea4f02480`，同样使用xc7a200tfbg484-3、Default/maxThreads=2、综合前10ns/.200ns、完整通用ISA、1MiB L1、CPU cache/pingpong关闭；CPU/SoC RTL没有改变。远端重试2149.40秒完成，全核 **144617 LUT /106103 FF /165 DSP /357 BRAM36等价 /4132 LUTRAM**。相对7.218的144423 LUT增加194，不以Complex独立OOC节省推算整机收益。Matrix/Vector38520、Complex42737、合计81257；L1 16403，Scheduler11299（含2144 LUTRAM）。L1映射512个RAMB18等价、无LUTRAM/存储FF，容量映射正常。

100MHz setup **−1.112ns/TNS−22.933ns/45端点**；未布局hold−.171ns/THS−2583.336ns/56035端点。最差路径现为L1 client2的request地址寄存器，经bank选择、panel/普通请求冲突及RR仲裁到reserved response计数：17级、数据路径10.762ns，其中逻辑2.698ns、估算路由8.064ns。此前descriptor响应credit链不再为最差路径，但这不能证明整机时序已经修复。

整机LUT为器件容量的约107.44%，超过物理容量10017、全核100k预算44617、计算70k预算11257；整机与计算LUTRAM预算也均超标。六项验收失败，综合退出2，没有进入P&R，**100MHz FPGA部署尚未完成**。QACT同步BRAM/MQR4固定写入联合源、L1 selected-alias整机对照和AreaOptimized_medium同源整机对照继续在远端独立运行，不放宽资源/时序门禁。证据`.work/soc_fpga_100mhz_credit_progress_20261009/`，本机保存文本报告及源manifest。

### 7.226  L1 普通请求队列 payload 固定写入且不复位（2026-10-09）

仅修改普通口二项请求队列的地址、64-bit写数据及byte strobe保存方式。控制count/head/tail、bank hit、status与write标记仍复位；payload改为每slot固定写使能的同步寄存器，仅在有效入队时覆盖，不进行reset。所有payload消费由request/completion valid保护，复位后无有效请求时不依赖旧数据。容量、bank数量、1R1W BRAM、panel通路、公平仲裁、请求/响应credit与逐拍握手均不改变；不增加流水级、不改变吞吐。

同源1MiB、16bank、PANEL_BC_64B_ALIGNED=1、xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2 L1 OOC **15545→14681 LUT（−864，约5.56%） /4044→4045 FF（+1） /256 BRAM36 /0 DSP /0 LUTRAM**；报告的402 LUT-as-memory全部为SRL，没有新增分布式RAM。setup **+.004→+.031ns /TNS0**，未布局hold−.002ns/THS−.015ns/6端点相同。

bank parallel、通用/64B-aligned panel地址与随机回压回归PASS（37.14秒）；100000-cycle基线/候选miter逐拍比对所有ready、valid、写挂起、idle及有效数据/status，包含并发入队、slot复用、普通/panel冲突、byte write、周期reset，PASS（18.46秒）。该改动作为面积和独立setup正向结果合入；独立+.031ns并不代表全SoC或P&R闭合，整机需重新冻结综合。证据`.work/l1_payload_noreset_20261009/`。

### 7.227  OOC 100MHz 约束统一与综合策略对照（2026-10-09）

公共Matrix/Vector、Complex OOC入口原先固定8.333ns/.235ns，100MHz隔离实验需另外生成TCL，容易混淆口径。本轮改用公共`npu_ooc_config.tcl`，默认100MHz/10ns/.200ns，并支持`TARGET_CLK_MHZ`、`CLOCK_UNCERTAINTY_NS`及`SYNTH_DIRECTIVE`环境变量。实际配置写入configuration，XDC仍在synth_design前读取；旧位置参数保持兼容、通用ISA默认不裁剪。远端Tcl回归通过，验证默认/120MHz/AreaOptimized_high、非法数值/策略拒绝，并通过模拟Vivado命令检查两个生产入口真实使用正确XDC和directive。只修改综合脚本，未改CPU/SoC RTL。

当前通用Matrix/Vector的AreaOptimized_high隔离OOC为 **39089 LUT /36809 FF /71 DSP /29.5 BRAM /0 LUTRAM**，100MHz setup **+.892ns/TNS0**，未布局hold−.011ns/THS−.171ns/16端点；1257.57秒完成。该数字是综合策略实验，仍需与最新Default严格同源核对及整机验证，不能直接把差值当作RTL或整机收益。Complex的同策略OOC及整机AreaOptimized_medium还在运行，未将策略强制设为全核默认。证据`.work/compute_area_high_100mhz_20261009/`。

QACT BRAM/MQR4固定宽写联合整机identity`3c6d1900e6258c82130eb68fcb482c30c6e53a477f2c72353083808bfcfed2d3`已完成：**144267 LUT /106110 FF /165 DSP /361.5 BRAM36等价 /3700 LUTRAM**，Matrix38659、Complex41913、合计80572；计算LUTRAM **32+446=478≤512**，该门禁首次通过。100MHz setup **−1.266ns/TNS−16.977ns/294端点**，未布局hold−.171ns/THS−2523.600ns/54726端点。新增4.5 BRAM在整机得到确认，器件只余3.5 BRAM36等价。其余器件LUT、100k全核、70k计算、全核LUTRAM2000和setup五项门禁仍失败，未P&R，不能宣称部署完成。证据`.work/soc_fpga_100mhz_qact_wide_joint_20261009/`。7.226的新L1 payload已冻结至`.work/soc_fpga_100mhz_l1_payload_joint_20261009/`，在相同配置下继续联合综合。

### 7.228  MQR4 scale 乘法流水 payload 无复位（2026-10-09）

仅改变PIPELINED=1内部magnitude、24-bit multiplier、两个56-bit limb product及88-bit合并乘积的保存方式：移至无reset同步过程，在start/stage-valid有效时覆盖。stage valid、错误/符号流水及所有公开result/status仍复位；PIPELINED=0兼容模式不变。算术、4-stage有效时序、每拍接收、95-bit结果及Q31码本合同不变，不截断数值精度。

严格同源基线仅该文件与候选不同，其余源码SHA一致。通用Matrix/Vector、xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2 OOC **41677→41569 LUT（−108） /37402→37320 FF（−82） /71 DSP /29.5 BRAM /0 LUTRAM**。setup **+2.048→+1.819ns/TNS0**，裕量略下降但仍为正；未布局hold−.011ns/THS−.171ns/16端点不变。基线608.93秒、候选538.30秒完成。

完整PE seed、array context、Direct、MQR4、scale stream、accum pipeline及长K=4864回归PASS（87.00秒）；另以原RTL为golden，对PIPELINED=0/1进行100000-cycle随机miter，含reset/连续start/忙态start、signed64极值、非法multiplier及narrow错误，所有公开握手和有效结果逐拍一致（2.93秒）。作为正向面积优化合入主仓库，整机仍需核验；不能以该OOC的正setup替代全核或布局布线验收。原52501 LUT实验混入旧源的反例保留且作废，见7.224。证据`.work/matrix_scale_payload_pipeline_20261009/`。

### 7.229  最新 L1 联合整机与吞吐/计数器反例（2026-10-09）

7.226的无复位L1 request payload加入7.227的QACT/MQR4联合源，冻结identity为`04aa4a1cd7a984918d12ba2432b9aacbfacbc651b7eb10bd2c1f0c9a5b7a5d1e`；尚不含7.228的scale pipeline修改。xc7a200tfbg484-3、100MHz/10ns/.200ns、Default/maxThreads=2、完整通用ISA、1MiB/16bank、CPU cache/pingpong关闭，1694.47秒完成。全核 **144293 LUT /106108 FF /165 DSP /361.5 BRAM36等价 /3700 LUTRAM**，Matrix/Vector38630、Complex41926、合计80556；L1 16411，Scheduler11278（2144 LUTRAM）。计算LUTRAM仍为478，L1仍为256 BRAM且无LUTRAM或存储FF。

相对同源前一版144267，全核增加26 LUT，不能把独立L1节省864直接换算成全核收益。100MHz setup为 **−.238ns/TNS−48.008ns/312端点**，未布局hold−.171ns/THS−2518.709ns/54631端点。最差路径转到DMA opcode→datapath地址边界判断→controller状态：30级（14 CARRY4），数据路径9.888ns，其中逻辑4.278、估算路由5.610ns。最差setup有所改善但负端点增加，且资源/预算仍失败，退出2，没有进入P&R。报告`.work/soc_fpga_100mhz_l1_payload_joint_20261009/reports/`；本机保存文本报告，部署未完成。

L1 selected-alias整机隔离对照identity`f58d9f2888d0eff51d7c96383a1d29b404ee4e3b590c2cceedbd0d2e20a15be2`为 **143863 LUT /106132 FF /165 DSP /361.5 BRAM /3700 LUTRAM**，Matrix38565、Complex41929、L1 16034，setup−.151ns/TNS−4.616ns/34端点；最差仍为L1请求地址→响应credit/队列计数。它降低面积但未把OOC或整机setup转正，因此selected-alias没有合入。证据`.work/soc_fpga_100mhz_selected_alias_20261009/`。

在7.226的Main L1上同时采用selected-alias与2-bit计数器布尔真值表（取代加减和CE）后，100000-cycle逐拍miter及bank/generic/aligned panel回归PASS；但OOC **14681→14987 LUT（+306） /4045→4052 FF /256 BRAM /0 LUTRAM**，setup **+.031→−.583ns/TNS−12.771ns/58端点**。布尔写法没有得到预期的映射，明确判负，不合入。证据`.work/l1_boolean_counts_20261009/`。

Complex保留共享物理FMA、所有ISA及普通1R1W operand BRAM，仅把mixed stream驻留槽4→2，严格同源OOC **42484→41367 LUT（−1117） /29239→28776 FF /79 DSP /20.5 BRAM /446 LUTRAM**，setup **+2.157→+2.144ns**。完整normal/+stall回归通过，但长流FP32 FMA **3860→7690周期**、FP16 **1190→2252周期**、转换 **3473→6865周期**，收益不足以补偿接近翻倍的任务耗时，因此不采用。证据`.work/complex_two_slot_bram_20261009/`。两个逻辑FMA入口本来就共享一个物理mixed FMA，不能误把逻辑端口当成两个可删除的浮点核。

### 7.230  DMA 边界判断组合锥拆分与 L1 BRAM 排列反例（2026-10-09）

针对7.229整机最差DMA路径，将任务恒定的源/目的region end在原有ST_CHECK拍保存，后续REGION_CHECK、PREP和burst stream读取已保存边界，不增加控制状态或搬运周期。元素末地址判断改为八字节边界分解：令地址为8a+l、终点为8e+r，条件等价于8(e−a)+r≥l+bytes。负的高位差不合法；高位差≥2必定容纳最多四字节元素；差为0/1时只比较低四位。避免dtype/byte-mode晚到后先进行全位宽地址加法，再进行全位宽终点比较。48-bit地址空间、终点钳位、零长度、错误/越界状态及普通/fast/indexed搬运语义不变。

严格同源，仅DMA datapath改变。完整DMA OOC、xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2：**7080→7174 LUT（+94） /4278→4375 FF（+97） /0 BRAM /0 DSP /44 LUTRAM**；setup **+.982→+1.267ns/TNS0**，未布局hold−.021ns/THS−1.676ns/108端点不变。该改动是时序修复，不能称为面积收益。拆开两项修改的隔离对照分别为：仅coarse compare **7411 LUT /4274 FF /+.564ns**；仅边界寄存 **7383 LUT /4374 FF /+.905ns**；联合版的映射反而最好，因此合入联合版并重新验证整机。

原版与候选完整DMA回归PASS（24.59/25.37秒）；将原完整engine/datapath与候选接到同一memory响应和ready trace，逐拍比较全部公开握手、有效请求payload、done status/fault/progress及AXI错误，完整回归miter PASS（26.30秒）。64B aligned L1 copy仍为61周期，PACK/SPLIT仍67周期；8192B burst16/burst256仍为3959/3173周期。证据`.work/dma_registered_range_20261009/`及两个隔离版本目录；OOC正setup不代替整机setup或布局布线验收。

保持1MiB/16个普通1R1W bank的L1几何实验：64-bit bank拆成八个独立byte-write RAM，容量/端口/时序行为不变，OOC **14681→14428 LUT（−253） /4045→4044 FF /256 BRAM /0 LUTRAM**，setup **+.031→−.251ns/TNS−2.374ns**；添加`ram_decomp="power"`则为 **17987 LUT（+3306） /4115 FF /256 BRAM /+.002ns**，均不采用。两版bank/generic/aligned panel回归及100000-cycle逐拍miter均PASS，仅代表功能成立。AMD UG901说明该属性改变BRAM排列以降低同时激活存储块的功耗，不能假设它同时降低面积或地址译码延时，参见[RAM_DECOMP官方文档](https://docs.amd.com/r/2024.2-English/ug901-vivado-synthesis/RAM_DECOMP)。证据`.work/l1_byte_bram_geometry_20261009/`、`.work/l1_power_bram_geometry_20261009/`。

另外，panel/gather payload去reset的L1候选为 **14492 LUT /−.051ns/TNS−.846ns**，one-hot bank数据mux候选为 **15956 LUT /−.020ns/TNS−.083ns**。两者完整回归及100000-cycle miter通过，但setup均负，不合入；证据`.work/l1_panel_payload_20261009/`、`.work/l1_onehot_bank_data_20261009/`。继续保留7.226已验收的L1实现，不缩容量、不增加真多端口RAM。

### 7.231  Scheduler 删除重复的完整 descriptor 派发寄存器（2026-10-09）

原task descriptor同步存储的read_data已经保持到下一次task选择；decode_pending有效期间不会开始下一次读取，而各engine紧凑descriptor在decode_pending清除前已经捕获。因而直接使用该稳定RAM reply作为external decode输入，删除第二份2048-bit的dispatch_external_desc寄存器及reset/capture mux。保留原扫描、三阶段decode、任务槽数量、外部/inline指令、所有engine独立派发及任意长度descriptor，不改变任务延迟，也没有省略字段。只有一个parent RTL文件改变。

严格同源actual Scheduler wrapper、TASK_SLOTS=8、完整通用ISA、xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2：**8276→7536 LUT（−740） /12025→9967 FF（−2058） /8 DSP /32.5 BRAM /656 LUTRAM**；setup **+.751→+.777ns/TNS0**，未布局hold **+.055ns/THS0**不变。上述独立BRAM量与全SoC中的资源重映射不同，不能据此直接扣减全核面积或预算。

基线与候选完整inline、join/fence、dispatch prefetch、双Matrix、external descriptor loader集成及1/3/5-task-slot扫描测试均PASS（141.04/171.39秒）。另把原parent作为gold接到相同输入：external集成逐拍比较13个已连接公开输出，inline集成比较54个公开输出，所有ready/valid与有效payload一致，分别PASS（16.94/22.48秒）；任务吞吐/延迟未改变。该正向面积修改合入主仓库，证据`.work/scheduler_desc_alias_20261009/`，下一轮整机重新冻结验证。

join/fence原force双ACK断言在原版和候选均失败，诊断显示count/occupancy已释放，但绑死的AXI控制输入使内部force无法可靠覆盖真实控制过程。隔离bench改为真实AXI QUERY selector=4请求，将response-ready延迟到另一路direct ACK与新任务admission同一拍，再检查相同的两slot释放、rank和occupancy；原版与候选完整join/fence均PASS。第一次新bench把QUERY误写为op0，保留失败状态后改用package的NPU_CTL_QUERY=2；不是通过放松断言掩盖功能问题。原失败和诊断保留在`.work/scheduler_desc64_bram_20261009/`。

Complex五处state寄存器显式sequential encoding的隔离实验 **42484→42477 LUT（−7） /29239→29222 FF /79 DSP /20.5 BRAM /446 LUTRAM**，setup同为 **+2.157ns**。但日志表明默认版本已经对两个实际识别FSM采用sequential，7 LUT不能证明结构性收益；其余三处并未被识别为可重编码FSM，因此不为这一微小映射差异给生产RTL增加无效属性。normal/+stall回归通过，证据`.work/complex_binary_fsm_20261009/`。

### 7.232  DMA/scale 联合整机、descriptor BRAM 与浅 FIFO 反例（2026-10-09）

7.228与7.230加入7.229整机冻结源，identity为`de0efb1946b587c8fc799edc20da05255df8ef6c2ba54bdfbf2f9a064405c7b0`，尚不含7.231的Scheduler alias。保持完整generic ISA、1MiB L1、CPU cache/pingpong关闭、xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2。1737.39秒完成，全SoC **145056 LUT /106156 FF /165 DSP /361.5 BRAM36等价 /3700 LUTRAM**；Matrix/Vector39435、Complex41251、合计80686；L1 17037，Scheduler11167（2144 LUTRAM）。比7.229增加763 LUT，不能把OOC面积下降或某个子树下降称为全核收益。

100MHz setup **−.116ns/TNS−3.331ns/34端点**，未布局hold **−.171ns/THS−2499.195ns/54667端点**。最差setup从DMA转为L1 client0 request slot地址到client5 request_count；DMA修改是时序正向，但全核仍未闭合。LUT占器件约107.77%，超物理上限10456；全核100k、计算70k、LUTRAM2000及setup门禁失败，综合退出2，未进入P&R。证据`.work/soc_fpga_100mhz_dma_boundary_joint_20261009/reports/`，已回传文本报告。生产Scheduler alias联合整机和以下descriptor BRAM隔离整机继续远端运行，不能用未完成结果宣称部署达标。

通用descriptor存储实验均保留2048bit/任务、TASK_SLOTS=8及所有字段，将一个宽深度8 RAM改成32个64bit字/任务的标准1R1W BRAM。请求/回复带ready/done，descriptor编解码延后到32字写完和完整读完；inline不使用该RAM。初版额外捕获完整write payload，OOC **9146 LUT /16160 FF /3.5 BRAM /800 LUTRAM /setup+.160ns**；复用parent的admission payload并阻止inline覆盖正在写入的external descriptor后为 **8865 LUT /14097 FF /5 BRAM /656 LUTRAM /+.545ns**；再加入稳定reply alias为 **8913 LUT /12039 FF /5 BRAM /656 LUTRAM /+.545ns**。对照原宽存储为8276/12025/32.5/656/+.751，生产alias版为7536/9967/32.5/656/+.777。串行BRAM虽然节约独立BRAM，却增加外围LUT和descriptor延迟，暂不合入；需核验全核原宽RAM实际映射为1348 LUTRAM时是否获得净收益。

上述BRAM写入/读取/clear/random槽重用1000组测试及inline、external loader集成、双Matrix、prefetch、1/3/5槽扫描均通过；hold+alias版使用真实AXI ACK的八项回归全部PASS（171.57秒）。证据`.work/scheduler_desc64_bram_20261009/`、`scheduler_desc64_hold_20261009/`、`scheduler_desc64_hold_alias_20261009/`。原force ACK断言失效已由真实QUERY selector=4请求替换；对仓库HEAD测试版本独立编译运行PASS（29.76秒），保留同拍双ACK释放、slot状态、rank及occupancy断言，没有降低测试要求。

Matrix A/B depth2 FIFO尝试只在push时shift两个payload、以count选择最老数据；clear/full replacement/CUT_READY语义不变。独立随机queue测试和完整PE/Direct/MQR4回归通过，但同源generic OOC **41569→42738 LUT（+1169） /37320→37224 FF /71 DSP /29.5 BRAM /0 LUTRAM**，setup **+1.819→+2.080ns**，未布局hold−.011相同。存储没有按期望省下LUT，判负不合入。最初独立scoreboard未考虑CUT_READY满队列禁止同拍替换，修正golden ready规则后重新通过，原失败记录保留。证据`.work/matrix_shift_fifo_20261009/`。

L1 round-robin binary指针改为已译码的thermometer tail mask，保持逐拍公平顺序与同bank同row冲突处理，100000-cycle miter及bank/generic/aligned panel测试PASS（15.59/29.11秒）；OOC候选 **15124 LUT /4145 FF /256 BRAM /0 LUTRAM /setup−.249ns/TNS−6.769ns**，对照生产14681/4045/+.031，面积和时序均退化，不采用。证据`.work/l1_rr_mask_20261009/`。

Matrix AreaOptimized_high的已完成报告保留；其后Complex high及全SoC medium约两小时仍无完整报告，主动停止对应已核验PID进程组，释放资源供Default同源整机对照使用。取消原因是工作优先级和周转时间，不据此推断其WNS或面积。取消回执分别为`.work/compute_area_high_100mhz_20261009/cancel_status.json`与`.work/soc_fpga_100mhz_area_medium_current_20261009/cancel_status.json`，保留源码和日志。

### 7.233  共享 FP32/FP16 幅值加减与最新整机差距（2026-10-09）

mixed FMA 的符号相异路径原先分别计算 P−C 和 C−P，同号另算 P+C，再选择结果。本轮先比较幅值并选 major/minor，用 `major + (minor XOR subtract-mask) + subtract` 实现统一加减；FP32 的 54-bit 加减器与 FP16 lane0 的 28-bit 加减复用，其余三条 FP16 lane 各自保留。所有精度模式、特殊值、subnormal、RNE、INT32输入转换、tag、stall/clear/reset及原流水延迟不变，仍可每拍接收一项。没有删减通用指令或减少物理 FP16 lane。

严格同源仅 `npu_mixed_fma_pipeline.sv` 不同。通用 Complex、xc7a200tfbg484-3、100MHz/10ns/.200ns、Default/maxThreads=2：**42484→41874 LUT（−610） /29239→29160 FF（−79） /79 DSP /20.5 BRAM /446 LUTRAM**，setup **+2.157ns/TNS0**、未布局hold **−.041ns/THS−.708ns/54端点**均不变。634.11秒完成。基线/候选完整normal和+stall回归PASS（50.13/62.17秒）；另运行200000-cycle原版/候选public-IO随机miter，包含交替FP32/4×FP16、随机原始浮点bit pattern、INT32与fraction转换、ready背压、clear和重复reset，157913项接收、156186项退休，握手及所有有效结果/tag逐拍一致（10.54秒含构建）。正向面积修改合入主仓库；证据 `.work/complex_shared_ordered_add_20261009/`。独立幅值加减、没有FP32/FP16 lane0共享的候选为42040 LUT，setup同为+2.157ns，因此选择共享版。以往旧源上的类似改写判负不作废；本轮以最新严格同源结果为准，不将层级重映射或OOC差值直接算成全核收益。

7.231 Scheduler alias 加入7.232整机后的冻结identity为 `eb4dbb670aaa9fcc4bda93410543a657ce56eec3250509e5539c4e675fb4027b`。1636.78秒完成，全SoC **144292 LUT /104139 FF /165 DSP /361.5 BRAM /3700 LUTRAM**；Matrix38579、Complex41769、合计80348；L1 16399/256 BRAM/0 LUTRAM，Scheduler11343/2144 LUTRAM。100MHz setup **−.969ns**；最差路径是已有SoC AXI response计数到通用SoC DMA write队列，不修改CPU/SoC RTL。物理LUT溢出、100k全核、70k计算、2000全核LUTRAM、setup五项门禁失败，未进入P&R。证据 `.work/soc_fpga_100mhz_scheduler_alias_joint_20261009/reports/`。

descriptor串行BRAM+alias实验整机identity `873d617dfd3771fdebe797417df510474d97933544eb06d83bad844afc5b7010`，1673.33秒完成：**143523 LUT /104066 FF /165 DSP /364.5 BRAM /2268 LUTRAM**；Matrix37533、Complex41926、合计79459，Scheduler10476/712 LUTRAM。setup **−.437ns**；仍有同样五项门禁失败且BRAM只余0.5个36K等价块。其额外descriptor串行延迟尚不能认定为性能正向，保留实验不合入。证据 `.work/soc_fpga_100mhz_desc64_hold_alias_joint_20261009/`。上述均为未布局综合结果，不能宣称100MHz FPGA部署通过。

本轮其他隔离实验：MQR4 profile字段收紧为23-bit fraction/6-bit shift/4-bit signed zero-point，虽少251 FF，LUT为41629（比41569多60）、setup+1.830ns；Complex qparam固定选择为42601（+117）、setup+2.023ns；对Matrix/Complex强制resource_sharing=on则资源与时序完全不变。均不采用。Matrix result payload去reset、增加初始化mask为43877（+2308）、setup+1.900ns，功能通过但判负。RMS A8源平方及两类gamma乘法复用四个16×16乘法器为42451 LUT/71 DSP（−33 LUT/−8 DSP），但setup **−2.573ns/TNS−378.227ns/380端点**，normal/+stall功能通过仍因时序判负，不合入。对应证据为 `.work/matrix_profile_fields_20261009/`、`complex_qparam_select_20261009/`、`compute_matrix_resource_share_20261009/`、`compute_complex_resource_share_20261009/`、`matrix_tile_valid_payload_20261009/`、`complex_rms_mul_share_20261009/`。

### 7.234  MQR4 宽部分和表的互斥读取共用（2026-10-09）

ACCUM读取已有部分和、TILE_MAX/FINAL对齐、WIDE_LO写回以及FIN_WIDE0高字符号检查处于互斥命令阶段。原RTL对同一个16×64-bit宽表分别按acc列、执行列、writeback列和incoming列建立组合读取。本轮先按状态选择唯一read-column，再由一个64-bit读取结果供给对应消费者；没有减少列数、截断64-bit部分和、改变存储格式或新增执行拍。writeback和高字校验仍使用各自的请求/回复计数，而非共用计数。

严格同源仅 `npu_matrix_mqr4_controller.sv` 不同。通用Matrix/Vector、xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2 OOC **41569→41223 LUT（−346） /37320→37317 FF（−3） /71 DSP /29.5 BRAM /0 LUTRAM**；setup **+1.819→+2.038ns/TNS0**，未布局hold−.011ns/THS−.171ns/16端点不变，511.53秒完成。

PE seed、array context、Direct、MQR4执行/scale stream/accum pipeline和K=4864长group七项回归全部PASS（85.69秒）。再复制原完整Matrix engine，仅令其引用原MQR4 controller，和候选连接相同L1/panel回复，逐拍比较24个已连接公开握手及有效payload；正常、L1背压、FINAL第0/3/15列故障五个场景全部PASS（27.71秒含构建）。部分和、归约、FINAL与故障drain周期均保持原合同，未用静态profile替代通用行为。该正向面积/时序修改合入主仓库，证据 `.work/matrix_mqr4_shared_wide_read_20261009/`。仍需全SoC联合综合和布局布线验收，不能把346 LUT直接从前一整机报告扣除。


### 7.235  Complex FP16 两 lane 复用及完整任务代价（2026-10-09）

在共享mixed FMA的word入口增加通用的两拍FP16组装流水：四个FP16元素按低/高32bit分别送入同一组两条物理lane，tag携带FP32/first-half/last-half标记；first-half暂存，last-half与之组装为原64bit结果。FP32仍每项一次运算、可每拍接收；FP16逻辑word启动间隔由1变2。只消费算术core的低32bit结果，使未使用的两条FP16 lane经综合裁剪。没有改变IEEE特殊值、subnormal、整数输入转换、RNE、结果格式或通用ISA，也没有为模型添加专用配置。输入和结果均服从ready/valid，clear同时清除未完成的半字事务。

严格同源仅 `npu_complex_shared_fma_pipeline.sv` 不同，对照为7.233共享幅值加减版本。xc7a200tfbg484-3、generic完整Complex、10ns/.200ns、Default/maxThreads=2：**41874→40694 LUT（−1180，−2.82%） /29160→27541 FF（−1619） /79→78 DSP /20.5 BRAM /446 LUTRAM**，608.82秒完成。setup **+2.157→+2.147ns/TNS0**；未布局hold **−.041ns/THS−.708ns/54端点**不变。该结果是正向OOC面积折中，不能称为全SoC时序通过。

基线/候选完整normal与+stall测试PASS（40.84/45.19秒）；200000-cycle随机事务序列对照PASS，112654项接收、111457项退休，覆盖交替FP32/FP16、原始浮点bit patterns、fixed integer转换、fraction、backpressure、clear/reset及输出保持。因折叠改变延迟与II，对照比较有序结果/tag及stall稳定性，不声称逐拍延迟相同。证据 `.work/complex_fp16_pair_fold_20261009/`。

完整任务normal测量：在线PV长128的INIT/UPDATE/FINAL仍为59792/60351/648周期；四行×256元素FP32仍3860周期，FP16为1190→1212（+1.85%），转换为3473→3720（+7.11%）。RMS A8 896元素仍1834周期，QADD/QMUL/REQUANT/Argmax/SiLU周期不变。依据面积优先、允许削减硬件的约束采用这一折中；它降低FP16峰值吞吐，不能由上述局部任务推断完整LLM没有性能损失。仍需联合整机资源/时序及实际模型测量。

7.233仅FMA幅值共享加入整机的identity为 `a2323ded11e486be56fd760ae30acc054e800d3f4c108a7345ea040b505bc6d6`，1659.73秒完成：全核 **144331 LUT /104081 FF /165 DSP /361.5 BRAM /3700 LUTRAM**，比原144292增加39，不能将610 LUT的OOC节约算作全核收益。Matrix38524、Complex41558，合计80082；100MHz setup **−.952ns**，物理LUT、100k全核、70k计算、2000全核LUTRAM及setup五项门禁失败，没有进入P&R。证据 `.work/soc_fpga_100mhz_shared_fma_joint_20261009/`。

### 7.236  共享运算联合整机与继续推进 100MHz 部署（2026-10-09）

7.233共享幅值加减与7.234 MQR4互斥读取同时加入严格冻结的通用整机，source identity为`53b10b84fd92ef0b31e84af3a25247693981c9fc629dfbaf44a012192be0fcb8`。xc7a200tfbg484-3、10ns/.200ns、Default/maxThreads=2，完整ISA、1MiB L1、CPU cache/pingpong关闭；1764.43秒完成。全SoC **143701 LUT /104093 FF /165 DSP /361.5 BRAM /3700 LUTRAM**，比仅FMA版144331减少630；Matrix/Vector37985、Complex41518、合计79503；L1 16581 LUT/256 BRAM/0 LUTRAM。setup **−.950ns/TNS−102.536ns/179端点**，未布局hold **−.171ns/THS−2398.521ns/52365端点**。物理LUT、100k全核、70k计算、2000 LUTRAM及setup五项验收失败，未进入P&R。证据`.work/soc_fpga_100mhz_shared_reads_fma_joint_20261009/`。

再加入7.235 FP16两lane折叠，identity为`a3047b10269602e0ac56253e3fe0d10511a0941da2603e623cc2c9515476fb66`，1587.42秒完成：全核 **142955 LUT /102479 FF /164 DSP /361.5 BRAM /3700 LUTRAM**，实际整机减少746 LUT；Matrix38044、Complex40523、合计78567。100MHz setup **−.969ns**，仍有上述五项失败，没有进入P&R。1MiB L1映射校验仍通过512个RAMB18等价块，没有LUTRAM或memory FF。证据`.work/soc_fpga_100mhz_fp16_pair_joint_20261009/`。这些结果证明OOC节约与整机收益不同，不能按子模块差值扣减整机预算，也不能宣称100MHz部署通过。

同源Matrix/Vector只把综合策略从Default改为AreaOptimized_high，**41223→38471 LUT（−2752） /37317→36720 FF /71→74 DSP /29.5 BRAM /0 LUTRAM**，1105.53秒完成；setup **+2.038→+.224ns/TNS0**，未布局hold−.011ns不变。该策略明显压缩面积但减少时序余量，仅保留实验，不能据此修改整机正式策略。证据`.work/compute_matrix_current_high_20261009/`。Complex同策略尚未完成，不依据运行时长猜测面积或时序。

MQR1按shift建立固定overflow表的候选为 **42385 LUT（比41569多816）**，完整七项Matrix测试通过仍因面积判负；scalar requant缩窄96-bit中间表示候选为 **41850 LUT（+281） /37229 FF /setup+2.038ns**，Verilator-only完整Matrix及fallback回归通过，面积判负。后一实验第一次调用的Make目标依赖远端没有安装的Icarus，保留环境失败记录后改为同源Verilator回归，没有跳过算术验证。固定行结果读取候选为 **41472 LUT（−97） /setup+1.324ns**，相比原+1.819ns减少余量，收益不足以采用。证据分别为`.work/matrix_mqr1_overflow_mux_20261009/`、`.work/matrix_scalar_requant96_20261009/`、`.work/matrix_tile_output_mux_20261009/`。

### 7.237  1 MiB L1 的 8/16-bank 通用分片面板与预计算行地址（2026-10-10）

本轮只修改 NPU 的 L1 与顶层默认 bank 数，CPU/SoC RTL 和 1 MiB 容量保持原配置。物理 bank 从默认 16 减为 8，每个 bank 仍为 64-bit 1R1W BRAM、独立字节写使能；保留显式 16-bank 配置。32×64-bit 面板 ABI、字节地址、数据类型、compact-A/B-only 和 C 读写语义不变。8-bank 下将 A/C 的 16 个逻辑 word 以及 INT4 B 的 16 个 word 分成两次 bank-width chunk，INT8 B 只需一次；在请求接收边界寄存两组行地址及 bank-wrap 偏移，仲裁只选择已寄存地址，避免每次 RAM issue 路径追加进位链。没有增加真多端口 RAM 或大 LUT RAM。

同一 xc7a200tfbg484-3、10 ns/.200 ns uncertainty、1 MiB、6-client、完整面板接口下，原 16-bank L1 OOC 为 **14,681 LUT / 4,045 FF / 256 BRAM36 / 0 distributed RAM，WNS +0.031 ns**；8-bank 预计算行地址实现为 **9,215 LUT / 4,402 FF / 256 BRAM36 / 0 distributed RAM / 402 SRL，WNS +0.359 ns、TNS 0**。LUT 减少 **5,466（37.23%）**，FF 增加 357；402 SRL 不能计作 distributed RAM。OOC hold 仍为 −0.002 ns / THS −0.015 ns / 6 endpoints，不能据此宣布完整部署通过。

远端 `-O3` Verilator 验证包含 8/16-bank 的 bank 并行、面板地址、aligned-profile 共六项，全部通过；8-bank 新旧实现及新实现显式 16-bank 与主仓库原 16-bank 各执行 **100,000-cycle 公共接口逐周期等价测试**，覆盖随机停顿、复位、普通/面板冲突、读写/字节 strobe 与别名地址，全部通过。真实 Matrix+L1 的 normal、tail-backpressure、compact-C K=1 在两种 bank 数下均通过。M=1/N=16/K=511 的 64-group 计算窗口两者均为 **257 cycles、PE 利用率 99.6%**；16-bank command=351 cycles，8-bank=367 cycles（+4.56%），compact-C K=1 为 58→60 cycles。该结果只证明此工况计算窗口没有退化，不代表所有形状吞吐不变：未复用 A 的完整 A+B 面板在 8-bank 下需要额外 chunk，bank 争用也会变化，编译器须以物理 bank 数评估分配成本。

原联测 `GROUPS*4` 的上界少计一个末端寄存 drain cycle；原主仓库 L1 同样在严格旧断言下报告 257>256，且新旧 16-bank 公共接口逐周期等价。因此修正两种配置的窗口上界为 `GROUPS*4+1+tail_margin`，同时增加独立 **PE 利用率 ≥95%** 断言，没有放宽数值结果或隐藏性能差异。原失败日志保留在 `.work/l1_16_baseline_check_20261010/` 与 `.work/l1_eight_precomputed_rows_20261009/strict16_bound_*`。正向 OOC/功能证据在 `.work/l1_eight_precomputed_rows_20261009/`，16-bank 等价证据在 `.work/l1_16_precomputed_miter_20261010/`。整机 Default/AreaOptimized_high 使用冻结源代码并行验证中；OOC 收益不能直接相加或替代整体结果。

反例：8-bank RAM issue 时递增行计数器的方案虽得到 WNS +0.552 ns，但随机等价测试在 cycle 41 失败，未合入；手工将 64-bit bank 切为多个 512-row BRAM 子块加 one-hot 读回合并虽通过定向与等价测试，OOC 却为 **19,667 LUT、WNS −0.147 ns**，明显差于上述预计算实现，也未合入。证据分别位于 `.work/l1_eight_row_pipeline_20261009/` 和 `.work/l1_eight_segmented_bram_20261009/`。

### 7.238  全 SoC 8-bank 实测与 4-bank 注册面板流水（2026-10-10）

7.237 的 8-bank 冻结整机已完成，identity `ed24f66c5d3ceb19a562f9df77c06234990e654ddc6a1fc75becce0992a690a5`，1588.23秒：**136,223 LUT / 102,828 FF / 164 DSP / 361.5 BRAM / 3,700 distributed RAM LUT**。相对142,955减少 **6,732 LUT**；Matrix/Vector **37,928**、Complex **40,579**，合计 **78,507**，L1 **10,297 LUT / 256 BRAM / 0 distributed RAM**。100MHz setup **−0.969 ns**，五项验收门禁仍失败，未 P&R。相对 XC7A200T 的134,600物理LUT上限仍多1,623，不能宣称可部署。证据 `.work/soc_fpga_100mhz_l1_eight_joint_20261009/`。同一已综合16-bank FP16折叠整机 DCP 用 `opt_design ExploreWithRemap` 反而得到 **144,170 LUT（+1,215） / 4,034 distributed RAM**，判负不采用；没有修改RTL或时钟约束，证据 `.work/soc_fpga_100mhz_fp16_remap_20261010/`。

在保留1 MiB容量、所有逻辑面板/字节地址/数据类型和4物理PE的前提下，进一步支持 **4/8/16 bank**，默认4 bank。4-bank 的A/C及packed-INT4 B各拆成4个 chunk、每 chunk 含4个64-bit word，行地址在请求捕获时预计算；当前chunk在寄存表中选择行。额外一个完整面板响应寄存器把完成响应从BRAM输出分离，内部非末端chunk可以连续issue，末端通过已登记的响应credit推进，不把下游ready组合反馈到bank仲裁。payload无复位，valid复位；普通响应与最终面板可以同时保持，backpressure不改变已输出数据。没有大LUTRAM，BRAM容量不变。

4-bank 下为缩短行比较→RR→读写冲突→RAM enable的17级路径，在面板chunk issue时保留该bank的两个端口；普通客户端仍可在chunk间执行异行1R1W。**这是明确的面积/时序折中，不能称为所有访存并行能力不变**：该chunk内普通DMA写不能与面板读共享同bank的另一端口，跨单元重叠需借助已有队列/预取窗口。8/16-bank 配置保留原异行读写并行策略。仅加入末端响应寄存而保持同chunk opposite-port并行的候选虽为 **7,166 LUT**，却 **WNS −0.789 ns / TNS −92.104 ns /192端点**，未采用。

选中4-bank实现的通用L1 OOC（同part、10ns/.200ns、threads=2）为 **7,253 LUT /6,653 FF /256 BRAM36 /0 distributed RAM /402 SRL**，setup **+1.094 ns /TNS0**，hold−0.002ns/THS−0.015ns/6端点。对上一8-bank OOC **9,215 LUT /4,402FF /+.359ns** 减少 **1,962 LUT（21.29%）**，FF增加2,251用于响应和分片地址寄存。对原16-bank OOC14681累计减少7428，不能用该OOC差值直接扣减整机面积。

远端O3验证：4/8/16-bank 的bank随机读写、所有面板旋转/数据类型、aligned-profile共九项通过（52.49秒）；新增独立scoreboard对每种配置各执行 **1,000个连续混合宽度面板**，覆盖compact-A/B-only/INT32 C、长响应stall及并发普通读，所有有效word和顺序均通过（16.80秒）。4/8/16分别用6512/7970/5352 cycles；该固定随机负载只用于队列及地址完整性，不是模型性能结论。4-bank实际Matrix+L1的normal/tail/compact-C均通过：M=1/N=16/K=511 normal **371 command cycles /257 PE窗口cycles /99.6%利用率**，tail **372/258/99.2%**，compact-C K=1为62 cycles；对8-bank367/60分别增加4/2 cycles，物理PE数及峰值算力不变。显式16-bank与原主仓库L1的100000-cycle公共IO等价测试通过（17.79秒），16-bank完整Matrix联测另在构建中，不能把未完成构建当作已通过。burst测试先前把B-only错误地与INT32 C组合，导致不合法语义golden失败，保留原日志并修正输入合同；没有降低合法数据或背压检查。

验证证据在 `.work/l1_four_final_20261010/`、`.work/l1_four_final_16miter_20261010/`。生产默认及定向测试切换为4 bank，保留8/16参数；编译器bank分配成本模型须显式使用 `l1_banks=4`，字节存储ABI保持。持久回归入口 `make -C rtl l1-panel-burst-test` 可用；新增测试target独立提交，未纳入工作区既有Makefile修改。冻结全SoC Default和仅加综合retiming选项的两组验证已并行启动，CPU/SoC RTL、cache/pingpong配置、100MHz约束、100k/70k/2000RAM门禁均不变；尚未有完整部署通过结果。

### 7.239  4-bank 整机结果、retiming 反例与实际部署接口阻塞（2026-10-10）

7.238 的冻结整机 Default 已完成，source identity 为 `fcb8c67ce5d402634d972cdc89092743d25393e29da11985137e9a6b270c14aa`，1487.57 秒。xc7a200tfbg484-3、完整 generic ISA、1 MiB L1、CPU cache/pingpong 关闭、10 ns/.200 ns 不变：全 SoC **134,500 LUT /104,309 FF /164 DSP /361.5 BRAM36 等价 /3,700 distributed RAM LUT**。Matrix/Vector **37,794**、Complex **40,509**，合计 **78,303**；L1 **8,626 LUT /256 BRAM36 /0 distributed RAM**。相对8-bank整机136,223减少 **1,723 LUT**，L1子树减少1,671；仅剩100个器件LUT、3.5个BRAM36等价余量，尚未包含板级DDR PHY/MIG，因此不能称为可部署。100MHz setup **WNS −0.969 ns**；100k全SoC、70k计算、2000 distributed RAM及setup四项门禁失败，退出2。证据 `.work/soc_fpga_100mhz_l1_four_joint_20261010/reports/`。

同一RTL只加入 `synth_design -retiming` 的隔离实验为 **134,507 LUT /104,457 FF /164 DSP /361.5 BRAM /3,700 distributed RAM**，Matrix+Complex78,306、WNS **−0.956 ns**，1591.61秒。+.013ns不足以闭合且面积增加7；不修改生产综合策略。该实验的完整source identity为 `71110482693eb70280357d78ee738f04a97adccbce246a11898f1ed5aef1e733`，差异仅工具flow文件，parent RTL identity仍为上述Default。证据 `.work/soc_fpga_100mhz_l1_four_retiming_20261010/`。

为了定位布局是否能改善综合估算时序，对Default原始DCP做独立诊断，没有改变时钟、裁剪逻辑、放宽原面积门禁或宣布验收。`place_design -directive Explore` 在I/O阶段立即失败：**421个外部端口超过fbg484封装285个可用用户I/O**（Place 30-415/30-99）。原因是 `npu_rv64_soc_top` 把内部外接DDR AXI总线作为芯片pad暴露；它是SoC核心接口，不是已完成的XC7A200T板级外壳。现有仓库MIG/引脚文件属于XC7K325T，不能直接当作A200板约束；后续必须使用真实A200板的DDR器件、MIG和引脚配置，把AXI留在芯片内部，再进行完整板级P&R。该诊断没有任何post-route通过结果，原四项门禁仍失败。证据 `.work/soc_fpga_100mhz_l1_four_place_diagnostic_20261010/launch.log`。

7.238 的显式16-bank完整Matrix+L1联测随后完成，normal/tail/compact全部PASS，normal351 command cycles、257 PE窗口cycles、99.6%利用率，compact58 cycles；不再处于构建中。Complex AreaOptimized_high与8-bank整机AreaOptimized_high在超过8小时后仍未给出完整报告，核验PID/进程组后停止并保存 `cancelled_no_result.json`。取消属于实验周转决策，不能据运行时长推断面积或时序。证据分别为 `.work/compute_complex_current_high_20261009/` 和 `.work/soc_fpga_100mhz_l1_eight_high_20261009/`。

对应综合工具流程修正：`SOC_FPGA_SCOPE=soc_core` 默认对完整CPU/NPU核心使用 `synth_design -mode out_of_context`，保留外接DDR AXI逻辑端口但不插入pad buffers；`raw_boundary` 保留原模式用于历史对照。配置/summary明确记录 `board_deployment_accepted=0`，板级MIG成本、引脚与完整board timing/DRC不包含在核心报告中。原100k/70k/2000RAM/setup/hold门禁不变，CPU/SoC RTL没有修改；不得将新OOC模式称为板级部署通过。远端Tcl配置与资源门禁回归PASS，完整冻结核心重综合在 `.work/soc_fpga_100mhz_core_ooc_four_20261010/` 运行中，尚无该模式的完成结果。

### 2026-10-10：四路 FP16 直通候选判负

尝试绕过 `npu_mixed_fma_word_pipeline`，让共享 FMA 核一次接收并输出完整 64-bit、4×FP16 向量。远端连续流回归通过；FP16 256-word 局部任务由 1,219 降到 1,180 cycles（−3.2%），固定转换流由 3,684 降到 3,437（−6.7%），FP32不变。完整 Complex 4×256 FP16任务只由 1,212 降到 1,190 cycles（−1.8%）；强回压由1,402降到1,398拍（−0.3%）。

XC7A200T OOC 的直通候选为 **41,874 LUT /29,160 FF /79 DSP /16 RAMB36+9 RAMB18**，100MHz setup WNS **+2.157ns**；生产两相位折叠基线为 **40,694 LUT /27,541 FF /79 DSP /16 RAMB36+9 RAMB18**，WNS **+2.147ns**。直通方案增加 **1,180 LUT、1,619 FF**，setup仅改善0.010ns，而完整引擎仅有1.8%无回压收益、强回压下只有0.3%，因此撤回生产RTL候选。测试bench保留核心 issue/result/available-slot 及输出间隔计数，用来区分核心能力与外层L1节拍；报告、源哈希和日志位于远端 `.work/complex_fp16_parallel_20261010/ooc/` 与 `.work/complex_fp16_parallel_20261010/`。

### 7.240  Complex 浮点位宽折叠与量化通路复用的吞吐门禁（2026-10-10）

FP16/FP32 共用 FMA 时，若每个对外结果槽只有 32 bit，一个 64-bit 的四元素 FP16 结果必须拆成两个 32-bit 计算相位，再组装为原 64-bit 存储字；不能把“四个 FP16 lane”当成一个 32-bit 结果。生产的 `npu_complex_shared_fma_pipeline` 已按此组织：FP32 每项一拍，FP16 每个逻辑字两拍，first/last tag 和半字暂存保证顺序、反压及 clear 正确。对四行×256 元素任务，FP16 周期由 1,190 增至 1,212（+1.85%）；该同源折叠 OOC 已在7.235记录 **41,874→40,694 LUT（−1,180）**。因此后续编译默认优先沿用张量原生 FP16 dtype，FP32 保持显式精度路径；不通过隐式把 FP32 数据截成 FP16 来获得面积收益。

本轮另做了更激进的量化算术复用候选：让 QADD/QMUL/REQUANT 退出双路 packed Q31 流，改走已有通用标量控制器。候选 Complex OOC 为 **37,505 LUT /24,963 FF /446 LUTRAM /20.5 BRAM36等价**，相对7.235生产折叠基线少约 **3,189 LUT**。完整 Complex normal 与 stall 回归通过；额外96组随机合法参数、共3,072个输出字的逐字 ABI 对照无差异。面积下降是真实的，但吞吐不满足模型任务：256元素 QADD INT8 **1,199→6,797 cycles**、QADD INT16 **1,999→6,861**、QMUL INT8 **559→5,000**、QMUL INT16 **975→5,064**、INT32→INT8 REQUANT **623→4,041**、INT16原位REQUANT **911→4,169**。已有完整 token opcode 账本中 REQUANT/QADD/QMUL 占 Complex 工作量 **91.68%**，故这项会把面积节省换成主路径严重降速，判负撤回，不设为默认；生产仍使用专用双 lane packed Q31 通路。候选和逐字比较证据在远端 `.work/complex_quant_reuse_20261010/`。

SoC核心OOC流程在同一轮复核发现：Vivado 2024.2 对 `-mode out_of_context` 顶层时钟报告要求输入端口设置 `HD.CLK_SRC`，否则无法生成有效 setup 报告。接受脚本已为 `soc_core` scope 加上 A200 对应 `BUFGCTRL_X0Y0` 时钟源，并扩展 Tcl 回归；这只修正综合流程约束，不改 CPU/SoC RTL 或时钟周期。Tcl回归通过，generic NPU、100 MHz、2线程整机重综合已在远端启动，日志 `.work/logs/soc_fpga_100mhz_complex_current_generic_20261010.log`；完成前不声称100 MHz可部署。
### 2026-10-10：Complex读优先候选判负

为压缩混合FMA流控制，试过移除读写轮转状态并固定读优先。连续FP32/FP16任务周期各下降约3.35%，但同源Complex OOC LUT由40,694增至40,777（+83），FF由27,541增至27,548（+7），setup WNS仅改善0.010ns；固定转换任务基本持平。正常与强制回压功能回归通过，但面积目标优先，因此候选撤回，生产RTL保持原实现，不作为正向面积优化提交。

连续流测试bench保留FMA输入接受/结果退休/输出间隔遥测，以区分算术核忙碌与访存供数空窗。它只增加验证可观测性，不改变硬件。对比日志和OOC结果在 `.work/complex_read_priority_20261010/`；Complex总体吞吐与Matrix PE利用率结论见《SoC吞吐木桶效应分析》7.241。

### 2026-10-10：Complex 源请求状态合并候选判负

为精简 Complex 控制器，尝试将三个源操作数各自的 REQ/RSP 状态合并为共享请求/响应状态，并用 2-bit 源索引选择地址、dtype、故障地址及后续阶段。候选只放在 `.work/complex_src_req_merge_20261010/`，生产 RTL 未修改。完整 `complex-throughput` 普通与 `+stall` 回归均通过，覆盖 mixed-FMA 长流和现有运算用例；这不等于真实 L1/DDR 下输出无间隙。

远端 xc7a200tfbg484-3、generic Complex、100MHz/10ns/.200ns、Default/maxThreads=2 OOC 综合完成（约 9 分 50 秒）：候选为 **40,923 LUT /27,565 FF /78 DSP /20.5 BRAM36等价**，基线7.235为 **40,694 LUT /27,541 FF /78 DSP /20.5 BRAM36等价**。全模块增加 **229 LUT、24 FF**；控制器层级从 **8,173 增至8,323 LUT**，共享状态没有减少控制面积，新增索引和地址选择抵消了状态数量下降。setup WNS 从 **+2.147 降至+1.833ns**，TNS仍为0；hold仍为−0.041ns/THS−0.708ns/54端点。候选因此撤回，不合入主 RTL。完整 OOC、source identity 与回归证据在 `.work/complex_src_req_merge_20261010/`，远端综合日志为 `.work/complex_src_req_merge_20261010/current_ooc.log`。

硬件裁剪决策仍以活动窗口为准：现有 M=1、N=16、K=511 矩阵窗口 PE 利用率为99.6%，尾块99.2%；整 token DDR/MIF 请求间空档主要来自没有可发请求，当前证据不能判定 Matrix PE 过量，也不能用删 PE 替代预取和流水调度。算术流水持续接收/退休与外部 L1 每拍都有结果是两个不同指标；后者受结果队列、仲裁和下游 ready 约束，需在同一完整 SoC DDR 仿真窗口统计 output-valid gap、DDR beat、PE available slots 与 overlap 后再做硬件裁剪。

### 2026-10-10：Complex 共享 FMA 请求队列缩深候选判负

尝试将 `npu_complex_shared_fma_pipeline` 两路宽请求队列从每路2项缩为1项，单项含FP16/转换标志、tag及三个64-bit操作数。目的是减少暂存寄存器，同时保留共享FMA一拍接收一个请求的稳态吞吐。远端 `complex-shared-fma-stream`、完整 `complex-throughput` 普通/+stall 回归均通过；FP32、FP16及转换长流的总任务周期和逐项输出与2项基线完全一致，FP16 4×256为1212拍（普通）、1402拍（强回压），FMA核心有效输入均可连续发射。

同源 XC7A200T generic Complex OOC（Vivado 2024.2、Default、100MHz/10ns/.200ns、2 threads）显示：基线 **40,694 LUT /27,541 FF /78 DSP /20.5 BRAM36等价**，候选 **40,894 LUT /27,101 FF /78 DSP /20.5 BRAM36等价**。候选减少440 FF，但增加200 LUT；setup WNS +2.147→+2.157ns，hold最差仍−0.041ns、失败端点54→6、THS −0.708→−0.159ns。因为LUT增加，面积优先目标下撤回候选，生产RTL保持2项队列。候选源SHA-256为`ad5b5c284c80c223eb1774ff8eab43d133a030e333f7987f26ab2b441cb6050b`，基线为`673e46f7d85dbcfe60d08b5b4723db6a42c7582a6a233c1a5c17b0d00d557f79`；回归、A/B OOC与报告保存在远端`.work/complex_req_fifo_depth1_20261010/`及`.work/logs/complex_fma_fifo_depth{1,2}_engine_20261010.log`。

### 2026-10-10：Complex 双请求 FIFO 合并候选因组合环判负

### 2026-10-10：Complex Q31 预移位与乘法分拍

将 QADD 的输入左移从乘法器输入组合路径移到前一拍寄存，再把 Q31 乘积与 QADD/QMUL 的值、multiplier、shift 和 tag 一起送入后续阶段。该修改只增加流水寄存，不改变两lane每拍接收能力、scale/round/saturate 顺序或外部请求 ABI。远端 `complex-throughput` normal 与 `+stall` 全部通过；QADD、QMUL、REQUANT 数值检查通过，FP32/FP16/fixed mixed 长任务仍分别为 3860/1212/3720 cycles（normal）和 4130/1402/3899 cycles（强回压），与基线完全一致。

XC7A200T generic Complex、Vivado 2024.2、Default、10ns/.200ns、2线程的同源 OOC：HEAD 量化基线 **41,228 LUT /27,402 FF /78 DSP /16 RAMB36+9 RAMB18**；候选 **40,694 LUT /27,541 FF /78 DSP /16 RAMB36+9 RAMB18**，减少 **534 LUT（1.30%）**、增加139 FF。setup slack **+1.285→+2.147ns**，hold仍为−0.041ns。OOC Tcl 对两边都发出缺少 `HD.CLK_SRC` 的 warning，因此这些数值只作同条件 A/B，不构成SoC/板级100MHz闭合证明；完整 SoC 综合与部署目标继续单独验收。

候选 SHA-256 `ab7c4dea6cb9ffedd626eadd7d61f6b8fe3a7e7d9bc650f6716ecf39ef0c6be5`，基线量化模块 SHA-256 `f8d73278b455f1370ac76bf76d0370bbb983a31e35499bb67eb679f64b814427`；其余 Complex OOC 源相同。远端日志为 `.work/logs/complex_q31_pipeline_worktree_20261010.log`、`.work/logs/complex_q31_pipeline_candidate_ooc_20261010.log` 和 `.work/logs/complex_q31_pipeline_baseline_ooc_20261010.log`；两套报告位于 `.work/complex_q31_pipeline_worktree_20261010/{candidate_ooc,baseline_ooc}/`。
进一步试验将两路各2项请求FIFO改为单个2项FIFO，并把owner位与请求一起入队，以减少重复队列存储。该输入仲裁根据两路 `valid` 组合选择owner，再把共享 FIFO 的 `ready` 单路返回；在完整 Complex 请求生成链上，这构成 `valid → grant/ready → 请求生成 → valid` 组合环。远端 Verilator 报告 `UNOPTFLAT`，`complex-shared-fma-stream` 在30,000周期内进度为0，`complex-throughput` 也发生完成超时。候选没有进入综合；生产源已恢复到基线 SHA-256 `673e46f7d85dbcfe60d08b5b4723db6a42c7582a6a233c1a5c17b0d00d557f79` 并同步远端。日志 `.work/logs/complex_central_request_fifo_tests_20261010.log`。要继续合并队列，必须先增加不依赖同周期valid的寄存仲裁边界，并验证持续单路请求与双路竞争都能保持一拍一接受；当前候选不满足功能和时序前提。
### 2026-10-10：Complex 结果 FIFO 存储结构候选判负

对两路 87-bit FMA 结果队列比较 `npu_sync_fifo.CIRCULAR_DEPTH2=1` 与默认的 shift-head
实现。两种结构均保持每拍可接收/退休的 ready-valid 合同；远端完整 `complex-throughput`
普通与 `+stall` 回归通过，FP32/FP16/fixed 长流周期不变（普通 3860/1212/3720，回压
4130/1402/3899）。同一修正后的 Complex 源、XC7A200T、100MHz、2线程 OOC 显示 circular
基线为 **40,844 LUT / 27,551 FF**，shift-head 候选为 **41,150 LUT / 27,543 FF**，增加
**306 LUT**；setup WNS 均为 **+2.147ns**。候选 hold 失败端点从6增至51，因此保留 circular
实现。完整报告在 `.work/complex_result_fifo_storage_20261010/{baseline_ooc,candidate_ooc}/`，
测试日志为 `.work/complex_result_fifo_storage_20261010/{baseline_verilator,candidate_verilator}.log`。

同次 OOC 暴露并修正了 Complex 顶层描述符捕获宽度：顶层接口为2048 bit，但内部只保存
`desc_i[1631:0]`，字段解码仍访问高位，导致 Vivado 报 `part-select width could not be resolved`
而无法综合。此次将顶层路由寄存器完整捕获2048 bit，并显式向旧标量控制器传递其1632-bit
子字段。该功能修正不计作面积收益；完整 OOC 与普通/+stall 功能回归使用修正后的同一版本。

### 2026-10-10：FP16 四lane单拍输出的面积/吞吐 A/B

为匹配FP16数据宽度，移除共享FMA前的word adapter，让本来具备四lane FP16运算的核心直接接收/输出64-bit beat。严格同源XC7A200T generic OOC（仅共享FMA模块不同，Vivado 2024.2、Default、100MHz/10ns/.200ns、2线程）测得adapter基线 **40,959 LUT /28,046 FF /78 DSP /20.5 BRAM36等价**，packed候选 **42,734 LUT /29,646 FF /79 DSP /20.5 BRAM36等价**：增加 **1,775 LUT（4.33%）、1,600 FF及1 DSP**。setup WNS相同为+2.157ns、TNS0；hold相同为−0.041ns/54端点。与此同时FP16长流由1145周期降至1081（约5.6%）。该改动满足每拍四个FP16结果的吞吐合同，但面积为负向，不能登记为面积优化收益；当前先保留以满足用户指定的数据位宽匹配/FP16吞吐，后续面积工作应针对四lane共享乘加、规格化与舍入网络继续压缩，并在维持每拍四结果下做等功能A/B。完整报告及RTL哈希在远端 `.work/complex_fp16_packed_{baseline,ooc}_20261010/`；packed源SHA-256为 `310d0d939a8bafe488e6df2290220d0653ce71cc30c72506c257a8d67d02182d`，adapter基线为 `673e46f7d85dbcfe60d08b5b4723db6a42c7582a6a233c1a5c17b0d00d557f79`。

### 2026-10-10：Complex Q31 RNE 移除 64-bit 舍入桶形移位

`npu_complex_quant_stream` 的 RNE 收尾只需 32-bit 商和丢弃位，原实现却把 `{value,32'b0}` 做 64-bit 算术右移。改为 32-bit arithmetic quotient，加上低位 remainder/threshold 判定，按原有负数和正数 tie 规则决定是否加一；输出逐项与旧式完全一致。RTL 直连函数对照覆盖所有 0–31 shift、半值上下邻点及 int32 正负边界，共 3,200 个定向情况和 20,000 个随机值；Complex 完整普通/+stall 回归也通过，量化算子任务周期保持不变。

同源 XC7A200T generic Complex OOC（仅 `npu_complex_quant_stream.sv` 不同，Vivado 2024.2、Default、100MHz/10ns/.200ns、2线程）：旧式 **42,734 LUT /29,646 FF /79 DSP /20.5 BRAM36等价**，候选 **42,656 LUT /29,650 FF /79 DSP /20.5 BRAM36等价**，减少 **78 LUT（0.18%）**，FF增加4；setup WNS均+2.157ns、TNS0，未布局 hold均−0.041ns/54端点。收益小但为实测净LUT下降，保留该等价写法。普通/强回压日志及 RTL 定向测试位于远端 `.work/engine_verilator/complex-throughput/` 和 `.work/quant_round_20261010/rtl_equiv.log`；baseline/candidate OOC分别位于 `.work/quant_round_20261010/ooc/` 与 `candidate_ooc/`。baseline/candidate 量化模块 SHA-256 分别为 `ab7c4dea6cb9ffedd626eadd7d61f6b8fe3a7e7d9bc650f6716ecf39ef0c6be5` 与 `6cac23632f3c1c14f0a05e0f7b1886c512181fd97b9d9a69902a97b6735d6abc`。

### 2026-10-10：移除共享 FMA 的冗余末级结果寄存器

共享 FMA 的舍入结果 `result7_q/tag7_q` 已经是同步寄存值，原设计又复制到 `result8_q/tag8_q` 后才对外握手。将 ready/valid 输出级前移到舍入寄存器，删除重复的64-bit结果、tag和valid寄存器；FMA算术、FP32低32-bit格式、FP16四lane打包、clear及反压语义保持不变，流水仍为 II=1。

远端 `mixed-fma-pipeline`、`complex-shared-fma-stream` 普通/+stall、完整 `complex-throughput` 普通/+stall 回归全部通过。四行×256项 FP16 Mixed FMA 为 **1081→1049 cycles**（普通）、**1106→1058 cycles**（强回压）；连续共享核的 eligible/issue/result 计数相等，保持逐拍计算输出。

同源 XC7A200T generic Complex OOC（Vivado 2024.2、Default、100MHz、2线程，唯一源差异为 `npu_mixed_fma_pipeline.sv`）：**42656→42630 LUT（−26）**、**29650→29560 FF（−90）**，DSP79、BRAM36等价20.5不变；setup WNS均 **+2.157ns**，hold均 **−0.041ns/54端点**。这是独立 OOC 的小幅面积下降，不代表 SoC 或板级时序验收。基线/候选FMA源SHA-256为 `6c00c37ecdccf06c7dda4e80e012cfe6a8b9c32d30d229c21cf4fc5d86fe891e` / `3a816cecf45853e43083c137873cad24cabda33087dd4ca1d5fa785ff794cd5b`。报告、源清单与测试日志位于远端 `.work/complex_fma_layout_20261010/{current_ooc,candidate_ooc,round_stage.log,shared_stream_new.log,throughput_new.log}`。
### 2026-10-10：Complex 混合 FMA 响应 tag FIFO 缩深

Mixed-FMA 读、写客户端分别最多承受 L1 已准入但尚未退休的五个事务：三个 L1 response credit 加两个排队请求。将两条 25-bit response-tag FIFO 从深度16缩到8，保留可覆盖五项的余量；请求 FIFO、读写并行接口、FMA 数量和数据格式不变。普通与强回压下 standalone Mixed-FMA 流、完整 Complex engine 回归均通过；FP32/FP16/fixed 长流周期不变，读写同拍握手仍有1320拍（强回压901拍）。

严格同源 XC7A200T generic Complex OOC（Vivado 2024.2、Default、100MHz/10ns/.200ns、2线程，仅该 Mixed-FMA RTL 文件不同）显示深度16基线 **42,630 LUT /29,560 FF**，深度8候选 **42,269 LUT /29,171 FF**：减少 **361 LUT、389 FF**，DSP79与 BRAM16+9 不变。setup WNS 均 **+2.157ns、TNS 0**；未布局 hold WHS 均 **−0.041ns**，THS −0.708→−0.688ns、失败端点54→46。因而保留深度8配置；这只是 Complex OOC 收益，不代表 SoC 全局面积或布局布线时序通过。

OOC 其他输入 SHA-256 清单逐项相同。候选 `npu_complex_mixed_fma_stream.sv` SHA-256 为 `b54fe831f2a9115b5e1b3ece0f14058bf3656853c156859d59a50113a3fd5fd2`；报告与基线、候选源清单保存在远端 `.work/complex_tag_fifo_20261010/{baseline_ooc,candidate_fifo8_ooc}/`。矩阵 M=1/N=16/K=1024 的 Verilator PE steady utilization 为99.9%，当前没有删减矩阵 PE 的证据；Complex 算术核在有效输入窗口 issue/eligible/result 相等，任务级输出间隔仍受 L1 供数节奏影响。

### 2026-10-10：Matrix requant overflow 检测候选判负

尝试复用已经计算出的 arithmetic-shift quotient 来判断 INT35 饱和溢出，以删除每 lane 的 64-bit sign-mismatch prefix 和可变前缀索引。400 个 random symmetric-A8 向量逐项等价，Direct Array 长 K、grouped W4A8 及边界回归也通过。但同一 Vivado 2024.2、XC7A200T、100MHz、2-lane/W4A8 参数 OOC 显示基线 **791 LUT / 1,499 FF / 6 DSP**，候选 **869 LUT / 1,499 FF / 6 DSP**，增加 **78 LUT**；两者 WNS +4.858ns、WHS +0.071ns。因为高位 quotient 检查要求综合保留额外 barrel-shift 输出，面积变差，候选已撤回，不进入生产 RTL。

复现文件与报告位于 `.work/throughput_review_20261010/requant_ooc/`，Verilator 回归位于 `.work/throughput_review_20261010/`。这说明 RTL 表达式行数变少并不保证 LUT 下降；本轮没有新的正向 Matrix 面积结果，也不支持削减当前计算窗口利用率超过95%的 PE。

### 2026-10-10：Complex 双结果 FIFO 缩为单项候选判负

为减少两路宽 FMA 结果缓冲的冗余，尝试将 `u_fma0_result_fifo`、`u_fma1_result_fifo` 从深度2改为深度1，并保留 `CUT_READY` 的寄存边界。完整 Complex `complex-throughput` 普通及 `+stall` 回归通过；FP32/FP16/fixed 长流周期分别保持 **3600/1049/3329**（普通）和 **3604/1058/3358**（强回压），没有观察到任务周期或结果差异。该回归覆盖有回压情形，但不构成任意持续 L1 停顿下的 buffer 深度充分性证明。

同源远端 XC7A200T generic Complex OOC（Vivado 2024.2、Default、100MHz/10ns/.200ns、2线程，仅顶层 FIFO 深度不同）：深度2基线 **42,630 LUT /29,560 FF /79 DSP**，深度1候选 **42,703 LUT /29,402 FF /79 DSP**。候选减少158 FF，却增加73 LUT；setup WNS 从 **+2.157ns** 降至 **+2.147ns**，hold WHS 均为 **−0.041ns**，hold 失败端点从54增至99、THS 从−0.708ns恶化至−1.104ns。因此撤回候选，保留两项缓冲以维持面积和时序表现。源、报告及日志位于 `.work/complex_result_fifo_depth1_20261010/` 和 `.work/logs/complex_result_fifo_depth1_{baseline,candidate}_20261010.log`。本次不产生生产 RTL 面积收益，也没有理由削减当前算术 lane；继续优化应针对算术与控制逻辑本身，而非破坏稳态输出和回压边界。

### 2026-10-11：FP32_SUM 请求标签 FIFO 小幅缩深

将 FP32_SUM 请求标签 FIFO 深度从16减到8。完整 Complex 普通/强回压回归通过，三条 FP32/FP16/fixed 测试流的任务周期保持不变（3600/1049/3329 与 3604/1058/3358）。严格同源 XC7A200T generic Complex OOC（Vivado 2024.2、Default、100MHz/10ns/.200ns、2线程，仅 `npu_complex_fp32_sum_stream.sv` 不同）由 **42,630 LUT /29,560 FF /79 DSP** 降至 **42,622 LUT /29,557 FF /79 DSP**，减少8 LUT和3 FF；setup WNS均为+2.157ns、TNS为0，未布局 hold 均为−0.041ns。收益很小，不改变总面积判断，也不代表 SoC/板级时序验收。基线和候选报告位于远端 `.work/complex_sum_tag_depth8_20261011/{baseline,candidate}/`。


### 2026-10-11 重构后通用配置 OOC 与全 SoC 验收流程

当前 Matrix/Vector + Complex 上限恢复为 **70,000 Slice LUT**；历史 80,000 预算仅保留为当时的过程记录。
全 SoC <100,000 LUT、100 MHz、0.2 ns clock uncertainty 和 1 ns I/O delay 的门禁不放宽。
本轮远端 Vivado 2024.2、xc7a200tfbg484-3、Default、2 线程、10 ns 时钟下的 post-opt OOC：

| 边界 | Slice LUT | LUTRAM | FF | RAMB36 / RAMB18 | DSP | WNS / WHS (ns) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix/Vector，scalar/vector 全启用、非 W4A8-only | 45,240 | 0 | 37,331 | 21 / 17 | 71 | +1.776 / -0.011 |
| Complex，通用 SUM/STAT/mixed/legacy 全启用 | 46,726 | 446 | 29,496 | 16 / 9 | 79 | +1.986 / -0.041 |

两份独立 OOC 的估算合计为 91,966 LUT，较 70,000 上限超出 21,966。该估算不能代替 SoC 父层面积；
两份报告都未配置接口 delay，Complex 未配置 HD.CLK_SRC，且存在 hold 失败，所以不能宣称时序通过。
Complex 层级热点为 legacy 13,710（29.34%）、arithmetic fabric 6,876（14.72%）、task router
5,917（12.66%）；面积候选应先处理这些控制/复用热点，不能把重构本身记为净 LUT 收益。

报告目录：`.work/area_acceptance_20261011_aad3585/matrix_generic/`、
`.work/organized_rtl_validation_20261011/complex_ooc/`；均包含 configuration/source SHA-256、
utilization、hierarchy、timing 和 checkpoint。全 SoC 正式运行目录为
`.work/area_acceptance_20261011_aad3585/soc_iofit/`，其 CPU cache/pingpong 关闭，L1=1 MiB，NPU 通用配置。

全 SoC 脚本的时钟源 get_ports/get_sites 查询原来发生在 design 建立前，导致 No open design。
改为 XDC 中延后求值，并增加全部同步接口 max=1 ns/min=0 ns delay；远端 Tcl 门禁单测通过。
增加源文件/头文件/流程脚本 hash 清单，防止后台同步后误认旧报告。此项是验收完整性修复，非面积优化。


### 2026-10-11 Complex 字节跨度接线候选判负

将 route decode 内三处 `length×dtype_bytes`（字节宽度只为 1/2/4）改成 case/接线选择，
在完整冻结三文件源、Vivado 2024.2、XC7A200T-3、10 ns、0.2 ns uncertainty、I/O max=1 ns/min=0 ns
的叶模块 OOC 中比较：原版 2,593 LUT、268 FF、4 DSP；候选 2,585 LUT、268 FF、4 DSP。
WNS 为 +1.170→+1.081 ns，WHS 均为 -0.329 ns，hold 失败端点 425→426。

4096 组随机 descriptor、全部 dtype/长度组合、capture/保持状态的逐拍冻结参考等价测试通过。
但仅净减 8 LUT，时序没有改善，故撤回候选，不把底层化写法本身当作面积收益。完整证据在
`.work/route_decode_shift_ab_20261011/{baseline,candidate}/` 和 `equivalence.log`。

进一步层级定位发现 Matrix 分组重量化 `u_control_registers` 为 9,337 LUT、3,122 FF；
Complex legacy `u_control_registers` 为 9,398 LUT、2,847 FF。综合器会把 next-state 选择和计算锥归入
寄存器层，不能把这些 LUT 全部解释成寄存器存储成本。网表原始名称归类存于
`.work/control_cone_audit_20261011/`，只用于选热点，不替代模块层级资源计数或等价验证。


### 2026-10-11 Scheduler payload 修正的冻结 OOC 结果

同一 TASK_SLOTS=8、实际集成 wrapper、Vivado 2024.2、XC7A200T-3、2 线程和 10 ns OOC 下，
生命周期候选 payload 的无复位时钟过程拆分已完成综合 A/B：原版 8,609 LUT / 9,969 FF，
候选 8,606 LUT / 9,971 FF；两者均为 656 LUTRAM、30 RAMB36、5 RAMB18、8 DSP。
WNS -0.048→-0.050 ns，WHS 均 +0.055 ns。该探针时钟在 synth 后添加，仅用于结构比较，
不能代替正式时钟预约束的 SoC 验收。

四个 decode_pending set/reset 同优先级告警消失；control-test 和 RTL lint 完整通过。
因此保留的是综合描述修正，不把净减 3 LUT 记为正向面积/时序优化。独立 Scheduler 的 setup
仍失败，后续需按其关键路径修正。报告与冻结源位于 `.work/scheduler_payload_ab_20261011/`。
Matrix/Vector + Complex 的 70,000 LUT 上限尚未达到，全 SoC 验收也尚未完成。


### 2026-10-11 全 SoC 通用基线与分组重量化控制精简的正向结果

全 SoC 新增完整 I/O delay 与时钟源约束的基线综合已结束，退出 2 是验收拒绝而非综合工具崩溃。
XC7A200T FBG484-3、100 MHz、全部通用 NPU 功能启用、L1=1 MiB、CPU cache/pingpong 关闭，
资源和 setup 均未通过：全 SoC **146,259 LUT**（器件 134,600），Matrix/Vector **41,574**、
Complex **48,054**，两者合计 **89,628**，比 70,000 预算超出 **19,628 LUT**。
整体 3,700 LUTRAM，其中 Scheduler descriptor RAM 为 1,348，是分布式存储的首要治理项；
BRAM 为 348 RAMB36+27 RAMB18，即 361.5/365 个 Block RAM Tile，不能简单强制宽浅 RAM 全部映射
BRAM，否则会转为 BRAM 溢出。DMA 为 7,491 LUT，L1 fabric 为 8,807，Scheduler 为 11,280。

全 SoC setup WNS **-3.870 ns**；最差路径由 DMA descriptor bit514 到
`fast_burst_row_has_more_q`，数据延迟 13.563 ns（逻辑 5.192、估算路由 8.371）。下一步需要把
burst 边界计算前移/分级，并保持连续 beat 窗口；没有通过改 CPU 设计或假定 OOC WNS 为全局时序。
证据：`.work/area_acceptance_20261011_aad3585/soc_iofit/`，该基线在两项控制器优化前冻结，
不能代替当前 HEAD 的整核验收，也不是含板级 DDR IP/引脚的布局布线验收。

对 `cffa11c` 的 68 个单阶段字段直接转发改动，冻结的新旧 Matrix/Vector 通用 OOC 对照已完成：

| 项目 | 基线 | 简化控制候选 | 变化 |
| --- | ---: | ---: | ---: |
| LUT | 45,240 | 43,703 | **-1,537 (-3.40%)** |
| FF | 37,331 | 37,316 | -15 |
| LUTRAM | 0 | 0 | 0 |
| Block RAM Tile | 29.5 | 29.5 | 0 |
| DSP | 71 | 71 | 0 |
| Setup WNS/ns | +1.776 | +2.034 | +0.258 |
| Hold WHS/ns | -0.011 | -0.011 | 仍有 16 个失败端点 |

控制寄存器层级 LUT 从 9,337 降到 7,508；分组重量化 controller 总体从 12,498 降到 10,938。
使用相同工具、part、Default directive、10 ns/.2 ns uncertainty、2 线程及 scalar/vector/full dtype
配置；全部源文件 SHA 在对应报告保存。没有更改乘法器数、数值合同或流水拍，完整 v2/v3/v4、
长组 K=4864、回压与最终响应错误排空已通过。正向代码已提交主仓库 `cffa11c`；本节补记综合证据。
日志：`.work/group_control_mux_ab_20261011/{baseline,candidate}/`。OOC 缺少板级 I/O 约束且 hold 未过，
只能证明面积下降和 setup 方向改善，不能宣称 70k 目标、全 SoC 100 MHz 或 FPGA 部署完成。


### 2026-10-11 Complex 单阶段返回直连反例

对标量 Complex 控制器的 46 个单阶段拥有字段，尝试直接使用对应阶段的保持/更新返回，删除父层
第二次 case 选择。全部 64 状态编码×32 组随机记录的新旧组合对照通过，并检查了 LUT 写入副作用；
普通任务、回压 continuous-stream 和 norm input-cache 完整远端回归退出 0。

但冻结控制器 OOC 判负：`INPUT_STABLE_FOR_TASK=1`、其余 generic 功能全部保留，相同 100 MHz/.2 ns、
Default/threads2 下，**12,258→12,519 LUT (+261)**、3,362→3,368 FF；setup +2.637→+2.653 ns，
hold 同为 +.054 ns。该 standalone controller 范围含完整通用输入，不等于整引擎 hierarchy 的 controller
数字，更不能据 0.016 ns 的变化宣称改善足以抵消面积增长。已恢复生产控制器，不合入候选代码。
证据 `.work/complex_control_mux_ab_20261011/`，baseline/candidate/equivalence/regression 均退出 0。
这也表明描述语法简化的效果依赖综合边界；Matrix 的 -1,537 LUT 不能直接推广到另一个控制器。


### 2026-10-11 DMA 行范围快照：减少 LUT 并截断 burst 选择长链

在既有 `ST_FAST_LIMITS` 准备拍捕获行 beat 数、尾部不足一拍标志与游标在行内标志，
后续 burst 选择和三重预取判断共享该快照。不新增状态或等待拍，地址游标在准备窗口保持稳定；
载荷不复位，使用阶段由原有状态顺序保证。生产 DMA datapath 为 985 个非空非注释行。

冻结通用 DMA Engine OOC、XC7A200T-3、10 ns/.2 ns uncertainty、Default/threads2 对照：

| 项目 | 基线 | 行范围快照 | 变化 |
| --- | ---: | ---: | ---: |
| LUT | 7,666 | 7,502 | **-164** |
| FF | 4,346 | 4,380 | +34 |
| LUTRAM | 44 | 44 | 0 |
| BRAM / DSP | 0 / 0 | 0 / 0 | 0 |
| Setup WNS/ns | -3.747 | -1.124 | **+2.623** |
| Setup 失败端点 | 29 | 11 | -18 |
| Hold WHS/ns | -0.021 | -0.021 | 仍失败 |

远端 DMA Engine、DMA→L1 系统、AXI-Stream RX 及 stream-prefetch 边界回归全部退出 0。
证据 `.work/dma_row_snapshot_ab_20261011/`，包含冻结源码、SHA、综合与回归日志。
候选剩余最差路径为 `src_region_end_reg[1]` 到 `fast_burst_row_has_more_q`，数据延迟 10.883 ns，
需要继续分级区域余量计算。该修改是正向面积与 setup 改善，**不是时序通过或 FPGA 部署完成**；
OOC 也不能代替全 SoC 的正式验收。


### 2026-10-11 150 MHz 通用 OOC 基线与控制合并反例

本组已启动实验维持 150 MHz（6.666667 ns）/0.200 ns、XC7A200T-3、Default、threads2；
最新验收目标已调整为 OOC 125 MHz / 全 SoC 100 MHz，不能混用以下数字。

| 完整通用模块 | LUT（含 LUTRAM） | FF | LUTRAM | BRAM36/18 | DSP | WNS/ns | WHS/ns |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Matrix/Vector | 43,898 | 37,316 | 0 | 21/17 | 71 | -1.299 | -0.011 |
| Complex | 47,176 | 29,497 | 446 | 16/9 | 79 | -1.503 | -0.041 |

二者独立 OOC LUT 合计 **91,074**，超过 70,000 目标 21,074；并非全 SoC 集成面积或部署验收。
Matrix 主路径是 Direct 配置到 L1 请求/Group Requant 状态反馈的跨层组合链；Complex 主路径是
opcode 到标量量化乘法的操作数更新链。层级资源报告经 rebuilt 可能吸收父层逻辑，不能将
`u_command_config` 等名字下面的全部 LUT 都归因于该小模块的源码。
证据 `.work/ooc_150mhz_20261011/{matrix_baseline,complex_generic}/`。

三种保持原时序行为的控制描述候选均判负，不合入：

| 冻结 A/B 范围 | 基线 LUT → 候选 LUT | WNS/ns（基线 → 候选） | 结论 |
| --- | --- | --- | --- |
| Matrix/Vector 共享 one-hot 合并，150 MHz | 43,898 → 44,605 | -1.299 → -2.135 | 面积与 setup 均退化 |
| Complex controller 共享 one-hot 合并，150 MHz | 12,300 → 12,737 | -1.145 → -1.070 | +437 LUT；TNS/失败端点退化 |
| Complex controller 显式字段写入使能，150 MHz | 12,300 → 12,484 | -1.145 → -1.614 | +184 LUT 且 setup 退化 |

两个 Complex controller 范围均为 `INPUT_STABLE_FOR_TASK=1`、其他通用功能保留；
controller OOC 包含完整独立端口，与整引擎吸收后的 controller 层级数字不同。
共享 one-hot 和显式写入使能都通过原版五阶段对照（全部 64 状态编码、2048 组随机记录，
含 LUT 写入副作用）及完整 Complex 普通任务、回压、吞吐、input-cache 回归。
功能等价并不等于面积正向；拒绝用重命名、层级吸收或语法精简代替整个模块面积比较。
证据 `.work/complex_control_onehot_ab_20261011/`、
`.work/complex_control_write_ab_20261011/`、`.work/group_control_onehot_ab_20261011/`。


### 2026-10-11 125 MHz DMA 安全边界流水面积优化

OOC 正式目标为 125 MHz（8 ns），全 SoC 保持 100 MHz。通用 DMA Engine 的冻结对照
使用 XC7A200T FBG484-3、Default、0.200 ns uncertainty、Vivado threads=2；不删减搬运类型。

在已有 `FAST_LIMITS` 准备拍捕获行、区域与页面范围，用 `npu_dma_fast_bounds_t` 打包。
源/目标的 49-bit 端点差值扩展为 50-bit，以借位代替独立比较再相减；仅将用于 burst 选择的
余量饱和至 256 beat，区域预取信息另保留 1024-beat 标志和低 10 bit。下一拍只做 9-bit
最小值选择，并行零检测独立生成使能。保留原非 DDR→L1 路径的首 burst 一拍限制，
保留三次预取的边界语义；没有新增 DMA 状态、额外搬运等待拍、大 LUTRAM 或 DSP。

| 通用 DMA OOC，125 MHz | 基线 | 安全边界流水 | 变化 |
| --- | ---: | ---: | ---: |
| LUT（含 LUTRAM） | 7,460 | 7,374 | **-86** |
| FF | 4,369 | 4,428 | +59 |
| LUTRAM | 44 | 44 | 0 |
| BRAM / DSP | 0 / 0 | 0 / 0 | 0 |
| Setup WNS/ns | -2.983 | -0.536 | **+2.447** |
| Setup TNS/ns | -55.063 | -0.536 | 改善 |
| Setup 失败端点 | 30 | 1 | -29 |
| Hold WHS/ns | -0.021 | -0.021 | 尚未通过 |

原始边界模型与新窗口的 12,000 组随机/极值对照全部通过，覆盖行、区域、4 KiB 页、
零长度窗口和三次预取许可。主工程接入后，远端 DMA Engine、DMA→L1、AXI-Stream RX、
stream-prefetch 回归及生产模块行数检查均退出 0：147 个模块，超限为 0。
证据为 `.work/dma_bounds_nonzero_ab_20261011/` 与
`.work/dma_bounds_125_ab_20261011/production/`；125 MHz 面积/时序报告位于后者父目录
`baseline/`、`candidate/`。本项是面积和 setup 正向改动，**不是时序通过或 FPGA 部署完成**。

同步排除了远端源目录中三个已在主工程删除的旧根级 RTL 副本，归档于
`.work/stale_rtl_cleanup_20261011/`，避免旧模块被递归源文件采集重新加入。模型包与运行资料未删除。


### 2026-10-11 125 MHz 通用基线与两项 Complex 反例

正式约束为 OOC 125 MHz（8 ns）、0.200 ns uncertainty；全 SoC 仍为 100 MHz。
以下完整通用模块使用 XC7A200T FBG484-3、Default、threads=2，未启用裁剪功能的 compact profile。

| 完整通用 OOC | LUT（含 LUTRAM） | FF | LUTRAM | BRAM36/18 | DSP | Setup WNS/ns | Hold WHS/ns |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Matrix/Vector | 43,769 | 37,316 | 0 | 21/17 | 71 | +0.034 | -0.011 |
| Complex | 46,974 | 29,497 | 446 | 16/9 | 79 | -0.170 | -0.041 |

合计 **90,743 LUT**，超过 70,000 目标 **20,743 LUT**。Matrix setup TNS=0，但
hold TNS=-0.171 ns、16 个失败端点；Complex setup TNS=-3.116 ns、39 个失败端点，
hold TNS=-0.159 ns、6 个失败端点。故不能宣称 OOC 时序或 FPGA 部署已经通过。
证据 `.work/ooc_125mhz_20261011/{matrix_vector,complex}/`，两项综合退出均为 0；
综合正常结束与约束全部通过是不同结论。面积优先 directive 的独立对照尚在运行，
不得把待完成结果替代此基线。

继续验证了两项冻结的 150 MHz Complex 写法候选，均判负，不合入生产 RTL：

| 候选/范围 | LUT 基线→候选 | FF 基线→候选 | WNS/ns 基线→候选 | 结论 |
| --- | --- | --- | --- | --- |
| Task router 24 个任务载荷去复位，完整通用 Complex | 47,176→47,176 | 29,497→29,501 | -1.503→-1.503 | 面积无收益，失败端点增加 |
| 15 个任务模式标志在接受时捕获，独立 controller | 12,300→12,910 | 3,362→3,394 | -1.145→-1.804 | +610 LUT，setup 退化 |

两者均保持原接受/验证周期和运算功能，并通过普通任务、回压、吞吐及输入缓存回归。
去复位并未减少映射逻辑；模式快照虽截断 opcode 解码的组合关系，却新增了状态和选择网络。
第二项独立 controller OOC 与完整 Complex 的层级占用不可直接相加或替换。
证据分别为 `.work/complex_router_payload_ab_20261011/`、
`.work/complex_task_mode_ab_20261011/`；报告频率仍为其冻结的 150 MHz，不能充当 125 MHz 验收。


### 2026-10-11 Matrix 输出读出网络与面积优先综合对照

125 MHz / 0.200 ns、XC7A200T-3、threads=2 下，固定每行八对结果槽位的候选
保留通用与 W4A8-only 饱和、紧凑输出布局、原始 group partial 输出，不新增寄存级或减少 PE。
32,000 组已知值读出对照通过，覆盖两种结果位宽、全部 pair 和 compact 选择；
远端 Direct Array、Matrix/Vector、Group Requant 执行回归退出 0。
初次执行脚本有一个不存在的 make target，退出 2；改正 target 后回归退出 0，
该错误是运行脚本错误，不能混作 RTL 回归结果。测试并未证明所有 X/Z 输入的四态等价。

完整通用 Matrix/Vector 的 Default OOC 为 **43,769→44,050 LUT（+281）**，
37,316→37,314 FF；setup WNS **+0.034→-0.153 ns**，候选 setup TNS=-2.041 ns、
15 个失败端点，hold WHS 均为 -0.011 ns。因此判负，不合入生产 datapath。
证据 `.work/matrix_result_read_ab_20261011/`，候选综合退出 0，
有效回归状态保存在 `regression_corrected.exit_status`。

同一生产源码改用 `AreaOptimized_high`，完整通用 Matrix/Vector 降至 **41,813 LUT**
（比 Default 少 1,956，约 4.47%），FF=36,785，LUTRAM=0；但 setup WNS=-1.270 ns、
TNS=-44.838 ns、126 个失败端点，hold 仍为 -0.011 ns。该结果仅用于观察工具的面积/时序
权衡，默认 directive 不变，不能以该面积宣称时序合格。证据
`.work/ooc_125mhz_20261011/matrix_vector_area/`；Complex 的相同 directive 对照尚未结束。


### 2026-10-11 Direct profile 固定槽位写入反例

针对层级报告约 2,488 LUT 的 profile 节点，先隔离实际
`npu_matrix_direct_profile_store` 做独立 A/B，避免将父层吸收的逻辑归因于存储模块。
候选先解码普通首拍/次拍、compact、ultra-compact 三类互斥写入，
按固定 entry 槽位生成掩码合并数据与写使能；保留复位、任务 clear、参数预取、
param0 优先于 param1 的语义及原更新周期，不增加 RAM 或改变 profile ABI。

远端 8,192 拍新旧对照覆盖全部控制组合和随机 panel 数据，退出 0。
XC7A200T-3、Default、threads=2、8 ns 时钟约束的独立叶模块综合均退出 0，
实际叶模块 **1,318→1,321 LUT（+3）**，FF 均为 1,536，判负，不合入。
该叶模块仅有输入→寄存器和寄存器→输出路径，未约束输入/输出外部延迟，
WNS/WHS 报告为 NA，不能据此宣称 125 MHz 时序通过。
证据 `.work/matrix_profile_write_ab_20261011/`。此反例再次表明小模块层级吸收数字
与独立综合面积不能混用，也不能假定显式 one-hot/掩码写法一定省 LUT。

### 2026-10-11 Scalar 重量化完整乘积位宽收紧

数学范围证明 INT64×UINT32 的完整乘积落在 (-2^95,2^95)，将通用 scalar datapath 的
product、magnitude、右移 quotient、rounded magnitude 四处由 128 bit 收紧为 96 bit。
保留原 128-bit 左移/溢出判断，以及公开 128-bit product 的符号扩展；不减少 PE、不改变
全部 256 种 signed shift 编码和四种 rounding mode，不裁剪通用算子。

远端实际新旧 datapath 的 8,192 组逐级结果对照通过，覆盖 INT64/UINT32 最值与随机输入，
同时比较 product、shifted、最终输出、写数据和 strobe。基线/候选的完整 Matrix 回归均退出 0。
此前回归因模块拆分后 TB 的诊断层级路径过时而编译失败；修正该单行诊断后，两个版本均通过，
没有用候选通过来掩盖基线失败。

完整通用 Matrix/Vector、Default、XC7A200T FBG484-3、125 MHz、uncertainty=0.200 ns、
threads=2，**43,769→43,671 LUT（-98），37,316→37,222 FF（-94）**；DSP、BRAM 与 LUTRAM
不变。Setup WNS **+0.034→+0.034 ns**，TNS 均为 0；hold WHS 均为 -0.011 ns、
THS 均为 -0.171 ns、16 个失败端点。该项面积正向，纳入生产 RTL，但不是整体时序验收通过。
证据 `.work/matrix_scalar_width_ab_20261011/`；源文件 SHA、配置、完整报告与退出状态均保留。

同一 125 MHz Complex 的 AreaOptimized_high 对照随后完成：**46,974→42,800 LUT**，
FF 29,497→28,893，LUTRAM 446→150；setup WNS **-0.170→-1.970 ns**、
TNS -3.116→-215.607 ns、失败端点 39→555。Hold 转正 +0.010 ns，仍不能补偿 setup 失败。
它与 Matrix 的 area directive 一样仅记录工具权衡，默认 directive 不变。
证据 `.work/ooc_125mhz_20261011/complex_area/`，综合退出 0。

统一 Matrix 定宽 package 接口后的完整通用生产路径另作同条件 OOC 复核，
仍为 43,671 LUT、37,222 FF、0 LUTRAM、setup WNS +0.034 ns、hold WHS -0.011 ns，
退出 0。类型整理没有额外面积收益；hold 失败仍存在。证据
`.work/matrix_port_contract_20261011/`，保留实际源码快照 SHA。报告快照先于后续
相同低 96 bit 的显式 limb 拼接书写清理，后者的数值对照和 Matrix 回归均通过。


### 2026-10-11 量化左移复用与 Direct scratch 裁剪的判负对照

两组实验均在远端冻结源码，使用 XC7A200T FBG484-3、125 MHz、uncertainty=0.200 ns、
Default directive、Vivado threads=2；四次综合退出均为 0。面积以完整引擎 OOC 的 Slice LUTs
为准，不把寄存器扇入统计的 LUT primitive 数当作物理 Slice LUT 数。

| 候选 | 基线→候选 LUT | 基线→候选 FF | Setup WNS / TNS（ns） | 结论 |
| --- | --- | --- | --- | --- |
| Complex QADD 与 QMUL/QREQUANT 共用一条 32-bit 左移通路 | 46,974→46,707 | 29,497→29,500 | -0.170/-3.116 → -0.208/-5.141 | 面积下降 267，但 setup 已失败且更差，不合入 |
| Matrix `DIRECT_RESULT_BYPASS=1` 时屏蔽不可达的 L1 scratch 分支 | 43,669→43,763 | 37,222→37,191 | +0.034/0 → -0.153/-0.717 | 面积增加 94，setup 由正转负，不合入 |

Complex 候选的新旧实际 compute-step 模块在全部 64 种状态编码、每状态 256 组随机记录
共 16,384 组响应对照中一致。Matrix 候选在 bypass=0 保留 scratch 兼容，bypass=1 仅裁剪
正常状态转移不可达的 scratch；128 种状态编码、64 组随机记录共 8,192 组对照通过，
对 bypass=1 的 scratch 本身不声称等价。该 helper 对照不是完整形式化证明或全引擎功能验收。
Matrix 对照的首次编译遗漏 scale-align package，补齐依赖后重新运行退出 0；原失败记录保留。

Complex hold WHS/THS 均保持 -0.041/-0.159 ns；Matrix 均保持 -0.011/-0.171 ns。
DSP/BRAM/LUTRAM 均不变，分别为 Complex 79 DSP、20.5 BRAM tile、446 LUTRAM，
Matrix 71 DSP、29.5 BRAM tile、0 LUTRAM。源文件 SHA、配置和完整报告分别位于
`.work/complex_quant_shift_ab_20261011/` 与 `.work/matrix_scratch_elision_ab_20261011/`。
生产 RTL 保持原逻辑；单纯提取共享运算或删除源代码分支并不保证工具映射面积更小。


### 2026-10-11：Dynamic A8 的 M24 精确乘积收紧——LUT 判负

核查 Dynamic A8 的 Q31 系数生成：最高符号位为零、低七位恒零，有效系数为 24 bit。
候选保留状态/ABI 的 32-bit 系数，只把八 lane 的绝对值乘积从 9×32 改为 9×24，并将
每 lane 40-bit 产品寄存改为 32 bit；进入原 RNE 单元前补回低七个零和顶部零，保持数值、
握手和延迟。真实 baseline/candidate stream 内部函数 362,144 组对照退出 0，覆盖全部
INT8 值、全部 256 个 shift 编码、系数边界和随机归一化系数。

通用 Complex Default OOC、XC7A200T-3、125 MHz、uncertainty 0.200 ns、threads=2：
LUT **46,974→47,063（增加 89）**，FF 29,497→29,448，DSP 79→71；LUTRAM 均为 446，
setup WNS/TNS 均为 -0.170/-3.116 ns，hold WHS/THS 均为 -0.041/-0.159 ns。
虽然减少八个 DSP 与 49 FF，但增加 LUT，当前 LUT 优先目标下判负，未修改生产 Dynamic A8。
此次结果也说明代数上减少乘积声明位数不保证 FPGA LUT 收益。证据、源码 SHA 与配置在
`.work/dynamic_a8_m24_ab_20261011/{baseline,candidate}/`；OOC 退出 0 不等于时序通过。


### 2026-10-11：Matrix PE 的共享输入总宽统一——125 MHz 面积正向

提交 `323afa4` 删除所有支持模式均未消费的 PE 权重 B 高 32 bit，A64＋B32 与八个 4×8
叶的输入总宽同为 96 bit，原始叶产品也固定 96 bit；物理步载荷从 135 bit 缩到 103 bit。
指令、面板槽布局、物理 PE 数量、流水延迟和计算吞吐不变。

冻结完整通用 Matrix/Vector OOC（scalar/vector 启用、全部精度、Default、XC7A200T-3、
125 MHz、uncertainty=0.200 ns、threads=2）得到 **43,771→43,603 LUT（-168）**，
FF 37,220→37,222，DSP 均 71，LUTRAM 均 0，BRAM 均 21 RAMB36＋17 RAMB18。
setup WNS **+0.023→+0.039 ns**，TNS 均 0；hold WHS/THS 均 -0.011/-0.171 ns，
仍有 16 个失败端点。不能把这项正向结果声明为整体时序或 FPGA 部署验收通过。

新旧综合源码 SHA、配置、报告与退出 0 保存在 `.work/matrix_weight_bus_20261011/`。
候选七项功能回归通过，含 56,400 个叶/完整乘积检查、160,064 个独立逐组部分积检查、
200,000 分段加法随机样本、400,000 拍 PE 流水、compact seed、完整 seed/shift/overflow、
array context 和 Matrix 引擎。当前 Matrix 43,603 与 Complex 46,974 的独立 OOC 合计为
90,577 LUT，比 70,000 上限仍高 20,577；该合计不是新全 SoC 报告。


### 2026-10-11：Matrix B 缓冲定宽打包节省 LUT 但 setup 判负

按全部支持精度的真实消费者，将外部 16×64-bit B 面板低半槽固定打包为内部 16×32-bit
FIFO 载荷；保留两项深度、握手、清空及四 phase 调度，A/B 指令和存储 ABI 不变。冻结通用
Matrix/Vector Default OOC，XC7A200T-3、125 MHz/8 ns、uncertainty 0.200 ns、2 线程：
**43,603→43,450 LUT（−153）、37,222→37,141 FF（−81）**；LUTRAM 0、BRAM 29.5 tiles、
DSP 71 均不变。setup WNS **+0.039→−0.197 ns**，TNS 0→−2.252 ns，失败端点 0→15；
hold WHS 均 −0.011 ns，THS −0.171 ns/16 个失败端点。候选判负，不改生产数据通路。

层级对照中 B FIFO 的 FF 均为 1029，旧无消费者高半槽已被工具删去；该模块选择逻辑
599→327 LUT，不能把声明省下的 1024 bit 当成 1024 FF 面积收益。候选最差 setup 是
Direct 控制状态→预取/配置→Group Requant 控制状态的 15 级组合路径，不是 B 数据错误。
远端 Matrix、Direct、阵列上下文、PE 端口及扩展多精度阵列回归全部通过；19 个 Direct
用例周期和遥测一致。保存回归覆盖，固定打包候选留作反例。证据、源码 SHA、时序路径和
退出状态在 `.work/matrix_packed_weight_buffer_20261011/`。功能核验另记《NPU功能优化日志》，
正式生产仍为 **43,603 LUT、setup WNS +0.039 ns** 的已测版本；hold/全 SoC 验收未完成。


### 2026-10-11：Profile 头压缩、预取阈值与 Complex 小缓冲候选判负

本组冻结对照统一使用通用精度/完整指令，XC7A200T-3、Default、125 MHz/8 ns、
uncertainty=0.200 ns、Vivado 2 线程。以下候选均未合入生产 RTL：

| 候选 | LUT 基线→候选 | FF 基线→候选 | setup WNS 基线→候选 | 结论 |
| --- | --- | --- | --- | --- |
| Matrix profile 头仅保存有效字段/非法位摘要 | 43,603→43,415 | 37,222→36,860 | +0.039→−0.068 ns | 减 188 LUT，但 16 个 setup 失败端点 |
| 上项加预存 `compute_group+3` 的预取阈值 | 43,603→43,364 | 37,222→37,159 | +0.039→−0.787 ns | 减 239 LUT，但 TNS −19.337 ns/30 个失败端点 |
| Complex FMA 结果 FIFO 深度 2→1 | 46,974→47,377 | 29,497→29,333 | −0.170→−0.398 ns | LUT 增 403，setup/hold 更差 |
| Complex FP16 四 lane→两 lane，并保留现有量化操作数寄存边界 | 46,974→45,503 | 29,497→27,913 | −0.170→−0.248 ns | 减 1,471 LUT，但最差 setup 恶化 |

Matrix 两项 LUTRAM 均 0，BRAM 29.5 tiles、DSP 71；hold WHS −0.011 ns/16 个
失败端点不变。头压缩的实际 valid/invalid header 对照含 8,707 次检查，完整 Direct
数值/周期回归通过；预取阈值版本完整 Direct 回归也通过。故拒绝原因是时序，而不是
因字段变短就默认减少面积。头压缩候选的最差路径为 compute group→加 3 的预取窗口
比较→B-only 请求/ready→Direct 状态 CE；预存阈值并未令整体最差路径收敛。证据位于
`.work/matrix_profile_header_decode_ab_20261011/` 与
`.work/matrix_profile_prefetch_window_ab_20261011/`。

Complex FIFO 候选的正常/回压/共享 FMA 功能均通过，周期不变，但 depth=1 引入的
组合 ready 使时序与 LUT 同时变差。其 hold WHS/THS 从 −0.041/−0.159 ns、6 个失败
端点变为 −0.041/−0.553 ns、51 个失败端点。证据在
`.work/complex_result_fifo_depth1_ab_20261011/`。

FP16 折叠加操作数边界候选的正常/回压/共享 FMA 均通过；FP32 长用例周期 3,600 不变，
FP16 长用例 1,049→1,113，fixed 长用例 3,329→3,587，需明确计入吞吐取舍。BRAM
20.5 tiles、LUTRAM 446、hold WHS −0.041 ns/6 个失败端点不变，DSP 79→78。
最差 setup 转为 qleft 操作数寄存器→32×32 产品→qhigh/stat square 寄存器，包含
11 级 CARRY4 与 2 个 DSP；保存输入寄存边界仍不足以分开乘法及后级进位链。证据在
`.work/complex_fold_operand_boundary_ab_20261011/`。后续候选将检查乘法输出流水和模式
预译码，但在新 OOC 与功能数据到齐前不宣称正向。


### 2026-10-11：PE 结果上下文复用与 Complex 量化流水候选复核

两项冻结 A/B 均在远端执行完整 Default OOC：XC7A200T-3、125 MHz、
uncertainty 0.200 ns、每任务 2 threads；综合/报告退出均为 0，不等同于时序通过。

| 候选 | 基线→候选 LUT | 基线→候选 FF | setup WNS / TNS / 失败端点 | hold WHS | 结论 |
| --- | --- | --- | --- | --- | --- |
| Matrix 复用 PE 上下文、仅缓存当前列对和首行 | 43,603→41,228（−2,375） | 37,222→30,037（−7,185） | +0.039/0/0→−0.483/−5.835/18 | 均 −0.011 ns/16 失败端点 | 不合入，先修跨控制路径与输出等待 |
| Complex FP16 fold=2＋QMUL/平方乘积寄存＋量化模式预解码 | 46,974→46,603（−371） | 29,497→27,991（−1,506） | −0.170/−3.116/39→−0.451/−2.956/9 | 均 −0.041 ns/6 失败端点 | 不合入，setup 仍失败且 WNS 更差 |

Matrix BRAM/DSP 保持 29.5 tiles/71；无 LUTRAM。已有完整 Direct bench 退出 0，
但读出串行复用增加输出准备时间：M=1/K1024 的 662→663 拍，分组 K4864 的
3851→3889 拍，M16/N16/K1024 INT8 的 16402→16547 拍；小 K 的
M16/N16 INT8 146→291 拍。不得只引用计算阶段 99.9% 稳态 PE 利用率宣称无性能代价。
最差路径是 Group Requant 的 wide_req→state，13 级 LUT 逻辑；结果缓存减少
不能代替控制路径时序修复。证据：`.work/matrix_result_context_reuse_ab_20261011/`。

Complex BRAM 保持 20.5 tiles，DSP 79→78。主功能、正常/回压吞吐与共享 FMA 回归
退出 0，但 FP16 组字排队及慢量化/平方新增等待拍仍须计入性能，不能只以 valid
连续宣称输出带宽不变。本组合的 LUT 节省明显小于只折叠 FP16 的候选，也没有恢复
正 setup，故回到基线。证据：`.work/complex_fold_quant_pipeline_ab_20261011/`。

本轮另外合入的 PE 私有读出位宽整理已做同配置 OOC，基线/候选均为 43,603 LUT、
37,222 FF、setup WNS +0.039 ns、hold WHS −0.011 ns；没有额外面积收益，
改动原理与功能回归仅记入功能日志和 `Matrix多位宽共享端口与数值边界审查.md` 第 12 节。


### 2026-10-11：Complex 不可达 ADD 通路清理与 Matrix one-hot 编码的面积反例

继续采用通用 XC7A200T-3、125 MHz（8 ns）、uncertainty 0.200 ns、Default、每个 Vivado
进程 2 threads 的冻结 OOC；Matrix 的 Scalar/Vector 均启用，不改变 CPU/SoC 参数或
针对 Qwen 剪裁功能。两项基线复现此前结果。

| 范围/候选 | LUT：基线→候选 | FF：基线→候选 | setup WNS/TNS：基线→候选（ns） | setup 失败端点 | hold WHS/THS（ns） |
| --- | --- | --- | --- | --- | --- |
| Complex：删除不可达独立 FP32 ADD stream、移除内部死字段、L1 客户 10→9 | 46,974→47,425（+451） | 29,497→29,498 | −0.170/−3.116→−0.121/−2.156 | 39→18 | 两者 −0.041/−0.159，6 个端点 |
| Matrix/Vector：GROUP_REQUANT 内部状态 7-bit binary→52-bit one-hot，保留原完整 enum 比较/case | 43,603→45,647（+2,044） | 37,222→37,316 | +0.039/0→−2.027/−108.346 | 0→147 | 两者 −0.011/−0.171，16 个端点 |

Complex 的 LUTRAM 均为 446，BRAM tiles 均为 20.5，DSP 均为 79；Matrix 的 LUTRAM
均为 0，BRAM tiles 均为 29.5，DSP 均为 71。两项综合退出 0 不代表时序通过。
不可达 ADD 原本已被常量折叠，不能把删除的 RTL 行数直接算作资源节省；本次清理也改变
内部 mux/打包边界，实际综合映射消耗更多 LUT。只增加状态编码位数、继续执行完整向量
比较，同样不能保证控制译码更简洁。两项均判负，不合入生产 RTL。

后续隔离候选分别检查：保持既有内部位布局只删除不可达实例；one-hot 编码配合逐状态位
case/条件判定，避免完整 52/49-bit 等值比较。候选仍须独立完成功能、资源与时序门禁，
不能将正在运行的综合算作面积正向结果。生产 Matrix+Complex 仍为 90,577 LUT，比
70,000 目标多 20,577；Complex setup 和两者 hold 仍未通过。

已完成报告、真实源码 SHA、配置、功能日志和退出状态分别保存在
`.work/complex_dead_add_path_20261011/` 与 `.work/matrix_group_onehot_20261011/`。
功能/逐拍一致性证据另记《NPU功能优化日志》，此处只记录资源、时序与取舍。


### 2026-10-11：状态逐位译码与仅删除不可达实例的最终复核

同条件远端 OOC：XC7A200T-3、125 MHz（8 ns）、uncertainty 0.200 ns、Default、
每个 Vivado 2 threads。以下报告和退出状态均已完成；不是全 SoC 部署验收。

| 候选 | LUT / FF | setup WNS / TNS / 失败端点 | 比较基线与结论 |
| --- | --- | --- | --- |
| Matrix 52-bit one-hot 配合逐位 case/条件 | 44,266 / 37,311 | −1.586 / −31.217 / 61 | 对生产 43,603 LUT 增 663；不采用 |
| Complex 49-bit one-hot、完整 enum case | 50,641 / 29,523 | −1.106 / −19.503 / 63 | 对相同死字段清理基线 47,425 LUT 增 3,216；不采用 |
| Complex 49-bit one-hot、逐位 case/条件 | 48,205 / 29,540 | −0.402 / −5.156 / 53 | 对相同清理基线增 780；不采用 |
| Complex 仅删除不可达 ADD 实例，保留内部字段/编号布局 | 46,977 / 29,497 | −0.170 / −3.116 / 39 | 对生产 46,974 LUT 增 3；无面积收益，暂不合入 |

Complex 三项均为 446 LUTRAM、20.5 BRAM tiles、79 DSP；hold 均 −0.041/−0.159 ns、
6 个失败端点。Matrix 保持 0 LUTRAM、29.5 BRAM tiles、71 DSP，hold −0.011/−0.171 ns、
16 个失败端点。逐位译码虽然优于直接进行宽 enum 比较，仍未优于原来的紧凑编码。
仅删不可达实例基本复现原硬件，进一步证明该实例此前已被综合常量消除；不将删行数
当作 LUT 收益。通用功能回归均退出 0，量化和矩阵并行度未削减。

证据分别位于 `.work/matrix_group_onehot_bitdecode_20261011/`、
`.work/complex_control_onehot_20261011/`、`.work/complex_control_onehot_bitdecode_20261011/`、
`.work/complex_dead_add_delete_only_20261011/`。后续改用紧凑执行阶段编码、单阶段独占字段
直接连接，以及按拓扑成组读出 PE 上下文；新候选资源报告尚未完成，不能记为面积正向。


### 2026-10-11：紧凑阶段编码与单阶段字段直连的最终资源复核

冻结通用 OOC，XC7A200T-3、125 MHz、uncertainty 0.200 ns、Default、2 threads。
Matrix 生产基线为 43,603 LUT / 37,222 FF / setup WNS +0.039 ns；Complex 生产基线
为 46,974 LUT / 29,497 FF / setup WNS −0.170 ns。全部候选功能回归退出 0，
下表为已完成的综合报告，不能把功能通过解释为面积或时序通过。

| 候选 | LUT / FF | setup WNS / TNS（ns）/ 失败端点 | 对生产基线的 LUT 变化 |
| --- | --- | --- | --- |
| Matrix GROUP_REQUANT：7-bit 状态按四个执行阶段重排，以高两位选择子步骤 | 43,989 / 37,239 | −0.459 / −6.596 / 37 | +386 |
| Complex legacy：7-bit 状态按五个执行阶段重排，以高三位选择子步骤 | 47,811 / 29,539 | −0.533 / −35.421 / 129 | +837 |
| Complex legacy：46 项仅由单一阶段写入的字段直接连接该阶段，移除外层状态 mux | 47,560 / 29,506 | −1.127 / −58.194 / 83 | +586 |

三项均未减少面积，也未改善 setup，因此不合入。Matrix hold 保持 −0.011 / −0.171 ns、
16 个失败端点；Complex hold 保持 −0.041 / −0.159 ns、6 个失败端点。阶段编码并未天然
实现共享 mux：综合展开后的状态条件、字段保持与控制扇出仍需要实际网表判断。
单写入字段的保持默认值正确也不能证明连线形式更省 LUT。

实际源码 SHA、配置和报告分别位于 `.work/matrix_group_phase_encoding_20261011/`、
`.work/complex_control_phase_encoding_20261011/`、`.work/complex_control_unique_fields_20261011/`。
生产 Matrix+Complex 仍为 90,577 LUT，尚未达到 70,000 LUT 目标。


### 2026-10-11：拓扑成组结果读出的面积与时序边界

在 PE BRAM 上下文替代重复 result_tile 的候选中，结果读出改为 4×4 一拍捕获四行、
2×8 一拍捕获两行，并修正尾尺寸 seed 的上下文步长。候选保留通用精度、四物理 PE、
96-bit PE 输入和 48-bit 结果端口；包含四阶段的 GROUP_REQUANT 紧凑编码。
远端 125 MHz Default OOC 得到 **40,911 LUT / 30,108 FF / 0 LUTRAM / 29.5 BRAM tiles /
71 DSP**，相对生产 **43,603 LUT / 37,222 FF** 减少 **2,692 LUT / 7,114 FF**。
然而 setup WNS **−1.171 ns**、TNS **−28.739 ns**、32 个失败端点；hold 仍
−0.011 / −0.171 ns、16 个失败端点。故只记录为面积下降的隔离候选，不能作为合入后的
正向里程碑，也不能宣称达到 125 MHz 或全 SoC 时序。

成组读出相对逐行候选少 96 拍，但仍比生产增加尾段准备时间：M=N=16,K=5 的 INT8
从生产 146 拍变为 195 拍；K=1024 从 16,402 变为 16,451 拍（+0.30%）。
W4A8 M=1,K=1024 为 662→663 拍；AWQ K=4864 分组任务为 3,851→3,889 拍。
不能把长期 compute-window 的高 PE 利用率当作小 K 任务吞吐不变。

仅修正 seed 步长的候选为 **43,451 LUT / 37,209 FF**，setup **−0.197 / −2.252 ns**、
15 个失败端点，hold 同生产。虽然数值回归通过，整体 setup 仍不满足 OOC 目标。
该候选的最差路径在 Direct 控制→GROUP_REQUANT 的请求/下一状态链，15 级 LUT、
76.1% 为估计布线延时；不能未经网表检查就把时序下降归因于 seed 地址乘法。

证据：`.work/matrix_context_reuse_phase_groupread_20261011/`（含三方 `cycle_comparison.json`）
与 `.work/matrix_context_seed_stride_20261011/`，包括实际源文件 SHA、配置和最终报告。
生产未采用上述候选，后续需切断控制与请求组合长链后重新判断。


### 2026-10-11：结果上下文复用、并行控制合并及 A8 乘法位宽的复核

本组三项在远端执行冻结通用 OOC：XC7A200T-3、125 MHz、uncertainty 0.200 ns、
Default、2 threads。Matrix 基线为 43,603 LUT / 37,222 FF、setup WNS +0.039 ns；
Complex 比较基线为 46,974 LUT / 29,497 FF、setup WNS −0.170 ns。
报告来自候选的实际最终 utilization/timing 文件，不以代码行数推断资源收益。

| 隔离候选 | LUT / FF / DSP | 相对基线 LUT | setup WNS / TNS / 失败端点 | hold WHS / THS / 失败端点 |
| --- | --- | --- | --- | --- |
| Matrix：恢复原状态编码、成组读出 PE 上下文、GROUP_REQUANT 的 Direct L1 请求加入两项 CUT_READY FIFO | 41,221 / 30,247 / 71 | −2,382 | −0.066 / −0.066 / 1 | −0.011 / −0.171 / 16 |
| Complex：104 项控制字段按五阶段真实拥有者作并行掩码合并，保留原保持默认值 | 48,186 / 29,504 / 79 | +1,212 | +0.067 / 0 / 0 | −0.041 / −0.159 / 6 |
| Complex：动态 A8 的 INT8×Q31 路径显式改为 8×24 有效乘法，补回系数低七个零后执行原 RNE | 47,063 / 29,448 / 71 | +89 | −0.170 / −3.116 / 39 | −0.041 / −0.159 / 6 |

Matrix 候选通过六项完整回归与五项 ragged C-seed 用例；不改变乘法叶数和各精度数值合同。
面积下降依靠删除重复的 256×34-bit result_tile，复用 PE 上下文和按拓扑成组读出。
FIFO 切断了原 Direct 控制→Group 控制的 ready 组合链；剩余最差路径为静态
`desc_tile_cols`→流长度/请求有效条件→Group 下一状态，11 级 LUT，估计布线占 80.665%。
因此尚不合入，后续把任务内不变的流长度在 descriptor 捕获拍预解码并重新综合。
该结果不能替代小 K 的性能比较，也不能宣称所有 setup/hold 或全 SoC 时序通过。

Complex 并行合并通过 32,768 组、全部 64 个状态编码（含非法编码）的旧/新完整下一状态
对照及三项完整回归。虽然 setup 由负转正，LUT 增加 1,212，故不作为面积里程碑合入。
下一项候选将字段保持放到寄存器写使能边界，移除合并数据端口中的保持反馈选择。

动态 A8 候选依据实际 scale 生成合同保留全部精度；32 组 mantissa、256 个 INT8 编码、
256 个 shift 共 2,097,152 项实际函数 RNE 对照及三项完整回归通过。DSP 减少 8、FF 减少
49，但 LUT 增加 89、setup 不变，因此不以缩短乘法声明等同于 LUT 优化，也暂不合入。

证据分别在 `.work/matrix_context_readout_request_cut_20261011/`、
`.work/complex_parallel_control_merge_20261011/`、`.work/complex_dynamic_scale_limb_20261011/`。
每项均保存源码 SHA、功能退出状态及实际最终 OOC 报告。上述数字是三个独立候选，不能将
其资源变化相加作为生产 Matrix+Complex 的综合结果；生产仍未达到 70,000 LUT 目标。


### 2026-10-11：上下文读出预解码与 Complex 写使能/参数组候选判负

均在远端以 XC7A200T-3、125 MHz/8 ns、uncertainty 0.200 ns、Default、2 线程，
保留通用指令能力运行。以下是实际完成的引擎 OOC，不将声明位数或函数减少当作面积收益：

| 候选 | LUT | FF | setup WNS / TNS / 失败端点 | 结论 |
| --- | ---: | ---: | --- | --- |
| Matrix task-context 流长度预解码 | 41,404 | 30,265 | −0.131 / −1.095 ns / 10 | 未达到 125 MHz setup 门禁 |
| 上述 Matrix + 独立高字符号校验 | 41,873 | 30,299 | −0.541 / −7.372 ns / 21 | 面积和时序均差于前一候选，不采用 |
| Complex 字段写使能 v2 | 47,044 | 29,505 | −0.158 / −3.161 ns / 49 | LUT 高于当前清理基线，未通过 setup，不采用 |
| Complex 独立参数寄存器组 | 47,166 | 29,495 | −0.169 / −2.260 ns / 25 | LUT 高于当前清理基线，不采用 |

Matrix 两项仍为 0 LUTRAM、29.5 BRAM tiles、71 DSP，hold 均为
−0.011 ns / −0.171 ns / 16 端点；Complex 两项仍为 446 LUTRAM、20.5 BRAM tiles、
79 DSP，hold 均为 −0.041 ns / −0.159 ns / 6 端点。当前已验收 Matrix 为 43,603 LUT、
setup +0.039 ns；不能用未通过时序的较小候选替代它。Complex 清理基线的同配置独立
测量为 46,977 LUT、setup −0.170 ns，也仍未达标。

Matrix 预解码的 8,192 种 version/cols 流长度对照和完整回归通过，符号校验候选的六项
Matrix 回归与五项尾尺寸 seed 测试退出 0。它们仍继承结果读出复用候选的周期变化：
INT8 M16/N16/K5 为 195 周期，对生产 146 增加 49；K1024 为 16,451，对生产 16,402
也增加 49。不能以较长 K 的比例较小声称所有性能不变。

Complex 写使能 v1 曾测到 46,805 LUT，但完整 engine 的 FP32_REQUANTIZE 检查失败；
根因是参数、FP lane sum 和 LUT key 三组数组写入未受写使能保护。这是功能无效的结果，
不能登记为正向面积优化。v2 修正三组数组，并增加真实时钟寄存器提交对照：
32,768 次、全部 64 个状态编码、所有控制字段与 payload 比较通过；完整 Complex、
带回压吞吐和共享 FMA 三项退出 0。其最终面积仍为负向。参数寄存器组候选的
32,768 次实际 admission-step 写入/保持/错误响应对照及相同三项整机回归通过，
但移除 512-bit next-state 反馈表示并没有降低综合 LUT。

证据分别在 `.work/matrix_context_readout_counts_20261011/`、
`.work/matrix_context_readout_sign_20261011/`、
`.work/complex_field_write_enable_v2_20261011/`、
`.work/complex_parameter_bank_20261011/`，保留冻结源码、退出状态、SHA、层级资源和关键路径。
正式 RTL 未合入以上候选，不把它们的改动或总量累加成全核收益。


### 2026-10-11：Direct 响应端口整理的实际资源成本

两 lane 重量化响应端口由固定 1024 bit 改为实际 64 bit，各输出精度共享这个定宽。
125 MHz Default generic Matrix/Vector OOC 中，按行固定切片为 **43,686 LUT /37,195 FF**，
保留原打包式的零填充视图为 **43,734 LUT /37,195 FF**；两者 setup 均 **+0.047 ns /TNS 0**。
相对已验收 43,603 LUT /37,222 FF 基线，前者增加 83 LUT（0.19%）、减少 27 FF，
后者增加 131 LUT；均不能登记为正向面积优化。按本轮公共端口一致性要求采用较小的前者，
功能和数值合同详见功能日志与《Matrix多位宽共享端口与数值边界审查》第 15 节。
两候选仍为 **0 LUTRAM /29.5 BRAM tiles /71 DSP**，hold **−0.011 ns /−0.171 ns /16**，
不得称为全部时序通过。87,040 组打包对照和整机回归完成，19 项 Direct 周期/PE 遥测保持
原值。冻结报告在 `.work/matrix_requant_result_width_20261011/` 及 `_flat_` 对照目录。


### 2026-10-11：Complex 完成响应优先掩码候选判负

使用当前生产源码冻结基线，仅修改 `npu_complex_task_router`，把 ready/done/status/
fault/progress 的多层条件选择改为一次优先译码和完整 122-bit 响应的掩码合并。
保留动态 A8→online PV→mixed→MAC→SUM→FP32→stream→legacy 的原有优先级，
包含多个 owner 标志同时置位的情况；没有增加寄存级、修改指令或裁剪通用功能。
58 份实际综合源码的 SHA 对照确认，基线与候选只有 task router 不同。

远端 XC7A200T-3、125 MHz/8 ns、uncertainty=0.200 ns、Default、2 线程的
完整 Complex OOC 均实际完成：

| 配置 | LUT | FF | setup WNS / TNS / 失败端点 | hold WHS / THS / 失败端点 |
| --- | ---: | ---: | --- | --- |
| 同源冻结生产基线 | 46,977 | 29,497 | −0.170 / −3.116 ns / 39 | −0.041 / −0.159 ns / 6 |
| 完成响应优先掩码 | 47,391 | 29,496 | −0.383 / −6.767 ns / 19 | −0.041 / −0.159 ns / 6 |

二者均为 446 LUTRAM、20.5 BRAM tiles、79 DSP。候选增加 **414 LUT**、减少 1 FF，
setup 恶化 0.213 ns，故不合入 RTL。候选的 task-router 层级计数虽然从 6,054 降至
5,723 LUT，但 rebuilt 层级和跨模块优化改变了其他逻辑的归属及映射；局部数值下降
不能替代完整引擎的面积结果，也不能将它登记为面积里程碑。

旧/新完整响应的时钟对照通过 65,536 组随机任务；另穷举 4,096 种内部标志组合、
每组四份随机响应，共 16,384 次优先级对照。基线和候选的完整 Complex、带回压吞吐、
共享 FMA stream 三项回归均退出 0，16 条周期及 PE/L1 遥测逐项相同。
最差 setup 路径仍为任务 opcode 寄存器到 legacy 量化乘法 DSP 输入；本候选未解决
这条控制译码路径。证据保存在 `.work/complex_completion_onehot_20261011/`，
包括冻结源码、SHA、完整报告、退出状态和 `cycle_comparison.json`。

当前生产 Matrix/Vector 为 43,686 LUT，Complex 为 46,977 LUT，独立 OOC 合计
90,663 LUT，尚未达到 70,000 LUT 目标；两项不能当作全 SoC 综合面积。


### 2026-10-11：Complex 任务模式捕获修复 125 MHz setup，面积成本明确登记

通用 legacy controller 原来从任务 opcode 和 descriptor 配置反复组合译码九种模式，
最差 setup 路径由任务 opcode 寄存器到 Q31/STAT 共用乘法 DSP 输入。本轮用独立
`npu_complex_task_mode_registers` 在既有 `task_valid && task_ready` 准入拍捕获
ADD/MUL/REQUANT/ACT/NORM/FP32_REQUANT/SOFTMAX/STAT 模式，原 CHECK 阶段
直接使用稳定快照；没有新增任务周期，也不剪裁任何通用指令。

同源冻结基线和候选在远端完成 XC7A200T-3、125 MHz/8 ns、uncertainty=0.200 ns、
Default、2 threads 的完整 Complex OOC：

| 配置 | LUT | FF | setup WNS / TNS / 失败端点 | hold WHS / THS / 失败端点 |
| --- | ---: | ---: | --- | --- |
| 捕获前 | 46,977 | 29,497 | −0.170 / −3.116 ns / 39 | −0.041 / −0.159 ns / 6 |
| 任务模式捕获（采用） | 47,338 | 29,519 | +0.013 / 0 ns / 0 | −0.041 / −0.159 ns / 6 |

二者均为 446 LUTRAM、20.5 BRAM tiles、79 DSP。本次增加 **361 LUT（0.77%）和
22 FF**，只登记为 setup 修复，不能宣称正向面积压缩。最差 setup 改为 `qstep_q`
到同一乘法 DSP 输入，数据路径 6.300 ns；裕量仍很小，hold 未通过。

全部 256 个 opcode、两种量化标志和 generic-softmax/stat 开关的捕获、保持、异步复位
检查共 1,025 次通过；完整 Complex、回压吞吐、共享 FMA stream 三项回归退出 0。
32 条周期及遥测按完整用例和出现次数与同源基线一致；make -j2 的两种 bench 输出
交错次序不同，不能用未经分组的日志行序误判周期变化。59 份生产源码均与综合、
完整回归的冻结快照逐份 SHA 一致。证据为 `.work/complex_task_mode_capture_20261011/`。

采用后生产 Matrix/Vector 为 43,686 LUT、Complex 为 47,338 LUT，独立 OOC 合计
**91,024 LUT**，距离 70,000 目标仍多 **21,024 LUT**。这是面积工作的未完成状态，
也不是全 SoC 实现或板级部署结果。后续继续针对量化舍入宽度和控制选择网络压缩。


### 2026-10-11：量化舍入改为 32-bit quotient/remainder 的两组负向 OOC

检查 legacy controller 的 `qadd_rounding_divide_by_pot`：原实现先构造 64-bit
移位中间值；候选直接用 32-bit 算术商、余数和阈值计算进位。两者保持原有
正负半值远离零的舍入规则，不能将它称为 RNE。所有 32 个 shift、INT32 极值、
正负半值邻域和随机值共 265,376 次独立数学对照通过；完整 Complex、回压吞吐、
共享 FMA stream 三项回归退出 0。

为避免把不同控制版本混作基线，分别在模式捕获前、已采用的模式捕获后进行同源
125 MHz/8 ns、uncertainty=0.200 ns、Default、XC7A200T-3、2 threads OOC：

| 配置 | LUT | FF | setup WNS / TNS / 失败端点 |
| --- | ---: | ---: | --- |
| 捕获前基线 | 46,977 | 29,497 | −0.170 / −3.116 ns / 39 |
| 捕获前 + 32-bit 舍入 | 47,110 | 29,497 | −0.142 / −2.765 ns / 36 |
| 模式捕获生产基线 | 47,338 | 29,519 | +0.013 / 0 ns / 0 |
| 模式捕获 + 32-bit 舍入 | 47,349 | 29,515 | −0.172 / −3.094 ns / 20 |

四项均为 446 LUTRAM、20.5 BRAM tiles、79 DSP；hold 均为 −0.041 / −0.159 ns、
6 个失败端点。单独舍入增加 133 LUT；在当前生产模式捕获上增加 11 LUT，虽然减少
4 FF，却使 setup 再次为负。因此两项均判负，不修改生产 RTL。后一候选的全部
32 条周期/遥测按用例及出现次数与生产基线一致；不能把较窄源码中间变量直接换算
成综合资源节省。证据分别保存在 `.work/complex_scalar_round_20261011/` 和
`.work/complex_mode_scalar_round_20261011/`，包含冻结源码、实际报告和退出状态。


### 2026-10-12：共享 FMA 用两路 FP16 分片匹配逻辑字，正向面积结果

已有设计是两个逻辑请求端共享一个物理 mixed FMA，并非两个独立 FMA。本轮增加通用
`npu_mixed_fma_word_pipeline`：保留 64-bit 请求/响应字和 owner/tag，FP16 分为两个
32-bit 操作后有序拼回；FP32 保持单次低 32-bit 操作。底层 ADD/MUL/FMA、定点输入
转换仍复用原算术流水；恒零的上半 FP16 数据使综合删除两路不参与计算的对齐/规格化
逻辑。没有删除公共指令，没有更改精度规则、CPU/SoC 配置，也没有增加 DSP 专用封装。

同源 XC7A200T-3、125 MHz/8 ns、uncertainty=0.200 ns、Default、2 threads OOC：

| 配置 | LUT | FF | LUTRAM | BRAM tiles | DSP | setup WNS / TNS | hold WHS / THS / 端点 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 四路 FP16 基线 | 47,338 | 29,519 | 446 | 20.5 | 79 | +0.013 / 0 ns | −0.041 / −0.159 ns / 6 |
| 两路 FP16 分片（采用） | 45,896 | 27,929 | 446 | 20.5 | 78 | +0.013 / 0 ns | −0.041 / −0.159 ns / 6 |

完整引擎减少 **1,442 LUT（3.05%）、1,590 FF、1 DSP**，hold 未通过，不能登记为
全 SoC 时序通过。功能完整回归、带回压吞吐和共享 stream 均退出 0；随机原始浮点位、
NaN/Inf/次正规、定点转换、交错模式、回压稳定性及 clear 的独立 golden 对照通过
18,432 次。生产 60 份 RTL 与综合冻结源码逐份 SHA 一致。

面积收益有吞吐代价：四行 256 元素共享 stream 中，FP32 仍为 3,469 周期；FP16 从
1,014 增至 1,078（+6.31%）；定点输入/输出模式从 3,294 增至 3,552（+7.83%）。这
不是无损性能优化，也不能用饱和算术 bench 代替系统算子性能。修正计数为物理核心
`valid && ready` 后，FP32/FP16/定点转换的首末发射区间占用率分别为 29%/48%/58%，
整任务为 29%/47%/57%。连续供数无回压时物理 II=1、占用率 100%；实际算子的
95% 目标尚未达到。继续压缩空闲算术资源并优化供数与转换依赖。

证据在 `.work/complex_mode_fp16_fold_20261011/` 的 `candidate/`、`test.log`、
`word_test.log`、`production_test.log` 和对应退出状态。采用后 Matrix/Vector 为
43,686 LUT，Complex 为 45,896 LUT，独立 OOC 合计 **89,582 LUT**，距 70,000
目标仍多 **19,582 LUT**；不能作为全 SoC 资源结论。


### 2026-10-12：响应队列减深和仅改发射宽度的两个负向候选

以已采用的两路 FP16 分片（45,896 LUT）为冻结基线，保持全部通用功能，独立执行
125 MHz/8 ns、uncertainty=0.200 ns、Default、XC7A200T-3、2 threads OOC。

| 候选 | LUT | FF | setup WNS / TNS / 失败端点 | hold WHS / THS / 失败端点 |
| --- | ---: | ---: | --- | --- |
| 两路响应 FIFO 从 depth-2 改 depth-1（不采用） | 46,970 | 27,785 | −0.954 / −72.427 ns / 131 | −0.041 / −0.553 ns / 51 |
| 64-bit 字改为四次单路 FP16 发射（不采用） | 46,133 | 28,006 | +0.013 / 0 ns / 0 | −0.041 / −0.159 ns / 6 |

二者均为 446 LUTRAM、20.5 BRAM、78 DSP，完整 Complex/回压/共享 stream
回归退出 0。响应队列允许同拍出入，没有人为引入 II=2，但完整面积增加 1,074 LUT
且 setup 恶化，故保留两项响应缓存。最差路径落在 legacy qact cache key 到量化
DSP 输入；不能仅根据 FIFO 子模块 FF 减少就推断全引擎变小。

单路发射的独立 word golden 18,432 次通过，真实 FP16/定点任务的发射区间占用率
为 86%/89%，但周期增至 1,212/4,636，面积增加 237 LUT、77 FF；因此不采用。
更关键的是内部算术层级从 3,222 变成 3,225 LUT，未删除预期的另一条 FP16 算术链。
其原因是 FP32 仍需低 32 bit，单路 FP16 上半 16 bit 仅由运行时模式选择清零；
不能指望综合器跨越流水寄存器自动证明该模式下的恒零。后续需显式参数限制 FP16
lane 的 unpack/对齐/规格化/舍入结构，同时保留 FP32 四块乘法拼接，保持数值和字接口。

证据分别为 `.work/complex_mode_fp16_response_slot_20261011/` 和
`.work/complex_fp16_single_20261012/`。更多驻留块的后续功能实验发现 length=511
分块加法溢出，必须先修复再评估，不把尚未验收的候选登记为生产面积或性能。


### 2026-10-12：Complex 位宽匹配、控制快照和尾数乘法共享对照

所有数字均为 xc7a200tfbg484-3、125 MHz/8 ns、0.200 ns uncertainty、Default
通用 Complex OOC，功能开关未按模型裁剪。已提交比较基线为 45,896 LUT、
27,929 FF、20.5 BRAM tiles、78 DSP、446 LUTRAM；setup +0.013 ns、TNS 0。

| 独立候选 | LUT | FF | setup WNS/ns | 结论 |
| --- | ---: | ---: | ---: | --- |
| 8-slot scalar | 46,309 | 28,142 | −0.352 | 6 slots 更小且足够供数 |
| 8-slot credit-cut | 46,323 | 28,142 | −0.100 | QACT 组合比较仍为关键路径 |
| 6-slot credit-cut | 45,592 | 27,743 | −0.100 | 时序不满足 |
| 6-slot KEEP multiply inputs | 46,798 | 27,777 | −0.569 | 面积与时序都退化 |
| QACT match snapshot | 45,619 | 27,750 | −0.122 | 宽功能比较进入统计链 |
| 4 independent function flags | 46,423 | 27,782 | +0.061 | 较主线 +527 LUT |
| 3-bit semantic function enum | 46,401 | 27,780 | −0.010 | 面积和 setup 均未通过 |
| 5-bit admitted function snapshot | 46,093 | 27,784 | +0.120 | 较主线 +197 LUT |

五块驻留的定点用例 4×255 元素为 4,096 次微操作/4,346 周期（94.25%），
未通过流水门禁，未运行 OOC；六块候选保留。增大缓冲、修改寄存边界及功能预解码
不必然减少 LUT，失败版本只留证据，不替换正式模块。功能和利用率解释另记《NPU功能优化日志》。

| 尾数/响应队列候选 | LUT | FF | LUTRAM | DSP | setup WNS/ns | hold WHS/ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单尾数完整乘积，保持旧输出 FIFO | 46,106 | 27,849 | 446 | 76 | +0.120 | −0.041 |
| 单尾数完整乘积，浅输出 FIFO 寄存器存储（采用） | 46,197 | 28,268 | 398 | 76 | +0.120 | +0.010 |

两者 BRAM 均为 20.5 tiles。完整乘积相对 5-bit 快照分块乘法候选减少 2 DSP、
但增加 13 LUT/65 FF；它简化共享结构，不应声称降低 LUT。浅响应队列的寄存器
存储再增加 91 LUT/419 FF，减少 48 LUTRAM，并消除原 6 个 hold 违例；最终
setup TNS/hold THS 均为 0。相对已提交基线，采用版本增加 301 LUT/339 FF
（LUT +0.66%），减少 48 LUTRAM/2 DSP。

本轮按流水利用率和完整 OOC 时序采用，明确计入面积成本；不能将 46,197 LUT
记作 35,000 LUT 目标已达成。Matrix 保持 43,686 LUT，两计算引擎合计 89,883 LUT，
尚不满足此前 80,000 LUT 预算；这里不是全 SoC 资源或实现报告。所有功能开关
仍通用，未删除指令或修改 CPU/SoC 配置。证据位于
`.work/complex_fp16_native_product_20261012/candidate/` 和
`.work/complex_fp16_native_fifo_20261012/candidate/`。


### 2026-10-12：Complex 复用 descriptor 功能视图判负

保持 `74abea0` 的通用配置、125 MHz/0.200 ns uncertainty/Default、xc7a200tfbg484-3
不变，仅删除 5-bit 功能快照并复用 descriptor 低位视图。OOC 为 46,317 LUT、
28,262 FF、398 LUTRAM、20.5 BRAM tiles、76 DSP；相对采用版本增加 120 LUT，
只减少 6 FF。setup −0.555 ns/TNS −4.113 ns/18 失败端点；hold +0.010 ns/THS 0。
功能和 78 条引擎周期记录均通过，不代表综合可采用。候选判负，主线继续保持
46,197 LUT/28,268 FF、setup +0.120 ns、hold +0.010 ns 的已验收版本。
不将寄存器数量下降等同于面积优化，后续裁剪必须同时满足 LUT 和时序门禁。
报告及冻结源清单在 `.work/complex_fp16_descriptor_view_20261012/candidate/`。


### 2026-10-12：Complex 按字段阶段 CE，净减 821 LUT

xc7a200tfbg484-3、125 MHz/8 ns、0.200 ns uncertainty、Default generic OOC，
功能配置与 `74abea0` 完全相同：45,376 LUT、28,278 FF、398 LUTRAM、
20.5 BRAM tiles、76 DSP。相对 46,197 LUT 基线净减 **821 LUT（1.78%）**，
FF 增加 10；setup +0.098 ns/TNS 0、hold +0.010 ns/THS 0。
兼容路径从 14,588 降至 13,703 LUT，控制寄存器层级从 10,304 降至 9,253 LUT；
层级数字反映重建后的输入逻辑归属，不能直接当成文件本身的门数。
没有削减 PE、指令或精度，生产功能与周期回归通过，采用并提交。

独立的显式 QPARAM 数据选择候选虽然功能及周期通过，资源却为 46,744 LUT、
28,267 FF、398 LUTRAM、20.5 BRAM、76 DSP，setup +0.157/hold +0.010 ns；
较原基线增加 547 LUT，面积优先而判负，不合入。

Matrix 保持 43,686 LUT，两引擎目前合计 **89,062 LUT**，距 70,000 LUT
仍有 19,062 LUT 缺口，尚未达到目标或证明 FPGA 全 SoC 部署通过。
配置、完整资源/时序报告和源码身份在
`.work/complex_register_ce_20261012/candidate/`；反例在
`.work/complex_qparam_mux_20261012/candidate/`。


### 2026-10-12：Complex 显式单热状态编码面积判负

保留 49 个执行状态及全部转换，将内部 state_t 改为 49-bit 单热编码，阶段分支
用对应状态位直接选择；指令 ABI 和运算顺序不变。远端完整 Complex、正常/回压、
非法高位别名和共享流水回归通过，78 条引擎周期记录与 46,197 LUT 基线相同。

同一 xc7a200tfbg484-3、125 MHz/0.200 ns/Default 通用 OOC 为 46,710 LUT、
28,293 FF、398 LUTRAM、20.5 BRAM tiles、76 DSP，setup +0.157 ns/TNS 0、
hold +0.010 ns/THS 0。相对实验共同基线增加 513 LUT、25 FF，面积优先而拒绝
合入。不能因为 packed 状态没有被自动识别为 FSM，就预设单热编码必然更省面积。
采用版本仍为阶段写使能的 45,376 LUT；源码和报告位于
`.work/complex_onehot_state_20261012/`。


### 2026-10-12：Matrix 三数组阶段 CE 判负及 Complex 空连接复核

Matrix 实验仅门控 partial、output_code、common_shift 数组，保留 Direct/profile
并行响应的逐拍提交。功能与 Direct 多位宽回归通过，但同一 125 MHz Default
通用 Matrix/Vector OOC 为 44,442 LUT/37,238 FF/71 DSP，较 43,686 LUT 基线
增加 756 LUT、43 FF；setup −1.143 ns、TNS −26.598 ns/33 端点，hold
−0.011 ns/16 端点。最坏路径为 GROUP_REQUANT state_q[2]→state_q[3]，
23 级逻辑（包括 6 个 CARRY4）。判负，不合入；不能把 Complex 的 CE 收益
直接外推到含并行回包的 Matrix 控制器。源码与报告在
`.work/matrix_array_ce_20261012/`。

Complex 删除 25 个未消费输出网并改为空连接，125 MHz 通用 OOC 与采用的
CE 版本完全相同：45,376 LUT/28,278 FF/398 LUTRAM/20.5 BRAM/76 DSP、
setup +0.098/TNS 0、hold +0.010/THS 0。清理不增加资源，功能及周期
复核通过，采用；没有将已被综合工具裁剪的无用网记作 LUT 优化收益。
报告在 `.work/complex_unused_outputs_20261012/candidate/`。
两引擎合计仍为 89,062 LUT，70,000 LUT 目标尚未完成。


### 2026-10-12：符号扩展判界的整数饱和写法判负

将 clip_to_dtype 的两个 64-bit 大小比较改为高位是否等于目标符号位的检查，
边界仍为 INT4/8/16/32 的标准有符号范围。Yosys SAT 对所有确定值 64-bit
输入及四种 dtype 的数学关系证明通过，实际 package 的 924,332 个边界、
区间枚举和随机用例通过，Matrix 与 Complex 功能回归也通过。

但同一 125 MHz/0.200 ns/Default、xc7a200tfbg484-3 通用 OOC，Complex 为
45,445 LUT/28,278 FF/76 DSP，较 45,376 LUT 主线增加 69 LUT；setup
+0.157/TNS 0、hold +0.010/THS 0。Matrix/Vector 为 43,764 LUT/37,195 FF/
71 DSP，较 43,686 LUT 主线增加 78 LUT；setup +0.047/TNS 0、hold
−0.011/16 端点。两者面积均退化，不采用；不能把数学表达式更简单当作
FPGA LUT 一定减少。主线仍合计 89,062 LUT，70,000 LUT 目标保持未完成。

证明、实际 helper 用例、完整功能日志、冻结源清单及报告位于
`.work/complex_clip_sign_fit_20261012/` 和
`.work/matrix_clip_sign_fit_20261012/`。

### 2026-10-12：Complex RMSNorm/A8 共享乘法、行缓存连续读及舍入网络

通用配置保持全部指令，四条 INT16 乘法 lane 在首遍 source 平方、gamma 乘积和第二遍
缓存乘积间复用；清除第二遍已不可达的 L1 重读分支、自增但未消费的计数器和读写轮转
寄存器。首遍只读 L1、第二遍从两个标准 BRAM 行缓存读取并向 L1 写回，回归增加阶段
互斥与“不残留首遍读响应”的断言。不缩小行缓存，不针对某个模型删算子。

直接组合复用虽然功能通过，却把 RAM→选择→乘法→abs 连为一拍，125 MHz WNS
−0.879 ns。仅共享版本为 45,671 LUT/72 DSP；加 shift-jam 后为 45,396 LUT/72 DSP；
再删除旧 L1 分支为 45,233 LUT/68 DSP，仍是 −0.879 ns，全部不采用。采用版本增加
可反压操作数寄存，乘法输入与 abs/归约分开；输出仍为四元素/拍的弹性流水。

| 同条件通用 OOC | LUT | FF | DSP | BRAM | LUTRAM | setup WNS | hold WHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 上一采用版本 | 45,376 | 28,278 | 76 | 20.5 | 398 | +0.098 ns | +0.010 ns |
| 本次操作数寄存版本 | 45,168 | 28,296 | 68 | 20.5 | 398 | +0.090 ns | +0.010 ns |

均为 xc7a200tfbg484-3、125 MHz、uncertainty 0.200 ns、Default、Vivado 2024.2、
maxThreads=2；TNS/THS 均为 0。净减 208 LUT、8 DSP，增加 18 FF，无 BRAM/LUTRAM
增长。RMSNorm/A8 子模块从 3,988 LUT/28 DSP 降为 3,778 LUT/20 DSP。

正常 896 元素任务从 1,798 降至 1,577 周期，访存反压场景从 1,866 降至 1,646。
缓存乘积稳定段连续 224 组/224 拍；包含同步读、流水填充和排空的量化段为 230 拍，
有效元素利用率 896/(4×230)=97.391%。7 元素正常任务从 910 变为 911 周期；不能
据长行指标宣称短行、FP32 标量数学或整个 Complex 都达到 95%。首遍、标量 scale
生成、状态发布不在该量化段窗口内。所有数值、尾部、发布顺序及错误状态回归通过；
57-bit/8-bit shift 的舍入辅助位形式等价证明和 229,696 组实际 RTL 检查通过。

冻结源、生产源 61 文件一致性、回归及资源报告：
`.work/complex_rms_operand_pipeline_20261012/`。其他三个反例分别位于
`.work/complex_rms_shared_20261012/`、`.work/complex_rms_shared_jam_20261012/`、
`.work/complex_rms_cache_only_20261012/`。Matrix/Vector 保持 43,686 LUT，两引擎
合计 88,854 LUT，距 70,000 LUT 目标仍差 18,854；全 SoC 部署尚未完成验收。

### 2026-10-12：共享乘法输出复用现有载荷寄存，再减 63 LUT/145 FF

在 `ea9355b` 已通过的四 lane 互斥乘法与缓存连续读基础上，将流水切断点从
新增操作数寄存组移到乘法输出，直接复用原 Pass 2 乘积载荷寄存。首遍平方和
gamma 乘积也消费该输出；abs/max 和缩放乘法分别在后级执行。阶段、group 与
有效 lane 数由 package 打包标签同步携带。没有额外操作数寄存组或第二套乘积
寄存，不引入 DSP 专用模块、属性或 wrapper。

同一通用 125 MHz/0.200 ns/Default/xc7a200tfbg484-3 OOC：45,105 LUT、
28,151 FF、68 DSP、20.5 BRAM、398 LUTRAM，setup +0.075 ns/TNS 0，
hold +0.010 ns/THS 0。较操作数寄存版本再减 63 LUT、145 FF；较本轮起点
45,376 LUT/28,278 FF/76 DSP 累计减 271 LUT、127 FF、8 DSP。BRAM 与
LUTRAM 均未增长，原负 setup 路径已被寄存器切断，采用。

896 元素正常任务 1,576 周期（起点 1,798），反压场景 1,643 周期（起点
1,866）；7 元素正常任务 910 周期，与起点相同。稳定段 224 组/224 拍；
包含同步缓存读与填充/排空的量化段 229 拍，896/(4×229)=97.817% 有效
lane 利用率。该口径不包含首遍归约、标量数学及状态发布，不能宣称全任务
或所有 Complex 算子都达到 95%。功能、尾部和发布顺序回归通过，61 个生产
源码与冻结源一致。证据：`.work/complex_rms_product_pipeline_20261012/`。

Matrix/Vector 保持 43,686 LUT；两引擎累计 88,791 LUT，距 70,000 目标
尚差 18,791 LUT，全 SoC 资源与布局布线时序仍须继续验收。

### 2026-10-12：Complex 逐字段写事件，净减 3,646 LUT

面积分析不能把寄存器层级内的 LUT 全部认作存储：Vivado 重建层级会把上游
选择/算术逻辑归到寄存器的输入锥。此前 Complex 控制寄存器及其输入锥为
9,253 LUT。按 admission/load/compute/math/retire 大阶段 CE 更新时，阶段内部
仍有大量宽数据保持选择；本轮改成显式、逐字段真实写事件。

新增 `npu_complex_register_write_pkg`，99 个目标字段形成 123-bit 掩码，qparam
16 个 word、LUT cache key 七个 word 和 FP lane sum 四个 word 分别使能。五个
阶段在执行对应赋值时同时置写事件；未写字段的 D 可不关心，寄存器保持。
state/status/fault/descriptor/opcode 的原提交合同不变；无新增状态、指令或周期。

| 同条件通用 Complex OOC | LUT | FF | setup WNS | hold WHS | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| 本轮主线起点 `52f33f6` | 45,105 | 28,151 | +0.075 ns | +0.010 ns | 基线 |
| 精细 CE、阶段输出仍默认反馈旧值 | 44,762 | 28,087 | +0.019 ns | +0.010 ns | 可用但收益有限 |
| 精细 CE、未写字段 D 不关心 | 41,264 | 28,053 | +0.075 ns | −0.017 ns | hold 未通过，不采用 |
| 仅平方和保留阶段反馈，其余精细 CE | 41,459 | 28,043 | +0.075 ns | +0.010 ns | 采用 |

条件均为 Vivado 2024.2、xc7a200tfbg484-3、125 MHz、0.200 ns uncertainty、
Default、maxThreads=2。采用版 TNS/THS=0，DSP=68、BRAM=20.5、LUTRAM=398，
这些资源不增加。净减 3,646 LUT（8.08%）、108 FF，全部通用算子和 PE 保留。
控制寄存器层级及输入锥从 9,253 降至 6,141 LUT，兼容路径从 13,707 降至
10,423 LUT；不要把这种层级归属变化当作各模块可独立相加的收益。

min-path DCP 报告证明原 48 个 hold 违规均是 stat_sumsq 的快速 carry 反馈。
仅对该 64-bit 平方和恢复 admission/compute 阶段保持选择，增加 195 LUT，
换回正 hold；没有加 false path、缩小统计位宽、插入指令延迟或牺牲 setup。

完整功能、反压、非法编码、共享 FMA 回归通过，72 条周期指标与起点完全
相同；896 元素量化段仍为 229 拍、97.817%。独立旧阶段对照覆盖五阶段、
64 个状态编码及 256 组随机请求，共 81,920 请求、3,866,624 次字段检查；
该测试进入主工程 `complex-field-write-contract`。62 个生产源与冻结源逐字节
一致。一次主工程测试因新 make 目标未同步而失败，补齐后完整命令重新通过，
失败日志保留，未将首次失败当作功能通过。

证据：`.work/complex_field_write_holdfix_20261012/`；两个对照分别为
`.work/complex_field_write_hold_20261012/`、`.work/complex_field_write_x_20261012/`。
Matrix/Vector 保持 43,686 LUT，两引擎合计 85,145 LUT，仍差 15,145 LUT，
70,000 LUT 和全 SoC FPGA 部署验收均未完成。下一大项是审查 Matrix 的
256×34-bit 结果 FF 暂存与其读写选择；是否转为标准 BRAM 须先验证输出握手、
全部拓扑、Padding/旧值合同与整体 BRAM 预算，不以估计值替代综合证据。


### 2026-10-12：Complex 量化乘法位宽与互斥载荷复用

采用通用 Complex profile，xc7a200tfbg484-3、125 MHz、uncertainty 0.200 ns、
Vivado 2024.2 Default、general.maxThreads=2，冻结 62 个生产源。
QMUL 的路由只允许相同 INT8/INT16 输入输出类型，量化校验要求 INT16 零点为零；
用 17 位有符号中心值替代 32 位乘法输入，保留乘积低 32 位合同。QMUL 的乘积与
QADD/REQUANT 的中间输入互斥，共用一组 32 位载荷寄存器，不新增流水级。
QADD 的两个独立输入缩放连续发射，仅最终相加等待第二输入缩放返回。

| 指标 | `740248e` 基线 | 本候选 | 差值 |
| --- | ---: | ---: | ---: |
| LUT | 41,459 | **41,387** | **−72** |
| FF | 28,043 | **27,884** | **−159** |
| DSP | 68 | **64** | **−4** |
| BRAM36 等效 | 20.5 | 20.5 | 0 |
| LUTRAM | 398 | 398 | 0 |
| setup WNS / TNS (ns) | +0.075 / 0 | +0.075 / 0 | 保持通过 |
| hold WHS / THS (ns) | +0.010 / 0 | +0.010 / 0 | 保持通过 |

远端冻结源回归及生产 `complex complex-throughput`（含反压）通过，独立共享 FMA
回归通过。新增流水监视器检查六拍有效位传递、独立阶段连续发射、最终求和只读已提交
输入及窄乘法输入的可表示性。合法 INT8/INT16 中心值的符号扩展合同经 SAT 证明；
这是位宽证明，未将已终止的直接 32×32 乘法 SAT 搜索当作证明通过。

普通 INT8 256 元素 QADD：1,199→1,007 拍；INT16：1,999→1,615 拍。
95% 不是整个 Complex 已达成的指标：本候选 QADD 8 元素计算段仍为 12 次发射/24 拍，
存在依赖及填充/排空气泡。RMSNorm/A8 长行量化段保持 97.817%，长 FP16 流保持既有
约 96%–98% 有效利用率。下一步针对元素对而非整块等待，再验证面积与时序。
证据：`.work/complex_quant_match_20261012/`。155 个生产 RTL 模块最大 994 行有效代码。
Matrix 基线仍为 43,686 LUT，合计 **85,073 LUT**，距 70,000 目标 **15,073 LUT**；
本里程碑不构成全 SoC 部署或所有指令 95% 利用率验收。

同轮独立反例：Dynamic A8 的 40 位移位、guard/sticky 改为通用桶形辅助组件，
全输入 SAT 与功能回归通过，全部周期保持；但通用 OOC 为 **41,613 LUT/28,049 FF**，
比基线增加 154 LUT/6 FF，DSP/BRAM 未降，setup/hold 均通过。故该独立候选暂不合入。
证据：`.work/complex_dynamic_round_20261012/`。只因底层写法更整齐不能宣称面积更低。


### 2026-10-12：QADD 末段改为按元素对依赖发射

在 `d94251b` 上，最终缩放只等待当前两个元素对应的输入返回，不再等待整块第二输入。
响应按既有顺序提交，阈值为 `compute_rsp >= compute_issue - block_elements + 2`；
新增流水监视器逐对验证两份 scaled 值已经提交，避免把同拍尚未更新的寄存值提前读走。
没有新增队列、PE 或流水级。正常/反压完整引擎及共享 FMA 通过，62 个冻结源与主工程一致。

通用 125 MHz OOC：**41,369 LUT /27,882 FF /64 DSP /20.5 BRAM /398 LUTRAM**；
相对上一里程碑再减 **18 LUT、2 FF**，setup +0.075/TNS0、hold +0.010/THS0 ns。
256 元素 INT8 QADD **1,007→911 拍**（原基线 1,199，减少 24.02%）；
INT16 **1,615→1,551 拍**（原基线 1,999，减少 22.41%）。反压分别为 913/1,553 拍。
8 元素计算段为 12 次发射/21 拍（57.143%），仍未完成通用量化流水 95% 验收。
证据：`.work/complex_quant_ready_20261012/`。Matrix/Vector 基线 43,686 LUT，
二者合计 **85,055 LUT**，距 70,000 目标 **15,055 LUT**。


### 2026-10-12：Dynamic A8 有效尾数乘法与量化输入载荷共享

`q31_from_scale` 生成的乘数恒为 `{0,1,fraction[22:0],7'b0}`，八条 INT8 lane
只乘 24 位有效尾数，固定七个零位在乘积末端补回；40 位乘积、exponent、RNE 和饱和
合同保持。每条 lane 使用标准 `npu_unsigned_round_shift`，没有将八条物理流水时分复用。
QMUL 第一中心值与其它量化操作的输入共用 `input_value`，删除独立 center0 17 位寄存组；
运算仍用有符号 17 位切片，避免 part-select 默认为无符号导致负数乘积错误。

同一通用125MHz配置的独立实验，不能把各行差值机械相加：

| 候选 | LUT | FF | DSP | 结论 |
| --- | ---: | ---: | ---: | --- |
| 仅桶形移位 | 41,613 | 28,049 | 68 | 相对740248e面积增加，不单独采用 |
| 桶形移位+24位尾数乘法 | 41,353 | 27,979 | 60 | 静态乘数位宽精简正向 |
| 与逐对QADD流水组合 | 41,264 | 27,818 | 56 | 组合改善 |
| 再共享QMUL输入载荷（采用） | **41,202** | **27,784** | **56** | 最优已验证候选 |

采用版相对 `642c42c` 再减 **167 LUT、98 FF、8 DSP**；相对 `740248e` 总共
减 **257 LUT、259 FF、12 DSP**。仍为20.5 BRAM36等效、398 LUTRAM，setup **+0.075/TNS0**、
hold **+0.010/THS0 ns**，OOC125MHz通过。未缩小正常运行的数值范围。

40位移位辅助位合同全输入SAT通过，8×24位乘积补零与旧乘积SAT通过；合法中心值符号
扩展SAT通过。生产完整Complex正常/反压、非法配置、尾部及冻结源共享FMA测试通过，
62个生产模块与冻结源一致。更新引擎bench，用独立宽商/余数验证实际使用的移位组件，
避免因删除旧内部function而使测试失去数值检查。指令和软件参数ABI无变化。

所有已测任务周期保持逐对QADD版本；RMSNorm/A8长行量化段97.817%、FP16长流约96%–98%，
通用QADD计算段57.143%，后者仍需跨beat持续发射。证据：
`.work/complex_quant_input_share_20261012/`，形式证明在上述独立候选目录内。
Matrix主线43,686 LUT，二者合计 **84,888 LUT**，距70,000仍差 **14,888 LUT**。

本轮已同时启动Matrix与Complex OOC：Matrix尝试结果暂存BRAM化、符号检查短路径和
同一加法器共享；Complex尝试载荷免复位。候选未验收前不记为生产结果。


### 2026-10-12：Matrix / Complex 并行 OOC 反例与后续流水试验

统一使用通用功能开关、xc7a200tfbg484-3、125 MHz、0.200 ns uncertainty、
Vivado 2024.2 Default、每个 Vivado 两线程。Matrix 和 Complex 同时启动独立 OOC，
未在 CPU/SoC 上裁剪功能或按 Qwen 特化。

| Matrix 候选（均未采用） | LUT | FF | setup WNS / TNS ns | hold WHS / THS ns |
| --- | ---: | ---: | --- | --- |
| 结果暂存分bank BRAM+正确compact-C旁路 | 42,304 | 31,086 | −0.528 / −6.612 | −0.011 / −0.171 |
| 上字符号按返回列选择 | 43,065 | 31,138 | −0.032 / −0.541 | −0.011 / −0.171 |
| Scalar兼容累加统一选择加数 | 43,077 | 31,138 | −0.032 / −0.541 | −0.011 / −0.171 |
| Scalar兼容累加改carry-save | 43,022 | 31,201 | −0.032 / −0.541 | **+0.048 / 0** |
| 上字符号在低字返回时登记 | 42,582 | 31,187 | −0.382 / −1.363 | +0.048 / 0 |
| FINAL指数差与宽移位分拍 | 42,267 | 31,169 | −1.786 / −60.268 | +0.048 / 0 |

上述 Matrix 均为71 DSP、37.5 BRAM36等效、零LUTRAM；生产基线43,686 LUT、
37,195 FF、29.5 BRAM36。分bank结果暂存删除8704位大FF结果表，保留首两行小旁路，
原始部分和/compact访问不重复准备。普通整tile输出增加约49拍；M1和W6分块部分和
用例保持先前周期（例如W6 K2048为4741拍）。不把FF减少当作LUT自动减少。

四种累加加数合并没有明显面积收益，综合器已大量共享；carry-save三操作数压缩器
经全输入64位SAT证明，修复了accum寄存器短carry hold反馈。Setup剩余路径分别为
公共指数选择/宽移位检查和Direct结果prepared→panel仲裁→Group状态反馈。
FINAL分拍虽修复前者，后者变成20级关键链，因此仍判负，不能因面积下降而合入。
最新试验将结果prepared改为明确的packet valid/consume，去掉组合pair匹配跨模块ready链。
它和Complex预取RAM候选同时运行，尚未登记为通过结果。

完整Matrix/Direct、Group FINAL正常/反压和故障列0/3/15、profile、流水组、Vector及
共享阵列并行回归通过。一次递归make错误地回到主Makefile并触发旧Icarus实数比较内部
崩溃，原日志保留；修正为显式冻结源Verilator profile目标后通过，不将该次失败掩盖为PASS。
33/34位结果存储数学scoreboard各190080检查通过（旧接口）；新packet握手仍需更新该
独立测试并重新运行，不能仅凭整体Direct通过省略它。

| Complex独立候选 | LUT | FF | BRAM36等效 | DSP | setup / hold WNS ns | 状态 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 已采用 `123e070` | 41,202 | 27,784 | 20.5 | 56 | +0.075 / +0.010 | 生产 |
| 流水/源/缩放载荷去异步复位 | 41,348 | 27,788 | 20.5 | 56 | +0.075 / +0.010 | 增146 LUT，判负 |
| 两路scaled结果按pair打包1R1W BRAM | 40,851 | 27,262 | 22.5 | 56 | +0.075 / +0.010 | 功能/时序通过，未采用 |

打包scaled存储减少351 LUT、522 FF，但暂回到整块依赖等待以保证同步RAM读时序；
QADD INT8/INT16 256元素预计回到1007/1615拍，后续预取候选必须实测确认并减少该等待。
不能按“RAM更省”忽略吞吐损失。其正常/反压完整Complex回归和现有流水监视器通过。
下一阶段要扩展为整行连续phase调度，消除每个输出beat重复填充/排空，才可能让通用
量化计算段达到95%，当前不宣称已经完成。所有冻结生产模块仍≤1000有效代码行。
证据目录分别以 `.work/matrix_*_20261012/`、`.work/complex_*_20261012/` 保存。


### 2026-10-12：Matrix 结果BRAM、carry-save与包握手流水组合采用

通用Matrix/Vector（Scalar/Vector开启，W4A8_ONLY=0）125MHz OOC：
**42,159 LUT /31,175 FF /71 DSP /37.5 BRAM36等效 /0 LUTRAM**。
相对43,686 LUT/37,195 FF生产基线减少 **1,527 LUT、6,020 FF**，增加8 BRAM36；
setup **+0.160/TNS0**、hold **+0.048/THS0 ns**，不使用false path或放宽约束。

16bank标准1R1W BRAM替换256×34位大FF结果表；首两行小旁路保留raw/compact实时结果，
合法/非法组号、三种拓扑、跨任务旧值保持和全局复位遵循原合同。新增结果包valid/consume
接口，包被panel FIFO接受时清除valid，并与列对推进同沿；删除组合pair匹配导致的
Direct state→结果prepared→panel仲裁→Group state长ready反馈。整个有效包在反压时保持。

兼容累加器四种加数按原优先级选择，carry-save两向量保存同一个64位和；只在消费结果
时传播进位，修复了反馈短carry hold路径。上字校验登记低字符号；FINAL复用已有对齐
寄存字段，先登记指数差再宽移位，每输出列增加一拍准备。保持64位模加、符号扩展、
舍入和数值异常合同，未减少物理PE或裁剪通用操作。

代价与边界：普通整tile结果准备约增加49拍，FINAL每列增加一拍；长K1024计算的
实测steady PE利用率仍为99.9%，不把这项结果推广至所有短矩阵。M1/native块部分和
保持原周期，例如W6 K2048为4741拍。BRAM增长仍需后续全SoC预算核验。

实际生产 `matrix matrix-direct-array-verilator matrix-result-tile-store`、Group FINAL
正常/反压与故障列0/3/15、Vector及共享阵列并行回归退出0；冻结源还覆盖profile/group
pipeline和W4A8 profile。33/34位标准结果包scoreboard各190080检查通过，包含consume
清valid及反压保持。carry-save全输入64位SAT等价通过。全部源列表接入三个新标准子模块；
65个冻结源与生产源码一致，仅一个package注释更新，去注释后代码完全一致。
158个生产RTL模块最多999有效代码行。证据：`.work/matrix_packet_ready_20261012/`。

本里程碑与已提交Complex 41,202 LUT合计 **83,361 LUT**，距70,000目标仍差13,361。
尚未完成全SoC100MHz部署及Complex全部计算段95%验收。


### 2026-10-12：Complex scaled pair BRAM与同步预取组合采用

QADD 的 scaled0/scaled1 由动态索引FF表改为两块标准1R1W BRAM，每字打包相邻两个
INT32结果，同时供应两条Q31 lane。读地址在本对消费时预取下一对；ready寄存标记
该字已在此前时钟提交，避开同址READ_FIRST碰撞，不依赖RAM写穿透或额外读端口。
原缩放/舍入值、有效长度和错误合同保持，物理乘法器数及每拍两lane能力不变。

通用125MHz OOC为 **40,893 LUT /27,265 FF /56 DSP /22.5 BRAM36等效 /398 LUTRAM**；
相对 `123e070` 减 **309 LUT、519 FF**，增加2 BRAM36。setup **+0.075/TNS0**、
hold **+0.010/THS0 ns**。单独无预取的RAM候选虽更小（40,851 LUT），等待整块；
采用版用42 LUT/3 FF换取较早的逐对供数，不直接采用其更差吞吐。

同步读代价明确：256元素INT8 QADD **911→943拍**（+3.51%，仍较原1199少21.35%）；
INT16 **1551→1615拍**（+4.13%，仍较原1999少19.21%）。反压为955/1638拍。
这里按面积优先采用小幅任务延时增加，未宣称不损失实际性能；下一步扩展整行连续phase
调度以消除每个beat反复填充/排空，而不能将局部连续发射等同于整段95%。

远端实际生产正常/反压、非法参数、尾部、动态A8发布回归通过，冻结源共享FMA通过。
六拍有效位及QADD输入提交/窄乘法范围监视器继续通过；62个冻结生产源与主工程
逐字节一致。既有RMSNorm/A8长行量化段97.817%及长FP16流95%门禁保持。
证据：`.work/complex_scaled_ram_prefetch_20261012/`。

与Matrix 42,159 LUT合计 **83,052 LUT**，距70,000仍差 **13,052 LUT**；
两引擎BRAM36等效合计60，后续全SoC必须核验L1及其余模块总BRAM，不以OOC代替部署验收。
本轮Matrix和Complex各自产生正向已提交里程碑，不只综合其中一个引擎。


## 2026-10-24：Matrix 最终 RNE 连续模式的叶级面积

同一RNE源码、VU13P-2、5ns/.2ns uncertainty、2综合线程下，PIPELINED=0与1分别为
472/464 LUT、均142 FF，DSP=0、BRAM=0。连续模式减少8 LUT（1.69%），没有复制
缩放乘法器；setup WNS为+3.150/+3.149ns。该隔离综合只有clock约束，不含父上下文
IO预算及布局布线，因此不能证明完整Matrix/SoC时序通过，也不推断总Matrix面积减少8 LUT。
完整FINAL列流水另有标签/控制成本，正在单独综合整个Matrix/Vector。

源码及性能提交f3d2c5c。远端证据：
`.work/logs/vu13p_timing_20261023/matrix_final_rne_stream_synth.log`，
`/tmp/npu_goal_20261024/matrix_final_stream/rne_synth_{0,1}/{utilization,timing}.rpt`。
完整功能/周期结果放在 `Matrix与Complex吞吐剖析记录.md`，不在面积日志重复。

## 2026-10-24：Q31 行级后处理及 Matrix FINAL 版本资源核验

同一VU13P-2、5ns/.2ns uncertainty、2线程、clock-only OOC下，将块式Q31后处理
改为行级同步BRAM缓存与寄存阶段/行内索引，算术lane和数值合同不变：

| Q31 后处理叶级 | 块式参考 | 行级流水 |
| --- | ---: | ---: |
| LUT | 3045 | 2860 |
| FF | 1913 | 1402 |
| BRAM36等效 | 2 | 6 |
| DSP | 10 | 10 |
| LUT RAM | 0 | 0 |
| 综合setup WNS/ns | +1.753 | +1.824 |
| 综合hold WNS/ns | −0.149 | −0.149 |

LUT减少185（6.08%）、FF减少511（26.71%），代价是4块BRAM36等效。两条Q31缩放及
QMUL中心值乘法器保留，没有新增DSP。输入、scaled中间结果及输出bank均用标准同步
RAM模块，未以大型LUT RAM换面积。不能将叶级差值直接视为完整Complex差值，hold及
真实父上下文IO/布局布线仍须核验。首轮未登记阶段/索引的行级写法为3126 LUT、
1352 FF、setup−.461ns，因时序回退判负；寄存控制后才作为当前正向实现。

远端证据 `complex_quant_row_stream_synth.log`（失败控制写法）与
`complex_quant_row_stream_v3_synth.log`（同约束块式/行式对照），原始报告位于
`/tmp/npu_goal_20261024/quant_row_stream_v3/synth_{block,row}/`。
吞吐、功能及故障测试放在 `Matrix与Complex吞吐剖析记录.md`，不以面积日志替代。

此前已提交的Matrix FINAL列流水，全Matrix/Vector综合结果为56719 LUT、58168 FF、
9 BRAM36等效、143 DSP，通用多位宽16物理PE、scalar关闭/vector开启。目标同为
VU13P-2、5ns/.2ns uncertainty；setup+0.687ns/TNS0，综合hold−.171ns/26016端点。
这是完整Matrix/Vector综合结果，不能替代布局布线通过，也没有与不同配置的旧面积
比较后宣称面积下降。证据 `matrix_final_stream_v2_ooc_complete.log` 与
`/tmp/npu_goal_20261024/matrix_final_stream_v2/ooc_complete_results/`。


## 2026-10-24：共享FMA的FP32重量化流增量资源

新通用FP32重量化行流复用既有FMA/math客户端，不新增浮点乘法器/EXP；存储使用四个
32×32同步1R1W BRAM bank，转换复用标准FP32→整数模块。VU13P-2、5ns/.2ns、2线程
叶级综合：1500 LUT（其中1493 logic、7 SRL、0 distributed RAM）、1711 FF、4 RAMB18
即2 BRAM36等效、0 DSP。setup+2.219ns仅为综合结果。
该叶级报告不包含被复用的共享FMA/math，也不代表完整Complex面积下降；新增转换与
队列的全核资源、物理setup/hold仍待 `complex_fp32_requant_production_impl.log` 核验。
身份见 `.work/vu13p_goal_20261024/fp32_requant_production/manifest.json`，详细资源报告
为远端 `/tmp/npu_goal_20261024/fp32_requant_stream_v3/synth/utilization.rpt`。


## 2026-10-24：连续行读取器信用/字节游标寄存

将宽退休计数的输出字节减法和I-R在途控制分离为直接游标及小位宽P计数，I/R仍保留
结束校验。16KiB、MAX_OUTSTANDING=8、VU13P-2、5ns/.2ns同配置叶级OOC：
211→177 LUT（−16.11%），102→121 FF，15→12 CARRY8，RAM/DSP/LUTRAM均0；
综合setup+3.052→+3.192ns。完整Complex与独立Online数值回归通过，276条提交digest
与原基线相同。完整物理收益仍待路由报告，见吞吐剖析记录及row_reader_cursor归档。

## 2026-10-25：通用流式 PE 的 48-bit 等价状态折叠

保留原公开低48位语义，将 seed 与 dot 的独立存储/读出相加折叠为同一模48累加状态。
所有数据类型与每拍乘法数保留；不是删除低精度/大位宽模式。4-context 单 PE 的同配置
布局布线对照为 VU13P-2、200MHz、0.2ns uncertainty、1ns输入/输出、STREAM_GROUP_INIT=1、
PIPELINED_PRODUCT=1：

| 实现 | LUT | FF | setup WNS/ns | hold WHS/ns |
| --- | ---: | ---: | ---: | ---: |
| 独立 seed/dot | 1105 | 395 | +0.288 | +0.095 |
| 等价模48状态 | 719 | 201 | +0.282 | +0.059 |
| 16-context，独立 seed/dot | 2645 | 1551 | +0.252 | +0.058 |
| 16-context，等价模48状态 | 1472 | 778 | +0.125 | +0.086 |

LUT减少34.93%，FF减少49.11%，两者TNS/THS均0。原始报告位于远端
`/tmp/npu_timing_final_20261025/pe_ooc/{baseline4,candidate4}/`，工具maxThreads=2。
该对照只证明4-context叶级资源下降，不将其线性相乘作为完整Matrix的实测面积。
16-context PE 对照也已完成，LUT下降44.35%、FF下降49.84%，TNS/THS均0；其余条件相同。
完整Matrix/Complex结果继续单独核验。功能及seed时序边界说明见功能日志。
