# NPU 面积优化日志

本文件**只**记录面积、资源映射、综合告警和静态时序收敛。RTL 功能、指令、编译器、Driver、CModel、SoC、模型导出和部署验证统一记录在 [NPU功能优化日志](NPU功能优化日志.md)。

## 记录规则

验收器件为 `xc7a200tfbg484-3`；时钟周期 10 ns，clock uncertainty 0.2 ns，I/O delay 1 ns。当前全核目标为 Slice LUT < 45,000，统一 Matrix/Vector 计算域阶段预算约 25,000 LUT。面积正向修改必须在同一顶层、约束、工具版本和参数下做冻结 A/B 综合；只有 LUT 净减且 WNS、吞吐约束不退化，才可作为正向优化提交。

记录必须包含综合范围、LUT/FF/BRAM/DSP、WNS（必要时 TNS/失败端点）、报告目录和已知局限。OOC 只能作为模块决策证据，不能代替全核 100 MHz 验收。功能回归是面积改动的前置门禁，其完整内容不在本文件重复。

多位宽 PE 的面积筛选保持 16 个 4×4 基础乘法 leaf、共享重组和分段累加的方向；INT4/INT8/INT16 的目标吞吐及可配置阵列形状属于功能合同，见功能日志。INT4 是否映射 DSP 由综合器选择；任何候选不能依靠牺牲吞吐换取资源数字。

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
| 2026-09-29 SoC A200 120 MHz（Vivado 2024.2，完整 `npu_rv64_soc_top`） | 349,033 LUT（器件上限 134,600）；306,328 Logic LUT、23,644 LUTRAM；363 RAMB36 + 4 RAMB18；WNS -15.049 ns、TNS -151,225.172 ns、154,079 个 setup 失败端点。层级：Matrix/Vector 164,867 LUT、Complex 69,728 LUT、L1BUF 40,483 LUT。 | 失败，不可作为 A200 实现；综合 gate 在布线前拒绝。报告目录：`.work/vivado_soc_xc7a200t_120mhz_ramv2/`；详细审查见 [XC7A200T SoC 120 MHz 综合审查](XC7A200T%20SoC%20120MHz%E7%BB%BC%E5%90%88%E5%AE%A1%E6%9F%A5.md)。 |

## 当前资源结论与下一步

1. 历史全核基线仍为 121,878 LUT、WNS -0.014 ns；FP32 算术复用后的 111,264 LUT 只是 post-synth 候选且 WNS -3.395 ns，不能称为全核 100 MHz 通过。
2. 1 MiB L1BUF 的存储本体应保持 256 RAMB36；外围请求、panel 和仲裁逻辑才是 LUT/FF 压缩对象。任一 BRAM 映射变化必须重新核对 bank 数、RAMB36 数和读写语义。
3. Matrix/Vector 的主要风险仍是多位宽 PE 阵列、动态符号/重组和跨层控制路径。应先在完整阵列、再在全核做冻结成对综合；避免用单 PE、black-box 或局部模块数字外推全核结果。
4. 后续正向提交需附独立 Vivado 报告、资源分布、WNS/TNS、告警/DRC 对比和明确的功能回归链接。功能、编译器、CModel、SoC 与部署事实只追加到 [NPU功能优化日志](NPU功能优化日志.md)。
5. 2026-09-09 MQR1 结果是 `npu_matrix_direct_array_controller` 的 OOC 综合和 `opt_design` 后静态时序，器件为 `xc7a200tfbg484-3`，时钟 10 ns、uncertainty 0.2 ns。最终资源为 6,778 LUT、4,199 FF、22 DSP、0 BRAM，WNS +0.370 ns、TNS 0、setup 失败端点 0。Direct Matrix Icarus 回归和独立 requant 回归均通过；流水只增加量化收尾的排空延迟，阵列计算阶段、32-lane 接收带宽和输出带宽不变。尚未替代完整 Direct engine 的布局布线或 SoC 全局时序验收。
2026-10-01 MQR4 scale-align shared-shifter OOC A/B：ACCUM 既有值/新乘积、TILE_MAX、FIN_ALIGN 与 RED3 的 80-bit 对齐只在互斥状态发生，改为每 lane 一条共享变量移位通路；`ACC_PREP` 提前寄存既有值/溢出，未增 FSM 状态或计算延迟。回归 `make -C rtl/engines matrix-mqr4-exec` 通过，覆盖 MQR4 v2/v3、dense shift、多 tile reduction 与 N=17，phase 周期不变（日志 `.work/logs/mqr4_shared_shifter_regression_final_20261001.log`）。同一当前源码快照、同器件/约束的 Vivado 2024.2 OOC A/B（`xc7a200tfbg484-3`，8.333 ns，0.2 ns uncertainty，`synth_design` + `opt_design`）：LUT 19,270 → 16,493（−2,777，−14.4%），FF 9,606 → 9,623（+17），DSP 均 16，BRAM tile 均 0.5，LUTRAM 均 0；WNS −2.160 ns → −2.031 ns（改善 0.129 ns，但两者仍未满足 120 MHz）。报告在远端 `.work/ooc_mqr4_shared_shift_baseline_20261001/` 和 `.work/ooc_mqr4_shared_shift_current_20261001/`。这是 OOC 正向面积结果，不能外推成整机 70k 达标；SoC 同源综合仍在 `.work/vivado_soc_area_baseline_20261001/`，需继续核对 hierarchy LUT、BRAM/LUTRAM 和全局时序。


### 2026-10-01 MQR1 signed-RNE 面积及时序优化

在当前 MQR1 affine correction INT8 合同上，将每 lane 的 Q31 结果舍入改为有符号算术右移 + guard/sticky ties-to-even，并将商移位与舍入/饱和拆为两级。与同一当前基线 OOC 比较，`npu_matrix_requant_pipeline` 从 27,497 LUT 降至 22,733 LUT（−4,764，−17.3%）；FF 从 15,528 增至 18,729，257 DSP、0 BRAM 不变。XC7A200T、8.333 ns、0.2 ns uncertainty 下 WNS 从 −4.726 ns 改善到 +1.651 ns。增加一拍结果延迟，输入与输出仍保持 32 lane、每周期一组。

验证：远端逐位差分 1,000 个连续输入向量、每向量 32 lane；`tb_npu_matrix_requant_pipeline`、完整 `make -C rtl/engines matrix` 和 Direct Array Verilator 全量回归均通过。完整 Matrix/Vector OOC 正在远端复跑，尚未把子模块 LUT 节省外推成全引擎结果。OOC A/B 目录：`/tmp/npu_matrix_area_20261001/ooc_signed_pipe/`。

2026-10-01 MQR1 affine-correction 与 RNE 合并优化：将 affine correction 拆成并行的 `(accumulator - activation_correction)` 与 `(group_correction - weight_correction)` 两支，在原有流水级寄存后合并；把 64-bit 可变 sticky-window 改为 8 组前缀 OR 与局部 sticky 检查。接口、6 级有效延迟和每周期 32-lane 吞吐不变。远端 XC7A200T OOC A/B（Vivado 2024.2、`xc7a200tfbg484-3`、8.333 ns、0.2 ns uncertainty、`synth_design`+`opt_design`）：LUT 20,217→18,356（−1,861，−9.2%），FF 均 17,705，DSP 317→257，WNS −0.387→+2.142 ns，TNS 0。远端随机逐拍差分 1,000 cycles×32 lanes、`tb_npu_matrix_requant_pipeline` 和完整 Direct Array 回归均通过；Qwen grouped K=1280/4864 场景 `pe_active=pe_available`。候选 SHA-256 `7ab2c7bd537671c965603a88c5b51ee8b009298c433b30fb091dae0cf4c4112f`，完整 M/V OOC 尚待复跑，不能按子模块比例推算整机降幅。报告位于 `.work/mqr1_combined_ab_20261001/out/`，回归日志位于 `.work/mqr1_candidate_verify_20261001/`。

2026-10-01 MQR1 full Matrix/Vector integrated A/B rollback: 在 `npu_matrix_vector_engine` 顶层以同一 Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz/0.2 ns uncertainty、`synth_design`+`opt_design` 比较 MQR1 sticky/RNE 与 affine-correction 合并候选。基线（MQR1 SHA-256 `0542ff258ef7ba831835e91576cbdd24014ab5fe114257e2c009637f676a2732`）为 147,246 LUT、82,112 FF、341 DSP、5 RAMB36+1 RAMB18，WNS −4.738 ns、TNS −2,980.765 ns、1,158 个失败端点；候选（SHA-256 `7ab2c7bd537671c965603a88c5b51ee8b009298c433b30fb091dae0cf4c4112f`）为 156,624 LUT、82,086 FF、281 DSP，WNS −4.918 ns、TNS −3,057.723 ns、1,087 个失败端点。候选净增 9,378 LUT（+6.37%），虽然 DSP 减少 60 个但 LUT 与时序均退化，因此从生产 RTL 撤回。现生产 MQR1 恢复为已综合基线 SHA-256 `0542ff258ef7ba831835e91576cbdd24014ab5fe114257e2c009637f676a2732`。综合报告在 `.work/ooc_matrix_vector_mqr1_combined_20261001/`；Direct Array Verilator 全回归通过，包含 W4A4/W4A8/MQR2/MQR3/MQR4 及 K=256/896/1024/1280/4864 grouped profile，PE active cycles 均等于 available cycles。该试验确认局部 MQR1 LUT/DSP 改善不能外推为整引擎面积改善。

2026-10-01 PE context-valid 候选的完整 Matrix/Vector 顶层 A/B：针对 64 个累加上下文移除 accumulator/seed 的批量 reset/clear，改用有效位控制。独立 PE OOC（`ACCUM_CONTEXTS=64`、`PIPELINED_PRODUCT=1`）曾得到 22,053→19,146 LUT，但在冻结其余 RTL、以 `npu_matrix_vector_engine` 顶层重新综合后结果相反：基线 147,246 LUT、82,112 FF、341 DSP，WNS −4.738 ns、TNS −2,980.764 ns、1,158 个 setup 失败端点；候选 152,719 LUT、82,527 FF、341 DSP，WNS −4.738 ns、TNS −2,961.899 ns、1,146 个 setup 失败端点。净增 5,473 LUT（+3.72%）、FF +415；WNS 不变且仍严重负时序，故候选拒收。层级中 PE array 从 36,706 增至 40,453 LUT（+3,747），Direct controller 本地逻辑从 20,450 增至 21,061。有效位写法没有推断 BRAM/LUTRAM，阵列仍是寄存器实现。功能方面，远端 Verilator `tb_npu_reconfigurable_matrix_vector_array` 与完整 `tb_npu_matrix_direct_array_engine` 均通过，后者覆盖 W4A4/W4A8、MQR2/MQR3、K=256/896/1024/1280/4864 和 PE active=available；功能等价不能抵消面积回退。基线 PE SHA-256 `49c988086772fac5e31ff983fceaed791d4599b2b9439a661ca778b2478cb4bc`，候选 SHA-256 `867af31e5f0f06dbd3d5924572d77b9f8f9493627ce5a4c4337df8f9e49845ed`，MQR1 固定 SHA-256 `0542ff258ef7ba831835e91576cbdd24014ab5fe114257e2c009637f676a2732`。完整报告与冻结源快照位于 `.work/pe_context_valid_mv_ab_20261001/`，综合由远端 Vivado 2024.2 对 `xc7a200tfbg484-3` 以 10 ns、0.2 ns uncertainty 执行 `synth_design`+`opt_design` 得出。该候选不进入生产 RTL。

2026-10-01 Matrix/Vector PE 累加上下文 BRAM 映射候选：将每个 PE 的 64 组 `(64-bit accumulator, 48-bit seed)` 从大规模复位寄存器数组改为 4 个 16×112 true-dual-port BRAM bank；保留 4 路结果上下文读取、每周期 PE 计算吞吐、累加/seed/shift 语义及同地址写转发，数据 payload 不做异步复位。同步读延迟通过 datapath context lookback 对齐。相同冻结顶层 `npu_matrix_vector_engine`、Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz/0.2 ns uncertainty、`synth_design`+`opt_design` A/B：LUT 147,246→138,817（−8,429，−5.7%），FF 82,112→59,705（−22,407），DSP 341 不变，RAM 从 5.5 增至 61.5 RAMB36 等效，LUTRAM 仍为 0。WNS 保持 −4.738 ns；TNS −2,980.765→−2,985.372 ns，失败端点 1,158→1,304，故该候选只确认 LUT/FF 收益，不能称时序通过，需后续继续收敛 TNS。器件 LUT 仍超 XC7A200T 134,600 上限，距离 40,000 LUT 目标很远。`make -C rtl/engines matrix-direct-array`、`make -C rtl/engines outer-pe-packed` 和 `git diff --check` 通过；K=4864 PE active/available 均为 9,728。当前源 SHA-256：PE `14c8e2519baaafd8124fb74e3a2746992d4501ac0f6c717189bf69db73017f1d`，datapath `0e3bba7279ee6c76b8b52d3e8768e3501596ad2b451500019ce4028e9396f36e`。基线/候选报告位于 `.work/pe_context_bram_candidate/out/` 与 `.work/pe_context_bram_candidate/candidate_clean_out/`。

2026-10-01 Direct Matrix 输出打包逻辑压缩：非 compact-row 的量化结果原先依据 `quant_response_count_q` 对 1024-bit 行缓存做动态 variable part-select 写入；现按 INT4/8/16/32 固定宽度将新结果对插到高位、历史结果移位到低位，维持输出顺序、有效元素填零和接收节拍。候选 SHA-256 `4c40763abfadc972deaae27cb0a0a65a541cbbd83704615c4002d646ad43130e`。远端 Verilator `tb_npu_matrix_direct_array_engine` 全量回归通过，覆盖各数据类型、M=1/M>1、累加、尾块和长 K；另外对非 compact 多输出量化打包做 INT4/8/16/32 顺序定向检查。相同 Matrix/Vector OOC 快照、Vivado 2024.2、`xc7a200tfbg484-3`、100 MHz/0.2 ns uncertainty、`synth_design`+`opt_design`：LUT 138,817→95,094（−43,723，−31.5%），FF 59,705→59,699，RAMB36 53、DSP 341 不变；WNS −4.738→−0.732 ns、TNS −2,985.373→−60.593 ns，setup 失败端点 1,304→302。资源已低于器件 134,600 LUT 上限，但 40,000 LUT 目标仍差 55,094 LUT，且时序尚未通过。层次报告中 Direct controller（含 MQR1）33,117 LUT，PE array 26,983 LUT，MQR4 controller 16,990 LUT，Vector 3,062 LUT；剩余优先压缩 PE array 与 MQR4，控制器本次优化不能解释为 PE 算力下降。报告：`ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mv_matrix_controller_pack_corrected_20261001/`；回归日志：`ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/engine_verilator/matrix-direct-array-vlt/test.log`。

2026-10-01 Matrix A/B 双缓冲循环队列压缩：给通用 `npu_sync_fifo` 增加默认关闭的 `CIRCULAR_DEPTH2` 选项，只在 16×64-bit A、B 两个 operand FIFO 启用。深度仍为 2，满队列 push/pop 同拍仍可接收替换；循环 head/tail 不再把完整 1024-bit tail 项复制进 head 寄存器。远端 Verilator FIFO 随机队列模型（1024-bit、10,000 周期，含满队列替换/停顿/clear）和完整 `tb_npu_matrix_direct_array_engine` 通过，测试覆盖 INT4/8/16、M=1/M>1、尾块、长 K、回压及 PE 利用率统计。Vivado 2024.2 完整 M/V OOC 同树冻结 A/B，`xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、`synth_design`+`opt_design`：LUT 95,094→94,032（−1,062，−1.12%），FF 59,699→59,682（−17），RAMB/DSP 不变（53 RAMB36、341 DSP），WNS −0.732 ns、TNS −60.593 ns、302 个 setup 失败端点均不变。A/B 层级报告和 DCP：`ua437-tcp-relay:/media/proj_tmp/Transformer_NPU/.work/mv_circular_fifo_candidate_20261001/{baseline,candidate}/`；远端 FIFO 回归 `.work/matrix_circular_fifo_common/fifo/`，Direct Array 回归 `.work/matrix_circular_fifo_array_test/direct_array/`。功能保持且面积下降，无时序回退，作为正向优化保留。
