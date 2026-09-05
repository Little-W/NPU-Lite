# NPU 面积优化日志

## 记录规则

全核验收器件为 `xc7a200tfbg484-3`，时钟周期 10 ns，clock uncertainty 0.2 ns，I/O delay 1 ns。2026-09-05 按最新目标改为 Slice LUT < 45,000；Matrix 独立阶段目标约 25,000 LUT，Vector 独立统计，二者只在最终集成时与共享存储通路一起综合。保留 16×16 物理 PE、INT4/INT8/INT16 的 16/4/1 MAC/PE/cycle 吞吐、每字节两个 INT4 的字节对齐存储、1 MiB 16-bank 1R1W L1BUF 和全部指令功能；Matrix、Vector 和 Complex 乘法均允许 Vivado 自动映射 DSP，但全核 DSP 不得超过器件容量。INT4 不要求必须映射 DSP，也不允许因映射困难而删减功能或吞吐。矩阵乘法共用 PE，非矩阵额外操作可使用专用硬件。

每项面积修改先运行功能回归，再以修改前后的同一顶层、同一参数、同一约束和同一 Vivado 版本做 OOC 或全核综合。只有 LUT 减少、功能与性能约束不退化的修改才记为正向优化并单独提交。日志记录提交、源码清单、综合目录、LUT/FF/BRAM/DSP、WNS、周期检查和警告变化；OOC 结果不能代替全核结果。

## 基线

| 日期 | 提交/快照 | 综合范围 | LUT | FF | RAMB36 | RAMB18 | DSP | WNS/ns | 说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-09-05 | `.work/vivado_split_round_final_20260905/rtl_snapshot` | 全核 | 121,878 | 47,700 | 263 | 4 | 730 | -0.014 | INT4 恢复、无 DSP 阵列和最新 L1 队列压缩之前的可追溯基线 |

## 正向优化记录

| 日期 | 提交/快照 | 综合范围 | 修改前 LUT | 修改后 LUT | LUT 变化 | FF | DSP | WNS/ns | 验证与说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-09-05 | `439af9f` | 单个流水线 Direct PE OOC | 660 | 635 | -25 (-3.79%) | 115 | 0 | +4.288 | 把 4×4 绝对值移位加法改为无符号 LUT 乘法核加二补码符号修正；`base-mul` 穷举 4×4/8×8、`outer-pe` 16×16 阵列及 Vector fast/serial 回归通过；目录 `.work/outer_pe_probe_unsigned4_correction_20260905_1`。INT4/INT8 每 PE 每步仍完成 4 个乘积，INT16 每 PE 每步完成 1 个乘积。 |
| 2026-09-05 | `2a60d4b` | 单个流水线 Direct PE OOC | 635 | 624 | -11 (-1.73%) | 115 | 0 | +4.288 | 4 位操作数按符号模式扩展为 5 位后直接进入 LUT 乘法器，消除每个 4×4 单元的两条显式二补码修正链；`base-mul` 穷举 4×4/8×8、`outer-pe` 256 PE 阵列、Direct Array INT4/INT8/INT16 回归通过，K=1024 仍为 256 个计算周期；目录 `.work/outer_pe_probe_signed5_mul_20260905_1`。 |
| 2026-09-05 | `442bae5` | 单个流水线 Direct PE OOC | 624 | 608 | -16 (-2.56%) | 115 | 0 | +4.288 | 固定 unsigned×unsigned 和 signed×signed 的 4×4 实例分别使用原生 4 位表达式，混合或运行时符号模式继续使用 5 位扩展，避免常量符号位仍扩大乘法器；4×4/8×8 穷举、256 PE 阵列及 Direct Array 三种 dtype 回归通过；目录 `.work/outer_pe_probe_specialized_mul4_20260905_1`。 |
| 2026-09-05 | `2bb952d` | 单个流水线 Direct PE OOC | 608 | 603 | -5 (-0.82%) | 115 | 0 | +3.866 | INT4/INT8 点积与 INT16 高位重组复用交叉项后的末级 24-bit 加法器，按 dtype 只选择两个外项；256 PE 阵列及 Direct Array 三种 dtype 回归通过，K=1024 保持 256 个计算周期，编译无诊断；目录 `.work/outer_pe_probe_shared_final_adder_20260905_1`。 |
| 2026-09-05 | `722c27f` | Direct Datapath 前端 OOC，PE 阵列黑盒隔离 | 2,334 | 1,626 | -708 (-30.33%) | 1,024 | 0 | — | 将 A/B 的 16-bit 分元素缓存及 dtype 输出重排改成阵列实际消费的 32-bit 行/列缓存；FF 从 1,280 降到 1,024。Direct Array INT4/INT8/INT16 回归通过，K=1024 保持 256 个计算周期；基线与结果目录分别为 `.work/direct_array_frontend_baseline_20260905_2`、`.work/direct_array_frontend_packed_operands_20260905_1`。黑盒探针没有完整 reg-to-reg 时序路径，时序留待真实阵列层次复核。 |
| 2026-09-05 | `e349a45` | Direct Array 控制器 OOC | 129 | 126 | -3 (-2.33%) | 150 | 0 | +5.274 | 利用 L1 面板请求握手处已有的写数据捕获边界，直接驱动当前 PE 结果对，删除控制器内重复的 1,024-bit 写数据寄存器；FF 从 1,174 降到 150。Direct Array INT4/INT8/INT16 回归逐项通过，K=1024 仍为 256 个计算周期；基线与结果目录分别为 `.work/direct_array_controller_baseline_20260905_1`、`.work/direct_array_controller_direct_wdata_20260905_1`。控制器内部 WNS 不变，PE 到 L1 的跨模块路径留待整核综合复核。 |
| 2026-09-05 | `e235550` | Matrix/Vector Engine OOC | 142,035 | 141,586 | -449 (-0.32%) | 38,465 | 9 | -1.363 | Scalar GEMM 删除独立 `u_scalar_matrix_mac`，经可扩展 array micro-op 接口复用 Direct 16×16 PE；保留 Scalar 64-bit 累加、local psum、requant 和全部 INT4/INT8/INT16 组合。FF 从 38,734 降至 38,465，4 RAMB36 和 9 DSP 不变；WNS 不变，TNS 从 -63.166 ns 改善到 -56.750 ns，失败端点从 127 降到 122。Direct micro-op accept 到 response 保持 2 周期；0x46 的 INT4 K7、INT8 K5/K1024 和 INT16 K3/K5 周期与基线一致，M1 INT8/INT16/INT4×INT8/INT8×INT4 均为 17 周期，local psum hold/final 为 114/134 周期，INT16 K1 requant 为 24 周期。Matrix、Direct、Matrix/Vector 并发回归和目标 lint 通过且无 lint 警告。成对冻结基线/候选及哈希位于 `.work/complex_area_p1_ooc/true_baseline/`、`.work/complex_area_p1_ooc/run_true_baseline/` 和 `.work/complex_area_p1_ooc/run_candidate/`。两者综合均有既存 OOC 警告；候选仍因 141,586 LUT 超过器件 134,600 LUT 而报 `UTLZ-1`，不代表 100 MHz 或全核面积已经验收通过。 |
| 2026-09-06 | `9d5eb16` | Matrix/Vector Engine OOC | 141,586 | 139,395 | -2,191 (-1.55%) | 38,120 | 9 | -1.347 | 删除 4-bit 基础乘法器上的强制资源映射属性，把映射选择交给综合器；未增加任何面向资源类型命名的模块或包装层。FF 减少 345，4 RAMB36 和 9 DSP 不变，完整 PE 阵列仍为 118,723 LUT、29,093 FF、0 DSP。基线和候选都施加 10 ns 时钟、0.2 ns uncertainty、1 ns I/O delay；WNS 均为 -1.347 ns，TNS 从 -54.798 ns 改善到 -54.650 ns，setup 违例端点均为 122，hold 均为 -0.010 ns/33 个端点。`base-mul` 穷举、完整 16×16 PE、Direct INT4/INT8/INT16、Matrix M=1/local psum/requant、Matrix/Vector 并发及 Vector 回归通过；INT8 K=1024 保持 256 个计算周期。冻结候选和报告位于 `.work/matrix_auto_dsp_20260905/candidate_source/`、`.work/matrix_auto_dsp_20260905/baseline_io_normalized/` 和 `.work/matrix_auto_dsp_20260905/candidate_run/`。`synth_design`、`opt_design` 及全部资源/时序/DRC 报告均已完成；运行脚本仅在报告完成后的可选 primitive 计数命令因 Tcl 引号错误退出。候选仍有面积超限 `UTLZ-1`，当前负 WNS 也尚未达到最终 100 MHz 验收。 |
| 2026-09-06 | 本提交 | Task Scheduler OOC | 13,527 | 13,412 | -115 (-0.85%) | 6,404 | 4 | +0.152 | 删除共享 inline decoder 后冗余的 2,048-bit 全宽 descriptor 暂存级；第二阶段只写所选引擎的紧凑 descriptor 队列，第三阶段发布 valid，保留原三阶段延迟、16 task slots、255 events、接口和吞吐。FF 从 6,979 降到 6,404，2 RAMB36 + 5 RAMB18 不变；WNS 从 -0.048 ns 改善到 +0.152 ns，TNS 从 -0.480 ns 改善到 0。基于当前 HEAD 重建后的 `control-test` 全部通过；DMA 完成与下一次发射可同拍，Vector/Complex 的边沿间隔为 1 拍且没有空闲拍。基线与结果目录分别为 `.work/scheduler_area_agent_20260905_baseline`、`.work/scheduler_area_agent_20260905_candidate1`，结构化结果见 `docs/performance/npu_scheduler_descriptor_pipeline_area_20260905.json`。DRC 与基线相同。 |
| 2026-09-06 | 本提交 | Task Scheduler OOC | 14,769 | 9,687 | -5,082 (-34.41%) | 4,597 | 4 | +0.770 | 将每槽 48-bit fault address 和 64-bit progress 从四写端、带复位的寄存器阵列迁入按 DMA/Matrix/Vector/Complex 分 bank 的浅 RAM；每个 bank 保留三个异步读副本，支持四引擎同拍完成与 completion/task query/control query 同时观察，terminal state 和 error stage 阻止槽复用后的旧值暴露。logic LUT 从 14,769 降到 8,775，增加 912 LUTRAM；FF 从 6,427 降到 4,597，2 RAMB36 + 5 RAMB18 不变，WNS 从 +0.435 ns 改善到 +0.770 ns，TNS 均为 0。`control-test` 全部通过，发射间隔和三阶段 descriptor 流水不变；clean A/B 仅 Scheduler 源文件不同，目录为 `.work/scheduler_result_clean_ooc_20260906/run_baseline_1` 与 `run_candidate_1`，结构化结果见 `docs/performance/npu_scheduler_result_ram_area_20260906.json`。两边 DRC 规则及数量完全相同。 |
| 2026-09-06 | 本提交 | Task Scheduler OOC | 9,687 | 9,541 | -146 (-1.51%) | 4,550 | 4 | +0.287 | 将四引擎终态 status 规范化为 4 bit，与 48-bit fault address、64-bit progress 组成 116-bit 结果存入既有按引擎分 bank、每 bank 三副本的浅 RAM；completion、task query、AXI QUERY 和 FENCE 仅对终态 stage-4 引擎结果读该 status。AXI QUERY 与活动 FENCE 互斥，因此复用第三读端，FENCE 仍每拍扫描一槽；每槽增加一个 snapshot 来源位，使 FENCE 与 ACK 同拍时在槽释放后继续读持久 RAM 结果。logic LUT 8,775→8,581，LUTRAM 912→960，FF 4,597→4,550，F7/F8 mux 分别减少 94/33；2 RAMB36 + 5 RAMB18 和 4 DSP 不变。WNS 从 +0.770 ns 降为 +0.287 ns，TNS 均为 0，100 MHz 仍通过。完整 `control-test`、116-bit 四引擎同拍写/三路并行读、DMA/Vector/Complex 发射周期门禁均通过；`-DSYNTHESIS` 回归排除仅为历史层次测试保留的 `task_status_q` 引擎写，仍通过非零状态查询、旧失败任务选择、FENCE+ACK 同拍快照、槽保护/复用、abort/timeout/cancel。A/B 两边 Vivado 均退出 0，148 条综合告警的类型和数量完全相同，无 error/critical warning，DRC 均为同类 62 项。冻结输入与报告位于 `.work/scheduler_status_result_ooc_20260906/`，结构化结果及源码/报告哈希见 `docs/performance/npu_scheduler_status_result_ram_area_20260906.json`。 |
| 2026-09-06 | 本提交 | Complex Engine OOC | 9,544 | 9,440 | -104 (-1.09%) | 5,496 | 6 | +0.238 | 将 Complex 私有 SRC0/SRC1/SRC2 保持寄存器和控制器端口从 64 bit 收窄到实际元素上限 32 bit，仅在 STAT 求和/最大值处恢复符号扩展；内部 descriptor 从 2,048 bit 收窄到最高有效位 1,632 bit，并删除私有控制器未使用的 command ID。首版面积候选为 9,425 LUT，但 `col_q` 的同步复位映射产生 31 条 setup 违例，WNS -0.218 ns，已淘汰；最终用 `extract_reset="no"` 保持相同状态与周期，把清零选择留在数据端，FF 从 5,503 降到 5,496，0 BRAM 和 6 DSP 不变，WNS +0.238 ns、TNS 0。完整 Complex 回归仍在 181 us 完成，input-cache 回归仍在 1 us 完成，10 万周期冻结 datapath 等价检查和严格 lint 均通过。私有控制器的 12 个 command-ID、64 个源操作数高位及 descriptor 裁剪告警已消除；公共 engine 保留的 ABI 尾位和 FP DSP 吸收告警仍需后续协调处理。成对结果位于 `.work/complex_port_narrow_20260905/run_baseline` 与 `run_candidate2`，结构化证据见 `docs/performance/npu_complex_port_narrow_area_20260906.json`。两侧均使用 10 ns、0.2 ns uncertainty、1 ns 数据 I/O delay 和显式 `HD.CLK_SRC`；异步 `reset_n` 未作为数据输入约束，因此该 OOC 结果不代表全接口或全核时序验收。 |
| 2026-09-06 | 本提交 | Complex Engine OOC | 9,440 | 8,791 | -649 (-6.88%) | 5,507 | 6 | +0.356 | 将 QADD、QMUL、REQUANT、ACT、SOFTMAX 和 NORM 中重复的 INT4/INT8/INT16 32-bit 上下界比较改为精确符号扩展判定，并合并语义相同的 dtype 分支；QADD/QMUL 的 `[-7,8]`、`[-127,128]`、`[-32767,32768]` 非对称源 zero-point 范围、INT16 特殊 shift 规则、INT32 旁路及 `col_q` 的 `extract_reset="no"` 均保持。严格 A/B 的 controller SHA256 为 `eb5d9de35d3ff623c26cea5115f2850d4c1b21fa211345d7d77918267a3ec624` 与 `ee922fb7f56488770d5224b61b9973f34a01339dacfc9abb0e0a3548fb6bd582`；FF 从 5,496 增至 5,507，0 BRAM 和 6 DSP 不变，WNS 从 +0.238 ns 提升到 +0.356 ns，TNS 均为 0。完整 Complex 回归仍在 181 us 完成，input-cache 回归仍在 1 us 完成，120 万组原语值与 50 万组边界描述符分支等价，严格 lint 为 0；未改状态、握手、任务周期或启动间隔。两侧 Vivado 均退出 0，各打印 105 条告警且归一化集合完全相同，无新增 ERROR/CRITICAL WARNING。成对结果位于 `.work/complex_qparam_fit_20260906/ooc_pair_66b8468_20260906/{baseline,candidate}`，结构化证据见 `docs/performance/npu_complex_qparam_range_area_20260906.json`；异步 `reset_n` 仍未作为数据输入约束，因此该 OOC 结果不代表全接口或全核时序验收。 |
| 2026-09-06 | 本提交 | Complex Engine OOC | 8,791 | 8,774 | -17 (-0.19%) | 5,508 | 6 | +0.356 | 将 EXP、Sigmoid 和 SiLU 重复的正负 16.0 FP32 比较合并为一次绝对值阈值判定，将 Tanh、GELU 的正负 8.0 比较同样合并，并复用已分类幅值完成 Tanh 的 0.25 判定；随后按符号产生正负方向结果。`npu_complex_math_seq` 从 2,887 LUT 降到 2,856 LUT，0 BRAM、6 DSP 不变，TNS 保持 0；最差路径、18 级逻辑和 +0.356 ns slack 完全不变。Yosys SAT 对全部 2^32 个输入位型证明 6 个替换谓词等价；6 类操作、27 个边界/特殊值共 162 笔 A/B 事务的结果位和请求至响应延迟逐项一致，完整 Complex 回归仍在 181 us 完成，严格 lint 为 0。未增加寄存器、状态、握手、任务周期或启动间隔。两侧 Vivado 均退出 0，各打印 105 条告警且归一化多重集完全相同，无 ERROR/CRITICAL WARNING。成对结果位于 `.work/complex_fp_threshold_candidate_20260906/ooc_pair_6d8197a_20260906/{baseline,candidate}`，结构化证据见 `docs/performance/npu_complex_fp_threshold_area_20260906.json`；异步 `reset_n` 仍未作为数据输入约束，因此该 OOC 结果不代表全接口或全核时序验收。 |

| 2026-09-06 | 本提交 | Task Scheduler OOC | 9,541 | 9,525 | -16 (-0.17%) | 4,527 | 4 | +0.374 | 删除生产态每槽 8-bit status 寄存阵列；非引擎任务在选择 3-bit error stage 后解码 status，引擎终态 status 写入 DMA/Matrix/Vector/Complex 四个 4-bit×16-slot 小 RAM bank，供 AXI FENCE 每拍扫描一槽。116-bit 结果 RAM 的第三读口因此只服务 AXI QUERY，切断上一版 stage-only 候选中 QUERY 地址选择经异步结果读再进入 FENCE 失败归约的长路径。logic LUT 8,581→8,549，新增 16 LUTRAM，FF 4,550→4,527，2 RAMB36+5 RAMB18、4 DSP 不变；WNS +0.287→+0.374 ns，TNS 均为 0。完整 `control-test`、`-DSYNTHESIS` 控制/FENCE 与发射周期回归、四引擎同拍写入和八步任意读写 SAT 均通过；DMA 发射间隔为 0 拍，Vector/Complex 为 1 拍且无空闲拍。A/B Vivado 均完成并退出 0，各 148 条告警且类别多重集相同，无 error/critical warning，DRC 均为相同 62 项。冻结输入与报告位于 `.work/scheduler_fence_shadow_ooc_20260906/`，结构化证据见 `docs/performance/npu_scheduler_fence_status_shadow_area_20260906.json`。中间 stage-only 版本虽为 9,412 LUT，但 WNS -0.807 ns，已淘汰。 |

上表中 2026-09-05 的 Direct PE 和 Direct Array INT4 回归沿用了当时“每个 INT4 占一个符号扩展字节”的实现，只能证明对应提交没有破坏当时语义，不能证明当前要求的 packed INT4 或 819.2 GOPS 峰值。恢复后的规范为低半字节保存偶数下标、高半字节保存奇数下标；奇数元素个数只在最后一个字节补齐未用半字节，不增加半字节起始地址字段。

## 功能恢复与微架构筛选

| 日期 | 提交/快照 | 综合范围 | LUT | FF | CARRY4 | WNS/ns | 结论 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 2026-09-06 | `247d206` | 16 个 64-bit 分段加法器 OOC | 1,072 | 3,104 | 256 | +6.331 | 为共享 64-bit 进位链加入 INT4 的 4×16-bit 分段；INT8 为 2×32-bit，INT16 为 1×64-bit。相同正式 RTL 基线为 1,072 LUT、3,104 FF、256 CARRY4、WNS +6.275 ns，因此恢复 INT4 没有增加 LUT/FF/CARRY4，WNS 改善 0.056 ns。40 万组随机向量及边界向量通过。显式三套分片表达式为 4,096 LUT、WNS +6.254 ns；逐 4-bit 手工串联为 1,584 LUT、WNS -4.352 ns，均淘汰。证据位于 `.work/matrix_segmented_adder_eval_20260906/`。该结果是算术构件筛选，尚未表示 Direct PE 已迁移到四个 INT4 累加 lane。 |

### Matrix 多位宽算术组织方式对比（2026-09-06）

目标组织方式是让 16 个 4×4 基础乘法器和一条 64-bit 累加资源在三种精度之间复用。INT4 每个 PE 每周期形成 4 个输出 lane、每个 lane 归约 4 个 K 项，并按 4×16-bit 累加；INT8 每个 PE 每周期形成 2 个输出 lane、每个 lane 归约 2 个 K 项，每个 8×8 乘法由 2×2 个 4×4 乘法及移位重组构成，并按 2×32-bit 累加；INT16 每个 PE 每周期形成 1 个输出 lane，一个 16×16 乘法由 4×4 个 4×4 乘法及移位重组构成，并按 1×64-bit 累加。三种模式都占满 16 个基础乘法器，对应 16/4/1 MAC/PE/cycle，不通过减少物理 PE 或增加计算周期换面积。

当前优先方案使用一条综合器可识别的 64-bit 原生加法表达式，通过模式相关的段首异或和段间进位屏蔽形成 4×16、2×32 或 1×64 的独立累加器。其含义仍是“小位宽加法器沿进位方向串联形成大位宽加法器”，但 RTL 保持标准加法形式，使 Vivado 能映射为连续 CARRY4。16 实例 OOC 已证明该方式相对原 2×32/1×64 基线不增加 LUT、FF 或 CARRY4，并保持正 WNS。

| dtype | 每 PE 每周期使用的 4×4 基乘法 | 组内归约/重组 | 64-bit 物理累加链分配 | 峰值吞吐 |
| --- | ---: | --- | --- | ---: |
| INT4 | 16 个 | 四组，每组归约 4 个 signed INT4 乘积 | `[15:0]`、`[31:16]`、`[47:32]`、`[63:48]` 四个独立 16-bit lane，三个段间进位切断 | 16 MAC/PE/cycle |
| INT8 | 16 个，按 2×2 组合为 4 个 8×8 乘法 | 两组，每组归约 2 个 signed INT8 乘积 | `[31:0]`、`[63:32]` 两个独立 32-bit lane，中间进位切断 | 4 MAC/PE/cycle |
| INT16 | 16 个，按 4×4 组合为 1 个 16×16 乘法 | 四组字节部分积完成高层重组 | `[63:0]` 一个 64-bit lane，全部段间进位连通 | 1 MAC/PE/cycle |

这里包含两个不同的加法层级。组内归约负责把同拍的 4 个 INT4 乘积或 2 个 INT8 乘积合并为 contribution；累加链负责把 contribution 加到历史部分和。组内归约目前采用综合器原生的平坦加法表达式，4×4 阵列比显式平衡树少 3 LUT 且 WNS 相同；累加层目前采用统一 64-bit 分段进位链，它在不同 dtype 下切换进位边界，从而复用同一组 CARRY4。手工逐 4-bit ripple、三套独立精度加法器和通用 CSA 树都已经过同口径筛选，未获得更好的面积与时序组合。

| 组织方式 | 资源复用 | 已测结果 | 判定 |
| --- | --- | --- | --- |
| 单条 64-bit 原生进位链，模式控制段边界 | 4×16、2×32、1×64 共用同一条物理加法链 | 16 实例 1,072 LUT、3,104 FF、256 CARRY4、WNS +6.331 ns；相同正式基线 1,072 LUT、WNS +6.275 ns | 当前采用；同时满足复用、面积和 100 MHz 时序 |
| 三种精度分别书写独立分片加法器，再在输出端选择 | 各模式算术树容易并存，跨精度共享依赖综合器证明 | 16 实例 4,096 LUT、WNS +6.254 ns | 面积约为当前方案 3.82 倍，淘汰 |
| 用 RTL 手工展开逐 4-bit ripple carry，再逐段串接 | 结构上最直接表达“小加法器串大加法器” | 初步结构试验 1,584 LUT、未识别为 CARRY4，WNS -4.352 ns | 映射和时序均不合格；该结果只用于排除这种编码形式，正式模式编码复核后再作定量引用 |
| 分级 carry-save/压缩树，末级统一分段加法 | 四项组内归约先经过两级 3:2 压缩，末级仍复用 64-bit 分段进位链；400,000 周期逐周期等价通过 | 4×4 packed PE 阵列 13,589→13,646 LUT（+57），3,232 FF、1,920 CARRY4、0 DSP 不变，WNS +1.703→+1.945 ns | 时序改善但 LUT 增加，而且综合后没有减少 CARRY4；淘汰当前通用 RTL 压缩写法。证据位于 `.work/matrix_group_csa_20260906/` |
| 固定无符号 4×4 基乘法器，重组级集中做符号修正 | 三种精度共用完全一致的无符号基乘法器，符号位不进入每个乘法核 | 完整 PE 1,209 LUT、339 FF、163 CARRY4、WNS +2.763 ns；相同清洁动态有符号基线 1,106 LUT、262 FF、160 CARRY4、WNS +2.748 ns | 增加 103 LUT 和 77 FF，淘汰；详细等价验证见下表 |

#### 完整 packed PE 的同口径筛选

上述分段累加器的局部结果不能直接外推为完整 PE 的面积结论。第一版完整 packed PE 包含 16 个 4×4 基乘法器、INT4/INT8/INT16 的乘积重组、两级 contribution 流水线和同一条 64-bit 分段累加链；三种模式分别保持 16/4/1 MAC/PE/cycle，并能每周期接收一个 step。逐周期随机仿真通过后，以相同器件和约束完成 OOC，结果为 1,112 LUT、262 FF、0 DSP、160 CARRY4、WNS +3.627 ns。层次报告中，16 个基乘法器合计 512 LUT，PE 内重组与控制 503 LUT，分段累加器 97 LUT。由此可见当前完整 PE 的主要面积来自基乘法器及其重组/控制；分段累加器只占单 PE LUT 的约 8.7%。若直接复制 256 个 PE，LUT 线性估算为 284,672，尚未计入阵列控制和布线，因此该完整 PE 写法仅保留为功能参考，不进入正式 RTL。证据位于 `.work/matrix_packed_pe_20260906/run_candidate_ooc/`。

| 完整 PE/乘法侧候选 | 功能与吞吐状态 | 同口径结果 | 当前判定 |
| --- | --- | --- | --- |
| 动态有符号 4×4 基乘法器、按精度重组、统一分段累加 | INT4/INT8/INT16 随机累加通过；16/4/1 MAC/PE/cycle；II=1 | 原写法 1,112 LUT、262 FF、160 CARRY4、WNS +3.627 ns；清理未复位 payload 的异步复位写法后为 1,106 LUT、262 FF、160 CARRY4、WNS +2.748 ns；两者均为 0 DSP | 清洁写法消除了 19 条 `Synth 8-7137`，但 256 PE 线性面积仍为 283,136 LUT；不进入正式 RTL |
| 固定无符号 4×4 基乘法器、在每个逻辑乘积或 lane 集中做符号修正 | 与动态有符号候选做 400,000 周期逐周期等价比较通过，覆盖 dtype 交错、bubble 和 clear；吞吐及流水级数相同 | 1,209 LUT、339 FF、0 DSP、163 CARRY4、WNS +2.763 ns | 比清洁动态有符号候选增加 103 LUT 和 77 FF；集中修正的加法与选择成本超过基乘法器节省，淘汰 |
| 共用一个 B 操作数的四路 INT4 乘积打包 | 200,000 组随机向量通过 | 92 LUT、33 FF、0 DSP、WNS +4.085 ns | 自动映射成 LUT 进位逻辑，面积差于四个独立小乘法器；淘汰该表达式 |
| 在 16×16 阵列行/列入口共享 magnitude/sign 预解码，PE 内只保留无符号基乘法器 | 与动态有符号候选做 400,000 周期逐周期等价比较通过；不改变 packed INT4 数据格式、逻辑 lane 数或每周期 step 接收能力 | PE 核心 1,104 LUT、276 FF、136 CARRY4、WNS +2.684 ns；含一组 A/B 预解码的包装为 1,280 LUT、276 FF、144 CARRY4、WNS +2.684 ns，均为 0 DSP | 按 256 个核心与 16 组行/列预解码估算为 285,440 LUT，比清洁动态有符号阵列增加约 2,304 LUT；淘汰 |
| 按四组组织基础乘法器，在组内完成精度相关归约后进行字节级重组 | 16 个 4×4 基乘法器和统一 64-bit 分段累加器不变；INT4 每组归约 4 个乘积，INT8 每组重组一个 8×8 乘积，INT16 每组形成一个字节部分积后再做高层字节重组；与清洁动态有符号候选做 400,000 周期逐周期等价比较通过，II=1 和两级 contribution 流水不变 | 964 LUT、262 FF、0 DSP、120 CARRY4、WNS +2.353 ns；相对清洁动态有符号候选减少 142 LUT（12.84%）和 40 CARRY4，FF 不变，WNS 仍为正 | 当前完整 PE 候选中面积最小，说明按位宽局部归约和字节级重组优于把所有项直接接入统一宽重组网络；保留为下一轮阵列级候选。256 PE 线性估算仍为 246,784 LUT，尚未达到约 25,000 LUT 的 Matrix 目标，因此在完成真实阵列共享、写回和边界语义前不替换正式 RTL。证据位于 `.work/matrix_packed_pe_20260906/run_grouped_ooc/`。 |
| 首级寄存四个组内归约结果，替代 16 个独立乘积寄存器 | 基础乘法器、组内运算和统一分段累加器不变，只把原 128-bit 乘积寄存载荷改为 68-bit 组结果；400,000 周期逐周期等价通过，II=1 和总流水级数不变 | 单 PE 923 LUT、202 FF、WNS +1.797 ns；4×4 阵列 13,589 LUT、3,232 FF、WNS +1.703 ns，对应同口径分组基线 13,615 LUT、4,192 FF、WNS +2.353 ns | 阵列实测减少 26 LUT 和 960 FF，时序仍为正；作为后续完整阵列候选保留。收益主要是寄存器和局部负载，不把单 PE 的 41 LUT 降幅线性外推。证据位于 `.work/matrix_packed_pe_20260906/run_group_register_ooc/` 和 `run_array_4x4_group_register_ooc/`。 |
| 四项组内归约改用平坦原生加法表达式 | 只把 `(t0+t1)+(t2+t3)` 改写为 `t0+t1+t2+t3`，16 个 4×4 基乘法器、四个组结果寄存器、统一分段累加器、两级 contribution 流水和接口周期均不变；400,000 周期逐周期等价通过 | 严格成对 4×4 OOC 为 13,589→13,586 LUT（-3）、3,232 FF、1,920 CARRY4、0 DSP，WNS 均为 +1.703 ns、TNS 0；双方综合告警类别和数量相同 | 正向但幅度仅 0.02%，说明 Vivado 已把两种表达式识别成同类 4-input 17-bit 加法网络。该写法可作为后续 packed PE 的易综合表达形式，但不能据此预估完整 16×16 阵列的大幅下降。证据位于 `.work/matrix_flat_group_sum_20260906/`，结构化记录见 `docs/performance/npu_matrix_flat_group_sum_area_20260906.json`。 |
| 把 dtype 相关的 digit/sign 路由显式移到阵列行列入口 | 单 PE 核心逐周期等价通过；每行和每列只放一个 58-LUT 解码器，PE 接收展开后的 digit/sign 总线 | 独立核心为 777 LUT、262 FF、WNS +2.353 ns；但 4×4 真实阵列为 13,803 LUT、4,183 FF、WNS +2.349 ns，同口径直接分组阵列为 13,615 LUT、4,192 FF、WNS +2.353 ns | 真实阵列增加 188 LUT，证明 Vivado 已能从直接写法中跨实例共享部分选择逻辑；显式宽解码总线增加扇出和边界成本，淘汰。不得采用 777 LUT 核心加解码器的线性估算。证据位于 `.work/matrix_packed_pe_20260906/run_array_4x4_{grouped,shared_decode}_ooc/`。 |
| 在阵列入口直接形成 5-bit 符号扩展 digit，PE 内统一使用 5×5 signed 表达式 | 400,000 周期逐周期等价通过；保持两级流水和统一分段累加 | PE 核心 808 LUT、262 FF、WNS +2.353 ns；对应 4-bit digit/sign 核心为 777 LUT | 核心增加 31 LUT，且还没有计入入口扩展逻辑；淘汰，继续保留综合器对固定/动态符号 4×4 基乘法器的分别优化。证据位于 `.work/matrix_packed_pe_20260906/run_ext_decode_core_ooc/`。 |
| 两段 radix-4 Booth 基乘法与无符号最高位修正 | 把 4×4 乘法的低四位编码为两段 `0/±B/±2B` 部分积；仅在 A 按无符号解释且最高位为 1 时补 `B<<4`，固定和运行时符号接口保持不变。所有输入、动态四种符号组合及四种固定符号实例穷举通过，完整 PE 400,000 周期逐周期等价通过；16/4/1 MAC/PE/cycle、II=1 和两级流水不变 | 实验分组 PE：单 PE 964→904 LUT（-60，-6.22%），4×4 阵列 13,615→12,719 LUT（-896，-6.58%），WNS 均为 +2.353 ns。正式 `npu_matrix_outer_pe` 4×4 阵列：8,092→8,586 LUT（+494，+6.11%）、1,848→1,849 FF、1,392→1,072 CARRY4，WNS +3.793→+3.918 ns | 在实验分组结构中正向，但生产 PE 已将原生 `*` 更好地常量折叠；换用 Booth 后虽减少 320 CARRY4 并改善 0.125 ns WNS，但 LUT 增加，因此拒绝合入生产 RTL。与组结果寄存叠加亦增加 874 LUT。证据位于 `.work/matrix_packed_pe_20260906/run_booth_grouped_ooc/`、`.work/matrix_booth_production_ooc_20260906/{baseline_ooc,candidate_ooc}`，结构化记录见 `docs/performance/npu_matrix_booth_packed_pe_area_20260906.json`。 |

“小位宽加法器串联形成大位宽加法器”作为跨精度资源复用目标，而不是对 RTL 写法或最终网表形态的限制。优先保留综合器能够识别为连续 CARRY4 的统一分段加法；如果完整 PE 或完整阵列证明该组织导致 LUT 增加、WNS 下降或布线恶化，可以改用 carry-save 压缩树、综合器原生宽加法、重新划分流水级或其他更小的等价结构。替代方案必须同时保持 packed INT4 语义、16×16 物理 PE、16/4/1 MAC/PE/cycle、每周期 step 接收能力、累加精度和既有接口周期，并在 100 MHz 下取得正 WNS。方案选择以完整 16×16 阵列和最终 Matrix 综合为准；单个加法器或单 PE 的局部数字只用于定位瓶颈。

#### INT4 算术主体探针

为区分基础乘法、四项归约与多位宽路由的面积，补充了不含控制器、L1 接口、累加和写回的 4×4 物理 PE 探针。每个物理 PE 仍并行执行 16 个 signed 4×4 乘法，对应完整 packed INT4 吞吐；所有探针使用与正式筛选相同的器件、10 ns 时钟、0.2 ns uncertainty、1 ns 输入/输出 delay 和单线程 OOC。

| 探针 | 4×4 物理 PE 实测 | 16×16 线性外推 | 说明 |
| --- | --- | ---: | --- |
| 原生 signed 4×4 乘法，仅寄存全部 256 个 8-bit 乘积 | 4,372 LUT、2,048 FF、512 CARRY4、0 DSP、WNS +6.426 ns | 69,952 LUT | 只量化当前原生乘法映射及输出寄存，不含四项点积归约；不是数学下限 |
| 等价 radix-4 Booth 乘法，仅寄存全部乘积 | 5,312 LUT、2,048 FF、512 CARRY4、0 DSP、WNS +6.344 ns | 84,992 LUT | 256 组输入穷举等价通过，但比原生乘法增加 940 LUT，淘汰；证明实验 packed PE 中的 Booth 局部收益不能外推到纯乘法阵列 |
| 原生表达式直接形成 64 个四项 signed INT4 点积并寄存 10-bit 结果 | 5,888 LUT、640 FF、1,088 CARRY4、0 DSP、WNS +3.716 ns | 94,208 LUT | 10,000 组随机输入、每组 64 个点积通过；该探针最接近 INT4 算术主体，但仍不含 16-bit lane 累加与多位宽复用 |
| 按 A 的四个位平面展开 signed INT4，并在形成独立乘积前直接归约四个 B | 严格 A/B 为 5,888→5,504 LUT（-384，-6.52%）、640 FF 不变、1,088→192 CARRY4、0 DSP，WNS +3.259→+5.068 ns | 88,064 LUT | 100 万组逐周期随机 dot4 结果一致，II=1；证明跨四项共享部分积优于先形成四个完整乘积，但仍需嵌入 INT4/INT8/INT16 共用 PE 后复验。证据位于 `.work/matrix_int4_distributed_dot_20260906/`，结构化记录见 `docs/performance/npu_matrix_int4_distributed_dot_area_20260906.json` |

线性外推只用于判断数量级，完整 16×16 综合仍可能产生跨实例共享或新的布线开销。现有探针共同说明，在保持 4,096 个 signed INT4 乘法每周期同时工作的前提下，按位平面直接归约可以缩小算术主体并显著减少进位链，但 88,064 LUT 的线性投影仍超过 25,000 LUT Matrix 预算，也超过 45,000 LUT 全核目标能够留给 Matrix 的份额。后续主方向必须把这种部分积共享扩展到多位宽共用 PE，或找到更紧凑的阵列广播/DSP混合映射；继续只压缩 64-bit 累加器或外围控制无法弥合该差距。原始算术探针结构化结果见 `docs/performance/npu_matrix_int4_arithmetic_floor_20260906.json`。

针对行广播再筛选“一个公共 4-bit A 乘六个 B”的 6 路 packed 乘法：把六个 B 拼成 24 bit 做一次乘法，再按 base-16 长乘法进位恢复六个独立 8-bit 无符号乘积。100 万组随机事务和覆盖全部 2²⁸ 输入位型的 SAT 均证明恢复结果等价。六个原生 4×4 乘法基线为 96 LUT、48 FF、12 CARRY4、0 DSP、WNS +7.082 ns；自动映射 packed 候选为 188 LUT、48 FF、18 CARRY4、0 DSP、WNS +2.294 ns。只在隔离探针中要求 24×4 主乘法使用块乘法资源后，候选为 119 LUT、48 FF、12 CARRY4、1 DSP、WNS +1.856 ns，仍比基线多 23 LUT。逐字段高半乘积和进位恢复抵消了 packed 主乘法的收益，因此该方案淘汰，属性探针不进入生产 RTL。

Direct 广播阵列按上述 lane 数扩展逻辑 N 维：INT4 为 16×64、INT8 为 16×32、INT16 为 16×16。一个面板中，INT4 的 A 为 16 行×16 bit、B 为 16 列×64 bit，共 4+16=20 个 64-bit 字；INT8 为 4+8=12 个字；INT16 为 4+4=8 个字，均不超过现有 24-word 面板容量。INT4 的两个元素仍打包在一个字节中，偶数下标放低半字节、奇数下标放高半字节；奇数元素尾部只填充最后一个未用半字节。

动态有符号、集中符号修正、阵列共享预解码、分组字节重组和 Booth 部分积等完整 PE 候选均已完成逐周期仿真和同口径 OOC。实验分组 PE 中的最小 4×4 候选为 Booth 基乘法配合原乘积寄存边界的 12,719 LUT，相对分组基线减少 896 LUT 并保持 +2.353 ns WNS；但把相同基乘法替换放入正式 `npu_matrix_outer_pe` 后，4×4 阵列从 8,092 增至 8,586 LUT，因此生产 RTL 保持原生乘法表达式。组结果寄存在原生乘法基线中能减少 26 LUT 和 960 FF，但与 Booth 组合后反而比 Booth 乘积寄存版本增加 874 LUT；显式阵列共享 digit/sign 解码也在单 PE 核心报告中看似节省 187 LUT，却在 4×4 实阵列中增加 188 LUT。后续不依据拆分核心线性外推，也不默认把两项局部正向修改叠加；所有跨 PE 共享和流水边界组合必须用至少 4×4 成对综合筛选，候选还必须在生产 PE 层级复验。当前结果只作为微架构筛选结果，尚未替换正式 packed PE。进入正式 RTL 前还需同时验证多 lane 的 `accumulate_c` 装载、结果写回、非规则 N 尾部屏蔽和 K 分块续算。INT4 的 16-bit 局部累加 lane 对最坏正乘积采用 K≤511 的安全块长，块间符号扩展为 INT32 后续加，避免局部溢出。只接受功能、16/4/1 MAC 吞吐和正 WNS 都不退化的实现。

单 PE OOC 只用于比较单 PE 实现。按旧无 DSP 603 LUT 和 256 个 PE 线性估算约为 154,368 LUT；这不是数学下限，实际整阵列会因共享控制、DSP 映射和跨层优化而变化。现有结果没有证明 45,000 LUT 全核目标可达，不能把 PE 共享和外围压缩的预计收益提前计入；后续必须用真实 16×16 自动映射阵列和全核综合复核。

## 方案与证据口径更新

2026-09-05 更新 [资源面积分析与压缩](资源面积分析与压缩.md) 及对应 JSON：最新模块预算为 Matrix/Vector 25,000、L1 外围 4,000、Complex 5,000、Scheduler 3,000、DMA 3,000、AXI/互连 1,500、Command/系统控制 1,000 LUT，合计 42,500 LUT；另列 2,000 LUT 整合余量，计划总量 44,500 LUT。Matrix/Vector 取消强制无 DSP 属性，允许综合器自动映射；预算和历史全核、当前候选的局部实测分别标识，这次目标更新不代表新增面积收益。后续 SoC 集成与部署测试仍以全核面积和时序先通过为前置条件。

同日补入真实 16×16 PE 共享前基线 `.work/complex_area_p1_ooc/run_true_baseline/`：Matrix/Vector 142,035 LUT、38,734 FF、4 RAMB36、9 DSP；其中 PE 阵列层次 120,938 LUT、0 DSP，旧独立 Matrix MAC 242 LUT。OOC WNS -1.363 ns、TNS -63.166 ns、127 setup 违例端点，且存在器件 LUT 超限 DRC `UTLZ-1`。共享候选 `.work/complex_area_p1_ooc/run_candidate/` 为 141,586 LUT、38,465 FF、4 RAMB36、9 DSP，WNS -1.363 ns、TNS -56.750 ns；PE 阵列仍占 120,944 LUT，因此这次 449 LUT 净减只证明计算后端统一本身为正向修改，不能解决新的 45,000 LUT 全核目标。两次运行均无全核 I/O delay，不是全核验收。仅恢复旧 context 导致 MAC 无负载裁剪的早期试跑已作废。
