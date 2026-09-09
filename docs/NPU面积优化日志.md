# NPU 面积优化日志

### 2026-09-06：多位宽共享乘法网络文献调研与下一版 Matrix 结构

完成精确多位宽 MAC、bit-group unrolling、Sum-Together、BitFusion、BitBlade、DVAFS、bit-serial、DSP packing 和 FPGA multiplier tiling 的论文及公开 RTL 调研；通过电子科技大学 WebVPN 的正常入口核对 IEEE Xplore 与 ACM Digital Library 原文，详细结论见 [多位宽共享乘法网络调研](多位宽共享乘法网络调研.md)。本项只更新设计依据，**没有新增面积收益，不计作面积正向优化**。

调研确认当前 Matrix 的低精度并行项最终都归约到同一个 C 元素：每个 PE 每拍的 INT4 `dot16`、INT8 `dot4` 和 INT16 `dot1` 都恰好包含 256 个一位部分积。下一候选因此改为两级分层 Sum-Together：16 个固定 `4×4` raw tile 先在四个 `2×2` fusion island 内选择“等权求和”或 `0/4/4/8` 重组，再在第二级选择“四 island 等权求和”或 `0/8/8/16` 重组。signed 修正直接注入对应压缩列；PE 只保留一个 contribution 和一个 ISA 可见 dot accumulator，不再先生成 16 个 binary product 和四/二个中间累加 lane。

阵列级同时把 dtype operand expansion 从每个 PE 移到每行/每列入口，使 A 选择只实现 16 份、B 选择只实现 16 份，而不是在 256 个 PE 内重复。compact panel、L1BUF 和 DMA 格式不变，展开数据不写入存储。另增加一个 FPGA 特定探针：signed INT4 先偏置为 unsigned，把一个 `2×2` 空间 tile 的四个 `4×4` 乘积无重叠打包到普通 `12×21` 乘法表达式，再在行列点积边界精确修正；先比较 640 DSP/6 LUT lane 和 704 DSP/5 LUT lane 的完整 4×4 阵列。Bit-serial/temporal 方案因降低 INT8/INT16 每拍吞吐而排除；DSP48E1 的 SIMD 只分割 ALU，且要求关闭 multiplier，不能作为四路小乘法器。候选必须依次通过单 PE、4×4、16×16 和完整 Matrix 的逐拍等价与严格成对综合，保持 `16/4/1 MAC/PE/cycle`、`II=1` 和 100 MHz 正 WNS 后才允许进入生产 RTL。

## 记录规则

全核验收器件为 `xc7a200tfbg484-3`，时钟周期 10 ns，clock uncertainty 0.2 ns，I/O delay 1 ns。2026-09-05 按最新目标改为 Slice LUT < 45,000；统一 Matrix/Vector 计算域阶段目标约 25,000 LUT。物理阵列为 16 个 PE，可配置成 4×4、2×8 或 1×16；每个 PE 保留 INT4/INT8/INT16 的 16/4/1 MAC/PE/cycle 吞吐。每字节两个 INT4 的字节对齐存储、1 MiB 16-bank 1R1W L1BUF 和全部指令功能继续保留；Matrix、Vector 和 Complex 乘法均允许 Vivado 自动映射 DSP，但全核 DSP 不得超过器件容量。INT4 不要求必须映射 DSP，也不允许因映射困难而删减功能或吞吐。矩阵和 Vector 乘法共用 PE，MAX/CMP/SELECT 等操作可使用专用轻量硬件。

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
| 2026-09-06 | 源码快照 `52f4ef2` | L1BUF OOC | 17,240 | 17,107 | -133 (-0.77%) | 5,445 | 0 | +0.084 | 将普通请求 head 的条件翻转写成等价 XOR next-state，并让 completion 的 read/bank/status payload 每拍捕获当前请求头；`completion_valid` 仍只在 execute 时置位，因此无效拍 payload 不可观察，执行拍的 payload 和响应周期保持。logic LUT 16,839→16,710，SRL LUT 401→397，FF 5,448→5,445；1 MiB 存储仍精确映射为 16 bank×16 RAMB36，即 256 RAMB36、0 RAMB18/LUTRAM/memory FF。100 MHz WNS -0.198→+0.084 ns，TNS -5.206→0，46 个 setup 违例端点清零。Yosys SAT、三项严格 lint、普通端口 FIFO/1R1W/byte-write/order/backpressure、640 请求随机压力、全部 start-bank/dtype 面板地址和 memory smoke 均通过；普通端口基准周期 259/131/131/259/259、随机 383 周期，均未改变。A/B Vivado 均退出 0，打印告警各 2 条且集合相同；DRC 均为 22 个 Warning、0 Error/Critical，映射与告警逐项一致。冻结源码和报告位于 `.work/l1buf_candidate13_completion_nextstate_20260906/`，结构化证据见 `docs/performance/npu_l1buf_completion_nextstate_area_20260906.json`。本项是 L1BUF OOC 正向结果，仍需最终全核综合验收。 |
| 2026-09-06 | 本提交 | Vector Engine OOC | 3,454 | 3,194 | -260 (-7.53%) | 2,211 | 0 | +1.035 | 将 fast/serial 路径的 SRC0、SRC1、DST 行推进、列推进和 fast beat 推进统一为“base 选择、delta 选择、单组 33-bit 加法器”，删除六套互斥的重复地址求和；保留 `ST_ADDR_CHECK`、fast write action/progress 寄存边界、全部状态和接口周期。CARRY4 从 374 降到 305，controller 从 2,602 降到 2,351 LUT，datapath 852→843 LUT；FF 不变。WNS +1.030→+1.035 ns、WHS 均为 +0.055 ns，TNS/THS 均为 0。Vector fast/serial 分别保持 54/98 个 PE 请求，真实 Matrix/Vector context 仍为 553 cycles、32/17 grants、240 个 Vector wait cycles；严格 lint 为 0。A/B 均显式设置 `HD.CLK_SRC=BUFGCTRL_X0Y0`，无 `Timing 38-242`；综合告警均为 141 条且类别/数量相同（100 条未使用 descriptor 端口、38 条既有 set/reset 同优先级、1 条单线程并行条件、2 条 OOC DRC）。证据位于 `.work/vector_ooc_20260906/candidate_descriptor_compact/` 和 `candidate_address_microop/`。 |
| 2026-09-06 | 本提交 | Vector Engine OOC | 3,194 | 3,184 | -10 (-0.31%) | 2,113 | 0 | +1.040 | 删除 SRC0、SRC1、SRC2、DST 和 mask 五组只跨越 `ST_CHECK` 使用的 20-bit base 暂存寄存器；任务接收时把 descriptor base 直接写入既有 current-address 与 row-base 寄存器，保留 `ST_CHECK`、普通/fast 地址检查、fast action/progress 流水边界和全部接口周期。FF 减少 98，CARRY4 保持 305；controller 为 2,307 LUT/1,071 FF，flatten 后 datapath 归属为 877 LUT/1,042 FF。WNS +1.035→+1.040 ns，WHS 保持 +0.055 ns，TNS/THS 均为 0。fast/serial 回归保持 54/98 个 PE 请求，accept 到首个 L1 请求均为 3 拍，真实 context 保持 553 cycles、32/17 grants 和 240 个 Vector wait cycles。A/B 各 141 条综合告警，类别和数量一致，无 error、critical warning 或 `Timing 38-242`。证据位于 `.work/vector_ooc_20260906/candidate_address_microop/`、`candidate_base_payload_elim_full_20260906/`，结构化结果见 `docs/performance/npu_vector_base_payload_area_20260906.json`。 |
| 2026-09-06 | 本提交 | Vector Engine OOC | 3,184 | 3,143 | -41 (-1.29%) | 2,113 | 0 | +1.107 | 串行写回把“结果左移到可变 byte lane”的 64-bit 插入网络改成按 dtype 复制 byte/halfword/word，再用低位地址做有限旋转；既有 byte strobe 只提交目标字节，因此禁用 lane 的复制值不可观察。CARRY4 保持 305，FF 不变；完整顶层净减 41 LUT，flatten 后 controller/datapath 分别为 2,288/855 LUT。WNS +1.040→+1.107 ns，WHS 保持 +0.055 ns，TNS/THS 均为 0。970,016 组写回等价、fast/serial 的 1,389/1,785 拍逐拍接口 trace、54/98 个 PE 请求、553-cycle context 与严格 lint 全部通过。A/B 各 141 条综合告警，类别和数量一致，无 error、critical warning 或 `Timing 38-242`。证据位于 `.work/vector_ooc_20260906/candidate_base_payload_elim_full_20260906/`、`write_lane_candidate_full_20260906/`，结构化结果见 `docs/performance/npu_vector_write_lane_replication_area_20260906.json`。 |

上表中 2026-09-05 的 Direct PE 和 Direct Array INT4 回归沿用了当时“每个 INT4 占一个符号扩展字节”的实现，只能证明对应提交没有破坏当时语义，不能证明当前要求的 packed INT4 或 819.2 GOPS 峰值。恢复后的规范为低半字节保存偶数下标、高半字节保存奇数下标；奇数元素个数只在最后一个字节补齐未用半字节，不增加半字节起始地址字段。

### Complex 吞吐与 Qwen 调用占比审计（2026-09-06）

本轮只增加周期观测测试与结构化记录，没有修改生产 RTL。测试使用无额外背压的单拍 L1 模型，从任务接受计数到完成有效，因此结果是当前 Complex 引擎自身的微例下界，不是全系统延迟预测。完整 Complex 功能检查和 87 笔独立数学参考检查均通过。INT8 Sigmoid ACT 为 425.0 cycles/element，Tanh ACT 为 382.3 cycles/element，量化 Sigmoid ACT 为 445.2 cycles/element；INT8 Softmax 为 427.0 cycles/element，2×3 因果 Softmax 为 229.3 cycles/element、688 cycles/row，量化 Softmax 为 401.8 cycles/element；NORM 与量化 NORM 分别为 455.5 和 472.0 cycles/element。这些用例有 91.0%～97.2% 的周期停留在数学请求/响应状态。独立数学单元对正常有限值的延迟范围为：EXP 143～183、倒数 118～161、Sigmoid 204～320、Tanh 32～326、GELU 400～411、SiLU 220～332、RSQRT 134～178 cycles；特殊值或钳位快速返回的 3 cycles 不代表持续吞吐。

整数路径也受标量状态机限制：STAT SUM 为 6.33 cycles/element，量化 ADD、MUL、REQUANT 分别为 21.875、16.5 和 14.75～15.0 cycles/element。当前已接受的 Complex OOC 为 8,774 LUT、5,508 FF、0 BRAM、6 DSP、WNS +0.356 ns；其中 controller 归属 5,553 LUT/3,930 FF/4 DSP，占全引擎 LUT 的 63.29%，`math_seq` 为 2,856 LUT/1,206 FF/2 DSP，占 32.55%。最差路径仍是 18 级 controller 状态到统计平方寄存器的数据路径。直接复制整套 `math_seq` 会按份增加约 2,856 LUT，而且不能消除当前 controller 关键路径，因此不作为并行化方案。

必须区分当前实测调用与未来卸载规划。当前 Qwen 部署包只生成 Matrix 命令；现有 Prefill 32×1024×384 记录共 51 条命令，其中 48 条 Direct Matrix、3 条 DMA，Complex 为 **0 条、0% 调用占比和 0 RTL cycles**。RMSNorm、RoPE、因果 Attention/Softmax、残差和 SwiGLU 仍由 Host C++ 执行，其耗时没有进入 RTL 引擎周期计数。若未来增加分段归约/完成/应用语义，并假设一个描述符覆盖一个逻辑张量，则 28 层单次 forward 可投影为 253 个 Complex 等价调用：113 个 NORM、56 个残差 ADD，以及各 28 个因果 Softmax、SiLU 和 gate MUL。Prefill 长度 32 时对应 12,196,864 次 element visit，NORM、ADD、SiLU、MUL、Softmax 分别占 37.88%、15.05%、22.57%、22.57%、1.94%。该组数字是未来语义工作量投影，**不是当前已经发出的命令或实测 RTL 周期**；现有单条 256 元素上限不能直接表示宽度 1,024 的 NORM 和宽度 3,072 的 ACT/MUL。

下一步按操作族拆分：量化 ADD/MUL/REQUANT 迁入统一 64-bit 流式 compute 通路，目标 INT8/INT16 分别为 8/4 lanes、INT32 输入 requant 为 2 lanes，MUL 复用 Matrix PE 子集；STAT 使用 8/4/2-lane 平衡归约树和行累加器，跨段保存 `{count,sum,sumsq,max}` 并显式 finalize，因果 mask 在 max 与指数和归约前生效；Qwen 首先筛选 II=1 的定点或分段 LUT SiLU，分别综合 1/2/4 lane；NORM 使用宽整数 sum/sumsq、每行一次 RSQRT 和宽仿射应用；Softmax 采用 max、exp+sum、normalize/write 三阶段，以 1～2 条 EXP 流水作为面积调节项。controller 只保存校验后的紧凑上下文，qparams 放入独立小 RAM/寄存器文件，读、算、写用浅 FIFO 解耦，bank 级发射留在 compute/L1 层而不放入 Scheduler。完整周期、状态占用、面积层次、来源哈希及当前/未来分类见 `docs/performance/npu_complex_throughput_audit_20260906.json`。

首轮隔离 STAT 探针为每拍 1/2/4 个 signed INT8 lane 同时生成 `{count,sum,sumsq,max}`，跨拍保持行累加，并在结果端支持 ready/valid 背压；每个配置均通过 1,000 个随机行、33,254 个元素和每行 0～3 拍结果背压，Verilator `-Wall` 为零告警。相同 `xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、1 ns I/O delay、`AreaOptimized_high/ExploreArea`、`flatten_hierarchy=rebuilt` 和 `general.maxThreads=2` 下，宽累加表达式的 1/2/4-lane 结果分别为 277/231/413 LUT、273 FF、1/2/4 DSP、WNS +3.260/+2.248/+0.685 ns。显式窄位宽平衡树在 4-lane 下为 401 LUT、273 FF、76 CARRY4、4 DSP、WNS +1.271 ns、WHS +0.109 ns，相对同宽参考减少 12 LUT 和 4 CARRY4，WNS 改善 0.586 ns；2-lane 平衡写法却从 231 增至 310 LUT，故淘汰该参数下的编码。两组全部 setup/hold 的 TNS/THS 和失败端点均为 0，只有相同的并行综合条件及 OOC DRC 提示。

该 4-lane 结果只通过了数据通路探针门槛，尚未替换生产 RTL。它每周期只处理 4 个 INT8，即 64-bit 输入字的一半；尚未包含 L1 word cache、bank 请求、因果/显式 mask、INT16/INT32 lane、描述符控制和分段 finalize，也没有完整 Complex A/B，因此不能宣称已经达到 64-bit INT8 满带宽或全引擎面积下降。4 个平方 DSP 与当前 controller 内共享 32×32 `qfull_product` 的 4 DSP 数量相同；只有在量化 ADD/MUL/REQUANT 迁出并证明完整复用关系后，才可能在不增加 Complex DSP 预算的情况下替换。结构化结果和证据哈希见 `docs/performance/npu_complex_stat_reduce_probe_20260906.json`；生产集成前继续补 8-lane 同口径筛选，并完成 mask、dtype、L1 和完整引擎回归。

8-lane 补充探针直接接收一个 64-bit word 的 8 个 signed INT8 元素。未加流水的平衡树虽然只有 550 LUT、273 FF、96 CARRY4 和 8 DSP，但输入平方依次经过 DSP、三级窄归约与 64-bit 行累加，形成 24 级逻辑路径；WNS -0.681 ns、TNS -20.598 ns、60 个 setup 失败端点，按时序门槛淘汰。在平衡树与行累加器之间加入一项可停顿 ready/valid beat 寄存后，连续输入仍保持 II=1，只增加一拍任务延迟；1,000 个随机行、66,083 个元素和结果背压验证通过，Verilator `-Wall` 零告警。相同 OOC 下为 547 LUT、321 FF、96 CARRY4、8 DSP、WNS +1.492 ns、WHS +0.064 ns，setup/hold 的 TNS/THS 和失败端点均为 0。相对 4-lane 正向探针增加 146 LUT、48 FF、20 CARRY4 和 4 DSP，WNS 增加 0.221 ns，并达到 64-bit INT8 满字 datapath 速率。8 个 DSP 比现有共享 32×32 `qfull_product` 多 4 个，因此最终选择必须在完整 Complex 和全核 DSP 预算中比较“4-lane 复用现有 4 DSP”和“8-lane 满字吞吐”；两个探针都未覆盖 L1/mask/INT16/INT32/controller，当前仍不进入生产 RTL。Vivado 到此停止。

## 功能恢复与微架构筛选

| 日期 | 提交/快照 | 综合范围 | LUT | FF | CARRY4 | WNS/ns | 结论 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 2026-09-06 | `247d206` | 16 个 64-bit 分段加法器 OOC | 1,072 | 3,104 | 256 | +6.331 | 为共享 64-bit 进位链加入 INT4 的 4×16-bit 分段；INT8 为 2×32-bit，INT16 为 1×64-bit。相同正式 RTL 基线为 1,072 LUT、3,104 FF、256 CARRY4、WNS +6.275 ns，因此恢复 INT4 没有增加 LUT/FF/CARRY4，WNS 改善 0.056 ns。40 万组随机向量及边界向量通过。显式三套分片表达式为 4,096 LUT、WNS +6.254 ns；逐 4-bit 手工串联为 1,584 LUT、WNS -4.352 ns，均淘汰。证据位于 `.work/matrix_segmented_adder_eval_20260906/`。该结果是算术构件筛选，尚未表示 Direct PE 已迁移到四个 INT4 累加 lane。 |
| 2026-09-06 | 历史源码 `66db0b4` | 原生 16×16 DiP `dip_gemm_core` OOC | 5,584 | 12,391 | 0 | +5.449 | 对删除前的真正 16×16 历史 DiP 源码做隔离重综合：使用 256 DSP，WHS +0.064 ns；其中预处理为 1,331 LUT/4,136 FF，阵列为 4,253 LUT/8,210 FF/256 DSP。该提交实际实例化的 PE 每拍只有一个 signed 16×16 MAC 和 48-bit 累加，不支持 INT4，INT8 也没有拆分 lane，因而不满足当前 16/4/1 MAC/PE/cycle 合同，不能用 5,584 LUT 数字替代生产 packed Matrix。结构化证据见 `docs/performance/npu_matrix_historical_dip16_ooc_20260906.json`。 |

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
| 只为 INT4 增加位平面直接归约，INT8/INT16 保留原生乘积与重组网络 | INT4 走按 A 位平面归约四个 B 的新分支，非 INT4 继续走原 16 个独立乘积网络；400,000 周期逐周期等价通过，覆盖 dtype 交错、bubble 和 clear，II=1 与流水级数不变 | 严格成对 4×4 packed PE 阵列为 12,866→16,733 LUT（+3,867，+30.06%）、3,232 FF 不变、1,920→2,560 CARRY4、0 DSP，WNS +1.698→+2.662 ns | 时序改善但面积显著增加，证明把 INT4 局部正向结构作为并列分支加入多位宽 PE 会复制算术网络；淘汰。下一候选必须让 INT4/INT8/INT16 共用同一套位平面、移位和末级累加资源，而不是按 dtype 保留两套数据通路。证据位于 `.work/matrix_packed_pe_distributed_int4_20260906/`。 |
| INT4/INT8/INT16 共用带模式权重的位平面归约 | 三种 dtype 都按 A 位平面选择并归约 B digit，模式只控制 digit 的 0/4/8 位权重及符号项，原 16 个基乘法结果已无负载并被综合删除；400,000 周期逐周期等价通过，覆盖 dtype 交错、bubble 和 clear，II=1 与流水级数不变 | 严格成对 4×4 packed PE 阵列为 12,866→17,849 LUT（+4,983，+38.73%）、3,232 FF 不变、1,920→2,784 CARRY4、0 DSP，WNS +1.698→+1.714 ns | 资源虽跨 dtype 共用，但运行时权重选择、符号修正和宽移位归约形成了更大的进位与选择网络；面积比 INT4 独立分支候选还多 1,116 LUT，淘汰。说明“共用”必须由综合后的物理资源证明，不能仅按 RTL 中的单一路径数量判定；后续允许改用原生乘法、局部固定模式专门化或其他完整阵列实测更小的等价组织。证据位于 `.work/matrix_packed_pe_distributed_int4_20260906/run_weighted_candidate/`。 |
| 在已形成 binary group sum 之后改用持久 carry-save 累加状态，结果出口再归并 | 保留相同 16 个 4×4 基乘法器、三种 dtype 的 16/4/1 MAC/PE/cycle、II=1 和外部周期语义；每种 dtype 一步状态不变量共 600,000 组、4×4 阵列 400,000 周期逐拍等价、背压稳定性和 Verilator 零告警均通过 | 严格成对 4×4 OOC 为 13,603→16,646 LUT（+3,043，+22.37%）、3,164→4,256 FF（+1,092，+34.51%）、1,920→1,440 CARRY4（-480，-25.00%）、0 DSP 不变，WNS +1.795→+1.804 ns、TNS 均为 0 | 进位链虽减少且 100 MHz 时序保持为正，但四级 64-bit 分段压缩器、双行状态和 dtype carry-mask 选择增加了更多 LUT/FF，淘汰在现有 group-sum 边界之后加入持久 CSA 的方案。若重开此方向，需把固定符号部分积直接并入固定列 Wallace/Dadda heap，并作为全新候选重新验证。证据位于 `.work/matrix_persistent_csa_20260906/`。 |
| 固定符号部分积直接进入跨 dtype 固定列 heap | 不实例化 binary 4×4 乘法器，不形成 binary product/group sum；同一 16×16 AND lattice 按 dtype 划分为 16 个 signed4×4、4 个 signed8×8 或 1 个 signed16×16 product，Baugh-Wooley 符号边沿位在目标列直接取反，固定修正作为第 17 行，统一分段 3:2 网络压至 binary contribution 后进入原 64-bit 分段累加器；保持 16/4/1 MAC/PE/cycle、II=1 和两级 payload 流水。16 个物理 INT4 tile 共 4,096 个输入组合穷举、600,024 个 contribution/一步累加不变量以及 complete 4×4 阵列 400,000 周期逐拍等价、双 result-pair 背压稳定性和最终 Verilator 零告警均通过 | 严格成对 4×4 OOC 为 13,603→18,864 LUT（+5,261，+38.68%）、3,164→4,672 FF（+1,508，+47.66%）、1,920→512 CARRY4（-1,408，-73.33%）、0 DSP 不变，WNS +1.795→+5.164 ns、TNS 均为 0 | 固定 heap 显著减少进位链并改善 3.369 ns WNS，但 dtype 控制的 B-bit permutation、目标列选择、segment carry mask、压缩网络和 192-bit/PE 中间状态增加更多 LUT/FF；淘汰每 PE 内跨 dtype 全局列重排的 direct heap。后续若继续，只筛选局部固定 4×4 raw-PP 两行压缩后重排少量冗余行的结构。证据位于 `.work/matrix_direct_partial_heap_20260906/`。 |
| 固定 4×4 tile 内 raw partial product 压成两条冗余行，再分组重组多位宽 | Baugh-Wooley 符号边沿取反和三位固定修正在每个 4×4 tile 内完成，仅用六个全加器生成两条冗余行；INT8 由四个 tile 的八条行压成两条，完整 PE 的四个 group 各按 `8→6→4→3→2` 压缩并寄存双行，下一拍归一化后沿用统一重组和 64-bit 分段累加。动态/固定四种符号模式的 base4 共 2,048 项、base8 共 524,288 项穷举通过；完整 4×4 packed 阵列 400,000 周期逐拍等价通过，覆盖 clear/load、气泡、连续 valid、dtype 交错、两个 result pair 和背压稳定，保持 16/4/1 MAC/PE/cycle 与 II=1 | 隔离 base4 为 4,545→2,849 LUT（-1,696，-37.32%）、2,048→3,153 FF、736→0 CARRY4、WNS +5.244→+7.098 ns；隔离 base8 为 5,585→5,393 LUT（-192，-3.44%）、1,024→1,664 FF、1,024→0 CARRY4、WNS +4.272→+5.379 ns；但完整 4×4 packed 阵列为 12,866→13,601 LUT（+735，+5.71%）、3,232→4,060 FF（+828，+25.62%）、1,920→864 CARRY4（-1,056，-55.00%）、0 DSP，WNS +1.698→+4.130 ns、TNS 均为 0 | 局部 mapper 和 base8 均正向，但完整 PE 中通用 `8→2` 压缩树、双行寄存及下一拍归一化的成本超过局部收益；100 MHz 时序改善但 LUT 门槛失败，拒绝生产集成。两侧均无 error/critical warning，告警类别一致，DRC 均只有 OOC 的 `CFGBVS-1`。不得把局部数字线性外推。证据位于 `.work/matrix_tile_local_csa_20260906/`。 |
| 把 dtype 相关的 digit/sign 路由显式移到阵列行列入口 | 单 PE 核心逐周期等价通过；每行和每列只放一个 58-LUT 解码器，PE 接收展开后的 digit/sign 总线 | 独立核心为 777 LUT、262 FF、WNS +2.353 ns；但 4×4 真实阵列为 13,803 LUT、4,183 FF、WNS +2.349 ns，同口径直接分组阵列为 13,615 LUT、4,192 FF、WNS +2.353 ns | 真实阵列增加 188 LUT，证明 Vivado 已能从直接写法中跨实例共享部分选择逻辑；显式宽解码总线增加扇出和边界成本，淘汰。不得采用 777 LUT 核心加解码器的线性估算。证据位于 `.work/matrix_packed_pe_20260906/run_array_4x4_{grouped,shared_decode}_ooc/`。 |
| 在阵列入口直接形成 5-bit 符号扩展 digit，PE 内统一使用 5×5 signed 表达式 | 400,000 周期逐周期等价通过；保持两级流水和统一分段累加 | PE 核心 808 LUT、262 FF、WNS +2.353 ns；对应 4-bit digit/sign 核心为 777 LUT | 核心增加 31 LUT，且还没有计入入口扩展逻辑；淘汰，继续保留综合器对固定/动态符号 4×4 基乘法器的分别优化。证据位于 `.work/matrix_packed_pe_20260906/run_ext_decode_core_ooc/`。 |
| 两段 radix-4 Booth 基乘法与无符号最高位修正 | 把 4×4 乘法的低四位编码为两段 `0/±B/±2B` 部分积；仅在 A 按无符号解释且最高位为 1 时补 `B<<4`，固定和运行时符号接口保持不变。所有输入、动态四种符号组合及四种固定符号实例穷举通过，完整 PE 400,000 周期逐周期等价通过；16/4/1 MAC/PE/cycle、II=1 和两级流水不变 | 实验分组 PE：单 PE 964→904 LUT（-60，-6.22%），4×4 阵列 13,615→12,719 LUT（-896，-6.58%），WNS 均为 +2.353 ns。正式 `npu_matrix_outer_pe` 4×4 阵列：8,092→8,586 LUT（+494，+6.11%）、1,848→1,849 FF、1,392→1,072 CARRY4，WNS +3.793→+3.918 ns | 在实验分组结构中正向，但生产 PE 已将原生 `*` 更好地常量折叠；换用 Booth 后虽减少 320 CARRY4 并改善 0.125 ns WNS，但 LUT 增加，因此拒绝合入生产 RTL。与组结果寄存叠加亦增加 874 LUT。证据位于 `.work/matrix_packed_pe_20260906/run_booth_grouped_ooc/`、`.work/matrix_booth_production_ooc_20260906/{baseline_ooc,candidate_ooc}`，结构化记录见 `docs/performance/npu_matrix_booth_packed_pe_area_20260906.json`。 |
| 固定 INT4 阵列入口按行共享 A 的 radix-4 recode | 只测 signed INT4 理想下限：每行把 16 个 A nibble 各编码为两段 Booth code，16 列复用；PE 只保留 B 倍数选择、四个固定 dot4 归约和原 4×16-bit 累加。没有增加 INT8/INT16 并列路径；signed4×signed4 全 256 组穷举和完整 4×4 阵列 400,000 周期逐拍等价通过，覆盖 clear、两个 pair 的 C seed load、output shift、bubble、连续 valid、idle hold 和 6 次任务中复位 | 固定 INT4 的生产原生 PE 参考与 row-shared 候选严格 4×4 OOC 为 10,150→7,932 LUT（-2,218，-21.85%）、2,720→2,200 FF（-520，-19.12%）、1,936→1,344 CARRY4（-592，-30.58%）、0 DSP，WNS +2.682→+2.985 ns、TNS 均为 0，WHS +0.118→+0.208 ns。256 个原生 base4 后代为 6,480 LUT，256 个 Booth product 后代为 3,444 LUT；product 侧减少 3,036 LUT，其他归约/累加归属增加 818 LUT | 这是固定 INT4-only 的正向下限探针，不支持 INT8/INT16，不能进入生产多位宽 PE，也不计作 Matrix 目标达成。row recode 是纯 bit permutation，综合为 0 LUT；4×4 结果线性投影到 16×16 仍约 126,912 LUT，远高于约 25,000 LUT 目标。下一步必须把互斥的 INT8/INT16 任务模式折入同一物理网络，并重新通过 4×4、16×16 与完整 Matrix 门槛。证据位于 `.work/matrix_int4_fixed_row_shared_20260906/`，结构化记录见 `docs/performance/npu_matrix_fixed_int4_row_shared_lower_bound_20260906.json`。 |

#### 固定列 direct partial-product heap 的结构与失败原因

为避免重复此前“binary group sum 后叠加 CSA”的负向路径，本轮直接从 256 个一位部分积建立统一 heap。物理 cell `(r,c)` 的 A 输入始终为 `A[r]`。INT4 下，`d=r/4`、`i=r%4`、`g=c/4`、`j=c%4`，B 位为 `B[16*g+4*d+j]`，目标列为 `16*g+i+j`；INT8 下，`d=r/8`、`i=r%8`、`g=c/8`、`j=c%8`，B 位为 `B[16*g+8*d+j]`，目标列为 `32*g+i+j`；INT16 下 B 位为 `B[c]`，目标列为 `r+c`。三种模式共用同一组 16×16 AND cell，仅改变输入位重排和目标列连接。

各逻辑乘法均按有符号 Baugh-Wooley 处理：只落在一个符号边沿的 cell 把 `A_bit & B_bit` 取反，sign×sign cell 保持正权；修正在 accumulator segment 的最终宽度计算，INT4 每个 16-bit segment 为 `16'hfe40`，INT8 每个 32-bit segment 为 `32'hffff0200`，INT16 为 `64'hffff_ffff_8001_0000`。因此不需要先得到 binary product 再符号扩展。16 个 sparse 64-bit cell rows 加一行修正按 `17→12→8→6→4→3 | register | 2→segmented CPA | register` 固定压缩；每一级在 INT4 的 bit 16/32/48 或 INT8 的 bit 32 杀死跨 segment carry，随后沿用原 binary segmented accumulator。clear/load 会冲刷流水 valid，accepted step 到 accumulator update 仍为三拍、II=1。

功能验证首先对 16 个物理 INT4 tile 分别穷举 256 个 signed4×4 输入对，共 4,096 例；随后对 direct-row、完整 17-to-3-to-binary heap、随机旧 accumulator 做 600,024 个一步不变量，其中每种 dtype 为 200,000 个随机例加 8 个极值例。complete 4×4 阵列的 400,000-cycle A/B 覆盖 14,991 次 clear、29,982 次 load、202,013 个 valid step、67,823 个 bubble、142,700 次连续 valid、两个 result pair 各 14,990 次接收，以及 14,905 个背压周期；背压期间 selector、valid 和两侧输出保持稳定。三个最终 Verilator build 均为零告警。

Vivado 2024.2.1 严格配对使用同一 source list 和未变化的 SHA-256 快照，先 reference 正常退出后再运行 candidate；器件为 `xc7a200tfbg484-3`，`general.maxThreads=1`，约束为 10 ns clock、0.2 ns uncertainty、1 ns 数据 I/O delay，directive 为 `AreaOptimized_high` 和 `ExploreArea`。reference/candidate 分别为 13,603/18,864 Slice LUT、3,164/4,672 FF、1,920/512 CARRY4、0/0 DSP、WNS +1.795/+5.164 ns、TNS 0/0。两侧均为零 error、零 critical warning，candidate 没有新增 warning category；DRC 都只有 OOC 环境下的 `CFGBVS-1`。

Candidate 的 logical LUT primitive 为 25,248，最终 Slice LUT 为 18,864；reference 对应 15,761 和 13,603。逻辑 primitive 与 Slice LUT 的差从 2,158 增至 6,384，说明 Vivado 已经合并了相当数量的 XOR/majority 双输出，负向结果并非简单的 LUT6_2 未识别。每个 rebuilt candidate PE 仍需 1,162–1,197 LUT、292 FF，平均 1,179 LUT/PE；主要成本来自三种 dtype 对同一部分积的 B 位选择和跨列布线，以及五级 pre-register compressor。后续 Matrix 候选必须保留正 WNS，同时减少 dtype-controlled 全局路由；可筛选在固定 4×4 tile 内直接把 raw partial products 压为少量冗余行，再在高层只重排这些行的结构，但仍不得恢复 binary product/group sum 边界。

#### Tile-local CSA2 的局部收益与完整 PE 失败原因

为检验固定小位宽压缩能否避免全局 heap 的 dtype 重排成本，本轮把 Baugh-Wooley 符号处理限制在 4×4 tile 内。对位 `(i,j)`，先计算 `negative(i,j)=(sa && i==3) XOR (sb && j==3)` 和 `q(i,j)=(a[i]&b[j]) XOR negative(i,j)`；修正位为第 3 列 `sa XOR sb`、第 4 列 `sa AND sb`、第 7 列 `sa OR sb`。原始列高 `1,2,3,4,3,2,1` 只需六个固定全加器即可压为两条 8-bit 冗余行；17-bit 版本把最高修正重复到 bit16，使双行之和等于符号扩展后的 digit product。结构不实例化器件原语，也不附加资源映射属性。

功能门槛中，base4 对动态四种 signed/unsigned 组合与四种固定参数组合共完成 2,048 项穷举；四个 tile 组成的 base8 对全部 `256×256` 输入及动态/固定符号组合完成 524,288 项穷举。完整候选保持生产 digit 路由，四个 group 各把八条冗余行按 `8→6→4→3→2` 压缩并寄存，下一拍各用一个 17-bit CPA 归一化，再进入相同的 dtype 重组和 64-bit 分段累加。4×4 packed PE 阵列 400,000 周期逐拍等价通过，覆盖 105 次 clear、349,731 个 valid、50,164 个 bubble 和 305,653 次连续 valid，并检查所有 16 个 PE 的累加状态、load/clear 流水冲刷、两个 result-pair 选择及背压期间 valid/selector/output 稳定性；最终 Verilator lint 为零告警。

单线程严格 OOC 使用相同 source SHA，器件、约束和 directive 与前述实验一致。隔离 256 个 base4 cell 从 4,545 LUT、2,048 FF、736 CARRY4、WNS +5.244 ns 降为 2,849 LUT、3,153 FF、0 CARRY4、WNS +7.098 ns；隔离 64 个 base8 cell 从 5,585 LUT、1,024 FF、1,024 CARRY4、WNS +4.272 ns 降为 5,393 LUT、1,664 FF、0 CARRY4、WNS +5.379 ns。完整 4×4 packed 阵列却从 12,866 LUT、3,232 FF、1,920 CARRY4、WNS +1.698 ns 增至 13,601 LUT、4,060 FF、864 CARRY4、WNS +4.130 ns，双方均为 0 DSP、TNS 0。reference/candidate 分别有 36/20 条 `Synth 8-7129` 和各 1 条 `Synth 8-7080`，没有 error、critical warning 或 candidate 新增告警类别；DRC 都只有 OOC 环境的 `CFGBVS-1`。最早一次 reference Tcl 在综合前解析失败，已明确排除，不计入配对结果。

该结果证明固定 4×4 压缩器本身能减少 LUT 和进位链，但完整 PE 为每组增加的通用全宽 `8→2` 压缩、双行寄存与下一拍归一化抵消并反超了局部收益。CARRY4 减少 55% 且 WNS 改善 2.432 ns，只能说明冗余表示达成了时序目标，不能弥补 735 LUT 的面积退化。因此不改生产 RTL，也不把 base4/base8 局部降幅外推到 16×16；若继续该方向，应先筛选稀疏固定列 group heap 和符号扩展高位的因式分解，并重新通过完整生产 4×4 阵列门槛。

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

Direct 广播阵列按数据格式固定每拍 K 展开：INT4/INT8/INT16 分别为 16/4/1。L1BUF 的物理面板响应扩为 32 个 64-bit word：INT4 的 A 为 16 行×64 bit、B 为 16 列×64 bit，共 16+16=32 word；INT8 的 A 为 16 行×32 bit、B 为 16 列×32 bit，共占 16+8=24 个有效 word；INT16 的 A 为 16 行×16 bit、B 为 16 列×16 bit，共占 16+4=20 个有效 word。INT4 的两个元素仍打包在一个字节中，偶数下标放低半字节、奇数下标放高半字节；奇数元素尾部的未用高半字节填零。

动态有符号、集中符号修正、阵列共享预解码、分组字节重组和 Booth 部分积等完整 PE 候选均已完成逐周期仿真和同口径 OOC。实验分组 PE 中的最小 4×4 候选为 Booth 基乘法配合原乘积寄存边界的 12,719 LUT，相对分组基线减少 896 LUT 并保持 +2.353 ns WNS；但把相同基乘法替换放入正式 `npu_matrix_outer_pe` 后，4×4 阵列从 8,092 增至 8,586 LUT，因此生产 RTL 保持原生乘法表达式。组结果寄存在原生乘法基线中能减少 26 LUT 和 960 FF，但与 Booth 组合后反而比 Booth 乘积寄存版本增加 874 LUT；显式阵列共享 digit/sign 解码也在单 PE 核心报告中看似节省 187 LUT，却在 4×4 实阵列中增加 188 LUT。后续不依据拆分核心线性外推，也不默认把两项局部正向修改叠加；所有跨 PE 共享和流水边界组合必须用至少 4×4 成对综合筛选，候选还必须在生产 PE 层级复验。当前结果只作为微架构筛选结果，尚未替换正式 packed PE。进入正式 RTL 前还需同时验证多 lane 的 `accumulate_c` 装载、结果写回、非规则 N 尾部屏蔽和 K 分块续算。INT4 的 16-bit 局部累加 lane 对最坏正乘积采用 K≤511 的安全块长，块间符号扩展为 INT32 后续加，避免局部溢出。只接受功能、16/4/1 MAC 吞吐和正 WNS 都不退化的实现。

单 PE OOC 只用于比较单 PE 实现。按旧无 DSP 603 LUT 和 256 个 PE 线性估算约为 154,368 LUT；这不是数学下限，实际整阵列会因共享控制、DSP 映射和跨层优化而变化。现有结果没有证明 45,000 LUT 全核目标可达，不能把 PE 共享和外围压缩的预计收益提前计入；后续必须用真实 16×16 自动映射阵列和全核综合复核。

### 2026-09-06：恢复 Vector packed INT4 RTL 功能基线

本提交恢复 Vector Engine 和真实共享 MAC 的 packed INT4 数据通路，只建立后续面积 A/B 综合所需的功能基线，**不计为面积正向优化**。Vector 的 INT4 存储与地址语义为：一个字节存放两个有符号 INT4 逻辑元素，偶数元素位于低半字节，奇数元素位于高半字节；奇数个元素的最后一个字节把未使用的高半字节填零。描述符中的 INT4 element stride 表示相邻 packed 字节存储单元之间的字节跨度，连续存储取 1；同一字节内的低、高半字节由逻辑元素下标选择，行跨度按 `ceil(logical_length / 2)` 字节计算。广播 INT4 标量使用低半字节，mask 仍按逻辑元素逐字节存放。输出端在同一字节的两个结果之间保留低半字节，待高半字节产生后合并写回；奇数尾直接写 `{4'b0, low_nibble}`，不需要真半字节寻址或字节级读改写。

64-bit Vector MUL 快速通路现在每次请求处理 16 对 packed INT4，响应返回 16 个 signed 32-bit 乘积；INT8 和 INT16 仍分别处理 8/4 个逻辑元素。共享 MAC 每个 4×4 group 使用同一组 16 个物理 4×4 基乘法器：INT4 直接形成 16 个乘积，INT8 把每四个 4×4 结果重组为一个 8×8 乘积，INT16 再把四个 8×8 部分积重组为一个 16×16 乘积。共享阵列的固定请求到响应延迟仍为 3 拍，INT8/INT16 原有请求数、结果顺序和背压语义不变。

功能验证覆盖了低/高半字节选择、跨字节地址推进、5/17 元素奇数尾、两行奇数长度、同字节 mask 合并、饱和/回绕、L1 与 PE 响应背压，以及 INT8/INT16 旧用例。独立 Vector fast/serial 回归分别通过，PE 请求数为 54/98；8×8、16×16 和 8×16 shared-MAC 的逐拍固定延迟 scoreboard 通过，其中随机 8×8 用例完成 341 个请求；真实 `npu_matrix_vector_engine` 联调通过 Vector→arbiter→16×16 shared PE→response→L1 完整路径，报告 `cycles=553`、Matrix/Vector grants 为 `32/17`。Vector 与 shared-MAC 修改文件的 Verilator lint 无 warning/error；context 联调只保留 Matrix 文件中既有的 `window_close_i` 未使用告警。

compiler 的 packed INT4 存储 ABI、pack/unpack、stride、odd-tail、模型 artifact 与 driver 一致性将在单独提交中完成；当前记录不宣称编译器已经能生成该格式，也不采用主工作区中曾出现的一元素一字节临时实现。完成本功能提交后，以同一提交作为完整 `npu_vector_engine` 严格 OOC 基线，再根据综合网表层次选择面积候选。

#### Vector 地址状态复用与 100 MHz 时序修复

packed INT4 功能提交 `1fbcbc8` 的完整 `npu_vector_engine` 严格 OOC 基线为 3,533 LUT、2,457 FF、387 CARRY4、0 DSP，其中 controller 为 2,668 LUT/1,417 FF，datapath 为 865 LUT/1,040 FF。100 MHz 下 WNS -0.449 ns、TNS -1.628 ns，共 18 个 setup 失败端点；WHS -0.010 ns、THS -0.177 ns。最差路径从 `row_q` 出发，串过 32-bit 行末选择和列末比较，再由 INT4 低半字节延迟写回条件门控 `l1_req_valid_o`，共有 20 级逻辑和 12 个 CARRY4。证据位于 `.work/vector_ooc_20260906/packed_baseline_retry_1fbcbc8/`。

正向候选利用既有 `ST_ADDR_CHECK` 周期提前寄存当前元素的 `last_col/last_row`，写请求阶段只读取寄存标志，状态数、接口拍数和背压行为不变；同时让 fast 与 serial 路径复用 src0/src1/dst 的 current-address 和 row-base 六组 33-bit 寄存器，不再保存内容相同的 fast 副本。完整 Vector 同口径 OOC 为 3,516 LUT、2,257 FF、378 CARRY4、0 DSP，相对基线减少 17 LUT、200 FF 和 9 CARRY4；WNS +1.045 ns、TNS 0，WHS +0.053 ns、THS 0，100 MHz setup/hold 均通过。controller 降为 2,652 LUT/1,217 FF，datapath 为 864 LUT/1,040 FF。Vector fast/serial 回归分别保持 54/98 个 PE 请求，真实 Matrix/Vector context 仍为 553 cycles、32/17 grants，Verilator lint 无 warning/error。证据位于 `.work/vector_ooc_20260906/candidate_addr_reuse_timing/`。该修改达到时序收敛并减少重复状态，但完整 Vector 仍高于 3,000 LUT 预算，后续继续针对 controller 的描述符校验、地址生成和状态输出译码做完整 OOC A/B。

非乘法执行流水原先把 ADD/SUB、比较、选择、CLAMP 和 ReLU 的共同算术结果统一扩成 48 bit。两个 signed 32-bit 数加减的完整数学范围恰好只需要 signed 33 bit，因此在保留乘法侧独立 48-bit 累加器的前提下，把 `npu_vector_exec_pipeline` 的算术结果和上下界比较器缩为 33 bit。测试新增 INT32 最大/最小值的饱和与回绕边界；Vector fast/serial 和真实 context 回归均通过，周期及 PE 请求数不变。完整 Vector 严格 OOC 为 3,500 LUT、2,257 FF、374 CARRY4、0 DSP，相对上一提交再减少 16 LUT 和 4 CARRY4，FF 不变；执行流水层次从 403 降至 387 LUT，controller 保持 2,652 LUT；WNS +1.045 ns、WHS +0.053 ns，setup/hold 裕量不变。证据位于 `.work/vector_ooc_20260906/candidate_exec33/`。

描述符只在任务接收时采样，原 controller 仍保存了完整 32-bit header、多个互斥的 high/reserved 校验标志和 10-bit numeric 配置。候选在接收边界把返回相同 `BAD_DESC` 的固定字段检查压成一个 `descriptor_bad` 位，把按 opcode/broadcast/mask 选择的高地址检查压成一个 `base_high_error` 位；运行期 numeric 配置只保留实际使用的 8 bit。所有可达 L1 故障地址最多 33 bit，controller 内部 fault 寄存器由 48 bit 缩到 33 bit，外部 48-bit done 接口仍做零扩展，故障状态、地址和值保持一致。Vector fast/serial、边界错误与真实 context 回归通过，周期和请求数不变。完整 Vector 严格 OOC 为 3,454 LUT、2,211 FF、374 CARRY4、0 DSP，相对上一提交减少 46 LUT 和 46 FF；controller 从 2,652 LUT/1,217 FF 降为 2,602 LUT/1,171 FF。WNS +1.030 ns、WHS +0.055 ns，100 MHz setup/hold 继续通过。证据位于 `.work/vector_ooc_20260906/candidate_descriptor_compact/`。

进一步检查 post-opt 网表可见，SRC0、SRC1、DST 各自同时保留了 serial 行/列地址求和与 fast 行/beat 地址求和；这些运算在任务和状态上互斥，却因先分别求和、后选择写回而形成多套 33-bit CARRY4 链。本次把三路地址推进统一为一个微操作：先选择 row-base 或 current-address，再选择 row-stride、element-stride 或 fast 固定 beat delta，最后每路只经过一套 33-bit 加法器。`ST_ADDR_CHECK` 继续寄存地址有效性和行列末标志，`fast_write_action_q` 与 `fast_write_progress_q` 继续隔离写响应后的控制路径，因此没有把选择逻辑推回请求或响应关键路径。

完整 `npu_vector_engine` 严格 A/B 从 3,454 降到 3,194 LUT（-260，-7.53%），CARRY4 从 374 降到 305，FF 保持 2,211，DSP 保持 0；controller 由 2,602 降到 2,351 LUT/1,171 FF，datapath 因 flatten 后归属变化从 852 降到 843 LUT/1,040 FF。WNS 从 +1.030 微增至 +1.035 ns，WHS 保持 +0.055 ns，TNS/THS 均为 0。fast/serial Vector 回归分别保持 54/98 个 PE 请求；在已合入 packed INT4 软件 ABI 和 Matrix tail 支持的 `acf203b` 上复验真实 context，仍为 553 cycles、32/17 grants、240 个 Vector wait cycles。综合器打印的 141 条告警类别与数量完全相同，无 `Timing 38-242`、error 或 critical warning。证据位于 `.work/vector_ooc_20260906/candidate_address_microop/`；当前完整 Vector 已接近 3,000 LUT 阶段目标，但仍需继续压缩约 194 LUT，并在最终全核综合中复核层次归属和布线时序。

#### Vector descriptor base 暂存删除

SRC0、SRC1、SRC2、DST 和 mask 的 20-bit descriptor base 原先先写入五组专用寄存器，在下一拍 `ST_CHECK` 再复制到对应的 33-bit current-address 与 row-base 寄存器，此后专用寄存器不再使用。候选在任务接收边界直接装载既有地址寄存器，同时继续经过 `ST_CHECK` 和普通/fast 地址检查状态；fast 对齐条件读取已装载的 current-address 低位。无效 descriptor 仍在 `ST_CHECK` 完成状态判定，不发出 L1 请求；下一任务在检查前覆盖全部地址寄存器，因此错误任务写入的内部地址既不对外可见，也不会被后续任务复用。

controller-only 严格配对综合为 1,484→1,445 LUT、1,168→1,070 FF，213 CARRY4 和 WNS +2.314 ns 不变；完整 Vector 为 3,194→3,184 LUT、2,211→2,113 FF，305 CARRY4 和 0 DSP 不变。flatten 后 controller 减少 44 LUT/100 FF，datapath 归属增加 34 LUT/2 FF，因此完整顶层净减少 10 LUT/98 FF，顶层总量是面积结论。WNS 从 +1.035 增至 +1.040 ns，WHS 保持 +0.055 ns。fast/serial 基线与候选的总周期分别同为 1,388/1,784；31 个会访存的任务从 accept 到首个 L1 请求均为 3 拍，4 个 BAD_DESC、unsupported 或 zero-shape 类任务保持无 L1 请求；fast 模式回归覆盖 2 次 fast→serial 和 3 次 serial→fast 切换。真实 context 仍为 553 cycles、32/17 grants、240 个 Vector wait cycles。严格 lint 为 0，完整 OOC 两侧告警类别和数量逐项相同。当前完整 Vector 距 3,000 LUT 阶段目标还差 184 LUT。

#### Vector 串行写回可变 lane 网络压缩

串行写回原先调用通用 `store_element_data`，把 INT4/INT8/INT16/INT32 结果零扩展后按 byte offset 左移到 64-bit L1 写数据，综合为按 dtype 和地址控制的宽可变插入网络。候选利用 L1 byte strobe 只提交目标字节这一接口语义：INT4/INT8 把目标 byte 复制到八个 lane，INT16 把 halfword 复制四次并按奇偶 byte offset 旋转，INT32 把 word 复制两次并按低两位 byte offset 旋转。目标 lane 的有效字节与原实现完全相同，其他 byte lane 虽由零变为复制值，但 strobe 为零，对存储和下游协议不可观察；packed INT4 的低/高半字节合并和奇数尾部高半字节填零保持不变，fast 写回逻辑没有修改。

独立 datapath 探针由 1,790 降至 1,671 LUT，仅作为筛选依据；验收采用完整 `npu_vector_engine` 同口径 OOC，结果从 3,184 降至 3,143 LUT（-41，-1.29%），2,113 FF、305 CARRY4 和 0 DSP 不变。flatten 后 controller 从 2,307 降至 2,288 LUT，datapath 从 877 降至 855 LUT；跨层归属会随 rebuilt flatten 改变，因此只以完整顶层净变化为面积结论。WNS 从 +1.040 提升至 +1.107 ns，WHS 保持 +0.055 ns，TNS/THS 均为 0，100 MHz setup/hold 通过。当前完整 Vector 距 3,000 LUT 阶段目标还差 143 LUT。

写回等价检查覆盖 970,016 组：INT4 穷举结果 nibble、保存的低 nibble、高低半字节选择和八个 byte lane，INT8 穷举 byte 和八个 lane，INT16 穷举全部 halfword 和七个合法 lane，INT32 覆盖独立 source byte 及 500,000 个确定性随机 word。每组均比较 strobe、使能 byte 的写数据和应用 strobe 后的完整 memory beat。fast/serial 的逐拍 trace 分别保持 1,389/1,785 拍，任务、完成、L1 握手/地址/strobe/有效写数据、L1 响应及 PE 请求握手和元数据完全一致；fresh 回归保持 54/98 个 PE 请求，真实 context 保持 553 cycles、32/17 grants、240 个 Vector wait cycles，严格 lint 无告警。A/B Vivado 均完成且告警多重集相同：100 条未使用 descriptor 端口、38 条既有 set/reset 同优先级、1 条单线程并行条件和 2 条 OOC DRC 提示；无 error、critical warning 或 `Timing 38-242`。源码、报告和回归哈希见 `docs/performance/npu_vector_write_lane_replication_area_20260906.json`。

### 2026-09-06：完成软件、Driver 与 CModel 的 packed INT4 ABI

本提交完成 Vector packed INT4 RTL 基线对应的软件合同，属于功能一致性修改，**不计为面积正向优化**。dtype 编码 0 统一解释为 signed INT4；每行偶数元素放低半字节、奇数元素放高半字节，奇数长度的末 byte 高半字节清零。shape 为 `[...,L]` 的容量按 `product(shape[:-1])*ceil(L/2)` 计算，因此 `[2,5]` 固定占 6 B。Vector inline descriptor 的连续 INT4 element stride 为 1 B、row stride 为 `ceil(L/2)` B；公开指令没有 `start_nibble`，编译器拒绝从奇数 feature 下标开始的分块。详细合同见 [Packed INT4 存储 ABI](INT4存储ABI.md)。

Compiler 已能生成 INT4 常量、模型 artifact、运行时输入/输出和 Vector 任务；无量化参数的 INT4 MUL 按宽化语义写 INT32。DMA 没有半字节转换路径，编译器统一使用 INT8 原始 byte 视图并以物理存储字节数传输。Driver 增加按行 pack/unpack API，CModel 增加半字节寻址、符号扩展、读改写以及奇数尾部清零。Complex 继续拒绝 INT4；在生产 Matrix packed 数据路径与面板合同合入前，assembler、inline decode 和 CModel 继续拒绝 Matrix INT4，防止软件提前生成不可执行命令。

验证结果：compiler 全量 235 项通过、39 项因环境条件跳过；compiler 生成的 INT4/INT8/INT16 widening MUL 指令经 inline decode 后在真实 CModel 执行通过；CModel 43 项全部通过；Driver 全部回归及 packed `[-8,-1,0,3,7] -> f8 30 07` 边界通过；真实 Vector Engine 回归通过，报告 `pe_requests=54`；Inline Scheduler 独立重编译通过全部 128-bit 指令展开检查，包括 INT4 Vector 合法组合和 DMA/Matrix INT4 拒绝边界。该提交没有综合面积数据，不改变 LUT 统计。

### 2026-09-06：Matrix packed INT4 生产功能恢复基线

本轮把 `DIRECT_GEMM` 的 INT4 从历史的一元素一字节占位语义恢复为每字节两个 signed INT4，并在同一套 16×16 物理 PE 中实现 INT4/INT8/INT16 的 16/4/1 MAC/PE/cycle。INT4 的低、高半字节分别保存偶数、奇数 K 元素；每个 PE 每拍并行使用 16 个 4×4 基础乘法器，四组 signed16 局部 lane 在全部 K 组完成后归一化，再独立加入 signed48 的旧 INT32 C seed。INT4 A、B 面板各为 16×64 bit，L1BUF 面板响应因此扩为 32 个 64-bit word；INT8 和 INT16 仍只使用前 24 和 20 个 word。Direct INT4 的硬件 K 上限为 511，超出时返回 `BAD_DESC`，软件用 `accumulate_c` 分段续算。普通 Scalar Matrix 的 INT4 仍拒绝；Scalar INT8/INT16 控制器只通过 `array_uop` 复用上述唯一 Matrix PE 阵列，没有恢复独立乘法器。

功能回归覆盖 4×4/8×8 基乘法穷举、单 PE 400,000 周期逐拍比较、4×4 与 16×16 阵列、Direct 的 K=1/15/16/17/511 尾组和 K=512 拒绝、旧 C 累加、强制背压、flush、INT8/INT16 回归、Matrix Engine 的 Direct-only INT4 解码以及完整 Matrix stream。stream 共完成 12/12 项任务、800,228 个观察周期和 133,120 次 L1 请求，全部地址边界断言通过；普通 Scalar INT4 和混合 dtype 返回 `DTYPE_UNSUPPORTED`。L1BUF memory smoke、LSC capability CSR 精确值和全 RTL Verilator lint 也通过。

该生产功能候选在 `4014b57` 基底上使用 `xc7a200tfbg484-3`、10 ns 时钟、0.2 ns uncertainty、1 ns I/O delay、`AreaOptimized_high` 加 `ExploreArea` 和 `general.maxThreads=1` 完成完整 `npu_matrix_engine` OOC。结果为 277,521 Slice LUT、51,600 FF、40,616 CARRY4、4 RAMB36、9 DSP；WNS -1.552 ns、TNS -17,063.947 ns、14,656 个 setup 失败端点，WHS +0.065 ns、THS 0。层次归属为 Direct Engine 272,023 LUT，其中 PE array 253,896 LUT、Direct controller 18,120 LUT；Scalar Engine 5,498 LUT。最差路径从阵列行级 `row_dtype_q` 出发，经过动态符号 4×4 乘法、组内归约和多位宽 contribution 重组，到 PE 的 `contribution_q`，共 25 级逻辑、11.245 ns 数据路径。综合和 `opt_design` 为 0 error、0 critical warning，Vivado 打印 334 条综合 warning；DRC 有 2 项 `UTLZ-1` Error，分别为 LUT 和 CARRY4 超出器件容量，另有 104 项 OOC、DSP/BRAM 异步控制相关 Warning。运行耗时 775 s，证据位于 `.work/matrix_packed_int4_recovery_20260906/run_candidate_4014b57/`。

这组结果只证明 packed INT4 的端到端功能和完整阵列资源数量级，**不计为面积正向优化，也没有通过 100 MHz 时序验收**。PE array 占 Matrix LUT 的 91.5%，外围控制压缩无法把 277,521 LUT 降到约 25,000 LUT。下一轮必须在至少 4×4 真实生产阵列上筛选能同时减少基础乘法、动态符号选择和多位宽重组的结构；任何候选只有在完整阵列 LUT 净降且 WNS 为正后才允许替换生产 RTL。

#### 固定 unsigned 4×4 递归 fusion 探针（淘汰）

本探针保留每 PE 恰好 16 个固定 unsigned 4×4 leaf，即三种 dtype 均只有 256 个 1-bit partial product，不复制 INT4、INT8、INT16 三套乘法通路。INT4 把 16 个 leaf 作为独立 K lane；INT8 以四个 2×2 leaf macro 重组四个 byte product；INT16 再把四个 macro 做第二级递归重组。每个 macro 用两级 3:2 CSA 保留两条冗余行，四组 macro 的同权重行再压到两行，最终只使用一次 CPA。符号修正统一使用 `D_w=sum(Ua*Ub)-2^w*sum(sa*Ub+sb*Ua)+2^(2w)*sum(sa*sb)`，并把负修正的反码与常数进位作为独立 CSA 行加入同一压缩网络。

功能门禁通过：组合 dot 共检查 1,266,512 组，包括 1,000,000 组确定性随机、每个 INT4 leaf 的全部有符号输入对、每个 INT8 macro 的全部 65,536 输入对、INT16 正负极值，以及 INT4 tail=1..16 时未用高半字节清零；生产 PE reference 与候选 4×4 阵列完成 1,000,000 周期逐拍等价，覆盖 32,259 次 clear、32,259/32,257 次两个 result pair 的旧 C seed 装载、3,514 次 shift、821,460 个 valid、78,236 个 bubble、687,427 个连续 valid、40,657 个 idle hold 和 15 次 reset，三种 dtype 各 10,753 个合法任务。

严格 OOC 两侧使用同一七文件 SHA256 manifest 和同一约束：`xc7a200tfbg484-3`、10 ns、0.2 ns uncertainty、1 ns I/O delay、`AreaOptimized_high`、`ExploreArea`、`HD.CLK_SRC=BUFGCTRL_X0Y0` 和 rebuilt flatten。生产 reference 为 16,679 LUT、2,789 FF、2,496 CARRY4、0 DSP，WNS -1.184 ns、TNS -579.363 ns、WHS +0.129 ns；递归候选为 18,740 LUT、1,986 FF、1,584 CARRY4、0 DSP，WNS -1.355 ns、TNS -258.791 ns、WHS +0.152 ns。候选减少 803 FF 和 912 CARRY4，但增加 2,061 LUT（+12.36%），WNS 再退化 0.171 ns，因此面积和 setup 两项门禁都失败，不进入生产 RTL或 16×16 扩展。

层次报告说明失败并非 leaf 数量增加：16 个 reference PE 合计 16,035 LUT，候选 PE 合计 12,826 LUT，PE 内局部减少 3,209 LUT；候选 recursive dot 为 9,479 LUT，其中 256 个固定 unsigned leaf 合计 8,280 LUT，dot 自身的两级 fusion、CSA 与符号修正约 1,199 LUT。但 Vivado 跨层优化后，PE 以上归属从约 644 增至 5,914 LUT，dtype/operand 选择和符号修正的共享/提升逻辑抵消了 PE 内收益。候选最差路径从 `row_dtype_q[0][1]` 到 `contribution_q[28]`，经过 dtype 选择、符号修正和末级进位，共 24 级（9 CARRY4、15 LUT），数据延迟 11.048 ns，其中布线 6.237 ns。两侧均无 error/critical warning，DRC 都只有同一项 OOC connectivity 提示。结构化数据和报告 SHA256 见 `docs/performance/npu_matrix_recursive_fusion_probe_20260906.json`。

独立 12×20 非重叠乘法探针还穷举证明 `X=a0+(a1<<8)`、`Y=b0+(b1<<16)` 的乘积可在 bit 0/8/16/24 精确抽取四个 unsigned 4×4 product。空间映射应跨同一 K lane 的 2 行×2 列 PE；16×16 阵列每个 packed lane 需要 64 个乘法块。全部 16 lane 需要 1,024 块，超过器件 740 块；后续只评估 10 packed+6 LUT lane（640 块）或 11 packed+5 LUT lane（704 块）的混合方案，并以完整阵列布局布线结果决定，不把数学恒等式直接记作面积收益。

## 方案与证据口径更新

### 2026-09-06：Scheduler 命令匹配与 Event 查询转发缩短

Scheduler 原先在 16 个任务槽上用源码顺序优先链完成 task query、AXI control query 和 ACK 的 command ID 选择，并让 Event 查询的 response-cycle forwarding 经过公共写地址、19-bit 写数据和整项返回 mux。候选利用存活 command ID 唯一性，把三组选择器改为 one-hot 匹配后的平衡 OR 编码；Event read4 关闭通用 response forwarding，在查询响应拍按 rearm、publish、command reservation 的既有优先级直接生成 found、state 和 producer 字段。查询延迟仍为一拍，II 仍为 1；仿真中保留原始通用转发规则作为逐字段断言，并新增“命令 reservation 与 Event query 同拍接收”的定向测试。

严格生产绑定 OOC 新增可复现 wrapper 和 Tcl。wrapper 对齐 `npu_single_core_top` 当前连接：Event direct query、task direct query 和 task ACK 均绑零，同时保留命令提交与 command-id lookup、AXI WAIT/QUERY/FENCE、四类引擎 dispatch/done、completion 和状态端口。两侧使用同一 `xc7a200tfbg484-3`、10 ns 时钟、0.2 ns uncertainty、1 ns I/O delay、`BUFGCTRL_X0Y0`、default synth、`flatten_hierarchy=rebuilt`、`opt_design` 和 `general.maxThreads=2`。HEAD 基线为 8,520 LUT、4,480 FF、4 RAMB18、2 RAMB36、4 DSP、WNS +0.137 ns；候选为 8,230 LUT、4,481 FF、相同 RAM/DSP、WNS +0.136 ns。LUT 减少 290（-3.40%），TNS/THS 和 setup/hold 失败端点均为 0，100 MHz 继续通过。

`make -C rtl -j4 control-test` 和 lint 均通过。候选综合比基线多一条同类别 `Synth 8-6014`，内容是关闭 read4 通用 forwarding 后对应地址寄存器被移除；优化网表中没有保留该寄存器，也没有新增告警类别、error、critical warning 或 DRC rule。完整调试接口边界仍需如实保留为负向诊断：候选为 8,106 LUT、WNS -2.178 ns，不能作为时序闭合结果。生产 Scheduler 仍有 8,230 LUT，距离 3,000 LUT 目标较远；统一 compute 迁移时移除独立 Vector dispatch/result bank 是下一项架构压缩入口。证据位于 `.work/candidate_d_actual/ooc_exact_baseline/`、`.work/candidate_d_actual/ooc_exact_candidate/`，结构化记录见 `docs/performance/npu_scheduler_balanced_lookup_area_20260906.json`。

2026-09-05 更新 [资源面积分析与压缩](资源面积分析与压缩.md) 及对应 JSON：最新模块预算为 Matrix/Vector 25,000、L1 外围 4,000、Complex 5,000、Scheduler 3,000、DMA 3,000、AXI/互连 1,500、Command/系统控制 1,000 LUT，合计 42,500 LUT；另列 2,000 LUT 整合余量，计划总量 44,500 LUT。Matrix/Vector 取消强制无 DSP 属性，允许综合器自动映射；预算和历史全核、当前候选的局部实测分别标识，这次目标更新不代表新增面积收益。后续 SoC 集成与部署测试仍以全核面积和时序先通过为前置条件。

同日补入真实 16×16 PE 共享前基线 `.work/complex_area_p1_ooc/run_true_baseline/`：Matrix/Vector 142,035 LUT、38,734 FF、4 RAMB36、9 DSP；其中 PE 阵列层次 120,938 LUT、0 DSP，旧独立 Matrix MAC 242 LUT。OOC WNS -1.363 ns、TNS -63.166 ns、127 setup 违例端点，且存在器件 LUT 超限 DRC `UTLZ-1`。共享候选 `.work/complex_area_p1_ooc/run_candidate/` 为 141,586 LUT、38,465 FF、4 RAMB36、9 DSP，WNS -1.363 ns、TNS -56.750 ns；PE 阵列仍占 120,944 LUT，因此这次 449 LUT 净减只证明计算后端统一本身为正向修改，不能解决新的 45,000 LUT 全核目标。两次运行均无全核 I/O delay，不是全核验收。仅恢复旧 context 导致 MAC 无负载裁剪的早期试跑已作废。

### 2026-09-06：统一 Matrix/逐元素流式前端 P0 风险探针

根据废除独立Vector Engine、让乘法类操作复用Matrix PE的方向，新增未接管生产调度的可仿真P0。前端以`TOKEN_W=MATRIX_ROWS×64`和`SIMD_LANES=2×MATRIX_ROWS`缩放；本地二元操作通过独立完整token收集SRC0/SRC1，SELECT再收集bit-packed PRED，MUL/FMA/DOT只把带`source_id/phase`的token转给Matrix adapter。B panel的逻辑宽度仍是16×64 bit，M小于16时由adapter分phase收集，未增加PE-local宽操作数端口。输入与输出各使用一个单项弹性缓冲；宽payload不复位，只由valid/state控制可见性，Vivado `Synth 8-7137` 已消除。

M=2/4/8的完整前端严格OOC分别为2,669/5,439/10,227 LUT，965/1,797/3,473 FF，234/458/906 CARRY4，均为0 DSP。M=2的WNS/WHS为+0.633/+0.055 ns；M=4为−0.144/+0.055 ns并有11个setup失败端点；M=8为+0.274/+0.055 ns。独立ALU OOC分别为2,081/4,199/8,087 LUT和224/448/896 CARRY4，组合单拍WNS为−0.618/−0.811/−1.392 ns，说明当前语义冻结版将窄值统一扩成32 bit的写法面积近似随lane线性增长，且需要明确流水边界或分段ALU重写。完整前端的层次归属受rebuilt跨层吸收影响，因此只使用顶层总量，ALU单体数字不能与前端总量相加。

M=2/4/8/16四组仿真均通过完整token INT4/INT8/INT16/INT32 ADD、packed INT4奇数尾和跨byte、三拍写反压稳定、Matrix source/phase透传。完整token的元素数为`16M/8M/4M/2M`，算术拍固定为8/4/2/1；第二源接受到结果有效为10/6/4/3拍。旧独立Vector与本地乘法器参考合计为3,743 LUT、5 DSP；P0尚不含Matrix PE、adapter、router、L1地址生成和生产scheduler，因此本节**不计为整合净面积节省，也不作为生产替代验收**。结构化源码、报告哈希和周期证据见`docs/performance/npu_unified_stream_frontend_probe_20260906.json`，详细合同见[统一矩阵与逐元素流式前端设计](统一矩阵与逐元素流式前端设计.md)。下一版围绕可重构16个物理PE的4×4/2×8/1×16模式，只保留轻量ALU/router/packer，乘法继续复用Matrix PE。

### 2026-09-06：完整吞吐 PE 乘积级流水前移

可重构阵列的硬约束修正为 16 个物理 PE，拓扑只在 `4×4`、`2×8`、`1×16` 之间改变；每个 PE 始终保留 INT4/INT8/INT16 为 16/4/1 MAC/周期。因此 100 MHz、每 MAC 计乘加两次操作时，最低峰值为 51.2/12.8/3.2 GOPS。此前把单 PE 降成 4/2/1 MAC/周期的实验实现已由 `f503829` 撤销，不作为候选或面积收益。FPGA 的 DSP 自动映射只用于观察，最终结构仍按 ASIC 的共享 4×4 leaf、部分积重组和分段累加评估。

本轮首先修复旧 4×4 探针口径：4 行、4 列的 64-bit 操作数端口必须各为 256 bit，全部 16 个 48-bit accumulator 必须保持可观察，source list 必须包含 `npu_matrix_segmented_adder64.sv`。完整口径基线为 17,049 Slice LUT、2,738 FF、2,496 CARRY4、0 DSP，WNS -0.332 ns、TNS -151.481 ns、592 个 setup 失败端点。旧的 128-bit 端口或缺少分段累加器的结果会把输入和累加逻辑常量化，后续不再引用为 16 PE 面积基线。

正向候选不改变 16 个 4×4 基乘法器、精度重组、64-bit 分段累加器和外部一级流水延迟，只把原来位于完整 64-bit contribution 之后的寄存边界前移到 16 个 8-bit leaf product 之后。这样第一拍完成 digit/sign 选择和基础乘法，第二拍完成四项归约、多位宽重组及分段累加；连续 `step_valid` 仍可每拍接受，`pipeline_pending` 仍只表示一个待提交 step。严格同口径结果为 16,107 Slice LUT、3,794 FF、2,496 CARRY4、0 DSP，WNS +1.555 ns、TNS 0、setup 失败端点 0、WHS +0.115 ns。相对基线减少 942 LUT（-5.52%），增加 1,056 FF，WNS 改善 1.887 ns，同时从负时序转为通过 100 MHz。DSP 数始终为 0，收益来自流水切分后 LUT 网络的重新映射，不依赖 FPGA 专用乘法资源。

功能门禁包括单 PE 400,000 周期随机逐拍比较、4×4 阵列三种 dtype、mask 和利用率计数，以及 Direct INT4 K=1/15/16/17/511、K 上限拒绝、INT8 K=1024、旧 C 累加和 INT16。全部通过。Icarus 对 `always_comb` 内固定数组切片打印的 `sorry: constant selects in always_* processes...` 已通过改用等价 `always @*` 清除，修改后的 Direct 编译输出为 0 条该提示；测试平台自身在 `always_ff` 内调用 `$fatal` 的两条 warning 与生产 RTL 无关。结构化证据见 `docs/performance/npu_matrix_product_cut_pipeline_area_20260906.json`，综合目录为 `.work/matrix_reconfig16_fullrate_20260906/`。

供数审计同时确认当前 L1 panel 并未并行读 A/B：16 个 1R1W bank 的唯一读口先读 16 个 A word，下一相位再读 16/8/4 个 B word，连续 panel 的启动间隔为两拍。控制器预取只能隐藏固定读延迟，不能把真实 L1 的持续启动间隔降到一拍；Direct Engine 单测使用可每拍接受请求的理想 panel model，因此其中 94.4% 的长 K 时间利用率不能代表 L1 集成上限。新 16 PE 拓扑必须使用编译器 bank 分配和单拍 panel：`4×4` 每拍 4A+4B、`2×8` 每拍 2A+8B，A/B 放到互不冲突的 bank；`1×16` 先把 1 个 A word 驻留在入口寄存器，随后每拍流入 16B。只有完成这一改造，持续阵列发射才能达到每拍一次并兑现上述峰值。

#### 固定切片仿真告警清理

Icarus 对 `always_comb` 中的固定或可变 part-select 会打印 `sorry: constant selects in always_* processes are not fully supported`，并把敏感列表保守扩大到完整向量。相关 Matrix 累加、地址、控制、输出、数据通路及仍参与旧回归的 Shared MAC 组合过程已改成语义等价的 `always @*`。这不改变组合逻辑、状态、接口或流水拍数。

清理后的 Matrix accumulator、address、8×8 multi-dtype outer、Direct array 和新 16-PE 可变阵列回归全部通过，三个 Icarus 编译日志中上述 `sorry` 提示均为 0。曾同时实验把 16 个 8-bit leaf product payload 拆到无复位进程，以消除 Vivado `Synth 8-7137`；严格 16-PE OOC 的 LUT 从 16,107 增至 16,281（+174），WNS 仍为 +1.555 ns，因此按面积门禁淘汰，没有进入生产 RTL。固定切片兼容性修复保留原有寄存器组织和 16,107 LUT 基线；其余 Vivado 提示后续按不增加面积的原则逐类处理。

### 2026-09-06：可变阵列 A/B 独立双缓冲

在新的 16 PE 可变阵列计算边界加入两个独立的标准 `npu_sync_fifo`：A 队列每项为 4×64 bit root，B 队列每项为 16×64 bit root，深度都为 2。两项分别作为 active/inactive panel；满队列允许同拍消费当前 head 并接收下一项。A 和 B 使用独立 ready/valid，阵列只在两个寄存 head 都有效时接受 step，`step_ready` 不经过 L1 ready/valid 组合路径；`a_advance` 可让 1×16/GEMV 场景保留 A head 并只推进 B。`operand_clear` 同拍关闭 step，避免清空队列时消费旧 head。

同 bank 定向测试让上游严格按 `A0→B0→A1→B1` 每拍只送一侧，预填完成后撤掉全部 L1 输入，阵列连续两拍完成两组计算。4×4、2×8、1×16 与 INT4/INT8/INT16 的 9 种组合各执行 12 个连续 step；满队列同拍 pop/push、PE mask 和 1×16 的 A 驻留/B 连续流入均通过。通用 FIFO 的 1/2/3/5/16/255/512 深度随机回归通过；目标 Verilator lint 为零告警，Icarus 的 constant-select `sorry` 提示为零。

最终 OOC 为 18,182 Slice LUT、6,506 FF、2,496 CARRY4、0 BRAM/LUTRAM/DSP，WNS +1.555 ns、TNS 0、WHS +0.086 ns。相对同一拓扑未缓冲的 17,660 LUT/5,222 FF/WNS +1.555 ns，双缓冲增加 522 LUT（2.96%）和 1,284 FF，最差 setup 余量不变；距离 25,000 LUT 计算域预算尚有 6,818 LUT，但该余量还要容纳生产控制、Vector 轻量 ALU、L1 compact panel 和结果写回。本项新增性能隔离能力并增加面积，**不计为面积正向优化**。21 条综合 warning 为 16 条既有 PE product 寄存器 `Synth 8-7137`、4 条固定符号端口裁剪 `Synth 8-7129` 和 1 条并行综合条件提示，无 error/critical warning；OOC DRC 仅有 wrapper 配置电压提示。冻结报告、源码与哈希见 `docs/performance/npu_reconfigurable_array_double_buffer_20260906.json`。

深度 2 只保证已预取窗口不观察 L1 握手，不能修复长期平均带宽不足。如果共 bank 布局持续每两拍才提供一组 A/B，而阵列每拍消耗一组，任何有限缓冲最终都会耗尽；持续峰值仍要求编译器优先错 bank、跨 step 复用 A/B，或让 L1 前端平均每拍提供一组完整逻辑操作数。当前新阵列尚未接管生产 Matrix controller、L1 panel 和 Vector 乘法调度；旧 16×16 Direct 仍是生产路径，因此本提交是可综合的计算边界和集成门槛，不能宣称全核已经切换或达到持续 II=1。

### 2026-09-06：统一计算域接管与退役 RTL 清理

生产 Matrix Direct 已改为在 16 个全吞吐物理 PE 上依次执行一个逻辑 16×16 输出块的 16 个 4×4 context；Matrix Scalar 的非规则任务和 Vector MUL/FMA/DOT 也进入同一个 `npu_reconfigurable_matrix_vector_array`，不再例化第二套乘法阵列。Vector 快速乘法可经 Matrix/Vector 两个逻辑 L1 端口同时读取两个 64-bit 源操作数；底层 16-bank L1 在地址落入不同 bank 时并行接受，落入同一 bank 时串行返回，计算边界的 A/B 深度 2 队列隔离已经预取的数据与 L1 握手抖动。该结构保持 16/4/1 INT4/INT8/INT16 MAC/PE/cycle，未改变 51.2/12.8/3.2 GOPS 的 100 MHz 峰值定义。

随生产层次收口，删除 57 个不可达的 RTL、旧测试和综合探针，并把 2 个旧 Vector 乘法文件改名、移入 `engines/tb` 作为行为参考模型；合计从生产树清除 19,207 行旧实现。清理对象包括旧 multi-dtype Outer 链、旧 Matrix dual-context/PE/L1 router、独立 `shared_mac` 层次、单端口 Matrix/Vector L1 arbiter、未接管生产的 stream P0 和 `rtl/unused`。`npu_matrix_engine` 同时移除已经没有消费者的大宽度外接 PE 接口，只保留 `matrix_pe_issue_o` 性能事件。RTL、SoC、VCS 和综合文件列表均只引用当前生产层次，目录说明同步更新。

本项是功能整合和代码清理，**不计为面积正向优化**，也没有用删除源码行数代替综合网表面积。Verilator 全核 lint 零告警；Matrix、Matrix/Vector 联调、L1 双端口、系统、模块引擎与 Matrix stream 回归通过。Direct 回归覆盖 INT4 K=1/15/16/17/511、INT8 K=5/1024、INT16 K=3/5，长 K=511/1024 的端到端 PE 时间利用率分别为 97.1%/99.6%，有效计算窗口和空间利用率均为 100%。同 bank 的长期平均供数仍受单 bank 单读口限制，不能把双缓冲描述成无限持续的 100% 利用率。

编译器尚未完成对应的调度收口：Direct packer 仍固定按 16×16 tile 生成任务，只支持 INT8/INT16；普通 GEMM 的规划元数据仍写成 `scalar_shared_mac` 和单 PE，Direct 任务元数据仍残留 256 PE/1,024 base multiplier。下一步需要把这些字段替换为 16 个物理 PE、4×4/2×8/1×16 拓扑和 packed INT4 K-group，并根据 M/N 形状选择拓扑、对 A/B 做 bank coloring、跨相邻 N tile 保留 A 或跨 M tile 保留 B。只有编译器输出与系统仿真计数同时证明稳态每拍发射，才能宣称新阵列调度达到 95% 利用率。

### 2026-09-06：形状自适应 Direct 外积调度与 INT4 软件闭环

生产 Direct 控制器不再把所有尾块强制执行为 16 个 4×4 context。每条命令携带该 tile 的真实 M/N：M=1 选择 1×16，一个 context 同时计算 16 个输出列；M=2 选择 2×8，N=16 时以两个 context 覆盖 2×16；M≥3 选择 4×4，只遍历 `ceil(M/4)×ceil(N/4)` 个 context。A/B panel 在这些 context 之间保持不动，到最后一个 context 才同时推进，因此每个 K group 只从 L1 接收一次，随后在物理 PE 上完成整个逻辑 M×N tile。尾部 PE mask、`accumulate_c` 的 C seed 到 accumulator context 映射、最终结果回填和完成进度均按真实 M/N 更新。

Direct 编译器同步支持 packed INT4：每个 K group 为 16 个半字节，A/B group 均为 128 B；奇数尾部高半字节填零。单条 INT4 命令仍遵守局部 16-bit lane 的 K≤511 安全界限，较长 K 按 496 的 16-lane 对齐块切分，最后一块可到 511，并用 `accumulate_c` 续算。任务顺序改为 `K block → N tile → M tile`，让同一 packed B tile 的全部 M tile 连续执行；B 常量镜像只装入 L1 一次，避免随 M tile 重复走外部 MIF。当前阵列仍会在不同 M tile 的命令之间重新读取 L1 内的 B panel，尚未实现跨命令的片上 B cache，不能把任务相邻误报为 L1 读流量已经消失。

功能结果中，INT4 M=1、N=16、K=511 从固定 4×4 调度的 512 个发射周期降到 32 个，减少 16 倍；32 个发射周期全部接受，且每拍 16 个 PE 全部有效。INT8 M=2、N=16、K=33 以 18 个发射周期完成，对应 9 个 K group×2 个 2×8 context，计算窗口同样没有气泡。M=1/M=2 的非零 C seed 续算、既有 M=N=16 的三种 dtype、INT4 K 尾部/K 上限、INT8 K=1024 和系统回归均通过；Verilator 全核 lint 为零告警。host `npu_direct_panel` 已能把每行两个 INT4 打包值转换为 Direct A/B 布局，编译器测试覆盖 K=600 被切成 496+104、每个 N tile 内连续遍历三个 M tile，以及最后一行使用 1×16。

这项修改提高小 M 的有效吞吐并补齐 INT4 软件链路，未运行新的 Vivado 面积配对，**不计为面积正向优化**。理想 panel 模型下，M=1、K=511 的计算窗口为 32 拍且 100% 连续，但完整命令仍需 47 拍，固定启动和 8 个 C pair 回写使端到端 PE 时间占比为 68.0%。真实 L1 的 INT4 panel 仍分 A/B 两相读取，M=1 每个 group 只消费一个 context，长期供数会成为下一瓶颈。下一步应给 1×16 路径增加紧凑 A 预取并让 B phase 单拍流入，或实现等价的片上 A cache；随后用真实 L1 而非理想 panel testbench 验证稳态发射率。跨 M tile 的 B cache 只在权重块能以规范 RAM 保存且节省量大于 C seed/控制开销时采用。

### 2026-09-06：M=1 INT4 紧凑 A 预取与 B 单相供数

1×16 INT4 路径现在先通过 Matrix 的普通 L1 客户端把每个 K-group 的一个 64-bit A root 预取到标准 `npu_sync_sdp_ram`。单条命令最多 32 个 group，因此缓存为 32×64 bit；缓存只保存实际使用的 A 行，不复制 16 行完整 panel。预取完成后，Direct panel 请求携带 `B-only` 属性，L1BUF 直接从 B 起始地址执行一次 bank 读取并把 16 个 word 返回到响应的 B 半区，A 半区明确清零。一般 4×4/2×8/1×16 非 INT4 路径仍保持原两相 A/B panel 语义。

A cache 是同步读 RAM。每个已接受的 B-only 请求同时发起对应 group 的 A cache 读，下一拍把 A 独立压入阵列 A FIFO；B 在 L1 响应到达时压入 B FIFO。控制器把未消费的 cache 请求限制在两项，并允许在消费当前 group 的同一拍补入下一项，从而既不溢出两个深度为 2 的 FIFO，也不人为引入隔拍气泡。A、B 依据相同的请求顺序在两个 FIFO 头部重新配对；仿真断言检查同步 RAM 返回时 A FIFO 必须有接收空间。L1 读故障地址按实际响应 group 计算，避免流水请求下报告下一地址。

Direct 回归新增了 A 普通读次数和 B-only panel 次数门禁。M=1、N=16、K=511 恰好执行 32 次 64-bit A 预取、32 次单相 16×64-bit B panel 读取和 32 个计算 step；计算窗口 32/32 拍全部接受，每拍 16 个 PE 全部有效，结果逐元素正确。完整命令为 82 拍，增加的是计算前一次性 A 预取和固定结果回写，稳态计算段利用率为 100%。K=17 的 `accumulate_c`、M=2 的 2×8、M=16 的三种 dtype、INT4 K 尾部与上限、INT8 K=1024、Matrix、Matrix/Vector context 和全核系统回归均通过。真实 L1 memory smoke 验证 B-only 只返回 B 半区且不泄漏旧 A 数据；16 个起始 bank 的 INT4/INT8/INT16 panel 旋转与 INT32 C 读写测试也通过。全核 Verilator lint 和 Direct Icarus 编译均无 warning/error，也没有 fixed-select `sorry` 提示。

这项修改完成了同 bank 退化场景下的内部 A/B 并行供数，不改变 16/4/1 MAC/PE/cycle 和 51.2/12.8/3.2 GOPS 峰值，未运行新的 Vivado 面积配对，**不计为面积正向优化**。深度 2 只能吸收有限握手抖动；若 L1 长期不能平均每拍提供一个 B group，有限 FIFO 仍会耗尽。当前真实 L1 的 B-only phase 具有 panel 优先级并可每拍启动，满足 M=1 稳态需求。跨命令 B 权重块继续由编译器按 `K block → N tile → M tile` 排序并在 L1 驻留，避免重复外部 DMA；消除跨 M tile 的 L1 内部 B 重读还需要新增编译器可见的 cache reuse/失效合同，不能只按相同地址推断数据未被 DMA 覆盖。

### 2026-09-06：L1 panel 零复制响应流水与真实 L1 连续发射

L1BUF 的同步 BRAM 读出级现在直接作为 panel 响应寄存器，删除原先重复保存完整 2,048-bit panel 的 `panel_rsp_data_q` 及其 valid/status 状态。最终响应被下游接受的同一拍可以装入下一次 BRAM 捕获结果；A/B 双相请求仍把第一相 A 暂存在 `panel_gather_q`，M=1 INT4 的 B-only 请求则保持每拍一个 group。若最终读响应遭遇反压，普通读暂缓，避免覆盖承载 panel 响应的 BRAM 输出；普通写仍可执行。Direct 控制器的 M=1 A-cache 窗口相应从两项扩为三项：两项位于阵列 A/B FIFO，一项位于同步 L1/A-cache 返回流水，满 FIFO 在消费 head 的同拍接收 replacement，不改变 FIFO 深度。

在 `xc7a200tfbg484-3`、100 MHz、OOC、`flatten_hierarchy=rebuilt` 和 `general.maxThreads=2` 的严格 L1BUF 配对综合中，基线为 17,636 Slice LUT、5,975 FF、256 RAMB36、WNS -0.164 ns、TNS -3.422 ns；候选为 17,524 Slice LUT、3,916 FF、256 RAMB36、WNS +0.070 ns、TNS 0。候选减少 112 LUT（0.64%）和 2,059 FF（34.46%），WNS 改善 0.234 ns，并使综合后 100 MHz 估算时序由负转正。两侧均精确映射为 256 RAMB36、0 RAMB18、0 LUTRAM、0 名为 memory 的 FF；本结果是 OOC 综合后估算，不代替全核布局布线验收。

新增真实 `npu_l1buf + npu_matrix_direct_array_engine` 联调门禁。M=1、N=16、K=511 的 packed INT4 命令执行 32 次 A 预取、32 次 B-only panel 请求/响应和 32 次阵列发射；首尾发射窗口恰为 32 拍，稳态时间利用率 100%，每拍 16 个 PE 全部有效，16 个输出逐项正确。完整命令耗时 117 拍，其中包含命令前的 A 预取和命令后的 C 回写，所以全命令 PE 时间占比为 27.3%；该数字不能代替稳态吞吐。panel 反压下 BRAM 输出保持、普通读恢复、全部 Direct dtype/K 边界、Matrix stream、全核 system 和目标 lint 回归均通过。结构化证据见 `docs/performance/npu_l1buf_panel_pipeline_area_20260906.json`，综合网表位于 `.work/l1_panel_pipeline_20260906/`。

### 2026-09-06：Scheduler Vector 命令重解码实验（淘汰）

为压缩 Vector 发射队列，候选把阻塞期间保存的 1,128-bit 展开描述符替换为原始 128-bit 命令，并在发射端组合恢复 2,048-bit 描述符。逐位等价测试先发现草稿把 packed INT4 行跨度误写成每元素一字节；修正为 `ceil(elements/2)` 后，opcode 16–25、四种 dtype 共 40,960 组随机命令均与共享 inline decoder 的描述符一致，顶层 Verilator lint 通过。面积门禁失败后停止其余长回归，没有把未完成回归表述为通过。

同一 `3faa4e0` 源码基底、生产端口绑定 wrapper、`xc7a200tfbg484-3`、10 ns 时钟、0.2 ns uncertainty、1 ns I/O delay、rebuilt flatten、`opt_design` 和 `general.maxThreads=2` 下，基线为 8,189 Slice LUT、4,489 FF、2 RAMB36、4 RAMB18、4 DSP、WNS +0.136 ns；候选为 8,405 Slice LUT、4,121 FF、相同 RAM/DSP、WNS +0.141 ns。候选虽减少 368 FF（8.20%）并保持正时序，却增加 216 LUT（2.64%）；组合重解码逻辑超过宽寄存器被综合优化后的成本，因此按 LUT 门禁淘汰，不进入生产 RTL。结构化数据与报告哈希见 `docs/performance/npu_scheduler_vector_command_redecode_area_20260906.json`。

### 2026-09-06：静态 RoPE 指令与 Complex 弹性流水

公开 opcode 29 已启用为 `COMPLEX_ROPE`，LSC 的 `ISA_FEATURE.VROPE_I` 固定置 1。指令采用 Qwen split-half 语义：输入和输出为 INT16，每行长度为 2～256 的偶数；第二输入每行依次保存 `H/2` 个 cos 和 `H/2` 个 sin，系数为 signed Q1.15。角度、sin/cos 和量化系数由模型编译器预先生成，Runtime 只提交静态命令。CModel、外部描述符解码、inline 解码、assembler 和 driver 使用同一 dtype、地址、舍入、饱和及保留位合同。

RoPE 不再用控制器连续四拍复用 32×32 乘法器。新增两级 ready/valid 数据流水：乘积级每拍并行形成四个 signed 16×16 乘积，结果级完成两路蝶形加减、Q1.15 最近偶数舍入和 INT16 饱和，两个目标地址随数据一起传递。结果级受阻时保持全部输出，乘积级可额外缓存一对；两级满时读取控制器先排空最早结果，再恢复尚未入队的操作数。集成后下一对的 L1 读取可以和上一对的乘法、蝶形及结果保持重叠，计算也能在更早结果等待写响应时推进。独立流水门禁验证连续八拍输入均被接受、填满后每拍输出一对，并验证满流水反压期间结果稳定；Complex 完整回归覆盖数值、地址和其余指令无回归。

本项优先建立功能和吞吐结构，尚未运行 Vivado 面积与 100 MHz 配对综合，**不计为面积正向优化**。四个 INT16 乘法器替代一只跨四拍共享乘法器会增加算术资源，后续必须结合 Complex 整体吞吐目标评估 LUT/DSP 映射和 ASIC 门级面积。ACT、Softmax、Norm 仍使用共享顺序 FP32 微状态机；本次没有把 RoPE 的 II=1 算术接口误报为整个 CME 已达到每拍一个 FP32 元素。

### 2026-09-07：RoPE beat-stream 与 ping-pong 连续取数

对齐的 Qwen RoPE 通路新增两个 4×64-bit ping-pong 输入槽、四深度 L1 请求 tag FIFO和四深度结果块 FIFO。每四个旋转对只发起四个整 beat 读取和两个整 beat 写回；下一块读取、当前块的四拍连续算术和上一块回写可以同时处于不同流水阶段。tag 随已接受请求排队，响应错误地址不会读取正在变化的地址生成寄存器。非 64-bit 对齐、长度不足 8 或长度不是 8 的倍数的合法命令仍由旧逐元素控制器执行，接口语义保持兼容。

独立门禁在两拍 L1 返回延迟下验证两行、每行 16 个元素，观测到最长 12 拍连续 L1 请求和每块 4 拍连续 RoPE 计算，32 个 INT16 输出全部正确；Complex 全指令回归和模块级 L1BUF 联调继续通过。单个 64-bit L1 客户端的物理流量为每四对 4 读加 2 写，因此持续上限是 `2/3 pair/cycle`。本提交消除了逐请求等待与逐元素写回造成的额外气泡，但没有把单端口带宽上限误记为每拍一对。要让对齐 RoPE 跨块保持 II=1，下一步需要第二个 Complex L1 客户端。

本项是功能和吞吐结构更新，尚未执行 Vivado 面积/100 MHz 配对综合，不计入面积最优记录。

### 2026-09-07：通用 FP32 加法弹性流水基础

新增五级 `npu_fp32_add_pipeline`，依次切分特殊值与操作数排序、尾数对齐、加减、规格化和最近偶数舍入/打包。流水接口每拍可接受一组操作数；任一级遇到下游反压时会连同 opaque tag 一起保持，恢复后仍严格按序输出。数值语义逐位对齐现有 `npu_engine_pkg::fp32_add`，包括 NaN、无穷、正负零、非规格化数、sticky bit 和相消为正零。

独立门禁覆盖 20,000 组特殊值与随机 32-bit 输入，并周期性施加输出反压；全部结果与参考函数逐位一致，tag 未乱序，Verilator `-Wall` 为零告警。这是后续 `FP32_ADD`、`FP32_SUM`、Softmax 和 RMSNorm 分片归约的公共算术流水，还没有接入生产 Complex 描述符与 L1 数据流，也未运行 Vivado 面积/100 MHz 综合，因此不计入面积最优记录。

### 2026-09-07：FP32_ADD 满拍 L1 流式前端

新增独立的 raw-FP32 双输入逐元素流式前端，使用四个输入槽保存成对的 64-bit 源 beat、两个并行 FP32 加法流水 lane、八深度有序请求 tag FIFO 和四深度结果 FIFO。读取、计算和写回可同时处于不同阶段；读写都可发起时按方向轮转，避免输出回写长期阻塞新输入。奇数元素尾部由编译器预留的第二个 FP32 lane 承载读取，写回只打开低四字节 strobe，因此有效元素计数和目标内存保持准确。

独立门禁以两行、每行 15 个有效元素验证特殊值、非规格化数、逐位结果、奇数尾和非法描述符。30 个元素对应 32 个源读取与 16 个结果写回，共 48 个必要 L1 请求；无反压内存模型中请求跨度为 52 拍，最长连续 44 拍，达到 92.3% 的请求拍占用率，并接近单个 64-bit 端口执行二读一写的物理上限。Verilator `-Wall` 零告警。该模块尚未接入公开 opcode 和生产 Complex 路由，当前只作为下一提交的吞吐门禁，不计为面积最优记录。

### 2026-09-07：FP32_ADD 公开指令与生产 Complex 接入

公共 cmd128 操作码 38 映射为内部 `0x89`，Complex function 16。内联译码把三个 `LREF16` 解释为 raw-binary32 `src0/src1/dst`，命令头使用 INT32 作为位型容器，行步长固定为 `ceil(length/2)×8` byte，奇数尾由编译器填充。生产 `npu_complex_engine` 在任务接收时完成函数、数值配置、dtype、步长、基址、保留位和危险重叠检查，合法任务直接路由到双 lane beat-stream；旧 Complex 控制器不再参与该指令的数据流。

CModel、Driver 和传统汇编器同步实现相同 ABI。CModel 按 RTL 规则处理 NaN、无穷、正负零和普通 binary32 加法；Driver 提供静态 payload 构造函数；汇编器拒绝非 INT32 位型容器、量化参数、额外输入、非零元数据和分片角色。Complex 单元、全核 lint、CModel 43 组测试、Driver 测试和汇编器 32 组测试均通过；独立吞吐数字继续采用上一节的 48 个必要请求/52 拍请求跨度，即 92.3% L1 请求占用率。本项建立后续 FP32_SUM、Softmax、RMSNorm 和逐元素 Complex 指令的共同流式路由，尚未执行 Vivado 面积与 100 MHz 配对综合，不计为面积正向优化。

### 2026-09-07：跨引擎指令流水与 FP32_SUM 静态分片

编译器依赖分析由整张量粒度细化为 L1 字节区间的 RAW、WAR 和 WAW 关系。普通 Matrix 结果被 Complex 消费时按 32 行形成生产块和消费块，准入顺序交错为 `Matrix0、Complex0、Matrix1、Complex1`；每个 Complex 块只等待覆盖自身输入范围的 Matrix 块，后一 Matrix 块可与前一 Complex 块同时运行。中间结果继续驻留 L1BUF，Event 是写回可见边界，没有增加 DDR 往返或运行时动态调度。Direct Array 的 C 仍为 tile-major panel，当前不会被错误解释为 Complex 的线性输入。

公开 opcode 39 映射为内部 `0x8a` 的 `COMPLEX_FP32_SUM`。硬件每拍读取一个含两个 binary32 的 64-bit beat，先做 lane 内求和，再用八路轮转部分和隐藏五级反馈延迟，扫描完成后复用同一加法流水执行 8→4→2→1 归并。奇数长度的最后一个高 lane 由硬件屏蔽。`REDUCE0_PARTIAL/FINAL` 可让编译器把一行最多 4096 个元素静态拆成多条命令，部分和留在 CME，只在 FINAL 写回；CPU 不读取或合并浮点中间值。256 元素独立门禁观测到 128 个必要读取连续占用 128 拍，并覆盖单条、分片、孤立 FINAL、非零奇数填充、生产 Complex 路由和完整 cmd128 解码。

传统编译器、汇编器、CModel、Driver、RTL 与文档已经使用同一 opcode、位域、分片和 raw binary32 容器语义。95 项编译器测试、43 组 CModel 测试、Driver 回归、Complex 回归、完整 Control 回归以及全核 Verilator lint 通过。本项属于功能和吞吐结构更新，尚未执行 Vivado 面积与 100 MHz 配对综合，不计入面积最优记录。

随后高层编译器开始实际使用已有的 Complex 分片 ABI。带编译期量化参数的无 mask Softmax 在宽度 257～4096 时生成 `REDUCE0(MAX) → REDUCE1(EXP-SUM) → OUTPUT`，RMSNorm 生成 `REDUCE0(SUMSQ) → OUTPUT`；每阶段按最多 256 个元素切片，并按行串联。准入调度把同一 `complex_slice_group` 视为连续事务，防止其他 Matrix 消费者对应的 Complex 指令插入有状态分片之间，同时不阻止 Matrix、DMA 等不同引擎运行。高层 `RoPE` 也已接入 INT16/Q1.15 静态系数路径，超过 32 行时同步偏移输入、系数和输出。编译器与汇编器共 99 项回归通过。本项只更新功能与静态调度，未运行 Vivado 综合，不计入面积结果。

TVM serialized Relax backend 已增加独立的 Matrix→SiLU 流水回归。64×16 的图经 TVM 模型文档转换后生成 `Matrix[0:32]、Complex[0:32]、Matrix[32:64]、Complex[32:64]`；每个 Complex 块只等待对应 Matrix 块，`runtime.json` 同步记录两条 Matrix→Complex 边。Runtime 入口同时支持用外部静态权重镜像覆盖内嵌常量，并严格检查字节数，便于部署包复用同一指令模板。30 项 TVM backend 单元测试和 Direct Array CModel 端到端测试通过。

检查 INT4 全链时确认：工作集 Matrix staging 的 DMA 必须使用 INT8 字节视图，编译器已修正 PACK/SPLIT/COPY 的端点类型和传输计数，避免把半字节元素直接提交给 DMA。该修复没有被误记为 INT4 Matrix→Complex 已完成；普通 GEMM 指令仍只接受 INT8/INT16，而 Direct C 使用 16×16 tile-major、列对交织布局。若直接把该地址作为线性 Complex 输入会产生错误结果。后续需要增加硬件可识别的 Direct tile 流式后处理或等价的布局出口，再让 Qwen W4A4 模板使用这条跨引擎流水。本项是编译器正确性准备，未运行 Vivado 综合，不计入面积结果。

CModel 性能计数新增 `matrix_complex_overlap_cycles`，仅在 Matrix 的 MAC/累加活动与 Complex 任务同拍执行时增加。端到端回归通过 Driver 和完整 CModel 执行 64×16 INT8 Matrix→SiLU 流水，再与两个独立 32 行调用逐元素比较，输出一致。单次流水调用观测到 290 个 Matrix MAC 活跃周期，其中 162 拍与 Complex 重叠。CModel 全部 43 组测试以及编译器相关 99 项测试通过；该结果证明任务实际并发，不代表 Direct INT4 布局问题已经解决，也不是 Vivado 面积或时序结果。

### 2026-09-07：按首次使用分块的常量 DMA 预取

模型编译器删除了启动阶段覆盖整个常量 arena 的单条 `__load_constants`。每个实际被计算任务读取的常量块现在拥有独立 DMA 命令；未被选中指令引用的通用辅助常量不会搬入 L1BUF。输入、权重和 Direct A panel 的运行时搬运按首次计算使用排序，并按唯一 DMA 引擎的物理执行顺序建立显式链。依赖归约后，第一块权重到达即可启动其 Matrix 消费者，下一块权重能够在前一个 Matrix 运行时进入 L1BUF，不再要求全部模型常量先完成搬运。地址、长度和常量布局仍完全由编译期确定，Runtime 只提交 cmd128 和事件关系。

新增 `dma_active_cycles` 与 `dma_compute_overlap_cycles` CModel 计数，并把预取块数、运行时搬运数和潜在 DMA/计算重叠数写入 `runtime.json`。两个独立 64×64 INT8 投影按 `输入搬运、权重0搬运、Matrix0、权重1搬运、Matrix1` 的计算相关顺序准入；结果与 NumPy 参考逐元素一致，实际观测到 6,198 个 DMA 与计算同时活跃周期。69 项模型编译/流水测试、31 项 TVM backend/Direct 端到端测试和 CModel 全部 43 组测试通过。本项属于编译器功能和吞吐调度优化，未执行 Vivado 综合，不计入面积或 100 MHz 时序结果。

随后针对最小 Task Table 窗口修正准入优先级。有状态 Complex 分片和 Matrix→Complex 等跨引擎计算消费者继续优先；已经就绪的下一权重预取则排在仍需等待计算完成的输出 DMA 之前。`task_entries=2` 的相同双投影基线 `4e3e64b` 顺序为 `Matrix0、输出写回0、权重1预取`，CModel 总计 27,544 周期且 DMA/计算重叠为 0；候选顺序为 `Matrix0、权重1预取、Matrix1`，总计 25,978 周期，减少 1,566 周期（5.69%），并形成 1,567 个实际重叠周期。输出逐元素一致，70 项模型编译/流水测试与 31 项可执行的 TVM/Direct 测试通过。本项只改变静态准入顺序，未执行 Vivado 综合，不计入面积或时序结果。

### 2026-09-07：TVM 相连子图合并与 Matrix→Complex 指令组合

TVM Relax 分区从“每个复合算子立即标记为独立 Codegen 函数”改为先识别复合算子，再把数据流相连的 NPU 复合函数合并成一个外部函数。序列化器按 TVM SSA 变量对象解析局部函数参数、调用结果和最终返回值，并为外层同名提示生成唯一张量名；这修复了多个复合函数都使用 `gv/lv` 名称时节点重名、把中间节点误列为主机输出的问题。外部函数现在只导出 Relax 的真实返回张量，中间 Matrix 累加、requantize 和激活结果保持在 L1BUF，静态 AOT 不再在相邻 NPU 算子间插入函数边界和 CPU 同步。

64×16 FP32 `MatMul → Sigmoid` 经静态校准后形成一个含 `Matrix → requantize → Sigmoid` 的 INT8 NPU 分区。实际编译的引擎准入顺序为 `Matrix0、requantize0、Sigmoid0、Matrix1、requantize1、Sigmoid1`，`runtime.json` 记录两条 Matrix→Complex 区间依赖；前一行块进入 Complex 后，后一 Matrix 块可继续推进。普通编译器、CModel 流水和模型编译共 100 项测试通过；TVM 真实分区与 RunCodegen 共 15 项通过，1 项因环境缺少 TFLite Python 包跳过。本项属于编译器功能和调度优化，未执行 Vivado 综合，不计入面积或 100 MHz 时序结果。

### 2026-09-07：Qwen 完整 RMSNorm 卸载到分片 Complex

Qwen `--integer-host-ops` 部署包新增完整 RMSNorm 模板。宽度 1024 和 3072 的命令、L1 地址、归约片段和 epsilon 在导出阶段生成；Runtime 为每行提供量化后的激活、gamma 和量化参数后直接调用同一静态模板。Complex 完成全宽平方和、跨片状态、倒平方根、归一化及 gamma 乘法，Host 不再读取平方和并调用 `sqrt`。旧部署包若没有完整模板仍可走原平方和兼容路径。

1024 宽模板生成 4 条 `REDUCE0` 与 4 条 `OUTPUT` RMSNorm 指令，中间统计状态只保留在 Complex。CModel 的单位输入/gamma 得到逐元素精确单位输出；Qwen 原生 Runtime 的 1024/3072 宽回归相对最大误差分别为 0.000610 和 0.001003，均低于 0.002 门限，残差和 SwiGLU 回归同时通过。当前量化边界仍由 Runtime 计算，后续需要用校准所得固定 scale 替换动态范围扫描，才能满足软件只提交完全静态数值参数的最终目标。本项未运行 Vivado 综合，不计入面积或时序结果。

### 2026-09-07：Qwen 因果 Softmax 静态分片卸载

Qwen 部署包新增 operation kind 6 的因果 Softmax 模板。导出阶段预编译 16、32、64、128、256、512、1024、2048 和 4096 元素九种宽度；Runtime 按当前 score 宽度选择最小可容纳模板，不在运行时构造指令。量化合同固定为输入 Q7.8、输出 Q0.15，未来 token 和桶尾统一写成 INT16 最小值，Complex 依次完成 `REDUCE0(MAX)`、`REDUCE1(EXP-SUM)` 和 `OUTPUT`。输出回到 Host 后只反量化可见范围，mask 区域保持精确零。旧包或超过 4096 元素时保留 Host 兼容路径。

1024 宽模板生成 12 条 Softmax 指令：4 条最大值归约、4 条指数和归约和 4 条输出分片；量化常量和所有命令字段均写入部署包，不包含 Runtime 参数段。原生 C++/CModel 回归以总宽 1031、可见长度 513 验证模板自动选择、跨片状态和因果 mask，归一化输出通过误差门限且 518 个被屏蔽位置全部为精确零；完整 RMSNorm、残差和 SwiGLU 回归同时通过。Attention 的 QK 点积、PV 加权和及 RoPE 尚未由该模板接管。本项属于功能与静态指令调度更新，未执行 Vivado 综合，不计入面积或 100 MHz 时序结果。

### 2026-09-07：Qwen RoPE 编译期系数与静态 Complex 模板

Qwen 部署导出器新增 operation kind 7 的 RoPE 模板和 `rope.coefficients` INT16 张量。导出阶段根据模型 `rope_theta` 和 `head_dim` 计算 split-half cos/sin，并以最近偶数舍入、饱和的 signed Q1.15 表写入部署包；默认覆盖 4096 个 position，也可由 `--rope-positions` 在 1～4096 范围内配置。目标 Runtime 不再执行 `pow/sin/cos`，只按绝对 position 选择已映射系数行、量化输入并提交固定 `COMPLEX_ROPE` 命令。旧包、CPU 参考后端或 position 超出表范围时保留原 Host 兼容路径。

输入量化上限固定为 23169，给两路 Q1.15 旋转和保留 `sqrt(2)` 的无饱和余量。原生 C++/CModel 以两行、每行两头、宽度 128、起始 position 3 验证实际部署包与静态模板，最大归一化误差为 `5.85113e-5`；模板没有 Runtime 参数段，position 0 的系数严格为 64 个 32767 和 64 个 0。完整 Softmax、RMSNorm、残差和 SwiGLU 回归同时通过。当前激活量化仍在 Runtime 扫描动态范围，且每个 head 独立调用模板；后续需要用校准 scale 和多 head 广播/批处理合同消除量化扫描与逐 head 提交开销。本项属于功能和静态指令更新，未执行 Vivado 综合，不计入面积或 100 MHz 时序结果。

### 2026-09-07：Qwen Head RMSNorm→RoPE 连续指令组合

部署包新增 operation kind 8，把 Attention head 的 RMSNorm 与 RoPE 编译为同一个静态 NPU 程序。RMSNorm 的结果张量 `normalized` 只分配 L1BUF 地址，不出现在 Runtime 输出绑定中；RoPE 通过 RAW Event 直接等待 RMSNorm 写回可见。Runtime 对每个 head 只调用一次程序，删除了两个独立程序之间的反量化、Host 暂存和第二次量化。为容纳 RoPE 两路蝶形叠加，RMSNorm 输出 scale 在原有 `gamma_scale×sqrt(head_dim)` 上预留固定 `sqrt(2)` 余量。

宽度 128 的组合模板实际生成一条 RMSNorm 和一条 RoPE Complex 指令，后者直接等待前者事件。原生 C++/CModel 以两行、每行两头、起始 position 3 做整条组合数值比较，最大归一化误差为 `0.000351524`，低于 0.002 门限；独立 RoPE、Softmax、宽 RMSNorm、残差和 SwiGLU 回归同时通过。该优化减少了 Host 边界和一次量化，但当前仍按 head 分别提交；Matrix 输出也仍因逐 K-group 动态 activation/weight scale 的 FP32 合并而返回 Host，尚不能把 Qwen 的 Matrix→RMSNorm 直接连成同一模板。下一步需以校准所得固定 activation scale 替换动态扫描，并把跨 K-group 缩放累加放入 NPU，才能安全接通这一级流水。本项未运行 Vivado 综合，不计入面积或时序结果。

### 2026-09-07：大规模指令图的流式事件归约

大规模 Qwen Matrix 模板暴露出事件 JOIN 的准入位置问题：旧实现虽然把一个消费者的宽依赖集合归约到两个等待事件，却把全部 JOIN 放在最终消费者之前。300 个生产任务因此会同时占住超过 8-bit 公共事件编号空间，完整 Qwen3-0.6B INT4 部署包在编译阶段报出“超过 255 个依赖事件同时存活”。

编译器现在按生产任务顺序构造滚动 JOIN，并在新输入事件出现后立即插入对应 JOIN。每条 JOIN 消费旧的聚合事件和当前生产者事件，再用一个新事件代表累计依赖；较早的事件可在后续任务进入 Task Table 前回收。最终消费者仍只等待两个事件，依赖语义和确定性顺序不变。新增 300 生产者门禁实际生成 298 条 JOIN，第一条 JOIN 位于第三个生产任务之前；模型编译、流水和 CModel 共 71 项测试通过。

修复后使用本地 Qwen3-0.6B checkpoint 成功导出 `linear_bits=4`、`quant_group_size=32` 的完整包，大小为 822,304,448 byte，SHA-256 为 `7ce12e1aab3345e23792c6c8ab1958508042a90b57b06e78431d5948d17ab5e3`。包内有 583 个张量和 56 个静态指令模板：30 个 Matrix 模板，以及 statistic、residual、SwiGLU、RMSNorm、因果 Softmax、RoPE 和 RMSNorm→RoPE 共 26 个 Complex/组合模板。编译器自有的 RoPE 系数表追加在历史 checkpoint 张量之后，保持裸机小型解析器依赖的旧张量索引稳定。

流水执行门禁继续观测到 Matrix MAC 的 290 个活跃周期中有 162 拍与 Complex 同时活跃；下一权重 DMA 与计算有 1,567 拍重叠。Qwen Complex 原生回归 8 项通过，包含完整 RMSNorm、因果 Softmax、RoPE 和 RMSNorm→RoPE 数值比较。本项属于编译器调度、部署格式兼容和功能正确性修改，未执行 Vivado 综合，不计入面积或 100 MHz 时序结果。

### 2026-09-07：Qwen 裸机 Complex 接入与 NPU DDR 主通路修复

RV64 裸机 Qwen 程序加入通用静态 Complex 模板解析器，并把完整 RMSNorm、残差加法、SwiGLU、因果 Softmax 和 Head RMSNorm→RoPE 映射到部署包中的 NPU 程序。Runtime 直接复用包内 cmd128、批次、事件依赖、常量 patch、归约切片和编译期 RoPE Q1.15 系数；CPU 不再执行 `sqrt/exp/sin/cos`。当前输入输出仍以 float 工作张量衔接，裸机在调用边界执行 INT16 量化、反量化和动态 scale 计算；Attention QK/PV 也仍为 CPU 标量循环，因此尚未达到“软件只调度且所有数值参数静态化”的最终目标。

首次系统门禁发现 NPU AXI 主口虽已启用，但 Alkaid 互连的 M2 只译码 DTCM，指向高 DDR arena 的首条 DMA 永远得不到 `ARREADY/AWREADY`。现为 M2 增加 DDR 地址译码、独立读/写所有权、与 CPU M1 的同目标互斥仲裁，以及完整 AR/R、AW/W/B 返回路由；CPU 与 NPU 可共享模拟 DDR，同时不会把响应送给错误主端。SoC 文件清单也补入生产 Complex 使用的 `npu_complex_fp32_sum_stream.sv`。

修复后的 RV64+NPU+DDR Verilator 门禁使用 822,304,448-byte Qwen3-0.6B INT4/INT8 包，实际完成完整 1024 元素 RMSNorm 模板和一个 INT4 Matrix 模板。仿真在 3,528,175 个 SoC 周期后输出 `SOC_QWEN_CHAT_TEMPLATE_SMOKE_PASS` 与 `VERILATOR_SOC_QWEN_CHAT_PASS`，计数为 61 条命令、7 个 DMA 完成、24 个 Matrix 完成和 8 个 Complex 完成；运行前的失败基线在 5,000,000 周期仍为 8 条命令、0 个 DMA 完成、0 个 Matrix 完成。顶层 `lint-chat` 通过。该修改属于 SoC 功能集成与软件卸载，不计入 NPU 面积或 100 MHz 时序结果。

### 2026-09-07：Qwen 权重改为编译期 Direct 分组布局

部署导出器新增 K-group-major Direct B Panel 格式，Tensor kind 6/7 对应 Direct INT8/INT4。权重按量化 K-group 和 16 列块组织，因此任一 Direct Matrix 模板所需的权重均为模型包中的连续字节区间。C++ CModel Runtime 和 RV64 裸机 Runtime 直接拷贝该区间，旧 kind 2/4 Scalar tile 包继续走兼容转换路径。小型 INT4/INT8 用例覆盖 K 尾块、列尾块、CPU 参考和 CModel 执行，结果一致。

在同一个 822,304,448-byte Qwen3-0.6B 包和同一裸机模板 smoke 上，旧布局为 3,528,175 个 SoC 周期、63,179 次 DDR 读；新布局为 2,790,481 个 SoC 周期、27,851 次 DDR 读，周期减少 737,694（20.91%），端到端加速 1.264 倍。两次运行均完成 61 条命令、7 个 DMA、24 个 Matrix 和 8 个 Complex 任务。新包 SHA256 为 `edf4fe0e02bb379e668ff93f1981e0aaf6cbeac7f206516d4dcb04ed48138f41`。该修改减少软件准备开销，不改变 NPU RTL 面积和时序。

### 2026-09-07：Direct C Panel 原地 Matrix→Complex 流水

编译器不再把所有 Direct Matrix 中间结果一律退回 Host。对于 `SiLU/GELU/Sigmoid/Tanh` 这四类元素排列无关的单输入后缀，Direct C 的 16×16 tile 虽为列对交织顺序，但逐元素函数在该顺序上计算后再还原，数学结果与先还原行主序再计算完全相同。编译器因此让 Complex 直接在每个 1,024-byte、256 个 INT32 元素的 C panel 上原地执行，并把最终 panel 绑定到后处理算子的真实模型输出。归约、RoPE、转置和下一层 Direct A 输入没有采用这一规则，避免把 tile-major 数据错误解释为行主序。

依赖分析按每个 C tile 的精确字节范围建立 RAW/WAW Event。32×32×16 INT8 Direct MatMul→SiLU 的准入顺序为 `Matrix(tile0)、Complex(tile0)、Matrix(tile1)、Complex(tile1)`；后一 Matrix tile 与前一 Complex tile 实际并行 26 拍。CModel 输出与关闭 Direct 后的普通 Matrix→SiLU 路径逐元素一致；17×19×19 的 M/N 尾块也逐元素一致，证明补零 panel 不会污染逻辑输出。四项流水 CModel 门禁通过，原有模型编译和 TVM backend 共 99 项测试通过。本项属于编译器功能与吞吐调度优化，未修改 RTL，也未执行面积或 100 MHz 时序综合。

### 2026-09-07：Direct Matrix→Requantize→Complex 窄位宽流水

Direct panel 原地流水扩展到量化模型实际使用的 `MatMul(INT32 accumulator)→Requantize(INT8/INT16)→SiLU/GELU/Sigmoid/Tanh`。编译器沿单消费者链识别最多两个 Complex 后缀，不为中间 accumulator 和 requantized tensor 分配重复 L1BUF；每个 16×16 panel 用精确的 1,024-byte INT32 读取区间和 256/512-byte 窄位宽写入区间建立 RAW/WAW Event。重量化及激活的 64-byte 静态参数记录随 Matrix 操作数预取，同一 panel 的 Matrix、Requantize 和激活连续准入，下一 panel 的 Matrix 可在前一 panel 的 Complex 仍运行时推进。

Runtime Direct panel ABI 在不改变 52-byte 记录尺寸的情况下把一个保留字节定义为最终输出 dtype；值 0 仍按旧版 INT32 解释，新记录可显式表示 INT8、INT16 或 INT32。物理 C tile 继续占 1,024 byte，Complex 把窄结果紧凑写在各 tile 起始位置，驱动按列对交织的标量顺序恢复为行主序。17×19 尾块的 INT8/INT16 驱动解包回归通过；32×16×32 INT8 Direct `MatMul→Requantize→SiLU` 与普通路径逐元素一致，准入顺序为 `Matrix0、Requantize0、SiLU0、Matrix1、Requantize1、SiLU1`，CModel 实测 Matrix/Complex 重叠 26 周期。驱动在 `-Wall -Wextra -Werror` 下全套通过；编译器全套 283 项通过，41 项因可选 TVM/TensorFlow/RTL 环境缺失跳过。全套门禁同时修正静态 AOT 的 float32 Host 张量字节数计算，避免调用只接受 NPU 整数类型的布局函数。本项属于编译器、Runtime 和部署格式的功能与吞吐优化，未修改 RTL，也未执行面积或 100 MHz 时序综合。

### 2026-09-07：Complex FP32 算术流水统一复用

Complex 原有流式和通用数学路径分别实例化浮点运算器：FP32_ADD 有两条加法流水，FP32_SUM 另有两条加法流水，FP32_MAC 有两条乘法与两条加法流水，微状态复合函数还保留一套顺序加减乘 ALU。现由 `npu_complex_engine` 集中实例化两条五级 FP32 加法流水和两条八级 FP32 乘法流水。FP32_ADD 使用两条加法 lane；FP32_SUM 使用 lane0 做输入 pair 归约、lane1 做交错部分和累加；FP32_MAC 使用两条乘法 lane 后接两条加法 lane；ACT、Softmax、Norm、SiLU 等通用微状态函数使用 lane0，减法在进入加法流水前翻转第二操作数符号。Complex 同一时刻只运行一个任务，因此该仲裁保持各流式路径原有发射率。旧的 `npu_fp32_alu_seq` 已删除，RoPE 的 INT16 Q1.15 流水不经过 FP32 算术 lane。

同一 `xc7a200tfbg484-3`、10 ns 时钟、0.2 ns uncertainty、1 ns I/O delay、`flatten_hierarchy=rebuilt` 的全核 post-synth 配对中，未共享基线为 114,973 LUT、75,976 FF、264 RAMB36、4 RAMB18、33 DSP；共享候选为 111,264 LUT、74,597 FF、相同 BRAM、31 DSP。全核减少 3,709 LUT（3.226%）、1,379 FF（1.815%）和 2 DSP。Complex 层级由 20,443 LUT、13,827 FF、21 DSP 降至 16,983 LUT、12,459 FF、19 DSP，分别减少 3,460 LUT（16.925%）、1,368 FF（9.894%）和 2 DSP。独立 FP32 乘法流水 OOC 为 948 LUT、604 FF、2 DSP，WNS +3.330 ns，证明八级实现本身满足 100 MHz。

全核 WNS 从 -3.883 ns 改善到 -3.395 ns，TNS 从 -5484.619 ns 改善到 -2294.180 ns，setup failing endpoints 从 3,075 降到 3,004；共享浮点入口已不在最差 200 条 setup 路径中。当前最差路径位于 Matrix/Vector 跨模块控制，数据路径 12.911 ns、30 级逻辑，因此本项没有用面积换取更差时序，但仍**不满足全核 100 MHz 验收**。Complex 端到端、87 项数学参考、FP32 乘法 20,000 组随机逐位检查和全核 Verilator lint 均通过。结构化证据及报告哈希见 `docs/performance/npu_complex_fp32_shared_arithmetic_area_20260907.json`。

### 2026-09-07：所有 Direct 模型启用紧凑 A 与编译期 B 重排

传统模型编译器、TVM 后端和 Qwen 部署导出器统一把所有符合条件的 INT4、INT8、INT16 `DIRECT_GEMM` 计划编码为 `compact_a=1`。每个 K group 的 A 空间从固定 128 byte 改为 INT4 的 `8M` byte、INT8 的 `8ceil(M/2)` byte、INT16 的 `8ceil(M/4)` byte，每个 16 行 tile 起始地址保持 64 byte 对齐。旧 `compact_a=0` 编码和驱动接口继续保留，避免既有手写面板静默改变语义。常量 B 在编译或模型包导出阶段完成 K/N 尾部补零，并重排为 K-group-major、N-tile-major 的 Direct B 格式；目标 Runtime 只搬运已经排好的连续区间，不再组织权重。

紧凑 A 对小 M 的节省最明显：M=1、K=32 的 INT4 A 从 256 byte 降到 16 byte，减少 93.75%；M=1、K=19 的 INT8 A 从 640 byte 降到 40 byte，同为 16 倍压缩；M=17、K=3 的 INT16 A 从 768 byte 降到 152 byte，减少 80.21%。即使 M=16，INT8 和 INT16 A 仍分别缩小 2 倍和 4 倍。Qwen 的 `M=1`、K 为 16 的倍数且无需 K 分段的 packed INT4 行可直接别名为紧凑 A，删除 CPU pack 和 work 区；其他动态行主序 A 仍由 Runtime 转换。Qwen INT8 L1 列块容量随之从 M=1 的 288 增至 320、M=32 的 256 增至 288、M=64 的 192 增至 240。

RTL 在命令 payload bit 1 和 Matrix descriptor bit 8 传递 `compact_a`。L1BUF 按控制器给出的紧凑 A group 地址读取，数据通路将一个 64-bit word 还原为两个 INT8 row root 或四个 INT16 row root；INT4 保持每行一个 64-bit root。INT4 尾 M tile 会改变组宽，编译器据此调整大 K 的分段对齐，例如 M=33、K=600 由 496+104 改为 384+216，使所有 A 段地址继续满足 64 byte 对齐。无 L1 间隙的 Direct 回归在三种数据类型和 M/N/K 尾块上保持逐元素正确，稳态 `pe_steady_x1000=1000`；物理 PE 数、每拍算术量和 100 MHz 目标均未改变。本项属于功能、带宽与利用率优化，尚未执行新的 Vivado 面积和全核时序配对，不计为面积正向优化。

### 2026-09-08：Complex 分片整数 Argmax 与编译器自动 lowering

新增公开 opcode 42、内部 opcode `0x8d` 和 Complex `function_mode=20`。输入支持 L1BUF INT8、INT16、INT32，单条指令处理 1～32 行、每行最多 256 个元素并输出每行首个最大值的 INT32 索引；超过 256 的一行由 `REDUCE0_PARTIAL/FINAL` 静态分片，CME 在指令间保存最大值、全局索引和累计元素数。相等比较只在严格大于时更新，因此跨分片也稳定选择最小索引。实现复用既有 STAT signed INT32 比较器和扫描状态，只增加 32-bit 索引状态及少量选择控制，没有实例化新的比较阵列。

传统模型编译器和 TVM Relax 后端现可识别最后一维整数 `ArgMax`，验证输出为 INT32、拒绝 `select_last_index=true`，并自动生成最多 256 元素的连续分片。Qwen3-0.6B 纯 NPU 静态图的 38 个 LM Head Argmax 宏覆盖 151,936 个 logits，可展开为 594 条低层指令并最终只写一个 4-byte token ID；现有 Qwen C++/裸机兼容 Runtime 仍扫描 float logits，后续在 LM Head 固定量化输出和部署模板接入后切换。CModel 43 项、驱动回归、传统汇编器 36 项、模型编译 72 项、TVM Relax 后端 33 项、RTL 控制回归和引擎集成回归均通过；独立 Complex Engine 数据回归另行覆盖 2×256 分片、全局索引 300 和首值平局规则。本项属于功能与 CPU 卸载基础设施，尚未执行 Vivado 面积和时序配对，不计为面积正向优化。

### 2026-09-08：Qwen 全词表 raw-binary32 Argmax 卸载

`COMPLEX_ARGMAX` 的 payload bit 13 新增 `fp32_input` 模式。命令头仍使用 INT32 dtype 作为 raw IEEE-754 binary32 位型容器，不增加公开浮点 dtype；CME 复用现有 FP32 比较逻辑，跨 `REDUCE0_PARTIAL/FINAL` 保存最大值位型、首个全局索引和累计元素数。NaN 或无穷输入返回 `NUMERIC_EXCEPTION`，相等值不更新索引。整数模式保持原编码和行为。

Qwen 部署导出器在 `--integer-host-ops` 下新增 operation kind 10，为 151,936 维词表预生成 594 条 Argmax 分片和 936 条总低层指令。C++ 对话 Runtime 与 RV64 裸机程序都在词表投影结束后调用该模板，只读取 4-byte token ID，不再由 CPU 执行 151,936 次浮点比较。模板在 1 MiB L1BUF 下仍有 436,668 byte 余量。当前版本仍把 607,744 byte FP32 logits 写入 DDR 并通过独立 Runtime 调用重新装入 L1BUF；后续应把 LM Head FP32MAC 与 Argmax 合并成一个静态程序，按词表块直接更新部分最大值，从而删除这次 DDR 往返。

CModel 43 项、驱动全套、编译器 303 项、裸机 RV64 `-O3 -Wall -Wextra -Werror` 构建、全核 RTL lint、独立 Complex RTL 数据回归以及原生 C++/CModel Host 算子回归均通过。该修改复用已有比较器，只增加模式和 32-bit 位型状态控制；尚未执行 Vivado 配对综合，不计为面积正向优化。

### 2026-09-08：长静态程序与 EVENT_REARM 硬件屏障

`npu_program_sequencer` 新增 `EVENT_REARM` 屏障识别。屏障命令允许提前取入本地命令寄存器，但提交前必须等待既有任务和 completion ACK 全部排空；屏障自身完成并 ACK 后才恢复后续命令取指。普通命令继续维持原有在途窗口，Host/CModel 回退继续采用原有分批同步，因此没有改变既有软件执行语义。

编译器生成式入口取消 1,024 条静态 program 上限，改用 LSC 和 sequencer 已有的 32-bit 命令计数。事件复用导致的 host-sync 现在可由上述硬件屏障完成，其他无法由 `EVENT_REARM` 表达的 Host 边界仍拒绝单次 program 执行。独立 Verilator 回归连续执行 1,032 条命令，覆盖一次 10-bit command ID 回绕、四任务在途窗口和屏障前后隔离；1,032 条全部提交、完成并 ACK，最大在途数保持 4。TVM backend 与 Qwen 静态图共 41 项测试通过，静态能力表同时把已完成的 `PROGRAM_EXEC` 和 Matrix compact-A 更正为 existing。

本项直接解除 Qwen 整层静态展开受命令数和事件代际限制的问题，使后续 grouped linear 可以先用长 cmd128 program 消除 CPU 逐组 MMIO，再评估专用微序列器是否值得增加面积。尚未执行 Vivado 面积与 100 MHz 配对综合，不计入面积正向记录。

### 2026-09-08：Complex 直接生成紧凑 INT4 激活与 Qwen 打包复用

`COMPLEX_REQUANTIZE` 现接受 INT8、INT16 或 INT32 源，`COMPLEX_REQUANTIZE` 与 `COMPLEX_FP32_REQUANTIZE` 均可直接写 packed INT4。RTL 对同一行的偶数元素暂存低半字节，奇数元素到达后合并为一次 INT8 字节写；奇数长度行的最后一个元素单独写低半字节，并把高半字节清零。地址按 `row_base + floor(col/2)` 计算，行步长为 `ceil(length/2)`，逻辑 progress 仍按元素计数。该写回只用于两条 Requantize 指令，没有改变其他 Complex 指令的输入语义，也没有新增乘法器、加法器或 L1 端口。

Qwen 纯 NPU 静态调度新增 `PACK_ACTIVATION` 宏。每层 InputNorm 的 INT16 输出只打包一次并由 Q/K/V 三个 W4 线性层复用；PV Context 在 O 投影前打包为 W4；PostNorm 只打包一次并由 Gate/Up 两个 W8 线性层复用；SwiGLU 输出在 Down 投影前打包为 W8；最终 Norm 只打包一次并供全部 38 个 LM Head 块复用。一个 decode token 共新增 113 条显式 NPU 打包宏，CPU panel conversion 保持为 0，打包结果留在 L1BUF 并直接作为 M=1 `DIRECT_GEMM` 紧凑 A，消除了此前“调度声明 activation_bits=4、实际中间结果仍为 INT16”的格式缺口。

验证覆盖 RTL 两行、每行 5 个 INT16 元素到 INT4 的 Q31 重定标，检查跨行 3-byte 步长、低/高半字节顺序、两个奇数行尾填零和 10 个逻辑元素 progress；CModel 同时覆盖 INT16→INT4 与 raw-binary32→INT4，43 项全套回归通过；传统汇编器和 Qwen 静态调度 43 项测试通过；RTL Engine 集成回归通过。该修改以功能与数据驻留正确性为目标，尚未执行新的 Vivado 面积和 100 MHz 时序配对，不计为面积正向优化。

### 2026-09-08：M=1 Direct 紧凑 C 与设备侧 Matrix→Complex 衔接

`DIRECT_GEMM` payload bit 2 新增 `compact_c`，只允许在 M=1 时启用。兼容模式继续把每个逻辑输出 tile 写入 1,024-byte、16×16 列对交织面板；紧凑模式只把 row 0 的 16 个 INT32 结果写成连续八个 64-bit word，即 64 byte，N 尾列写 0。K 分段设置 `accumulate_c=1` 时从同一八个 word 读取旧结果作为 seed。该路径复用 Matrix 已有普通 64-bit L1 端口，没有增加 L1 bank 端口或新的算术单元。

传统模型编译器仅在自然 packed INT4 的 M=1 输入存储与紧凑 A 完全一致时选择紧凑 C。输入张量直接别名为 Direct A；若后继是 Requantize，Complex 从连续 C 行生成 packed INT4、INT8 或 INT16；若 Matrix INT32 本身是模型结果，则插入 NPU DMA，只复制逻辑 `4N` byte。紧凑计划不生成 Runtime Direct panel 元数据，CPU A pack 和 C restore 均为 0。Qwen Python CModel runner 同步按 packed INT4 物理字节分配输出，但保留逻辑 shape 和 4-bit DLTensor 描述。

无 backpressure 的 Direct RTL 回归实测：M=1、N=16、K=32 紧凑 C 为 23 总周期、2 计算周期、稳态发射率 100%；M=1、N=13、K=17 且从紧凑 C 续算为 39 总周期、2 计算周期、稳态发射率 100%、空间利用率 81.2%。M=1、N=16、K=511 decode 为 82 总周期、32 个连续计算周期，命令时间利用率 39.0%；作为对照，M=16、N=16、K=511 满阵列为 527 总周期、512 计算周期，即 97.1%。这表明算术稳态无气泡，但 M=1 仍需用 N-tile/K-group 长任务摊薄准备和写回开销。

本提交通过 Driver 全套、CModel 43 项、编译器/汇编器/流水/Qwen 相关 152 项、全核 Verilator lint、Direct Array 正常与 panel-gap 回归、Engine 集成回归和 Control 全套回归。Matrix→Complex 端到端门禁覆盖奇数 N packed INT4 行尾高半字节清零。该修改属于功能、L1 工作集和 CPU 卸载优化；尚未执行新的 Vivado 面积与 100 MHz 时序配对，也尚未产生新的整层、整 SoC 或 token 周期，不计为面积正向优化。

### 2026-09-08：Complex 直接生成 M=1 Direct 紧凑 INT8 A

`COMPLEX_REQUANTIZE` 与 `COMPLEX_FP32_REQUANTIZE` 的指令 metadata bit 3 新增 `matrix_compact_a` 布局标志。该标志只允许 `rows=1` 且目标为 INT8；输出地址按 `8 floor(i/4) + (i mod 4)` 排列，每四个有效 INT8 元素占一个 64-bit group，后四个 byte 保持为填充空间。因而 Complex 可以把 Matrix、RMSNorm、SwiGLU 等结果直接写成 M=1 Direct 所需的 A Panel，CPU 不再先生成连续 INT8 行、再执行一次 panel 转换。量化参数引用原本要求 64-byte 对齐，其最低两位恒为零，因此复用 metadata bit 3 不减少可寻址范围。

Qwen 静态调度的 W8 `PACK_ACTIVATION` 已改用该布局；W4 继续使用每字节两个 INT4 的自然 packed 行。CModel 端到端门禁用带毒填充字节的紧凑 INT8 A 驱动 Direct GEMM，证明 Matrix 只读取每组前四个有效 byte；RTL Complex 数据回归分别覆盖整数和 raw-binary32 重量化并检查填充空间未被覆盖；Inline Decode 回归同时检查布局标志、16/32-byte 行步长和量化参数地址。Driver、CModel、编译器、Complex RTL 与关键 Control RTL 门禁通过。该修改为后续 INT8 激活、INT4 权重的 W4A8 路径提供输入布局基础；尚未执行 Vivado 配对综合，不计入面积或 100 MHz 时序结果。
### 2026-09-08：Direct W4A8 混合精度计算路径

面向 LFM2.5-350M-QAD，Matrix Direct 新增 A=INT8、B=packed INT4 的 W4A8 模式。`DIRECT_GEMM` payload bit 3 编码 `b_int4`，命令头 dtype 仍描述 INT8 activation；每组处理 8 个 K 元素，紧凑 A 每行每组 8B，B 每组 64B。每个 PE 将 signed INT8 激活分解为无符号低半字节和 signed 高半字节，复用两个现有 4×4 叶乘法器组合一个 8×4 乘积，因此每拍完成 8 个 W4A8 MAC；16 个 PE 的峰值为 128 MAC/cycle，即 100 MHz 下 12.8 GMAC/s 或按乘加各计一次为 25.6 GOPS。原有同类型 INT4、INT8、INT16 路径及 51.2/12.8/3.2 GOPS 峰值保持。

Direct A 缓存从 32 个扩展到 512 个 64-bit root，使 M=1 的单条 W4A8 指令覆盖 K=4096；编译器把 K=4608 静态拆成 4096+512，并对第二段设置 `accumulate_c`。Assembler、CModel、驱动面板工具、TVM 静态元数据和 RTL Inline Decode 使用同一 bit3、8-lane 与 K 上限合同。RTL 的随机 PE 回归覆盖 W4A8 组合乘法，Direct Engine 覆盖 M=4/N=13/K=17 尾部和 M=1/N=16/K=1024 缓存，两项计算窗口均无 PE 空拍；CModel 43 项、驱动 4 个测试程序、Assembler/TVM 74 项及编译器 W4A8 K=4608 分块门禁通过。该提交是功能与吞吐路径更新，未给出 Vivado 面积或 100 MHz 时序结论。

### 2026-09-08：LFM2.5 原生量化优先导入策略

新增无第三方依赖的 GGUF v3 解析与 LFM2.5 Q4_0/Q6_K 读取工具。原生 Q4_0 只执行到 Direct W4A8 B panel 的量化码重排，并把每个 32-K block 的 FP16 scale 原值转换为 16-lane FP32 scale record；不把 block scale 合并为单个 per-channel scale。原生 Q6_K 默认保持原格式，导入 W4A8 时会明确拒绝。只有调用方设置 `allow_q6_k_requantization=True` 才执行有损 Q6_K→Q4_0，并在返回对象中标记 `experimental_q6_k_to_q4_0`，避免部署包把实验权重误记为原生量化。若额外重量化造成精度下降、终止 token 异常或 think 模式异常，部署必须回退到 LFM2.5 原生量化并补充 Q6_K lowering。解析、Q4_0 nibble/scale 重排和策略门禁由 4 项单元测试覆盖。本项属于模型导入和精度合同，不涉及 RTL 面积或时序变化。

### 2026-09-08：LFM2.5 原生 Q4_0 分块部分和路径

`DIRECT_GEMM` payload bit 4 新增 `q4_block_partials`。该模式只接受 W4A8、M=1、紧凑 C、禁止旧 C 累加；一条最长 K=4096 的 Matrix 命令连续读取紧凑 INT8 A 和重排后的 packed INT4 B，每完成 32 个 K 就保存一行 16-lane signed INT32 部分和。C 区域大小为 `ceil(K/32) × 64B`，N 尾 lane 写 0。数据通路在 block 边界只清 PE 累加器，保留已预取的 A/B 操作数状态，避免把 32-K block 拆成独立 Matrix 任务。CModel 端到端门禁进一步使用三条静态 `COMPLEX_FP32_MAC`，逐行应用原生 Q4_0 scale 并核对最终 FP32 累加结果。

GGUF 导入器的 scale record 改为 N-tile/K-block 顺序，保证同一输出 tile 的 block scale 连续。`plan_native_q4_w4a8_linear()` 按 16 列 N tile 和最长 4096 K 生成 Matrix/scale 链计划；K=4608、N=17 被拆为四个对齐段，A、B、scale 和 partial scratch 偏移均由编译期确定。Assembler、Driver、CModel 和 RTL Inline Decode 使用同一 bit4 合法性合同。

Direct RTL 的 M=1、N=13、K=65 回归得到 65 总周期、9 个计算周期、计算窗口内 `pe_steady_x1000=1000`、空间利用率 81.2%，数值与软件参考逐 block 一致。当前每个 32-K block 仍暂停 PE 并经 L1 写回八个 64-bit beat，因此命令时间利用率只有 13.8%，不能作为最终 95% 利用率实现。下一步需要多行 FP32_MAC 归约和 Matrix→Complex ping-pong partial buffer，使 scale 处理与下一 block 计算重叠。本项建立原生量化数值正确性和长命令基础，尚未执行 Vivado 面积/100 MHz 时序配对，不计为面积正向优化。

### 2026-09-08：原生 Q4_0 多行 FP32 scale 归约

新增软件指令字段 43、Complex 内部 opcode `0x8e`：`COMPLEX_FP32_REDUCE_MAC`。它把最多 32 行 Matrix signed INT32 block partial 转成 FP32，逐元素乘以同序的 LFM2.5 原生 Q4_0 FP32 block scale，并累加到固定的单行 FP32 目标。该指令复用现有 `FP32_MAC` 的两条 INT32→FP32/乘法 lane 和两条加法 lane，没有增加另一组浮点乘法器或加法器。为保持读后写依赖，流控制在每个源行末等待槽位、算术流水、标签 FIFO、写 FIFO 和写响应全部排空，再读取下一行的旧目标。

Matrix partial 与编译器生成的 scale record 均保持 16 lane、64 byte 行布局；短 N tile 的归约行步长因此固定为 `max(ceil(N/2)×8,64)`，N 尾部 scale 为 0。编译器新增 `plan_native_q4_reduction_batches()`：K=4096 的 128 个 Q4_0 block 生成四个 32 行归约命令，取代 128 条逐块 `FP32_MAC`；K=4608 的 4096+512 两段每个 N tile 共生成五条归约命令。地址、行数和 scale 位置全部在模型编译阶段确定，CPU 不读取 partial、不计算 scale，也不执行浮点累加。

验证包括 Matrix W4A8 Q4 block partial→Complex 批量归约的 CModel 数值链、Complex stream 行依赖与 backpressure、Complex Engine 描述符/数值、Inline Decode、Assembler、Driver 以及 LFM2.5 分批规划。CModel 全套 43 项、编译器全套 320 项（41 项依赖跳过）、Complex RTL 数据通路与 Engine 集成、全核 RTL lint、Control 全套、Assembler/LFM2 44 项和 Driver 全套均通过。该项减少命令与 CPU 调度工作，尚未执行新的 Vivado 面积和 100 MHz 时序配对，不计为面积正向优化。下一步仍需 Matrix→Complex ping-pong partial buffer，才能消除 Matrix 每个 32-K block 的 L1 写回停顿。

### 2026-09-08：LFM2.5 原生 Q6_K 无损 W6A8 编译布局

实际 GGUF 中唯一的 Q6_K 张量为共享 `token_embd.weight[65536,1024]`，既是输入 embedding，也是最终 LM Head。编译器新增原生 Q6_K component 解析、`pack_q6_k_direct_w6a8()` 和静态分段规划：signed 6-bit code 保持 -32～31，不进行 Q6_K→Q4_0 重量化；每四个 K、16 个输出 lane 形成 64-byte Direct group；每个原生 16-K 子块生成一条 16-lane FP32 effective-scale record。FP16 超块 delta 与 INT8 子块 scale 的乘积可在 FP32 中精确表示，因而该布局不增加权重量化误差。

整张实际权重重排得到 67108864 byte code 与 16777216 byte scale，SHA256 分别为 `f606d6103c5bb42556005f67007bd3ae9a04fa8df14dcc014d3b6c7295e023df` 和 `0d18cfab90dd098c75b31560edf91afde0c8792fece76f3f2ce6bdcb32780181`；开发主机耗时 16.63 秒、峰值内存 248788 KiB。一个 token 的 LM Head 静态计划包含 4096 个 K=1024/N=16 Matrix tile 和 8192 个 32-row scale 归约命令，CPU 不解量化、不计算 scale。16 PE 复用现有 4×4 叶乘法器时，W6A8 目标吞吐为 64 MAC/cycle，即 100 MHz 下 6.4 GMAC/s，67108864 MAC 的纯计算下限约 10.49 ms；80 MiB 权重与 scale 流量仍是主要限制。

当前提交只完成编译期无损表示和计划，没有宣称 RTL 已支持 W6A8。部署器继续拒绝原生 Q6_K 执行，直到 Direct Matrix 的 Q6 模式、每 16-K partial、CModel/RTL 数值回归及 100 MHz 时序验证完成。Q6_K→Q4_0 仍只能由显式精度实验开关启用。本项不改变 RTL 面积或时序，不计为面积正向优化。

### 2026-09-08：Direct 原生 Q6_K W6A8 计算与分块部分和

`DIRECT_GEMM` payload bit 5 新增 `b_q6`。命令头保持 INT8，B 的每个 byte 低 6 bit 保存 signed Q6 二进制补码，bit `[7:6]` 只作填充且被硬件忽略；该模式固定 `M=1`、`compact_a=1`、`compact_c=1`、`accumulate_c=0`，每 16 个 K 输出一行 16-lane signed INT32 部分和。后继 `COMPLEX_FP32_REDUCE_MAC` 按行应用 LFM2.5 原生 `FP16 delta × INT8 subgroup scale`，因此无需把共享 embedding/LM Head 的 Q6_K 重量化为 Q4_0。

PE 把 Q6 权重分为 unsigned low4 与 sign-extended high2，把 INT8 activation 分为 unsigned low4 与 signed high4，复用既有 16 个 4×4 叶乘法器组合四个 8×6 乘积，并沿用 INT8 的两条 signed32 累加 lane。每个 PE 每拍完成 4 个 W6A8 MAC，16 PE 合计 64 MAC/cycle，即 100 MHz 下 6.4 GMAC/s；没有增加另一组乘法器或累加器。M=1 A 流水缓存不引入模型相关 RTL 参数：每条命令按 K 和格式动态装载实际 root，A/B/partial 的 L1 地址、stride 与 region size 均由编译器生成。W6A8 单条 K 上限为 2048，超过上限时编译器按 256-K 对齐自动切段；实际 LM Head K=1024 只装载 256 个 A root。

Assembler、Driver、CModel、Inline Decode、Direct Controller 和共享 PE 已使用同一 bit5、K 上限及互斥规则。随机 PE 回归在 400,000 周期内覆盖 W6A8；Direct RTL 边界用例使用 N=16、K=2048、B 高两位带毒填充，逐 lane 对照 signed Q6 软件参考，并检查 `pe_steady_x1000=1000`、`pe_space_x1000=1000`。编译器的 Q6 planner 另以 K=4096 验证自动拆成两个 K=2048 段；Q4/Q6 调度均改为 K segment 外层、N tile 内层，使相同 A 段连续消费，并修正 W6 compact A 每四个 K 占 8 byte 时的物理偏移 `2*k_start`。Inline Decode 的 compact-A `region_a` 同步修正为完整 group 数乘每组字节数，避免边界检查只覆盖首个 8-byte root。后续通过指令级 A 保留和 Matrix→Complex ping-pong partial buffer 消除重复装载与部分和往返。Driver、CModel 43 项、LFM2/Assembler 47 项、Matrix/PE RTL、Control 全套及目标 lint 均通过。本项是原生精度和吞吐路径更新，尚未给出 Vivado 面积或 100 MHz 时序结论，不计为面积正向优化。

### 2026-09-08：LFM2.5 精确周期预算与 ShortConv 缺口审计

新增 `compiler/traditional/lfm2_decode_budget.py` 和模型回归，直接读取 SHA256 为 `3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d` 的实际 GGUF，对每个权重执行现有 Q4/Q6 planner，并把模型精确值、局部 RTL 实测值和待验证设计目标分开输出。线性路径共 354418688 MAC、19072 条 Matrix、26240 条 Reduce；当前无停顿 Matrix 与 Complex 周期分别为 18207872 和 38747392。通过指令级 A 保留可把 Matrix 降至 14895962 cycle，但这些仍是局部周期，不是整 token 仿真结果。

ShortConv 审计修正了旧统计口径：`in_proj/out_proj` 已计入 Matrix，3-tap Conv 的 122880 byte F32 权重已计入 DDR；两次 gate MUL、depthwise Conv、状态更新和格式转换还没有由整图 lowerer 生成命令。10 层共增加 20480 次门控 MUL 和 30720 次 Conv MAC。共享 PE 两次 1024 元素 INT8 MUL 和 Complex 四次 `FP32_REDUCE_MAC(rows=3,length=256)` 的局部 RTL 实测累计为 155560 cycle/token；完整 ShortConv 附加目标定为不超过 300000 cycle/token，并明确需要 `DMA_SCATTER_ND` 维护三行环形状态。

在原生压缩权重、640 MB/s 持续 DDR 带宽、Complex 归约 0.5 element/cycle 和尾部工作 2.4M cycle 的设计条件下，context=4096 预算为 40436132 cycle/token，对应 2.473 token/s。这是设计预测；完整 LFM lowering、实际 DDR 计数器和一 token SoC RTL 仿真完成前，不宣称已达到 2 token/s。本项未修改 RTL，不计入面积或 100 MHz 时序结果。

### 2026-09-08：TVM 自动生成 LFM2.5 ShortConv 内核

传统模型编译器和 TVM Relax 后端新增 `ShortConvStateUpdate`、`FP32ReduceMac`、`FP32Requantize` 三个语义算子。状态布局由编译器按 `[4片,3行,256通道]` 安排；每片使用三条 L1 `COPY_1D` 完成行移位，避免增加专用 Scatter 硬件和运行时状态地址计算。`FP32ReduceMac` 把每片三行 INT32 部分值与 raw-binary32 Conv scale 输入现有 Complex 浮点流水；`FP32Requantize` 使用与硬件 ABI 一致的 64-byte 参数记录输出 INT4/INT8/INT16。

真实 1024 通道测试由 TVM 图自动生成两次 gate MUL、12 条状态 COPY、4 条 `FP32_REDUCE_MAC`、FP32→INT8 和最终整数重量化，共 93 条 NPU 命令。CModel 验证 1024/1024 通道及三行状态完全正确，完整独立内核为 20454 cycle/layer；10 个 ShortConv 层串行上界 204540 cycle/token，低于 300000-cycle 预算并保留 95460 cycle 余量。独立 package 结果包含保守的输入、常量和输出 DMA；整模型下一步需将 `in_proj→ShortConv→out_proj` 直接连接并使三行状态跨 token 常驻 L1。

### 2026-09-08：TVM 放宽 LFM 宽度量化 RMSNorm 分区

TVM Transformer NPU BYOC 的量化 RMSNorm 准入上限由 256 放宽到 4096，普通 LayerNorm 继续限制为 256，避免把下游尚不支持的宽 LayerNorm 错误分区。新增的 LFM 形状门禁构造 `[1,1024]` INT8 QDQ RMSNorm，并要求下游静态编译结果严格为 4 条 `REDUCE0` 与 4 条 `OUTPUT`：前三片分别暂存部分状态，第四片完成归约；输出阶段同样由前三片暂存、第四片结束事务。这样 LFM 每 token 的 33 个 1024 元素 RMSNorm 已具备从 TVM 图进入现有 Complex 分片 ABI 的完整编译路径，不需要 CPU 计算平方和、倒平方根或归一化。

按 INT8 输入输出统计，全部 33 个节点硬件化后可删除 67584 byte/token 的 CPU 边界复制；若原 fallback 两侧均落 DDR，则删除 135168 byte/token 的 DDR 读写。当前环境缺少可导入的完整 `libtvm`，Relax 分区用例记录为依赖跳过；修改已通过 Python 语法检查，下游宽 RMSNorm 8 分片命令测试通过。完整 LFM frontend 生成后仍需检查 manifest 中恰好包含全部 33 个 NPU RMSNorm，并以整 token 计数器替代该静态流量估算。本项不改变 RTL，不计入面积或时序结果。

### 2026-09-08：TVM 模型专属 NPU 常驻 session 与可重放事件尾段

模型专属生成入口新增 `init/run_token/deinit` 生命周期。`init` 只执行一次 arena 清零、常量和静态 program 复制、全区设备同步、软复位、全局地址配置、IRQ 配置与 core start；连续 `run_token` 只复制动态输入、准备紧凑 A，并仅同步这些 token 可变区间。常量、工作区以及后续完整 LFM 将使用的跨 token 状态在 session 生命周期内保持驻留。旧的单次入口保留为 `init→run_token→deinit` 兼容包装，现有调用方无需立即修改。

首次双 token CModel 实验发现第二轮返回 `NPU_DRV_EDEVICE`，根因是前一轮完成事件仍为 terminal。cmd128 只编码 8-bit Event ID，Event Table 在命令准入时解析当前 generation，因此生成器现在扫描最终汇编操作，找出程序结束后仍为 terminal 的 Event ID，并编译静态 `EVENT_REARM` 尾段；每批最多按 FIFO 容量提交，全部完成和 ACK 后才返回。修复后同一 W8A8 投影程序连续执行两轮，16 个输出值全部正确。初始化后的第二轮没有 arena fill、权重复制或 program 复制，两轮 memory callback 只增加输入输出共 76 byte。子图 manifest 新增生命周期符号、workspace 和每轮 rearm 事件数，便于整模型生成器链接和审计。

该项消除了模型专属子图按 token 重建静态状态的必要条件；整模型级 session 见下一项。完整 LFM frontend 仍未接入，把 263715840 byte 展开常量或 216923136 byte 原生常量的潜在节省应用到 LFM 仍属于设计推算。验证通过生成 C 的严格编译、两轮 CModel 数值和 memory callback 计数。本项不修改 RTL，不计入面积或 100 MHz 时序结果。

### 2026-09-08：静态 AOT 整模型常驻生命周期

整模型 C 生成器现在对“一个大型 NPU 分区 + 任意 CPU/copy glue”生成模型级 `init/run_token/deinit`。模型 session 内嵌子图的 `npu_generated_model_session_t` 并保存共享 workspace；初始化只调用一次子图 init，每轮 token 依次执行编译器生成的 CPU/copy 步骤和子图 `run_token`，最后由模型 deinit 释放设备。原 `run_generated` 入口保留为单次生命周期兼容包装。

混合 W8A8 Projection→CPU INT32 Bias 的严格 C11 门禁改为中断模式连续执行两轮模型：两轮各 8 个输出全部正确，CPU bias glue 均实际执行；初始化之后 fill 次数和字节不再增长，copy callback 只增加两轮 NPU 动态输入/输出的 76 byte，证明整模型入口没有按 token 重建 arena、权重或 program。Manifest 和顶层构建摘要新增 `generated_persistent_session` 及三个生命周期符号。

多个独立 NPU 分区仍不能同时持有一个物理核的地址根和 core 状态，生成器对这种计划只提供单次兼容入口并把 persistent 标志写为 false。LFM2.5 的主体应由 TVM 合并为一个大 NPU program，tokenizer/采样等边界 C 代码位于该生命周期之外。本项不修改 RTL，不计入面积或 100 MHz 时序结果。

### 2026-09-08：LFM2.5 整模型导出规划与即时 token 串口 ABI

新增 `compiler/tvm_backend/lfm2_static_frontend.py`，直接读取实际 LFM2.5 GGUF 并对
16 层、148 个权重张量、10 个 ShortConv 层和 6 个 Attention 层做封闭式完整性
校验。导出计划包含 300 个高层算子节点、93 个原生量化线性张量的全部 K/N 分段、
外部 DDR 权重绑定、4K context 下 25,288,704 byte 常驻 ShortConv/KV 状态和当前能力
门禁。实模结果为 354,418,688 MAC、19,072 条 Matrix、26,240 条 Reduce、83,456 条
线性命令下限、216,923,136 byte 源参数和 263,715,840 byte Direct 导出参数，与独立
预算器完全一致。产物明确标为不可执行规划；外部常量、地址重定位和整 token program
未接通前不宣称完成整模型导出。

前端同时从 GGUF 的 65,536 项 ByteLevel 词表生成 1,445,911-byte 定长索引镜像和
`lfm2_350m_decode_token_stream.c/.h`。生成 C 不分配内存、不缓存整句：每次模型
`run_token` 返回后先查表并逐字节调用 UART 输出，再开始下一 token；control token
不显示，EOS 只终止生成。严格 C11 测试用真实词表依次返回“你”“好”和 EOS，确认
串口字节为 UTF-8 `你好`、输出发生在相邻两次模型调用之间，并且 EOS 不进入正文。
本项属于编译器导出和交互延迟优化，不修改 RTL，不计入面积或时序结果。

### 2026-09-08：生成程序直接绑定 DDR 常驻权重

TVM 文件产物新增 `external_weights=True` 部署模式。该模式始终生成原始
`.const.bin`，模型 C 源码不再把整个常量镜像展开为静态字节数组，模型专属 arena
布局跳过 weight region。平台结构提供权重区物理基址和区间大小；生成的 `init` 把
权重全局地址根直接指向部署加载器已经放入 DDR 的区域，同时把 AXI 访问窗口扩展到
动态 arena 与常驻权重的并集。指令内 region offset、权重布局和计算顺序均不改变。

严格 C11 编译和 CModel 端到端测试使用同一个外部权重镜像连续运行两轮 INT8
MatMul，16 个输出值全部正确；初始化阶段 memory copy callback 为 0 byte，证明没有
隐藏的 CPU/DMA 整模型复制。普通嵌入权重模式保持兼容。Manifest 记录 raw artifact、
weight region 大小、offset 和缩小后的 workspace。本项降低固件尺寸、启动流量和 DDR
工作区需求，不修改 RTL，不计入面积或 100 MHz 时序结果。完整 LFM Direct 镜像仍需
下一步解决单个全局地址区的 24-bit offset 上限。

### 2026-09-09：LFM2 静态权重窗口和 256 MiB 常驻镜像布局

新增 cmd128 field 44、内部 Control opcode `0x05` 的 `SET_WEIGHT_WINDOW`。payload
`[79:76]` 选择 0～15 号窗口，后续权重地址使用
`WEIGHT_BASE + (window << 24) + byte_offset`。Program Sequencer 在窗口命令提交前
排空前序任务与 completion ACK，窗口命令完成并 ACK 后才恢复取指；TaskScheduler
同时强制该命令为 ordered，并在 reset/abort 时恢复窗口 0。RTL、CModel、驱动和
Python 汇编器同步了编码、合法性检查和执行语义。

LFM2 静态前端现在按 32 KiB 对齐给实际 GGUF 的全部外部绑定分配导出位置。最终布局
为 265,256,960 byte，共 16 个 16 MiB 窗口，距 256 MiB 上限剩 3,178,496 byte；
19,072 个 Matrix 分段的权重和 scale 访问全部位于单一窗口内，跨窗口访问在编译期
直接报错。Python 44 项、Driver、CModel 43 项、Program Sequencer 和聚焦的 inline
scheduler 回归均通过。整模型程序仍需把规划中的窗口号实际展开为屏障并生成最终
权重镜像，因此本项不宣称完成 LFM token 导出。本项尚无 Vivado 面积或 100 MHz
时序数据，不计作面积优化结果。

### 2026-09-09：LFM2 外部常驻权重镜像 codegen

LFM2 静态前端新增 `--weight-output` 和流式文件产物接口。生成器按规划偏移直接写入
目标镜像：Q4_0 生成 Direct W4A8 code 与逐 block FP32 scale，Q6_K 生成 Direct
W6A8 code 与逐 16-K 有效 scale，F32 参数保持原始位型；各绑定的导出尺寸在写入前
严格核对，失败时删除临时文件。Manifest 保存最终文件名、大小、SHA-256、32 KiB
对齐、16 MiB 窗口数以及 `cpu_runtime_copy_required=false`。

真实 350M GGUF 已成功生成 265,256,960-byte 镜像，SHA-256 为
`2c7797be9bab4e05b1ec4a43fdfdf890fb1b1438937269fb0e6bf57ca4f0f426`；二次独立读取
得到相同哈希。单核离线转换墙钟时间 72.69 秒，峰值 RSS 285,104 KiB。合成 Q4_0、
Q6_K、F32 混合镜像测试逐区域比对通过，真实前端共 4 项测试通过。该转换只发生在
编译期，裸机 CPU 不复制或重排模型权重。整模型 program 尚未生成，本项不包含
Vivado 面积或 100 MHz 时序结果。

### 2026-09-09：权重与 scale 分段交织，消除窗口切换风暴

首次完整镜像暴露出布局级性能问题：每个量化 tensor 先连续保存全部 Direct code、
再保存全部 scale，导致 19,072 个 Matrix 分段中有 5,000 个分段的 code 与 scale
位于不同的 16 MiB 窗口。若按计算顺序插入屏障，完整线性路径需要 10,017 次
`SET_WEIGHT_WINDOW`，其中 tied embedding/LM Head 占 8,192 次；每次都要排空
Sequencer 和 TaskScheduler，无法满足持续流水要求。

布局器改为按模型执行顺序排列 tensor，并在每个 Matrix 分段内部紧邻保存 code 与
对应 scale；若剩余窗口空间容不下完整分段，就整体前移到下一窗口。新布局的跨窗口
分段为 0，完整线性路径含程序末尾恢复窗口 0 共 16 次切换，减少 10,001 条控制屏障
及其排空气泡。真实镜像为 265,502,720 byte，仍保持在 256 MiB 上限内；SHA-256 为
`450fbad34e824e7543a96a6093646189576b7107268939df008b3b5c593dbcdf`，独立全文件复核
一致。离线导出耗时 72.30 秒，峰值 RSS 297,604 KiB。11 项 LFM frontend/GGUF
测试通过。本项是编译器布局和运行时调度优化，不含新的 Vivado 面积或时序结果。

### 2026-09-09：真实 LFM2 Q4/Q6 线性计划生成 cmd128

LFM2 静态前端新增单线性内核生成器，把真实 GGUF 导出计划中的原生 Q4_0/Q6_K
分段转换为可执行 cmd128。每个分段从常驻权重窗口 DMA 读取量化码和 FP32 scale，
由 Direct Matrix 生成 INT32 block partial，再由 `FP32_REDUCE_MAC` 累加到 FP32 输出；
窗口发生变化时只插入一条 `SET_WEIGHT_WINDOW`，内核结束时恢复窗口 0。命令 ID 由
编译器按 1,024 项循环复用，当前用 ordered 语义建立保守、数值可靠的跨引擎顺序。

真实 `blk.0.shortconv.in_proj.weight[1024,3072]` Q4_0 内核包含 769 条命令：1 条清零、
384 条 DMA、192 条 Matrix 和 192 条 Reduce。CModel 使用实际 GGUF 权重与全 1 INT8
输入，验证 3,072/3,072 个 FP32 输出逐位一致，实测 741,510 cycle。Q6_K 绑定
embedding/LM Head 计划也成功汇编为 20,488 条命令并包含 7 次窗口控制。当前周期是
串行功能基线，下一步需用双缓冲及事件依赖重叠 DMA、Matrix 和 Complex。本项不修改
RTL，不含 Vivado 面积或 100 MHz 时序结果。

### 2026-09-09：LFM2.5 原生 Q6 embedding 静态 Gather 与即时输出衔接

共享 `token_embd.weight` 的输入 embedding 不再保留为待实现的 Host 解量化。编译器新增 token-indexed Q6 视图：每个 2,048-byte 记录保存 1,024 个 signed Q6 code 和 64 个按 16 byte 对齐的 FP32 effective-scale slot。完整 65,536 词表镜像为 134,217,728 byte，SHA-256 为 `ceb337cf247e76e7a11c14b3ae07c6c3954163fc96aab3fd459419478f6b41f1`，放在独立 input 地址区；既有 80 MiB Direct Q6 视图继续供绑定 LM Head 使用。

每轮软件只向 L1 写一个 4-byte token ID。6 条静态 cmd128 依次执行单记录 `DMA_GATHER_ND`、1,024 项 INT8→INT32 DMA 符号扩展、FP32 one 向量与输出清零，以及两条 32×16 `FP32_MAC`。后两条命令复用 Complex 已有的两路 FP32 乘法/加法流水，不增加模型专用浮点单元；CPU 不搬运 embedding 行、不解量化、不执行向量乘法。真实 GGUF 第一个词条经 CModel 验证 1,024/1,024 个 FP32 输出一致，功能模型计数为 2,527 cycle。完整 embedding 镜像离线生成耗时 11.48 秒。该提交是功能与 CPU 卸载进展，未改变 RTL，不计入面积或 100 MHz 时序结果。下一步把 embedding 输出直接连接首层算子，并将整图合并为单个可重放 NPU program。

### 2026-09-09：索引 Scatter 硬件化与 KV Cache 写回基础

新增软件命令字段 45、内部 DMA opcode `0x29` 的 `DMA_SCATTER_ND`。它与
`DMA_GATHER_ND` 共用 80-bit 紧凑 payload，但反转数据方向：从 L1 连续读取
`count` 个 `block_bytes` 记录，按 L1 UINT32 索引执行
`dst + index[i] * block_bytes` 并写入 DDR。packed INT4 记录按原始 byte 搬运，
运行时无需 CPU 解包或逐元素寻址。有限 L1 调度会把连续源和索引装入片上缓存，
稀疏目标始终保持为 DDR 引用；这为每个 token 只由软件更新 4-byte position、K/V
结果由 NPU 自行写入正确 cache slot 提供了指令基础。

RTL 复用 Gather 已有的索引读取器、13 拍移位加法地址乘法器和 DMA 数据通路，
没有新增通用乘法器或模型专用地址单元。CModel 与 RTL 均以索引 `[2, 0]` 验证两条
记录按指定槽位写回；Python 汇编器 42 项、有限 L1 调度 5 项、Driver、CModel
43 项、RTL DMA 和完整 control 回归全部通过。当前 L1→DDR 路径仍按 64-bit beat
保守传输，后续若 KV 写回成为实测瓶颈再增加 burst 合并。本项尚无 Vivado 面积和
100 MHz 时序结果，因此不计作面积优化；下一步把该指令实例化进 LFM2 的分层 KV
布局和静态 token program。

### 2026-09-09：LFM2 2K KV 静态布局和可执行 Scatter 模板

LFM2 静态前端现在为 6 个 Attention 层分配 layer-major K/V cache。2K context 下
每个 cache 为 1,048,576 byte，12 个区连续占用 12,582,912 byte，全部落在当前
`KV_BASE` 的一个 16 MiB 地址窗口中。每层生成两条静态 `DMA_SCATTER_ND`，目标为
`cache_base + position * 512`；运行时 CPU 只写 4-byte position，K/V 的 1,024
byte 数据都由 NPU 写回。

使用真实 GGUF 计划、position=37 的 CModel 门禁验证 K/V 共 1,024/1,024 byte 落点
和内容正确，计数为 462 cycle。4K context 的 KV 总量为 25,165,824 byte，需要两个
16 MiB 窗口；当前没有 KV window rebase 指令，因此计划明确输出
`kv_scatter_kernel_available=false`，对位于第二窗口的层拒绝生成命令，避免 24-bit
偏移被静默截断。下一步先把 2K 模板拼入整 token program，再以指令参数实现 KV
窗口切换并扩展到 4K。本项是编译器功能进展，不改变 RTL，不计作面积或时序优化。

### 2026-09-09：指令级 KV 窗口切换与 4K Cache Scatter

新增软件命令字段 46、内部 Control opcode `0x06` 的 `SET_KV_WINDOW`。80-bit payload
只保存 4-bit `kv_window`，有效地址根为 `KV_BASE + kv_window × 16 MiB`；命令强制
ordered，Sequencer 在切换前排空旧窗口任务，并在该命令完成前停止发送后续任务。
硬件复用 `SET_WEIGHT_WINDOW` 的控制任务、屏障和基址加法结构，只新增独立 4-bit KV
窗口状态，模型运行时不需要 CPU 改写基址寄存器。`ISA_FEATURE` 相应更新为 `0x63`。

LFM2 静态前端现在对 4K context 的 25,165,824-byte layer-major KV 布局生成可执行
Scatter：位于第二个窗口的 Attention 层依次发射 `SET_KV_WINDOW(1)`、K Scatter、
V Scatter 和 `SET_KV_WINDOW(0)`。运行时仍只写 4-byte position；K/V 共 1,024 byte
由 NPU 直接写回。窗口 0 的 2K 内核和跨 16 MiB 边界的 4K 内核均通过真实 GGUF
计划与 CModel 内容比对；Assembler 43 项、Driver、CModel 43 项以及 RTL control
回归通过后提交。本项是功能与 CPU 卸载进展，不宣称新的 Vivado 面积或 100 MHz
时序结果。

### 2026-09-09：真实 LFM2 ShortConv 系数接入静态 NPU 内核

LFM2 静态前端新增模型专属 ShortConv core 描述生成器。GGUF 的 F32 卷积张量采用
每通道三个 tap 相邻的布局；编译器在导出期把它转为
`[4 tile,3 history row,256 channel]`，目标 CPU 不执行权重转置或搬运。生成内核继续
复用共享 Matrix/Vector PE、DMA 状态更新和 Complex `FP32_REDUCE_MAC`，没有增加
模型专用算术硬件；卷积后及输出重量化 scale 均作为编译期参数固化。

真实 `blk.0.shortconv.conv.weight` 的 3,072 个 FP32 系数生成 12,480-byte 常量区和
93 条 cmd128。CModel 使用确定性 gate/state 输入逐位验证 1,024/1,024 个卷积输出，
周期仍为 20,454。原人工 `1/2/-1` 系数回归也保持通过。该项关闭真实 ShortConv
权重布局接入缺口，但 `in_proj/out_proj`、校准 scale 和跨 token 常驻状态尚未拼成
完整 layer program，因此仍不宣称整 token 可执行，也不计作面积或时序优化。

### 2026-09-09：线性内核 L1 地址改由整图编译器分配

原生 Q4/Q6 线性 cmd128 生成器不再把 activation、weight staging、partial、scale 和
FP32 accumulator 固定到一组函数内部常量。五个基址现在都是编译器构造参数，并在
生成期检查 16-byte 对齐、1 MiB L1 越界和工作区互相覆盖。默认值维持既有单内核
测试布局，因此未改变指令 ABI 或硬件参数；整 token 拼接器可把上游输出地址直接作为
下游 activation 地址，消除目标 CPU 为适配固定内核入口而进行的中间搬运。

真实 `blk.2.attn_q.weight` 已用自定义 `activation=0x08000`、
`accumulator=0x50000` 汇编通过；测试同时验证 activation 与 weight 重叠以及 accumulator
越界会在编译期拒绝。真实 Q4/Q6 默认地址汇编门禁保持通过。本项是整图连接能力进展，
未产生新的周期、Vivado 面积或 100 MHz 时序数据。

### 2026-09-09：93 次真实线性调用合并为单 Sequencer 镜像

LFM2 前端新增全模型线性主干生成器，按 16 层真实算子顺序拼接 93 次 Q4/Q6 线性
内核。跨内核持续跟踪 weight window，只有实际跨窗时才发出 `SET_WEIGHT_WINDOW`，
整段末尾恢复窗口 0；命令 ID 按 1,024 项硬件容量全局循环，不依赖目标 CPU 分批提交。
83,456 条线性基础命令、93 条 accumulator 清零和 16 条窗口控制合计 83,565 条
cmd128，占 1,337,040 byte。完整汇编 SHA-256 为
`60b317ee5c15f00593766d71987ba99b2d92672a8ed5782c3e1afeac9ca8a404`。

真实产物已写入 `.work/lfm2_export_20260909/lfm2.linear_backbone.cmd.bin`，计划记录
`single_sequencer_launch_compatible=true` 和 `runtime_cpu_copy_required=false`。
由于 activation producer、accumulator consumer、Norm、Attention、ShortConv 状态
仍未插入，产物同时强制记录 `whole_token_executable=false`；本项只证明整模型线性
容量、命令编码和窗口遍历，不作为 token 功能或性能结果，也不计作面积及时序优化。

### 2026-09-09：LFM2.5 真实参考图校准与 W4A8 静态 scale 折叠

新增只在开发主机运行的 `lfm2_reference_calibrate.py`。它从原生 GGUF 解码 Q4_0 和
Q6_K，按发布结构执行 16 层 float32 参考图，覆盖 RMSNorm、ShortConv、带 Q/K
RMSNorm 与 RoPE 的因果 Attention、SwiGLU、末级 Norm 和绑定 LM Head。以 `你好`
chat 模板的 11 个 token 校准时，CUDA 实际耗时 2.585 秒，记录 299/299 个具名激活
边界和 93/93 个线性输入；参考 next-token 为 6400（`好`）。40,853-byte 校准文件
SHA-256 为 `f8d0ffdb6506a65fcd75a14fd51edcce0abd931bac172a5596f336d9ff76863c`。

静态前端新增严格校准绑定：模型 SHA、格式、299 个激活名和 93 个线性 tensor 名必须
完全匹配，非法或缺失 binary32 scale 会在导出期拒绝。线性 activation scale 直接
折叠进原生 Q4_0/Q6_K weight-scale record，目标 CPU 不估算 scale、不执行向量乘法，
也不为 scale 增加运行时参数计算。校准后 265,502,720-byte 权重镜像 SHA-256 为
`a54b19f495a19e7290d11a37278fb84394aa9c8de9f0b7aa6217f2e297eae893`；首个真实
ShortConv scale 的折叠结果已与产物 binary32 位型一致。线性 cmd128 镜像保持
83,565 条、1,337,040 byte 和原 SHA，说明静态 scale 绑定没有增加运行时命令。

生成的模型专属 C 循环继续强制逐 token 输出：每次 `run_token` 返回后，立即查表并
逐字节写 UART，全部字节发送完成后才能启动下一 token；控制 token 不显示，EOS 直接
结束。既有严格调用顺序测试验证“你→好→EOS”期间不存在整句缓存或历史重解码。
当前校准语料只有一个提示，尚未完成代表性语料精度门禁；完整 layer program 和单
token CModel/SoC 验证也仍未完成。本项是编译器功能进展，未修改 RTL，不计作面积或
100 MHz 时序优化。

### 2026-09-09：45 个真实 RMSNorm 绑定静态 NPU 内核

LFM2 静态前端新增真实 RMSNorm builder。它从 GGUF 读取每个 F32 gamma，在编译期
生成 symmetric INT8 常量，并把校准得到的输入、输出 scale 及模型 epsilon 固化到
64-byte NPU 参数记录。目标端只接收 INT8 activation，不执行浮点参数计算。绑定
校准后，全模型 45 个 RMSNorm 均成功生成：33 个 `[1,1024]`、6 个 `[16,64]`
Query Norm 和 6 个 `[8,64]` Key Norm，合计 276 条 NORM cmd128。

真实 `layer_0_mixer_norm` 使用 `blk.0.attn_norm.weight`，1024 宽度自动展开成 4 条
REDUCE0 和 4 条 OUTPUT 分片。确定性 INT8 输入经 CModel 验证 1,024/1,024 个输出
与参考量化结果一致，计数为 3,045 cycle；真实 gamma 最大量化绝对误差为
`0.004581227898597717`。该项关闭了真实 Norm 权重与静态 scale 的单算子接入缺口，
但尚未将 Norm 输出地址与相邻线性/残差算子拼接，也未完成 gamma INT8 对整模型
logit 的精度门禁。未修改 RTL，不计作面积或 100 MHz 时序优化。

### 2026-09-09：Q6 embedding 到首层 RMSNorm 的零 CPU 中转通路

新增 20 条 cmd128 的首段连续程序：原生 Q6 embedding Gather、两条 FP32 scale-MAC、
四条 256 元素 FP32→INT8 重量化，以及首层 RMSNorm 的八条分片命令。INT8 embedding
直接保留在 L1 并作为 Norm 输入，CPU 每 token 只写 4-byte token ID，不读取、不扫描、
不搬运 1,024 元素中间张量。真实 Q6 词条和 `blk.0.attn_norm.weight` 经 CModel 验证
1,024/1,024 个最终 INT8 输出一致，总计 5,059 cycle。

45 组编译期量化 gamma、QNorm 参数和 embedding 重量化参数合计 37,504 byte，被分配
到原权重镜像的 32 KiB 对齐空隙。91 个区间与 148 个权重 payload 全部无重叠，镜像
大小保持 265,502,720 byte；包含静态参数的新 SHA-256 为
`18081fc9692846f1ad9a7c7b50e5bbbba618476a3ebc4112eafb475c5444a70e`。manifest 对每
组参数记录窗口、偏移、scale、gamma 误差和内容哈希，目标端通过 NPU DMA 装载。
该项首次验证 LFM 实际相邻算子的零 Host 中转，尚未连接首层 ShortConv 投影与状态。
未修改 RTL，不计作面积或 100 MHz 时序优化。

### 2026-09-09：首层 Norm 到 ShortConv in-proj 的静态直连

LFM2 静态前端新增首层入口组合器和 `--first-layer-output` 正式导出选项，将已经验证的
Q6 embedding、INT8 重量化和首层 RMSNorm 直接接到真实
`blk.0.shortconv.in_proj.weight[1024,3072]`。Norm 输出与 Matrix A 共享编译器分配的
L1 地址，生成器会校验该输出的 INT8 scale 与 Q4_0 scale record 中折叠的 activation
scale 完全相同；不匹配时拒绝生成，避免静默数值错误。组合程序重新全局分配 command
ID，可由 Sequencer 连续执行。

实际校准计划导出 789 条 cmd128、12,624 byte，SHA-256 为
`32a9de4481b9ff8ce206b04bb2f414e3908ff1ac4e3db53984c521f3a9f5b3dc`。运行时 CPU 只写
4-byte token ID，两个算子边界的 CPU copy 均为 0 byte，也不执行向量或浮点运算。
CModel 使用真实 Q6 embedding、真实 gamma 和真实 Q4_0 投影权重，验证 3,072/3,072
个 FP32 输出逐位一致，计数为 746,569 cycle，即 100 MHz 下 7.46569 ms。该数据是
ordered 功能基线；尚未接入本层 ShortConv gate、卷积状态和 out-proj，因此
`whole_token_executable` 保持 false。本项未修改 RTL，不计作面积或时序优化。

### 2026-09-09：首层 ShortConv core、静态量化参数与常驻状态接通

LFM2 静态前端新增 `--first-shortconv-output`，把已验证的 Q6 embedding、首层
RMSNorm 和真实 Q4_0 `shortconv.in_proj` 继续连接到 B/C/x 三路 FP32→INT8、输入
门控、三行状态更新、真实 3-tap depthwise Conv、输出门控及最终 INT8 重量化。
`[4,3,256]` INT32 状态占 12,288 byte，首次 token 前清零一次；每轮末尾由 NPU DMA
把 `next_state` 写回同一 L1 常驻地址，运行期 CPU 仍只写 4-byte token ID，中间激活
和状态 CPU copy 均为 0 byte。

修复了此前真实卷积系数接入时未显式处理 gate 累加尺度的问题。编译器现在计算
`input_gate_accumulator_scale=in_proj_output_scale²`，在导出期乘入 FP32 tap，再把
GGUF 的逐通道相邻三 tap 重排为 `[4 tile,3 row,256 channel]`。10 个 ShortConv 层
共变换 122,880 byte 系数，并生成 1,920 byte 的三类重量化参数；新增参数全部写入
既有 32 KiB 对齐空隙，权重镜像保持 265,502,720 byte。最新镜像 SHA-256 为
`5ae647b06d25975c9cab8fecd1e81b1c7861087ae169cf80ef428d52564ff7c4`。

实际校准计划的连续程序共 889 条 cmd128、14,224 byte，DMA/Complex/Matrix/Vector
分别为 409/224/192/64 条，命令 SHA-256 为
`89e6b44c6a1ec1bdcfe43915eab3a7af58e4b7e7ae0618502d13ca1d8c488913`。CModel 使用
真实 Q6 embedding、真实 gamma、真实 Q4_0 投影、真实卷积系数和真实校准 scale，
验证 1,024/1,024 个 ShortConv 输出及 3,072/3,072 个状态字逐字节一致；计数为
762,775 cycle，即 100 MHz 下 7.62775 ms，比仅到 in-proj 的入口增加 16,206 cycle。
17 项 LFM 静态前端回归和 3 项校准/ShortConv 回归通过。当前程序仍止于首层
ShortConv core，`whole_token_executable` 与 `one_token_cmodel_validated` 继续保持
false；下一步连接 `shortconv.out_proj`、残差和首层 FFN。本项未修改 RTL，不计作
面积或 100 MHz 时序优化。

### 2026-09-09：首层 ShortConv out-proj 与 FP32 mixer residual 接通

首层连续程序继续接入真实 `blk.0.shortconv.out_proj.weight[1024,1024]`。ShortConv
core 的 1,024 元素 INT8 输出直接作为 Matrix A，Q4 out-proj 的 FP32 accumulator 与
一直保留在 L1 的原始 Q6 embedding FP32 值通过 4 条 `FP32_ADD` 做残差；随后 4 条
`FP32_REQUANTIZE` 将结果转换到 `layer_0_mixer_residual` 的编译期 INT8 scale，供后续
FFN Norm 直接读取。CPU 仍只写 4-byte token ID，out-proj、残差及重量化边界的 CPU
copy 均为 0 byte，且不执行浮点或向量运算。

组合程序为 1,155 条 cmd128、18,480 byte，DMA/Complex/Matrix/Vector 分别为
539/296/256/64 条。真实校准和真实 GGUF 权重的 CModel 门禁验证 1,024/1,024 个 FP32
residual、1,024/1,024 个 INT8 residual 以及 3,072/3,072 个 ShortConv 状态字全部
一致，计数为 1,010,582 cycle，即 100 MHz 下 10.10582 ms；相对止于 ShortConv core
的程序增加 247,807 cycle。

编译器为 10 个 ShortConv 层各生成一条额外 64-byte mixer residual 重量化记录，全部
继续占用卷积权重后的对齐空隙。ShortConv 静态参数合计由 1,920 byte 增至 2,560 byte，
权重镜像仍为 265,502,720 byte；最新 SHA-256 为
`8157e2a2dd181804a680bcded4a63d804993bf7fb6152ad4a7c0681165c1aafe`。正式 mixer
命令 SHA-256 为 `56ff6191f7fe7fe1ba062d2e26547d3803465b01d5f144904a24327d80d5ce1e`。
17 项 LFM 前端和 3 项校准/ShortConv 回归通过。当前程序止于首层 mixer residual，
尚未连接 FFN，故整 token 和单 token CModel 门禁仍为 false。本项未修改 RTL，不计作
面积或 100 MHz 时序优化。

### 2026-09-09：首层 mixer residual 到 FFN Norm 零中转连接

新增 `--first-ffn-norm-output`，把首层 mixer 的校准 INT8 residual 直接送入真实
`blk.0.ffn_norm.weight` RMSNorm。编译器复用已经写入权重镜像的 1,024-byte INT8
gamma 和 64-byte QNorm 参数，追加 2 条 DMA、4 条归约 NORM 和 4 条输出 NORM；
归一化结果保留在独立 L1 地址，后续 FFN gate/up 两个投影可以直接共享。CPU 不搬运
residual 或 Norm 输出，也不计算 scale。

首层入口至 FFN Norm 共 1,165 条 cmd128、18,640 byte，命令 SHA-256 为
`d5d22ee1f649c40529801126a412b219cc5189834913e7c02f2693c3a8411946`。真实 GGUF 与真实
校准 CModel 门禁验证 1,024/1,024 个 FFN Norm INT8 输出、1,024/1,024 个 mixer FP32
residual 和 3,072/3,072 个 ShortConv 状态字一致，计数为 1,012,798 cycle，即
100 MHz 下 10.12798 ms；相对 mixer residual 增加 2,216 cycle。权重镜像不变，仍
使用 SHA-256 `8157e2a2dd181804a680bcded4a63d804993bf7fb6152ad4a7c0681165c1aafe`。
当前仍未连接 FFN gate/up/SiLU/down，整 token 门禁保持 false。本项未修改 RTL，不计作
面积或时序优化。

### 2026-09-09：首个完整 LFM2 Transformer 层静态导出并通过 CModel

LFM2 静态前端新增 `--first-complete-layer-output`，在首层 FFN Norm 后继续连接真实
`blk.0.ffn_gate.weight[1024,4608]`、`blk.0.ffn_up.weight[1024,4608]`、量化 SiLU、
逐元素 INT8 乘法、`blk.0.ffn_down.weight[4608,1024]` 和最终 FP32 residual。gate/up
共享同一份 L1 Norm 输出，最终同时保留 FP32 residual 和供下一层消费的校准 INT8
结果；运行期 CPU 仍只写 4-byte token ID，中间 activation/state 的 CPU copy 为
0 byte，CPU 不执行模型向量或浮点运算。

编译器为每层生成 gate、up、SiLU、product 和 residual 五条 64-byte 静态量化记录，
16 层合计 5,120 byte，全部放入既有 32 KiB 对齐空隙。包含新参数的权重镜像仍为
265,502,720 byte，SHA-256 为
`a70cbcdd1c257f088493d6f521732e050649040ffb082e96a641ba6a09cca25a`。首个完整层程序
为 4,405 条 cmd128、70,480 byte，DMA/Complex/Matrix/Vector 分别为
1,957/1,280/960/208 条，命令 SHA-256 为
`3acbbd0b7fbb69882fe9619178e8f45512216c4b60babe8073961eae7d657730`。

真实 GGUF 权重和真实校准的 CModel 门禁逐字节验证 1,024/1,024 个最终 FP32
residual、1,024/1,024 个最终 INT8 residual 和 3,072/3,072 个 ShortConv 状态字；
计数为 4,346,903 cycle，即 100 MHz 下 43.46903 ms。该结果证明完整首层的数据流、
静态参数、三次 FFN Q4 投影和状态更新已闭环。全模型其余 15 层、LM Head 与 Argmax
尚未连接，因此 `whole_model_npu_program_emitted`、`one_token_cmodel_validated` 和
`one_token_soc_validated` 继续保持 false。本项未修改 RTL，不计作面积或时序优化。

### 2026-09-09：LFM2 全部 16 层 FFN 统一生成器通过门禁

将首层验证过的 FFN 数据流抽象为 `build_ffn_layer_kernel_document()`。生成器接收层号、
输入/输出 residual L1 地址和入口 weight window，自动选择该层 FFN Norm、gate、up、
SiLU、multiply、down 及 residual 的真实静态参数；权重跨 16 MiB 地址窗时显式生成
`SET_WEIGHT_WINDOW`，片段可恢复入口窗口后供整图继续拼接。运行时不计算 scale，
不搬运中间张量。

模型 16/16 个 FFN 层均成功汇编：每层 3,250～3,253 条 cmd128，其中固定计算部分为
DMA 1,418、Complex 984、Matrix 704、Vector 144 条，差异只来自 0～3 条窗口控制命令。
层 0 的独立 FFN 片段使用真实 mixer residual、GGUF 权重和静态校准参数通过 CModel，
1,024/1,024 个 FP32 和 INT8 输出逐字节一致；3,250 条命令计数为 3,336,321 cycle，
即 100 MHz 下 33.36321 ms。该项消除了 FFN 只能生成首层的结构性限制；ShortConv 与
Attention mixer 仍需同样改造成逐层组合器，整 token 门禁尚未关闭。本项未修改 RTL，
不计作面积或时序优化。

### 2026-09-09：10 个 LFM2 ShortConv mixer 统一生成与状态常驻

新增 `build_shortconv_mixer_layer_kernel_document()`，把 mixer RMSNorm、真实 Q4
in-proj、B/x gate、三行状态更新、真实三 tap depthwise Conv、C gate、Q4 out-proj
以及 FP32/INT8 residual 抽象为任意 ShortConv 层片段。10 个 ShortConv 层各占用
12,288 byte 独立常驻 L1 history，合计 122,880 byte；计算 scratch 由各层复用。
状态更新命令直接从本层常驻区读取并原址提交下一状态，不需要 CPU 或 DDR 搬运。

10/10 个真实 ShortConv mixer 均成功汇编，每层 1,145～1,147 条 cmd128，固定部分为
DMA 535、Complex 290、Matrix 256、Vector 64 条，差异来自权重窗口控制。层 0 独立
片段使用真实 embedding residual、GGUF 权重和静态量化参数通过 CModel：1,024/1,024
个 FP32 residual、1,024/1,024 个 INT8 residual 和 3,072/3,072 个持久状态字逐字节
一致；1,145 条命令计数为 1,007,739 cycle，即 100 MHz 下 10.07739 ms。下一步将
该片段与统一 FFN 片段拼成所有 ShortConv 完整层，再实现 Attention mixer。本项未修改
RTL，不计作面积或时序优化。

### 2026-09-09：10 个完整 ShortConv Transformer 层可统一生成

新增 `build_shortconv_layer_kernel_document()`，将逐层 ShortConv mixer 与统一 SwiGLU
FFN 直接拼接，并显式传递 mixer 最终 weight window、residual L1 地址和校准 scale。
输入 residual、mixer residual、最终 residual 均留在 L1；完整层内部不需要 Host 同步，
CPU copy 和 CPU vector math 均为 0。

模型的 10/10 个 ShortConv 完整层均成功汇编，每层 4,395～4,398 条 cmd128，固定部分
为 DMA 1,953、Complex 1,274、Matrix 960、Vector 208 条。层 0 独立片段以真实
embedding FP32/INT8 residual 为输入，使用真实 GGUF 权重和静态参数，CModel 验证
1,024/1,024 个最终 FP32 residual、1,024/1,024 个最终 INT8 residual 和
3,072/3,072 个 ShortConv 状态字逐字节一致；4,395 条命令计数为 4,344,060 cycle，
即 100 MHz 下 43.44060 ms。该片段比 token-ID 入口版本少 10 条 embedding 及重量化
命令。当前 ShortConv 完整层生成限制已消除，剩余主路径缺口为 6 个 Attention mixer、
末级 Norm、LM Head 和 Argmax。本项未修改 RTL，不计作面积或时序优化。

### 2026-09-09：6 个 LFM2 Attention 前半段静态化并通过真实 CModel

新增 `build_attention_front_kernel_document()`，将 Attention mixer RMSNorm、Q/K/V
原生 Q4 投影、Q/K 分 head RMSNorm、RoPE 和 K/V append 组成一条静态 cmd128 流。
编译器在权重对齐空隙内为每个 Attention 层放置 7 条量化参数记录，6 层共 2,688 byte；
同时按 layer、Q/K 和 position 预生成 split-half INT16 Q1.15 RoPE 系数。2K context
下原 K/V cache 为 12,582,912 byte，RoPE 表为 3,145,728 byte，整个 KV 区为
15,728,640 byte，运行期 CPU 只写共享的 4-byte position，不计算 `sin/cos`，也不
搬运 Q/K/V。

6/6 个 Attention 层均成功汇编，每层固定 575 条命令，其中 DMA 276、Complex 170、
Matrix 128、Control 1 条；结束 weight window 依次为 1/3/5/6/8/9。layer 2 使用真实
GGUF 权重、gamma、校准 scale 和 position=11 通过 CModel：Q=1,024、K/V=512 以及
两个 DDR KV record 全部逐字节一致，计数为 501,537 cycle，即 100 MHz 下
5.01537 ms。测试运行器还补上地址窗口控制命令的执行边界，避免在新窗口生效前预解码
后续 DMA。

生成的模型专属 token 输出循环继续执行逐 token 串口合同：每次 `run_token` 返回后，
非控制 token 的 ByteLevel 原始字节立即同步写入 UART，写完才启动下一 token；EOS
立即终止且不显示，最大缓存为一个 token。当前 Attention 片段止于 KV append，QK、
因果 Softmax、PV、output projection、末级 Norm、LM Head 和 Argmax 仍待接通；
`whole_model_npu_program_emitted`、`one_token_cmodel_validated` 和
`one_token_soc_validated` 保持 false。LFM 相关 21 项和编译器全套 356 项回归通过，
全套因环境缺少 TVM/TensorFlow 或 RTL 动态库跳过 42 项。本项未修改 RTL，不计作面积
或时序优化。

### 2026-09-09：LFM2 逐 token 串口输出接入 SoC platform

SoC platform 新增与生成器 `lfm2_350m_decode_write_byte_fn` 完全兼容的
`npu_soc_uart_write_byte()`。完整 LFM 裸机入口将其直接传给
`lfm2_350m_decode_generate_stream()`；每个非控制 token 返回后，生成循环立即查表，
同步写完该 token 的全部 UTF-8 字节，然后才允许开始下一 token。该路径不缓存整句，
不重新解码历史 token，EOS 不输出正文。现阶段完整 LFM `run_token` 尚未接通，QK、
Softmax、PV 和输出投影仍是首 token 仿真的剩余门禁。

### 2026-09-09：LFM2 短上下文 GQA QK/Softmax/PV 通过 CModel

新增 `build_attention_short_context_core_kernel_document()`，先对编译期固定的
1～16 个有效 token 生成完整 QK→量化 Softmax→PV 静态命令链。内核直接读取 KV DDR
中已经填充的 prefix，不生成因果 mask；每个 512-byte token record 由 DMA 提取 8 个
KV head，K 转置并排布为 Direct B，两个 Query head 共享同一个 K/V head。Query 与
概率向量均由 DMA 排成 M=1 紧凑 A，目标 CPU 不搬运张量、不执行向量计算。

6/6 个 Attention 层在 T=12 时均汇编为 230 条 cmd128，其中 DMA 101、Matrix 80、
Complex 48、Control 1 条。layer 2 使用真实校准得到的 score、Softmax 和 context
量化参数；测试让每个 token 的 K/V 相同，从而可同时验证 QK 各列相等、16 行量化
Softmax 概率一致、两个 Query head 正确共享同一 V head，并逐字节核对全部 1,024 个
INT8 context 输出。CModel 结果为 16,259 cycle，即 100 MHz 下 0.16259 ms。该实现
明确标记 `short_context_only`，不替代最终 2K/4K 分片设计；长上下文归约、output
projection 和 residual 未接通前，整 token 能力门禁继续保持 false。本项未修改 RTL，
不计作面积或时序优化。

### 2026-09-09：LFM2 Attention core 扩展到 4096-token 静态分片

新增 `build_attention_context_core_kernel_document()`，把短上下文验证过的 GQA
QK→量化 Softmax→PV 扩展到编译期固定的 1～4096 个有效 token。K/V 按连续
16-token、8,192-byte tile 从 DDR 读取，head 提取和 Direct panel 重排留在 L1；这样
DDR 读取仍覆盖完整 record，不产生 8 路跨 512-byte 的碎片流。Query 的 16 份紧凑 A
panel 只生成一次，score/probability 行按 16 byte 对齐。

Softmax 超过 256 元素时，每个 Query head 依次执行 `reduce0` 最大值、`reduce1`
指数和、`output` 三阶段有状态分片，最后一片由 FINAL 角色关闭状态。PV 为 16 个 Query
head 各保留 64 个 INT32 accumulator；第一个 K tile 覆盖写，后续 tile 使用 Direct
`accumulate_c` 继续累加，最终统一重量化为 1,024-byte INT8 context。目标 CPU 搬运
和向量计算均为 0。

layer 2、T=17 使用真实 score/Softmax/context 量化记录通过 CModel，两个 KV tile 的
408 条命令计数为 23,233 cycle；均匀 K/V 用例逐字节匹配全部 1,024 个 context 输出，
证明第二个 tile 确实进入 PV 累加。T=4096 最大门禁成功汇编 46,372 条 cmd128：DMA
21,011、Matrix 20,480、Complex 4,880、Control 1；每个 head 的 16+16+16 条 Softmax
分片角色序列完整。当前有效长度仍由编译器选择静态命令变体，output projection、
mixer residual、同层 FFN 和完整 token 尚待组合。本项未修改 RTL，不计作面积或
100 MHz 时序优化。

### 2026-09-09：LFM2 固定位置整 token 静态编排、L1 复用与窗口链

新增 `build_static_decode_dispatch_manifest()` 与
`build_static_decode_token_kernel_document()`。编排器以一个编译期固定的 `position` 生成
完整路径：Q6_K embedding、一个 DMA `FILL` position、16 个 Transformer 层、final
RMSNorm、原生 Q6_K LM Head 和分片 FP32 Argmax。`position` 在 embedding 的
`GATHER_ND` 已读取 token ID 后写入共享的 `KV_POSITION_L1`，因此 RoPE/KV append 不再
需要中间 Host 写入。

16 层 residual 使用 `embedding -> A -> B -> A ... -> B` 的固定 ping-pong；10 个
ShortConv history 从 `0x80000` 连续分配到 `0x9e000`，每项 12,288 byte，合计
122,880 byte，跨 token 保持在 L1。6 个 Attention 层均采用
`valid_tokens = position + 1`，其 K/V 仍留在 DDR 的编译期布局。第 15 层的 INT8
residual 位于 `0x6a400`，tail 直接读取该处，不经过 CPU 或 DDR 中转。为了避开常规
residual ping-pong 与长 Attention scratch，tail 将 logits 放在释放后的
`[0xc0000, 0x100000)`，将 16-byte 对齐的 next-token 标量放在 `0x9e000`。
tail 的 gamma/parameter/norm-output/compact-A/B/partial/scale 明确固定在已释放的
`[0x60000, 0x68000)` scratch arena（`0x60400/0x60800/0x60900/0x61000/0x62000/0x66000/
0x67000`）；组合器将全部地址显式传给 tail range checker，不依赖隐式默认值。

层间 weight window 不再强制恢复到 0。T=17 的实际链为
`0→0→1→2→2→3→4→4→5→6→6→7→8→8→9→10→10→15`（最后一跳为 LM Head tail）；
每层的 initial/final window 均记录在 manifest，Host 不重编程窗口。可选的
`restore_final_weight_window` 只在 Argmax 后追加一条 `SET_WEIGHT_WINDOW(0)`。

真实 32-token 校准计划的 position=16 变体成功汇编为 91,710 条 cmd128、1,467,360
byte：embedding 11、position 1、10 个 ShortConv 层 43,955、6 个 Attention 层
26,987、final tail 20,756 条。命令流含 `tail_static_weight_patches`，由公共权重导出器
在导出期按 global offset 写入一次；整 token composer 只记录该 metadata，绝不在运行期
写权重。CPU 的语义标量流量为 8 byte/token：开始前经 Host-L1 window 写 4-byte token
ID 到 `EMBED_INDEX_L1`，sequencer 完成后从 `0x9e000` 读 4-byte next token；bulk copy、
CPU vector math、CPU float math 均为 0。

新增 `write_static_decode_token_image()`，把固定位置的整 token document 汇编并原子写为
cmd128 镜像，artifact 记录 command count、镜像字节数、SHA-256、tail L1 layout、Host-L1
标量 ABI 和扁平 `static_weight_patches`。该 writer 仍只导出 patch metadata，明确标记
`static_weight_patches_applied=false`；公共 weight exporter 在部署前统一应用一次，避免
composer、镜像 writer 与权重导出器重复写入。同一位置的 manifest 则以
`stages[stage=final_token_tail].static_weight_patches` 为 canonical patch source，顶层
`metadata.tail_static_weight_patches` 仅作一致性审计镜像。

该结果仅证明**单个固定位置**的整 token command image 可生成和汇编，不代表可将
4096 个长度变体全部常驻部署。实测 T=1/T=2048/T=4096 的图像分别为
1,450,592/3,656,096/5,880,224 byte（90,662/228,506/367,514 条命令）；仅按最小图像
重复 4096 份也需约 5.94 GiB，按最大图像重复则约 24.08 GiB，实际逐 T 集合仍是多 GiB。
因此 manifest 明确标记 `variant_strategy=single_fixed_position` 和
`persistent_long_context_deployment_ready=false`。长期会话需要 NPU 动态长度/掩码语义
或有限 bucket 变体，不能把本固定位置结果误作完整部署验证。本项未修改 RTL，不计作
面积或 100 MHz 时序优化。

### 2026-09-09：LFM2 Attention mixer 与完整 Attention 层静态组合

新增 `build_attention_mixer_layer_kernel_document()` 和
`build_attention_layer_kernel_document()`。前者顺序连接 Attention front、1～4096 token
分片 QK/Softmax/PV、真实 Q4 `attn_output` 投影、FP32 residual add 及 INT8 requant；
后者继续拼接同层已验证的 SwiGLU FFN。四个 residual L1 区由调用者/编译器给出，组合器
检查 16-byte 对齐、L1 边界、相互不重叠和不侵入 `0xA0000..0xC0000` 长 Attention
score/probability arena；恢复 weight window 时在 FFN 结束后显式恢复，不会把中间窗口
误作为调用者入口。

6 个 Attention 层在 T=17 时均能生成完整层程序，cmd128 数量为
4,501/4,501/4,501/4,501/4,504/4,505，CPU 搬运、中间 CPU copy 和 CPU vector math
metadata 均为 0。layer 2 mixer 使用真实 GGUF Q4 Q/K/V/O 权重、真实静态 Norm/Attention
参数、32-token KV/RoPE 初始镜像和 position=16 在 CModel 成功执行 1,248 条 cmd128，
FP32 与 INT8 residual 均被更新，计数 772,575 cycle，即 100 MHz 下 7.72575 ms。
front 与 tiled core 保留独立逐字节数值参考；本门禁验证完整 mixer 的窗口、数据流和
执行连通性。整 token 仍缺全模型 Sequencer、final RMSNorm、Q6_K LM Head、Argmax 及
SoC 输出验证。本项未修改 RTL，不计作面积或时序优化。

### 2026-09-09：LFM2 Final RMSNorm、Q6_K LM Head 与 Argmax 硬件化

新增独立的 `lfm2_final_token.py` 末端构建器，将最后一层 INT8 residual 接至 Final
RMSNorm、4 条 DMA `SPLIT`、原生 Q6_K `token_embd.weight` 词表投影和分片 raw-FP32
Argmax。W6A8 的 M=1 compact-A 按每 4 个 activation 占 8 byte 分配，hidden=1024 时
实际检查 2,048 byte，不再按普通 1,024-byte 向量漏检 L1 重叠。65,536 词表使用 4,096
条 Direct GEMM、8,192 条 FP32_REDUCE_MAC 和 256 条 Argmax slice，CPU 不读取 logits，
不执行向量或浮点计算。

真实校准中 Final Norm 输出 scale `0.4505495727` 与 LM Head 输入 scale
`0.0977047905` 不同。编译器在 Final Norm 常量后的既有对齐空隙生成 64-byte QNorm
补丁（全局 offset `181572672`、window 10），由权重导出阶段写入；运行期没有 scale
变换。真实 GGUF 组装为 20,758 条 cmd128、332,128 byte：Final Norm 10、compact-A DMA
4、LM Head 20,486、Argmax 256。256 hidden/16 vocab 的原生 Q6_K toy 流在 CModel 完整
执行并返回 token 15；真实模型的 cmd128 结构门禁验证 4,096 条 `b_q6` Matrix 与 256 条
FP32 Argmax。该尾部尚待接入 16 层完整 token 程序后做真实第一 token CModel/SoC 验证。
本项未修改 RTL，不计作面积或时序优化。

### 2026-09-09：L1BUF 标量 token 交接纳入驱动 ABI

LFM 静态 decode 程序不需要把最终 token 经 DDR 回写，也不允许 CPU 读取 logits。
NPU AXI Slave 已有 `0x100000..0x1fffff` L1BUF 主机窗口，现由驱动显式公开
`NPU_DRV_REG_L1_HOST_ACCESS_ENABLE`、`npu_drv_l1_host_access_enable()`、
`npu_drv_l1_read64()` 与 `npu_drv_l1_write64()`。接口仅接受 8-byte 对齐的 64-bit
访问，调用方必须在 Sequencer 完成、NPU 空闲时使用。

完整 decode 的 CPU/NPU 边界因此收敛为每 token 两个标量：写入 4-byte 当前 token ID
到编译期固定 L1 地址，读取 4-byte Argmax 后的下一个 token ID；模型张量、权重、KV、
中间结果和 logits 均不经过此接口。驱动单元测试覆盖 CSR 使能、窗口读写、未对齐与越界
拒绝，`make -C driver test` 通过。本项只复用已有 AXI/L1 窗口，不修改 RTL，不计作面积
或时序优化。

### 2026-09-09：LFM2 Final Norm 静态 QNorm 补丁接入通用权重导出

`write_external_weight_image()` 现会在校准已绑定时延迟调用 Final-token tail builder，
从 `metadata.static_weight_patches` 取出 Final Norm→Q6_K LM Head 的静态 QNorm record，
并在编译期直接 seek/write 到 resident weight image。导出器先生成普通 RMSNorm 静态参数，
使 Final Norm 的量化 gamma scale 已固定；随后把本模型所需的 64-byte record 写到
`0x0ad29440`（window 10）。整个过程以流式文件写入完成，不构造整张约 265 MiB 权重镜像
的 bytearray，也不向生成的 C/裸机运行时加入参数计算、张量复制或浮点工作。

为与完整 decode 组合器一致，导出 API 可接收 `program_document`。它会从组合 document、
dispatch manifest 的 `metadata.tail_static_weight_patches` 和
`stage == "final_token_tail"` 中收集补丁；重复内容只应用一次，任意字节或 metadata
不一致立即拒绝，不会悄悄用默认 L1 地址重建末端。写入前严格验证校准边界 scale、64-byte
对齐空隙、全局 offset/window 对应关系、byte list、SHA-256、镜像边界和与其他静态参数的
非重叠。运行时只允许标量 token 交接，bulk/intermediate CPU copy、CPU vector math 与
CPU 浮点 math 均为 0。

新增 two-tensor toy/monkeypatch 门禁，覆盖直接 tail、嵌套完整程序的相同副本、冲突副本
和损坏 checksum；无需每次重写真实权重镜像。真实 GGUF/calibration 也只生成静态参数和
tail metadata，确认输出一条 64-byte patch。本项未修改 RTL，不计作面积或时序优化。
### 2026-09-09：LFM2 静态片段 2 token/s 严格周期预算

以真实 GGUF/校准参数导出的 ShortConv、Attention、末级 RMSNorm、Q6_K LM Head 和
Argmax 静态 cmd128 片段，已在参考 CModel（1 MiB L1、16 bank、两周期 L1）逐段复跑。
4K context 的自包含组件保守和为 367,525 条命令、129,471,829 cycle，即 100 MHz 下
0.772 token/s；2K 为 228,517 条、114,389,077 cycle。该 CModel 只使用理想 8 byte/cycle
DMA 与固定事务延迟，未接入 SoC DDR 仲裁和时序，因而不是 SoC 端到端结果，但已严格证明
现有 ordered 的 DMA→Matrix→Complex 拼接无法满足 ≤50,000,000-cycle/token 的 2 token/s
要求。

4K 组件的 task active 周期归因显示 DMA 为 123,405,828、Matrix 为 567,808、Complex
为 5,062,904、Vector 为 67,712 cycle；再加每条命令的准入周期后正好恢复总数。关键
并非削减 Matrix MAC，而是让 DMA、Matrix 与 Complex 对 K tile、权重 block 和 partial
FIFO 流水重叠。原生 Q4_0/Q6_K、4K KV 和当前 5,880,400-byte program image 在
640 MB/s 下的纯传输下界为 38,746,493 cycle；加 2.4M 收尾目标为 41,146,493 cycle，
仍可达到 2.430 token/s。最先的门禁是将 4K Attention core 从 5,028,549 压入每层
655,360-cycle K/V 读取窗口，再将 LM Head 从 31,322,132 压入 8,601,600-cycle 原生
Q6 读取窗口。详细的实测、下界和不可相加的收敛差额记录在
[LFM2.5-350M_2token性能预算.md](LFM2.5-350M_2token性能预算.md)。本项未修改 RTL，
不计作面积或时序优化。

### 2026-09-09：LFM2 ShortConv 持久 L1 状态改由一次性 NPU 程序初始化

完整静态 decode 的十个 ShortConv history 共占 122,880 byte，位于编译器在 manifest 中
列出的十个独立 L1 范围 `0x80000..0x9e000`。此前每层片段已经把 history 标记为跨 token
持久，但新 session 的零值来源未形成可部署指令镜像；现在新增
`build_static_decode_state_init_kernel_document()` 与
`write_static_decode_state_init_image()`，生成
`lfm2_static_decode_state_init_cmd128_v1`。程序为每一项 manifest
`persistent_state.shortconv` 范围单独发出一条有序 INT8 `DMA FILL(0)`，而不把当前连续
区间合并为一个大清零命令。这样未来 L1 分配在两项 state 间留下保留区时，初始化程序仍只会
写入 manifest 明确声明的 state 范围。

init artifact 固定包含 `file`、`command_count`、`bytes`/`command_bytes` 与 `sha256`，便于
SoC packager 直接装载。dispatch manifest 和 token artifact 都以
`shortconv_l1_state_init_required=true` 明确要求：runtime 必须在 fresh decode session 的
第一次 `run_token` 前启动该独立镜像一次；它不能被拼入每 token command image，也不能在
token 间再次运行。相应的 `shortconv_l1_state_init_artifact` 引用在镜像尚未写出时保留格式和
required 标志，写出后携带具体文件、命令数、长度和 SHA-256；ShortConv history 随后的所有
`run_token` 调用均保留在 L1。

初始化不使用 CPU `memset`、Host-L1 bulk window 或 CPU tensor copy。真实 32-token 校准
plan 的 state-init image 为 10 条 cmd128、160 byte、SHA-256
`6d982bef5c969b1111e53d939e0925b3ba357d34411a922dd34e744d293e9eb4`。CModel 在整块 1 MiB
L1 预填 `0xa5` 后执行该 image，验证 122,880 byte history 全部为零，而其余 925,696 byte
哨兵完全不变；耗时 30,780 cycle（100 MHz 下 0.30780 ms）。这只是新会话一次性成本，
不计入稳态每 token 的 2 token/s 周期预算。本项未修改 RTL，不计作面积或时序优化。


### 2026-09-09：LFM2 固定位置 Static Decode 的 SoC 裸机标量运行 ABI

新增独立的 `lfm2_soc_decode_runner.py` 与 `soc/sw/apps/lfm2_decode`，不修改
`lfm2_static_frontend.py`。生成器直接消费完整 export plan 中的
`static_decode_token_artifact`/`deployment_artifacts.command` 或扁平 cmd128 artifact，严格
核对 `command_count`、`bytes`/`command_bytes`、`host_l1_scalar_interface`、
`next_token_l1_addr`、固定位置标志和 CPU 数据面 metadata。若 artifact 不是 4-byte token
输入 + 4-byte Argmax 输出、包含 CPU 大张量 copy/vector/float，或者 ShortConv state init 缺失，
生成阶段立即拒绝。

DDR package ABI 将 `input`（embedding）、`weight`、`work`、`output`、`kv` 的物理地址、
完整 `artifact_bytes`、固定 `aref_window_bytes=16 MiB` 和
`static_aref_base_ref=0` 分开记录。原生 Q6 embedding 可由 `GATHER_ND` 的动态 token index
访问超过 16 MiB 的行，静态 AREF reference 仍固定为 0，绝不因动态寻址被重新映射。command、
state-init、tokenizer 也分别带物理 DDR 地址；裸机 ELF 仅携带这些标量描述符，不嵌入 cmd128、
权重、embedding、KV/RoPE、tokenizer 或 workspace payload。

生成的 RV64 runner 调用 `npu_driver` soft reset、写入五个 global DDR base、启动 core，并在
首次 token 前仅启动一次 NPU 的 ShortConv L1 zero-init program。每个 token 只在 Sequencer
空闲时经 Host-L1 窗口写一个 64-bit bus word 的低 4-byte input token、`launch/wait`，再读
一个 64-bit bus word 的低 4-byte Argmax token；CPU 语义数据量为 8 byte/token，CPU tensor
搬运、CPU 向量计算和 CPU 浮点计算均为 0。生成的 `lfm2_350m_decode_generate_stream()` 回调
在读回 token 后立刻按 DDR-mapped tokenizer 向 UART 写字节，保证串口连续输出体验。

实际 T=17 package 已用真实文件生成 layout：cmd128 为 91,710 条/1,467,360 byte，embedding
134,217,728 byte，weight 265,502,720 byte，KV/RoPE 245,760 byte，tokenizer 1,445,911 byte，
一次性 state-init 为 10 条/160 byte。通过 `gcc_open` 的 `rv64im_zicsr -O3` 裸机构建成功，
ELF 为 text 9,440 byte、data 0、bss 8,320 byte，并成功转换 ITCM/DTCM image。host 合约测试
覆盖 Composer metadata aliases、16 MiB window 与 128 MiB embedding 的分离、非零 AREF ref
拒绝、CPU memset 拒绝、固定位置多 token 拒绝、生成 C 的语法，以及假 MMIO 中“一次 init
program + 一次 decode program、每 token 恰好一写一读 L1 标量”的行为。

当前 artifact 仍是 `fixed_position=true`、`valid_tokens=17` 的单 token 变体，package 强制
`maximum_new_tokens=1`。position 大于 0 时还必须装入与该 position 一致的预填 KV；当前零
KV/RoPE 文件只适合结构性 smoke。因而本项完成了可编译、可装载的 SoC 裸机 ABI 与数据路径，
尚不构成完整多轮聊天或 RTL SoC end-to-end 通过结论。本项不修改 RTL，不计作面积或 100 MHz
时序优化。

### 2026-09-09：LFM2 完整静态 decode 的 CModel 执行门禁

新增 `compiler/tests/lfm2_static_decode_cmodel_runner.c`。该执行器不把 cmd128 的成功
汇编误作运行通过：它将原生 Q6_K embedding、外部 packed weight 和 KV backing store
分别映射到 relocatable GADDR 的 `input/weight/kv` 根；每条指令都由 CModel 接收、运行、
查询并确认 `NPU_STATUS_SUCCESS`。最终还要求所有 accepted task 均成功、没有 failed task、
模型空闲，并确认 Argmax 在 artifact 宣告的 Host-L1 地址覆盖 sentinel，产生
`[0, vocab_size)` 内的标量 token。

`SET_WEIGHT_WINDOW` 和 `SET_KV_WINDOW` 不能与其后的命令同批提交：inline address 会在
submit 时解析，提前提交会错误保留旧 root。执行器因此在这两条控制指令前后强制
submit/run/query 边界；普通指令最多按 32-entry task table 成批提交，每批逐一 acknowledge
后才能让 compiler-managed 的 10-bit command ID 复用。轻量 CModel 门禁已经实际执行
1,028 条指令，覆盖两个窗口控制、1,025 次 NOP 及 command-ID `0..1023→0` 回绕，输出为
有效 token 0。

完整门禁以真实 GGUF、真实 calibration、context=32、position=16 生成 91,710 条
cmd128，并由公共 weight exporter 应用 Final QNorm patch、零初始化确定性的 KV backing
store 后逐条执行。它是长时验证，默认不在常规单测中静默跳过为“已通过”；显式执行命令为：

```sh
NPU_RUN_LFM2_STATIC_DECODE_CMODEL=1 \\
  PYTHONPATH=compiler/tvm_backend:compiler/traditional \\
  python3 -m unittest \\
  compiler.tests.test_lfm2_static_decode_cmodel.LFM2StaticDecodeCModelRunnerTests.test_real_context32_static_decode_executes_every_command -v
```

本次提交时真实 16-layer CModel run 正在执行，结果将在其完成后单独记录；在该 run 返回
PASS 前，完整 token 的 CModel 执行状态保持为 **pending**。本项未修改 RTL，不计作面积或
时序优化。

### 2026-09-09：LFM2 完整静态 decode CModel 首次实际执行通过

上述 pending run 已完成：使用真实 `LFM2.5-350M-QAD-Q4_0.gguf`、真实 calibration、
公共导出器写入 Final QNorm patch 的 265 MiB weight image、134 MiB 原生 Q6_K embedding
image，以及确定性全零的 context=32 KV backing store，固定 position=16 的完整 cmd128
程序在 CModel 实际执行了 **91,710/91,710** 条指令。runner 对每个 task 查询并 acknowledge，
要求 `accepted == task_success == 91,710`、`task_failed == 0`、模型 idle，随后从
`0x9e000` 检查 Argmax scalar 已覆盖 sentinel 且落在词表范围内；所有条件成立。
最终版本的可复核输出为 `token=1463`、`batches=2886`、`weight_windows=15`、
`kv_windows=0`、`isolated_windows=15`；任一 task 出现 submit/run/query status 或 fault
都会使 runner 失败，因此这也是本次无 fault 的证据。

此次 reference CModel 的 token 程序总计 **99,440,212 cycle**。在仅作换算的 100 MHz
条件下为 **0.99440212 s/token、1.005629 token/s**，因此它是整条静态命令、GADDR window、
Q4/Q6 数据路径和标量 handoff 首次真实闭环的功能证据，同时也再次证明当前全 ordered
调度离 2 token/s 的 50M-cycle 预算尚有约 49.44M cycle 差距。这个 context=32 run 使用
零初始化 KV，验证的是 storage/Scatter/Gather 命令语义，不代表已有完整聊天前缀的数值质量。
预算中的 4K `129,471,829 cycle / 0.772 token/s` 是 367,525 条自包含片段在
`valid_tokens=4096` 下的串行和；这里是 91,710 条连续完整图在 `valid_tokens=17` 下的
实测。二者工作负载和 stage 边界不同，不能由 1.006 token/s 线性外推 4K，但两者都明确
未达到 2 token/s。完整日志位于
`.work/logs/lfm2_static_decode_cmodel_20260909_final.log`。本项未修改 RTL，不计作面积或
时序优化。
