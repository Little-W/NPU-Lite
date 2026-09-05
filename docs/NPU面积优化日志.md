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
| 2026-09-06 | 本提交 | Matrix/Vector Engine OOC | 141,586 | 139,395 | -2,191 (-1.55%) | 38,120 | 9 | -1.347 | 删除 4-bit 基础乘法器上的强制资源映射属性，把映射选择交给综合器；未增加任何面向资源类型命名的模块或包装层。FF 减少 345，4 RAMB36 和 9 DSP 不变，完整 PE 阵列仍为 118,723 LUT、29,093 FF、0 DSP。基线和候选都施加 10 ns 时钟、0.2 ns uncertainty、1 ns I/O delay；WNS 均为 -1.347 ns，TNS 从 -54.798 ns 改善到 -54.650 ns，setup 违例端点均为 122，hold 均为 -0.010 ns/33 个端点。`base-mul` 穷举、完整 16×16 PE、Direct INT4/INT8/INT16、Matrix M=1/local psum/requant、Matrix/Vector 并发及 Vector 回归通过；INT8 K=1024 保持 256 个计算周期。冻结候选和报告位于 `.work/matrix_auto_dsp_20260905/candidate_source/`、`.work/matrix_auto_dsp_20260905/baseline_io_normalized/` 和 `.work/matrix_auto_dsp_20260905/candidate_run/`。`synth_design`、`opt_design` 及全部资源/时序/DRC 报告均已完成；运行脚本仅在报告完成后的可选 primitive 计数命令因 Tcl 引号错误退出。候选仍有面积超限 `UTLZ-1`，当前负 WNS 也尚未达到最终 100 MHz 验收。 |

上表中 2026-09-05 的 Direct PE 和 Direct Array INT4 回归沿用了当时“每个 INT4 占一个符号扩展字节”的实现，只能证明对应提交没有破坏当时语义，不能证明当前要求的 packed INT4 或 819.2 GOPS 峰值。恢复后的规范为低半字节保存偶数下标、高半字节保存奇数下标；奇数元素个数只在最后一个字节补齐未用半字节，不增加半字节起始地址字段。

## 功能恢复与微架构筛选

| 日期 | 提交/快照 | 综合范围 | LUT | FF | CARRY4 | WNS/ns | 结论 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 2026-09-06 | 本提交 | 16 个 64-bit 分段加法器 OOC | 1,072 | 3,104 | 256 | +6.331 | 为共享 64-bit 进位链加入 INT4 的 4×16-bit 分段；INT8 为 2×32-bit，INT16 为 1×64-bit。相同正式 RTL 基线为 1,072 LUT、3,104 FF、256 CARRY4、WNS +6.275 ns，因此恢复 INT4 没有增加 LUT/FF/CARRY4，WNS 改善 0.056 ns。40 万组随机向量及边界向量通过。显式三套分片表达式为 4,096 LUT、WNS +6.254 ns；逐 4-bit 手工串联为 1,584 LUT、WNS -4.352 ns，均淘汰。证据位于 `.work/matrix_segmented_adder_eval_20260906/`。该结果是算术构件筛选，尚未表示 Direct PE 已迁移到四个 INT4 累加 lane。 |

## 已测候选，尚待独立提交

下项同口径面积收益已有报告；当前拆分源码与测量快照已核查对应，独立 RTL 提交尚待整理。它不计入已提交版本的全核资源。

| 日期 | 提交/快照 | 综合范围 | 修改前 LUT | 修改后 LUT | LUT 变化 | FF | DSP | WNS/ns | 验证与说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-09-05 | 待提交候选 | Task Scheduler OOC | 13,527 | 13,412 | -115 (-0.85%) | 6,404 | 4 | +0.152 | 删除共享 inline decoder 后冗余的 2,048-bit 全宽 descriptor 暂存级；第二阶段直接写所选引擎的紧凑 descriptor 队列，第三阶段发布 valid，保留原三阶段延迟、16 task slots、255 events、接口和吞吐。FF 从 6,979 降到 6,404，2 RAMB36 + 5 RAMB18 不变；WNS 从 -0.048 ns 改善到 +0.152 ns，TNS 从 -0.480 ns 改善到 0。`control-test` 全部通过；基线与结果目录分别为 `.work/scheduler_area_agent_20260905_baseline`、`.work/scheduler_area_agent_20260905_candidate1`，结构化结果见 `docs/performance/npu_scheduler_descriptor_pipeline_area_20260905.json`。DRC 与基线相同。 |

单 PE OOC 只用于比较单 PE 实现。按旧无 DSP 603 LUT 和 256 个 PE 线性估算约为 154,368 LUT；这不是数学下限，实际整阵列会因共享控制、DSP 映射和跨层优化而变化。现有结果没有证明 45,000 LUT 全核目标可达，不能把 PE 共享和外围压缩的预计收益提前计入；后续必须用真实 16×16 自动映射阵列和全核综合复核。

## 方案与证据口径更新

2026-09-05 更新 [资源面积分析与压缩](资源面积分析与压缩.md) 及对应 JSON：最新模块预算为 Matrix/Vector 25,000、L1 外围 4,000、Complex 5,000、Scheduler 3,000、DMA 3,000、AXI/互连 1,500、Command/系统控制 1,000 LUT，合计 42,500 LUT；另列 2,000 LUT 整合余量，计划总量 44,500 LUT。Matrix/Vector 取消强制无 DSP 属性，允许综合器自动映射；预算和历史全核、当前候选的局部实测分别标识，这次目标更新不代表新增面积收益。后续 SoC 集成与部署测试仍以全核面积和时序先通过为前置条件。

同日补入真实 16×16 PE 共享前基线 `.work/complex_area_p1_ooc/run_true_baseline/`：Matrix/Vector 142,035 LUT、38,734 FF、4 RAMB36、9 DSP；其中 PE 阵列层次 120,938 LUT、0 DSP，旧独立 Matrix MAC 242 LUT。OOC WNS -1.363 ns、TNS -63.166 ns、127 setup 违例端点，且存在器件 LUT 超限 DRC `UTLZ-1`。共享候选 `.work/complex_area_p1_ooc/run_candidate/` 为 141,586 LUT、38,465 FF、4 RAMB36、9 DSP，WNS -1.363 ns、TNS -56.750 ns；PE 阵列仍占 120,944 LUT，因此这次 449 LUT 净减只证明计算后端统一本身为正向修改，不能解决新的 45,000 LUT 全核目标。两次运行均无全核 I/O delay，不是全核验收。仅恢复旧 context 导致 MAC 无负载裁剪的早期试跑已作废。
