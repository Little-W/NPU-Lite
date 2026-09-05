# NPU 面积优化日志

## 记录规则

全核验收器件为 `xc7a200tfbg484-3`，时钟周期 10 ns，clock uncertainty 0.2 ns，I/O delay 1 ns。2026-09-05 按最新目标改为 Slice LUT < 40,000，模块预算 37,500 LUT，加 2,000 LUT 整合余量后为 39,500 LUT，另留 500 LUT 验收间隔。保留 16×16 物理 PE、现有 INT8/INT16 吞吐、字节对齐 INT4、1 MiB 16-bank 1R1W L1BUF 和全部指令功能；Matrix PE 和 Vector 模型计算乘法不使用 DSP，Complex 的大位宽乘法允许映射 DSP。矩阵乘法共用 PE，非矩阵额外操作可使用专用硬件。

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

## 已测候选，尚待独立提交

下项同口径面积收益已有报告；当前拆分源码与测量快照已核查对应，独立 RTL 提交尚待整理。它不计入已提交版本的全核资源。

| 日期 | 提交/快照 | 综合范围 | 修改前 LUT | 修改后 LUT | LUT 变化 | FF | DSP | WNS/ns | 验证与说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-09-05 | 待提交候选 | Task Scheduler OOC | 13,527 | 13,412 | -115 (-0.85%) | 6,404 | 4 | +0.152 | 删除共享 inline decoder 后冗余的 2,048-bit 全宽 descriptor 暂存级；第二阶段直接写所选引擎的紧凑 descriptor 队列，第三阶段发布 valid，保留原三阶段延迟、16 task slots、255 events、接口和吞吐。FF 从 6,979 降到 6,404，2 RAMB36 + 5 RAMB18 不变；WNS 从 -0.048 ns 改善到 +0.152 ns，TNS 从 -0.480 ns 改善到 0。`control-test` 全部通过；基线与结果目录分别为 `.work/scheduler_area_agent_20260905_baseline`、`.work/scheduler_area_agent_20260905_candidate1`，结构化结果见 `docs/performance/npu_scheduler_descriptor_pipeline_area_20260905.json`。DRC 与基线相同。 |

单 PE OOC 只用于比较单 PE 实现。按当前 603 LUT 和 256 个 PE 线性估算约为 154,368 LUT；这不是数学下限，实际整阵列会因共享控制和跨层优化而变化。现有结果没有证明 40,000 LUT 全核目标可达，不能把 PE 共享和外围压缩的预计收益提前计入；后续必须继续改造 PE 映射结构，并用真实 16×16 阵列和全核综合复核。

## 方案与证据口径更新

2026-09-05 更新 [资源面积分析与压缩](资源面积分析与压缩.md) 及对应 JSON：模块预算为 Matrix/Vector 16,500、L1 外围 5,000、Complex 7,000、Scheduler 3,000、DMA 3,000、AXI/互连 1,800、Command/系统控制 1,200 LUT。单列整合余量，消除旧方案重复记账；新增 Scheduler 的 RAM/FIFO 分层、矩阵 PE 共享与专用后处理边界、Complex DSP 流水及 DMA 验证要求。预算和历史全核、当前候选的局部实测分别标识；这次文档更新不代表新增面积收益。后续 SoC 集成与部署测试仍以全核面积和时序先通过为前置条件。

同日补入真实 16×16 PE 共享前基线 `.work/complex_area_p1_ooc/run_true_baseline/`：Matrix/Vector 142,035 LUT、38,734 FF、4 RAMB36、9 DSP；其中 PE 阵列层次 120,938 LUT、0 DSP，旧独立 Matrix MAC 242 LUT。OOC WNS -1.363 ns、TNS -63.166 ns、127 setup 违例端点，且存在器件 LUT 超限 DRC `UTLZ-1`。该运行无全核 I/O delay，不是全核验收；共享候选的成对结果尚待完成。仅恢复旧 context 导致 MAC 无负载裁剪的早期试跑已作废。
