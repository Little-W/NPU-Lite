# NPU 面积优化日志

## 记录规则

全核验收器件为 `xc7a200tfbg484-3`，时钟周期 10 ns，clock uncertainty 0.2 ns，I/O delay 1 ns。总目标为 Slice LUT < 35,000，内部设计预算为 33,000 LUT。保留 16×16 物理 PE、现有 INT8/INT16 吞吐、字节对齐 INT4、1 MiB 16-bank 1R1W L1BUF 和全部指令功能；计算通路 DSP 目标为 0。

每项面积修改先运行功能回归，再以修改前后的同一顶层、同一参数、同一约束和同一 Vivado 版本做 OOC 或全核综合。只有 LUT 减少、功能与性能约束不退化的修改才记为正向优化并单独提交。日志记录提交、源码清单、综合目录、LUT/FF/BRAM/DSP、WNS、周期检查和警告变化；OOC 结果不能代替全核结果。

## 基线

| 日期 | 提交/快照 | 综合范围 | LUT | FF | RAMB36 | RAMB18 | DSP | WNS/ns | 说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-09-05 | `.work/vivado_split_round_final_20260905/rtl_snapshot` | 全核 | 121,878 | 47,700 | 263 | 4 | 730 | -0.014 | INT4 恢复、无 DSP 阵列和最新 L1 队列压缩之前的可追溯基线 |

## 正向优化记录

| 日期 | 提交/快照 | 综合范围 | 修改前 LUT | 修改后 LUT | LUT 变化 | FF | DSP | WNS/ns | 验证与说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-09-05 | 本条对应提交 | 单个流水线 Direct PE OOC | 660 | 635 | -25 (-3.79%) | 115 | 0 | +4.288 | 把 4×4 绝对值移位加法改为无符号 LUT 乘法核加二补码符号修正；`base-mul` 穷举 4×4/8×8、`outer-pe` 16×16 阵列及 Vector fast/serial 回归通过；目录 `.work/outer_pe_probe_unsigned4_correction_20260905_1`。INT4/INT8 每 PE 每步仍完成 4 个乘积，INT16 每 PE 每步完成 1 个乘积。 |
| 2026-09-05 | 本条对应提交 | 单个流水线 Direct PE OOC | 635 | 624 | -11 (-1.73%) | 115 | 0 | +4.288 | 4 位操作数按符号模式扩展为 5 位后直接进入 LUT 乘法器，消除每个 4×4 单元的两条显式二补码修正链；`base-mul` 穷举 4×4/8×8、`outer-pe` 256 PE 阵列、Direct Array INT4/INT8/INT16 回归通过，K=1024 仍为 256 个计算周期；目录 `.work/outer_pe_probe_signed5_mul_20260905_1`。 |
| 2026-09-05 | 本条对应提交 | 单个流水线 Direct PE OOC | 624 | 608 | -16 (-2.56%) | 115 | 0 | +4.288 | 固定 unsigned×unsigned 和 signed×signed 的 4×4 实例分别使用原生 4 位表达式，混合或运行时符号模式继续使用 5 位扩展，避免常量符号位仍扩大乘法器；4×4/8×8 穷举、256 PE 阵列及 Direct Array 三种 dtype 回归通过；目录 `.work/outer_pe_probe_specialized_mul4_20260905_1`。 |
| 2026-09-05 | 本条对应提交 | 单个流水线 Direct PE OOC | 608 | 603 | -5 (-0.82%) | 115 | 0 | +3.866 | INT4/INT8 点积与 INT16 高位重组复用交叉项后的末级 24-bit 加法器，按 dtype 只选择两个外项；256 PE 阵列及 Direct Array 三种 dtype 回归通过，K=1024 保持 256 个计算周期，编译无诊断；目录 `.work/outer_pe_probe_shared_final_adder_20260905_1`。 |
| 2026-09-05 | 本条对应提交 | Direct Datapath 前端 OOC，PE 阵列黑盒隔离 | 2,334 | 1,626 | -708 (-30.33%) | 1,024 | 0 | — | 将 A/B 的 16-bit 分元素缓存及 dtype 输出重排改成阵列实际消费的 32-bit 行/列缓存；FF 从 1,280 降到 1,024。Direct Array INT4/INT8/INT16 回归通过，K=1024 保持 256 个计算周期；基线与结果目录分别为 `.work/direct_array_frontend_baseline_20260905_2`、`.work/direct_array_frontend_packed_operands_20260905_1`。黑盒探针没有完整 reg-to-reg 时序路径，时序留待真实阵列层次复核。 |
| 2026-09-05 | 本条对应提交 | Direct Array 控制器 OOC | 129 | 126 | -3 (-2.33%) | 150 | 0 | +5.274 | 利用 L1 面板请求握手处已有的写数据捕获边界，直接驱动当前 PE 结果对，删除控制器内重复的 1,024-bit 写数据寄存器；FF 从 1,174 降到 150。Direct Array INT4/INT8/INT16 回归逐项通过，K=1024 仍为 256 个计算周期；基线与结果目录分别为 `.work/direct_array_controller_baseline_20260905_1`、`.work/direct_array_controller_direct_wdata_20260905_1`。控制器内部 WNS 不变，PE 到 L1 的跨模块路径留待整核综合复核。 |

该 OOC 结果只用于比较单 PE 实现。按当前 603 LUT 和 256 个 PE 线性估算约为 154,368 LUT，实际整阵列会因共享控制和跨层优化而变化，但已经表明 35,000 LUT 全核预算不能仅靠压缩外围逻辑实现；后续必须继续压缩 PE 内乘法与符号组合逻辑，并用 16×16 阵列和全核综合复核。
