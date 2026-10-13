# XC7A200T SoC 120 MHz 综合审查

日期：2026-09-29

目标器件：`xc7a200tfbg484-3`

工具：远端 Vivado 2024.2

顶层：`npu_rv64_soc_top`，外部 DDR AXI 接口打开、仿真 DDR 关闭、NPU L1 为 1 MiB。

## 综合流程

全 SoC 使用 `soc/rtl/filelists/integration_rtl.f` 递归收集 RTL 和 include 路径，通过 Vivado 2024.2 的 `read_verilog -sv` 完整 elaboration；不依赖旧的手写 Vivado project source list。顶层综合后执行 `opt_design`，生成层级利用率、时序摘要、100 条关键路径和 `post_synth.dcp`。脚本以 8.333 ns 约束 `clk_i`，要求 post-synthesis LUT 不超过 134,600 且 WNS 不小于零；两个门槛通过后才继续 placement、physical optimization 和 route，并执行同样的门禁。

入口为 [Vivado Makefile](../../soc/vivado/Makefile)、[综合 Tcl](../../soc/vivado/run_xc7a200t_soc_120mhz.tcl)、[时钟约束](../../soc/vivado/xc7a200t_soc_120mhz.xdc) 和 [流程说明](../../soc/vivado/README.md)。运行命令：

```sh
make -C soc/vivado synth JOBS=4
```

当前 XDC 只约束 `clk_i` 的 120 MHz 核心时钟；低速外设时钟和异步顶层 IO 的板级频率、IO delay 尚未提供，因此本流程不等于实际板卡的 pin/MIG/DDR PHY 时序签核。

当前 SoC 综合流程要求 1 MiB L1BUF 由 **256 个 RAMB36** 实现；L1 层级出现 RAMB18、LUTRAM 或存储阵列 FF，均判为映射失败。全 SoC `LUT as Distributed RAM` 上限为 **2,000 LUT**，为小型命令/响应队列保留有限分布式 RAM，禁止大块 LUTRAM；该预算高于历史 NPU core 的 948 个分布式 RAM LUT，且远低于 L1 溢出曾造成的 16,896 个 LUTRAM。这里不把 LUT 移位寄存器（SRL）计入 LUTRAM 预算。综合目录同时输出 `memory_primitives_post_synth.rpt`，用于检查全 SoC RAMB 与 LUTRAM primitive 的层级来源。BRAM 容量不足导致 L1 或其他大型存储溢出到 LUTRAM 不视为可接受实现；应先降低其他片上 RAM 的 BRAM 需求，或在编译器同步重排/压缩地址布局后再评估 L1 容量，不能仅凭 LUT 总量下降接受容量不兼容的设计。

## 当前结果

### 最新已完成的 SoC 综合（2026-09-29）

对照检查发现，本目录下更新的 `vec4` 候选比下述 `ramv2` 报告更新，故应以它作为当前最新的完整 SoC 综合结果：

| 候选 | post-synth LUT 计数 | WNS | TNS | setup 失败端点 | 结果目录 |
| --- | ---: | ---: | ---: | ---: | --- |
| DMA baseline | 347,960 | -15.053 ns | — | — | `.work/vivado_soc_xc7a200t_120mhz/` |
| RAM command | 349,033 | -15.049 ns | — | — | `.work/vivado_soc_xc7a200t_120mhz_ramv2/` |
| Complex pipeline variant | 352,298 | -15.049 ns | — | — | `.work/vivado_soc_xc7a200t_120mhz_complexpv_20260929/` |
| Vec4 variant（最新完成） | 362,285 | -15.051 ns | -130,361.633 ns | 154,003 | `.work/vivado_soc_xc7a200t_120mhz_vec4_20260929/` |

最新 `vec4` 报告的器件仍是 `xc7a200tfbg484-3`、`npu_rv64_soc_top`，时钟周期 8.333 ns。时序最差路径从 L1BUF response-count 状态跨过响应数据/absmax 逻辑，到 Complex Dynamic-A8 的 `int_absmax_q` 使能端；估算数据路径 22.857 ns，其中逻辑 6.053 ns、未布局布线估算 16.804 ns，共 34 级逻辑。该综合结果既没有满足 120 MHz 时序，也远超 134,600 LUT 的器件容量（post-synth LUT 计数约为上限的 2.69 倍）。

截至 2026-09-30，远端 `dmafast_20260930`、`ramcmd_20260930`、`dma_tile_20260930` 和 `areaopt_high` 四个旧综合作业均未生成 `summary.txt`。它们的 Vivado 父进程和并行综合 worker 连续 12–40 小时没有更新日志，采样时都停在 futex 等待，worker CPU 时间只有约 11–12 秒；保留原工作目录后已结束这些失去进展的进程。随后以 `JOBS=1` 试跑当前 RTL；13 分钟后仍卡在 `npu_vector_controller` FSM 编码，且 worker CPU 时间约 11 秒，故也已停止并保留构建目录。历史完成的 SoC run 使用 `JOBS=8`、同版 Vivado 脚本，在约 43 分钟后得到 post-synth 报告。2026-09-30 曾以 `JOBS=8`、`AreaOptimized_high` 重启当前 RTL 全 SoC 综合，器件为 `xc7a200tfbg484-3`、目标 120 MHz；该 run 在 OOC-first 调整后被中断以释放综合资源，尚未生成 utilization/timing 报告，不能算作当前 RTL 的综合结果。日志保留在 `.work/vivado_soc_xc7a200t_120mhz_recheck_20260930/vivado.log` 和 `.work/logs/vivado_soc_recheck_120mhz_20260930.log`。历史完整 SoC 100 MHz 报告 `.work/soc_vivado_baseline2_f10d0ee_20260907` 的 WNS 为 -3.792 ns、TNS 为 -1,735.176 ns，同样失败。因此当前能确认的正 WNS 记录属于 OOC 子模块，不能称为完整 SoC FPGA 时序通过。

### 2026-09-30 Dynamic-A8 响应路径流水候选

最新报告中，L1BUF response-slot/64-bit data mux 到 Dynamic-A8 INT8 absmax 归约寄存器是关键路径。当前 RTL 候选在 Dynamic-A8 的 pass-1 响应边界增加 64-bit 数据寄存级，再做 8-lane absmax 归约；pass-1 drain 等待数据级和部分最大值级全部排空。请求/响应仍可每拍接受一个 beat，额外代价是每行扫描结束增加 2 拍 drain。远端 `make -C rtl/engines complex` 通过，覆盖 Dynamic-A8 的量化输出、Q31/scale 状态、尾部和状态发布；`make -C rtl engine-test` 通过。该候选尚未进入新一轮 Vivado 综合，所以不能据此宣称 WNS 已改善；当前四个未完成的整机 Vivado 作业也早于该候选，必须等待其结束后用当前 RTL 重新取 timing report。

最终 RAM/XDC 版本使用独立工作目录 `.work/vivado_soc_xc7a200t_120mhz_ramv2/`，综合/elaboration/`opt_design` 成功，零 critical warnings、零 DRC errors；综合阶段有 844 条普通 warnings，`opt_design` 后有 610 条 warnings。面积和时序门禁结果如下：

| 项目 | 综合结果 | A200 限制 | 判定 |
| --- | ---: | ---: | --- |
| 原语 LUT 计数 | 349,033 | 134,600 | 超出 2.59 倍 |
| Utilization 报告总 LUT | 330,303（Logic LUT 306,328，LUTRAM 23,644） | 134,600 | 超限 |
| RAMB36 / RAMB18 | 363 / 4 | 365 / 730 | BRAM36 等效容量几乎用尽 |
| FF | 170,295 | 269,200 | 资源数量本身未超限 |
| DSP48 | 484 | 740 | 资源数量本身未超限 |
| `core_clk` WNS | -15.049 ns | ≥ 0 ns | 失败 |
| `core_clk` TNS | -151,225.172 ns | 0 ns | 154,079 个 setup 端点失败 |

综合门禁在 `post_synth.dcp` 和报告生成后因 LUT 超限退出，没有进入 placement 或 routing。因此 WNS 是综合/逻辑优化阶段的估算值，不是布局布线后的最终时序；当前数据已足以否定 120 MHz 综合时序通过。

主要 LUT 层级：

| 层级 | LUT |
| --- | ---: |
| Matrix/Vector engine | 164,867 |
| Complex engine | 69,728 |
| L1BUF | 40,483 |
| External descriptor loader | 7,771 |
| DMA engine | 约 6,145 |

Matrix/Vector 和 Complex 合计已达 234.6k LUT；即便去掉 CPU、DMA 与其他 SoC 逻辑，仍超过 A200 的全器件 LUT 限制。Matrix direct engine 的层级为 134,229 LUT，其中 controller/requant 约 92.6k、datapath 约 41.7k。当前不具备仅靠局部小型化达到资源线的余量。

L1BUF 只有 234 个 RAMB36，但同时使用 16,896 个 LUTRAM；这是 Vivado 为缓解综合前 RAMB 需求 788（器件可用 730 个 RAMB18）而进行的 RAM-to-LUTRAM 映射。该结果违反当前存储映射约束，不能作为可接受实现。新流程会在综合后直接检查 L1 的 BRAM/LUTRAM/存储 FF 数量，并输出全 SoC primitive 清单；若其他大块 RAM 被推到 LUTRAM，也必须按层级定位并消除。容量压力应通过减少其他片上 RAM 的浪费、采用规范 BRAM 结构或在编译器同步重排地址后调整容量解决，不以大 LUTRAM 换取 BRAM 容量。

### BRAM 短缺的另一处主要来源：Scheduler 的超宽浅描述符表

归档的 2026-09-12 `npu_single_core_top` primitive 清单（`.work/vivado_mqr4_8lane_jobs1_20260912/memory_primitives_post_synth.rpt`）将 RAM 用量分解为 L1 的 256 个 RAMB36、Scheduler 的 30 个 RAMB36、Matrix/Vector 的 5 个 RAMB36 和 AXI ingress 的 1 个 RAMB36；另有 5 个 RAMB18。Scheduler 的 30 个 RAMB36 中，29 个来自 `u_task_desc_mem/memory_q_reg_*`，另 1 个 RAMB18 是同一描述符表的尾部切片；`u_task_cmd_mem` 另用 2 个 RAMB36，event table 用 4 个 RAMB18。该报告是 NPU core 旧快照而非当前 SoC 的最终用量，需以新 SoC primitive 清单复核，但它指出了一个显著且可验证的 BRAM 优化对象。

`npu_task_desc_sync_mem` 每个任务槽保存完整 2048-bit 描述符；默认 8 槽只有 16 Kibit 数据，却以 2048-bit 宽、8 项深的形态推断 RAM。该极端浅宽形状无法有效利用 RAMB36 的深度，综合结果为约 30 个 BRAM tile。L1 不能映射成大 LUTRAM，因此不能通过让 Vivado 溢出存储来掩盖这项 BRAM 浪费。候选方向是把描述符按 32-bit 或 64-bit 字打包到深 RAM，由后台预取器在前一任务运行时装载到小型槽缓冲；不得直接在任务派发关键路径上串行读完整描述符。验收须证明任务可接收/派发速率未成为新瓶颈、DMA/Matrix/Complex 重叠不下降，并在当前 SoC Vivado 报告中确认 Scheduler 至少释放相应 BRAM、L1 保持 256 RAMB36 且 LUTRAM=0。该串行/预取方案尚未实现或测得，当前仅作为基于 primitive 清单的设计候选。

更低风险的第一步是裁掉**每个任务槽不需要保存的描述符高位**：当前 Matrix MQR4 检查 `desc_i[2047:1728]` 为保留零，DMA 也将其更高一段作为保留字段，Vector 的高位同样只参与保留位检查，Complex datapath 仅保留低 1632 bit。可以在命令准入时对被裁掉的高位做一次 OR-reduction 并保留 bad-desc 状态，内部槽 RAM 只存低 1728 bit、派发时零扩展回原 2048-bit engine 接口。RAM 宽度由 2048 降到 1728，按 72-bit RAMB36 切片估计从约 29 片降至 24 片，省约 5 片且不增加 descriptor read 周期。该范围估算还需对所有 opcode 的字段表与 RTL 读位点做完整核对，并做高位非零拒绝、字段边界回归和 OOC/full SoC 综合；现阶段尚未修改硬件 ABI 或声称节省已实现。

同一历史 NPU core 的三个独立结果读取端口通过复制 engine-local shallow RAM 维持并发，结果存储及少量 AXI/命令 FIFO 映射为小型 distributed RAM/SRL。它们与 L1 的 16,896-LUTRAM 大块溢出不同；新综合应分别报告层级和 primitive 数，禁止把 L1 溢出与小型结果/FIFO 存储混为一个总 LUTRAM 数。

综合关键路径 WNS 为 -15.049 ns，TNS 为 -151,225 ns，最长路径从 `u_npu/u_l1buf/g_client[4].rsp_count_q` 到 `u_npu/u_complex_engine/u_dynamic_a8_stream/int_absmax_q`。未布局路径延迟 22.855 ns，其中逻辑 6.053 ns、估算布线 16.802 ns、34 个逻辑级；报告提示是跨 L1/Complex 的高扇出数据控制路径。后续应以布局后关键路径复核；不能只将该 estimate 当成最终板级关键路径。

## 结论与后续门槛

目前无法在此 SoC 架构下对 A200 宣称资源或 120 MHz 通过。Matrix/Vector 与 Complex 是首要面积域；L1BUF 存储映射和跨模块响应/absmax 路径是 BRAM 与时序风险。当前实测的 Matrix PE 活跃窗口内 PE slot 利用率为 100%，但 Matrix compute window 约占全仿真周期的 4.2%；全局等待/算子调度和重复逐 token 权重访存占比更大。因此暂无证据支持增加 PE，且当前 484 DSP 和 363 RAMB36 已分别占 A200 的 65% 和 99.5%。应先减少命令/epilogue 控制开销、改善 PE 活跃窗口与访存调度，并对 Matrix requant、Complex 和 L1BUF 做结构级面积及时序 A/B；任何变化都需保留完整精度路径和吞吐合同。

下一轮只有在同一 SoC top、同一 1 MiB L1、同一器件与时钟约束下，同时满足 LUT ≤ 134,600、BRAM 及 DSP 不超限、post-synth WNS ≥ 0，才允许进入 place/route。之后还需以 board-specific XDC 验证外部 DDR 和 IO 时序。

原始远端报告目录：

- `/media/proj_tmp/Transformer_NPU/.work/vivado_soc_xc7a200t_120mhz_ramv2/summary.txt`
- `/media/proj_tmp/Transformer_NPU/.work/vivado_soc_xc7a200t_120mhz_ramv2/utilization_post_synth.rpt`
- `/media/proj_tmp/Transformer_NPU/.work/vivado_soc_xc7a200t_120mhz_ramv2/timing_post_synth.rpt`
- `/media/proj_tmp/Transformer_NPU/.work/vivado_soc_xc7a200t_120mhz_ramv2/paths_post_synth.rpt`
- `/media/proj_tmp/Transformer_NPU/.work/vivado_soc_xc7a200t_120mhz_ramv2/post_synth.dcp`

### 2026-10-04 面积优化复核：当前子模块数据与全 SoC 数据尚未同源

当前可确认的最新完整 SoC 报告仍为上面的 2026-09-29 vec4 快照，不能代表 10 月初 RTL。其
Matrix/Vector 164,867 LUT、Complex 69,728 LUT 和全 SoC 362,285 LUT 仍明确超出
XC7A200T 的 134,600 LUT 容量；综合 WNS −15.051 ns，也没有达到 120 MHz。该快照的 L1
只有 234 RAMB36，另有 16,896 LUTRAM，未通过当前要求的 256 RAMB36、零 L1 LUTRAM 映射门槛。

10 月 3 日当前 Matrix/Vector RTL 的独立 OOC 已降到 85,297 LUT、56,169 FF、289 DSP、
53 RAMB36+17 RAMB18；在 100 MHz OOC 中 setup WNS 为 +0.025 ns、TNS=0、setup 失败端点为
0。该 OOC 与上述 SoC 报告不是同一个 RTL 快照和综合边界，不能直接相减，也不能证明 120 MHz
或全 SoC 时序通过。Matrix OOC 层次表显示 PE array 约 24k LUT，Direct controller 与 requant
约 29k LUT，其中 requant pipeline 约 20.6k；主要面积在 lane 级输出重定量化和控制/累加通路，
不是 4×4 基础乘法叶。应保留 32 MAC/cycle 的吞吐合同，优先用同源全 M/V OOC A/B 选择 requant
和外围控制优化，不能用减少 PE 或已有 64-lane 输出处理能力来换 LUT。

Complex 最新同源码的 OOC 层级报告尚未取得。可参考的 2026-09-07 Complex OOC 为 19,257 LUT、
13,485 FF、19 DSP，其中 controller 为 7,861 LUT，FP32/FP16 流、RoPE 与共享 FMA 约占其余
主要组合逻辑；该结果早于近期 Dynamic-A8 和 online Softmax RTL 修改，必须重新综合后才能用于
当前预算或判断优化收益。

当前 120 MHz SoC Tcl 还设置了 Matrix/Vector+Complex 合计 70,000 LUT 的子预算。仅最新
Matrix/Vector OOC 就超过该数，因此这条门禁在当前 RTL 上必然不能通过；它应保留为明确的设计
目标，不能通过放宽门槛伪装达标。下一次完整面积结论必须从同一工作树重新跑 SoC 综合，并同时
确认 LUT≤134,600、Matrix/Vector+Complex 子预算、L1=256 RAMB36 且 L1 LUTRAM=0、DSP/BRAM 不超限，
以及 8.333 ns 下 WNS≥0。远端 SSH 本轮连接在 banner 阶段超时，当前没有生成可用的新 Complex 或
全 SoC 报告；持续数日且日志停留在 `npu_vector_controller` FSM 编码的旧进程不能作为综合结果。
