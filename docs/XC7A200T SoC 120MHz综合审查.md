# XC7A200T SoC 120 MHz 综合审查

日期：2026-09-29

目标器件：`xc7a200tfbg484-3`

工具：远端 Vivado 2024.2

顶层：`npu_rv64_soc_top`，外部 DDR AXI 接口打开、仿真 DDR 关闭、NPU L1 为 1 MiB。

## 综合流程

全 SoC 使用 `soc/rtl/filelists/integration_rtl.f` 递归收集 RTL 和 include 路径，通过 Vivado 2024.2 的 `read_verilog -sv` 完整 elaboration；不依赖旧的手写 Vivado project source list。顶层综合后执行 `opt_design`，生成层级利用率、时序摘要、100 条关键路径和 `post_synth.dcp`。脚本以 8.333 ns 约束 `clk_i`，要求 post-synthesis LUT 不超过 134,600 且 WNS 不小于零；两个门槛通过后才继续 placement、physical optimization 和 route，并执行同样的门禁。

入口为 [Vivado Makefile](../soc/vivado/Makefile)、[综合 Tcl](../soc/vivado/run_xc7a200t_soc_120mhz.tcl)、[时钟约束](../soc/vivado/xc7a200t_soc_120mhz.xdc) 和 [流程说明](../soc/vivado/README.md)。运行命令：

```sh
make -C soc/vivado synth JOBS=4
```

当前 XDC 只约束 `clk_i` 的 120 MHz 核心时钟；低速外设时钟和异步顶层 IO 的板级频率、IO delay 尚未提供，因此本流程不等于实际板卡的 pin/MIG/DDR PHY 时序签核。

## 当前结果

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

L1BUF 只有 234 个 RAMB36，但同时使用 16,896 个 LUTRAM；这是 Vivado 为缓解综合前 RAMB 需求 788（器件可用 730 个 RAMB18）而进行的 RAM-to-LUTRAM 映射。SoC 已经几乎耗尽 BRAM，继续强制缓存进 BRAM 会把其他存储推向 LUTRAM，并进一步增加 LUT 压力。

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
