# XCVU13P full-SoC Vivado acceptance

This flow synthesizes the complete `npu_rv64_soc_top` CPU/NPU integration for
`xcvu13p-fhgb2104-2-i` (`XCVU13P-2FHGB2104I`), using the external-DDR AXI interface and a 2 MiB NPU L1 by
default.
It excludes the behavioral DDR timing model, which is a simulation model, and
keeps the external DDR master ports observable at the SoC boundary.

`SOC_FPGA_SCOPE=soc_core` is the default: it synthesizes and implements the
**complete CPU/NPU SoC core out of context**, preserving the logical external
AXI interface without inserting FPGA pad buffers. The previous raw-boundary
run exposed 421 ports to a package with 285 user I/Os and could not be placed.
Use `SOC_FPGA_SCOPE=raw_boundary` only to reproduce that historical boundary
report. Neither scope is a board bitstream acceptance: reports explicitly
record `board_deployment_accepted=0`. The device-specific area, distributed-memory and
setup/hold gates still apply; OOC does not waive any of them.

The common default part is stored in `fpga_target.part`. SoC, NPU and component
OOC flows read it; set `PART=...` explicitly to reproduce a historical device.
The historical `xc7a200t` script names remain compatible entry points and do not
select the device. Device support must be installed in the remote Vivado first;
a missing part is a hard preflight error, without falling back to another FPGA.
UltraScale+ OOC clocks use `BUFGCE_X0Y0`, while explicit 7 Series runs retain
`BUFGCTRL_X0Y0`.

For actual deployment, connect the SoC AXI to a real DDR controller inside a
board shell and implement the shell with the correct pin, clock, CDC and MIG
constraints. The checked-in `npu_xc7k325t_eth_ddr_top` and its constraints target
XC7K325T; changing its part string is insufficient to deploy on XCVU13P.
The SoC core report also excludes the shell/MIG resource cost, so spare LUT,
BRAM and timing margin must be reserved for those components.

Run from this directory with Vivado 2024.2:

```sh
make synth TARGET_CLK_MHZ=200 JOBS=2 \
  VIVADO=/opt/Xilinx/Vivado/2024.2/bin/vivado \
  SOC_NPU_PROFILE=generic \
  BUILD_DIR="$PWD/../../.work/vivado_soc_xcvu13p-fhgb2104-2-i_200mhz"
```

Execute builds on `ua437-tcp-relay`. `TARGET_CLK_MHZ` defaults to 200 for the
current deployment target and generates a 5 ns clock **before** synthesis.
Use `TARGET_CLK_MHZ=120` explicitly for historical comparisons. The default
build directory includes the selected part and frequency to keep reports distinct.
`JOBS` defaults to 2, matching the established Vivado thread setting.

`SOC_NPU_PROFILE=generic` is the default acceptance configuration. It explicitly
enables Matrix scalar fallback, W8/W16 modes, Vector, Complex SUM/SOFTMAX/STAT,
FP16 and mixed FMA, the legacy Complex controller, and the full 2048-bit descriptor
context. This overrides the independent NPU pruning defaults in the SoC top;
`COMPLEX_QWEN_PROFILE=0` alone did not enable all those paths. The resolved
parameters are recorded in `configuration.txt`. Existing CPU cache and pingpong
settings remain disabled; this flow does not change CPU RTL or cache capacities.

`SOC_NPU_PROFILE=top` preserves the top's workload profile and the existing
`COMPLEX_QWEN_PROFILE=0/1/2` controller choices. Such reports must be identified
as a reduced instruction-set configuration and cannot count as generic acceptance.

Set `SYNTH_DIRECTIVE=AreaOptimized_high` to run a separate area-focused synthesis
experiment; the default is `Default`. The same LUT and WNS gates apply to either
directive, and each experiment should use a distinct `BUILD_DIR` so reports remain
comparable.

`ICACHE_ENTRIES` and `DCACHE_ENTRIES` can override the CPU cache capacities for
resource-fit experiments; defaults remain 2048 and 4096 entries. Use a distinct
build directory for each pair and compare both FPGA resource reports and the same
SoC workload before changing a deployment configuration.

`NPU_L1_BYTES` selects a power-of-two L1 capacity of at least 64 KiB; the default
is 2 MiB in both Make and direct Tcl entry points. The memory gate scales with the selected capacity and
requires all L1 storage to map to RAMB36/RAMB18, with no L1 LUTRAM or storage FFs.

`NPU_DESC_CACHE_ENTRIES` selects the power-of-two external descriptor cache
capacity (current flow default 64; generic RTL default 512). Full pointer/opcode
tags protect correctness when descriptors alias the direct-mapped index; aliasing
causes a refetch without changing instruction support. Payloads use a 64-bit
block RAM word port. A hit assembles the descriptor without DDR traffic, at the
cost of 33 additional cycles for a 2048-bit context or 28 for a 1728-bit context.
The smaller capacity frees BRAM for other NPU storage; repeated-token DDR traffic
and throughput still require measurement before deployment performance signoff.

The flow reads `soc/rtl/filelists/integration_rtl.f` recursively. It synthesizes,
optimizes and writes hierarchical utilization, min/max timing, memory primitive
inventories and checkpoints. Hard device limits are queried from the selected Vivado part (`LUT_ELEMENTS`,
`FLIPFLOPS`, `DSP`, `BLOCK_RAMS`), rather than copied from the previous Artix-7
part. VU13P design budgets reserve 20% of device LUTs for the board shell:
full SoC is limited to 80% (1,382,400 LUT), with Matrix/Vector plus Complex
limited to 70% (1,209,600 LUT). These are capacity budgets, not measured use.
Explicit historical 7 Series runs retain the 100,000/70,000 LUT objectives.
BRAM18 counts as half a tile. Both area objectives and memory gates must pass
before placement, physical optimization and routing. Routed setup **and hold**
slack must be nonnegative; the routed DRC report is also saved. A positive OOC
setup number does not substitute for these full-SoC results.

`resources_post_synth.txt`, `resources_post_route.txt`, `configuration.txt` and
`summary.txt` identify the actual resource counts and timing target. Build
directories should be distinct for each frozen source/configuration combination.
The historical script name `run_xc7a200t_soc_120mhz.tcl` is retained for existing
invocations; its clock period now follows `TARGET_CLK_MHZ`.

Memory mapping is checked at synthesis and after routing: L1BUF must use the
RAMB36/RAMB18-equivalent block count implied by its configured capacity and no
distributed RAM or storage FFs; the whole design is limited to 2,000 `LUT as
Distributed RAM` LUTs for small control queues. SRL shift-register LUTs are
reported separately and do not count toward this limit. The
`memory_primitives_post_synth.rpt` and
`memory_primitives_post_route.rpt` inventories identify the hierarchy that
inferred each memory primitive. Large LUTRAM spill is a hard failure; free BRAM
or change the memory organization instead.

Within the area target, Matrix/Vector and Complex have a stricter combined
limit of 512 `LUT as Distributed RAM` LUTs. This leaves room for small lookup
tables while rejecting large distributed memories in either compute engine.
The check uses the two parent rows in the hierarchical utilization report and
runs after reports are saved, before placement.

The generated XDC constrains the primary `clk_i` domain to `TARGET_CLK_MHZ`. The separate
`low_speed_clk_i` domain and asynchronous top-level I/O are intentionally left
unconstrained until their board frequencies and interface delays are supplied;
review the unconstrained-path report before treating this as board timing signoff.

The post-synthesis hierarchical utilization report also gates the combined
`u_matrix_vector_engine` and `u_complex_engine` Slice LUT count. The
gate reads each engine's parent hierarchy row (which includes its descendants)
and stops before placement when the device-specific combined cap is exceeded;
child rows are not added again. VU13P uses the 70% compute budget above;
the historical 70,000-LUT value applies to explicit 7 Series runs.

This is a generic device timing/resource acceptance flow. Board-specific pin
locations, I/O standards, external DDR PHY/MIG and board clock-generation
constraints must be added from the actual XCVU13P board before bitstream
release. A passing generic flow does not replace board-level pin and DDR
interface signoff.

Configuration/device-gate regression (run remotely, requires only Tcl):

```sh
tclsh soc/vivado/test_soc_fpga_acceptance.tcl
```

It checks the 100 MHz constraint, complete generic feature expansion, duplicate
parameter prevention, unchanged CPU options, all four resource overflow gates,
and rejection of negative routed hold slack.

NPU module OOC and full-SoC flows default to **200 MHz (5 ns)** with 0.200 ns uncertainty.
The canonical full-NPU flow remains in `rtl/syn/vivado_100mhz` for compatibility;
its directory name does not set the period. Historical
100/150 MHz module OOC reports are comparison evidence, not current OOC timing
acceptance. Override the clock and synthesis strategy explicitly when comparing
experiments; each OOC records the actual values in `configuration.txt` and
applies its clock XDC before synthesis. `generic` keeps the full feature set;
`fpga_compact` matches the optional Complex feature switches in the current SoC
top while retaining the reusable generic RTL and NORM fallback. Run these
commands on the remote build machine:

```sh
TARGET_CLK_MHZ=200 SYNTH_DIRECTIVE=AreaOptimized_high \
  /opt/Xilinx/Vivado/2024.2/bin/vivado -mode batch -source \
  soc/vivado/run_matrix_vector_ooc_xc7a200t.tcl \
  -tclargs .work/matrix_ooc_200mhz_area 2 1 1 0

TARGET_CLK_MHZ=200 SYNTH_DIRECTIVE=Default \
  /opt/Xilinx/Vivado/2024.2/bin/vivado -mode batch -source \
  soc/vivado/run_complex_ooc_xc7a200t.tcl \
  -tclargs .work/complex_ooc_200mhz 2 generic

TARGET_CLK_MHZ=200 SYNTH_DIRECTIVE=Default \
  /opt/Xilinx/Vivado/2024.2/bin/vivado -mode batch -source \
  soc/vivado/run_complex_ooc_xc7a200t.tcl \
  -tclargs .work/complex_ooc_fpga_compact_200mhz 2 fpga_compact

TARGET_CLK_MHZ=200 SYNTH_DIRECTIVE=AreaOptimized_high \
  /opt/Xilinx/Vivado/2024.2/bin/vivado -mode batch -source \
  soc/vivado/run_matrix_vector_ooc_xc7a200t.tcl \
  -tclargs .work/matrix_vector_ooc_fpga_compact_200mhz 2 0 0 1

tclsh rtl/syn/vivado_100mhz/test_npu_ooc_config.tcl
```

`CLOCK_UNCERTAINTY_NS` is independently configurable. Invalid frequencies,
uncertainties and synthesis directives fail before Vivado synthesis.
OOC results remain intermediate evidence; full-SoC resource gates and routed
setup/hold/DRC acceptance remain mandatory.

Before starting a remote synthesis, validate the target configuration:

```sh
tclsh soc/vivado/test_fpga_target.tcl
tclsh soc/vivado/test_soc_fpga_acceptance.tcl
tclsh rtl/syn/vivado_100mhz/test_npu_ooc_config.tcl
```

These commands run from the repository root on the remote machine. They test
configuration contracts, not actual VU13P synthesis or routed timing. Historical
Artix-7 resource and timing reports remain attributed to their original device.


Complex 的 `NPU_COMPLEX_REGISTERED_CONTEXT=1` 配合 `impl` 使用寄存器父模块进行
物理核验。该模式使用普通综合，保留真实 IBUF、BUFG 和 OBUF，不再将父模块作为
带虚拟时钟输入的 OOC 分区；裸核综合仍使用 out-of-context。指定 SLR 时仅约束
`u_complex`，由器件合法 IO/时钟站点放置父模块端口与时钟缓冲。报告配置中的
`physical_parent_io_clock=1` 区分这一模式。

父上下文保持 5 ns 时钟、0.2 ns uncertainty、1 ns 输出预算和原有根 reset 例外，
不增加核内 false path。完整通用核仍保留，不能用裁剪算子换取通过。它用于检查
真实时钟上下文下的核内 setup/hold 和布线，不提供板卡引脚分配，不能代替完整
SoC 的布线、板级 IO 和部署验收。


## 200 MHz 寄存上下文核验

VU13P 的物理核验保持 5 ns、0.2 ns uncertainty 和原有接口预算。
`NPU_OOC_USE_MMCM=1` 仅用于 200 MHz 的真实 MMCM/BUFG 反馈上下文，
输入和输出同频，不能通过虚假时钟延迟或忽略输出路径代替实现。
完整模块的 setup、hold、负裕量总和、违例终点及 routing errors/gaps 均须通过。
单逻辑字 FMA 通过不能替代完整 Complex/Matrix、L1 或整 SoC 的通过。

显式选择配置：

- Complex：`NPU_COMPLEX_REGISTERED_CONTEXT=1 NPU_COMPLEX_ONLINE_LANES=8`。
- Matrix：`NPU_MATRIX_REGISTERED_CONTEXT=1 NPU_MATRIX_FAST_L1_DATA_W=4096`，
  Tcl 参数选择 128 PE；父上下文观察实际 mask 和全部宽数据。
- L1：`NPU_L1_REGISTERED_CONTEXT=1`，脚本为 2 MiB、64 banks、4096-bit Matrix 读口。
- `NPU_OOC_SLR=SLR0` 限制核的物理区域；时钟与 IO 保持器件合法位置。

每个 Vivado 任务使用独立工作目录，`-source` 使用工程脚本的绝对路径；例如工作目录
可放 `/dev/shm`，报告和 checkpoint 放容量足够的持久目录。Vivado 的 `.Xil` 随工作目录
生成，不能仅把报告放到另一分区就认为中间文件也已迁移。启动前核对实际工作分区空间，
只清理由已退出 PID 留下的缓存，保留模型、源码、DCP 和报告。

源码通过 SHA-256 清单核对，不能用远端 Git HEAD 或预期参数代替实际编译版本。
实际结果单独记录于 [时序收敛日志](../../docs/logs/200MHz时序收敛_20261028.md)。
