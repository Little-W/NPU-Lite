# XC7A200T full-SoC Vivado acceptance

This flow synthesizes the complete `npu_rv64_soc_top` CPU/NPU integration for
`xc7a200tfbg484-3`, using the external-DDR AXI interface and a 1 MiB NPU L1 by
default.
It excludes the behavioral DDR timing model, which is a simulation model, and
keeps the external DDR master ports observable at the SoC boundary.

Run from this directory with Vivado 2024.2:

```sh
make synth JOBS=4
```

The FPGA synthesis target defaults to `COMPLEX_QWEN_PROFILE=1`: it prunes the
generic Complex fallback while preserving the NORM opcode used by existing Qwen
deployment packages. Set `COMPLEX_QWEN_PROFILE=0` when the bitstream must retain
the general-purpose Complex scalar fallback. `COMPLEX_QWEN_PROFILE=2` removes
both slow controllers and is reserved for packages whose graph uses streamed
operations, including the fused final `RMS_A8`, with no `NORM` opcode. This is
an elaboration-time profile choice; runtime software does not rewrite hardware
modes. Keep the default at 1 until the stream-only package passes full SoC
semantic validation.

Set `SYNTH_DIRECTIVE=AreaOptimized_high` to run a separate area-focused synthesis
experiment; the default is `Default`. The same LUT and WNS gates apply to either
directive, and each experiment should use a distinct `BUILD_DIR` so reports remain
comparable.

`ICACHE_ENTRIES` and `DCACHE_ENTRIES` can override the CPU cache capacities for
resource-fit experiments; defaults remain 2048 and 4096 entries. Use a distinct
build directory for each pair and compare both FPGA resource reports and the same
SoC workload before changing a deployment configuration.

`NPU_L1_BYTES` selects a power-of-two L1 capacity of at least 64 KiB; the default
remains 1 MiB. The memory-mapping gate scales with the selected capacity and
requires all L1 storage to map to RAMB36/RAMB18, with no L1 LUTRAM or storage FFs.

`NPU_DESC_CACHE_ENTRIES` selects the power-of-two external descriptor cache
capacity (default 512). Full pointer/opcode tags protect correctness when two
descriptors alias the smaller direct-mapped index; aliasing can only cause an
additional descriptor fetch. A 256-entry run is an area experiment for static
packages with roughly that many unique descriptors, not a default change until
DDR timing and repeated-token performance are measured.

The flow reads `soc/rtl/filelists/integration_rtl.f` recursively, creates an
8.333 ns clock constraint, performs synthesis, checks the post-synthesis LUT
count against the XC7A200T's 134,600 LUT capacity and requires positive setup
slack, then runs placement, physical optimization and routing with the same
gates. Reports and checkpoints are written under
`.work/vivado_soc_xc7a200t_120mhz/`.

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

The generic XDC constrains the primary `clk_i` domain to 120 MHz. The separate
`low_speed_clk_i` domain and asynchronous top-level I/O are intentionally left
unconstrained until their board frequencies and interface delays are supplied;
review the unconstrained-path report before treating this as board timing signoff.

The post-synthesis hierarchical utilization report also gates the combined
`u_matrix_vector_engine` and `u_complex_engine` Slice LUT count at 80,000. The
gate reads each engine's parent hierarchy row (which includes its descendants)
and stops before placement when the combined cap is exceeded; child rows are
not added again. This is the current area objective, not evidence that the
current design already meets it. The previous 70,000-LUT cap has been retired.

This is a generic device timing/resource acceptance flow. Board-specific pin
locations, I/O standards, external DDR PHY/MIG and board clock-generation
constraints must be added from the actual XC7A200T board before bitstream
release. A passing generic flow does not replace board-level pin and DDR
interface signoff.
