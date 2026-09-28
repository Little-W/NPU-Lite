# XC7A200T full-SoC Vivado acceptance

This flow synthesizes the complete `npu_rv64_soc_top` CPU/NPU integration for
`xc7a200tfbg484-3`, using the external-DDR AXI interface and a 1 MiB NPU L1.
It excludes the behavioral DDR timing model, which is a simulation model, and
keeps the external DDR master ports observable at the SoC boundary.

Run from this directory with Vivado 2024.2:

```sh
make synth JOBS=4
```

Set `SYNTH_DIRECTIVE=AreaOptimized_high` to run a separate area-focused synthesis
experiment; the default is `Default`. The same LUT and WNS gates apply to either
directive, and each experiment should use a distinct `BUILD_DIR` so reports remain
comparable.

The flow reads `soc/rtl/filelists/integration_rtl.f` recursively, creates an
8.333 ns clock constraint, performs synthesis, checks the post-synthesis LUT
count against the XC7A200T's 134,600 LUT capacity and requires positive setup
slack, then runs placement, physical optimization and routing with the same
gates. Reports and checkpoints are written under
`.work/vivado_soc_xc7a200t_120mhz/`.

The generic XDC constrains the primary `clk_i` domain to 120 MHz. The separate
`low_speed_clk_i` domain and asynchronous top-level I/O are intentionally left
unconstrained until their board frequencies and interface delays are supplied;
review the unconstrained-path report before treating this as board timing signoff.

This is a generic device timing/resource acceptance flow. Board-specific pin
locations, I/O standards, external DDR PHY/MIG and board clock-generation
constraints must be added from the actual XC7A200T board before bitstream
release. A passing generic flow does not replace board-level pin and DDR
interface signoff.
