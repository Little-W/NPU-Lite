# RV64 NPU SoC

This directory is the staged system-integration root for the Alkaid RV64 CPU
and the Transformer NPU. The first extraction pins the CPU-side source to
Alkaid commit `de2d866be6fce3e865a9d776f969efb4e35fb57f` and keeps the NPU RTL and
C driver in their canonical repository locations.

## Current stage

The stage-one wrapper `rtl/integration/npu_rv64_soc_top.sv` structurally joins:

- a 64-bit Alkaid core and AXI fabric;
- the CPU-to-NPU control aperture at `0x9000_0000` with the decoded low 24
  address bits connected to the NPU slave;
- the NPU 40-bit DMA master, zero-extended onto the SoC 64-bit physical bus;
- a single shared core/NOC clock and active-low reset;
- UART0 for the eventual bare-metal pass/fail marker.

CPU caches and unrelated peripherals are disabled in the wrapper. The copied
upstream peripheral RTL remains in the source list because `perip_top` refers
to those modules during elaboration; only UART0 is instantiated by the selected
parameters.

This stage is structurally analyzable but is not yet executable. In particular:

1. the RV64 LSU only emits one-beat INCR stores while the NPU command FIFO
   requires a 2--16-beat even FIXED burst;
2. NPU DMA is routed only to the 64 KiB DTCM window;
3. the three NPU interrupts are exposed by the wrapper but are not connected
   to the 11-source PLIC;
4. the upstream Verilator testbench is retained only as reference and does not
   instantiate `npu_rv64_soc_top`;
5. the BSP linker script has no dedicated NPU DMA arena.

The next implementation step is a two-word MMIO command bridge that produces a
FIXED2 AXI burst, followed by a DTCM-carved bare-metal static-AOT GEMM smoke.

## Directory layout

```text
SOC/
├── rtl/
│   ├── alkaid/{cpu,fabric,memory,perip,soc}/
│   ├── integration/npu_rv64_soc_top.sv
│   └── filelists/{alkaid,npu,integration}_rtl.f
├── sim/verilator/upstream_reference/
├── sw/{bsp,apps/tiny_aot}/
├── tools/
├── SOURCE_MANIFEST.tsv
├── SOURCE_SHA256SUMS
├── LICENSE_AUDIT.tsv
├── THIRD_PARTY_NOTICES.md
└── UPSTREAM.md
```

The three Verilator source lists use repository-root-relative paths. The NPU list
references `rtl/` directly, so no second NPU RTL copy can drift under `SOC/`.

## Checks

Run from the repository root or through `make -C SOC`:

```sh
make -C SOC manifest-check
make -C SOC filelist-check
make -C SOC lint-alkaid
make -C SOC lint-integration
```

`make -C SOC check` runs provenance, file-list and duplicate-NPU guards, then
both the extracted Alkaid lint and the complete integrated lint. The latter may
require substantially more memory and time as the NPU grows.

No Vivado flow, benchmark, UVM, Spike, full RT-Thread tree, Apache TVM checkout,
or Qwen POSIX runtime is part of this stage.
