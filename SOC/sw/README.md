# SOC software

The byte-preserved Alkaid BSP remains under `bsp/`. The executable smoke uses
local derived files rather than modifying that snapshot:

- `bsp/npu_smoke.ld` partitions the 64 KiB DTCM into 24 KiB application,
  32 KiB DMA and 8 KiB stack regions and checks bounds at link time;
- `bsp/npu_smoke_startup.S` initializes GP/SP, clears BSS and installs a trap
  entry;
- `platform/npu_soc_platform.c` connects the canonical driver to RV64 MMIO,
  the command aliases, blocking response FIFO, control requests and fences;
- `apps/tiny_aot/smoke.c` runs a deterministic 16×16×4 INT8 GEMM over three
  DMA commands and one `MATRIX_DIRECT_GEMM` command.

The application is a real bare-metal NPU instruction-path test. The directory
name reserves the planned tiny AOT deployment location, but the current source
is not yet produced by TVM's AOT generator.

Build with the pinned offline toolchain extracted under `.work/toolchain`:

```sh
make -C SOC/sw/apps/tiny_aot
```

The build produces separate little-endian 64-bit ITCM and DTCM `$readmemh`
images using `SOC/tools/elf_verilog_to_tcm.py`. Generated files remain under
the ignored `apps/tiny_aot/build/` directory.
