# SOC software

The byte-preserved Alkaid BSP remains under `bsp/`. The executable smoke uses
local derived files rather than modifying that snapshot:

- `bsp/npu_smoke.ld` partitions the 64 KiB DTCM into 24 KiB application,
  32 KiB DMA and 8 KiB stack regions and checks bounds at link time;
- `bsp/npu_smoke_startup.S` initializes GP/SP, clears BSS and installs a trap
  entry;
- `platform/npu_soc_platform.c` connects the canonical driver to RV64 MMIO,
  the command aliases, blocking response FIFO, control requests and fences;
- `apps/tiny_aot/aot_smoke.c` runs a TVM-backend-generated `16×16×16` packed
  INT4 GEMM over three DMA commands and one `MATRIX_DIRECT_GEMM` command;
- `apps/tiny_aot/generated/` contains the target-only static scheduler and NPU
  package, with no TVM runtime dependency.

The application is a real bare-metal static-AOT NPU instruction-path test.

Build with the pinned offline toolchain extracted under `.work/toolchain`:

```sh
make -C soc/sw/apps/tiny_aot
```

The build produces separate little-endian 64-bit ITCM and DTCM `$readmemh`
images using `soc/tools/elf_verilog_to_tcm.py`. Generated files remain under
the ignored `apps/tiny_aot/build/` directory.
