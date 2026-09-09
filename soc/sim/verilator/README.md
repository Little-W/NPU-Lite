# Verilator simulation

`upstream_reference/` preserves the Alkaid testbench snapshot and is excluded
from active file lists.

The active system test consists of `tb_npu_rv64_soc.sv` and
`tb_npu_rv64_soc.cpp`. It loads the bare-metal ITCM/DTCM images, drives a 100 MHz
clock, decodes physical UART TX, and validates these internal protocol totals
before accepting the software PASS marker:

- four NPU command accepts;
- three DMA completions;
- one matrix completion.

Several copied Alkaid flops use a 1 ns clock-to-Q simulation delay. The C++
harness therefore advances Verilator time through each 1 ns slot in a 5 ns
half-cycle; skipping those timed events can make the CPU advance its fetch PC
without valid instructions.

Run the system test with:

```sh
make -C soc lint-smoke
NPU_SOC_MAX_CYCLES=300000 make -C soc sim-smoke
```

`tb_pdram_axi_controller.sv` is the minimal regression for an empty-queue,
same-cycle single-beat AW/W followed by split AW then W. Both original and new
addresses are read back, catching stale write-descriptor reuse:

```sh
make -C soc sim-pdram
```

`tb_npu_soc_write_adapter.sv` remains the self-checking command-adapter test. It
covers pass-through writes, WSTRB command assembly, FIXED2 generation,
independent AW/W arrival, backpressure, downstream errors, retry and reset:

```sh
make -C soc lint-write-adapter
make -C soc sim-write-adapter
```

## LFM2 static-decode bounded smoke

`tb_npu_rv64_soc_lfm2_static.sv` uses the compiler-produced fixed-position
LFM2 T=17 layout.  It starts the actual RV64 bare-metal image, maps its DDR
artifacts through the AXI DDR DPI hook, and stops once all ten NPU state-init
commands have completed and the first command of the 91,710-command decode
program has been accepted:

```sh
make -C soc sim-lfm2-static-smoke
```

The default artifact root is
`.work/lfm2_static_decode_t17_20260909`; image paths are not fixed in the
testbench.  A different verified build can be selected without editing RTL:

```sh
make -C soc sim-lfm2-static-smoke \
  LFM2_STATIC_DECODE_ROOT=/absolute/path/to/lfm2_static_decode_t17 \
  LFM2_STATIC_APP_BUILD_DIR=/absolute/path/to/soc_app_build_verify \
  LFM2_STATIC_APP_GENERATED_DIR=/absolute/path/to/soc_generated_verify
```

When the packager manifest is present, the target prefers its single
contiguous DDR image.  It validates the manifest's physical base, inclusive
limit and artifact offsets, then mmaps the file once; the image is not copied
into host RAM.  If no manifest exists, the DPI loader falls back to mmap'ing
the separate immutable artifacts from the layout.  A direct image path is also
available for an ad hoc package:

```sh
make -C soc sim-lfm2-static-smoke \
  LFM2_STATIC_DDR_PACKAGE=/absolute/path/to/lfm2.decode_t17.ddr
```

To deliberately exercise the segmented fallback, disable manifest selection:

```sh
make -C soc sim-lfm2-static-smoke LFM2_STATIC_DDR_MANIFEST=
```

This is intentionally a bounded integration test.  A PASS proves state-init
completion and decode scheduling entry, not execution of all 91,710 commands,
argmax generation, or a complete SoC token.
