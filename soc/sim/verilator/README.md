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
