# RV64 NPU SoC

This directory is the staged system-integration root for the Alkaid RV64 CPU
and the Transformer NPU. The first extraction pins the CPU-side source to
Alkaid commit `de2d866be6fce3e865a9d776f969efb4e35fb57f` and keeps the NPU RTL and
C driver in their canonical repository locations.

## Current stage

The wrapper `rtl/integration/npu_rv64_soc_top.sv` joins:

- a 64-bit Alkaid core and AXI fabric;
- the CPU-to-NPU control aperture at `0x9000_0000` with the decoded low 24
  address bits connected to the NPU slave;
- the NPU 40-bit DMA master, zero-extended onto the SoC 64-bit physical bus;
- a single shared core/NOC clock and active-low reset;
- UART0 for the eventual bare-metal pass/fail marker.

The CPU control write path now passes through
`rtl/integration/npu_soc_write_adapter.sv`. Ordinary NPU CSR, control and L1BUF
writes retain their complete AXI AW metadata, W payload and downstream B
response. Correctly formatted writes to four reserved aliases stage a 128-bit
command and turn SUBMIT into the native two-beat command FIFO burst:

| Physical address | Register | Behavior |
| --- | --- | --- |
| `0x9002_0080` | `CMD_ALIAS_WORD0` | Merge WSTRB-selected bytes into command bits 63:0 |
| `0x9002_0088` | `CMD_ALIAS_WORD1` | Merge WSTRB-selected bytes into command bits 127:64 |
| `0x9002_0090` | `CMD_ALIAS_SUBMIT` | Write 1 after all 16 bytes are valid; emit FIXED2 at `0x9002_0000` |
| `0x9002_0098` | `CMD_ALIAS_CLEAR` | Write 1 to discard staged byte-valid state |

The generated command has `AWLEN=1`, `AWSIZE=3`, `AWBURST=FIXED`, full WSTRB
on both beats, and WLAST on beat 1. It retains the SUBMIT AWID, AWCACHE,
AWPROT and AWQOS. A successful downstream B clears staging; an error B is
returned unchanged and retains the command for a SUBMIT-only retry.

CPU caches and unrelated peripherals are disabled in the wrapper. The copied
upstream peripheral RTL remains in the source list because `perip_top` refers
to those modules during elaboration; only UART0 is instantiated by the selected
parameters.

The bridge has a self-checking Verilator regression, but the whole SoC is not
yet executable. In particular:

1. NPU DMA is routed only to the 64 KiB DTCM window;
2. the three NPU interrupts are exposed by the wrapper but are not connected
   to the 11-source PLIC;
3. the upstream Verilator testbench is retained only as reference and does not
   instantiate `npu_rv64_soc_top`;
4. the BSP linker script has no dedicated NPU DMA arena.

The next implementation step is a DTCM-carved bare-metal static-AOT GEMM smoke,
followed by PLIC and external-memory DMA integration.

## Directory layout

```text
SOC/
├── rtl/
│   ├── alkaid/{cpu,fabric,memory,perip,soc}/
│   ├── integration/{npu_soc_write_adapter,npu_rv64_soc_top}.sv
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
make -C SOC lint-write-adapter
make -C SOC sim-write-adapter
make -C SOC npu-header-check
make -C SOC lint-alkaid
make -C SOC lint-integration
```

`make -C SOC check` runs provenance, file-list and duplicate-NPU guards, strict
adapter lint, the directed/random adapter simulation, extracted Alkaid lint and
complete integrated lint. The latter may require substantially more memory and
time as the NPU grows.

No Vivado flow, benchmark, UVM, Spike, full RT-Thread tree, Apache TVM checkout,
or Qwen POSIX runtime is part of this stage.
