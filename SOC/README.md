# RV64 NPU SoC

`SOC/` integrates the canonical Transformer NPU with the RV64 Alkaid platform
pinned at commit `de2d866be6fce3e865a9d776f969efb4e35fb57f`.

## Executable milestone

The active Verilator smoke now boots RV64 code from ITCM, initializes UART,
uses the canonical C driver to submit four 128-bit commands, and checks a real
16×16×4 INT8 GEMM:

1. DMA packed A from DTCM to L1BUF;
2. DMA packed B from DTCM to L1BUF;
3. execute `MATRIX_DIRECT_GEMM`;
4. DMA 256 INT32 results from L1BUF to DTCM;
5. unpack and compare all 256 results on the CPU.

The testbench accepts success only after UART emits `SOC_NPU_SMOKE_PASS` and it
has observed four command accepts, three DMA completions and one matrix
completion. This is a deterministic driver-level GEMM smoke through the real
instruction and RTL path. It is not yet an artifact emitted by the TVM AOT
generator; replacing the handwritten setup with generated model code is the
next software milestone.

## Memory and MMIO map

| Address range | Use |
| --- | --- |
| `0x8000_0000`–`0x8001_ffff` | 128 KiB ITCM, code and read-only data |
| `0x8010_0000`–`0x8010_5fff` | 24 KiB DTCM, data/BSS/heap |
| `0x8010_6000`–`0x8010_dfff` | 32 KiB NPU DMA arena, 256-byte aligned |
| `0x8010_e000`–`0x8010_ffff` | 8 KiB stack |
| `0x8400_4000` | UART0 |
| `0x9000_0000`–`0x90ff_ffff` | NPU control aperture |

The derived linker script enforces the three DTCM regions with link-time
`ASSERT`s. CPU caches are disabled, and platform cache callbacks issue fences.
The NPU DMA master currently reaches only the DTCM window.

## RV64 command adaptation

A CPU cannot issue the NPU command FIFO's native two-beat fixed burst with an
ordinary 64-bit store. `rtl/integration/npu_soc_write_adapter.sv` therefore
provides four aliases:

| Address | Register | Meaning |
| --- | --- | --- |
| `0x9002_0080` | `CMD_ALIAS_WORD0` | stage command bits 63:0 |
| `0x9002_0088` | `CMD_ALIAS_WORD1` | stage command bits 127:64 |
| `0x9002_0090` | `CMD_ALIAS_SUBMIT` | write 1 to emit a FIXED2 burst |
| `0x9002_0098` | `CMD_ALIAS_CLEAR` | write 1 to clear staged bytes |

The SOC driver callback emits WORD0, WORD1, a memory fence, then SUBMIT for
each command pair. It supports the canonical driver's 2–16 beat batch and
reads the blocking native response FIFO at `0x9002_0008`.

## Directory layout

```text
SOC/
├── rtl/
│   ├── alkaid/{cpu,fabric,memory,perip,soc}/
│   ├── integration/
│   └── filelists/
├── sim/verilator/
│   ├── tb_npu_rv64_soc.{sv,cpp}
│   ├── tb_pdram_axi_controller.sv
│   └── upstream_reference/
├── sw/
│   ├── bsp/{npu_smoke.ld,npu_smoke_startup.S,...}
│   ├── platform/npu_soc_platform.{h,c}
│   └── apps/tiny_aot/
├── tools/
├── SOURCE_MANIFEST.tsv
├── SOURCE_SHA256SUMS
├── LOCAL_PATCHES.tsv
├── LICENSE_AUDIT.tsv
├── THIRD_PARTY_NOTICES.md
├── UPSTREAM.md
└── VALIDATION.md
```

The NPU file list references root `rtl/` directly. No NPU RTL is duplicated
under `SOC/`.

## Build and test

The offline RV64 toolchain is expected at `.work/toolchain`; override
`TOOLCHAIN_ROOT` or `CROSS_COMPILE` when needed. Keep temporary compiler files
on a volume with space, for example:

```sh
export TMPDIR="$PWD/.work/tmp"
make -C SOC smoke-software
make -C SOC lint-smoke
NPU_SOC_MAX_CYCLES=300000 make -C SOC sim-smoke
make -C SOC sim-pdram
make -C SOC check
```

`make -C SOC check` runs provenance, file-list and duplicate-source guards,
adapter lint/simulation, the PDRAM regression, header checking, and Alkaid plus
integrated lint. `sim-smoke` is separate because compiling the full timed model
is substantially more expensive.

Outstanding system work includes NPU IRQ integration into the PLIC, DMA access
to external memory, generated TVM AOT model integration, RT-Thread Nano, and
Qwen deployment. No Vivado flow is part of this milestone.
