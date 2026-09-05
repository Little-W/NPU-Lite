# RTL composition

`alkaid/` comes from the pinned CPU-side snapshot; the three reviewed local
deltas are recorded in `../LOCAL_PATCHES.tsv`.
`integration/` contains locally authored wrappers. `filelists/` uses paths
relative to the repository root.

`npu_rtl.f` points at the canonical root `rtl/` tree. Do not create an NPU
source mirror under `SOC/rtl`; `make -C SOC npu-source-guard` enforces this.

`integration/npu_soc_write_adapter.sv` sits only in the CPU-to-NPU write path.
It captures AW and W independently, transparently streams ordinary writes, and
converts the four command aliases at `0x9002_0080` through `0x9002_0098` into a
two-beat FIXED command write at `0x9002_0000`. Reads remain a direct connection
between the Alkaid NPU aperture and `npu_single_core_top`.

The NPU slave frontend already makes read and write states mutually exclusive:
ARREADY is low while an AW is pending or a write is active, and AWREADY remains
low while a read is active. Therefore the adapter does not add an AR gate. If a
read is accepted before an alias SUBMIT becomes visible downstream, the adapter
holds its generated AW/W until that read completes. If generated AW is already
pending, the NPU blocks the read.

NPU IRQ-to-PLIC wiring remains for a later stage.
