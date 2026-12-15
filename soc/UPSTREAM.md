# Upstream provenance

## Alkaid snapshot

- Source repository: `git@github.com:Little-W/alkaid_simulator.git`
- Fixed local source: `/media/proj_tmp/alkaid_simulator`
- CPU and native TCM wrappers from `dev`: `79083289b17d16770c951e2216a43d3e94d3726e`
- Base snapshot commit: `de2d866be6fce3e865a9d776f969efb4e35fb57f`
- AXI refresh commit: `1cd31d64a8a4284835dd5d33a4a312237b2da372`
- AXI refresh subject: `fix(axi): define FIFO stages as latency cycles`
- Extraction method: `git show <commit>:<upstream-path>` for each tracked blob;
  untracked files in the source worktree were excluded.

`SOURCE_MANIFEST.tsv` records the upstream path, Git blob and SHA-256 for the
imported sources. Files in `rtl/alkaid/cpu`, plus `itcm_wrapper.sv` and
`dtcm_wrapper.sv`, use the pinned `dev` revision. The RV64 PLIC AXI wrapper
keeps the local implementation that handles split AW/W requests and selects the
32-bit register lane on the 64-bit bus. The AXI refresh revision supplies
`axi_full_pingpong.sv`, `npu_axi_master_boundary.sv`, and the upstream revision
of `axi_interconnect.sv`. The remaining sources use the base snapshot.
`LOCAL_PATCHES.tsv` describes the local changes and `SOURCE_SHA256SUMS`
checks the resulting files.

## Local deltas

The CPU boots from the existing ITCM image at `0x80000000`. Its instruction and
data TCM ports connect directly to the ITCM and DTCM wrappers. The DTCM read lookahead is
enabled for the native port. The AXI ports
still access the same memory, including the DTCM window at `0x80100000` used
by DMA. `DTCM_REGISTER_RDATA` controls the optional AXI response register
stage. The SoC retains its RV64 settings, with ICache, DCache and the CPU
AXI ping-pong stages disabled by default. JTAG Debug Module inputs are held
inactive in this SoC.

Two RAM wrappers type `INIT_FILE` as a SystemVerilog `string`; without that
type, Verilator receives an empty path after parameter propagation and cannot
load the ITCM/DTCM images.

`pdram_axi_controller.sv` now advances the write read pointer after every
accepted last beat, including an empty-queue same-cycle AW/W transaction. The
upstream condition left that descriptor live. A later split AW/W transaction
then reused its stale address; in the system smoke this allowed an NPU DTCM
write to overwrite a CPU stack slot. `tb_pdram_axi_controller.sv` preserves the
minimal reproducer.

The refreshed AXI path names the native five-channel buffer
`axi_full_pingpong.sv`. `STAGES` now denotes registered latency: each stage is a
head/tail double buffer which breaks READY feedback and still accepts one beat
per cycle at occupancy one. The NPU boundary admits only one write address
until the corresponding downstream B response is captured, preventing W beats
from the next transaction from crossing the active WLAST. The local
`axi_interconnect.sv` keeps the project-specific M3 general-DMA arbitration on
top of this upstream baseline.

## Directory mapping

| Upstream prefix | Local prefix | Files |
| --- | --- | ---: |
| `deps/hardware-level/src/alkaid/rtl/core/` | `soc/rtl/alkaid/cpu/` | 42 |
| `deps/hardware-level/src/alkaid/rtl/subsys/` | `soc/rtl/alkaid/fabric/` | 16 |
| `deps/hardware-level/src/alkaid/rtl/utils/` | `soc/rtl/alkaid/memory/` | 15 |
| `deps/hardware-level/src/alkaid/rtl/perips/` | `soc/rtl/alkaid/perip/` | 27 |
| `deps/hardware-level/src/alkaid/rtl/soc/` | `soc/rtl/alkaid/soc/` | 1 |
| `deps/hardware-level/src/alkaid/tb_verilator/` | `soc/sim/verilator/upstream_reference/` | 2 |
| `deps/software-level/bsp/` | `soc/sw/bsp/` | 35 |
| `deps/tools/split_memory.{sh,py}` | `soc/tools/` | 2 |

## Deliberately excluded

The snapshot excludes benchmark suites, UVM, Spike/riscv-dv, package
submodules, the full RT-Thread tree, FPGA/Vivado scripts, Apache TVM, and the
Qwen host runtime. The upstream Verilator testbench is reference material and
is absent from active file lists.

Files outside `SOURCE_MANIFEST.tsv` are local integration, test, software, tool
or documentation files. The NPU RTL and driver remain canonical in repository
root `rtl/` and `driver/`; soc file lists refer to them instead of copying them.
