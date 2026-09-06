# Upstream provenance

## Alkaid snapshot

- Source repository: `git@github.com:Little-W/alkaid_simulator.git`
- Fixed local source: `/media/proj_tmp/alkaid_simulator`
- Commit: `de2d866be6fce3e865a9d776f969efb4e35fb57f`
- Commit subject: `feat(sim): add configurable sparse DDR AXI target`
- Extraction method: `git show <commit>:<upstream-path>` for each tracked blob;
  untracked files in the source worktree were excluded.

`SOURCE_MANIFEST.tsv` records the original upstream path, Git blob and SHA-256
for all 136 extracted files. Of these, 133 remain byte-identical. The three
necessary local deltas are listed in `LOCAL_PATCHES.tsv`, while
`SOURCE_SHA256SUMS` checks the current checked-in snapshot. All three modified
files retain their upstream MIT license header.

## Local deltas

Two RAM wrappers type `INIT_FILE` as a SystemVerilog `string`; without that
type, Verilator receives an empty path after parameter propagation and cannot
load the ITCM/DTCM images.

`pdram_axi_controller.sv` now advances the write read pointer after every
accepted last beat, including an empty-queue same-cycle AW/W transaction. The
upstream condition left that descriptor live. A later split AW/W transaction
then reused its stale address; in the system smoke this allowed an NPU DTCM
write to overwrite a CPU stack slot. `tb_pdram_axi_controller.sv` preserves the
minimal reproducer.

## Directory mapping

| Upstream prefix | Local prefix | Files |
| --- | --- | ---: |
| `deps/hardware-level/src/alkaid/rtl/core/` | `soc/rtl/alkaid/cpu/` | 40 |
| `deps/hardware-level/src/alkaid/rtl/subsys/` | `soc/rtl/alkaid/fabric/` | 16 |
| `deps/hardware-level/src/alkaid/rtl/utils/` | `soc/rtl/alkaid/memory/` | 13 |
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
