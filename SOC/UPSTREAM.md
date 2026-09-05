# Upstream provenance

## Alkaid snapshot

- Source repository: `git@github.com:Little-W/alkaid_simulator.git`
- Local source used for extraction: `/media/proj_tmp/alkaid_simulator`
- Commit: `de2d866be6fce3e865a9d776f969efb4e35fb57f`
- Commit subject: `feat(sim): add configurable sparse DDR AXI target`
- Extraction method: each tracked blob was read with
  `git show <commit>:<upstream-path>`; untracked source-worktree files were not
  read into the snapshot.

The 136 copied files are byte-identical to their Git blobs. Their destination,
upstream path, Git blob object ID, and SHA-256 are recorded in
`SOURCE_MANIFEST.tsv`. `SOURCE_SHA256SUMS` supports direct integrity checking
from the repository root.

## Directory mapping

| Upstream prefix | Local prefix | Files |
| --- | --- | ---: |
| `deps/hardware-level/src/alkaid/rtl/core/` | `SOC/rtl/alkaid/cpu/` | 40 |
| `deps/hardware-level/src/alkaid/rtl/subsys/` | `SOC/rtl/alkaid/fabric/` | 16 |
| `deps/hardware-level/src/alkaid/rtl/utils/` | `SOC/rtl/alkaid/memory/` | 13 |
| `deps/hardware-level/src/alkaid/rtl/perips/` | `SOC/rtl/alkaid/perip/` | 27 |
| `deps/hardware-level/src/alkaid/rtl/soc/` | `SOC/rtl/alkaid/soc/` | 1 |
| `deps/hardware-level/src/alkaid/tb_verilator/` | `SOC/sim/verilator/upstream_reference/` | 2 |
| `deps/software-level/bsp/` | `SOC/sw/bsp/` | 35 |
| `deps/tools/split_memory.{sh,py}` | `SOC/tools/` | 2 |

## Deliberately excluded

The snapshot excludes CoreMark, Dhrystone, UVM, Spike/riscv-dv, environment
package submodules, the full RT-Thread tree, FPGA/Vivado project scripts, Apache
TVM, and Qwen host runtime sources. The upstream testbench files are reference
material and are not part of the active RTL file list.

## Local files

Files outside `SOURCE_MANIFEST.tsv` are local integration/build/documentation
files and do not claim byte identity with Alkaid. The canonical NPU sources are
the repository-root `rtl/` and `driver/` trees referenced by relative build
paths.
