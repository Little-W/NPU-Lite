# RV64 bare-metal NPU smoke validation

Validation was run in the isolated worktree on 2026-09-06 with Verilator 5.040
and the offline `riscv64-unknown-elf-gcc` 15.1.0 toolchain. `TMPDIR` and all
build outputs were kept below the worktree `.work/` directory. No Vivado
command was run.

## Executable result

The clean full-system run was:

```sh
export TMPDIR="$PWD/.work/tmp"
NPU_SOC_MAX_CYCLES=300000 make -C SOC sim-smoke
```

It built RV64 `rv64im_zicsr/lp64` software, loaded the ITCM/DTCM images, and
completed with:

```text
SOC_NPU_SMOKE_BOOT
SOC_NPU_SMOKE_PASS
VERILATOR_SOC_SMOKE_PASS cycles=149745 accepted=4 dma_done=3 matrix_done=1
```

The application compares every element of the 16×16 INT32 result after the
final DMA writeback. UART PASS alone is insufficient: the C++ harness also
checks the command and engine handshake counts above.

## DTCM write-controller regression

The system test initially failed while submitting command 4 even though the
NPU response FIFO returned the correct command ID and success status. The NPU
DMA had overwritten the CPU stack. The copied PDRAM controller failed to retire
the write descriptor when an empty queue accepted AW and the last W beat in the
same cycle. A later split transaction reused that stale address.

The fix advances `w_rd_ptr` for every accepted last beat. The minimal directed
regression runs:

```sh
make -C SOC sim-pdram
```

and reports:

```text
TB_PDRAM_AXI_CONTROLLER_PASS
```

`LOCAL_PATCHES.tsv` records this upstream delta and the two Verilator image-path
typing changes.

## Other passing checks

```text
make -C driver test              PASS (driver, TVM runtime mock, panel tests)
make -C SOC smoke-software       PASS (linker layout checks included)
make -C SOC lint-smoke           PASS (no Verilator errors)
make -C SOC manifest-check       PASS (136 current snapshot files)
make -C SOC filelist-check       PASS (three repository-relative file lists)
make -C SOC npu-source-guard     PASS (canonical root NPU only)
make -C SOC lint-write-adapter   PASS
make -C SOC sim-write-adapter    PASS (273 writes, 134 downstream bursts)
make -C SOC npu-header-check     PASS (C11, -Wall -Wextra -Werror)
make -C SOC lint-alkaid          PASS (no Verilator errors)
make -C SOC lint-integration     PASS (no Verilator errors)
make -C SOC check                PASS
git diff --check                PASS
```

Integrated lint still reports nonfatal warnings inherited from the pinned
Alkaid snapshot and canonical NPU base, including unnamed generate blocks,
RV64 width extensions/truncations, two unused interconnect clock/reset outputs,
and five missing NPU top-level hazard/pending-write connections. The active
smoke elaborates and runs despite these warnings; they remain visible through
`-Wno-fatal` and are not claimed as resolved here.

## Scope remaining

This milestone uses a deterministic driver-level GEMM rather than TVM-generated
AOT code. PLIC delivery of the three NPU interrupts, external-memory DMA,
RT-Thread Nano, the tiny generated model, and Qwen deployment remain future
milestones.
