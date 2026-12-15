# RV64 bare-metal NPU smoke validation

## Alkaid dev CPU integration

With Alkaid `79083289`, `make -C soc sim-smoke-ddr` exercised the direct
ITCM and DTCM ports, the DTCM AXI port, general DMA and the generated NPU
matrix operation. The 256-bit DDR timing model was enabled. The run reached
`SOC_NPU_SMOKE_PASS` at 287,714 cycles with 3 DDR read transactions
and 3,329 DDR write transactions. It checked the complete 16-by-16 output
against the scalar result. The programmed NPU interrupt also reached the RV64
external interrupt handler in the separate MQR4 test.

See [UPSTREAM.md](UPSTREAM.md) for source revisions and SoC configuration.

## Original RV64 integration

Validation was run in the isolated worktree on 2026-09-06 with Verilator 5.040
and the Alkaid offline `riscv64-unknown-elf-gcc` toolchain under
`/media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open/`. `TMPDIR`
and all build outputs were kept below the worktree `.work/` directory. No
Vivado command was run.

## Executable result

The clean full-system run was:

```sh
export TMPDIR="$PWD/.work/tmp"
make -C soc sim-smoke
```

The full SoC build used `-O3 -march=native` and 12 build jobs. Separate models
were generated and launched with 1, 2, 4, 8, and 12 simulation threads. All
produced the same cycle count and protocol result. The measured smoke runtime
on the 8-core/16-thread i7-11800H host was:

| Verilator threads | Wall time | Host CPU time |
| ---: | ---: | ---: |
| 1 | 5.03 s median | 5.01--5.04 s |
| 2 | 4.88 s median | 9.75--10.13 s |
| 4 | 5.78 s | 23.11 s |
| 8 | 6.99 s | 55.85 s |
| 12 | 11.35 s | 130.24 s |

Two simulation threads are therefore the default. Twelve jobs remain the
build default, where they reduce compile latency without introducing an
`eval()` synchronization barrier on every simulated time slot. A 12-thread
model remains available explicitly with `VERILATOR_THREADS=12` for later
partitioning or profile-guided experiments.

It built RV64 `rv64im_zicsr/lp64` software, loaded the ITCM/DTCM images, and
completed with:

```text
SOC_NPU_AOT_BOOT
SOC_GENERAL_DMA_PASS
SOC_NPU_AOT_PASS
SOC_NPU_SMOKE_PASS
VERILATOR_SOC_SMOKE_PASS cycles=313982 accepted=4 dma_done=3 matrix_done=1
```

The application runs a generated `16x16x16` packed INT4 Direct MatMul and
compares every element of the 16×16 INT32 result after the final DMA writeback.
UART PASS alone is insufficient: the C++ harness also checks the command and
engine handshake counts above.

## Qwen3 mixed-precision package in simulated DDR

The Qwen checkpoint target maps the real 822,013,568-byte deployment package
into the simulation-only DDR backing store. The RV64 application then reads it
through the CPU data AXI port and the complete SoC interconnect; the DPI layer
only supplies the bytes behind the DDR controller. Run it with:

```sh
make -C soc sim-llm-package \
  NPU_SOC_QWEN_PACKAGE="$PWD/.work/qwen3_int4/qwen3_mixed_group32.npu"
```

The checked run completed in 1,531,117 cycles and 13,074 DDR word reads. It
validated all 582 tensor records, the 114 BF16 / 84 INT8 / 234 FP32 / 150 INT4
kind distribution, calculated the first embedding RMSNorm, quantized its first
32 activations to packed INT4, and executed the first real layer-0 Q-projection
tile on the NPU. The hardware tile is `1×32 INT4 × 32×16 INT4 -> 1×16 INT32`;
the harness also requires four command accepts, three DMA completions, and one
matrix completion. Its independent checkpoints are:

```text
SOC_QWEN_CHECKPOINT:HEADER_FNV1A:170BC826
SOC_QWEN_CHECKPOINT:TENSOR_TABLE_FNV1A:1268F563
SOC_QWEN_CHECKPOINT:EMBED_TOKEN_151643_FNV1A:11D8A38F
SOC_QWEN_CHECKPOINT:LAYER0_INPUT_NORM_FNV1A:C599CFE3
SOC_QWEN_CHECKPOINT:LAYER0_Q_INT4_HEAD_FNV1A:6E3BA92D
SOC_QWEN_CHECKPOINT:LAYER0_Q_SCALE_HEAD_FNV1A:C663119D
SOC_QWEN_CHECKPOINT:LAYER0_GATE_INT8_HEAD_FNV1A:5063330E
SOC_QWEN_CHECKPOINT:LAYER0_RMS_INVERSE_BITS:41FFC018
SOC_QWEN_CHECKPOINT:LAYER0_RMS_OUTPUT_FNV1A:C4A8B0E2
SOC_QWEN_CHECKPOINT:LAYER0_Q_G0_A_SCALE_BITS:3DEA1A13
SOC_QWEN_CHECKPOINT:LAYER0_Q_G0_INT32_FNV1A:F9E87BBD
SOC_QWEN_PACKAGE_PASS
VERILATOR_SOC_QWEN_PACKAGE_PASS cycles=1531117 ddr_reads=13074 accepted=4 dma_done=3 matrix_done=1
```

This proves that the high 64 GiB physical window, large package mapping,
mixed-precision metadata, selected high-offset payloads, embedding-to-RMSNorm
calculation, W4 activation packing, generated command stream, and first NPU
projection tile agree bit for bit with the host-side C++ reference. It does
not yet claim a complete Qwen layer result.

## DTCM write-controller regression

The system test initially failed while submitting command 4 even though the
NPU response FIFO returned the correct command ID and success status. The NPU
DMA had overwritten the CPU stack. The copied PDRAM controller failed to retire
the write descriptor when an empty queue accepted AW and the last W beat in the
same cycle. A later split transaction reused that stale address.

The fix advances `w_rd_ptr` for every accepted last beat. The minimal directed
regression runs:

```sh
make -C soc sim-pdram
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
make -C soc smoke-software       PASS (linker layout checks included)
make -C soc lint-smoke           PASS (no Verilator errors)
make -C soc manifest-check       PASS (136 current snapshot files)
make -C soc filelist-check       PASS (three repository-relative file lists)
make -C soc npu-source-guard     PASS (canonical root NPU only)
make -C soc lint-write-adapter   PASS
make -C soc sim-write-adapter    PASS (273 writes, 134 downstream bursts)
make -C soc npu-header-check     PASS (C11, -Wall -Wextra -Werror)
make -C soc lint-alkaid          PASS (no Verilator errors)
make -C soc lint-integration     PASS (no Verilator errors)
make -C soc check                PASS
git diff --check                PASS
```

## SoC DMA and NPU interrupt integration

2026-09-08 增加 APB 槽位 8 的通用内存搬运 DMA，并把聚合后的 NPU 中断接到
PLIC。中断编号固定为通用 DMA 11、NPU 12；NPU ISR 通过控制口读取
`IRQ_STATUS[2:0]` 区分 done、exception 和 error，再按位 W1C 清除。

DMA 定向测试从非对齐源地址 `0x13` 向非对齐目的地址 `0x85` 搬运 37 byte，
并从目的地址 `0xc3` 起连续填充 29 byte。它覆盖 8/4/2/1 byte 自动降宽、
不发起 AXI 读的填充模式、完成中断和 W1C 清除：

```text
make -C soc sim-soc-dma        PASS (copy_bytes=37 fill_bytes=29)
make -C soc filelist-check     PASS
make -C soc lint-alkaid        PASS (no Verilator errors)
make -C soc lint-integration   PASS (no Verilator errors)
```

通用 DMA 直接连接 `axi_interconnect` 的 M3，NPU DMA 保持独立 M2。裸机 smoke
通过 APB 编程 M3 在 DTCM 内执行另一组非对齐 37 byte 搬运，CPU 校验结果后继续
完成 NPU INT4 MatMul。该 smoke 已切换到编译器生成的 runtime-free 入口；arena
清零、常量/输入 staging 和输出搬运均通过 M3 通用 DMA 回调完成，随后由 NPU M2
执行计算。仿真在 270,349 周期输出 `SOC_NPU_SMOKE_PASS`。

## Whole-SoC VCS FGP experiment

The Qwen chat firmware was also run through a VCS build of the complete RV64
SoC, including CPU, caches, AXI fabric, simulated DDR and the NPU.  The VCS
testbench uses the same TCM images and mmap-backed 822,304,448-byte deployment
package as the Verilator test.  It decodes the physical UART stream, checks
firmware PASS/FAIL markers, and reports command, DMA, Matrix and Complex
counters.  VCS compilation used `-j12`; runtime parallelism used an FGP build
and `-fgp=single_socket_mode,num_cores:N`.

All measured variants reached the same one-million-cycle PC and DDR read count:

| Simulator | Runtime allocation | Wall time / 1M cycles | Host CPU |
| --- | ---: | ---: | ---: |
| Verilator | 2 threads | 17.96 s | about 199% |
| VCS FGP | 2 cores | 58.46 s | 94% |
| VCS FGP | 3 cores | 57.01 s | 95% |
| VCS FGP | 4 cores | 56.81 s | 95% |
| VCS FGP | 8 cores | 61.19 s | 91% |

The current FGP partition does not expose useful whole-SoC parallelism.  Four
cores were only 2.8% faster than two, while eight cores regressed.  The
two-thread Verilator model remains about 3.16 times faster for this workload.
VCS FGP remains available as an independent simulator cross-check, but is not
the preferred long-running Qwen backend without a new manual partition.

Integrated lint still reports nonfatal warnings inherited from the pinned
Alkaid snapshot and canonical NPU base, including unnamed generate blocks,
RV64 width extensions/truncations, two unused interconnect clock/reset outputs,
and five missing NPU top-level hazard/pending-write connections. The active
smoke elaborates and runs despite these warnings; they remain visible through
`-Wno-fatal` and are not claimed as resolved here.

## AXI FIFO refresh

2026-09-08 synchronized the AXI changes from Alkaid commits `efbf9584` and
`1cd31d64`. The old `axi_lite_pingpong.sv` name was replaced by
`axi_full_pingpong.sv`; all five AXI4-Full channels retain their complete metadata.
`STAGES=1` is one registered head/tail double-buffer stage and `STAGES=2`
cascades two such stages, so the parameter denotes latency rather than FIFO
capacity. The NPU boundary now blocks a second AW until the active write's B
response is captured. The locally added M3 general-DMA path remains in the
interconnect.

The refreshed RTL passed provenance, file-list and integration checks, then a
full CPU/NPU SoC smoke:

```text
make -C soc manifest-check filelist-check lint-alkaid lint-integration  PASS
make -C soc sim-smoke                                                  PASS
SOC_NPU_AOT_BOOT
SOC_GENERAL_DMA_PASS
SOC_NPU_AOT_PASS
SOC_NPU_SMOKE_PASS
VERILATOR_SOC_SMOKE_PASS cycles=265022 accepted=4 dma_done=3 matrix_done=1
```

## 1 MiB NPU L1 closure

The K325T integration now instantiates exactly 1 MiB of NPU L1 storage. The
RTL, CModel, compiler, driver and SoC software capability constants use the
same limit. The engine smoke tests also exercise a DMA destination at
`0x0ff300`, close to the upper boundary, so a test can no longer pass by
silently relying on the former extra 512 KiB.

The synchronized Matrix/Vector boundary additionally registers the complete
16-lane shared-PE response. This inserts one response cycle and cuts the long
array-accumulator-to-Vector-control combinational path. The dedicated
Matrix/Vector concurrency test and the matrix stream test pass with unchanged
grant counts and results.

## Scope remaining

Compiler-generated use of the general DMA, physical external-memory-controller
integration, RT-Thread Nano, and full Qwen layer execution remain future
milestones.

### VU13P 扩容后的 200 MHz 功能入口

```bash
make -C soc sim-smoke-ddr CROSS_COMPILE=/usr/bin/riscv64-unknown-elf-
```

该入口把生成程序工作区置于高地址 DDR，并要求 NPU 确实读写该区域。DDR 的行等待和拍间隔均启用，全部 256 个 W4A8 输出逐项比较。`sim-smoke` 保留片内工作区的快速检查；两者默认以 200 MHz 推进模拟时钟，前者的通过不表示 FPGA 布线时序或整模型速度通过。
