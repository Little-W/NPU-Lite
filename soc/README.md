# RV64 NPU SoC

`soc/` integrates the canonical Transformer NPU with the RV64 Alkaid platform
pinned at commit `de2d866be6fce3e865a9d776f969efb4e35fb57f`.

## NPU 与 DDR 数据总线宽度

总线宽度在构建或综合前配置，支持 **64、128、256 bit**，不改变 CPU 的 RV64 数据宽度。

| 参数 | 范围 | 默认值 | 作用 |
| --- | --- | --- | --- |
| `npu_single_core_top.AXI_M_DATA_W` | 64 / 128 / 256 | 64 | 独立 NPU 的外存主端口；DMA 和程序 fetch 使用同一宽度 |
| `npu_rv64_soc_top.NPU_AXI_DATA_WIDTH` | 64 / 128 / 256 | 256 | SoC 内 NPU 外存主端口 |
| `npu_rv64_soc_top.SYSTEM_AXI_DATA_WIDTH` | 64 / 128 / 256 | 256 | SoC DDR 主干；与 NPU 宽度不同时由适配器转换 |

SoC Makefile 将同名变量传给顶层参数，并按两种宽度区分构建目录。例如在仓库根目录执行：

```bash
make -C soc sim-smoke-ddr NPU_AXI_DATA_WIDTH=256 SYSTEM_AXI_DATA_WIDTH=256
make -C soc sim-smoke-ddr NPU_AXI_DATA_WIDTH=128 SYSTEM_AXI_DATA_WIDTH=256
make -C soc sim-smoke-ddr NPU_AXI_DATA_WIDTH=64 SYSTEM_AXI_DATA_WIDTH=256
```

指令编码仍为 cmd128：64-bit 总线用两拍组装一条，128-bit 总线每拍接收一条，256-bit
总线每拍最多接收两条。指令缓存使用两个独立的 1R1W RAM bank 同拍写入两条指令；执行端
保持按序逐条发射。程序首地址只要求 16-byte 对齐，256-bit fetch 自动处理首拍偏移、尾部
多取数据以及 4 KiB 边界。这里提升的是指令读取能力，不代表执行端变成双发射。

DMA 的物理拍宽、byte strobe 和 burst 地址步长随参数变化。CPU、MMIO 和片上 64-bit
目标保持原有宽度。200 MHz 下单条 64/128/256-bit 端口的原始带宽分别为 1.6/3.2/6.4 GB/s；
实际吞吐还受 DDR 延时、仲裁和计算调度影响。

三种宽度的 MIF、完整 fetch 回归入口为：

```bash
make -C rtl/memory native-width-test native-fetch-test BUILD_JOBS=32
```

## Executable milestone

The active Verilator smoke now boots RV64 code from ITCM, initializes UART,
uses the canonical C driver and generated static-AOT entry to submit four 128-bit
commands, and checks a real `16×16×16` packed INT4 GEMM:

1. DMA packed A from DTCM to L1BUF;
2. DMA packed B from DTCM to L1BUF;
3. execute `MATRIX_DIRECT_GEMM`;
4. DMA 256 INT32 results from L1BUF to DTCM;
5. unpack and compare all 256 results on the CPU.

The testbench accepts success only after UART emits `SOC_NPU_AOT_PASS` and
`SOC_NPU_SMOKE_PASS`, and it
has observed four command accepts, three DMA completions and one matrix
completion. The command image, constants, bindings and straight-line C wrapper
are generated through the TVM external-codegen backend and run without TVM,
Python or `npu_tvm_runtime` on the target. Arena initialization and
weight/input/output staging use the SoC general DMA through platform callbacks.

## Memory and MMIO map

| Address range | Use |
| --- | --- |
| `0x8000_0000`–`0x8001_ffff` | 128 KiB ITCM, code and read-only data |
| `0x8010_0000`–`0x8010_5fff` | 24 KiB DTCM, data/BSS/heap |
| `0x8010_6000`–`0x8010_dfff` | 32 KiB NPU DMA arena, 256-byte aligned |
| `0x8010_e000`–`0x8010_ffff` | 8 KiB stack |
| `0x8400_4000` | UART0 |
| `0x8400_8000`–`0x8400_8fff` | SoC 通用 DMA 控制寄存器 |
| `0x9000_0000`–`0x90ff_ffff` | NPU control aperture |

The derived linker script enforces the three DTCM regions with link-time
`ASSERT`s. The DCache is write-through for CPU stores. Every completed NPU or
general-DMA write invalidates its tags before the waiting CPU resumes, so DMA
writeback cannot leave stale CPU cache lines. Platform cache callbacks also
issue ordering fences. NPU DMA 直接连接互连 M2，通用 DMA 直接连接 M3；两者均可
访问 DTCM，启用行为级 DDR 时也可访问对应的高地址窗口。

通用 DMA 的 `CONTROL`、`STATUS`、源地址、目的地址、长度、已传输字节、错误码和填充值
寄存器位于槽位 8。对齐搬运每次使用 64 bit；任一端未对齐或尾部不足 8 byte 时
自动退化为 32/16/8 bit。`CONTROL.FILL` 可跳过读通道，用一个字节填充值初始化
任意地址和长度的区域。互连在 DMA 写响应完成时自动
使 CPU DCache 失效，软件在所有权切换前后执行顺序栅栏。

PLIC 源 11 为通用 DMA，源 12 为单路 NPU 中断。NPU 内部的完成、数值异常和
硬件错误保持为 `IRQ_STATUS[2:0]` 原因位，处理函数读取该寄存器后按 W1C 清除，
不再为三类原因占用三个 PLIC 源。

程序级 `PROGRAM_STATUS.DONE/ERROR` 也保持为 LSC 粘滞位，CPU 必须向 `0x0318` 写入
对应位执行 W1C。SoC 平台在每次 arm 新程序前显式清除这两个位，避免上一轮完成状态
误触发下一轮等待。

## Default SoC profile

The integrated top defaults to the following 100 MHz RV64 profile. NPU AXI is
enabled because this repository instantiates the NPU; behavioural DDR remains
disabled unless a simulation testbench explicitly enables it.

| Group | Defaults |
| --- | --- |
| Core | `XLEN=64`, `PIPELINE_STAGES=5`, `PIPELINE_TARGET_CLK_MHZ=100` |
| ISA | `Zba/Zbb/Zbs/Zbc=1`, `C=0`, `A=0`, misaligned data access enabled |
| Core data path | LSU hot cache `64×1`, CSR read predecode enabled |
| AXI | master stages `1`, slave stages `1`, NPU AXI enabled |
| ICache | enabled, 2048 entries, 2 ways, 4 outstanding, prefetch disabled |
| DCache | enabled, 4096 entries, 2 ways, 4 outstanding, prefetch enabled |
| Memory | unregistered DTCM read data, behavioural DDR disabled |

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
soc/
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
under `soc/`.

## Build and test

The offline RV64 toolchain is expected at `.work/toolchain`; override
`TOOLCHAIN_ROOT` or `CROSS_COMPILE` when needed. Keep temporary compiler files
on a volume with space, for example:

```sh
export TMPDIR="$PWD/.work/tmp"
make -C soc smoke-software
make -C soc lint-smoke
NPU_SOC_MAX_CYCLES=300000 make -C soc sim-smoke
make -C soc sim-pdram
make -C soc sim-soc-dma
make -C soc check
```

The full SoC `sim-smoke` and `sim-llm-package` targets compile generated
Verilator code and their C++ harnesses with `-O3 -march=native`. They default
to 12 parallel build jobs and a 2-thread Verilated model. The simulation
thread count is based on measured runtime for this RTL; requesting 4--12
threads adds more synchronization cost than useful parallel work. Override
`VERILATOR_BUILD_JOBS` and `VERILATOR_THREADS` on the make command line when a
different host or design partition measures better with another setting.

`make -C soc check` runs provenance, file-list and duplicate-source guards,
adapter lint/simulation, the PDRAM regression, header checking, and Alkaid plus
integrated lint. `sim-smoke` is separate because compiling the full timed model
is substantially more expensive.

Outstanding system work includes connecting the general DMA to the compiler's
generated copy steps, RT-Thread Nano, and full Qwen deployment. No Vivado flow
is part of this milestone.
