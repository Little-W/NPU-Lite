# Verilator simulation

`upstream_reference/` preserves the Alkaid testbench snapshot and is excluded
from active file lists.

The active system test consists of `tb_npu_rv64_soc.sv` and
`tb_npu_rv64_soc.cpp`. It loads the bare-metal ITCM/DTCM images, drives a 200 MHz
clock, decodes physical UART TX, and validates these internal protocol totals
before accepting the software PASS marker:

- eight NPU command accepts;
- four DMA completions;
- one matrix completion.

Several copied Alkaid flops use a 1 ns clock-to-Q simulation delay. The C++
harness therefore advances Verilator time in 500 ps steps through each 2.5 ns
half-cycle; skipping those timed events can make the CPU advance its fetch PC
without valid instructions.

Run the system test with:

```sh
make -C soc lint-smoke
NPU_SOC_MAX_CYCLES=1000000 make -C soc sim-smoke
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

## LFM2 static-decode bounded smoke

`tb_npu_rv64_soc_lfm2_static.sv` uses the compiler-produced fixed-position
LFM2 T=17 layout.  It starts the actual RV64 bare-metal image, maps its DDR
artifacts through the AXI DDR DPI hook, and stops once all ten NPU state-init
commands have completed and the first command of the 91,710-command decode
program has been accepted:

```sh
make -C soc sim-lfm2-static-smoke
```

The default artifact root is
`.work/lfm2_static_decode_t17_20260909`; image paths are not fixed in the
testbench.  A different verified build can be selected without editing RTL:

```sh
make -C soc sim-lfm2-static-smoke \
  LFM2_STATIC_DECODE_ROOT=/absolute/path/to/lfm2_static_decode_t17 \
  LFM2_STATIC_APP_BUILD_DIR=/absolute/path/to/soc_app_build_verify \
  LFM2_STATIC_APP_GENERATED_DIR=/absolute/path/to/soc_generated_verify
```

When the packager manifest is present, the target prefers its single
contiguous DDR image.  It validates the manifest's physical base, inclusive
limit and artifact offsets, then mmaps the file once; the image is not copied
into host RAM.  If no manifest exists, the DPI loader falls back to mmap'ing
the separate immutable artifacts from the layout.  A direct image path is also
available for an ad hoc package:

```sh
make -C soc sim-lfm2-static-smoke \
  LFM2_STATIC_DDR_PACKAGE=/absolute/path/to/lfm2.decode_t17.ddr
```

To deliberately exercise the segmented fallback, disable manifest selection:

```sh
make -C soc sim-lfm2-static-smoke LFM2_STATIC_DDR_MANIFEST=
```

This is intentionally a bounded integration test.  A PASS proves state-init
completion and decode scheduling entry, not execution of all 91,710 commands,
argmax generation, or a complete SoC token.

## LFM2 full fixed-position token run

The same compiler artifact can be run through all of its commands by opting
into the full harness mode:

```sh
make -C soc sim-lfm2-static-full
```

The full harness exits successfully only after the state-init program, all
commands in the token program, the bare-metal L1 result read, and UART marker
`SOC_LFM2_STATIC_DECODE_PASS tokens=1` have all occurred.  Its progress lines
include accepted/submitted/completed command counts, DMA completions, mapped
DDR coverage, simulation cycle, and host wall time.  They are explicitly
flushed, so a long-running job can be launched and observed without relying on
terminal buffering:

```sh
mkdir -p .work/logs
log=.work/logs/lfm2_static_full_$(date +%Y%m%d_%H%M%S).log
nohup make -C soc sim-lfm2-static-full >"$log" 2>&1 &
echo "pid=$! log=$log"
tail -f "$log"
```

`LFM2_STATIC_FULL_MAX_CYCLES` defaults to 200,000,000 and can be overridden
for a known artifact.  A timeout is a diagnostic, not a token-pass claim.

## Complex numerical checkpoints

For a diagnostic build of the chat simulator, add
`-DNPU_SOC_COMPLEX_TRACE -Isoc/sim/verilator` to Verilator's RTL arguments and
include `soc/sim/verilator/npu_complex_l1_trace.cpp` in the C++ sources. Normal
builds omit the observer. It records actual committed L1 bank writes, the
accepted cmd128, and each selected Complex task's descriptor and L1 snapshots;
it never supplies memory responses or computed results to the design.

Set `NPU_SOC_COMPLEX_TRACE_PREFIX` to an existing directory plus a filename
prefix, such as `/tmp/npu_trace/task`, and `NPU_SOC_COMPLEX_TRACE_LIMIT` to
1..1024 (default 32). Optional inclusive descriptor-destination filters are
`NPU_SOC_COMPLEX_TRACE_DST_FIRST` and `NPU_SOC_COMPLEX_TRACE_DST_LAST`.
`NPU_SOC_COMPLEX_TRACE_START_AFTER_DST` defers capture until a task with that
destination completes. The observer continues tracking RAM while skipping
tasks. Start on a complete operator sequence; a subset beginning in the middle
of an internal PARTIAL/FINAL reduction cannot reconstruct its private state.

Each completed record produces `.cmd` (16 bytes), `.desc` (256 bytes),
`.before`/`.after` (2 MiB each), and `.info` (five little-endian u32 values:
opcode, command ID, task status, progress low, progress high). `.info` is
written last. Do not synchronize these RAM images to the local machine by
default. After the requested count, `SOC_COMPLEX_TRACE_COMPLETE` precedes an
intentional RTL finish. The chat harness returns nonzero because no chat result
was produced; this is a bounded diagnostic, not a conversation PASS or timeout.

Build and run the offline checker on the remote machine:

```sh
cc -O3 -std=c11 -fno-fast-math -ffp-contract=off \
  -fexcess-precision=standard -Icmodel/include -Icmodel/src \
  soc/tools/replay_complex_l1_trace.c cmodel/src/*.c -lm \
  -o /tmp/replay_complex_l1_trace
/tmp/replay_complex_l1_trace /tmp/npu_trace/task 32
```

The checker uses the same production compact/external command decoders and
Complex kernels as CModel, preserving its internal reduction state across
records. It checks every CModel-declared write byte, including unchanged
values. If a consumed input byte changes between snapshots and is not one of
the kernel's own writes, it reports `COMPLEX_TRACE_INPUT_CHANGED` and returns
2: the admission snapshot cannot establish arithmetic equivalence while an
external writer is modifying operands. The observer does not capture every
intermediate input value; equal endpoint snapshots alone cannot exclude an
overwrite followed by restoration. An input already corrupted by another engine can still pass this
operator check, and stray writes outside the declared locations require
separate coverage. Whole-model checkpoints remain necessary.

For Qwen2.5 final residual chunks, `soc/tools/compare_qwen25_layer_trace.py`
also compares complete INT16 layer outputs against an independent full
CModel-position run. The CModel file contains an output-token u32 followed by
all layer vectors. The tool validates chunk coverage and only consumes records
whose `.info` exists; missing evidence stays incomplete. `--watch` monitors a
running diagnostic, with `--sim-pid-file` optionally detecting an early exit:

```sh
python3 soc/tools/compare_qwen25_layer_trace.py \
  --trace-prefix /tmp/npu_trace/task --cmodel-output /tmp/cmodel-position.bin \
  --report /tmp/layer-comparison.json --watch
```

These diagnostics do not establish 32K conversation quality or token/s. Disable
the observer for throughput measurements and use complete UART text output for
the final timing acceptance.
