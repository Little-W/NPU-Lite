# NPU AXI TVIP model end-to-end tests

This directory contains six model tests and one directed memory-exchange test
for the single-core NPU:

| Make target | Model | Main operations under test |
|---|---|---|
| `finite-l1-dma-e2e` | Directed finite-L1 workload | Nonzero global bases, physical-address range, two system-RAM loads, vector intermediate, system-RAM writeback, L1 slot reuse, reload, and AXI backpressure |
| `finite-l1-model-e2e` | Compiler-scheduled 256-byte L1 workload | Generated C runtime addresses, ten loads, four reloads, seven spills, repeated L1 address reuse, intermediate checks, and final output comparison |
| `transformer-e2e` | Transformer encoder block | Q/K/V projections, attention score/value products, Softmax, residual adds, LayerNorm, GELU, feed-forward projections |
| `rnn-e2e` | Elman RNN cell | input and recurrent matrix products, elementwise add, Tanh |
| `gru-e2e` | GRU cell | update/reset gate matrix products and Sigmoid, candidate projections, final hidden-state update |
| `lstm-e2e` | LSTM cell | four gate matrix products, Sigmoid/Tanh, final cell-state and hidden-state updates |
| `cnn-e2e` | 2-D convolution followed by ReLU | compiler lowering from Conv2D to im2col plus matrix multiplication; no native RTL convolution opcode is required |

Each test starts from a model JSON document. The current compiler generates
128-bit instructions, batch information, weights, input placement, and output
placement. The CModel executes the same command image and supplies the expected
bytes. The artifact generator also compares those bytes with fixed fixture
constants so a CModel change cannot silently redefine a passing result. UVM
then submits each compiler batch through the 64-bit AXI Slave command FIFO with
FIXED bursts, observes the NPU AXI Master memory traffic, and compares every
output byte.

The 128-bit instruction header checked by the artifact generator and UVM is:

| Bits | Field |
|---:|---|
| `[127:122]` | opcode |
| `[121:112]` | command identifier |
| `[111:104]` | wait event 0 |
| `[103:96]` | wait event 1 |
| `[95:88]` | signal event |
| `[87:84]` | flags |
| `[83:82]` | timeout mode |
| `[81:80]` | data type |
| `[79:0]` | inline operation payload |

The data-type field uses fixed codes:

| Code | Meaning |
|---:|---|
| `0` | reserved; the instruction is rejected |
| `1` | INT8 |
| `2` | INT32 |
| `3` | INT16 |

The artifact generator accepts only these three integer types. DMA `COPY_1D`
and `COPY_ND` payload bits `[1:0]`, `TRANSPOSE_2D` payload bits `[5:4]`,
Matrix payload bit `[7]`, and BMM payload bit `[13]` are reserved and must
remain zero. Generated model commands are checked before any binary or hex
artifact is written.

Normal model artifacts may use implemented opcodes `0..34`. The generator
rejects the assigned-but-disabled opcodes `11` (`DMA_GATHER_ND`), `29`
(`VROPE`), and `31` (`VRECIP`), as well as every value from `35` through `63`.
Opcodes `33` and `34` are the implemented `GEMM_ZERO_LOCAL` and
`GEMM_ACCUM_HOLD` operations.

## Finite-L1 DMA exchange

The `finite-l1-dma-e2e` target compiles the NPU instance with a 256-byte L1 buffer. The sequence confirms that address `0x0f8` is usable and that the first beat at `0x100` returns `SLVERR`. It programs nonzero input, weight, work, output, and KV base registers, then restricts AXI Master accesses to `0x10000..0x30ff8`.

Two independent 32-byte INT8 arrays are placed in system RAM. DMA loads them into L1 at `0x00` and `0x40`, and the Vector Engine adds them into the reusable slot at `0x80`. DMA writes that intermediate to system RAM, replaces the same L1 slot with the first input, and reloads the saved intermediate. The test checks every byte after each transfer and confirms that both original system-RAM arrays remain unchanged.

The system-RAM slave inserts deterministic AR, AW, and W backpressure. Its protocol checker requires one-beat INCR transactions with 64-bit aligned addresses, eight-byte transfer size, ID zero, `AxCACHE=4'b0011`, `AxPROT=0`, `AxQOS=0`, and `WLAST=1`. It also checks that address, control, data, and strobe signals remain stable while `VALID=1` and `READY=0`. The four 32-byte loads produce 16 read transactions, and the 32-byte writeback produces four write transactions. The sequence checks every read address and every write address, strobe, and 64-bit data beat.

## Compiler-scheduled finite-L1 model

The `finite-l1-model-e2e` target compiles a seven-operation INT8 graph for a 256-byte L1 buffer. Four 32-byte inputs feed two levels of branched additions. The final result is `2 * (a + b + c + d)`. The compiler emits 28 ordered instructions: ten loads, four reloads, seven vector additions, and seven spills. Three L1 addresses are reused, and the largest live allocation occupies 160 of the available 256 bytes.

The physical system-memory base comes from `models/npu_uvm_memory_config.h`. The artifact generator emits the normal C model package, compiles it with that header, and runs a small C reader that writes `runtime_address_config.hex`. The UVM sequence loads this C-produced file, compares it with the fixture metadata, programs the five base registers and the allowed AXI address range, then reads every register back before task submission. Python selects region numbers and offsets but does not select the SoC physical base.

The UVM system-RAM model applies AXI backpressure while DMA moves data between system memory and L1. The test compares 21 L1 snapshots, verifies every one of the 56 read beats and 28 write beats lies in `0x10000..0x10500`, and compares all 32 final output bytes with both the CModel result and a fixed expected array. A pass also requires nonzero AR, AW, and W stall counts and zero UVM warnings, errors, and fatal reports.

## Model fixtures

### Transformer

The fixture uses two different token rows:

```text
x = [[ 2, -1, 3, 0],
     [-2,  4, 1, 3]]
```

The block contains one-head self-attention, two residual additions, two
LayerNorm operations, and a GELU feed-forward section. Its expected output is:

```text
y = [[ 7, -8, 13, -14],
     [-3,  4,  1,   5]]
```

The non-identical rows make token mixing errors, row-selection errors, and
incorrect normalization behavior visible.

The Transformer UVM case submits the compiler-generated batches directly. The current fixture contains 30 instructions in batches of `[8,8,8,6]`, which checks simultaneous task admission, event waits, slot reuse, and completion ordering.

### RNN

The RNN cell computes:

```text
h_t = tanh(x_t W_x + h_(t-1) W_h)
```

For `x_t=[5,-3,2]` and `h_(t-1)=[-2,4,1]`, the expected INT8 state is
`h_t=[2,-2,0]`.

### GRU

RTL computes the update gate `z`, reset gate `r`, input candidate projection,
and recurrent candidate projection. The software-assist DPI function then
performs the cell-state expression one lane at a time:

```text
n_t = tanh(candidate_x + r * candidate_h)
h_t = z * h_(t-1) + (1 - z) * n_t
```

All decoded gate values and the final `h_t` are checked:

```text
z           = [ 87, 80, 109]
r           = [105, 80,  64]
candidate_x = [  2, -2,   2]
candidate_h = [ -2,  1,  -3]
h_t         = [ -1,  3,  -2]
```

### LSTM

RTL computes the input, forget, candidate, and output gates. The DPI function
performs:

```text
c_t = f_t * c_(t-1) + i_t * g_t
h_t = o_t * tanh(c_t)
```

The test checks all four hardware gate arrays and both final states:

```text
i   = [105, 56, 113]
f   = [ 48, 48,  80]
g   = [ 59, 59,  31]
o   = [ 64, 41, 105]
c_t = [  2,  0,   3]
h_t = [  1,  0,   2]
```

### CNN

The input is an NHWC tensor with shape `[1,4,4,1]`. A `2x2` kernel with two
output channels produces `[1,3,3,2]` features, followed by ReLU. The compiler
must emit matrix, vector, and DMA instructions only; an RTL Conv2D
instruction is neither expected nor accepted by this test.

```text
y = [4,6,0,0,3,0,5,0,3,0,0,11,0,4,6,10,4,0]
```

## Ordered FP32 recurrent calculations

GRU and LSTM use hardware for the large integer matrix and gate work. Their
small state-update expressions run in the DPI C helper to represent the
software portion of deployment.

The Python golden generator rounds every arithmetic step back to FP32. The DPI
C helper uses explicit FP32 helper functions, and VCS compiles it with:

```text
-ffp-contract=off -fno-fast-math
```

These options prevent fused contraction and unsafe floating-point
reassociation. Both implementations use nearest-even integer encoding and
INT8 saturation.

## Preparing the shared simulation directory

The licensed simulator container reads `/home/yusen/opt/axi_tvip_test`. Keep
the editable source in `/home/etc/FPGA/Transformer_NPU/axi_tvip_test`, copy it to that location, then copy
the current RTL source into its runtime-only `npu_rtl` directory. The
`npu_rtl` directory is intentionally ignored by Git.

The compiler and CModel are read from:

```text
/home/etc/FPGA/Transformer_NPU/compiler
/home/etc/FPGA/Transformer_NPU/cmodel
```

One explicit refresh sequence is:

```bash
mkdir -p /home/yusen/opt/axi_tvip_test
rsync -a --delete \
  --exclude npu_rtl \
  --exclude build \
  --exclude generated_models \
  --exclude test_lib/debug \
  --exclude vendor/tvip-axi/tue \
  --exclude vendor/tvip-axi/tvip-common \
  /home/etc/FPGA/Transformer_NPU/axi_tvip_test/ \
  /home/yusen/opt/axi_tvip_test/
rsync -a --delete --exclude syn \
  /home/etc/FPGA/Transformer_NPU/rtl/ \
  /home/yusen/opt/axi_tvip_test/npu_rtl/
```

Both destination paths in these commands are dedicated copies. Do not point
either command at the editable NPU source tree.

The two vendor exclusions preserve the pinned `tue` and `tvip-common` trees already installed in the shared runtime copy. To prepare a new runtime directory, run `vendor/tvip-axi/setup_submodules.sh` there before compiling.

The default Make variables can be overridden when the NPU tree is elsewhere:

```bash
make artifacts NPU_ROOT=/path/to/NPU
```

## Running the tests

Generate all compiler and CModel artifacts:

```bash
cd /home/yusen/opt/axi_tvip_test
make artifacts
```

Run the generator instruction checks:

```bash
make generator-test
```

Run one model:

```bash
make finite-l1-model-e2e
make transformer-e2e
make rnn-e2e
make gru-e2e
make lstm-e2e
make cnn-e2e
```

Run the directed finite-L1 DMA exchange:

```bash
make finite-l1-dma-e2e
```

Run all six in order:

```bash
make model-e2e
```

The default invocation is equivalent to:

```bash
make transformer-e2e \
  BMS_FLAGS='--lxc-run -w root_tvip -c -s 1'
```

`-c` removes the selected simulator work directory before compilation, and
`-s 1` selects a repeatable random seed. To remove the generated CModel runner
and model artifacts, use:

```bash
make clean
```

## Pass requirements

A model prints `MODEL_E2E_PASS` only after all of the following checks succeed:

1. The 128-bit instruction header and opcode values are valid.
2. Every compiler batch is submitted with the expected command identifiers.
3. Command responses, fence completion, query results, and acknowledgements are
   correct.
4. Every hardware output byte equals the CModel result.
5. GRU/LSTM software-assisted final states equal the stepwise FP32 golden data.
6. AXI Master read/write activity reaches the required counts.
7. No AXI protocol fault, watchdog request, exception interrupt, error
   interrupt, UVM error, or UVM fatal is present.

Any failed item prints `MODEL_E2E_FAIL`, raises a UVM fatal report, and returns a
failed simulation result.

The directed memory test prints `FINITE_L1_DMA_PASS` and `FiniteL1DmaEpilog: Passed` only when all byte comparisons, transaction traces, backpressure checks, and final NPU status checks pass.

The simulation log contains the exact input arrays, hardware actual/expected
arrays, recurrent final states, command and batch counts, AXI Master read/write
counts, and the UVM severity summary.

## Generated files

`generated_models/<model>/` is recreated from source and is not committed. The
binary and hexadecimal files below are testbench serialization formats. They
do not replace the deployment compiler's C configuration, instruction-array,
and weight-array output. The important test files are:

| File | Content |
|---|---|
| `commands.bin` / `commands.hex` | little-endian 128-bit instruction image |
| `batches.bin` / `batches.hex` | command count for each compiler batch |
| `weights.bin` | packed constant image |
| `system_init.hex` | sparse preload image for constants and fixture inputs |
| `expected.bin` / `expected.hex` | CModel output followed by optional GRU/LSTM software output |
| `metadata.hex` | fixed-size UVM descriptor for addresses, sizes, and counts; batch sizes remain in `batches.hex` |
| `manifest.json` | human-readable model, command, tensor, hash, and expected-value summary |
