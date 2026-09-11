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
| `tvm-uvm-direct-gemm-e2e` | TVM Relax fixed-shape matrix multiplication | `[64,511] × [511,64]` INT8 `relax.matmul`, host panel packing, `DIRECT_GEMM`, and every INT32 output byte |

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

The five standard model artifacts may use implemented opcodes `0..34`. The
generator rejects opcodes outside this legacy artifact profile, including
`11` (`DMA_GATHER_ND`), `29` (`VROPE`), and `31` (`I2F`). Opcode `35` is reserved for the separate
Direct GEMM fixture, where it denotes `DIRECT_GEMM`; values `36..63` are
rejected. Opcodes `33` and `34` are the implemented `GEMM_ZERO_LOCAL` and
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

## 验证目录与依赖

UVM 源码、用例配置、生成的模型文件和日志均位于
`/home/etc/FPGA/Transformer_NPU/verif`。`rtl.f` 直接引用同一仓库的
`/home/etc/FPGA/Transformer_NPU/rtl`，不再复制 RTL，也不依赖项目外部的
运行副本。

`verif/vendor/tvip-axi/` 包含 TVIP-AXI 及其 `tue`、`tvip-common` 依赖；
首次获取仓库后应确认这两个子目录存在。编译器和 CModel 分别从同仓库的
`compiler/`、`cmodel/` 读取。

The default Make variables can be overridden when the NPU tree is elsewhere:

```bash
make artifacts NPU_ROOT=/path/to/NPU
```

## Running the tests

## TVM Relax RTL tests

The TVM RTL targets use a separate artifact path:

```bash
cd /home/etc/FPGA/Transformer_NPU/verif
make tvm-uvm-model-e2e
```

The fixture source is a fixed-shape Relax module. `partition_for_transformer_npu`
selects its constant-weight `relax.matmul`, and `RunCodegen` writes the NPU
instruction image, constant image, and runtime data. The UVM converter reads
those TVM files directly. It does not consume `verif/models/*.json` or an
artifact emitted by `generate_npu_model_e2e.py`.

The NPU executes the following operation in every current TVM fixture:

| Model | NPU instruction work | CPU/DPI continuation checked after the RTL result |
|---|---|---|
| Transformer | token QKV projection (`relax.matmul`) | bias add, scaled attention score, Softmax, attention value sum, output projection |
| RNN | input affine matrix product (`relax.matmul`) for four steps | bias add, recurrent affine product, Tanh, each hidden state |
| GRU | three input gate products (`relax.matmul`) for four steps | bias add, update/reset Sigmoid, candidate Tanh, each hidden state |
| LSTM | four input gate products (`relax.matmul`) for four steps | bias add, four gate functions, each cell state and hidden state |
| CNN | im2col matrix product (`relax.matmul`) | direct 3x3 Conv2D check from source image/kernel, bias add, ReLU |
| Direct GEMM | `[64,511] × [511,64]` INT8 `relax.matmul` lowered to `DIRECT_GEMM` | None; the test compares all 16,384 bytes of the INT32 matrix result with TVM output |

The UVM sequence first compares every INT32 NPU output byte with the
TVM fixture result. It then uses the actual RTL output and the TVM bias data
to check every `relax.add` value against `expected_add.hex`. Next it uploads
the unmodified RTL output words to the DPI helper and compares every final
CPU/DPI result with `expected_final.hex`. The CNN helper also independently
recomputes all four convolution positions from the original image and kernel.
Each TVM UVM invocation regenerates its source fixture and converted artifact
before simulation. A passing log contains
`TVM_MODEL_RELAX_ADD_DPI_PASS`, `TVM_MODEL_CPU_DPI_PASS`, and
`MODEL_E2E_PASS` for Transformer, RNN, GRU, LSTM, and CNN. The Direct GEMM
fixture has no CPU/DPI continuation; its passing log contains
`MODEL_E2E_PASS`, 16,392 AXI Master read beats, 2,048 AXI Master write beats,
and zero UVM errors and fatal reports.

Run only the Direct GEMM RTL case:

```bash
cd /home/etc/FPGA/Transformer_NPU/verif
make tvm-uvm-direct-gemm-e2e
```

## Latest TVM-to-RTL run

The following results were generated on 2026-08-02 by:

```bash
make -C /home/etc/FPGA/Transformer_NPU/verif tvm-uvm-model-e2e
```

| Model | NPU output bytes checked | Final CPU/DPI values checked | Result |
|---|---:|---:|---|
| Transformer | 36 INT32 values | 12 | Passed; UVM error/fatal = 0/0 |
| RNN | 16 INT32 values | 16 | Passed; UVM error/fatal = 0/0 |
| GRU | 48 INT32 values | 16 | Passed; UVM error/fatal = 0/0 |
| LSTM | 64 INT32 values | 32 | Passed; UVM error/fatal = 0/0 |
| CNN | 8 INT32 values | 8 | Passed; UVM error/fatal = 0/0 |
| Direct GEMM | 4,096 INT32 values (16,384 bytes) | Not applicable | Passed; UVM error/fatal = 0/0 |

For the five application models, the RTL result is first compared with the
TVM `relax.matmul` result. The model-specific `relax.add` values and the
final CPU/DPI outputs are then compared with the generated expected data.

The Direct GEMM case also records two testbench-only signals. Its `[64,511] ×
[511,64]` INT8 product produced 2,048 Direct Array computation cycles, equal
to the decoded command expectation. The array was active for 2,274 cycles.
Measured from first command submission through the FENCE response, the full batch took 70,247 cycles: 43,319 cycles before the Direct Array was active, 2,274 active Direct Array cycles, and 24,654 cycles after it completed. The computation-cycle share of that complete interval was `2048 / 70247 = 2.9%`. The decrease before array execution comes from a two-entry response queue between AXI read data and synchronous L1 writes: a new read response can be accepted while the preceding word is being written into L1. The interval includes command transfer, task scheduling, the two packed input DMA transfers, array calculation and the INT32 result DMA transfer. It is deliberately reported separately from the Direct Array-only `2048 / 2274 = 90.1%` figure.

Generate all compiler and CModel artifacts:

```bash
cd /home/etc/FPGA/Transformer_NPU/verif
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

每个模型使用独立的 BMS 工作目录，因此日志不会被后续模型覆盖。Transformer
用例的默认调用等价于：

```bash
make transformer-e2e \
  BMS_FLAGS='--lxc-run -c -s 1'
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
