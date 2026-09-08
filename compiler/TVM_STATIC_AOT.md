# TVM 固定形状静态 AOT 与 NPU 联合构建

## 1. 最终程序由哪些文件组成

对于裸机 CPU 与自定义 NPU，模型编译在开发主机完成。目标设备上的程序由以下三部分代码共同构建：

- TVM 负责整图优化、量化改写、融合和 CPU/NPU 分区，并从未交给 NPU 的算子生成 CPU C 函数；
- 本项目 Python 后端为每个硬件子图生成分块与面板布局、地址、事件依赖、指令数组、编译期权重和模型专属驱动入口；
- 静态 AOT 生成器把 CPU C 与 NPU 子图连接成一个固定形状的整模型入口。

推荐入口只需要 NPU 薄驱动、寄存器访问、连续 DMA 工作区及 Cache 同步函数，不链接 `npu_tvm_runtime`。兼容入口继续保留旧 TVM 外部函数 ABI，并可链接 `npu_tvm_runtime`。原始模型、Python、TVM 编译器和 NPU 编译器不进入目标程序。目标设备启动后也不会再次分析模型、生成指令或动态计算固定模型参数。

`compiler/tvm_backend/tvm_aot_compiler.py` 调用同目录下的静态 AOT 实现，为固定形状模型生成顺序 C 调度。生成的普通 C 入口不需要 Relax VM、`libtvm_runtime` 或 `tvm-ffi`。

## 2. 真实 TVM AOT 的前置条件

`cmodel` 端到端用例直接调用本项目的 NPU 编译器和 CModel。它会检查指令、驱动和
数值结果，但不会导入 TVM，也不会执行 Relax 的分区与 C 代码生成过程。

TVM 与 CModel 联合用例必须同时具备以下内容：

1. 可导入的 TVM Python 包及其 `libtvm_compiler.so`、`libtvm_runtime.so`；
2. `tvm.relax.backend.contrib.transformer_npu` 后端，其中包含算子识别、NPU 子图划分和 `RunCodegen` 回调；
3. 固定形状的 Relax IRModule；
4. 本项目的驱动、CModel 后端，以及 TVM 输出的 CPU C 文件和 NPU C 文件；仅兼容入口需要 `npu_tvm_runtime`。

首次使用时，在 `tf_2_18` 环境中构建 TVM 及其 Python FFI 扩展。下面的命令把临时文件都放在项目的 `.work` 目录：

```bash
cd /home/etc/FPGA/Transformer_NPU
mkdir -p .work/tmp .work/tvm_ffi_py .work/tvm_ffi_runtime
cmake -S compiler/apache-tvm -B .work/tvm_build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DUSE_LLVM=OFF -DUSE_RPC=OFF \
  -DBUILD_STATIC_RUNTIME=OFF -DTVM_FFI_USE_LIBBACKTRACE=OFF \
  -DUSE_ALTERNATIVE_LINKER:STRING=OFF
ninja -C .work/tvm_build -j6
TVM_PYTHON=$(conda run -n tf_2_18 python -c 'import sys; print(sys.executable)')
cmake -S compiler/apache-tvm/3rdparty/tvm-ffi \
  -B .work/tvm_ffi_py -G Ninja \
  -DPython_EXECUTABLE="$TVM_PYTHON" \
  -DTVM_FFI_BUILD_PYTHON_MODULE=ON \
  -DTVM_FFI_BUILD_TESTS=OFF \
  -DTVM_FFI_USE_LIBBACKTRACE=OFF
ninja -C .work/tvm_ffi_py -j6
cp -a compiler/apache-tvm/3rdparty/tvm-ffi/python/tvm_ffi \
  .work/tvm_ffi_runtime/
cp .work/tvm_ffi_py/core.cpython-310-*.so \
  .work/tvm_ffi_runtime/tvm_ffi/
mkdir -p .work/tvm_ffi_runtime/tvm_ffi/lib \
  .work/tvm_ffi_runtime/tvm_ffi/include \
  .work/tvm_ffi_runtime/apache_tvm_ffi.dist-info
cp .work/tvm_ffi_py/lib/libtvm_ffi*.so \
  .work/tvm_ffi_runtime/tvm_ffi/lib/
cp -a compiler/apache-tvm/3rdparty/tvm-ffi/include/. \
  .work/tvm_ffi_runtime/tvm_ffi/include/
cp -a compiler/apache-tvm/3rdparty/tvm-ffi/3rdparty/dlpack/include/. \
  .work/tvm_ffi_runtime/tvm_ffi/include/
python -c 'from pathlib import Path; p=Path(".work/tvm_ffi_runtime/apache_tvm_ffi.dist-info"); p.joinpath("METADATA").write_text("Metadata-Version: 2.1\\nName: apache-tvm-ffi\\n"); p.joinpath("RECORD").write_text("tvm_ffi/lib/libtvm_ffi.so,,\\ntvm_ffi/lib/libtvm_ffi_testing.so,,\\n")'
```

`USE_ALTERNATIVE_LINKER` 设为 `OFF`，使构建使用系统 GNU `ld`。本机的 `lld`
不能处理系统目标文件中的压缩调试段。构建完成后，`libtvm_compiler.so`、
`libtvm_runtime.so` 和 `libtvm_ffi.so` 位于 `.work/tvm_build/lib/`。

完成前置条件后，可在 `tf_2_18` 环境中运行：

```bash
cd /home/etc/FPGA/Transformer_NPU
TVM_PYTHON_SITE=$(conda run -n tf_2_18 python -S -c \
  'import sysconfig; print(sysconfig.get_paths()["purelib"])')
conda run -n tf_2_18 env \
  TMPDIR="$PWD/.work/tmp" TEMP="$PWD/.work/tmp" TMP="$PWD/.work/tmp" \
  PYTHONPATH="$PWD/.work/tvm_ffi_runtime:$PWD/compiler/apache-tvm/python:$PWD/compiler/tvm_backend:$PWD/compiler/traditional:$PWD/compiler:$TVM_PYTHON_SITE" \
  LD_LIBRARY_PATH="$PWD/.work/tvm_build/lib" \
  python -S -m unittest \
    compiler.tests.test_tvm_relax_partition \
    compiler.tests.test_tvm_static_aot \
    compiler.tests.test_tvm_mixed_host_cmodel_e2e -v
```

完成首次构建后，也可直接运行：

```bash
make tvm-aot-test
```

随后使用固定形状 Relax JSON 生成可与裸机工程共同编译的文件：

```bash
TVM_PYTHON_SITE=$(conda run -n tf_2_18 python -S -c \
  'import sysconfig; print(sysconfig.get_paths()["purelib"])')
conda run -n tf_2_18 env \
  PYTHONPATH="$PWD/.work/tvm_ffi_runtime:$PWD/compiler/apache-tvm/python:$PWD/compiler/tvm_backend:$PWD/compiler/traditional:$PWD/compiler:$TVM_PYTHON_SITE" \
  LD_LIBRARY_PATH="$PWD/.work/tvm_build/lib" \
  python -S compiler/tvm_backend/tvm_aot_compiler.py model.relax.json \
    --output-dir .work/tvm_aot_model \
    --calibration-profile model.relax.calibration.json \
    --array-rows 16 --array-cols 16 \
    --l1-bytes 0x100000 --l1-banks 16
```

本仓库的 TVM 源码包含 `transformer_npu` 后端。该后端自动分区固定形状的整数 MatMul、Add、Multiply、ReLU、Sigmoid、Tanh、GELU、SiLU、Softmax、LayerNorm 和 RMSNorm，并将生成的模型 C 文件与 TVM 的 C 源模块一起导出。模型编译生成的 Add 使用饱和处理。

相连的受支持复合算子会合并成同一个 NPU 外部函数。外部函数只把真实图输出暴露给静态 AOT 调度器，Matrix、requantize 和后续 Complex 算子之间的张量保持在 L1BUF；低层编译器按 32 行块建立事件依赖并交错准入不同引擎的命令。64×16 的校准 `MatMul → Sigmoid` 回归在延迟常量装载策略下生成 `Matrix、requantize、Matrix、requantize、Sigmoid、Sigmoid`，其中两条 Matrix→Complex 边只等待各自覆盖的结果区间。命令准入顺序不构成全局串行屏障，各引擎仍按事件独立推进，不需要 CPU 在算子之间同步或搬运中间结果。

静态 AOT 默认把可支持的 FP32 调用转换为 INT8 QDQ 图。编译器自动读取与输入同目录的 `<Relax 文件主名>.calibration.json`，也可使用 `--calibration-profile` 指定文件。校准文件的 `tensors` 对象必须按 Relax 张量名称给出 `min`、`max`，或直接给出 `scale`、`zero_point`。常量由编译器依据其数值范围转换；运行时张量缺少校准记录时停止导出。已有 QDQ 图保持原有参数，不会再次转换。`--preserve-float` 仅用于明确要求保留 CPU 浮点计算的对照构建。

逐元素 Complex 工作若超过单条指令的行列上限，后端会生成串行依赖的多条硬件任务。传统模型 lowering 已能为带静态量化参数的无 mask Softmax 和 RMSNorm 生成数学等价的多阶段归约程序，最大宽度为 4096；Softmax 使用全局 MAX、全局指数和、输出重放三阶段，RMSNorm 使用全局平方和、输出重放两阶段。同一分片事务在 Complex 准入顺序中保持连续。宽 LayerNorm 仍需要专用的分片 gamma/beta 参数布局，暂不由高层接口生成。

`compiler.tests.test_tvm_mixed_host_cmodel_e2e` 检查“INT8 MatMul 在 NPU 执行、INT32 Add 在 TVM 侧执行，并由另一个 NPU 子图执行饱和 INT8 Add”的完整 CModel 调用，包含连续子图调用、驱动提交、响应、Cache 同步和数值结果检查。TVM 构建关闭 LLVM 时，该用例选择 TVM 的 `c` 目标；启用 LLVM 时自动使用 `llvm` 目标。

### 2.1 Direct Array 的 AOT 条件和运行时处理

后端默认检查每个静态 `MatMul` 或 `Linear`，符合条件时自动生成 `DIRECT_GEMM`。`RunCodegen` 的 `transformer_npu` 选项可设置 `direct_array_enable=0`，仅用于诊断或固定 Scalar 路径。当前 Direct 路径要求：

- A 是模型输入，B 是编译期常量，C 是最终 INT32 输出；
- A 与 B 同为 INT8 或同为 INT16；
- `M`、`N` 在 16～64 之间，且是 16 的整数倍；`K` 必须为正数，单条 Direct 命令最多覆盖 16384 个 K 元素；
- `output_shift=0`，不带 bias、外部部分和或后续 NPU 消费者。

满足条件时，编译器把常量 B 预先整理为 Direct 面板字节序列，生成 `DIRECT_GEMM` 及 A 面板装载、C 面板回写指令。`npu_tvm_runtime` 在启动 NPU 前把行主序输入 A 写入 work 区域的面板缓冲区；执行结束后把 C 面板还原到行主序 INT32 输出。AOT 调用者和 TVM 的普通张量仍使用行主序格式，不需要了解 L1BUF 的 24-lane 面板格式。逻辑 K 超过 16384 时，编译器必须生成使用同一 C 面板的续算命令。当前 `[64,511]×[511,64]` INT8 Relax 用例生成 4 条 NPU 指令，并逐项检查 4096 个 INT32 输出。

该路径使用 `npu_direct_panel.c` 中的打包和还原函数。因此链接固件时应包含 `driver/src/*.c`，不能只选择少量驱动源文件。

## 3. 生成文件

执行：

```bash
python3 compiler/tvm_backend/tvm_aot_compiler.py model.relax.json \
  --output-dir build/model \
  --calibration-profile model.relax.calibration.json \
  --array-rows 16 \
  --array-cols 16 \
  --l1-bytes 0x100000 \
  --l1-banks 16
```

`build/model` 中用于目标程序编译的模型专属文件如下：

| 文件 | 用途 |
|---|---|
| `tvm_static_model.cpu_kernels.c` | TVM 为 CPU 算子生成的直接 C 函数 |
| `tvm_static_model_static_aot.h` | 模型入口、输入输出数量及工作区尺寸 |
| `tvm_static_model_generated.c` | 按固定次序调用 CPU 函数和模型专属 NPU 驱动序列 |
| `tvm_static_model_static_aot.c` | 通过旧 TVM ABI 调用 NPU 子图的兼容入口 |
| `npu/<key>_model.h` | NPU 模型类型和数组声明 |
| `npu/<key>_model.c` | NPU 指令、权重、配置及批次数组 |
| `npu/<key>.tvm_entry.c` | 对应 NPU 子图的 C 调用入口 |
| `npu/<key>.generated_entry.c` | 对应 NPU 子图的直接驱动入口 |

重复使用同一个输出目录时，编译器会删除上一次生成的上述根目录文件和 `npu` 子目录，再写入本次结果。根目录中名称不同的用户文件会保留。这样从含 NPU 子图的模型切换到纯 CPU 模型时，不会误用上一次遗留的指令、权重或 C 文件。

以下 JSON 文件供检查和构建系统使用，不需要编入固件：

- `tvm_static_model.static_plan.json`：张量、工作区偏移和执行步骤；
- `tvm_static_model.static_manifest.json`：文件摘要及运行组件要求；
- `tvm_npu_static_build.json`：整个导出结果的摘要；
- `partitioned_relax.json`：CPU 与 NPU 分工后的 Relax 模块；
- `npu/<key>.manifest.json`：一个 NPU 子图的文件摘要。

每个 `npu/<key>.generated_entry.c` 除兼容的单次调用入口外，还导出
`<symbol>_init()`、`<symbol>_run_token()` 和 `<symbol>_deinit()`。裸机连续解码应
在模型装载时调用一次 `init`，每个 token 调用 `run_token`，卸载模型时再调用
`deinit`。这样权重、静态命令和 NPU 地址配置不会按 token 重建；`run_token` 只对
动态输入及编译器生成的紧凑 A 区间执行设备同步。生成的 rearm 尾段在所有模型任务
完成并 ACK 后成批推进 terminal Event generation，下一 token 仍使用同一 cmd128
镜像。具体符号和 rearm 数量位于子图 manifest 的 `generated_entry` 字段。

当静态计划是一个大型 NPU 分区加 CPU/copy glue 时，整模型还会生成
`<entry>_generated_init()`、`<entry>_generated_run_token()` 和
`<entry>_generated_deinit()`。模型级 session 持有子图 session 与共享 workspace，
因此连续 token 会执行 CPU glue，但不会重新清 arena、复制 NPU 权重/program、软
复位、配置地址或启停 core。若 TVM 仍把图切成多个 NPU 分区，导出器会在 manifest
中写出 `generated_persistent_session=false` 并只保留单次兼容入口，因为多个 session
不能同时占用同一个物理 NPU 和地址根。LFM 性能构建应把主体合并成一个 NPU 分区。

## 4. 静态调度器如何工作

推荐的导出入口形式如下：

```c
int32_t tvm_static_model_run_generated(
    const npu_generated_model_platform_t *platform,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes);
```

`platform` 提供已初始化的 `npu_driver_t`、与 `workspace` 首字节对应的物理地址、等待上限以及可选的中断等待回调。整个工作区必须连续、NPU 可见并按头文件中的 `TVM_STATIC_MODEL_WORKSPACE_ALIGNMENT` 对齐；包含 NPU 子图时当前值为 256 byte。生成器为 CPU 中间张量静态分配区域，并让各 NPU 子图时分复用一个按最大需求分配的 DMA arena，避免按子图累加内存。

模型专属 NPU 入口直接复制运行时输入和编译期权重、整理动态 Direct A，并配置五类全局基址。平台设置 `NPU_GENERATED_PROGRAM_SEQUENCER` 后，无 host-sync 边界且不超过 1024 条命令的子图通过通用 DMA 把 cmd128 镜像放入 NPU 可见的连续工作区，只写一次 program doorbell；NPU 自主取指、维持 scheduler 窗口并回收完成任务。尚未提供 program CSR 的平台可设置 `NPU_GENERATED_PROGRAM_HOST_SUBMIT`，继续使用批量 host-submit 兼容路径。`NPU_GENERATED_WAIT_POLL` 使用驱动轮询；`NPU_GENERATED_WAIT_INTERRUPT` 调用平台等待回调，程序级中断的回调 command ID 固定为 `NPU_DRV_PROGRAM_COMPLETION_ID`。两种模式使用同一份静态指令数组。

生成的命令表和权重分别位于 `.npu_model_commands` 与 `.npu_model_weights` section。裸机链接脚本必须把两个 section 放进通用 DMA 与 NPU M2 均可读取的物理内存；小型 SoC 可放 DTCM，大模型部署通常放 DDR。把命令表留在仅 CPU 取指可见的 ITCM 会使 program 镜像 DMA 无法完成。

兼容入口形式如下：

```c
int32_t tvm_static_model_run(
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes);
```

兼容入口通过 `DLTensor` 和 `npu_tvm_runtime` 调用 NPU 子图。它继续用于已有主机测试和旧平台接入。新裸机工程应编译 `tvm_static_model_generated.c`、各 `<key>.generated_entry.c`、各 `<key>_model.c`、CPU kernels、NPU 驱动和平台适配文件；无需编译 `<key>.tvm_entry.c` 或 `driver/src/npu_tvm_runtime.c`。

调度器先检查数量、空指针、张量字节数、工作区尺寸和地址对齐，然后依照模型次序执行：

1. 生成入口把张量裸指针和共享 DMA arena 交给模型专属 NPU 序列；兼容入口把张量组成 `DLTensor` 后调用旧子图入口；
2. CPU 步骤直接调用 TVM 生成的 C 函数，输入参数在前，输出参数在后；
3. 若模型直接返回输入或常量，生成入口通过平台的 `copy_memory` 回调搬运，裸机平台可直接映射到通用 DMA；
4. 任一 NPU 步骤返回错误时，模型入口立即返回错误码。

工作区中的 CPU 中间张量从 64 字节对齐地址开始，NPU arena 从 256 字节对齐地址开始。Softmax、RMSNorm 等 CPU 函数所需的内部临时数组也会成为工作区中的独立区域，并作为额外指针传给 TVM 生成的 C 函数。这样，大尺寸临时数组不会依赖 TVM 的目标端内存申请函数，也不会大量占用 CPU 栈。当前实现为各 CPU 中间张量和临时数组分配独立区域，便于检查生成结果；各 NPU 子图共享一块 arena。后续可根据张量最后一次使用的位置进一步复用 CPU 区域。

模型不需要工作区时，头文件中的工作区字节数为零。调用方可以传入空指针和零字节，生成的 C 代码不会产生无符号数与零比较所引起的编译警告。

## 5. CPU C 函数的生成方式

编译器先使用 TVM `LegalizeOps` 将 CPU 算子变成 `call_tir`，再只选取 `main` 中实际调用的 TIR 函数。NPU 外部函数内部可能也产生 TIR 函数，但它们不会被放入 CPU 文件。

每个选中的 TIR 函数具有固定形状，并且参数均为张量缓冲区。导出时把 TIR 的缓冲区参数改成带元素类型的直接指针，并把函数内部静态尺寸的临时缓冲区改成额外指针参数，随后使用 TVM C 后端生成函数，例如：

```c
void add(int32_t *left, int32_t *right, int32_t *output);
```

生成结果只含普通 C 循环和数学函数。编译器会检查输出中是否仍然调用 TVM 运行函数；若发现此类调用，会停止导出并给出错误。

导出器使用当前子模块提供的 TIR 接口，并通过联合测试检查接口兼容性。

## 6. 与平台代码一起编译

下面的命令展示文件组成，实际工程可将相同文件加入 Makefile：

```bash
cc -std=c11 -O2 \
  -Ibuild/model \
  -Ibuild/model/npu \
  -Idriver/include \
  build/model/tvm_static_model.cpu_kernels.c \
  build/model/tvm_static_model_generated.c \
  build/model/npu/*_model.c \
  build/model/npu/*.generated_entry.c \
  driver/src/npu_driver_command.c \
  driver/src/npu_driver_device.c \
  driver/src/npu_driver_memory.c \
  driver/src/npu_driver_runtime.c \
  driver/src/npu_direct_panel.c \
  platform_npu.c \
  application.c \
  -lm -o application.elf
```

`platform_npu.c` 初始化 `npu_driver_t`，为 `npu_generated_model_platform_t` 填入工作区物理地址、等待上限、`copy_memory`、`fill_memory` 和可选中断等待函数。模型专属入口的权重/输入/输出搬运、arena 清零以及整模型 copy step 都通过这两个内存回调完成，生成代码不再直接执行大块 `memcpy`/`memset`。CModel 可用主机内存实现这两个回调来表达 DMA 完成；SoC 裸机平台应把它们映射到通用 DMA。模型 C 文件不保存 SoC 寄存器基址；MMIO 地址和 Cache 操作仍由驱动平台回调实现。若使用轮询模式，将 `wait_mode` 设为 `NPU_GENERATED_WAIT_POLL`；若使用中断模式，将其设为 `NPU_GENERATED_WAIT_INTERRUPT` 并提供 `wait_for_interrupt`。

## 7. 当前接受的 Relax 模型范围

静态模式会明确拒绝无法用顺序 C 调度表示的模型。目前要求：

- 所有输入、输出和中间张量均有正整数形状；
- `main` 中没有数据相关的条件分支、递归或动态循环；
- CPU 算子可由 `LegalizeOps` 转成 `call_tir`；
- 一个 CPU `call_tir` 使用若干输入缓冲区和一个输出缓冲区，不带动态整数参数；
- 一个 NPU 外部调用当前产生一个输出张量；
- NPU 张量使用 INT8、INT16 或 INT32；
- CPU 张量可使用有符号或无符号的 8、16、32、64 bit 整数，以及 FP32、FP64；
- CPU 常量在计划 JSON 中采用小端字节次序，生成 C 时会解码成有明确元素类型的只读数组；
- 有符号整数的最小值使用标准整数宏组合生成，避免 C 整数字面值超出可表示范围；
- FP32、FP64 常量必须为有限值，当前会拒绝无穷值和 NaN，以免改变原始位模式；
- CPU 函数与 NPU 入口不能使用相同的 C 符号，模型入口也不能与任何执行步骤重名。

FP16、BF16 和布尔张量暂不进入静态 C 输出，因为当前独立 C 文件没有为这些类型提供可移植声明。不满足上述条件时，编译器返回错误，不会生成一个行为不完整的目标程序。动态形状和控制流模型需要先在模型导入阶段固定形状并去除控制流。

## 8. 已验证的联合用例

`compiler/tests/test_tvm_static_aot.py` 包含以下检查：

- 在不安装 TVM Python 包的环境中，验证静态计划、C 文件生成及 NPU 子图执行，并分别覆盖通用 Runtime 兼容入口和无通用 Runtime 的模型专属入口；
- 模型专属入口用中断等待模式逐项验证“INT8 MatMul 由 NPU 执行、INT32 Add 由 CPU C 执行”的 8 个输出，并通过符号表确认没有 `npu_tvm_runtime`、TVM 或 `tvm-ffi` 依赖；
- 在可导入 TVM 的环境中，构建同一混合 Relax 模型，生成真实 TVM CPU C 文件和 NPU 文件，再与驱动及 CModel 编成一个可执行程序；
- 构建尺寸为 `32 × 128` 的 Softmax 与 RMSNorm 纯 CPU 模型，验证内部临时数组进入模型工作区，并逐项检查 4096 个输出。

第二个用例逐项检查 8 个 INT32 输出，并使用符号表确认最终程序没有未解析的 TVM 运行函数。
