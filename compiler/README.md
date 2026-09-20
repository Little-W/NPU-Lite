# NPU 模型编译器与 128-bit 指令汇编器

本目录包含两个层次：

## 0. 编译器目录结构

编译器代码按输入形式和运行阶段分开维护：

| 目录 | 内容 |
|---|---|
| `traditional/` | 传统 Python 编译器，包括 Keras、PyTorch、TFLite、ONNX 和高层 JSON 前端，图检查、算子下沉、L1 存储规划、矩阵输出块组调度、指令汇编以及 C 模型文件生成。 |
| `tvm_backend/` | TVM Relax/BYOC 后端、静态 AOT 导出器和 TVM 与 NPU 子图的联合编译入口。目录名带有 `backend`，避免遮蔽第三方 TVM 的 Python 包。 |
| `tests/` | 传统编译器、TVM 编译器、CModel 和端到端测试。 |
| `examples/` | 编译器输入样例和生成结果示例。 |
| `apache-tvm/` | Apache TVM 的第三方源代码，作为子模块保存。 |

根目录不再放置传统编译器和 TVM 后端的入口文件。传统编译器从
`compiler/traditional/` 调用，TVM 后端从 `compiler/tvm_backend/` 调用；测试和示例的构建文件已经使用这两个明确路径。

- `npu_model_compiler.py` 接收 Keras、PyTorch、TFLite、ONNX 或高层 JSON 模型，完成图检查、整数张量处理、常量排布、L1 地址分配、算子拆分和任务依赖生成。
- `npu_assembler.py` 接收低层 JSON IR，把每个任务编码成一条 128-bit 指令。

“低层 JSON IR”是保留名称。它描述已经选定执行单元、操作码、张量地址和任务事件的程序。执行参数都在 128-bit 指令中，不需要外部 Descriptor。
高层编译器生成的低层 JSON IR 将 `target.name` 写为
`single-core`，运行时元数据中的 `external_descriptor_bytes` 固定为
0。

## 1. 编译结果

默认输出可直接加入 C 工程：

| 文件 | 内容 |
|---|---|
| `<model>_model.h` | C 类型、数组声明、模型配置和尺寸宏 |
| `<model>_model.c` | 128-bit 指令数组、权重/常量数组、输入输出信息和批次信息 |
| `<model>.manifest.json` | 输入摘要、文件摘要、算子列表和指令批次 |

使用 `--emit-raw` 后还会输出：

| 文件 | 内容 |
|---|---|
| `<model>.npuasm.json` | 低层 JSON IR |
| `<model>.cmd.bin` | 每条 16 byte 的指令数据 |
| `<model>.const.bin` | 权重和常量数据 |
| `<model>.runtime.json` | 运行时张量、地址、指令批次和内存计划 |

编译器不生成 `.desc.bin`，C 包也没有 Descriptor 数组、Descriptor 地址或 Descriptor 字节数字段。

生成的模型配置包含：

- `commands` 与 `command_count`；
- `weights`、`weight_bytes`、`weight_base_ddr`、`weight_base_l1`；
- 输入和输出的名称、DDR 地址、L1 地址、字节数、数据类型、维数及各维长度；
- 低层操作列表；
- 每次 FIXED burst 应提交的 command ID 列表；
- 每个批次的 `host_sync_before`、`host_sync_after` 和
  `contains_event_rearm` 标志。

模型配置还给出 `axi_addr_bits=40`、五个可重定位存储区的编号、各存储区已用字节数和 AXI Master 可访问地址范围。Python 编译器只分配 input、weight、work、output、kv 存储区内的 24-bit 字节偏移，不决定 SoC 物理基地址。生成的 C 配置通过 `*_INPUT_BASE`、`*_WEIGHT_BASE`、`*_WORK_BASE`、`*_OUTPUT_BASE` 和 `*_KV_BASE` 宏取得物理基地址；C 工程可包含自己的内存配置头文件，在构建模型程序时确定这些值。驱动在启动模型前检查 8-byte 对齐、40-bit 地址范围、存储区大小和 AXI Master 可访问范围，再把基地址写入控制寄存器。

### 1.1 TVM Relax BYOC 与 CPU 离线编译输出

TVM 接入后的模型专属文件由两部分组成：

- TVM 负责整图常量折叠、公共子表达式消除、死代码消除、量化改写、算子融合和 CPU/NPU 分区，并为未交给 NPU 的算子生成 CPU C 函数；
- 本项目 Python 后端把每个 NPU 子图降级为分块、面板布局、L1/DDR 地址、事件依赖、批量准入、128-bit 指令和编译期权重镜像；
- 静态 AOT 生成器按整图次序连接 CPU C 函数与 NPU 子图，生成一个可直接调用的模型入口。

推荐的生成入口直接调用薄 NPU 驱动，只要求调用方提供连续、256-byte 对齐且 NPU 可见的工作区，以及轮询或中断等待回调。兼容入口仍可与 `npu_tvm_runtime` 共同编译。模型构建只在开发主机执行一次；目标设备不运行 Python、TVM 编译器或 NPU 编译器，不读取 Relax、ONNX、Keras、PyTorch 模型文件，也不在程序启动后生成 NPU 指令或计算模型参数。

`tvm_aot_compiler.py` 导出的固定形状模型使用普通 C 静态入口，不需要 Relax VM、`libtvm_runtime`、`tvm-ffi` 或 C++ 运行库。另有一个直接调用 Relax `RunCodegen` 的测试，用 TVM `c` 目标生成主机侧模块并与 CModel 联合运行；该测试用到的 TVM 运行库只用于主机验证，不会进入静态固件包。详细的文件说明、模型入口及联合编译命令见 [TVM_STATIC_AOT.md](TVM_STATIC_AOT.md)。

先用 `tvm.ir.save_json(relax_module)` 保存 Relax IRModule。TVM 的构建、Python FFI 安装和环境变量设置见 [TVM_STATIC_AOT.md](TVM_STATIC_AOT.md)。完成首次构建后，可运行真实的静态 AOT 联合测试：

```bash
make tvm-aot-test
```

导出固定形状 Relax JSON 时运行：

```bash
conda run -n tf_2_18 env \
  PYTHONPATH="$PWD/.work/tvm_ffi_runtime:$PWD/compiler/apache-tvm/python:$PWD/compiler/tvm_backend:$PWD/compiler/traditional:$PWD/compiler" \
  LD_LIBRARY_PATH="$PWD/.work/tvm_build/lib" \
  python compiler/tvm_backend/tvm_aot_compiler.py model.relax.json \
    --output-dir build/tvm_npu \
    --array-rows 16 \
    --array-cols 16 \
    --l1-bytes 0x100000 \
    --l1-banks 16
```

默认输出目录包含：

| 文件 | 内容 |
|---|---|
| `tvm_static_model.cpu_kernels.c` | TVM 生成的 CPU C 函数 |
| `tvm_static_model_static_aot.h` | 模型入口、输入输出数量和工作区要求 |
| `tvm_static_model_generated.c` | 直接连接 CPU C 与模型专属 NPU 驱动序列的整模型入口 |
| `tvm_static_model_static_aot.c` | 使用旧 TVM ABI NPU 入口的兼容调度代码 |
| `tvm_static_model.static_plan.json` | 张量、工作区偏移和执行步骤 |
| `tvm_static_model.static_manifest.json` | 文件摘要和运行组件要求 |
| `tvm_npu_static_build.json` | 整个导出结果的摘要 |
| `npu/` | 每个 NPU 子图的 C/H 文件和清单 |

`--emit-raw` 仅用于调试，会额外保存标准化模型、低层 JSON IR、指令字节和权重字节；固件构建不依赖这些文件。

每个 NPU 子图会写出：

| 文件 | 内容 |
|---|---|
| `<key>_model.h` | 模型类型、数组声明和尺寸宏 |
| `<key>_model.c` | 指令、权重、配置和批次数组 |
| `<key>.tvm_entry.c` | TVM 外部函数调用入口及运行信息 |
| `<key>.generated_entry.c` | 直接配置地址、提交批次并轮询或等待中断的模型专属入口 |
| `<key>.manifest.json` | 源描述摘要、目标参数和文件摘要 |

每个模型专属直接入口同时生成 `<symbol>_init()`、`<symbol>_run_token()` 和
`<symbol>_deinit()`。`init` 只执行一次 arena 清零、常量/程序复制、cache clean、
软复位、地址配置和启动；连续的 `run_token` 只复制本 token 的动态输入，清理动态
cache 区间并执行同一静态指令图，常量、工作区和跨 token 状态继续驻留。生成器会
分析程序结束时仍为 terminal 的 Event ID，并生成静态 `EVENT_REARM` 尾段，使同一
cmd128 镜像可以按硬件 generation 语义重复执行。生命周期符号、workspace 大小和
每轮 rearm 事件数记录在 `<key>.manifest.json` 的 `generated_entry` 字段中。原
`<symbol>()` 保留为单次 `init→run_token→deinit` 兼容入口。

部署包可在创建 BYOC artifact callback 时设置 `external_weights=True`。此模式强制
使用文件产物，始终输出 `<key>.const.bin`，而 `<key>_model.c` 不再展开权重字节数组；
生成入口的 workspace 也不包含 weight region。模型加载器预先把该镜像放到
`platform.weight_region_physical_address + weight_region_offset`，并填写
`weight_region_bytes`。`init` 只配置对应全局地址根，不复制权重；权重区须在整个
session 生命周期内保持 NPU 可见。具体 artifact 名、区间大小和偏移记录在子图
manifest 的 `generated_entry` 字段中。

当整模型静态计划包含一个大型 NPU 分区以及任意数量的编译器生成 CPU/copy
衔接步骤时，根目录的 `<model>_generated.c` 还会生成模型级
`<entry>_generated_init/run_token/deinit`。模型级 session 保存该 NPU 子图 session
和共享 workspace，CPU glue 在每轮 `run_token` 中直接读写同一静态地址。多个独立
NPU 分区不能同时持有同一个物理核及其地址根，因此这类计划暂时只生成单次兼容入口，
manifest 的 `generated_persistent_session` 会明确为 `false`。

静态 AOT 只接受正整数形状、顺序执行且 CPU 算子可转成 `call_tir` 的模型。动态形状、数据相关分支或当前无法生成直接 CPU C 函数的模型会返回错误，编译器不会生成缺少处理步骤的固件文件。

`transformer_npu` 后端会自动选取静态形状、INT4、INT8 或 INT16 输入和常量权重的 MatMul，以及符合硬件形状和数据格式约束的整数 Add 与逐元素函数。Direct 支持同类型 W4A4、INT8、INT16，也支持 INT8 activation 与 packed INT4 constant weight 的 W4A8，以及 LFM2 原生 Q6_K 的 W6A8 M=1 分块投影。每个 PE 的 16 个 4×4 叶乘法器在 W4A4 下独立工作，每拍完成 16 个 MAC；W4A8 用两个叶乘法器组合一个 8×4 乘积，每拍完成 8 个 MAC。4 个物理 PE 的 W4A4/W4A8 峰值分别为 64/32 MAC/cycle；W6A8、同类型 INT8 与 INT16 分别为 16/16/4 MAC/cycle。W4A4/W4A8/W6A8 的单条 K 上限分别为 511/4864/2048；模型维度超过上限时，编译器自动生成多个地址对齐的 K 段。所有被选入 Direct 的模型统一使用紧凑 A 面板。自然行布局与紧凑面板字节完全一致的 M=1 输入可直接别名为紧凑 A，并启用连续 64B 的紧凑 C，使 Matrix 结果直接进入后续 NPU 算子或 DMA。常量 B 在编译或部署包导出时完成 K/N 尾部补零，并重排为 K-group-major、N-tile-major 的 Direct B 布局。目标 Runtime 不再整理常量权重。官方 AWQ W4A8 的最终 Linear 输出使用 Matrix `MQR1`/`MQR2` profile 完成非对称 zero-point correction、Q31 RNE 和 packed 写回；W4A4 的 M=1 最终输出复用 32-lane Matrix epilogue 和 MQR1，一次提交 16 个输出列。Qwen 的对称 W4A8 路径使用省略重复 header 的 128-byte MQR2，一般 affine 路径继续使用 192-byte MQR1。普通整数 MatMul 输出 INT32。通用静态 AOT 的旧 QDQ lowering 在尚未转换为 Matrix profile 时仍会生成独立重量化任务。MatMul 只有在最坏输入数值下的累加结果仍能用 INT32 保存时才交给 NPU。

LFM2.5-350M-QAD 的 GGUF 导入遵循原生量化优先策略：Q4_0 只重排量化码并保留每 32 个权重的 block scale；Q6_K 的 signed 6-bit 量化码和每 16 个权重的原生 scale 由 `pack_q6_k_direct_w6a8()` 无损重排，并由 `plan_native_q6_w6a8_linear()` 生成固定地址计划。`DIRECT_GEMM` 的 `b_q6` 模式在 M=1 下每 16 个 K 输出一行 INT32 部分和，后继 `FP32_REDUCE_MAC` 应用原生 scale；Assembler、Driver、CModel 和 RTL 使用同一编码与限制。Q6_K 不能被隐式重量化成 Q4_0；实验性 Q6_K→Q4_0 必须由调用方显式开启，且产物携带量化来源标记。硬件映射、带宽预算和精度门禁见 [LFM2.5-350M 部署与 W4A8 设计](../docs/LFM2.5-350M部署与W4A8设计.md)。

真实 LFM2.5 GGUF 的整模型静态导出规划入口为：

```bash
python3 compiler/tvm_backend/lfm2_reference_calibrate.py \
  .work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf \
  build/lfm2/lfm2.calibration.json \
  --prompt '你好' \
  --device cuda \
  --headroom 1.05

python3 compiler/tvm_backend/lfm2_static_frontend.py \
  .work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf \
  build/lfm2/lfm2.static_export_plan.json \
  --context-length 4096 \
  --calibration-profile build/lfm2/lfm2.calibration.json \
  --weight-output build/lfm2/lfm2.weights.bin \
  --embedding-output build/lfm2/lfm2.embedding.bin \
  --linear-backbone-output build/lfm2/lfm2.linear_backbone.cmd.bin \
  --first-layer-output build/lfm2/lfm2.first_layer_entry.cmd.bin \
  --first-shortconv-output build/lfm2/lfm2.first_shortconv.cmd.bin \
  --first-mixer-output build/lfm2/lfm2.first_mixer.cmd.bin \
  --first-ffn-norm-output build/lfm2/lfm2.first_ffn_norm.cmd.bin \
  --first-complete-layer-output build/lfm2/lfm2.first_complete_layer.cmd.bin
```

`lfm2_reference_calibrate.py` 是只在开发主机运行的编译期工具，需要 PyTorch、NumPy
和 `tokenizers`，不会链接到裸机程序。它按 LFM2 发布结构直接执行原生 Q4_0/Q6_K
参考图，记录全部具名算子边界及 93 个线性输入的范围，并生成固定 binary32 INT8
scale。静态前端要求校准文件与模型 SHA-256、全部算子名及全部线性 tensor 精确匹配；
缺少或多出任一项都会拒绝导出。线性输入 scale 在权重镜像导出时乘入每个原生
Q4_0/Q6_K scale record，目标端不估算 scale，也不由 CPU 执行向量乘法或模型参数
计算。单条提示仅用于打通功能链；发布部署应使用代表性语料累计范围并通过逐层误差、
logit/top-k、困惑度和完整对话门禁。

校准绑定后，`build_real_rmsnorm_description()` 可为每个真实 Norm 节点生成无 Host
浮点的静态内核。F32 gamma 在编译期按节点量化为对称 INT8 常量，输入、gamma、输出
scale 和 epsilon 固化在 64-byte 参数记录中。当前模型的 45 个 RMSNorm 均可生成：
33 个 `[1,1024]` 主干 Norm、6 个 `[16,64]` Query Norm 和 6 个 `[8,64]` Key
Norm，共 276 条 NORM cmd128。1024 宽内核使用四个归约分片和四个输出分片；真实
`blk.0.attn_norm.weight` 的 CModel 门禁核对 1,024/1,024 个 INT8 输出，耗时
3,045 cycle。该结果验证单个真实算子，整层数据流仍需由整图编译器拼接。

首个跨算子静态程序已把 Q6 embedding 的 FP32 输出直接重量化到校准 INT8 scale，
再送入 `layer_0_mixer_norm`，CPU 不读取或搬运这 1,024 个元素。该程序包含 20 条
cmd128，运行时软件只写 4-byte token ID；真实 Q6 词条、真实 gamma 和生成参数经
CModel 验证 1,024/1,024 个结果一致，计数为 5,059 cycle。45 组 INT8 gamma、Norm
参数及 embedding 重量化参数共 37,504 byte，写入权重布局原有的 32 KiB 对齐空隙，
权重镜像仍为 265,502,720 byte。包含这些静态参数的镜像 SHA-256 为
`18081fc9692846f1ad9a7c7b50e5bbbba618476a3ebc4112eafb475c5444a70e`。

`--first-layer-output` 进一步把这段程序直接接到真实
`blk.0.shortconv.in_proj.weight`。Norm 的 INT8 输出地址直接作为 Matrix A 地址，生成
前严格检查生产者 scale 与线性权重中折叠的 activation scale 相同。实际产物为 789 条
cmd128、12,624 byte，运行时 CPU 仍只写 4-byte token ID，中间 CPU copy 为 0 byte；
CModel 对真实 Q6 embedding、gamma 和 Q4_0 投影验证 3,072/3,072 个 FP32 输出逐位
一致，共 746,569 cycle。该产物完成首层入口三算子链，尚不是完整 token 程序。

`--first-shortconv-output` 继续把三个 1,024 元素 gate 从 FP32 按校准 scale 转成
INT8，并连接 `B⊙x`、三行状态移位、真实 3-tap depthwise Conv、`C⊙conv(u)` 和最终
INT8 重量化。12,288-byte 状态常驻 L1，初始化时清零一次，每次 token 结束由 NPU DMA
更新，CPU 不搬运状态或中间激活。实际产物为 889 条 cmd128、14,224 byte；真实校准
scale 与真实 GGUF 权重的 CModel 门禁验证 1,024/1,024 个输出及 3,072/3,072 个状态字
逐字节一致，共 762,775 cycle，即 100 MHz 下 7.62775 ms。该产物止于首层 ShortConv
core，仍需连接 `shortconv.out_proj`、残差和后续层后才能生成完整 token。

ShortConv 的 FP32→INT8 与 INT32→INT8 参数均在编译期生成。卷积系数同时乘入
`in_proj_output_scale²`，再从 GGUF 的逐通道三 tap 布局转为硬件使用的
`[4 tile,3 row,256 channel]`；10 层新增 1,920 byte 参数，全部占用既有 32 KiB
对齐空隙。

`--first-mixer-output` 再接入真实 `shortconv.out_proj`、FP32 residual add 和供 FFN
Norm 使用的 INT8 重量化。原始 Q6 embedding 的 FP32 输出一直保留在 L1，out-proj
也输出 FP32，因此残差无需 CPU 解量化。组合程序为 1,155 条 cmd128、18,480 byte；
CModel 验证 1,024 个 FP32 residual、1,024 个 INT8 residual 和 3,072 个状态字全部
一致，共 1,010,582 cycle，即 100 MHz 下 10.10582 ms。每个 ShortConv 层再增加一条
64-byte residual 重量化参数，10 层静态参数合计 2,560 byte；最新权重镜像仍为
265,502,720 byte，SHA-256 为
`8157e2a2dd181804a680bcded4a63d804993bf7fb6152ad4a7c0681165c1aafe`。

`--first-ffn-norm-output` 在 mixer residual 后加载真实 `blk.0.ffn_norm.weight` 的
INT8 gamma 和静态 QNorm 参数，并追加 4 个归约分片与 4 个输出分片。mixer INT8
residual 直接作为输入，1,024 元素 FFN Norm 输出留在 L1，后续 gate/up 投影可共享；
新增 10 条命令后整链为 1,165 条、18,640 byte。CModel 验证 Norm 输出、FP32 mixer
residual 和 ShortConv 状态全部一致，计数为 1,012,798 cycle，即 10.12798 ms。

`--first-complete-layer-output` 继续接入真实 `ffn_gate`、`ffn_up`、SiLU、逐元素乘法、
`ffn_down` 和最终 FP32 residual。gate/up 共用同一份 L1 Norm 输出，三次 Q4_0 线性
投影、两次 FP32→INT8、量化 SiLU、INT32→INT8 乘积重量化和残差重量化均使用编译期
固定参数；目标 CPU 仍只写 4-byte token ID，全部中间激活和状态的 CPU copy 为
0 byte。完整首层共 4,405 条 cmd128、70,480 byte，DMA/Complex/Matrix/Vector 分别为
1,957/1,280/960/208 条。真实 GGUF 权重的 CModel 门禁逐字节验证 1,024 个 FP32 层
residual、1,024 个 INT8 层输出和 3,072 个 ShortConv 状态字，计数为 4,346,903 cycle，
即 100 MHz 下 43.46903 ms。16 层 FFN 静态参数共 5,120 byte，写入既有对齐空隙，
权重镜像大小仍为 265,502,720 byte。

整模型拼接使用 `build_ffn_layer_kernel_document()`，不再依赖首层专用地址或窗口 0。
调用方显式提供输入/输出 residual 的 L1 地址和入口 weight window；生成器为每层加载
对应 Norm/FFN 静态记录，在 gate、up、down 权重跨越 16 MiB 边界时插入
`SET_WEIGHT_WINDOW`，并可在片段末尾恢复入口窗口。16/16 个真实层均完成 cmd128
汇编，单层为 3,250～3,253 条命令。层 0 独立片段使用真实输入和权重再次通过 CModel，
1,024 个 FP32 与 INT8 输出逐字节一致，共 3,336,321 cycle；片段 CPU copy 为 0。

ShortConv mixer 同样由 `build_shortconv_mixer_layer_kernel_document()` 按层生成。10 个
ShortConv 层分别绑定自己的 12,288-byte 常驻 L1 history，计算 scratch 在各层之间复用；
state update 命令直接读取对应常驻区，token 之间不经过 CPU 或 DDR 回写。生成器同时
处理 mixer Norm、in-proj、真实三 tap Conv、out-proj 和 residual，并跟踪权重窗口。
10/10 个真实层均可汇编，每层 1,145～1,147 条命令。层 0 独立片段对真实输入、权重
和状态的 CModel 门禁全部一致，1,145 条命令计数为 1,007,739 cycle。

`build_shortconv_layer_kernel_document()` 将上述 mixer 直接接到同层统一 FFN，并允许
整图分配器提供输入、mixer 暂存和输出 residual 地址。10/10 个完整 ShortConv 层均可
汇编，每层 4,395～4,398 条命令；层 0 从 embedding residual 到最终层 residual 的
独立 CModel 门禁验证 FP32、INT8 和持久状态全部一致，计数为 4,344,060 cycle。完整
层片段不包含 token lookup，所以相对首层端到端程序少 10 条 embedding/重量化命令。

Attention 前半段由 `build_attention_front_kernel_document()` 统一生成：mixer
RMSNorm、Q/K/V 原生 Q4 投影、Q/K 按 head 的 RMSNorm、编译期 Q1.15 RoPE 以及
K/V cache append 构成一条连续静态命令流。2K context 的 RoPE 系数按 layer、Q/K、
position 预生成到 KV DDR 区；裸机只写共享的 4-byte position，DMA Gather 选择记录，
CPU 不计算 `sin/cos`、不搬运 Q/K/V。6/6 个 Attention 层均可汇编，每层固定 575 条
cmd128（DMA/Complex/Matrix/Control 为 276/170/128/1）；layer 2 使用真实 GGUF 权重
和校准参数的 CModel 门禁逐字节验证 Q=1,024、K/V=512 以及 DDR KV 写回，计数为
501,537 cycle。当前片段止于 KV append，QK、因果 Softmax、PV、output projection
仍待接通，整 token 能力门禁保持 false。

`build_attention_short_context_core_kernel_document()` 已先关闭固定有效长度不超过
16 token 的 QK→量化 Softmax→PV 数据链，用于验证 GQA 数据排布和数值语义。编译器
按 KV prefix、8 个 KV head 和每个 KV head 对应 2 个 Query head 生成 230 条静态
cmd128；K/V 从 KV DDR 由 NPU DMA 搬入并重排为 Direct B，Q/概率重排为 M=1 紧凑
A，CPU 搬运为 0。layer 2、T=12 的真实量化参数 CModel 门禁得到 16,259 cycle，
1,024 个 context 输出逐字节一致。该内核仍标为 `short_context_only`；2K/4K 分片
归约和 output projection 接通前，整 token 门禁保持 false。

`build_attention_context_core_kernel_document()` 已把同一数值路径扩展到编译期固定的
1～4096 token。K/V 每次按连续 16-token record 读取，随后只在 L1 内做 head 提取与
Direct panel 重排；16 个 Query A panel 只准备一次。每个 score/probability head 使用
16-byte 对齐的独立行，超过 256 token 时按 `reduce0 → reduce1 → output` 三阶段执行
有状态 Softmax；PV 的 16×64 INT32 context 在所有 K tile 之间通过 `accumulate_c`
保留。T=17 的真实参数 CModel 门禁专门覆盖两个 token tile，408 条命令在 23,233
cycle 内得到 1,024/1,024 个精确 context 输出。T=4096 可汇编为 46,372 条 cmd128，
其中 DMA/Matrix/Complex/Control 为 21,011/20,480/4,880/1；CPU 张量搬运和向量计算
均为 0。当前有效长度仍由编译器选择静态命令变体。

该入口严格检查 16 层拓扑和 148 个权重张量，导出逐层算子顺序、ShortConv/KV
常驻状态、93 个原生量化线性张量的 19,072 条 Matrix 与 26,240 条 Reduce
计划、外部 DDR 权重绑定和能力门禁。它同时生成约 1.4 MiB 的
`lfm2.static_export_plan.tokenizer.bin` 直接查表词表，以及模型专属的
`lfm2_350m_decode_token_stream.c/.h`。裸机生成循环每取得一个非控制 token 就立即
把该 token 对应的 ByteLevel 原始字节写入 UART，然后才发起下一次 `run_token`；不会
缓存整句或重新解码历史文本，EOS 只结束生成而不显示。`--weight-output` 在编译期
生成可直接放入 DDR 的原生 Q4_0/Q6_K 常驻镜像，不需要裸机 CPU 重排或复制；每个
Matrix 分段的 code 与 scale 同窗交织，完整线性路径只需 16 次权重窗口切换。当前
前端还能把单个真实 Q4_0/Q6_K 线性计划直接展开成 cmd128；真实
`blk.0.shortconv.in_proj.weight[1024,3072]` Q4 内核的 769 条命令已通过 CModel，
3,072 个 FP32 输出逐位一致。当前 741,510-cycle 结果采用保守 ordered 调度，后续仍需
通过 DMA/Matrix/Complex 双缓冲流水压缩周期。

Alkaid 裸机入口把 `npu_soc_uart_write_byte` 直接作为
`lfm2_350m_decode_generate_stream()` 的 `write_byte` 回调。该回调同步等待 UART TX
可写并发送当前字节；生成循环必须在该 token 的全部 UTF-8 字节写完后才调用下一次
`run_token`，因此终端不会等整段回答生成完再刷新。

`--linear-backbone-output` 会把整模型 93 次原生 Q4/Q6 线性调用合并为一份可由
Sequencer 单次启动读取的 cmd128 镜像。当前真实模型产物为 83,565 条命令、
1,337,040 byte，只包含 16 条 `SET_WEIGHT_WINDOW`；命令 ID 按硬件 1,024 项容量循环
复用。该中间产物用于验证全模型线性命令容量和权重窗口遍历，manifest 明确记录
`whole_token_executable=false`；非线性算子和激活数据流接入前不得直接启动它作为
推理程序。

`--embedding-output` 为绑定的 `token_embd.weight` 生成 token-indexed Q6
embedding 视图。每个 2,048-byte 定长记录包含 1,024 个 signed Q6 code 和
64 个 16-byte FP32 scale slot；完整 65,536 词表镜像为 134,217,728 byte。
运行期 CPU 只把一个 4-byte token ID 写入 L1，静态 `DMA_GATHER_ND` 读取对应
记录，DMA 完成 INT8→INT32 符号扩展，两条 32×16 `FP32_MAC` 复用 Complex
共享乘法流水生成 1,024 个 FP32 embedding。CPU 不解量化、不执行向量乘法，也
不搬运 embedding 行。Direct 布局继续供绑定的 LM Head 使用；两个视图分别放在
input 和 weight 地址区。

LFM2 KV Cache 使用编译器分配的 layer-major K/V 区。context=2048 时，6 个
Attention 层的 12 个 512-byte/token cache 共 12,582,912 byte，全部位于一个
16 MiB KV 地址窗口；编译器可为每层直接生成两条 `DMA_SCATTER_ND`，目标地址为
`cache_base + position * 512`。CModel 已验证 position=37 时 1,024/1,024 byte
写回正确，计数为 462 cycle。运行时 CPU 只写 4-byte position，不复制 K/V。
context=4096 的 KV 总量为 25,165,824 byte，需要两个地址窗口。软件 opcode 46
`SET_KV_WINDOW` 以 ordered 屏障切换后续 KV `AREF28` 的 16 MiB 地址根；编译器会在
第二窗口的 K/V Scatter 前插入窗口 1，并在层内核结束时恢复窗口 0。4K 的
`kv_scatter_kernel_available` 因而为 true，运行时同样只写 4-byte position。
KV window 字段为 8 bit，可覆盖 4 GiB；硬件运行时有效上下文上限为 262,144 token，
常规软件默认使用 32,768 token。长上下文静态程序应使用字段 53 `CONTEXT_GUARD`
按启动时的 position/valid-token 跳过无效 attention tile，而不是为每个 position
复制一套完整命令。

JSON 的 `artifact_kind` 明确为 `whole_model_export_plan_not_executable_program`：完整
逐层 cmd128 program 尚未接通，不能把该规划产物当作已经可执行的整模型固件。

带明确 scale 和 zero point 的 NPU 外部函数描述可生成 MatMul 重量化、Add、Multiply、ReLU、Sigmoid、Tanh、GELU、SiLU、Softmax、LayerNorm 和 RMSNorm 任务。TVM 固定宽度整数 Add 按目的数据格式饱和并生成 `VECTOR_ADD`，无量化参数的 Multiply 生成 INT32 宽化结果；带 scale 和 zero point 的 MatMul、Add、Multiply、Sigmoid、Tanh、GELU、SiLU、无 mask Softmax、LayerNorm 和 RMSNorm 使用 QDQ 复合模式自动分区，并生成各自的数值参数记录。QDQ MatMul 要求输入采用零 zero point、右矩阵为常量且累加 scale 与输出 scale 的比值小于 1，可把紧随其后的 ReLU 或静态 Clip 合入重量化限幅。逐元素 Complex 工作超过单条指令的 32 行或 256 列时会拆成有依赖关系的多条任务；带编译期量化参数的无 mask Softmax 和 RMSNorm 支持一行最多 4096 个元素，分别生成 `REDUCE0/REDUCE1/OUTPUT` 和 `REDUCE0/OUTPUT` 静态分片链。每条分片携带当前元素数和 PARTIAL/FINAL 角色，中间统计量保留在 CME；多行宽归约逐行生成，行首必须保持 16 byte 对齐。最后一维的整数 ReduceSum、ReduceMax 和 ReduceSumSquare 接受 INT8、INT16 或 INT32 输入并输出 INT32；宽度超过 256 时只接受单行、最多 16384 个元素，并生成带依赖的分段 STAT 与最终归约。求和类归约必须用 `input_abs_max` 证明 INT32 中间结果不会溢出。`FP32Sum` 把 INT32 张量视为 raw binary32 位型，只归约最后一维；高层编译器当前接受一行最多 4096 个元素，宽度大于 256 时静态生成 `REDUCE0_PARTIAL/FINAL` 链，中间和留在 CME，CPU 不计算浮点值。高层 `RoPE` 接受形状相同的 INT16 输入和编译期 Q1.15 系数张量，头宽必须为不超过 256 的偶数；超过 32 行时按行块切分并同时推进输入、系数和输出地址。运行时 B 矩阵、注意力主体和卷积前的 `img2col` 处理保留在 CPU。软件可见整数张量允许 INT4、INT8、INT16 或 INT32；INT4 采用每行独立补齐的双半字节存储，目前用于 Integer Vector，并由 Matrix `DIRECT_GEMM` 硬件路径接受；普通 Matrix 和 Complex 前端仍拒绝 INT4。完整规则见 [Packed INT4 存储 ABI](../docs/INT4存储ABI.md)。FP32 运算的数据通过 INT32 容器保存原始位型，不增加第五种软件数据类型编码。

使用 TVM Relax 进行实际 CModel 验证时，运行 `make tvm-aot-test`。该目标同时执行静态 AOT 检查和 `test_tvm_mixed_host_cmodel_e2e`：后者调用 Relax 分区、`RunCodegen`、TVM `c` 目标导出、NPU 模型 C 文件生成、驱动及 CModel，检查 INT32 输出和提交、响应、Cache 同步计数。测试所需的 TVM FFI Python 扩展位于 `.work/tvm_ffi_runtime`，首次构建步骤见 [TVM_STATIC_AOT.md](TVM_STATIC_AOT.md)。

Qwen3-0.6B 的完整 next-token 参考工作可通过 `make qwen3-int8-test` 运行。开发主机快速交互使用 `make qwen3-chat-python`，该目标启动 C++ 终端和常驻 PyTorch CUDA worker，将模型保留在 GPU，并在单轮增量解码中复用 KV Cache。无 Python 的 Matrix 命令仿真与 Host 混合执行使用 `make qwen3-chat`：先通过 `make qwen3-deploy-package` 生成固定格式模型包，再由纯 C++ Runtime、C11 驱动和 CModel 执行；运行时不依赖 Python、TVM、Transformers 或 Safetensors。该工作读取实际稠密 checkpoint，将每个线性层作为一个覆盖完整 K 轴的 W8A8 MatMul 计划；激活按 token 独立确定 scale，批内各行仍合并执行整数矩阵乘法，并在计划内部生成分块 INT32 累加。RMSNorm、RoPE、因果 Attention、SwiGLU 的逐元素部分和下一 token 选择由 Host 执行；词表投影按列分块，以满足单个 24-bit 外部区域窗口的容量限制。Prefill 默认按 16/32 行和最多 128 列生成 Direct 模板，M/N 尾块直接编码逻辑尺寸。单行 Decode 使用紧凑 A；满足 `M=1`、INT4、K 为 16 的倍数且不需 K 分段时，packed INT4 输入可直接作为 A 面板，不再由 CPU 补成 16 行。`rtl_sim` 通过 VCS 内的连续 AXI 控制访问减少 Socket 往返，`make qwen3-rtl-sim-benchmark` 可分别报告 Prefill、Decode 的周期与利用率。示例命令见 [Qwen3-0.6B INT8 推理测试](examples/qwen3_int8/README.md)，通用部署说明见 [模型编译与部署](../docs/模型编译与部署.md)。

## 2. 指令公共字段

| bit | 字段 | 说明 |
|---:|---|---|
| 127:122 | `opcode` | 6-bit 操作码字段；定义 0～56（31、53 保留为特殊用途） |
| 121:112 | `command_id` | 10-bit，范围 0～1023 |
| 111:104 | `wait_event0` | 等待事件 ID，`0xFF` 表示不等待 |
| 103:96 | `wait_event1` | 第二个等待事件 ID |
| 95:88 | `signal_event` | 完成后更新的事件 ID |
| 87 | `irq_success` | 成功时请求中断 |
| 86 | `irq_error` | 失败时请求中断 |
| 85 | `strict_numeric` | 复杂数学单元使用严格数值检查 |
| 84 | `ordered` | 要求按程序顺序处理 |
| 83:82 | `timeout_class` | 选择 4 组超时寄存器之一 |
| 81:80 | `dtype` | `0=int4`、`1=int8`、`2=int32`、`3=int16`；各 opcode 另行限制可用组合 |
| 79:0 | `payload` | 当前操作的全部执行参数 |

事件字段只保存 8-bit ID，不保存 generation。`EVENT_REARM` 把待重置的事件 ID 放在 `signal_event` 中；`EVENT_REARM_RANGE` 把从 0 开始的稠密事件池末 ID 放在该字段中。两者的等待字段均为 `0xFF`，Event Table 在硬件内部更新 generation。

直接提交低层 JSON IR 时，软件必须先确认该 Event ID 的旧生产者和全部等待者
已经结束，再提交 `EVENT_REARM`；还要等 `EVENT_REARM` 完成后才能提交使用同一
ID 的新生产者。高层编译器会生成满足这一顺序要求的批次信息。

## 3. 操作码

`opcode` 字段宽度为 6 bit。当前定义数值 0～56；57～63 未定义，汇编器、
驱动和硬件均应拒绝。

| 数值 | 名称 | 状态 |
|---:|---|---|
| 0 | NOP | P0 |
| 1 | EVENT_SIGNAL | P0 |
| 2 | EVENT_REARM | P0 |
| 3 | EVENT_JOIN | P0 |
| 4 | GLOBAL_FENCE | P0 |
| 5 | DMA_COPY_1D | P0 |
| 6 | DMA_COPY_ND | P0 |
| 7 | DMA_FILL | P0 |
| 8 | DMA_TRANSPOSE_2D | P0 |
| 9 | DMA_PACK | P0 |
| 10 | DMA_SPLIT | P0 |
| 11 | DMA_GATHER_ND | P0，功能位开启 |
| 12 | GEMM | P0 |
| 13 | BMM | P0 |
| 14 | GEMM_ACCUM | P0 |
| 15 | GEMM_ZERO | P0 |
| 16 | VADD | P0 |
| 17 | VSUB | P0 |
| 18 | VMUL | P0 |
| 19 | VFMA | P0 |
| 20 | VMAX | P0 |
| 21 | VMIN | P0 |
| 22 | VCMP | P0 |
| 23 | VSELECT | P0 |
| 24 | VCLAMP | P0 |
| 25 | VRELU | P0 |
| 26 | VACT | P0 |
| 27 | VSOFTMAX | P0 |
| 28 | VNORM | P0 |
| 29 | VROPE | P0，INT16 split-half，静态 Q1.15 系数表 |
| 30 | VSTAT | P0 |
| 31 | I2F/F2I | P0，同宽 signed Q 与 binary16/binary32 双向转换 |
| 32 | VADD_RESCALE | P0 |
| 33 | GEMM_ZERO_LOCAL | P0 |
| 34 | GEMM_ACCUM_HOLD | P0 |
| 35 | DIRECT_GEMM | P0 |
| 36 | VMUL_RESCALE | P0 |
| 37 | VREQUANTIZE | P0 |
| 38 | VFP32_ADD | P0，兼容名称；INT32=binary32×2，INT16=binary16×8 |
| 39 | VFP32_SUM | P0，FP32/FP16 可切换，支持编译期静态分片归约 |
| 40 | VFP32_MAC | P0，普通模式 FP32/FP16 可切换；扩展 scale 模式为 FP32 |
| 41 | VFP32_REQUANTIZE | P0，按编译期 scale 把 raw binary32 转成 packed INT4、INT8 或 INT16 |
| 42 | VARGMAX | P0，整数输入的首个最大值索引，支持编译期静态分片归约 |
| 43 | VFP32_REDUCE_MAC | P0，批量应用原生 Q4_0/Q6_K scale |
| 44 | SET_WEIGHT_WINDOW | P0，切换 16 MiB 权重窗口并形成静态程序屏障 |
| 45 | DMA_SCATTER_ND | P0，功能位开启；按 L1 UINT32 索引把连续记录写入 DDR |
| 46 | SET_KV_WINDOW | P0，切换 16 MiB KV 窗口并形成静态程序屏障 |
| 47 | MIXED_FMA | P0，INT32 容器为 binary32×2，INT16 容器为 binary16×8 |
| 48 | MQR4_GEMM | P0，W4A8 外部描述符 Matrix 路径 |
| 49 | ONLINE_SOFTMAX_PV | P0，外部描述符在线归约与 PV 累计 |
| 50 | DYNAMIC_A8 | P0，外部描述符 per-token dynamic A8 |
| 51 | FP32_MUL_SCALE | P0，无目的读取的 Matrix 尾处理缩放 |
| 52 | EVENT_REARM_RANGE | P0，批量更新从 0 开始的稠密 Event 池 |
| 53 | CONTEXT_GUARD | P0，仅由 Program Sequencer 消费；按运行时 position/valid-token 跳过静态命令块 |
| 54 | MQR4_CONTINUE | P0，复用上一条 MQR4 v2/v3 描述符，仅携带下一 tile 的 weight/profile/wide/output 四个 L1 地址 |
| 55 | MQR4_INLINE | P0，复用首个 ACCUM/tile0 模板，携带 REDUCE/FINAL phase 和四个 tile-local L1 地址；phase 使用 timeout_class[1:0] |
| 56 | DYNAMIC_A8_INLINE | P0，使用 M4TS 状态和三个 tile-local L1 地址生成紧凑的 per-token A8 描述符 |

DMA_GATHER_ND 和 DMA_SCATTER_ND 共用紧凑 payload：一个全局地址引用、L1
UINT32 索引表、一个 L1 连续区、块数和每块字节数。Gather 按
`src + index[i] * block_bytes` 读 DDR，Scatter 按
`dst + index[i] * block_bytes` 写 DDR；两者都原样复制记录，packed INT4 无需
解包。I2F/F2I 的低 5-bit 元数据给出定点小数位数，bit 5 选择 F2I 方向。

## 4. 地址压缩

### 4.1 AREF28

DMA 使用 28-bit 地址引用：

```text
[27]       space       0=L1，1=系统地址
[26:24]   base_select
[23:0]    byte_offset
```

L1 地址要求 `base_select=0`。系统地址的基地址编号为：

| 编号 | 基地址 |
|---:|---|
| 0 | zero |
| 1 | input |
| 2 | weight |
| 3 | work |
| 4 | output |
| 5 | kv |

实际地址等于 C 配置给出的基地址加 `byte_offset`。AXI Master 地址宽度固定为 40 bit，因此 C 配置中的首地址必须满足 `0 <= addr < 2^40`，存储区末端不得超过 `2^40`。高层编译器按张量用途选择基地址编号，只把存储区编号和区内偏移写入指令；更换 SoC 内存位置时不需要重新运行 Python 编译器。

### 4.2 LREF12、LREF14 与 LREF16

- 矩阵单元使用 LREF14，数值单位为 64 byte，可表示约 1 MiB L1 地址范围。
- 矩阵偏置使用 LREF12，数值单位为 64 byte，可表示 256 KiB L1 地址范围。
- 向量和复杂数学单元使用 LREF16，数值单位为 16 byte，也可表示约 1 MiB L1 地址范围。
- 矩阵偏置引用值 0 表示没有偏置；L1 分配器从非零地址开始。

## 5. 各类 payload

### 5.1 DMA

COPY 指令：

```text
[79:52] src_aref
[51:24] dst_aref
[23:4]  element_count
[3:2]   dst_dtype
[1]     保留为 0
[0]     保留为 0
```

`DMA_COPY_ND` 表示连续张量的扁平复制。高层编译器遇到带行间隔的数据时，会按行生成多条 `DMA_COPY_1D`；汇编器若直接收到不连续的 COPY_ND，会给出错误。

FILL 指令使用 `[79:52]` 保存目标地址、`[51:32]` 保存元素数、`[31:0]` 保存填充值。

TRANSPOSE 指令使用两个 AREF28，并在低 24 bit 保存 8-bit 行数、8-bit 列数和目标数据类型。最低两个 bit 必须写成 0。行数和列数均为 1～255。

PACK/SPLIT 使用两个 AREF28，并按下列方式保存分段参数：

```text
[23:18] segment_count-1
[17:12] segment_elements-1
[11:0]  segment_stride_bytes-1
```

分段数和每段元素数均为 1～64，分段字节数由每段元素数与命令数据格式共同确定；分段跨距为 1～4096 byte。

### 5.2 矩阵

GEMM、GEMM_ACCUM 和 GEMM_ZERO：

```text
[79:66] A_lref14
[65:52] B_lref14
[51:38] C_lref14
[37:26] bias_lref12
[25:20] M-1
[19:14] N-1
[13:8]  K-1
[7]     保留为 0
[6:5]   C dtype
[4:0]   requant_shift
```

BMM：

```text
[79:66] A_lref14
[65:52] B_lref14
[51:38] C_lref14
[37:32] batch-1
[31:26] M-1
[25:20] N-1
[19:14] K-1
[13]    保留为 0
[12:11] C dtype
[10:6] requant_shift
[5:0]  保留为 0
```

三个矩阵地址使用 64-byte 单位。偏置也使用 64-byte 单位，但字段宽度为
12 bit，因此偏置必须位于 L1 的非零地址且低于 256 KiB；偏置引用值 0
明确表示“不加偏置”。偏置元素的数据类型为 INT32。对输出通道
$o=0,1,\ldots,N-1$，`bias[o]` 会加到该通道在全部 M 行中的结果上。
例如 `M=2、N=3` 时，偏置形状是 `[3]`，计算结果分别为
`C[0,0..2] += bias[0..2]` 和 `C[1,0..2] += bias[0..2]`。

M、N、K 以及 BMM batch 的范围均为 1～64。B 矩阵必须按
`KT × NT` tile 排列。`requant_shift` 直接保存 0～31，不再使用少数几个
预设值；例如 Q5 模型可直接保存 5。C 为 INT32 时该字段必须为 0。

Matrix-B 的元素位置按 `K` 外层 tile、`N` 外层 tile、`K` 内层索引和
`N` 内层索引依次排列。以 `KT=16、NT=8、K=4、N=2` 为例，四行的起始
元素编号是 `0、8、16、24`。连续保存的 `4×2` 数据不能直接作为 B。

注意力中的 K、V 是运行时结果。编译器会先用 FILL 初始化目标 tile，再按
head 提取数据；K 经连续 TRANSPOSE 后，用 PACK/SPLIT 写入 tile，V 也用
PACK/SPLIT 写入 tile。这样，每个有效元素和尾部填充位置都有明确的写入来源，
不会依赖 L1 SRAM 的上电内容。CModel 新建内存时恰好为零，不代表硬件 L1
在复位后自动清零。

A、B 必须使用相同的数据类型。普通 GEMM/BMM 只能为 INT8 或 INT16；
packed INT4 的同类型 W4A4 以及作为 W4A8 B 权重的模式只对 `DIRECT_GEMM` 开放。GEMM 和 BMM
中的保留位必须写成 0。GEMM_ZERO 的 A、B、bias、K、保留位和
`requant_shift` 字段均为 0。

`DIRECT_GEMM` 每条命令直接编码 1～16 的逻辑 M/N。兼容 C 使用固定 16×16
物理面板；M=1 可设置 `compact_c=1`，把 16 个 INT32 结果写成连续 64 byte。
W4A4 K 为 1～511，W4A8 K 为 1～4864，W6A8 K 为 1～2048，INT8/INT16 K 为 1～16384。W6A8 只用于 M=1 原生 Q6_K 分块部分和。A/B 输入与 partial 的 L1 地址、stride 和 region size 均由编译器写入指令；M=1 A 流水缓存每条命令的实际装载量由 K 和数据格式确定，不使用模型相关 RTL 参数。超过单条容量时由编译器静态切 K 段。Matrix 重量化 profile 使用拆分在 M/N 高位和低标志区的 10-bit slot 编号，0 保持 INT32 输出，1～1023 选择 `PARAM_L1_BASE + profile×64`；MQR1 占 3 个 slot，W4A8 对称 MQR2 占 2 个 slot。M/N 的有效低 4 bit 仍直接编码 1～16，旧命令的高位为 0，语义保持兼容。
编译器对全部 Direct 任务设置 `compact_a=1`：每个 K group
的 A 占用分别为 INT8 的 `8ceil(M/2)` byte 和 INT16 的
`8ceil(M/4)` byte，每个 16 行 tile 起始地址保持 64 byte 对齐。常量 B 的无效
K/N 元素在编译期补零并按 Direct 格式重排；逻辑 K 超过单段上限时，第一段设置
`accumulate_c=0`，后续段设置 `accumulate_c=1` 并复用同一 C 区域；Matrix 输出
由后继 Complex 原地重量化，或由 NPU DMA 复制逻辑 `4N` byte，不生成 CPU 面板
转换记录。Direct 路径本身不带 bias、重定标或激活后处理。

LFM2.5 原生 Q4_0 使用 `q4_block_partials=true` 的 W4A8 Direct 计划。该模式限于
M=1、紧凑 C 且禁止旧 C 累加，一条命令按每 32 个 K 输出一行 64-byte、16-lane
INT32 部分和。`plan_native_q4_w4a8_linear()` 按 N tile 和最长 4096 K 划分静态
Matrix 段；后继 Complex FP32_MAC 使用同序的原生 block scale 累加 FP32 结果，
不会把多个 Q4_0 block 的 scale 合并为单个 per-channel scale。

### 5.3 向量

```text
[79:64] src0_lref16
[63:48] src1_lref16
[47:32] src2_lref16 / compare / clamp
[31:16] dst_lref16
[15:11] rows-1
[10:6]  length-1
[5:4]   broadcast0
[3:2]   broadcast1
[1:0]   broadcast2
```

行数和每行元素数均为 1～32。`VCMP` 在 src2 字段的高 3 bit 保存比较方式，并输出 INT8 mask。`VSELECT` 的 src2 字段保存 mask 地址。`VCLAMP` 把 src1/src2 字段解释为两个 signed 16-bit 立即数。

标量加法由高层编译器改写为“L1 标量张量 + scalar broadcast”，因此不需要把标量数值塞入额外参数区。

### 5.4 复杂数学

```text
[79:64] src0_lref16
[63:48] aux_lref16
[47:32] dst_lref16
[31:27] rows-1
[26:19] length-1
[18:0]  function metadata
```

行数为 1～32，每行元素数为 1～256。ACT、SOFTMAX、NORM 和 ADD_RESCALE 的幂指数模式比例参数必须是 `2^e`，其中 `e` 为 -8～7；相应数值参数模式从 64-byte L1BUF 参数记录取得 scale 和 zero point。MUL_RESCALE 与 REQUANTIZE 只使用整数定点参数记录，其中 REQUANTIZE 接受 INT8、INT16 或 INT32，目标格式为 packed INT4、INT8 或 INT16。INT4 在每行内先写偶数元素的低半字节，再写奇数元素的高半字节；奇数长度行的末字节高半字节为 0。`rows=1` 的 INT8 目标可设置 `matrix_compact_a=true`，让每四个有效 byte 占一个 8-byte group，直接供 M=1 Direct Matrix 使用。NORM 幂指数模式的 epsilon 可选 `1e-5`、`1e-6`、`1e-3`、`1e-4`，数值参数模式可使用任意有限正 FP32 epsilon。

LayerNorm 的 gamma 地址按 16 byte 保存。beta 必须位于 gamma 数据之后的下一个 64-byte 对齐地址。例如 gamma 是 16 个 INT16，共 32 byte，gamma 位于 `0x2000` 时，beta 应位于 `0x2040`。

## 6. 高层编译器处理规则

- 连续 COPY_ND 可直接编码；带行间隔的复制按最内层连续行拆为 COPY_1D。
- Matrix 的 M 超过 64 时，编译器按连续的 64 行拆分，并为每条指令修正
  A、C 地址。BMM batch 超过 64 时按最多 64 个 batch 拆分；若 M 和
  batch 都超出字段容量，则先选中一个 batch，再拆 M。N 或 K 超过 64
  时不直接拆分，因为 B 使用 tile 排列，而指令中没有保存子块所需的
  B 跨距；编译器会指出不能安全拆分的维度。
- Vector 的行数和每行元素数都可超出 32。行数按最多 32 行拆分；每行元素
  数按 `32 + 32 + … + 尾部元素` 拆分。由于指令不保存原张量的行跨距，
  每行元素数超过 32 时会逐行发出指令。例如 `[2,48]` 的逐元素加法生成
  四条指令，对应第 0 行的 32、16 个元素和第 1 行的 32、16 个元素。
  每个分块的 L1 地址仍须满足 16-byte 对齐要求。
- Complex 的行数超过 32 时按连续的 32 行拆分。ACT、ADD_RESCALE、MUL_RESCALE 和 REQUANTIZE 是
  逐元素计算，每行元素数超过 256 时还可逐行拆分。SOFTMAX、NORM 和
  STAT 会使用一整行的数据计算统计值，不能沿每行元素方向拆开；这类操作
  的每行元素数超过 256 时，编译器会停止并说明原因。
- 复杂数学单元的比例字段保存 `2^e`，其中 `e` 为 -8～7。注意力分数若
  需要 $1/\sqrt{d}$ 这类非 2 的整数次幂，编译器选择一个可精确编码的
  SOFTMAX 比例，再把剩余因子的平方根分别折入 Q、K 投影权重。编译器以
  对称的 Q/K 因子为起点，检查附近的因子组合；比较每个 head 中重编码后
  的 $W_QW_K^\mathsf{T}$ 与目标值，优先选择误差较小且能保留非零小权重
  的组合。这样不会在 SOFTMAX 前增加一次完整分数张量的整数舍入。例如
  Q5、head width 为 8 时，可使用 `SOFTMAX src0_scale=1/64`，并让 Q、
  K 权重因子的乘积接近 $1/\sqrt{2}$。
- 前端默认 `fraction_bits=6`。矩阵的 5-bit `requant_shift` 可直接保存
  0～31，因此 Q5、Q6 和 Q8 模型都不需要改成其他小数位数。
- 编译器先尝试让常量和当前需要的张量保存在 L1。当常量、输入输出和中间
  张量无法放入 `--l1-bytes` 指定的容量时，会自动启用有限 L1 调度。常量
  保存在 weight 存储区，模型输入保存在 input 存储区，中间结果保存在 work
  存储区，最终结果保存在 output 存储区；只在计算期间存在的内部暂存块不
  分配系统内存副本。调度器按张量及暂存块的首末使用任务分配物理 L1 地址，
  在最后一个使用者完成后才允许后续数据复用该地址。
- 大矩阵采用输出块组调度。设一个组包含 `R` 个 M 方向块和 `W` 个 N 方向
  块，则每个 K 步先各装入 `R` 个 A 块和 `W` 个 B 块，再执行全部 `R×W`
  次矩阵更新。A 块在同一步内被 `W` 个输出块复用，B 块被 `R` 个输出块
  复用；INT32 输出部分和保留在 L1，直至该组的最后一个 K 步结束。存在多个
  K 块时使用两组 A/B 暂存地址，使相邻 K 步的操作数地址独立。组尺寸必须
  满足 L1 容量，编译器在可行候选中优先减少 A/B 搬运量。一个输出块组可
  包含多于 8 个 Matrix 任务；这些任务分多轮进入 Task Table，组内数据在
  最后一轮完成前保持有效。
- 预排的 Matrix-B 块直接从 weight 区装入 L1，输入块直接从 input 区装入
  L1，完成的输出块直接写入 output 区，不生成 DDR→DDR staging。已有的
  COPY、FILL、PACK、SPLIT 和 TRANSPOSE 若用于系统内存数据重排，也直接在
  所选系统存储区与最终 L1 暂存块之间执行。有限 L1 调度只在地址存在复用
  风险时强制程序顺序，地址生命周期互不重叠的任务可继续由依赖关系调度。
- 有限 L1 调度生成的所有系统内存引用仍然是“存储区编号 + 24-bit 区内
  偏移”。Python 端不会填入 SoC 物理基地址。`runtime.json` 中的
  `memory_schedule` 给出实际峰值 L1 用量、load、reload、spill 数量、
  可重复使用的 L1 地址数量以及调度前后的任务数，便于检查 DMA 传输安排。
- 同时处于使用期的依赖事件最多为 255 个。任务数超过 255 时，编译器按
  事件的最后一个使用者释放 Event ID，并在再次使用前插入
  `EVENT_REARM`。
- 通用动态事件分配仍可生成逐项 `EVENT_REARM`。静态完整模型把同一安全点
  使用的 ID 稠密分配为 0～N，并生成一条 `EVENT_REARM_RANGE`；Program
  Sequencer 在该命令前后排空窗口，硬件随后以一项/周期更新 Event Table。
  后继生产者只在整个池完成换代后提交，因此不需要 255 条独立控制命令，
  也不需要 CPU 逐项等待。

这些检查的目的，是避免生成字段齐全但计算含义已经改变的指令。

## 7. 使用方法

### 7.1 配置编译目标硬件

编译器使用 `TargetConfig` 描述模型将要运行的 NPU 实例。不同参数控制不同工作：`l1_bytes` 限制 L1 地址分配，`task_entries` 限制每次提交的任务数，`base_mul_rows` 与 `base_mul_cols` 指定外积 PE 阵列的行数和列数，`mt`、`kt`、`nt` 描述数据 tile。INT8 与 INT16 是软件可选择的张量数据类型；INT16 由四个字节部分乘积组合得到。`l1_banks` 用于合法性检查、统计和基址 Bank 分配；硬件仍按字节地址交织选 Bank。默认开启 `l1_bank_coloring`，使不同执行单元的读缓冲尽量选择不同起始 Bank。编译时使用的配置必须与 RTL 实例一致。默认配置如下：

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `l1_base` | 4096 (`0x1000`) | 编译器可分配的首个 L1 地址，低地址可留给软件或硬件暂存数据 |
| `l1_bytes` | 1048576 (1 MiB) | L1 Buffer（L1BUF）总容量 |
| `l1_banks` | 16 | L1 Buffer 的硬件 bank 数；用于检查、选址与统计 |
| `l1_bank_coloring` | `true` | 按不同执行单元的读关系选择合法基址；容量不足时自动回退到紧凑分配 |
| `ddr_bytes` | 2097152 (2 MiB) | 每个可重定位 DDR 存储区可使用的容量 |
| `axi_addr_bits` | 40 | AXI Master 地址位数，当前固定为 40 |
| `mt` / `kt` / `nt` | 8 / 16 / 8 | 数据 tile 在 M、K、N 三个方向的尺寸；当前 Matrix-B 存储格式要求 `kt=16`、`nt=8` |
| `base_mul_rows` / `base_mul_cols` | 16 / 16 | 外积 PE 阵列的行数和列数，与数据 tile 尺寸是两组不同参数 |
| `task_entries` | 8 | 硬件 Task Table 可同时保存的任务项数 |

可以把目标硬件参数写入 JSON 文件，并通过 `--target-config` 传给编译器。仓库中的 `compiler/examples/target_config.json` 可以直接复制后修改。JSON 数字采用十进制；完整格式如下：

```json
{
  "l1_base": 4096,
  "l1_bytes": 1048576,
  "l1_banks": 16,
  "l1_bank_coloring": true,
  "ddr_bytes": 2097152,
  "axi_addr_bits": 40,
  "mt": 8,
  "kt": 16,
  "nt": 8,
  "base_mul_rows": 16,
  "base_mul_cols": 16,
  "task_entries": 8
}
```

例如，下面的命令读取 `target.json`，再把 L1 容量改为 512 KiB、bank 数改为 8、基础乘法器阵列改为 `8×16`，并把 Task Table 容量改为 4：

```bash
conda run -n tf_2_18 python compiler/traditional/npu_model_compiler.py \
  model.keras \
  --output-dir build/model \
  --target-config target.json \
  --l1-bytes 524288 \
  --l1-banks 8 \
  --base-mul-rows 8 \
  --base-mul-cols 16 \
  --task-entries 4
```

参数采用“默认值、JSON 文件、命令行选项”的覆盖顺序，右侧来源优先级更高。可在命令行中覆盖的硬件参数如下：

| 选项 | 说明 |
|---|---|
| `--l1-base` | 设置编译器开始分配数据的 L1 地址 |
| `--l1-bytes` | 设置 L1 Buffer 总字节数，范围为 8 B～1 MiB，并且必须是 8 B 的整数倍 |
| `--l1-banks` | 设置硬件 L1 bank 数，必须是正的 2 的整数次幂，并且能够整除 L1 中的 64-bit 字数；该值用于检查和统计，不改变连续地址分配方法 |
| `--ddr-bytes` | 设置每个 DDR 存储区的容量，不得超过 $2^{24}$ B |
| `--mt` | 设置数据 tile 在 M 方向的尺寸，不表示 PE 阵列的行数 |
| `--kt` | 设置参与乘加的 K 方向 tile 尺寸；当前必须为 16 |
| `--nt` | 设置数据 tile 在 N 方向的尺寸；不表示 PE 阵列的列数，当前必须为 8 |
| `--base-mul-rows` | 设置外积 PE 阵列的行数，与 `mt` 分开配置 |
| `--base-mul-cols` | 设置外积 PE 阵列的列数，与 `nt` 分开配置 |
| `--task-entries` | 设置 Task Table 项数，允许值为 1～32 |

`kt` 和 `nt` 同时决定编译器生成的 Matrix-B 数据排列方式，也决定 RTL 读取 B 数据时的地址步长。当前硬件按 `16×8` 的小块读取，因此编译器会拒绝其他 `kt` 或 `nt` 值，避免生成能够通过编译但会被硬件按错误地址读取的模型。`mt` 只影响模型在 M 方向的任务拆分，可以按目标实例配置。

外积阵列的每个 PE 含 16 个 4×4 基础乘法器。设 PE 阵列尺寸为 $R_\mathrm{pe}\times C_\mathrm{pe}$，则 PE 数与基础乘法器数为：

$$
P=R_\mathrm{pe}C_\mathrm{pe},\qquad
M=16P.
$$

其中，$P$ 是 PE 数，$M$ 是 4×4 基础乘法器数。当前逻辑接口有 16 个输出 lane，4 个物理 PE 分四相位覆盖它们，共使用 64 个基础乘法器。

W4A4 模式下，一个 Direct Matrix PE 在一个计算周期读取 16 个 packed INT4 激活和权重并完成 16 个 MAC；W4A8 每周期读取 8 个 INT8 激活与 8 个 packed INT4 权重。packed INT4 字节的低半字节为偶数元素，高半字节为奇数元素，尾部奇数个元素时最后一个高半字节补零。同类型 INT8 每周期读取 4 个 K 元素，INT16 每周期读取 1 个 K 元素。16 个 4×4 基础乘法器分别形成 16 个 4×4、组合为 8 个 8×4、4 个 8×8 或 1 个 16×16 乘积，并进入 4×signed16、2×signed32 或 1×signed64 累加器。阵列中的 A 数据按行广播，B 数据按列广播；每个有效 PE 计算一个输出位置的本次 K 方向贡献。只有显式 `DIRECT_GEMM` 使用专用 Panel 布局；所有 Matrix 乘法共享这一套 4-PE、16-lane 逻辑阵列。

普通 Matrix 指令仍由 Scalar 控制器负责逐元素地址生成、局部部分和、bias 和后处理，但乘法请求转换为 `array_uop`，交给同一套可重构 PE 阵列执行。BMM 和带 bias 的任务使用这条控制路径；满足 Direct 条件的矩阵和 M/N 尾块优先生成 `DIRECT_GEMM`。编译器为 A 分配紧凑面板，并在编译期对常量 B 补零和重排；Runtime 只需转换尚为行主序的动态 A，C 仅还原逻辑结果范围。packed INT4 对 `DIRECT_GEMM` 开放同类型 W4A4 和 W4A8 权重模式，普通 Scalar 控制路径继续拒绝 INT4。Vector `MUL/FMA` 使用独立 Vector Multiply Unit，可与 Matrix PE 阵列并行。`base_mul_rows` 和 `base_mul_cols` 必须是正整数且能被 4 整除，用于确定共享 Matrix PE 阵列的尺寸。大矩阵的输出块组尺寸按 L1 工作集和 A/B 复用收益选择；Task Table 容量只决定组内命令需要分为多少轮准入。模型显式指定 `block_group_rows`、`block_group_columns` 时，编译器优先采用模型给出的数值，并继续检查 L1 是否能够容纳所需暂存区。

RTL 根据 64-bit 字地址选择 L1 bank，编译器只分配连续字节区间，不能在保持地址不变的同时另外选择 bank。低层 JSON IR、`runtime.json` 和 `manifest.json` 的 `l1_bank_statistics` 会明确写出 `bank_count`、`word_bytes`、`words_per_bank`、`bank_select_source` 和 `compiler_selects_bank=false`。生成的 C 头文件也提供 `L1_WORD_BYTES`、`L1_WORDS_PER_BANK` 和 `L1_COMPILER_SELECTS_BANK` 宏，避免把 `l1_banks` 误解成一个尚未实现的编译器选址开关。

`task_entries` 直接限制单次 AXI burst 的命令数。编译器同时受固定 burst 最多 8 条指令的限制，因此每次提交不超过 `min(task_entries, 8)`。普通批次之间不要求清空 Task Table：Runtime 先提交最多 8 条命令，随后每确认一个最早完成的任务便补交一条命令，形成滚动 outstanding 窗口。只有 `host_sync_before`、`host_sync_after` 或 `EVENT_REARM` 要求同步时，Runtime 才等待并确认规定范围内的全部任务。一个输出块组可跨越多次提交；其仍被引用的 L1BUF 数据必须保持有效。

高层编译器按 L1 字节区间建立 RAW、WAR 和 WAW 依赖。未提供精确区间的旧 lowering 仍按整个张量保守处理；Matrix 与 Complex 的独立行块则只等待实际覆盖自身输入的生产者。Matrix 结果直接被 Complex 使用时，普通 Matrix 输出按 32 行切块，结果保留在 L1BUF，并生成逐块事件边。准入顺序采用 `dependency_ready_engine_interleave`：一个生产块之后优先放入已经拓扑就绪的其他引擎消费者，再放入下一生产块。例如 64 行 Matrix→SiLU 会形成 `Matrix[0:32]、SiLU[0:32]、Matrix[32:64]、SiLU[32:64]`，前一 SiLU 不等待后一 Matrix。这样有限 Task Table 中同时存在 Matrix 与 Complex 工作，硬件可在两个引擎间形成流水。`runtime.json` 的 `instruction_schedule` 记录跨引擎依赖数、Matrix→Complex 边数和相邻流水对数。

TVM Relax 分区器会把数据流相连且均由 NPU 支持的复合算子合并为一个外部函数，再统一交给上述低层调度器。以量化后的 `MatMul → requantize → Sigmoid` 为例，Matrix 累加结果和 requantize 结果均作为同一函数内的 L1BUF 中间张量，不生成函数间主机写回；64×16 图在延迟常量装载策略下生成 `Matrix、requantize、Matrix、requantize、Sigmoid、Sigmoid` 的准入顺序，并保留两条 Matrix→Complex 逐块事件边。命令准入顺序不构成全局串行屏障，各引擎仍由事件依赖独立推进。分区序列化按 SSA 对象跟踪局部复合函数参数和返回值，重复的 Relax 名称提示不会造成节点重名或错误输出。

TVM 的 `relax.take`、`gather` 和 `gather_nd` 在 `axis=0、batch_dims=0`、rank-2
常量表和 rank-1 INT32 索引条件下统一 lower 为 `DMA_GATHER_ND`。记录宽度由
常量表末维和 dtype 在编译期计算；一次指令支持 1～256 个索引、每条记录
1～4096 byte。仅由 Gather 读取的常量保留在 weight DDR 镜像中，不分配 L1
副本，也不生成 `__load_constant_N`；有限 L1 调度只装入索引并为结果分配 L1，
随后直接从 DDR 取记录。packed INT4 的每一行独立补齐到字节边界。

CModel 的 `matrix_complex_overlap_cycles` 计数器用于验证实际执行重叠，而不是仅检查命令排列。64×16 INT8 Matrix→SiLU 回归中，流水版本与两个独立 32 行参考调用逐元素一致；单次流水调用观测到 290 个 Matrix MAC 活跃周期，其中 162 个周期与 Complex 同时活跃。

常量镜像不再由一条覆盖整个 arena 的 DMA 命令统一搬入。编译器只为实际被计算任务读取的常量生成独立 `__load_constant_N`，按首次使用顺序排列，并与输入和 Direct panel 搬运组成一条显式 DMA 链。这样第一块权重到达后即可启动 Matrix，后续权重可在前一 Matrix 执行期间预取；依赖归约仍保证每条计算命令只在自身输入和权重可见后启动。`runtime.json` 的 `instruction_schedule` 记录 `constant_prefetch_blocks`、`runtime_load_count` 和 `dma_compute_overlap_candidates`。两个独立 64×64 INT8 投影的 CModel 回归逐元素正确，并观测到 6,198 个 DMA/计算重叠周期；`dma_compute_overlap_cycles` 只统计 DMA 与 Matrix、Vector 或 Complex 实际同时活跃的周期。

有限 Task Table 下，准入器依次优先保持有状态 Complex 分片连续、接入已就绪的跨引擎计算消费者、提交下一块权重预取，最后才提交仍需等待计算结果的输出 DMA。该顺序防止输出写回命令占住小窗口并阻挡已就绪的预取。两个 64×64 INT8 投影在 `task_entries=2` 时由 27,544 周期降为 25,978 周期，DMA/计算实际重叠由 0 增至 1,567 周期；任务依赖、命令内容和输出数值不变。

Softmax、RMSNorm 和 FP32_SUM 的分片链属于一个有状态的 Complex 事务。编译器在准入排序中保持同一 `complex_slice_group` 连续，其他引擎仍可并行执行，但另一条 Complex 指令不能插入 PARTIAL 与 FINAL 之间。各片的源地址、参数地址和输出地址均在编译期确定，运行时只提交生成的 cmd128 和事件关系。

`FP32_MAC` 的基本形式计算 `dst[row,i] = fma(src0[row,i], src1[row,i], dst[row,i])`，乘加只进行一次最近偶数舍入。命令头继续使用 INT32 dtype；`src1` 和 `dst` 保存 raw binary32，`src0_i32=true` 时 `src0` 是 Matrix 产生的 signed INT32 累加值，否则也保存 raw binary32。四输入形式增加 `src2[row,0]` 作为每行 activation scale，并允许 `src1[0,i]` 沿行广播，计算顺序变为 `fma(fma(src0, src1, 0), src2, dst)`；两个 FMA 边界分别舍入。`src2` 每行占一个 16-byte 记录，只有第一个 raw binary32 word 有效。scale 张量、初始累加值、地址和命令均由模型编译阶段生成，CPU 不转换或运算浮点值。元素长度超过 256 时，编译器沿行和特征轴拆分，并同步推进相关地址；特征广播的 `src1` 只沿特征轴推进，`src2` 只沿行推进。

`MIXED_FMA` 是公开的三操作数原地融合指令：`dst = fma(src0, src1, dst)`。
源与目的 dtype 必须一致；INT32 表示 raw binary32，INT16 表示 raw binary16。
单条命令支持 1～32 行、每行 1～256 个元素，尾 lane 由写 strobe 屏蔽。
可选字段 `input_fixed`、`output_fixed`、`input_fraction_bits` 和
`output_fraction_bits` 直接编码进指令元数据；输入模式会先把 A、B、C 从同一
signed Q 格式转成目标浮点格式，输出模式则执行最近偶数舍入和饱和重量化。独立
`I2F` 和 `F2I` 操作只需 `src0`、`dst` 和 `fraction_bits`，共享字段 31，方向由
metadata bit 5 编码；任意 scale/zero-point 或窄目标格式仍由
`FP32_REQUANTIZE` 表达。兼容名称 `FP32_ADD/SUM/MAC` 的普通三张量形式同样接受
INT16：分别执行八路 binary16 加法、八路普通 FMA，或以八路输入树归约成每行一个
binary16；INT32 维持两路 binary32。FP16 MAC 不接受 `src0_i32`、逐行 scale、
特征广播或 reduce-MAC 扩展。

兼容 Direct Array 的 C 结果采用 16×16 tile-major、列对交织的 panel 布局，不能直接伪装成普通行主序张量。编译器对 `Requantize` 以及布局无关的逐元素后缀 `SiLU/GELU/Sigmoid/Tanh` 建立安全的 panel 原地流水：每个 1,024-byte C tile 完成后由 Event 直接唤醒 INT32→INT4/INT8/INT16 重量化和后续 Complex 指令；静态量化参数随 Matrix 操作数预取，同一 panel 的指令连续准入，后一 Matrix tile 可与前一 Complex tile 同时运行。Runtime panel 记录保存最终输出 dtype，在保持 1,024-byte 物理 tile 步长的同时将窄位宽结果恢复为普通行主序输出；旧记录的保留值 0 继续解释为 INT32。自然 packed INT4 的 M=1 计划使用连续 64-byte 紧凑 C，Complex 或 NPU DMA 直接按行消费，完全跳过 Runtime C restore。归约、RoPE 和转置仍需明确的布局转换，编译器不会错误解释这些布局。32×16×32 INT8 `Direct MatMul→Requantize→SiLU` 回归与普通路径逐元素一致，并观测到 26 个 Matrix/Complex 同时活跃周期；M=1 INT4 紧凑 C 回归同时覆盖 Matrix→INT4 Requantize 和奇数 N 尾部打包。

这些配置值会写入低层 JSON IR 的 `target` 对象、`runtime.json`、`manifest.json` 以及生成的 C config。C 头文件还会生成对应的尺寸宏，驱动和模型程序可在启动前检查模型配置是否与当前 NPU 实例一致。`SYSTEM_MEMORY_BYTES` 的默认值给出输入、权重、工作区、输出和 KV 存储区合计需要的最少系统内存字节数，CModel runner 可以按编译结果分配系统内存；C 工程也可以在 memory config header 中把它改为更大的物理内存窗口容量。

### 7.2 编译框架模型

```bash
conda run -n tf_2_18 python compiler/traditional/npu_model_compiler.py \
  model.keras \
  --output-dir build/model \
  --model-dtype int8 \
  --fraction-bits 5
```

PyTorch 文件需要显式确认文件可信：

```bash
conda run -n tf_2_18 python compiler/traditional/npu_model_compiler.py \
  model.torchscript \
  --output-dir build/model \
  --trust-model \
  --pytorch-format torchscript \
  --input-shape 0=1,16
```

支持的输入格式选项为 `json`、`keras`、`pytorch`、`tflite` 和 `onnx`。`auto` 根据文件后缀选择。`--model-dtype` 接收 `int4`、`int8` 或 `int16`；INT4 的 `fraction-bits` 必须适合 4-bit 有符号范围。

### 7.3 汇编低层 JSON IR

```bash
python3 compiler/traditional/npu_assembler.py \
  compiler/examples/int8_regression.json \
  --output-dir .work/npu-int8 \
  --emit-c-header
```

### 7.4 检查已有结果

```bash
python3 compiler/traditional/npu_model_compiler.py \
  model.json \
  --output-dir build/model \
  --check
```

`--check` 重新编译并逐字节比较，不修改已有文件。

## 8. 测试

普通环境：

```bash
python3 -m unittest discover -s compiler/tests -v
```

Keras、TFLite、PyTorch 和 ONNX 全部前端：

```bash
conda run -n tf_2_18 python -m unittest discover \
  -s compiler/tests -v
```

测试包含 packed INT4、INT8、INT16、INT32 张量检查、操作专有数据类型约束和保留位检查、各 payload 位段逐位检查、事件 ID、功能位操作码、COPY_ND 拆分、生成 C 文件编译、文件稳定性和真实框架模型导入。

普通 L1BUF 的每个 Bank 使用 1R1W 伪双端 RAM，Matrix 与 Vector 独立提交请求。基址满足 `bank=(address//8)%16`；64B 对齐允许 Bank 0/8 两种起点，Matrix-B 的 256B 对齐和 Direct Panel 排布保持原定义。该策略降低并行读冲突，不保证任意运行时访问都不冲突。可在 `--target-config` JSON 中设置 `"l1_bank_coloring": false` 做对照。
