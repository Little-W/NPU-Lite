# 大规模 Transformer 端到端压力测试

本目录提供一个固定规模、可重复生成的大 FFN Transformer 推理测试。输入表示 4 个连续 token 的嵌入特征，每个 token 含 64 个特征；模型经过一个 Transformer Encoder 后，为每个 token 生成 16 个词表分数。这个用例重点检查大权重文件、大矩阵分块、接近指令编号容量上限的程序、驱动分组提交、CModel 执行及全输出误差，不把分类正确率作为通过条件。

> [!important] 与小型 Transformer 用例的区别
> `../transformer/` 用 14884 个参数检查自然语言分类。本目录使用 230672 个参数，参数总数约为前者的 15.5 倍；FFN 最大权重矩阵为 `[64,1664]`。扩展层的 N 和压回层的 K 都超过一条矩阵指令可表示的 64 元素轴长，因此编译器必须生成分块搬运、部分和累加、重缩放和结果写回任务。

## 1. 固定模型规模

| 项目 | 数值 |
| --- | ---: |
| token 数 | 4 |
| 模型宽度 | 64 |
| 编码器数 | 1 |
| 注意力 head 数 | 4 |
| 每个 head 的宽度 | 16 |
| FFN 隐藏宽度 | 1664 |
| 词表大小 | 16 |
| 总参数 | 230672 |
| 参数的 INT8 原始字节数 | 230672 |
| 逻辑矩阵乘法次数 | 15 |
| 估算 MAC 次数 | 923648 |

输入、权重、中间结果和输出采用 INT8 Q5，矩阵乘法用 INT32 保存部分和。LayerNorm、Softmax 和 GELU 中需要复杂函数的部分按 `INT8 → FP32 → INT8` 处理。

## 2. 模型结构

```text
token_embedding_features [1,4,64]
  │
  ├─ Transformer Encoder
  │    ├─ MultiHeadAttention(4 heads, head width 16)
  │    ├─ Add + LayerNorm
  │    ├─ Dense(64 → 1664, GELU)
  │    ├─ Dense(1664 → 64)
  │    └─ Add + LayerNorm ───────────────► encoder1_probe [1,4,64]
  │
  └─ Dense(64 → 16) ────────────────────► vocabulary_logits [1,4,16]
```

构建脚本使用固定随机种子 `20260728`。编码器的 Q、K 使用 0.25 倍分 head 单位矩阵，所以注意力分数会随输入内容改变。V、注意力输出投影和 FFN 使用稠密 Q5 权重。末尾词表投影使用取自 64 阶 Hadamard 矩阵的 16 个稠密列，系数为正负 0.125；该矩阵的数值范围可由 Q5 准确表示，并能避免随机输出层把有效信号压得过小。

## 3. 大矩阵尺寸

下表中的 M、N、K 对应 $C_{M\times N}=A_{M\times K}B_{K\times N}$。

| 计算 | 实例数 | M | N | K | 是否需要分块 |
| --- | ---: | ---: | ---: | ---: | --- |
| 每层 Q/K/V/输出投影 | 每层 4 个 | 4 | 64 | 64 | 指令尺寸可直接表示 |
| 每层注意力分数 | 每层 4 个 | 4 | 4 | 16 | 指令尺寸可直接表示 |
| 每层注意力乘 V | 每层 4 个 | 4 | 16 | 4 | 指令尺寸可直接表示 |
| FFN 扩展 | 1 个 | 4 | 1664 | 64 | N 分块 |
| FFN 压回 | 1 个 | 4 | 64 | 1664 | K 分块 |
| 词表投影 | 1 个 | 4 | 16 | 64 | 指令尺寸可直接表示 |

例如 FFN 扩展计算：

$$
Y_{4\times1664}
=
X_{4\times64}
W_{64\times1664}.
$$

编译器按不超过 64 的子矩阵处理 N 和 K。FFN 扩展层的 N 被分成 26 块；FFN 压回层的 K 被分成 26 块。K 分块的各块乘积先写入 INT32 部分和缓存，全部 K 块完成后再按 Q5 比例写回 INT8。底层矩阵存储仍使用硬件的 `MT=8、KT=16、NT=8` 排列，不能为了减少指令数而改变这些值。`compile_summary.json` 会给出实际指令数、提交组数、权重字节数、执行单元操作数以及每种 opcode 的数量。

## 4. 端到端检查内容

执行顺序为：

```text
build_model.py
  → model.keras + 固定输入 + Keras 参考输出
  → npu_model_compiler.py
  → C 配置 + 指令数组 + 权重数组
  → NPU C 驱动按 8 条一组提交
  → CModel 执行全部指令
  → 比较编码器探针和词表分数
```

C runner 对两个输出的全部元素逐个比较，不只抽查开头若干项。每个输出都会报告：

- 元素总数和完全相同的元素数；
- 允许误差内的元素数；
- 最大绝对误差、平均绝对误差和均方根误差；
- 输出最小值、最大值及 INT8 两端值数量；
- 实际值与参考值的非零元素数、不同数值个数和平方和；
- Keras 参考数组和 CModel 数组的 64-bit FNV-1a 摘要；
- 前 32 个 Keras INT8 值和前 32 个 CModel INT8 值。

编码器输出的最大绝对误差限制为 4 LSB，词表输出为 3 LSB；两个输出的平均绝对误差限制均为 1.5 LSB。测试还要求实际非零元素不少于参考值的 75%，不同数值个数不少于参考值的 50%，平方和处于参考值的 0.25～4 倍，并且不得出现 INT8 两端饱和值。这样不会把编码器直接旁路、词表输出全零或只输出少量固定值误报为通过。结果保存在 `build/large_transformer_e2e_result.json`，完整终端输出保存在 `build/large_transformer_e2e.log`。

当前固定模型的实测编译结果为 1003 条指令、126 个提交组和 230976 字节权重；CModel 执行 213881 个周期。编码器输出最大误差为 3 LSB、平均误差为 0.8632812 LSB；词表输出最大误差为 2 LSB、平均误差为 0.7656250 LSB。

## 5. 运行方法

完整执行：

```bash
cd /home/etc/FPGA/Transformer_NPU/cmodel/examples/large_transformer
make clean
make test
```

也可以分步执行：

```bash
make model
make compile
make report
make test
```

从 `cmodel/examples` 目录执行：

```bash
cd /home/etc/FPGA/Transformer_NPU/cmodel/examples
make large-test
```

使用的 Python 环境默认为：

```text
conda run -n tf_2_18 python
```

只检查 Python 文件和 Make 依赖展开，不生成模型：

```bash
make static-check
make -n test
```

## 6. 生成文件

| 文件 | 内容 |
| --- | --- |
| `build/model.keras` | 固定权重的 Keras 模型 |
| `build/generated/model_report.json` | 参数、张量形状、矩阵 M/N/K、估算 MAC 次数和 Keras 输出统计 |
| `build/generated/model.manifest.json` | 编译器生成的指令、权重和内存计划 |
| `build/generated/compile_summary.json` | 合并后的模型规模与编译统计 |
| `build/generated/model_model.c` | C 配置、指令数组、权重数组和输入输出信息 |
| `build/large_transformer_e2e.log` | CModel 执行明细 |
| `build/large_transformer_e2e_result.json` | 元素比较、误差、提交次数和周期数 |

## 7. 预计资源

模型生成阶段需要加载 TensorFlow 和 Keras，建议预留 2 GiB 以上可用内存。模型编译和 C 源文件编译建议再预留 1～2 GiB。CModel 需要执行约 92 万次 MAC 对应的任务，具体时间取决于主机单核性能，通常明显长于小型示例。Vivado 正在占用大量内存时，应先完成综合任务，再运行本测试，避免两个高负载程序争用内存。

## 8. RTL/Verilator 端到端测试

`make rtl-fixture` 会先执行 CModel，再导出按提交顺序排列的 1003 条指令、126 个提交组、230976 字节权重、256 字节输入以及 CModel 实际产生的两个输出。导出清单记录指令、权重、输入和两个输出的 FNV-1a 摘要；检查脚本还会确认四个系统内存区域按 8 字节对齐且互不重叠。RTL 用例使用 1 MiB L1 和 2 MiB 系统内存，逐字节检查 256 字节编码器探针与 64 字节词表分数，同时检查两个输出摘要、320 次 AXI 写传输以及全部指令的接收计数。大模型目标独立于默认 RTL 回归，以免日常测试承担较长运行时间。

从 RTL 目录运行：

```bash
cd /home/etc/FPGA/Transformer_NPU/rtl
make large-transformer-e2e
```

本次实际 RTL 运行完成 1003 条指令和 126 个提交组，共使用 21,181,577 个周期；AXI Master 完成 231,232 次读传输和 320 次写传输。编码器探针的 256 个元素与 CModel 全部相同，FNV-1a 为 `212a0c90fedc1667`；词表分数的 64 个元素与 CModel 全部相同，FNV-1a 为 `51497d8a773dcb50`。

测试终端会显示两个输出的首尾各 8 个 INT8 数值、FNV-1a 摘要、RTL 周期数、AXI 读写次数、指令数和提交组数。出现 `TB_LARGE_TRANSFORMER_E2E_PASS` 表示全部 320 个输出字节与 CModel 结果相同。

UVM 环境仍可复用同一组导出文件。若后续加入 UVM，应采用 1 MiB L1、2 MiB 系统内存、1024 条指令存储和 128 个提交组存储，并保留相同的全输出检查。

## 9. 32 KiB L1 端到端测试

`large-transformer-finite-l1-e2e` 使用相同的 230672 参数模型，把 RTL 的 L1 容量改为 32768 字节。编译器发现常驻存储方案超过容量后，会为计算任务分配可复用的 L1 地址，并自动插入系统内存到 L1 的首次载入与再次载入，以及 L1 到系统内存的中间结果写回。生成结果包含 950 条指令和 119 个提交组，其中 DMA 指令 840 条，首次载入 33 次，再次载入 215 次，中间结果写回 110 次。L1 实际分配终点为 17408，剩余 15360 字节。

该目标使用 `finite_l1_address_config.h` 设置 `MODEL_MODEL_SYSTEM_MEMORY_BASE=0x10000`。模型编译阶段只确定每个区域内的 24-bit 偏移；生成的 C 配置据此计算输入、权重、工作区、输出和 KV 区域的物理基址，并由 C 驱动写入 NPU 控制寄存器。导出的 RTL 测试数据直接读取这些 C 配置值，Python 检查脚本不会另行填写物理地址。

运行方法：

```bash
cd /home/etc/FPGA/Transformer_NPU/rtl
make large-transformer-finite-l1-e2e
```

测试依次执行 CModel、导出测试数据、检查指令与地址配置、构建 Verilator 模型并运行 RTL。RTL 会逐字节比较 256 字节编码器输出和 64 字节词表输出；同时检查 950 条指令均已接收，840 条 DMA 指令均已发给 DMA Engine，存在多拍读请求，系统内存访问没有超过 C 配置允许的地址范围，并监视各执行单元的全部 L1 请求。

本次运行结果如下：

| 项目 | 结果 |
| --- | ---: |
| CModel 周期 | 436501 |
| RTL 周期 | 4708280 |
| RTL AXI 读数据拍数 | 99275 |
| RTL AXI 写数据拍数 | 69616 |
| 多拍 DMA 读请求数 | 8016 |
| 执行期间最大 L1 字地址 | 17400 |
| 系统内存配置范围 | 65536～343040 |
| 实际系统内存访问范围 | 65536～342847 |
| 编码器输出 FNV-1a | `212a0c90fedc1667` |
| 词表输出 FNV-1a | `51497d8a773dcb50` |

最大 L1 字地址 17400 表示该次 64-bit 访问覆盖 17400～17407，仍位于编译器报告的分配终点 17408 以内，也明显低于 32768 字节。终端出现 `TB_LARGE_TRANSFORMER_FINITE_L1_E2E_PASS` 表示 CModel 和 RTL 输出检查、指令提交、DMA 执行次数、系统内存地址检查以及 L1 地址检查全部通过。
