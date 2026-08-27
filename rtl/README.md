# RTL 目录说明

RTL 按照功能分目录，顶层构建使用下面列出的规范路径。这样可以在修改控制逻辑、存储器或计算引擎时快速定位相关文件。

## 目录结构

| 目录 | 内容 |
|---|---|
| `control/` | 指令前端、事件与任务调度、时钟复位和看门狗。这里的模块负责接收固定地址 FIFO 中的指令，并产生各计算引擎的任务请求。 |
| `memory/` | L1 Buffer 和 AXI Master 存储访问模块。DDR 通过 SoC AXI Fabric 访问，NPU 内部只保留 AXI Master 接口。 |
| `engines/complex/` | FP32 中间计算、激活函数和复杂数学运算单元。 |
| `engines/dma/` | 一维、二维和多维数据搬运、填充、转置及打包操作。 |
| `engines/matrix/` | 矩阵乘法、外积累加、局部部分和存储以及结果写回。`npu_matrix_engine.sv` 作为任务分派顶层，选择直接阵列或标量执行路径；`npu_matrix_multi_dtype_outer_engine.sv` 组织分块外积的数据供给和结果写回；`npu_matrix_scalar_engine.sv` 负责标量任务的状态推进、描述符检查、地址生成与请求握手；`npu_matrix_scalar_datapath.sv` 保存操作数和累加值，形成共享 PE 请求，完成局部部分和、整数结果处理和写回数据格式。 |
| `engines/context/` | 矩阵与向量任务的上下文、L1 请求仲裁、旁路缓存和数据通路控制。 |
| `engines/shared_mac/` | 矩阵与向量共用的乘加基础单元、精度组合、结果寄存器和求和树。 |
| `engines/vector/` | 向量顶层、控制器、数据通路、整数流水级、打包乘法和向量指令接口。`npu_vector_engine.sv` 实例化控制器与数据通路，并完成任务、L1 和共享 PE 端口连接；`npu_vector_controller.sv` 负责描述符检查、任务状态、访存发射与完成状态；`npu_vector_datapath.sv` 保存操作数和结果，处理逐元素流水级、共享 PE 请求/返回及写回数据；`npu_vector_exec_pipeline.sv` 负责逐元素算术的两级流水处理。 |
| `engines/tb/` | 仅供模块级仿真使用的测试平台。 |
| `top/` | AXI Slave 控制寄存器接口、同步 RAM 接口和单核顶层连接。 |
| `unused/` | 当前顶层源文件列表未引用的 RTL。放在这里的文件不会被默认 `lint`、仿真或综合目标编译。 |

`npu_rtl_pkg.sv` 和 `engines/npu_engine_pkg.sv` 是跨模块使用的公共类型与参数定义，仍放在各自的公共位置。

## 源文件入口

RTL 构建和综合文件列表直接引用各功能子目录中的源文件。`engines/` 根目录只保留公共包文件和 Makefile，不再放置计算引擎的兼容副本或符号链接。

## 常用检查

在仓库根目录执行：

```bash
make rtl-lint
```

或在 RTL 目录执行：

```bash
make -C rtl lint
make -C rtl test
```

`lint` 会先检查 RTL 中没有强制 RAM 属性，再对 `npu_single_core_top` 的完整源文件列表进行 Verilator 语法和连接检查。
