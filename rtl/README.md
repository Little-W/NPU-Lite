# RTL 目录说明

RTL 按照功能分目录，顶层构建使用下面列出的规范路径。这样可以在修改控制逻辑、存储器或计算引擎时快速定位相关文件。

## 目录结构

| 目录 | 内容 |
|---|---|
| `control/` | 指令前端、事件与任务调度、时钟复位和看门狗。这里的模块负责接收固定地址 FIFO 中的指令，并产生各计算引擎的任务请求。 |
| `memory/` | L1 Buffer 和 AXI Master 存储访问模块。DDR 通过 SoC AXI Fabric 访问，NPU 内部只保留 AXI Master 接口。 |
| `engines/complex/` | FP32 中间计算、激活函数和复杂数学运算单元。 |
| `engines/dma/` | 一维、二维和多维数据搬运、填充、转置及打包操作。 |
| `engines/matrix/` | 统一的矩阵和乘法类向量计算域。`npu_matrix_direct_array_engine.sv` 负责 16×16 逻辑分块外积和 A/B panel 双缓冲；`npu_reconfigurable_matrix_vector_array.sv` 用 4 个物理 PE 实现 16-lane 逻辑阵列和 4×4、2×8、1×16 拓扑；四个 PE 每拍提供 64 个 W4A4 或 32 个 W4A8 MAC。`npu_matrix_scalar_engine.sv` 只保留非规则矩阵任务的控制和地址推进，并复用同一阵列。 |
| `engines/context/` | Matrix/Vector 任务路由、双 L1 端口连接、同 bank 退化处理和旁路缓存。`npu_matrix_vector_engine.sv` 把 Vector MUL/FMA/DOT 发往 Matrix 内部共享阵列，轻量逐元素运算仍由 Vector 数据通路执行。 |
| `engines/vector/` | 向量任务控制、地址生成、打包/解包和轻量逐元素流水。生产 RTL 不再包含独立向量乘法器；乘法类指令通过共享阵列执行。 |
| `engines/tb/` | 仅供模块级仿真使用的测试平台和行为参考模型。测试模型不进入生产文件列表。 |
| `top/` | AXI Slave 控制寄存器接口、同步 RAM 接口和单核顶层连接。 |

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
