# Complex 引擎目录

`npu_complex_engine.sv` 为任务与 L1 顶层接口，`npu_complex_engine_partition_pkg.sv` 定义分区接口。

| 目录 | 职责 |
| --- | --- |
| `control/` | 任务接收与路由、分阶段控制、控制寄存器及 legacy 组合路径 |
| `descriptor/` | 描述符和量化参数解码、合法性与边界校验 |
| `arithmetic/` | 共享 FMA、加/乘/类型转换、数学微操作和算术 fabric |
| `streams/` | RMS/A8、RoPE、Softmax/PV、量化及浮点流算子 |
| `memory/` | L1 请求/响应路由、请求 FIFO、仲裁和访存请求编码 |

流水算术组件与控制器分离；模块划分不增加寄存器级或修改原握手周期。
数学操作码采用显式 package 导入，避免不同状态机的同名枚举混入一个作用域。
