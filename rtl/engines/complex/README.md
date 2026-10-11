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


FP32 ADD 复用 shared mixed FMA 或兼容控制器。独立 FP32 ADD stream 的任务选择标志
从未置位，已连同专用测试和源清单引用移除；公共 ADD 指令及 engine 数值回归保留。
内部路由的原载荷布局暂时保持，未使用客户端口固定为空闲值，不再实例化重复流水。
