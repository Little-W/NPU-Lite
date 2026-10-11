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


共享 FMA 的两个端口是逻辑客户端。`arithmetic/npu_mixed_fma_word_pipeline.sv`
保留 64-bit 公共字，把 FP16 字拆成四个 16-bit 操作，再按 phase/tag 拼回；FP32
只处理低 32 bit。底层按实际 FP16 lane 数裁剪对齐、规格化、转换和舍入链，内部
原始操作数寄存器最小为 32 bit；单 lane 的 FP16/FP32 共用完整尾数乘积，
多 lane 保留分块乘法，未增加乘积流水级。
ADD/MUL/FMA 和输入转换共享同一算术流水。连续供数的物理 II=1；FP16 逻辑字
II=4，不能将逻辑字接口误解为每拍产生四个 FP16 结果。

mixed stream 默认六个驻留块覆盖算术延迟，操作数存于同步 BRAM；读应答 tag FIFO
隔离回压组合链，读写客户端独立排空。任务准入时寄存功能译码；QACT cache key
逐词比较后寄存，在原有参数装载/行初始化间隔之后消费，不增加执行流水级。浅层 QACT 输出 FIFO 使用规范寄存器存储以消除 LUTRAM 短路径。

`complex-shared-fma-stream` 同时运行 FMA/ADD、正常/回压及尾块/故障恢复用例。
利用率来自真实核心发射，另以未填充有效元素数除以完整任务周期检查长 FP16 流
≥95%。四行、每行 255–511 元素的测试最低为 96.4%，每行 256 元素 FMA 为
1,024 次有效运算 /1,057 周期。这里按当前 FP16 模式的有效算术 lane 计数，不表示
FP32 拼接所需的每块底层乘法器都被 FP16 使用。任意长期存储停顿及短任务不保证
95%；FP32 FMA 还受单 64-bit 读口限制，定点模式统计中的转换微操作也不能算成
有效 FMA。定点输入/输出的 4×256 元素 FMA 为 4,170 周期，慢于此前两路配置。

`mixed-fma-word-pipeline` 检查数值、模式交错、特殊值、转换、握手稳定和 clear；
`complex` /`complex-throughput` 通过测试专用 bind monitor 校验任务功能及缓存
匹配快照。该 monitor 不进入硬件综合源清单。
