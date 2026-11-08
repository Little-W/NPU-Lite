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
ADD/MUL/FMA 和输入转换复用乘加流水。底层连续供数的物理 II=1；
`FP16_ELEMENTS=1/2/4` 时，一个四元素 FP16 公共字分别需4/2/1拍。
当前 arithmetic fabric 的 FMA pair 使用两条物理流水、每条四个 FP16 元素，
峰值为2个 FP32 或8个 FP16 结果/拍；实际吞吐还受读口、依赖和反压限制。
独立标量 ADD/SUB 负责 math recipe 及 Online 分母依赖，避免与 PV 发射争用。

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


同步载荷存储保持一拍读延迟、read-first 和无内容复位语义。动态 A8、RMS-A8、
FP32 MAC/SUM、FP16 wide SUM、RoPE、INT8 LUT 的 RAM 型请求标签/输出 FIFO，
以及 Online PV 的 V/分子 bank，明确请求 BRAM 映射；已有两项寄存器队列不改变。
这避免浅 LUTRAM 与同 slice 输出 FF 的短保持路径，不新增算术级数，也不改变
score 顺序、RNE 或覆盖信用。实际器件映射和 hold 余量仍以布局布线报告为准，
不能把功能等价或 `ram_style` 属性当作时序通过证据。

整数后处理的 `streams/npu_complex_quant_stream.sv` 按整行加载、连续计算、按 beat
写回，最大256项。两条Q31算术流水分离至 `arithmetic/npu_complex_quant_pair_pipeline.sv`，
请求/响应及phase/element标签由对应package定义。QADD的两次输入缩放和输出缩放复用
同一组算术，QMUL/REQUANT单通过；阶段与行内索引寄存，避免全局计数减法进入预取路径。
输入、QADD中间值和输出bank使用标准1R1W BRAM；保持原Q31分步舍入、准入与错误排空。

`complex-quant-row-stream` 用test-only的块式冻结参考作109组数值/故障对照；参考模块
不进入综合源表。`complex-throughput` 同时检查完整Complex及计算窗口填充/排空，
不将窗口95%以上等同于整任务或SoC利用率。


`streams/npu_complex_scaled_quant_streams.sv` 将动态A8和通用FP32重量化接到同一组
L1/math/FMA客户端。`npu_complex_fp32_requant_stream.sv` 的QFR1模式复用倒数和FMA pair；
QFR2模式由两份 `npu_complex_exact_requant_pipeline` 对输入/scale的精确有理数比执行整数RNE，
不请求共享浮点算术。两种模式共用四个BRAM bank驻留行结果并按beat写回。
INT8、INT16、compact-A填充及QFR1参数合同保持不变；QFR1不匹配的形状或输入输出重叠可走
兼容路径。QFR2仅支持单行对齐的16..256项高速流，不支持的形状拒绝，不能悄悄改用近似倒数。
数学请求入口另用两项CUT_READY FIFO，保持标量单在途、同类EXP连续流的原准入规则。

`make -C rtl/engines complex-exact-requant` 以独立Fraction有理数向量对照CModel整数原语和RTL，
并检查逐拍连续输入、中途复位、实际L1背压及故障排空。模型算子数值转换测试使用
`make qwen25-exact-static-quant-test`，不需要加载模型权重。

`make -C rtl/engines complex-fp32-requant-stream` 对照原标量执行和新流式执行的实际完整
引擎，覆盖任意正有限scale、特殊值、clamp、compact填充、错误排空和同址回退；第二个
测试仅用identity lane模型验证两路不同延迟/反压下的握手，不作为浮点数值黄金参考。
`complex-throughput` 和 `complex-math-dispatch` 保留完整引擎以及连续EXP、标量ADD、
反压和复位回归。新通路不新增浮点乘法器；完整物理时序仍须独立验收。
