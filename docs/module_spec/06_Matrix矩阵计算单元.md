# Matrix 矩阵计算单元设计

## 1. 职责与结构

Matrix 执行整数矩阵乘法、部分和保留、静态输出重量化以及分组权重缩放。矩阵乘法使用一组
物理 PE；Direct、兼容逐元素控制和 Vector 乘法是不同的供数及控制方式，并非三套乘法阵列。
组重量化控制器调用同一 Direct 数据通路，不能将其面积和吞吐当成独立 GEMM 引擎。

主要层次如下：

| 层次 | 实现 | 职责 |
| --- | --- | --- |
| 执行入口 | `npu_matrix_engine` | 任务分类、模式互斥、完成与错误汇总 |
| Direct | `npu_matrix_direct_array_engine` | 几何检查、A/B 装载、PE 发射、结果收集 |
| 128 PE 并行执行 | `npu_matrix_parallel_execution` | 私有组计算与公开 tile 计算共用阵列 |
| 物理 PE bank | `npu_matrix_parallel_pe_bank` | 八 plane×十六列，累加上下文及结果排队 |
| 组重量化 | `npu_matrix_group_requant_controller` | PREP、ACCUM、REDUCE、FINAL 与参数预取 |
| 输出 | Direct requant / group requant datapath | 按各自数值规则打包、舍入、饱和和写回 |

SoC 配置为 128 PE；通用顶层默认十六 PE。以下先说明 SoC 的并行结构，再说明仍保留的
兼容控制。两者使用同一任务接口和 byte 地址体系，但不能直接互套内部周期公式。

## 2. 接口及任务可见性

任务输入携带 opcode、12-bit command ID 和展开后的描述信息。Direct 从普通 L1 接口访问
参数和结果，从原生宽读接口取得操作数；SoC 宽返回为 4096 bit，具有 64-bit word mask。
Vector 的乘法请求也进入共享 PE 仲裁，但只在 Matrix 允许的空闲阶段接受。

ready/valid 握手表示请求被接收，不代表结果写回。PE 内算术、seed 操作、结果 FIFO 与 L1
写确认全部结束之后，父任务才允许报告完成。切换模式前必须确认这些阶段排空，否则旧结果
可能被解释为新任务的结果。任务的终态还要经过 scheduler 回收，详见
[调度设计](03_任务调度与事件控制.md)。

## 3. 最小乘法单元与多位宽复用

当前最小叶乘法器为 4×8 bit，每个 PE 包含八个叶乘法器。INT4 权重以两项一字节保存，
行尾奇数项使用填充；这不要求半字节地址。当前实现不接受 W4A4 矩阵乘法。

| 模式 | 每 PE 每拍有效 MAC | 128 PE 合计 | 200 MHz，MAC 计两次运算 |
| --- | ---: | ---: | ---: |
| W4A8 | 8 | 1024 | 409.6 GOPS |
| W8A8 / W6A8 | 4 | 512 | 204.8 GOPS |
| W16A16 | 1 | 128 | 51.2 GOPS |

宽乘法按位段的权重移位求和，例如带符号 8-bit 权重可写成

$$
w=w_{\mathrm{lo}}+2^4 w_{\mathrm{hi}},\qquad
wx=w_{\mathrm{lo}}x+2^4w_{\mathrm{hi}}x,
$$

其中低段按无符号解释，高段保留符号。INT16 模式继续分解操作数，不能把所有小段都当
有符号整数相加。共享加法与累加通路随精度选择分段进位和符号扩展，而不是并排保留三套
完整宽乘法器。

这样设计的收益是叶乘法器复用和输入端口总位宽稳定；代价是位段选择、符号控制、部分积
合并与结果解释。面积优化应检查这些选择器和广播扇出，不能仅比较乘法表达式的数量。
不同位宽也不能套用相同的“每 PE 一项 MAC”统计。

## 4. 八 plane 既用于多行，也用于 split-K

并行 step 包含八组 64-bit A、八×十六组 32-bit B、plane/column mask 和 tag。它表达的是
一次物理计算，逻辑 M/N/K 的分块由取数控制产生。

- 多行外积时，不同 plane 处理不同 M 行，可以广播同一 B，从而复用权重。
- M=1 的分组计算时，不同 plane 处理不同 K 段，再合并部分和；不是只启用第一行 PE。
- N 尾列与 K 尾段使用 mask，填充项不应计作有效模型 MAC。

因此 M=1 不必天然退化成 1/8 算力，但必须选中支持 split-K 的供数方式。兼容逐元素命令
仍可能只使用 plane 0，且不同数据类型的每拍乘积数不同。物理并行结构存在，并不表示所有
公开指令、形状和描述组合都已经充分使用它。

## 5. A/B 小缓冲为什么必需

以私有 W4A8 K128、N16 group 为例，A 为 128 byte，B 为 1024 byte，计算量为

$$
128\times16=2048\ \mathrm{MAC}.
$$

1024 MAC/拍的阵列理想只计算两拍。4096-bit L1 返回装载 A 需要一份部分 mask 请求，B
需要两份满宽请求。没有跨 group 复用或装载/计算重叠时，供数至少三拍，不能仅靠增加 PE
维持每拍满算。这里的三次读取还不包含参数、部分和及输出访问。

`npu_matrix_parallel_group_feeder` 把操作数保存在同步 RAM，使用小型输出 FIFO 和信用计数
覆盖 RAM 返回延迟。已发出但未返回的 RAM 读同样占用信用。只有真实出队才释放空间，
反压期间数据与 tag 保持，这使 PE 接受计算后不需要逐项跟随 L1 的握手。

小缓冲可以吸收延迟变化，但不能创造持续带宽。当 A/B 同 bank 或原生满 mask 占用全部
读 bank 时，后续组仍可能缺数；解决方法是复用、预取及分块，而不是假设双缓冲能消除任意
访存瓶颈。地址布局和驻留策略由编译器指令安排，不按模型设置固定 A-cache 大小。

## 6. 公开 tile 与私有组路径的差异

128 PE 执行入口先检查形状、对齐、地址范围、result-only 条件及描述的一致性，再选择私有
组供数或公开 tile。未满足条件的任务应使用兼容方式或报告规定错误，不能静默改写运算。

公开 `npu_matrix_parallel_tile_engine` 当前仍有从原生返回的低 256 bit 取数的实现。它没有
自动获得私有组路径的完整 4096-bit 供数能力。严格描述比较与 command ID 处理也可能使
部分组合回到兼容方式。因此性能分析必须记录实际选中方式，不能只看顶层 PE 参数。

这项保守选择简化了旧布局兼容和功能核验，代价是通用形状可能供数不足。后续扩宽公开
供数前，需要同步更新编译器布局、尾项 mask、RAM 信用和功能用例，不能只修改端口位宽。

## 7. 累加上下文与结果回收

并行 PE bank 保留四个并行上下文；兼容操作使用的 plane 0 还支持其兼容上下文组织。
上下文使前一块的结果收集与下一块算术分离，避免每次都先写 DDR 再继续。seed 在独立
寄存阶段加入，结果进入四项 FIFO；算术在途、seed 在途或结果未回收都属于 pending。

通用 PE 的公开部分和为 48 bit；私有组输出使用十六列 INT32 部分和。特定 W4A8 精简
配置可进一步缩小内部状态，但这不改变 SoC 当前通用配置，也不意味着所有累加都只有
16 bit。是否安全必须根据 K、输入极值、seed 与合并次数证明。

窄结果只存有效数据：M=1 的十六列 INT32 为 64 byte；兼容 C tile 的地址布局可能仍为
1024 byte。INT8/INT16 量化结果仅占其规定 tile 的有效部分，不能把布局跨度当作有效写
带宽，也不能让后续 DMA 把未写入的填充当作新结果。

## 8. 两类重量化为什么分开

Direct 静态 requant 适合已经形成完整整数累加结果的输出，当前默认并行处理两列。
组重量化则处理 W4 group 具有不同 scale/zero point 的情况，必须先跨 group 合并，再决定
整行输出尺度。两者可以复用基础乘法、移位及舍入组件，但其状态和完成条件不同。

对 group $g$、输出列 $j$，若存储的权重码为 $q^W$、zero point 为 $z^W_{g,j}$，则

$$
\widehat P_{g,j}=\sum_{i\in g}q^A_iq^W_{i,j}
-z^W_{g,j}\sum_{i\in g}q^A_i.
$$

若 PE 已经计算中心化权重，第一项的定义必须相应调整，不能重复减 zero point。描述和
数据格式共同规定这一点。

## 9. 组缩放：宽整数合并，最后一次舍入

静态 W scale 编成 multiplier 与 shift：

$$
T_j=\sum_g\widehat P_{g,j}M_{g,j}2^{-N_{g,j}}.
$$

当前组累加用 64-bit 有符号状态及公共指数表示。新组进入时，在允许的移位范围内对齐
旧状态与新乘积，检查中间高位和累加溢出。乘积检查可达到 95 bit，不能据此宣称存在一个
95-bit 或 128-bit 通用乘法器。现有 profile 要满足对齐差值和累加范围约束。

scale 乘法器利用已验证的 multiplier 格式：Q31 的最高有效位固定、低七位为零，可写成
$M=M_{24}2^7$。64-bit 输入拆成两段，与 24-bit multiplier 相乘再拼接符号及进位，得到
与规定整数乘积一致的结果。非法 multiplier 不能直接截低七位，必须拒绝或重新生成 profile。

REDUCE 对整行所有 tile 的宽部分和求 absmax，决定动态二次幂 INT16 输出尺度；FINAL
应用一次 token scale，执行最终 RNE 与饱和。所有 group 先合并、最后一次舍入，避免 down
projection 多个 group 分别舍入后再相加的误差。

这里没有内置通用 bias 字段。当前编译器的 bias 后处理使用 Complex `FP32_MAC` 等规定
操作，必须计入模型时间和额外读写，不能把它从性能预算中省略。

## 10. 参数双缓冲与算术流水

组 profile buffer 为两 bank，每 bank 十六列，每列保存 31-bit multiplier、8-bit shift 和
8-bit signed zero point。双 bank 共 1504 bit 数据，远小于复制操作数或 L1。

ACC_PREP 锁存写 bank，下一组参数可与当前组算术重叠；不能随组合 group index 改变写
bank，否则延迟返回的参数可能覆盖正在使用的数据。当前组参数保持只读，完成切换才可重用。

ACCUM 为四列并行流水，按列号分配到四 lane；每 lane 覆盖捕获、准备、乘法、对齐和
累加提交。每拍发射不等于每拍完成同一个 group：末项必须经过全部阶段。操作数缓冲可在
全部输入被实际捕获后提早释放，而不是在首项发射时释放，也不必一直等到父任务完成。

REDUCE/FINAL 当前使用一路 scale 处理，其中 lane 0 与其共享运算资源。四路 ACCUM
不能被描述成四路最终输出。该取舍减少昂贵乘法器，却可能在较短 K、大量 N tile 时成为
后处理短板。

## 11. 利用率应怎样测量

设有效 PE 数为 $P$，计算拍内活跃数为 $p_t$：

$$
U_{\mathrm{space}}=\frac{\sum_t p_t}{P C_{\mathrm{execute}}},\qquad
U_{\mathrm{window}}=\frac{\sum_t p_t}{P C_{\mathrm{window}}},\qquad
U_{\mathrm{task}}=\frac{\sum_t p_t}{P C_{\mathrm{task}}}.
$$

计算窗口从第一份可见并行 packet 至最后一份物理 step，包括其间 FIFO 缺数和反压；任务
时间另含描述、准备、组缩放与写回。当前计数版本必须随结果保存，不能以不同窗口计算
的百分比作直接对比。有效 MAC 还要扣除 mask，并按精度换算。

| 现象 | 先检查什么 | 合理的改进 |
| --- | --- | --- |
| 空间利用率低 | plane/column mask、实际分支、尾块 | split-K、多行块、编译器 tile 选择 |
| 空间高但窗口低 | 操作数 FIFO 空、L1 mask 冲突、结果反压 | 双缓冲、B 复用、提前回收、供数扩宽 |
| 窗口高但任务慢 | profile、REDUCE/FINAL、bias、调度间隔 | 参数驻留、批量组处理、后处理并行 |
| Matrix 很忙而 token 慢 | 重复读权重、Complex 依赖、UART/CPU | 跨模块计数与完整模型分析 |

## 12. 尚存限制与验证入口

主要结构限制是公开 tile 的窄供数、group 的控制间隔、一路 REDUCE/FINAL 和整行统计等待。
128 PE 并不消除 M=1 DDR 算术强度不足；继续加 PE 前，应先证明计算而非供数是主因。
功能仿真也不能证明 200 MHz 已通过布局布线时序。

实现入口：

- [Matrix 引擎](../../rtl/engines/matrix/npu_matrix_engine.sv)、[Direct](../../rtl/engines/matrix/direct/npu_matrix_direct_array_engine.sv)、[并行执行](../../rtl/engines/matrix/direct/npu_matrix_parallel_execution.sv)。
- [PE bank](../../rtl/engines/matrix/array/npu_matrix_parallel_pe_bank.sv)、[PE](../../rtl/engines/matrix/array/npu_matrix_outer_pe.sv)、[供数缓冲](../../rtl/engines/matrix/memory/npu_matrix_parallel_group_feeder.sv)。
- [组控制](../../rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_controller.sv)、[scale 乘法](../../rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv)、[参数缓冲](../../rtl/engines/matrix/group_requant/memory/npu_matrix_group_profile_buffer.sv)。

重点功能用例为 [group 流水](../../rtl/engines/tb/tb_npu_matrix_group_requant_group_pipeline.sv)、
[组累加流水](../../rtl/engines/tb/tb_npu_group_requant_accum_pipeline.sv) 和
[供数缓冲](../../rtl/engines/tb/tb_npu_matrix_parallel_group_feeder.sv)。应覆盖尾项、反压、非零
ID、模式切换、scale 极值及错误排空；已有用例存在不等于所有整机验收已经完成。
