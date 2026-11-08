# Complex 复杂函数计算单元设计

## 1. 职责与设计出发点

Complex 处理 RMSNorm、Softmax/在线 PV、RoPE、SiLU/SwiGLU 所需算术、归约、类型转换、
动态激活量化及选择结果等操作。CPU 不应为每个元素执行浮点数学，模型常量及调度参数
应在编译期确定；逐 token 的统计量则由硬件计算并保存。

它既不是“一套标量数学库”，也不是“所有操作统一八路 SIMD”。当前结构由公共浮点
运算资源、算子专用连续流、行缓冲和控制器构成。引擎同时只处理一份活动任务，多个
stream 是内部候选执行方式，不代表多个独立任务同时占据各条流水。

## 2. 控制、算术、存储为何分层

| 层次 | 当前职责 | 设计收益 |
| --- | --- | --- |
| 引擎与描述检查 | 指令资格、类型、长度、分片标志、任务终态 | 错误在发起大批访问前尽早发现 |
| 算子 stream | 读、算、写的连续调度与局部统计 | 避免通用大状态机逐元素串行 |
| arithmetic fabric | 公共 FMA、数学序列及专用算术的选择 | 同类算术复用，反压和 tag 统一管理 |
| L1 fabric / 行读取器 | 在途请求、返回分派与写确认 | 访存延迟不直接扰动算术有效数据 |
| 行 RAM / resident slots | 两遍计算、反馈状态、转换结果保持 | 以小规模片内存储减少重复 L1 读取 |

数据、valid、tag、类型和控制一同经过寄存阶段。状态机仍负责任务阶段、统计完成和
错误排空；“流水化”指不同数据可同时处于不同算术阶段，不要求删除所有状态寄存器。

## 3. 公共 FMA 的复用范围

公共 pair 默认包含两条物理混合精度流水，每条支持一项 FP32 或四项 FP16。在充分供数、
类型匹配且返回可接受时，pair 的算术容量是两项 FP32 或八项 FP16/拍。

$$
\mathrm{ADD}(a,c)=a\times1+c,\qquad
\mathrm{MUL}(a,b)=a\times b+0,\qquad
\mathrm{FMA}(a,b,c)=ab+c.
$$

这些模式共用乘加硬件、规格化和舍入部分，不为每个指令复制一套完整浮点模块。
但“利用同一硬件”不允许改变指令规定的舍入次序：分别 MUL 再 ADD 与融合 FMA 在某些
输入下不同，编译器和参考实现必须明确采用哪一种规则。

每路返回使用两项寄存 FIFO，保存结果与 tag，并切断较长 ready 组合路径。代价是空满
交界可能产生额外等待；不能因算术核本身可每拍接收，就忽略外围队列及输出速率。

标量数学序列占用公共资源时，有对应的在途互斥；它不能在同一拍无条件与连续流争用
相同 lane。Exp 专用流水和整数路径也并非全部挤入 FMA pair。

## 4. 在线 PV 八路与公共 pair 的区别

SoC 的 `ONLINE_LANES=8` 为在线 numerator 更新提供八条物理 FP32 FMA，其中两条使用
公共 pair、六条由共享适配器补齐。四路配置可以选择两条物理流水分时处理，或补成四条。
因此逻辑 lane 数与物理流水数量必须同时报告。

八路请求按组接受和返回，保留每个分量的 tag；附加返回 FIFO 对齐不同路径的返回时刻。
这样减少一部分 lane 早到、另一部分未到导致的整体冻结，同时不改变每个 numerator 的
累加顺序。它增加的是在线算子吞吐，不会自动把动态 A8、SUM 或 RoPE 全部扩成八路。

head dimension 为 64 时，八路每轮处理八个分量，需遍历八组。该循环与统计更新、V 供数、
指数计算、反馈等待共同决定每个 score 的周期数，不能直接用八项/拍除以整个模型工作量。

## 5. 在线 Softmax 与 PV 为什么融合

若先把所有 score 的 Softmax 写回，再读取概率和 V 做乘法，需保留完整概率行并增加读写。
在线算法只保留当前最大值 $m$、指数和 $l$ 与 numerator 向量 $u$。新分片 $S$ 到来时：

$$
m'=\max(m,\max_{i\in S}s_i),\quad a=\exp(m-m'),
$$

$$
l'=a l+\sum_{i\in S}\exp(s_i-m'),\qquad
u'=a u+\sum_{i\in S}\exp(s_i-m')v_i,
\qquad y=u/l\quad\text{在最终分片执行}.
$$

这避免中间概率矩阵回写，并支持分片持续处理。状态必须对应正确的 head、token 和会话，
因果 mask、有效 KV 长度、尾项 mask 都必须在统计前生效。不能把填充 score 当零加入，也
不能对每个分片单独除以局部 $l$ 后再相加。

当前 PV 有专用 128-bit V 读取，拆为两个普通 L1 lane；普通 Complex 读写仍主要为 64 bit。
V 前取、小缓存和反馈旁路可减少等待，但 shared bank 冲突、numerator 反馈延迟和最终归一化
仍是实际限制。融合减少的是中间访存，不会消除跨分片的数学依赖。

## 6. RMSNorm 与动态 A8 的融合

一般 RMSNorm 为

$$
y_i=\gamma_i\frac{x_i}{\sqrt{\frac1n\sum_kx_k^2+\epsilon}}.
$$

若 $x_i=s_xq_i$、$\gamma_i=s_\gamma g_i$ 且这些尺度在该行内满足配置规则，则 $y_i$ 是
$q_i g_i$ 乘同一个正数 $c$。对称 per-token A8 量化时，这个公共因子可从整数码计算中约去：

$$
\frac{y_i}{\max_k|y_k|/127}
=\frac{127q_ig_i}{\max_k|q_kg_k|}.
$$

硬件可同时统计 $\sum q_i^2$ 与 $\max|q_ig_i|$，用定点乘法和整数 RNE 得到 A8 码；公共
inverse RMS 仍参与最终激活 scale，不能把它完全丢掉。此变换仅适用于规定的共享尺度、
gamma 格式和零点条件，不能推广到任意 affine 输入而不处理偏置。

长度为 13 bit，最多 8191 项 INT16；平方和采用 43 bit，因为

$$
8191\times32768^2<2^{43}.
$$

行缓存的 `CACHE_DEPTH` 单位是每项包含四个元素的 64-bit beat，不是单元素。默认 2048
项覆盖最多 8192 个元素，足以覆盖该长度字段；若缩小参数，接受条件必须同时满足
`length <= 4*CACHE_DEPTH`。未满足时按规定拒绝，不能把未缓存部分当作已有数据。

两遍组织先统计并缓存，再输出整数码和 Matrix 使用的动态 scale 记录。只有全部输出和
scale 记录写入可见后才报告完成，防止后续 GEMM 读到新码与旧 scale 的组合。

## 7. 独立动态 A8 并非每元素都做 FP32 除法

独立量化流同样先求 absmax，再执行

$$
s^A_t=\max\left(\frac{\alpha\max_i|x_i|}{127},2^{-24}\right),\qquad
q_i=\operatorname{clip}_{[-128,127]}\bigl(\operatorname{RNE}(x_i/s^A_t)\bigr).
$$

$\alpha$ 为静态校准参数，absmax 和 token scale 是运行时结果。整数输入可用整数 absmax
及移位路径；FP32 输入需要正确解释浮点指数和尾数。每 token 缓存一个 reciprocal，再对
元素批量乘，不需要每元素重复启动除法。

两遍统计仍有全行依赖。如果上一算子只输出了一半行，量化不能提前固定最终 scale。
要提升重叠，可让其他独立行继续计算、缓存本行数据，或使用统计/应用分片规则；不能为了
提前输出而把 per-token 改成 per-tile scale。

## 8. RoPE、Exp 与数学序列

RoPE 成对处理 $(x_{2i},x_{2i+1})$：

$$
y_{2i}=x_{2i}\cos\theta_i-x_{2i+1}\sin\theta_i,\qquad
y_{2i+1}=x_{2i}\sin\theta_i+x_{2i+1}\cos\theta_i.
$$

sin/cos 数据由编译器准备的表和位置选择提供，CPU 不在每 token 运行三角函数。专用
RoPE 流水保留规定的运算及舍入顺序，并处理位置、尾对和返回 tag。

Exp 有独立弹性流水，依次执行范围归约、多项式 Horner 阶段与二次幂重构。当前实现保留
规定的分步乘法、加法和 RNE；随意把多项式改成更少的融合 FMA 会改变参考数值。其验证
入口应使用相同系数、范围和特殊值规则。

Reciprocal、rsqrt 等使用受控数学序列及迭代，适合在统计后对少量标量执行。迭代反馈使
它们不等于无依赖元素流水。它们是否成为瓶颈，要按调用次数、反馈延迟和可重叠工作量
判断，而不是单看算术单元数。

## 9. SUM 与分片归约

整数 SUM 可用足够宽的树形或分段累加；浮点 SUM 改变加法树、交错顺序或累加精度都会
改变结果。FP32 SUM 的两级/交错反馈以及 FP16 narrow/wide SUM 是不同数值合同，不能
因为输入为 FP16 就假定内部一律 FP32，也不能把任意分片次序视为完全等价。

分片命令需要区分初始化、暂存统计和最终输出，状态中保存完整统计而非已截断局部结果。
任务失败后不得把半行状态作为下一次归约的初值。超长模型维度应由编译器按指令支持的
方式切片；扩大上下文上限不意味着一个长度字段必须覆盖整个 KV 历史。

## 10. 混合精度输出与类型转换

混合 FMA stream 保留十六个 resident slots，使计算结果可在转换和输出反压时继续等待。
输出仍是 64-bit word：四项 FP16 或两项 FP32 一拍；一份八项 FP16 结果至少两拍写出。
纯 F2I 不需要无意义地占用一次 FMA，I2F/F2I 则必须按明确类型和舍入规则执行。

raw binary16/binary32 常保存在 INT16/INT32 存储类型承载的位串中。把这些位串解释为有符号
整数再做数值转换，与直接解释 IEEE 浮点不同，描述标志和数据通路都必须一致。

默认优先 FP16 是降低面积和带宽成本的设计方向；它不表示当前高精度模型的所有统计与
中间结果都已改成 FP16。Norm 统计、概率和敏感 scale 仍需按验收选择精度。

### 10.1 静态 FP32→整数的精确模式

`FP32_REQUANTIZE` 参数记录增加 QFR2 magic `0x32524651`，保留原 QFR1 记录及操作码。
QFR2 将有限 binary32 输入和正 scale 解释为整数尾数、指数，以 17 级商位流水计算精确比例，
仅在末端做一次 ties-to-even 舍入、加 zero point 和范围裁剪。它不请求共享 FMA 或倒数器。
两份整数流水匹配当前 64-bit 输入的两项 FP32，共用现有结果 RAM 和整行成功后写回机制。

目前仅支持单行对齐的 INT8/INT16 高速流，长度为 16～256，短尾由编译器补零分片。
NaN/Inf 报告数值异常且不提交整行输出；原 QFR1 的近似规则继续保留。精确比例、位宽推导、
地址限制及软件使用方法见[RTL 适配设计第 10 节](../高精度量化策略RTL适配设计.md#10-精确静态输出量化qfr2-整数流水)。
每拍可接受数据是算术流水的吞吐能力，整条指令仍包含参数读取、排空及写回阶段。

## 11. Matrix 重量化与 Complex 的分工

GEMM 的常规 group scale 合并在 Matrix 内执行，避免每个 group 再调用 Complex FP32_MAC。
Complex 负责动态 A8 统计/应用、非线性、浮点 bias 及明确需要的高精度操作。这样既保留
一次最终舍入，也避免用串行复杂函数处理每个整数部分和。

CPU 的快速量化参考应复现这些操作次序与尺度；CModel 还需执行真实指令和存储行为。
不能让 CPU 使用一种更准确但硬件没有的逐元素浮点计算，再用另一份 CModel 程序报告
性能。算法数值可接受、指令可执行和整机性能通过是三项独立检查。

## 12. 结果选择能力与当前缺口

整数 argmax 支持分 tile 的 INT8/INT16 分数、部分/最终状态、32-bit 全局索引及规定的首个
相等值选择。有效 tile 数据为规定的 16/32 byte，不能把填充参与比较。

当前正式 Top-K sampling 的硬件、编译器和 CPU 消费过程尚未完整接入；已有 SoC chat 的
argmax 数值与吞吐诊断不能被描述为官方采样下的语言质量验收。argmax 能输出文字不代表
三轮记忆和事实正确性已通过。

## 13. 吞吐短板及测量

| 限制 | 原因 | 有效改进方向 |
| --- | --- | --- |
| 全行统计后才能确定尺度 | RMS/absmax/Softmax 的数学依赖 | 行缓存、独立行交错、统计与应用分片 |
| 多操作数读只有普通 64-bit 通路 | FMA 三输入和 gamma/scale 争用 | 数据复用、融合、读请求并行、bank 分离 |
| FP16 算术比输出宽 | 八项结果需要多拍保存 | 缩小实际物理数或增宽结果口，按算子需求决定 |
| numerator/迭代反馈 | 同一状态的下一次更新依赖上一次 | 多独立 head/组交错、反馈旁路，保持顺序 |
| 一个活动任务 | 前后任务不能仅凭不同 stream 并行 | 先融合或缩短任务，再评估多上下文成本 |
| 小算子控制占比高 | 描述、调度、写确认大于算术 | 静态内联、参数驻留、批量流式命令 |

分别记录输入接受、算术发射、有效 lane、等待反馈、等待 L1、等待输出和整任务周期。
95% 应限定为充分供数的指定算子计算窗口目标，不能以八路峰值代替所有 Complex 的实测。

## 14. 实现与功能核验入口

- [引擎](../../rtl/engines/complex/npu_complex_engine.sv)、[算术互连](../../rtl/engines/complex/arithmetic/npu_complex_arithmetic_fabric.sv)、[公共 pair](../../rtl/engines/complex/arithmetic/npu_complex_fma_pair_pipeline.sv)。
- [在线 PV](../../rtl/engines/complex/streams/npu_complex_online_softmax_pv.sv)、[共享适配器](../../rtl/engines/complex/arithmetic/npu_complex_fma_pair_share.sv)。
- [RMS-A8](../../rtl/engines/complex/streams/npu_complex_rms_a8_stream.sv)、[动态 A8](../../rtl/engines/complex/streams/npu_complex_dynamic_a8_stream.sv)、[混合流](../../rtl/engines/complex/streams/npu_complex_mixed_fma_stream.sv)。
- [Exp 流水测试](../../rtl/engines/tb/tb_npu_complex_exp_pipeline.sv)、[RoPE 流水测试](../../rtl/engines/tb/tb_npu_complex_rope_pipeline.sv)、[共享 FMA 测试](../../rtl/engines/tb/tb_npu_complex_fma_pair_share.sv)。

核验应包含随机反压、分片前后等价性、尾项、相同最大值、全零、极值、清除与在途返回，
并与相同舍入及截断位置的参考运算比较。只验证实数公式不够，必须同时验证位型和时间顺序。
