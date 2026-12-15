# 面向 Transformer、LSTM、GRU 和 RNN 加速的 NPU 设计目标

> [!warning] 当前实现基线
> 本文保留跨模型算子需求和软件拆分目标。早期章节中的阵列规模、独立 Vector 乘法器、L1 bank 数和指令限制曾随 RTL 演进而变化；凡涉及当前可执行 opcode、物理并行度、端口和默认参数，均以 [NPU 指令与硬件架构设计 Spec](NPU%20指令与硬件架构设计%20Spec.md) 及当前综合参数为准。本文不作为独立的 RTL 接口规范。

> [!ABSTRACT] 文档目的
> 本文说明推理型 NPU 对 Transformer、LSTM、GRU 和普通 RNN 的可执行基础任务、存储组织、调度、精度与软件接口边界。设计以 Matrix/Vector Engine、Complex Math Engine、DMA、片上 SRAM（下文记为 L1BUF）和任务调度单元为基础，不为每种模型复制一套计算阵列。Statistics 表示按行求和、求最大值或求平方和。

> [!SUMMARY] 设计结论
>
> | 项目 | 结论 |
> |---|---|
> | 计算核心 | Matrix/Vector Engine 提供十六条逻辑 lane，由四个物理 PE 分 phase 执行；Direct W4A8 峰值为 32 MAC/周期。Scalar Matrix 和 Vector MUL/FMA 复用同一组 PE，Vector 轻量 ALU 独立 |
> | 非矩阵计算 | Integer Vector 执行加、减、最大/最小、比较、选择、裁剪、ReLU 与乘法；Complex Math Engine 在内部 FP32 通路上执行 Softmax、Norm、激活和统计 |
> | 数据移动 | DMA 支持连续 Copy、受限的 Copy ND、格式转换、Fill、二维 Transpose、Pack/Split；L1BUF 为 1 MiB，通用顶层默认四个 bank，SoC 继承该配置 |
> | 调度 | Command Fetch Engine 将两个 64-bit 命令拼为一条 128-bit 命令；Task Scheduler 维护 8 个任务槽，在依赖与执行资源均满足的任务中选择提交序号最小的一项发射 |
> | 接口边界 | 指令操作码为 6 bit；`COMPLEX_ROPE`、`DIRECT_GEMM`、整数定点 `MUL_RESCALE` 和 `REQUANTIZE` 分别为 opcode 29、35、36、37。倒数、通用 Gather、专用 Attention 和循环宏任务没有可用硬件操作码，软件必须分解为已支持任务或由 CPU 处理 |
> | 软件职责 | tokenizer、采样、复杂搜索、页表管理和任务专用后处理由 CPU 或 Runtime 执行 |

> [!important] 文档范围与设计约束
> 本文以目标模型公式说明软件如何拆分基础任务；这些公式不表示存在相应的模型专用状态机。操作码、CMD 位域、形状限制和错误返回由《NPU 指令与硬件架构设计 Spec》定义。软件只能依赖本文明确列出的 DMA、Matrix、Integer Vector、Complex 与 Control 接口，不得假设存在模型宏命令、任意 rank/stride DMA、Vector 浮点格式或软件可读性能计数器。

## 1. 需求范围与设计约束

### 1.1 目标模型

| 模型 | 典型应用 | 主要计算特征 | NPU 重点 |
| --- | --- | --- | --- |
| Transformer Encoder | 文本理解、视觉 Transformer、语音编码 | token 维可并行；线性层与 FFN 的矩阵乘占比高 | 连续发射大 GEMM、归一化、Softmax、张量重排 |
| Transformer Decoder | 大语言模型生成、代码生成、对话 | 逐 token 生成；KV Cache 读写频繁 | Batch Size 为 1 的小 GEMM、KV Cache 预取和短命令启动 |
| LSTM / BiLSTM | 语音、时序预测、轻量 NLP | 时间步间有状态依赖；四门计算规则固定 | 门控 GEMM、逐元素激活、状态驻留 |
| GRU / BiGRU | 语音、传感器时序、轻量序列模型 | 三个门；只有一个隐藏状态 | 三门矩阵乘、Sigmoid/Tanh、状态更新 |
| RNN / BiRNN | 极轻量时序模型、教学或旧模型兼容 | 一次递推矩阵乘加一个激活 | 小矩阵 GEMM、激活函数、隐藏状态驻留 |

本文聚焦推理。反向传播、优化器更新、梯度通信和随机失活不属于 NPU 接口范围。

### 1.2 设计目标

| 目标 | 设计要求 | 验收约束 |
|---|---|---|
| 算子完备 | 四类目标模型都能分解为 GEMM/BMM、Integer Vector、Complex 与 DMA 基础任务 | 第 11.2 节的基准工作量必须能够形成合法命令序列；不支持的步骤由 CPU 或 Runtime 承担 |
| 小任务效率 | Batch Size 为 1、Decoder 单 token 和小隐藏宽度循环层不因命令启动而长期空转 | 必须分别报告任务发射周期、Matrix 空闲周期和单时间步时延 |
| 片上复用 | QKV tile、Norm/Softmax 统计量、$h_t$、$c_t$ 在消费完成前不默认回写 DDR | 软件必须按最后使用时刻管理 L1BUF 区域，并报告 DDR 字节数与状态回写次数 |
| 形状适配 | 软件按公开指令的 shape、连续访问、二维转置和分段搬运限制拆分任务 | 不满足 Direct 对齐、连续 DMA 或操作尺寸限制时，必须改用 Scalar 路径、多条 DMA 命令或 CPU 处理 |
| 数值明确 | 输入、累加、输出格式以及固定的特殊函数计算方式均有明确定义 | 输出必须满足第 8 章的舍入、饱和、函数误差和长序列状态一致性约束 |
| 可观测 | 地址错误、非法 opcode、不支持的数据格式和 WDT 超时可被软件识别 | 相应条件必须形成规定的任务终态、中断状态或故障寄存器记录 |

吞吐、时延、利用率和误差的具体记录方式见第 11 章。这里先定义“必须能做什么”，避免只用峰值 TOPS 描述设计目标。

### 1.3 软硬件分工

| 决策对象  | 软件动作                             | 硬件动作                 |
| ----- | -------------------------------- | -------------------- |
| 模型结构  | 图解析、算子拆分、门顺序、Head 组织             | 译码并执行通用任务            |
| 分块与融合 | 根据 shape、指令限制和 L1BUF 容量选择 tile 与任务组合 | 执行 CMD 指定的 tile 和独立后处理任务 |
| 地址与缓存 | 分配全局内存、状态区和 KV 块表                | 按公开地址引用和受限 DMA 方式搬运与回写 |
| 时间依赖  | 生成事件、循环次数和有效长度                   | 等待事件、更新状态槽、报告完成或错误   |
| 数值模式  | 选择输入、累加和输出格式，生成固定近似模式允许的操作 | 按 CMD 执行舍入、饱和和特殊函数     |

第 7 章给出逐项职责表，第 9 章给出相应指令和描述符。

### 1.4 不纳入专用硬件的功能

以下工作分支多、调用频率低，或需要复杂策略选择，宜由 CPU、固件或 Runtime 处理：

- tokenizer、文本编码和文本解码；
- Beam Search、Top-k、Top-p 与随机采样；
- 字符串处理、模型文件解析和复杂控制流；
- KV Cache 的高层块表管理；
- 投影 LSTM 与 peephole LSTM 的专用状态机；这两类变体由基础 Matrix/Integer Vector/Complex 任务分解；
- 少量出现的任务专用后处理。

NPU 可提供比较、选择和 DMA 基础操作供软件调用，但不为这些工作配置专用大模块。

### 1.5 公式读法、函数和符号速查

本文公式中的“字母”多数不是一个固定数字，而是一个标量、向量、矩阵或多维张量。先分清对象类型，公式会容易很多。

| 记号                               | 读法和含义           | 初学者应注意的点                                   |
| -------------------------------- | --------------- | ------------------------------------------ |
| $x$                              | 一个输入数、输入向量或输入张量 | 下标不同通常表示不同位置或时间步                           |
| $x_t$                            | 第 $t$ 个时间步的输入向量 | $t-1$ 就是前一个时间步                             |
| $h_t$                            | 第 $t$ 个时间步的隐藏状态 | RNN、GRU、LSTM 都会产生它                         |
| $c_t$                            | LSTM 的记忆状态      | 只有 LSTM 使用；GRU 与普通 RNN 没有它                 |
| $W$                              | 可学习权重矩阵         | 矩阵乘把输入的多个数按权重组合成新特征                        |
| $b$                              | 可学习偏置向量         | 在矩阵乘结果上逐元素相加                               |
| $A,B,C$                          | 矩阵乘中的左输入、右输入、输出 | $C=AB$ 时，左矩阵的列数必须等于右矩阵的行数                  |
| $Q,K,V$                          | Query、Key、Value | 注意力中：Q 提问，K 给出可匹配特征，V 提供被加权汇聚的内容           |
| $W_Q,W_K,W_V$                    | 生成 Q、K、V 的三组权重  | 它们都是可学习参数，不是固定规则                           |
| $\mathsf T$ 上标，如 $K^{\mathsf T}$ | 转置              | 行和列互换；不要与“时间长度 $T$”混淆，后者没有上标               |
| $[a,b]$                          | 向量或矩阵的拼接        | 本文在循环层中表示沿特征维把两个向量接在一起                     |
| $\sum$                           | 求和              | 例如 $\sum_{k=0}^{K-1}$ 表示从 $k=0$ 一直加到 $K-1$ |
| $\odot$                          | 逐元素乘            | 两个向量相同位置的数分别相乘，不是矩阵乘                       |
| $\times$                         | 维度乘积或普通乘法       | 在形状 $B\times S\times H$ 中表示三个维度；在算式中表示普通乘法 |
| $\sqrt{x}$                       | 平方根             | Softmax 和归一化中用于控制数值大小                      |
| $\approx$                        | 近似等于            | 通常表示硬件用多项式或查表得到近似结果                        |

常用函数如下：

| 函数或算子 | 输入到输出 | 直观含义 |
| --- | --- | --- |
| $\operatorname{Norm}$ | 一个特征向量 | 计算均值、方差或均方根，再对每个元素执行标准化、缩放和平移 |
| $\operatorname{Softmax}$ | 一行分数 | 变成非负且总和为 1 的权重 |
| $\sigma(x)$ 或 Sigmoid | 一个实数 | 输出在 0 到 1 之间，可表示“保留比例”或“开关强度” |
| $\tanh(x)$ | 一个实数 | 输出在 $-1$ 到 $1$ 之间，可生成带正负号的候选内容 |
| $\exp(x)$ | 一个实数 | $e^x$，其中 $e\approx2.71828$；Softmax 使用它把较大的分数放大 |
| $\max$ | 一组数 | 取最大值；Softmax 先减最大值可降低溢出风险 |
| $\operatorname{Concat}$ | 多个向量或矩阵 | 沿指定维度拼接 |
| $\phi$ | 激活函数占位符 | 在本文的 FFN 中通常选 GELU 或 SiLU |
| $\operatorname{ReLU}(x)$ | 一个实数 | $\max(0,x)$；负数变为 0，正数保持不变 |

形状记号 $B,S,H,D,F,I,T$ 在不同章节反复出现：$B$ 是 Batch Size，$S$ 是 Transformer 序列长度，$H$ 是隐藏宽度，$D$ 是单个 Head 的宽度，$F$ 是 FFN 中间宽度，$I$ 是循环层的输入宽度，$T$ 是循环层的总时间步数。小写 $h$ 表示注意力 Head 数，而带时间下标的 $h_t$ 表示循环层隐藏状态。若写成 $X\in\mathbb R^{B\times S\times H}$，读作“$X$ 属于三维实数张量集合，三个维度依次为 Batch维度、序列位置和隐藏特征”。

> [!note] 本文的矩阵与维度约定
> 本文统一采用**行向量在左、权重在右**的约定：若 $X\in\mathbb R^{M\times K}$ 且 $W\in\mathbb R^{K\times N}$，则 $Y=XW\in\mathbb R^{M\times N}$。批量维或序列维出现在矩阵乘前的维度时，可把它们合并为 $M$ 维来理解。除非特别说明，bias 会沿除输出特征维外的所有维度广播；$\operatorname{Softmax}$ 则沿最后一个“Key 位置”维度逐行计算。

---

## 2. 模型计算分解

### 2.1 Transformer Block

设输入为：

$$
X\in\mathbb{R}^{B\times S\times H},
$$

其中 $B$ 是 Batch Size，$S$ 是序列长度，$H$ 是隐藏宽度。一个常见的 Pre-Norm Transformer Block 可写为：

$$
\widetilde X=\operatorname{Norm}(X),
$$

$$
Q=\widetilde XW_Q,\qquad K=\widetilde XW_K,\qquad V=\widetilde XW_V,
$$

对第 $j$ 个注意力头，令 $Q_j,K_j,V_j\in\mathbb R^{B\times S\times D}$，则：

$$
A_j=\operatorname{Softmax}\left(
\frac{Q_jK_j^{\mathsf T}}{\sqrt{D}}+M_{\mathrm{mask},j}
\right),
\qquad
Z=\operatorname{Concat}_{j=1}^{h}(A_jV_j)W_O,
$$

$$
U=X+Z,
$$

$$
F=\phi\bigl(\operatorname{Norm}(U)W_1+b_1\bigr),
\qquad
Y=U+FW_2+b_2.
$$

其中 $h$ 为注意力头数，$D=H/h$ 为单头维度，$M_{\mathrm{mask}}$ 是可选掩码，$\phi$ 常取 GELU 或 SiLU。

> [!note] 注意力公式中的转置与 Softmax 轴
> 对每个 Batch 样本和每个 Head，$Q_jK_j^{\mathsf T}$ 表示形状为 $(S,D)$ 的 Query 矩阵乘以形状为 $(D,S)$ 的 Key 转置，因此得到 $(S,S)$ 的分数矩阵。第 $q$ 行只描述第 $q$ 个 Query 对所有 Key 的分数；Softmax 只在这一行的 Key 位置轴计算。这里的 $\mathsf T$ 只交换最后两个矩阵维度，不交换 Batch维度、Head维度或序列分组。

> [!note] Cross-Attention 使用两个序列长度
> 编码器—解码器模型中的 Cross-Attention 令 Query 长度为 $S_q$，编码器 Key/Value 长度为 $S_{\mathrm{kv}}$。此时 $Q\in\mathbb R^{B\times h\times S_q\times D}$，$K,V\in\mathbb R^{B\times h_{\mathrm{kv}}\times S_{\mathrm{kv}}\times D}$，分数 shape 为 $[B,h,S_q,S_{\mathrm{kv}}]$。它由 BMM、Softmax 和 BMM 组成；软件负责将矩阵排布、行长度和无因果 mask 的 Softmax 输入组织为可提交的命令序列。NPU 不定义 `ATTN_DESC` 或 Cross-Attention 专用状态机。

下面逐式解释 Transformer Block：

| 公式片段 | 输入和输出 | 它在做什么 |
| --- | --- | --- |
| $\widetilde X=\operatorname{Norm}(X)$ | $X$ 与 $\widetilde X$ 形状相同 | 对每个 token 的 $H$ 个 Feature 计算统计量，再执行标准化、缩放和平移 |
| $Q=\widetilde XW_Q$ | 输入 $(B,S,H)$，输出通常仍为 $(B,S,H)$ | 每个 token 生成“要找什么”的 Query |
| $K=\widetilde XW_K$ | 形状同上 | 每个 token 生成供其他 token 匹配的 Key |
| $V=\widetilde XW_V$ | 形状同上 | 每个 token 生成被权重加和的 Value |
| $QK^{\mathsf T}$ | 每个头内为 $(S,D)$ 乘 $(D,S)$ | 得到 $(S,S)$ 分数表；第 $i$ 行表示第 $i$ 个 Query 对全部 Key 的分数 |
| $1/\sqrt{D}$ | 分数表 | $D$ 较大时点积容易过大；除以 $\sqrt{D}$ 可控制数值范围 |
| $+M_{\mathrm{mask}}$ | 分数表 | 不允许关注的位置加极小值，使 Softmax 后的权重接近 0 |
| $A_j=\operatorname{Softmax}(\cdot)$ | $(S,S)$ 分数表变为 $(S,S)$ 权重表 | 每一行权重之和为 1 |
| $A_jV_j$ | $(S,S)$ 乘 $(S,D)$ | 第 $j$ 个头把 Value 按注意力权重做加权和 |
| $\operatorname{Concat}(\cdots)W_O$ | 多个头的结果拼接后再线性变换 | 把多个头的信息合成 $H$ 维输出 |
| $U=X+Z$、$Y=U+\cdots$ | 两侧形状均为 $(B,S,H)$ | 残差相加，把原特征直接保留一部分 |

FFN 采用“张量在左、权重在右”的写法，因此：

$$
W_1\in\mathbb R^{H\times F},\qquad
W_2\in\mathbb R^{F\times H},\qquad
b_1\in\mathbb R^F,\qquad
b_2\in\mathbb R^H.
$$

输入 $(B,S,H)$ 先乘 $W_1$ 变为 $(B,S,F)$，经过 $\phi$ 后再乘 $W_2$ 回到 $(B,S,H)$。因此它才能与 $U$ 做残差相加。

许多 Decoder 使用 SwiGLU，而不是上面的单分支 FFN。其计算为：

$$
A=UW_{\mathrm{up}}+b_{\mathrm{up}},
\qquad
G=UW_{\mathrm{gate}}+b_{\mathrm{gate}},
$$

$$
F=\operatorname{SiLU}(G)\odot A,
\qquad
Y=U+FW_{\mathrm{down}}+b_{\mathrm{down}}.
$$

其中 $W_{\mathrm{up}},W_{\mathrm{gate}}\in\mathbb R^{H\times F}$，$W_{\mathrm{down}}\in\mathbb R^{F\times H}$；$b_{\mathrm{up}},b_{\mathrm{gate}}\in\mathbb R^F$，$b_{\mathrm{down}}\in\mathbb R^H$。$A$、$G$ 和 $F$ 的 shape 都是 $[B,S,F]$。Matrix 执行两个上投影和一个下投影，Vector 执行 SiLU 与逐元素乘。

一个 Transformer Block 可拆成六类基础计算：

1. 规则 GEMM：Q、K、V、输出投影和两层 FFN。
2. 批量矩阵乘：$QK^{\mathsf T}$ 与 $AV$。
3. 按指定维度求和、求最大值或求平均值：LayerNorm、RMSNorm、Softmax 都需要这类统计计算。
4. 逐元素运算：bias、残差相加、缩放、掩码、激活函数。
5. 张量布局转换：BSH、BHSD、BSHD 等排列之间的转置、切分和拼接。
6. 存储访问：权重读取、中间特征暂存、KV Cache 追加和读取。

### 2.2 Transformer 计算量示例

以 $B=2$、$S=128$、$H=768$、FFN 中间维度 $F=3072$、$h=12$ 为例，忽略 bias 与逐元素计算：

| 部分 | MAC 数量 | 代入本例后的数量 | 硬件特征 |
| --- | ---: | ---: | --- |
| Q、K、V 投影 | $3BSH^2$ | $452{,}984{,}832$ | 规则 GEMM；一个权重元素用于 $BS$ 个输入行 |
| 注意力分数 $QK^{\mathsf T}$ | $BS^2H$ | $25{,}165{,}824$ | 批量矩阵乘，随 $S^2$ 增长 |
| 注意力加权 $AV$ | $BS^2H$ | $25{,}165{,}824$ | 按 Query 和 Key/Value tile 执行 BMM |
| 输出投影 | $BSH^2$ | $150{,}994{,}944$ | 规则 GEMM |
| 两层 FFN | $2BSHF$ | $1{,}207{,}959{,}552$ | 通常是 Block 内最大的计算部分 |
| SwiGLU（替代两层 FFN） | $3BSHF$ | $1{,}811{,}939{,}328$ | 两个上投影、一个下投影；另有 SiLU 和逐元素乘 |

MAC 是一次乘法及其后的累加。例如，计算一个输出元素时，硬件把一对输入相乘，并把结果加到该元素的部分和中。式中的 $H^2$ 表示 $H\times H$，$S^2$ 表示 $S\times S$；它们不是把张量中每个元素各自平方。表中的普通 FFN 与 SwiGLU 是两种替代结构，不能把两行计算量相加；真实模型中的 $F$ 也可能不同。

FFN 的 $M,N,K$ 连续且常大于 Matrix tile，非整 tile 的 lane 占比通常低于小矩阵任务。序列长度增大时，注意力分数的元素数、保存空间和读取量按 $S^2$ 增长。

> [!note] MAC 与 FLOP 不应混用
> 表中的 MAC（multiply-accumulate）是一次乘法并累加到部分和。若把一次乘法和一次加法各计为一个浮点操作，则理想化地可近似认为 $1\ \mathrm{MAC}\approx2\ \mathrm{FLOPs}$；但不同芯片和基准报告采用的 FLOP 计数方式可能不同，性能表中应明确说明乘法与加法如何计数。

### 2.3 LSTM 单元

设第 $t$ 个时间步输入为 $x_t$，前一时刻隐藏状态与记忆状态为 $h_{t-1}$、$c_{t-1}$。标准 LSTM 为：

$$
i_t=\sigma(x_tW_{xi}+h_{t-1}W_{hi}+b_i),
$$

$$
f_t=\sigma(x_tW_{xf}+h_{t-1}W_{hf}+b_f),
$$

$$
g_t=\tanh(x_tW_{xg}+h_{t-1}W_{hg}+b_g),
$$

$$
o_t=\sigma(x_tW_{xo}+h_{t-1}W_{ho}+b_o),
$$

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,
\qquad
h_t=o_t\odot\tanh(c_t).
$$

实际实现应将四组门控矩阵拼接为一次 GEMM：

$$
G_t=[x_t,h_{t-1}]W_{\mathrm{lstm}}+b_{\mathrm{lstm}}.
$$

其中：

$$
x_t\in\mathbb R^{B\times I},\qquad
h_t,c_t\in\mathbb R^{B\times H},
$$

$$
W_{\mathrm{lstm}}\in\mathbb R^{(I+H)\times4H},\qquad
b_{\mathrm{lstm}}\in\mathbb R^{4H}.
$$

$G_t$ 的形状为 $(B,4H)$，可按最后一维切成四段原始值 $[i_{\mathrm{raw}},f_{\mathrm{raw}},g_{\mathrm{raw}},o_{\mathrm{raw}}]$，每段形状都是 $(B,H)$。PyTorch 保存的 `bias_ih` 与 `bias_hh` 可在推理前按门相加，合成为上式的 $b_{\mathrm{lstm}}$。

再将 $G_t$ 切成四份，由 Vector 完成 Sigmoid、Tanh、逐元素乘和加法。输入宽度为 $I$、隐藏宽度为 $H$、时间长度为 $T$ 时，门控部分约需：

$$
4BT(I+H)H
$$

次 MAC。

LSTM 的时间轴不能完全并行，但 Batch维度、隐藏特征和四个门均可并行。因此，复用 GEMM 阵列和向量流水即可承担主要计算，无需独立的大型 LSTM 阵列。

> [!warning] LSTM 门顺序必须由模型导入器显式记录
> 文中拼接顺序使用 $[i,f,g,o]$，其中 $g$ 是候选门。PyTorch 的 `weight_ih` 和 `weight_hh` 分别以 $[4H,I]$、$[4H,H]$ 保存，而本文行向量公式需要 $[I,4H]$、$[H,4H]$；导入器必须转置并按 NPU pack format 排列。不同框架、导出格式和权重文件的门顺序也可能不同，Runtime 必须重排权重与 bias，或把门顺序写入描述符。仅因某一维长度为 $4H$ 就默认其顺序为 $[i,f,g,o]$，会造成数值看似正常但门含义错误的输出。

LSTM 公式中各个符号的含义如下：

| 符号 | 名称 | 数值范围或形状 | 作用 |
| --- | --- | --- | --- |
| $i_t$ | 输入门 | 与 $h_t$ 同形状，元素在 0 到 1 之间 | 控制候选内容写入多少 |
| $f_t$ | 遗忘门 | 与 $h_t$ 同形状，元素在 0 到 1 之间 | 控制旧记忆 $c_{t-1}$ 保留多少 |
| $g_t$ | 候选内容 | 与 $h_t$ 同形状，元素在 $-1$ 到 $1$ 之间 | 提供待写入的新内容 |
| $o_t$ | 输出门 | 与 $h_t$ 同形状，元素在 0 到 1 之间 | 控制从 $c_t$ 输出多少 |
| $W_{xi},W_{xf},\ldots$ | 输入到各门的权重 | 常见形状为 $(I,H)$ | 用当前输入 $x_t$ 计算四个门 |
| $W_{hi},W_{hf},\ldots$ | 隐藏状态到各门的权重 | 常见形状为 $(H,H)$ | 用上一时刻 $h_{t-1}$ 计算四个门 |
| $b_i,b_f,b_g,b_o$ | 各门的 bias | 长度为 $H$ | 为每个门增加可学习偏移 |
| $\odot$ | 逐元素乘 | 两侧形状相同 | 例如 $f_t\odot c_{t-1}$ 表示每个记忆元素独立保留 |

可以先把门的输出当作已知数，手算一次状态更新。若某一个特征位置上 $f_t=0.25$、$c_{t-1}=0.4$、$i_t=0.5$、$g_t=0.8$、$o_t=0.6$，则：

$$
c_t=0.25\times0.4+0.5\times0.8=0.5,
$$

$$
h_t=0.6\times\tanh(0.5)\approx0.6\times0.4621=0.2773.
$$

这里 $c_t$ 是内部记忆状态，$h_t$ 是对外输出的隐藏状态。两者长度通常相同，但用途不同：遗忘门和输入门直接更新 $c_t$，输出门再决定从 $c_t$ 中给出多少 $h_t$。

### 2.4 普通 RNN 单元

普通 RNN 是最简单的循环层。它先做两次线性变换，再把结果相加并通过激活函数：

$$
a_t=x_tW_x+h_{t-1}W_h+b,
$$

$$
h_t=\psi(a_t).
$$

其中 $\psi$ 是激活函数，常见取值为 $\tanh$ 或 ReLU。若 Batch Size 为 $B$，则 $x_t\in\mathbb R^{B\times I}$、$h_t\in\mathbb R^{B\times H}$，并且：

$$
W_x\in\mathbb R^{I\times H},\qquad
W_h\in\mathbb R^{H\times H}.
$$

$b$ 的长度为 $H$，对 Batch 中每一行输入重复相加。举一个最小例子：当 $B=I=H=1$、$x_t=2$、$h_{t-1}=1$、$W_x=0.5$、$W_h=0.25$、$b=0$，若选择 ReLU，则：

$$
a_t=2\times0.5+1\times0.25=1.25,\qquad
h_t=\operatorname{ReLU}(1.25)=1.25.
$$

这个例子中的 Matrix 工作是两次乘法与一次加法。完整模型执行相同公式，只是标量运算变为形状 $(B,I+H)\times(I+H,H)$ 的矩阵乘。

读这两式时可以这样理解：

1. $x_tW_x$：把当前输入的 $I$ 个数合成为 $H$ 个数。
2. $h_{t-1}W_h$：把上一时刻的 $H$ 个状态合成为新的 $H$ 个数。
3. 两项和 bias 相加得到原始结果 $a_t$。
4. $\psi(a_t)$ 把原始结果变为新隐藏状态 $h_t$。

若采用行向量存储，可把两次矩阵乘改写为一次拼接 GEMM：

$$
h_t=\psi\left([x_t,h_{t-1}]W_{\mathrm{rnn}}+b_{\mathrm{rnn}}\right),
$$

其中 $[x_t,h_{t-1}]$ 的长度为 $I+H$，$W_{\mathrm{rnn}}$ 的形状为 $(I+H)\times H$。一个 Batch、$T$ 个时间步的主计算量约为：

$$
BT(IH+H^2)=BTH(I+H)
$$

次 MAC。MAC 是一次乘法加一次累加的组合。

#### RNN 的底层运算与硬件分工

| 次序 | 底层运算 | 执行单元 | 原因 |
| --- | --- | --- | --- |
| 1 | 读取 $x_t$、$h_{t-1}$ 和权重 tile | DMA + L1BUF | $h_{t-1}$ 会在每个时间步反复使用 |
| 2 | $[x_t,h_{t-1}]W_{\mathrm{rnn}}$ | Matrix | 规则 GEMM，计算量最大 |
| 3 | 加 bias | Vector，或 Matrix 后处理 | 逐元素加法，可与下一步合并 |
| 4 | $\tanh$ 或 ReLU | Vector 特殊函数单元 | 每个元素独立计算 |
| 5 | 写入 $h_t$ | Vector 寄存器或 L1BUF | 下一时间步立刻需要它 |

普通 RNN 只有一个状态 $h_t$，因此数据组织比 LSTM 和 GRU 简单。对于双向 RNN，正向和反向序列可作为两组独立任务执行。

### 2.5 GRU 单元

GRU 使用重置门 $r_t$、更新门 $z_t$ 和候选状态 $n_t$。PyTorch 常用形式为：

$$
r_t=\sigma(x_tW_{xr}+b_{xr}+h_{t-1}W_{hr}+b_{hr}),
$$

$$
z_t=\sigma(x_tW_{xz}+b_{xz}+h_{t-1}W_{hz}+b_{hz}),
$$

$$
n_t=\tanh\left(x_tW_{xn}+b_{xn}+r_t\odot(h_{t-1}W_{hn}+b_{hn})\right),
$$

$$
h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}.
$$

若 Batch Size 为 $B$，则 $x_t\in\mathbb R^{B\times I}$、$r_t,z_t,n_t,h_t\in\mathbb R^{B\times H}$，输入侧权重 $W_{x*}$ 形状为 $(I,H)$，状态侧权重 $W_{h*}$ 形状为 $(H,H)$。每个 bias 的长度为 $H$，并对 Batch 中每一行重复相加。

符号说明：

| 符号 | 含义 | 直观解释 |
| --- | --- | --- |
| $r_t$ | 重置门，元素在 0 到 1 之间 | 控制上一时刻状态参与候选状态的比例 |
| $z_t$ | 更新门，元素在 0 到 1 之间 | 决定新状态更接近 $n_t$ 还是更接近旧状态 $h_{t-1}$ |
| $n_t$ | 候选状态，元素在 $-1$ 到 $1$ 之间 | 当前时间步准备写入的新内容 |
| $1-z_t$ | 逐元素的补数 | 当 $z_t$ 较大时，候选状态的占比会变小 |
| $W_{xr},W_{xz},W_{xn}$ | 输入权重 | 分别为三个门读取当前输入，形状为 $(I,H)$ |
| $W_{hr},W_{hz},W_{hn}$ | 状态权重 | 分别为三个门读取上一时刻状态，形状为 $(H,H)$ |

用一个单元素例子可以同时看清重置门和更新门的作用。假设输入侧候选结果 $x_tW_{xn}+b_{xn}=0.3$，状态侧候选结果 $h_{t-1}W_{hn}+b_{hn}=0.8$；两次 Sigmoid 已得到 $r_t=0.25$、$z_t=0.75$，且旧状态 $h_{t-1}=0.8$。先算候选状态：

$$
n_t=\tanh(0.3+0.25\times0.8)=\tanh(0.5)\approx0.4621.
$$

再更新隐藏状态：

$$
h_t=(1-0.75)\times0.4621+0.75\times0.8\approx0.7155.
$$

重置门 $r_t$ 越小，状态侧候选结果参与得越少；更新门 $z_t$ 越大，旧状态 $h_{t-1}$ 占更多比例。

GRU 的主计算量约为：

$$
3BT(IH+H^2)=3BTH(I+H)
$$

次 MAC，比 LSTM 的四门计算少一组门。

#### GRU 的底层运算与硬件分工

GRU 不应简单地把三组门完全合并成“一个输出后直接激活”的 GEMM。原因是候选状态 $n_t$ 中的 $r_t$ 必须先与 $h_{t-1}W_{hn}+b_{hn}$ 逐元素相乘，再进入 Tanh。

也存在另一类 GRU 写法：先计算 $r_t\odot h_{t-1}$，再送入候选状态的隐藏侧矩阵乘。导入模型时，软件必须记录所用公式；两类写法的计算次序和 bias 位置不同，不能混合处理。

硬件按以下次序执行：

下标中的 $*$ 表示 $r$、$z$、$n$ 三者之一。例如 $W_{x*}$ 可以指 $W_{xr}$、$W_{xz}$ 或 $W_{xn}$。

1. Matrix 分别计算输入侧三组仿射结果 $x_tW_{x*}+b_{x*}$，以及状态侧三组仿射结果 $h_{t-1}W_{h*}+b_{h*}$。
2. Vector 将重置门和更新门的两部分相加后计算 Sigmoid，得到 $r_t,z_t$。
3. Vector 计算 $r_t\odot(h_{t-1}W_{hn}+b_{hn})$，再加输入侧候选结果并计算 Tanh，得到 $n_t$。
4. Vector 计算 $(1-z_t)\odot n_t+z_t\odot h_{t-1}$，得到 $h_t$。
5. 将 $h_t$ 保留在寄存器或 L1BUF 状态区，供下一时间步使用。

| 计算部分 | 执行单元 | 说明 |
| --- | --- | --- |
| 三组输入侧矩阵乘 | Matrix | 可沿输出通道拼接成一次 GEMM |
| 三组状态侧矩阵乘 | Matrix | 可沿输出通道拼接成一次 GEMM |
| 两组 Sigmoid | Vector 特殊函数单元 | 产生 $r_t,z_t$ |
| reset 逐元素乘、候选 Tanh | Vector | 计算 $n_t$ |
| 两次逐元素乘和一次加法 | Vector | 更新 $h_t$ |
| 状态读写 | Vector 寄存器 / L1BUF / DMA | $h_t$ 需要传给下一个时间步 |

GRU 只有 $h_t$，不像 LSTM 还要保留 $c_t$；因此状态存储量较小。双向 GRU 的两个方向互不读取对方状态，但调度器每周期只发射一项任务，软件应按依赖和资源可用条件组织两个方向的任务。

---

## 3. 关键算子与硬件实现优先度

### 3.1 优先度分级与算子总表

下表列出设计规定操作的用途、执行单元和接口限制。

| 类别 | 规定操作 | Transformer 用途 | LSTM / GRU / RNN 用途 | 执行单元 | 设计限制 |
| --- | --- | --- | --- | --- | --- |
| Matrix | `DIRECT_GEMM`、`GEMM`、`BMM`、`GEMM_ZERO`、`GEMM_ACCUM` 及其局部部分和变体 | QKV、投影、FFN 与对齐的矩阵乘 | 门控仿射项与普通 RNN 仿射项 | Matrix/Vector Engine | 每条 Direct 命令固定处理 16×16 输出块；不提供通用浮点、bias 或激活 Epilogue |
| Integer Vector | 加、减、最大/最小、比较、选择、裁剪、ReLU、乘法和 FMA | 残差、缩放、整数后处理 | 门控组合与状态更新中的基本逐元素计算 | Matrix/Vector Engine | MUL/FMA 请求 Matrix 共享 PE，并与 Matrix 发射仲裁；没有通用逐维 Reduce 指令 |
| Complex | `ACT`、`SOFTMAX`、`NORM`、`ROPE`、`STAT`、`ADD_RESCALE`、`MUL_RESCALE`、`REQUANTIZE`、`FP32_ADD`、`FP32_SUM`、`FP32_MAC`、`FP32_REQUANTIZE` | Softmax、Norm、RoPE、激活、量化逐元素乘、矩阵累加结果重量化和显式 FP32 归约/乘加 | Sigmoid、Tanh 与重缩放 | Complex Math Engine | 常规张量为整数；显式 FP32 指令借用 INT32 容器保存 binary32 位型；RoPE 使用编译期 Q1.15 系数；MUL_RESCALE 与 REQUANTIZE 使用整数定点路径；因果 Softmax 描述符不被接受 |
| DMA | Copy 1D、受限 Copy ND、格式转换、Fill、Transpose 2D、Pack/Split | 输入、权重、连续 KV 块和布局整理 | 输入、权重、$h_t$、$c_t$ 的搬运 | DMA Engine | Copy ND 为连续范围搬运，不是任意 rank/stride 搬运 |
| 控制 | `FENCE`、事件等待/信号、完成记录与错误返回 | 算子间依赖 | 时间步间依赖 | Task Scheduler | 顶层 8 个任务槽、每周期单发射，不含硬件循环宏任务 |
| CPU / Runtime | tokenizer、Embedding Gather、通用 Gather、Top-k、Sampling、KV 块表与复杂控制流 | 模型前后处理和 NPU 不支持的操作 | 模型导入、循环展开和序列管理 | CPU / Runtime | NPU 不解析模型图或页管理策略；RoPE 参数由模型编译器预生成 |

### 3.2 GEMM、Batched MatMul 与线性层

统一计算形式为：

$$
C_{m,n}=\sum_{k=0}^{K_{\mathrm g}-1}A_{m,k}W_{k,n}+b_n.
$$

这条式可以逐个元素阅读：

| 符号              | 含义                          |
| --------------- | --------------------------- |
| $A_{m,k}$       | 左矩阵 $A$ 的第 $m$ 行、第 $k$ 列元素  |
| $W_{k,n}$       | 右矩阵 $W$ 的第 $k$ 行、第 $n$ 列元素  |
| $C_{m,n}$       | 输出矩阵 $C$ 的第 $m$ 行、第 $n$ 列元素 |
| $k$             | 被求和的公共维度编号；每一个 $k$ 都会产生一次乘法 |
| $K_{\mathrm g}$ | 公共维度长度；也就是每个输出元素需要累加多少项     |
| $b_n$           | 第 $n$ 个输出通道使用的 bias         |

例如 $A$ 形状为 $M_{\mathrm g}\times K_{\mathrm g}$、$W$ 形状为 $K_{\mathrm g}\times N_{\mathrm g}$ 时，输出 $C$ 形状为 $M_{\mathrm g}\times N_{\mathrm g}$。下标 $\mathrm g$ 表示 GEMM 维度，用来避免与 Batch Size $B$、注意力掩码 $M_{\mathrm{mask}}$ 混淆。一个 $C_{m,n}$ 需要 $K_{\mathrm g}$ 次乘法和约 $K_{\mathrm g}$ 次加法；Matrix 阵列沿 $K_{\mathrm g}$ 维并行执行这些乘累加。

Matrix 单元执行以下受限的整数计算：

- `DIRECT_GEMM`：每条命令执行 $16\times K$ 乘 $K\times16$，K 不超过 16384；更大的逻辑矩阵由多条命令分块完成，K 续算段先载入同一输出块的旧 C；
- `GEMM`、`BMM` 与部分和类 Matrix 操作：由 Scalar Matrix 逐元素推进；
- INT8/INT16 输入和 INT32 写回；Direct Array 的局部和为 signed48，Scalar Matrix 的局部累加为 signed64；
- 对于 Direct Matrix Array，A、B、C 使用固定的面板存储组织；非整 tile、逻辑转置、bias、残差和激活须由 DMA、Integer Vector 或 Complex 的独立任务完成。

复杂函数只在 Complex Math Engine 内部临时使用 FP32，结果写回前转成整数；显式 FP32_ADD、FP32_SUM 和 FP32_MAC 可把 binary32 位型写入 INT32 容器，CPU 只搬运这些位型。软件若需要 $QK^{\mathsf T}$、非整矩阵或任意 leading stride，必须按照 Scalar Matrix 指令限制准备数据，不能把逻辑矩阵公式直接当作 Direct Array 的存储格式。

对 Transformer，把 QKV 三次线性层合并为一次：

$$
[Q,K,V]=X[W_Q,W_K,W_V]+[b_Q,b_K,b_V].
$$

对 LSTM，把四个门的权重拼接为一次 GEMM。对普通 RNN，把输入和上一时刻状态拼接为一次 GEMM。对 GRU，输入侧三组矩阵乘合成一次 GEMM，状态侧三组矩阵乘合成另一次 GEMM。拼接不会减少 MAC 数，但会减少命令数量以及中间张量的片上写入和读取次数。

### 3.3 LayerNorm 与 RMSNorm

LayerNorm 对最后一维求均值与方差：

$$
\mu=\frac{1}{H}\sum_{j=1}^{H}x_j,
\qquad
v=\frac{1}{H}\sum_{j=1}^{H}(x_j-\mu)^2,
$$

$$
y_j=\gamma_j\frac{x_j-\mu}{\sqrt{v+\epsilon}}+\beta_j.
$$

其中 $j$ 是特征编号，$\mu$ 是当前归一化范围内的平均值，$v$ 是方差，$\gamma_j$ 是第 $j$ 个特征的可学习缩放系数，$\beta_j$ 是第 $j$ 个特征的可学习平移系数，$\epsilon$ 是很小的正数，用于避免除以 0。分母 $\sqrt{v+\epsilon}$ 是标准差的近似形式。

RMSNorm 不减均值：

$$
r=\sqrt{\frac{1}{H}\sum_{j=1}^{H}x_j^2+\epsilon},
\qquad
y_j=\gamma_j\frac{x_j}{r}.
$$

这里 $r$ 是均方根；它先对 $x_j^2$ 求平均，再开平方。RMSNorm 比 LayerNorm 少了“减均值”这一步，因此需要计算的统计项更少。

> [!note] Norm 的统计范围与参数广播
> 对形状为 $[B,S,H]$ 的激活，LayerNorm/RMSNorm 通常独立处理每一个 $(b,s)$ 对应的长度为 $H$ 的特征向量；它们不跨 Batch维度或 token 位置求均值。$\gamma,\beta\in\mathbb R^H$ 沿 $B$ 和 $S$ 两个维度广播。部分 RMSNorm 实现没有 $\beta$，因此 NORM 描述符应把平移项设计为可选。

> [!note] NORM 的执行位置
> `NORM` 是 Complex Math Engine 的独立任务，不是 Integer Vector 的 Reduce 指令组合。Complex 从 L1BUF 顺序读取整数输入，在内部 FP32 通路上计算均值或均方根、方差、倒数标准差、缩放和可选平移，并将饱和后的整数结果写回 L1BUF。两遍算法、Welford、可选近似模式和软件可见 FP32 统计缓冲均不属于接口字段。

执行 NORM 时，Task Scheduler 只负责等待输入 DMA 或前一项 Matrix 完成，再把 NORM Task Context 交给 Complex。Complex 的 FP32 计算序列一次只处理一个任务，因而编译器应根据 L1BUF 容量和依赖关系安排输入、输出、$\gamma$ 与 $\beta$ 的驻留地址。LayerNorm、RMSNorm 的逻辑公式仍用于模型拆分和数值参考，不表示存在一组独立的 Vector 统计树。

### 3.4 Softmax 与 Masked Softmax

数值稳定的 Softmax 先减去行最大值：

$$
m=\max_j x_j,
\qquad
p_i=\frac{\exp(x_i-m)}{\sum_j\exp(x_j-m)}.
$$

因果注意力中，序号大于当前 Query 的 Key 位置不可参与当前行计算。可将不允许的位置加上负无穷，或在指数计算前令其贡献为零：

$$
m=\max_{j:\operatorname{valid}_j=1}x_j,
\qquad
p_i=
\begin{cases}
\dfrac{\exp(x_i-m)}
{\sum_{j:\operatorname{valid}_j=1}\exp(x_j-m)},
& \operatorname{valid}_i=1,\\[8pt]
0,& \operatorname{valid}_i=0.
\end{cases}
$$

式中 $x_i$ 是第 $i$ 个原始分数，$m$ 只从有效位置中取最大值，$p_i$ 是第 $i$ 个输出权重。$\operatorname{valid}_i\in\{0,1\}$：取 $1$ 表示该位置可用，取 $0$ 表示该位置不可用。无效 lane 不执行 Exp，直接写 $0$。减去 $m$ 不改变有效位置的 Softmax 权重，因为分子和分母同时乘上了同一个 $e^{-m}$，但能避免 $\exp(x)$ 过大。

使用 mask 时，应先排除不可用位置，再求 $m$；也就是 $m$ 只能从 $\operatorname{valid}_j=1$ 的分数中取最大值。软件可先给不可用位置加上足够小的有限值，再执行 ReduceMax 与 Softmax，但不得使这些位置参与有效最大值的判定。

> [!warning] 全 mask 行需要单独定义结果
> 若一行所有位置都被 mask，则上式的分母为 $0$，而且行最大值没有定义。Causal mask 正常情况下不会产生这种行；padding、稀疏 attention 或异常输入则可能产生。描述符或 Vector 内核应定义该情形的输出（通常为全 $0$），并避免对该行执行倒数。

逻辑上的 Softmax 计算次序为：

$$
\operatorname{ReduceMax}
\;\longrightarrow\;
\operatorname{Exp}
\;\longrightarrow\;
\operatorname{ReduceSum}
\;\longrightarrow\;
\operatorname{Reciprocal}
\;\longrightarrow\;
\text{elementwise multiply}.
$$

NPU 不把上述步骤拆成 Integer Vector 指令，而由 Complex Math Engine 的 `SOFTMAX` 任务在内部 FP32 通路上顺序执行。行长度、源/目的 L1 地址、输入输出格式和缩放受 Task Context 检查；因果 Softmax 组合返回 `BAD_DESC`。因果 mask、padding mask、在线块式 Softmax 和 Attention 专用流水不属于硬件接口，软件必须先完成相应预处理，或在 CPU 上执行该段计算。

### 3.5 激活函数

Transformer 常见 GELU、SiLU；LSTM 必需 Sigmoid、Tanh：

$$
\operatorname{Sigmoid}(x)=\frac{1}{1+e^{-x}},
\qquad
\operatorname{Tanh}(x)=\frac{e^{2x}-1}{e^{2x}+1},
$$

$$
\operatorname{SiLU}(x)=x\cdot\operatorname{Sigmoid}(x),
$$

$$
\operatorname{GELU}(x)\approx\frac{x}{2}
\left[1+\tanh\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right)\right].
$$

在这些式子中，$x$ 是输入元素，$e$ 是自然常数，$\pi\approx3.14159$，$x^3=x\times x\times x$。Sigmoid 的输出位于 0 到 1 之间；Tanh 的输出位于 $-1$ 到 $1$ 之间；SiLU 把输入 $x$ 与其 Sigmoid 相乘；GELU 式中的 $\approx$ 表示常用的近似计算式，不要求硬件直接计算精确积分形式。

这些算子的算术密度不足以单独占用 Matrix 阵列。Complex Math Engine 的 `ACT` 任务执行 Sigmoid、Tanh、GELU 和 SiLU；Exp 只作为 CME 内部数学操作供 Softmax 和复合函数调用。Integer Vector 承担 ReLU、基本整数算术与乘法。bias、残差和逐元素乘若需要参与模型计算，必须通过独立的 Vector 或 Complex Task 编排，不能假定与 Matrix 任务融合发射。

### 3.6 张量布局转换与切分

普通多头注意力（MHA）的 Q、K、V 宽度都为 $H$，常在以下形状间切换：

$$
[B,S,H]
\;\longrightarrow\;
[B,S,3H]
\;\longrightarrow\;
3\times[B,S,H]
\;\longrightarrow\;
3\times[B,h,S,D],
$$

$$
[B,h,S,D]
\;\xrightarrow{\operatorname{merge\_heads}}\;
[B,S,H].
$$

其中 $D=H/h$ 是单头维度。当 $B=2$、$S=4$、$H=8$、$h=2$ 时，$D=4$。QKV 线性层的输出 shape 为 $[2,4,24]$；沿最后一维切分后得到三个 $[2,4,8]$ 张量，再重排为三个 $[2,2,4,4]$ 张量。

Grouped-Query Attention（GQA）或 Multi-Query Attention（MQA）的 Key/Value Head 数记为 $h_{\mathrm{kv}}$。此时融合输出宽度不是固定的 $3H$，而是：

$$
H+2H_{\mathrm{kv}},
\qquad
H_{\mathrm{kv}}=h_{\mathrm{kv}}D.
$$

Q 重排为 $[B,h,S,D]$，K 和 V 分别重排为 $[B,h_{\mathrm{kv}},S,D]$。MHA 满足 $h_{\mathrm{kv}}=h$，因此 $H_{\mathrm{kv}}=H$，融合输出才等于 $3H$。

GQA/MQA 要求 $h$ 能被 $h_{\mathrm{kv}}$ 整除。令每个 KV Head 服务的 Query Head 数为：

$$
g=\frac{h}{h_{\mathrm{kv}}},
$$

则编号为 $q$ 的 Query Head 读取编号为 $\lfloor q/g\rfloor$ 的 K/V Head。BMM 和 Attention 描述符必须显式给出 $h$、$h_{\mathrm{kv}}$ 与 $g$，不能默认每个 Query Head 都有独立 K/V。

DMA 不读取通用多维 shape 与 stride。它可搬运连续范围、进行受限 Copy ND、格式转换、填充、二维转置、Pack/Split；编译器必须把 QKV 切分、Head 维重排、KV Cache 写入和 BMM 输入准备分解为这些受限操作，并为每一步给出连续的源、目的本地地址。任意 rank 的张量解释、任意 stride、通用 Gather 和 KV 块表解析均在 CPU/Runtime 侧完成。

> [!note] reshape 与 transpose 是不同操作
> 从 $[B,S,H]$ 切分到 $[B,h,S,D]$ 至少包含两步：先把最后一维 reshape 为 $[h,D]$，再把序列维与 head 维调换为矩阵乘友好的次序。reshape 在连续布局下只改变软件侧的 shape 解释；transpose 通常改变元素访问次序，需要 DMA 的二维转置或一系列连续搬运。Matrix 没有逻辑转置视图，软件须显式给出实际的 L1BUF 存储组织。

---

## 4. 硬件组成

### 4.1 顶层组成

下图仅表示 NPU 与主控 CPU、SoC AXI Fabric 和系统存储之间的系统级连接；Core 内部的调度、执行和片上存储结构在硬件架构规范中单独展开。

![NPU 在 SoC 中的系统连接](./_assets/npu_system_architecture.svg)

NPU 顶层由 AXI Slave Frontend、Command Front End、Task Scheduler、DMA Engine、Matrix-Vector Engine、Complex Math Engine、L1BUF、Memory Interface 和 LSC / CRG / WDT 组成。AXI Slave Frontend 接收 CPU 的 AXI4-Lite MMIO 访问；Command Front End 每次从低、高两个 64-bit 写入组合一条 128-bit 命令；Task Scheduler 对 8 个任务槽完成检查后，向 DMA、Matrix-Vector 或 Complex 发射一项任务。

L1BUF 的四个普通客户端固定为 AXI Slave Frontend、DMA、Matrix-Vector 和 Complex。DMA 通过 Memory Interface 访问外部 AXI4 存储器；其他计算单元不直接访问外部存储器。LSC 维护软件可见控制寄存器、状态和中断，CRG/WDT 提供时钟、复位与超时控制。该连接关系限定了数据移动次序：全局数据必须先经 DMA 进入 L1BUF，计算完成的结果再由 DMA 写回全局地址空间。

### 4.2 Matrix / Tensor Engine

| 硬件项 | 具体设计 | 直接用途 |
| --- | --- | --- |
| Direct Matrix Array | `DIRECT_GEMM` 的逻辑输出最多为 16×16；物理阵列为 4 PE，每 PE 复用 8 个 4×8 乘法叶，W4A8/W6A8或INT8/INT16峰值分别为 32/16/16/4 MAC/cycle；M/N 可按几何字段取 1～16，实际模式及 K 上限见当前 Spec | 对齐的 W4A8、W6A8、INT8/INT16 GEMM |
| Direct 累加 | INT8 每 PE 每步处理 4 组 8-bit 乘法；INT16 每步处理 1 组 16-bit 乘法；均使用 signed48 局部和并显式饱和为 INT32 | 保持 Direct Array 的数值边界明确 |
| Scalar Matrix | `GEMM`、`BMM` 和部分和类操作由逐元素 Scalar 流程执行；乘法请求进入独立 Scalar Matrix MAC | 非 Direct 形状、带部分和或整数后处理的 Matrix 任务 |
| Scalar Matrix MAC | 4 个 group，每组 4 个直接 INT8×INT8 基础乘法器；只接收 Scalar Matrix 请求 | 标量矩阵乘加 |
| Vector MUL/FMA 入口 | 不含 Vector 私有乘法器；通过 `shared_pe_req_*` 请求 Matrix PE，Direct/Scalar Matrix 占用阵列时等待 | 向量乘法与 FMA |
| 数据格式 | L1BUF 与全局地址空间的软件可见数据格式为 INT8、INT16、INT32；Complex 内部另有 FP32 通路 | 输入、权重、中间结果和输出 |
| 尾部与转置 | Direct 路径不接受尾 tile 或逻辑转置；软件须先以 DMA 整理数据，或使用 Scalar 指令序列 | 不规则形状与布局 |

Matrix 单元无需区分 QKV、FFN、LSTM 门控、GRU 门控或 RNN 递推；它只执行命令中已检查的整数 Matrix 操作。模型功能、权重拼接、输出切分、bias、残差和激活的任务划分由编译器决定。Direct Matrix Array 没有通用 bias、残差、激活或逻辑转置 Epilogue；这些操作由 Vector 或 Complex 的独立任务完成。

这里 $M_t,K_t,N_t$ 是一个 tile 的行数、公共维度长度和列数；下标 $t$ 在这里表示 tile 标记，不表示时间步。完整矩阵会被切成多个 tile，由 DMA 搬入 L1BUF 后逐块计算和写回。Direct Matrix Array 通过 24-lane 面板端口读取 A/B 并以面板端口写回 C；Scalar Matrix 使用普通 64-bit L1BUF 请求。两条路径在同一项 Matrix 任务中二选一，不能并行执行两项 Matrix 任务。

### 4.3 Integer Vector 与 Complex Math Engine

Matrix/Vector Engine 内的 Integer Vector 支持 `VECTOR_ADD`、`VECTOR_SUB`、`VECTOR_MUL`、`VECTOR_FMA`、`VECTOR_MAX`、`VECTOR_MIN`、`VECTOR_CMP`、`VECTOR_SELECT`、`VECTOR_CLAMP` 和 `VECTOR_RELU`。其中加、减、最大/最小、比较、选择、裁剪和 ReLU 走轻量整数 ALU；乘法和 FMA 经 Matrix 引擎的共享 PE 请求接口发射，没有独立 Vector 乘法器。Vector 任务的控制状态可以与 Matrix 任务并存，但共享 PE 的乘法请求不能在阵列忙时发射。具体输入数据类型、每拍处理元素数和返回打包格式按当前共享 PE 合同执行，不沿用旧版独立乘法组的吞吐描述。`VECTOR_ADD` 的饱和/低位保留等精确语义见当前指令规格。Vector 通过普通 64-bit L1BUF 请求读写数据，写响应成功后才更新两项写后旁路缓存。

Complex Math Engine 不是 Vector 的附属 Special Function Unit，而是独立的任务执行单元。它从 L1BUF 读取 INT8、INT16 或 INT32。`ACT`、`SOFTMAX`、`NORM` 和 ADD_RESCALE 幂指数模式在内部转换为 FP32；ADD_RESCALE、MUL_RESCALE 与 REQUANTIZE 的整数定点模式使用 offset、Q31 乘数和二进制移位。两条共享 FP32 加法流水和两条共享 FP32 乘法流水由 FP32_ADD、FP32_SUM、FP32_MAC 及复合函数互斥使用，避免为每条指令复制浮点运算器。`ACT` 覆盖 Sigmoid、Tanh、GELU 和 SiLU；Exp、Reciprocal 与 ReciprocalSqrt 仅作为 CME 内部数学操作。`SOFTMAX`、LayerNorm 与 RMSNorm 的行长度、地址、格式与缩放均受任务字段检查。REQUANTIZE 用于把 Matrix 产生的 INT32 累加值转换为 INT8 或 INT16。常规 Complex 结果饱和写回整数格式，显式 FP32 指令通过 INT32 容器写回 binary32 位型。

NPU 没有 Vector 浮点数据格式、公开倒数/平方根、通用逐维 Reduce 指令或可编程 SFU 近似档位。Complex 提供 RoPE、同宽 I2F、FP32 重量化和 mixed FMA 的隐式定点边界转换；未被这些操作码覆盖的模型步骤仍需拆为多个已支持任务，或留在 CPU 侧处理。Softmax 的因果模式不被 Complex Task 接受；因果 mask 需要由软件预处理或使用可支持的任务组织方式表达。

### 4.4 DMA 与片上 SRAM

| DMA 功能 | 作用 |
| --- | --- |
| `DMA_COPY_1D` | 在全局地址与 L1BUF 地址之间搬运一段连续数据；公开指令的读突发为 1～8 beat，写请求为 1 beat |
| `DMA_COPY_ND` | 按连续字节范围搬运，不提供任意 rank、任意 stride 的地址发生器 |
| COPY 格式转换 | `DMA_COPY_1D` 或 `DMA_COPY_ND` 在源、目的数据格式不同时，在 INT8、INT16、INT32 间执行符号扩展或饱和缩窄 |
| `DMA_FILL` | 用给定整数常量填充连续 L1BUF 区域 |
| `DMA_TRANSPOSE_2D` | 对二维连续矩阵执行转置；行、列、元素宽度和地址范围须通过指令字段检查 |
| `DMA_PACK` / `DMA_SPLIT` | 按固定分段组织合并或拆分连续数据块，不解析张量 shape |
| DMA 任务组织 | 一项 DMA 任务独占 DMA Engine；任务完成后经 Task Scheduler 产生完成记录和可选事件 |

L1BUF 容量由配置决定，当前通用顶层默认 1 MiB、4 个 bank；SoC 当前配置也是 1 MiB 并继承四 bank 默认值。每个 bank 使用一读一写的 64-bit 同步 RAM，并只保存一份数据。普通访问按 bank 和读写方向仲裁；不同 bank 以及同 bank 不同地址的一读一写可以并行。Direct Matrix Array 的 A/B 面板按当前面板端口合同分阶段收集。L1BUF 不按张量类型划分固定区域，也不具有 ECC、Cache 一致性或参数区写保护。编译器必须自行分配激活、权重、部分和、循环状态和临时缓冲的本地地址，保证读写依赖正确。

### 4.5 调度器

硬件调度器管理以下短任务序列：

    DMA 预取 A/B tile
            ↓
    Matrix GEMM
            ↓
    Vector 或 Complex 后处理
            ↓
    DMA 回写或交给下一算子

层数、Head 数、序列长度和融合方案不进入硬件状态机。编译器生成任务列表与描述符；Command Fetch Engine 与 Task Scheduler 分工如下：

1. Command Fetch Engine 仅接收成对的低、高 64-bit 命令，间隔超过 32 个周期则丢弃半命令并产生错误记录。
2. Task Scheduler 维护 8 个任务槽。每个占用槽保存完整 128-bit CMD、命令编号、Event 引用、前序任务掩码、提交时基地址快照、状态和 `submit_seq`；不为每个等待任务保存 2048-bit Task Context。
3. 任务只有在依赖事件满足、前序任务不再阻塞、目标执行单元 ready 且没有停止条件时才能发射。调度器逐槽检查候选，在全部可发射任务中选择 `submit_seq` 最小的一项；每周期最多发射一项任务。获胜任务在发射前才展开为 2048-bit Task Context。
4. DMA、Matrix/Vector、Complex 和控制任务分别使用各自的握手接口返回完成信息。调度器据此更新事件、命令状态与错误状态；控制寄存器不提供软件可读的性能计数器组。

因此，软件用命令顺序、依赖掩码和本地地址分配表达数据依赖，不应假设硬件能从张量 shape、循环次数或地址范围自动推导任务先后关系。

---

## 5. Transformer 的专门优化

> [!important] 设计约束
> 本章的 QKV、Attention、KV Cache 与 RoPE 内容说明模型分解和软件侧的数据组织，不表示 NPU 具有 Transformer 专用宏状态机。NPU 没有 Fused Attention、KV Cache Gather 或专用 Decoder Pipeline；RoPE 由通用 Complex 任务使用静态系数表执行。`DMA_COPY_ND` 也不是通用 rank/stride 搬运。编译器只能把其中能够表示为连续 DMA、整数 Matrix、Integer Vector 和 Complex Task 的部分下发，其余布局解释、因果掩码、块表管理和未支持操作在 CPU/Runtime 完成。

### 5.1 QKV 与 FFN 融合

QKV 的三组权重可沿输出通道拼接，变为一次 GEMM。输出先进入 L1BUF，再由 DMA 或 Vector 做三段切分与 head 重排：

$$
QKV=X\,[W_Q\mid W_K\mid W_V]+[b_Q\mid b_K\mid b_V]
\in\mathbb R^{B\times S\times(H+2H_{\mathrm{kv}})},
$$

$$
(Q,K,V)=\operatorname{split}_{(H,H_{\mathrm{kv}},H_{\mathrm{kv}})}(QKV),
\qquad
Q:[B,S,H]\longrightarrow[B,h,S,D],
$$

$$
K,V:[B,S,H_{\mathrm{kv}}]
\longrightarrow[B,h_{\mathrm{kv}},S,D].
$$

其中：

$$
W_Q\in\mathbb R^{H\times H},\quad
W_K,W_V\in\mathbb R^{H\times H_{\mathrm{kv}}},
$$

$$
b_Q\in\mathbb R^H,\quad
b_K,b_V\in\mathbb R^{H_{\mathrm{kv}}}.
$$

$\mid$ 表示沿最后一个输出特征维拼接，$\operatorname{split}_{(H,H_{\mathrm{kv}},H_{\mathrm{kv}})}$ 表示按三段指定宽度切分。普通 MHA 中 $h_{\mathrm{kv}}=h$ 且 $H_{\mathrm{kv}}=H$，三段才是等宽的。

FFN 按下列位置组织融合：

$$
R_1=\operatorname{GEMM}(U,W_1)+b_1,
\qquad
F=\operatorname{GELU}(R_1),
$$

$$
R_2=\operatorname{GEMM}(F,W_2)+b_2,
\qquad
Y=U+R_2.
$$

$b_1\in\mathbb R^F$ 加到第一层输出 $[B,S,F]$ 的每个 $(b,s)$ 位置，$b_2\in\mathbb R^H$ 加到第二层输出 $[B,S,H]$ 的每个 $(b,s)$ 位置。bias 只沿输出 Feature 维变化，不为每个 Batch 样本或 token 单独保存一份。

融合的收益来自减少中间张量在 L1BUF 与 DDR 之间的往返，不是减少 GEMM 的 MAC 数量。

### 5.2 分块 Attention

直接保存注意力分数矩阵需要 $B\times h\times S\times S$ 个元素。长序列下，它会占满 SRAM 或引入大量 DDR 访问。应按 Query 块和 Key/Value 块处理：

```text
for each Q block:
    初始化逐行最大值、分母和输出累加器
    for each K/V block:
        计算注意力分数，加入缩放与 mask
        更新在线 Softmax 统计量
        累加对应的 V 加权结果
    写出当前 Q block 的注意力结果
```

在线 Softmax 可避免写出完整的 $S\times S$ 分数矩阵。对已处理部分保存行最大值 $m$、归一化分母 $l$ 和输出累加器 $\mathbf o$。读入新块得到 $m'$ 后：

$$
m=-\infty,\qquad l=0,\qquad \mathbf o=\mathbf 0
$$

是每个 Query 行在处理第一个 Key/Value 块前的初值。$\mathbf 0$ 是长度为 $D$ 的全零向量。

$$
m_{\mathrm{new}}=\max(m,m'),
$$

$$
l_{\mathrm{new}}=e^{m-m_{\mathrm{new}}}l+
\sum_j e^{s'_j-m_{\mathrm{new}}},
$$

$$
\mathbf{o}_{\mathrm{new}}=e^{m-m_{\mathrm{new}}}\mathbf{o}+
\sum_j e^{s'_j-m_{\mathrm{new}}}\mathbf{v}'_j.
$$

最终输出为：

$$
\mathbf{y}=\frac{\mathbf{o}}{l}.
$$

这组式子的符号含义如下：

| 符号 | 含义 |
| --- | --- |
| $m$ | 已处理 Key/Value 块中的行最大分数 |
| $m'$ | 新读入块中的行最大分数 |
| $m_{\mathrm{new}}$ | 合并旧块和新块后的行最大分数 |
| $l$ | 已处理部分的指数和，也就是 Softmax 分母的部分和 |
| $s'_j$ | 新块中第 $j$ 个注意力分数，已经包含缩放和 mask 的作用 |
| $\mathbf{v}'_j$ | 新块中与 $s'_j$ 相同位置的 Value 向量 |
| $\mathbf{o}$ | 尚未除以分母的 Value 加权和 |
| $e^{m-m_{\mathrm{new}}}$ | 用新的最大值重新缩放旧块统计量，保证旧块与新块处于同一数值尺度 |

每个 Query 行各自保存标量 $m$、$l$ 和长度为 $D$ 的向量 $\mathbf o$。撇号表示“当前新读入的 Key/Value 块”，不是求导符号。新块到达后分别更新三者，全部块处理完再计算 $\mathbf y=\mathbf o/l$，因此无需保存完整的 $S\times S$ 分数矩阵。

若当前块对某个 Query 行没有任何有效 Key，则该行跳过本次更新，原来的 $m,l,\mathbf o$ 保持不变。全部块处理完后若 $l=0$，该行按第 3.4 节的全 mask 规则输出全零向量，不执行除法。

> [!note] 在线 Softmax 的不变量
> 处理任意数量的 Key/Value 块后，$l=\sum_j\exp(s_j-m)$，且 $\mathbf{o}=\sum_j\exp(s_j-m)\mathbf v_j$，其中 $m=\max_j s_j$。读入新块而最大值变大时，旧的 $l$ 与 $\mathbf{o}$ 必须乘以 $\exp(m-m_{\mathrm{new}})$ 后才能与新块相加。这个重标定步骤是在线算法数值等价于整行 Softmax 的关键，不能为了少一次向量乘而省略。

短序列的分数 tile 能放入 L1BUF 时，软件可在完成数据整理后提交 BMM 与 `COMPLEX_SOFTMAX`；该序列不覆盖因果 mask 或在线块式 Softmax。长上下文 Prefill 的 Attention 分块、在线统计更新和 Value 加权不由专用流水处理，应在 CPU/Runtime 侧组织可支持的子任务或保留在 CPU 执行。

### 5.3 Decoder 与 KV Cache

生成第 $t$ 个 token 时，本次 Query 只含一个或少量 token，Key/Value 来自 $0,\ldots,t$ 已保存的缓存。主要耗时来自：

1. 当前 token 的 QKV、FFN 小矩阵乘；
2. 大量 KV Cache 顺序读取；
3. 当前 K/V 的追加写入；
4. 小 Batch Size 任务的低启动开销。

软件选择 KV 块大小和块表，DMA 根据多维描述符搬运数据，硬件不解析页管理策略。KV 数据按以下规则排列：

- 将相邻时间步的 K/V 放在连续存储区域；
- 按若干 token 为一块，便于预取；
- 将当前层常用 KV 块保留在 L1BUF；
- 使用 Grouped-Query Attention 或 Multi-Query Attention 时复用更少的 K/V 头，降低读取量。

对第 $\ell$ 层、已生成到位置 $t$ 的 Decoder，可将缓存的逻辑形状写为：

$$
\mathcal K^{(\ell)}_{0:t},\mathcal V^{(\ell)}_{0:t}
\in\mathbb R^{B\times h_{\mathrm{kv}}\times(t+1)\times D},
$$

$$
\mathcal K^{(\ell)}_{0:t}
=\operatorname{append}\!\left(\mathcal K^{(\ell)}_{0:t-1},K_t^{(\ell)}\right),
\qquad
\mathcal V^{(\ell)}_{0:t}
=\operatorname{append}\!\left(\mathcal V^{(\ell)}_{0:t-1},V_t^{(\ell)}\right).
$$

若每个缓存元素占 `elem_bytes` 字节，则单层、单个生成步骤仅读取已保存 K 和 V 的最低数据量为：

$$
\operatorname{KVReadBytes}_{\mathrm{layer,token}}
=2B\,h_{\mathrm{kv}}(t+1)D\cdot\operatorname{elem\_bytes}.
$$

系数 $2$ 分别对应 K 和 V。该式未计入块表、对齐填充、本轮 K/V 追加写入和重复读取，因此性能评估中的 DMA 字节数不应低于此值；若高出较多，应检查 tile 重复搬运和布局转换。

> [!note] KV Cache 的逻辑形状与物理布局
> $h_{\mathrm{kv}}$ 是 Key/Value 头数；在普通多头注意力中它等于 Query 头数 $h$，而在 GQA/MQA 中通常满足 $h_{\mathrm{kv}}<h$。上式只定义逻辑顺序，物理上可以采用 `[layer][block][head][token][D]`、分页块表或其他布局。只要 Runtime 能把逻辑下标 $(\ell,b,\text{head},t)$ 换算成 DMA 描述符中的地址和 stride，NPU 就不需要把页表策略硬编码到 RTL。

### 5.4 位置编码的软件处理

Rotary Position Embedding 对二维元素对做旋转：

$$
\begin{bmatrix}
x'_{2i}\\
x'_{2i+1}
\end{bmatrix}
=
\begin{bmatrix}
\cos\theta_i & -\sin\theta_i\\
\sin\theta_i & \cos\theta_i
\end{bmatrix}
\begin{bmatrix}
x_{2i}\\
x_{2i+1}
\end{bmatrix}.
$$

其中 $i=0,\ldots,D/2-1$ 是特征对编号，$x_{2i}$ 和 $x_{2i+1}$ 是单个注意力头中相邻的两个输入元素，$\theta_i$ 是该 token 位置和该特征对使用的旋转角度，$\cos\theta_i$、$\sin\theta_i$ 是对应的余弦和正弦值，带撇号的 $x'$ 表示旋转后的输出。这个 $2\times2$ 矩阵只做四次乘法和两次加减法。

NPU 通过 `COMPLEX_ROPE` 执行 Qwen split-half 位置旋转。模型编译器把当前位置和频率对应的正余弦预先量化为 signed Q1.15 表，CPU/Runtime 只搬运表并提交静态命令；四个乘积、蝶形加减、最近偶数舍入和 INT16 饱和均由 Complex 流水完成。

> [!note] RoPE 的应用对象
> RoPE 通常应用于 $Q$ 和 $K$，而不是 $V$。旋转角度依赖 token 位置与频率索引；模型编译器生成表项，Runtime 按位置选择静态表并提交 NPU 命令。

---

## 6. LSTM、GRU 与 RNN 的专门优化

> [!important] 设计约束
> NPU 没有四门融合状态机、状态寄存器文件、时间循环计数器、`STATE_LOAD`、`STATE_STORE` 或 `RECURRENT_DESC`。本章的门拼接公式可用于编译器把权重和输入组织成 Matrix 任务；每个时间步的依赖、状态地址更新、有效长度、双向顺序和未由 Integer Vector/Complex 支持的计算，均由 CPU/Runtime 展开和管理。L1BUF 是共享本地存储，不提供循环状态专用区。

### 6.1 四门融合

不要为输入项与循环项分别启动八次小 GEMM。应将输入和隐藏状态拼接，并将四个门的权重拼接：

$$
\begin{aligned}
\mathbf z_t
&=[x_t\mid h_{t-1}]
  [W_i\mid W_f\mid W_g\mid W_o]
  +[b_i\mid b_f\mid b_g\mid b_o] \\
&=[\mathbf z_{i,t}\mid\mathbf z_{f,t}\mid
   \mathbf z_{g,t}\mid\mathbf z_{o,t}].
\end{aligned}
$$

这里 $W_i,W_f,W_g,W_o$ 分别是四个门的完整拼接权重，每个矩阵有 $I+H$ 行、$H$ 列。例如 $W_i$ 的前 $I$ 行对应 $W_{xi}$，后 $H$ 行对应 $W_{hi}$。竖线 $\mid$ 表示沿输出特征维拼接。

$b_i,b_f,b_g,b_o\in\mathbb R^H$，拼接后的 bias 为 $b_{\mathrm{lstm}}\in\mathbb R^{4H}$。GEMM 输出为 $[B,4H]$ 时，同一组 $4H$ 个 bias 加到全部 $B$ 行；切成四门后，每一门取得其中连续的 $H$ 个元素。

随后在同一个 Vector 任务中完成：

$$
\begin{aligned}
i_t&=\sigma(\mathbf z_{i,t}), &
f_t&=\sigma(\mathbf z_{f,t}), &
g_t&=\tanh(\mathbf z_{g,t}), &
o_t&=\sigma(\mathbf z_{o,t}), \\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t, &
h_t&=o_t\odot\tanh(c_t).
\end{aligned}
$$

四门拼接把八个小矩阵任务合成一个输出宽度为 $4H$ 的 GEMM，减少命令和 DMA 任务数量；更宽的输出 tile 也能提高 Matrix 阵列的 lane 占用率。

> [!note] 四门融合的最小中间状态
> Matrix 的输出 $\mathbf z_t\in\mathbb R^{B\times4H}$ 直接写入 L1BUF 或 Vector 输入寄存器，再按连续的 $H$ 元素区间读取四个门。若先完整回写 DDR 再由 Vector 读回，每个时间步会额外产生一次 $4BH$ 元素的写入和一次同等大小的读取。

### 6.2 状态驻留

$h_t$ 和 $c_t$ 在下一时间步立刻使用。状态保存顺序如下：

1. Vector 寄存器或专用状态寄存器；
2. L1BUF 的固定状态区；
3. 仅在序列块切换或任务结束时回写 DDR。

当完整状态能放入 L1BUF 时，只在序列块切换、上下文切换或任务结束时写回 DDR。若状态大于 L1BUF 状态区，则完整状态保存在共享 L2/SLC；没有该层级时只能保存在 DDR。Matrix 按输出 Feature 分块计算，每个状态块在本时间步最后一次读取完成前留在 L1BUF，随后写回其上一级存储。性能模型必须计入这种逐时间步状态搬运，不能假定分块后仍可让全部状态常驻 L1BUF。

权重是否能驻留必须按字节计算。INT8 LSTM 的融合权重占：

$$
(I+H)\times4H\ \text{bytes}.
$$

当 $I=H=1024$ 时，该权重为 $8\ \text{MiB}$，通常大于 L1BUF。此时
编译器按 $K$、$N$ tile 分块，DMA 在当前 tile 计算期间预取下一 tile；若
芯片有共享 L2/SLC，则把完整层权重保存在该层级，不能在设计说明中默认全部
权重常驻 L1BUF。

### 6.3 时间维调度

LSTM 的 $h_t,c_t$ 依赖前一时刻，不能跨时间步完全并行。调度器应：

- 沿时间步顺序发射门控 GEMM 与 Vector 状态更新；
- 在当前步 Vector 处理时预取下一步 $x_{t+1}$ 与权重 tile；
- 在 Batch维度、隐藏特征和输出 Channel 上并行；
- 对多层 LSTM，当前层输出直接写入下一层输入缓冲；
- 对双向 LSTM，将正向与反向作为独立任务，并由软件根据依赖和执行单元可用条件安排发射次序。

### 6.4 RNN 的递推加速

普通 RNN 每个时间步只需“矩阵乘 + bias + 激活”。硬件按以下顺序执行：

$$
\underbrace{[x_t\mid h_{t-1}]W_{\mathrm{rnn}}+b_{\mathrm{rnn}}}_{\text{Matrix: affine result}}
\;\xrightarrow{\ \text{Vector: }\psi\ }
h_t,
\qquad
\psi\in\{\tanh,\operatorname{ReLU}\}.
$$

其中 $h_t$ 应直接写入软件分配的 L1BUF 状态地址，而非默认回写 DDR。这个数据依赖使下一时间步必须等待当前 $h_t$ 完成；但同一时间步中的 Batch 行和输出特征仍可由 Matrix 并行计算。

$b_{\mathrm{rnn}}\in\mathbb R^H$。对输出 $[B,H]$，第 $j$ 个 bias 加到全部 Batch 行的第 $j$ 个输出 Feature 上。

RNN 的输入和状态可拼接为一个长度 $I+H$ 的向量，因此硬件只需一条小 GEMM 指令和一条 Vector 激活指令。关键设计要求如下：

| 设计项 | 要求 | 原因 |
| --- | --- | --- |
| 小 M 维 GEMM | 接受 Batch Size 较小、$M$ 较小的矩阵乘 | 单序列推理时 Batch Size 常为 1 |
| 状态寄存器或 L1BUF 状态区 | 保存 $h_t$ | 避免每一个时间步访问 DDR |
| Tanh / ReLU | 按描述符选择 | PyTorch RNN 可选两种激活 |
| 时间循环计数 | 重复发射 $T$ 次或由任务列表展开 | 每一步都依赖前一步的 $h_t$ |
| 双向模式 | 前向、反向两个独立任务 | 两个方向不共享时间状态 |

普通 RNN 的硬件重点不是增加新的计算阵列，而是提高小矩阵 GEMM 的利用率和减少短任务调度开销。

### 6.5 GRU 的三门加速

GRU 的时间依赖和 LSTM 相同，但只维护一个状态 $h_t$。它的每个时间步可拆为如下硬件任务：

$$
\begin{aligned}
\mathbf R_x&=x_t[W_{xr}\mid W_{xz}\mid W_{xn}]
             +[b_{xr}\mid b_{xz}\mid b_{xn}], \\
\mathbf R_h&=h_{t-1}[W_{hr}\mid W_{hz}\mid W_{hn}]
             +[b_{hr}\mid b_{hz}\mid b_{hn}], \\
r_t&=\sigma(\mathbf R_{x,r}+\mathbf R_{h,r}),
\qquad
z_t=\sigma(\mathbf R_{x,z}+\mathbf R_{h,z}), \\
n_t&=\tanh\!\left(\mathbf R_{x,n}+r_t\odot\mathbf R_{h,n}\right), \\
h_t&=(1-z_t)\odot n_t+z_t\odot h_{t-1}.
\end{aligned}
$$

这里 $\mathbf R_{x,*}$ 与 $\mathbf R_{h,*}$ 是各自拼接 GEMM 的三段输出，形状都为 $(B,H)$。两条 GEMM 按 Matrix 资源可用次序发射；两条结果都完成后，Vector 先得到 $r_t,z_t$，再计算候选状态 $n_t$ 和新状态 $h_t$。

输入侧与状态侧矩阵乘都可将三个输出通道拼接，因此每个时间步通常是两次大一些的 GEMM，而不是六次小 GEMM。候选状态中的 reset 逐元素乘必须放在第二个 GEMM 的结果之后，以保持 PyTorch GRU 的计算顺序。

PyTorch 通常分别保存输入侧 bias 和状态侧 bias。对 $r_t,z_t$，两侧 bias 可以在 Vector 加法时一起加入；对候选状态 $n_t$，状态侧 bias $b_{hn}$ 必须和状态侧矩阵乘结果一起先乘 $r_t$，而输入侧 bias $b_{xn}$ 在 Tanh 前直接相加。因此候选门的两组 bias 不应过早合并。

若沿门维拼接，PyTorch 的输入侧与状态侧 bias 各为 $\mathbb R^{3H}$；六个单门 bias 各为 $\mathbb R^H$。Keras 在 `reset_after=True` 且启用 bias 时常把两组 bias 保存为 shape $[2,3H]$。导入器应按框架权重格式读取，不能仅依据元素总数判断两组 bias 的位置。

> [!warning] GRU 的 reset 位置存在两种计算规则
> 本节采用 PyTorch GRU 的计算次序：$r_t$ 作用在隐藏侧仿射结果 $\mathbf R_{h,n}$ 上。Keras 的 `reset_after=True` 也把 reset 放在隐藏侧矩阵乘之后，但 bias 的保存形式由 `use_bias` 和框架权重格式共同决定。另一种定义先计算 $r_t\odot h_{t-1}$，再执行候选门隐藏侧矩阵乘；两种次序在一般情况下不等价。模型导入器必须把 `gru_reset_mode`、门顺序和两组 bias 的位置写入图或描述符，不能只根据算子名“GRU”选择固定任务序列。

| GRU 阶段 | 输入 | 输出 | 硬件重点 |
| --- | --- | --- | --- |
| 输入侧仿射计算 | $x_t$、三组输入权重 | 三组长度为 $H$ 的向量 | Matrix 输出通道拼接 |
| 状态侧仿射计算 | $h_{t-1}$、三组状态权重 | 三组长度为 $H$ 的向量 | Matrix 输出通道拼接 |
| reset / update 门 | 两组输入侧和状态侧结果 | $r_t,z_t$ | Vector 加法、Sigmoid |
| 候选状态 | 输入侧候选结果、状态侧候选结果、$r_t$ | $n_t$ | Vector 逐元素乘、加法、Tanh |
| 状态更新 | $z_t,n_t,h_{t-1}$ | $h_t$ | Vector 两次乘法加一次加法 |

GRU 比 LSTM 少一个状态 $c_t$ 和一组门；它仍需调用 Sigmoid、Tanh，并在相邻时间步之间保存 $h_t$。

### 6.6 循环层共用的状态存储与调度

RNN、GRU 和 LSTM 共用时间步计数器、状态地址寄存器、事件调度器和 L1BUF 状态区：

PyTorch 普通 RNN 的输入权重 shape 为 $[H,I]$，GRU 的输入权重 shape 为 $[3H,I]$；对应状态权重为 $[H,H]$ 与 $[3H,H]$。本文把权重写在行向量右侧，因此导入器需要转置，并在 GRU 中同时处理门顺序。物理 shape 相同的 $[H,H]$ 转置前后数值位置仍不同，不能因为 shape 未变化而省略转置。

| 比较项 | RNN | GRU | LSTM |
| --- | --- | --- | --- |
| 需要保存的状态 | $h_t$ | $h_t$ | $h_t,c_t$ |
| 每时间步门数 | 无门 | 3 | 4 |
| Matrix 主计算 | 1 次拼接 GEMM | 输入侧 1 次 + 状态侧 1 次拼接 GEMM | 1 次四门拼接 GEMM |
| Vector 特殊函数 | Tanh 或 ReLU | 2 次 Sigmoid + 1 次 Tanh | 3 次 Sigmoid + 1 次 Tanh |
| 时间维并行 | 不能完全并行 | 不能完全并行 | 不能完全并行 |

调度器和状态区应包含：

1. 时间步计数器和状态地址寄存器；
2. Matrix、Vector、DMA 三类任务的事件依赖；
3. 状态驻留策略：寄存器优先，其次 L1BUF，最后才写 DDR；
4. 多层循环网络的层间直连缓冲；
5. 双向网络的两个方向独立发射；
6. 变长序列的有效长度信息，由软件生成每个样本的有效时间范围。

对 Batch 中第 $b$ 个样本，令有效长度为 $L_b$。软件展开循环任务时采用以下计算规则：

- 当 $t<L_b$ 时，正常计算并更新状态；
- 当 $t\ge L_b$ 时，$h_t$ 与 $c_t$ 保持最后一个有效时间步的值，序列输出位置写 $0$；
- 最终状态取 $t=L_b-1$ 的状态；若 $L_b=0$，最终状态等于初始状态；
- 反向任务从 $L_b-1$ 读取到 $0$，而不是从 Batch 补齐后的最大长度末端开始。

状态更新和序列输出必须使用同一个有效样本 mask，避免无效时间步改写最终状态。

双向层的正向与反向状态互不读取。PyTorch 默认把两个方向的序列输出沿最后一个 Feature 维拼接，因此单向输出 $[B,T,H]$ 变为 $[B,T,2H]$；最终隐藏状态则按“层、方向、Batch、Feature”保存。若目标图要求相加而非拼接，编译器在两个方向都完成后发射 `VECTOR_ADD`，循环调度器本身不改变组合方式。

### 6.7 投影 LSTM 与 peephole LSTM

标准 LSTM 不包含 projection 或 peephole。基础指令也可表达以下两种变体：

- 投影 LSTM 的 cell 宽度为 $H$，对外隐藏宽度为 $P$。门控 GEMM 的权重 shape 为 $(I+P)\times4H$，先得到长度为 $H$ 的未投影隐藏值，再乘 $W_{\mathrm{proj}}\in\mathbb R^{H\times P}$ 得到 $h_t\in\mathbb R^P$。
- peephole LSTM 在部分门的仿射结果中加入 $c_{t-1}$ 或 $c_t$ 与长度为 $H$ 的 peephole 权重逐元素乘。Vector 执行这些乘加，Matrix 仍执行门控 GEMM。

投影 LSTM 与 peephole LSTM 没有宏任务。软件必须把投影矩阵和逐元素 peephole 项组织为独立的 Matrix、Vector 或 Complex 任务，不能按标准 LSTM 宏任务发射。

---

## 7. 软硬件职责划分

> [!important] 接口判定原则
> “NPU 动作”一栏只适用于本文件规定的有效操作码和 Task Context。形状解析、门顺序、任意 stride、循环模板、KV 块表、动态内存、掩码生成与性能分析由编译器、Runtime 或 CPU 负责；NPU 不从模型名称推断这些规则。

### 7.1 决策方法

一个工作是否进入硬件，由三个问题决定：

1. 数值步骤是否固定，并且在目标模型中高频出现；
2. shape、stride、数据格式和 mask 是否能由有限字段完整描述；
3. 硬件执行后是否能减少命令启动周期、DDR 字节数或 CPU 参与次数。

三个问题都回答“是”时，将工作放入 Matrix、Vector/Statistics/SFU 或 DMA。若它需要图搜索、动态内存分配、字符串处理、采样策略或模型专有控制流，则由编译器、Runtime 或 CPU 处理。

### 7.2 详细分工

| 工作项 | 编译器 / Runtime / CPU 动作 | NPU 动作 | 说明 |
| --- | --- | --- | --- |
| 模型导入与图优化 | 解析并优化 ONNX、PyTorch 导出图或其他中间表示 | 无操作 | 模型文件不进入 NPU |
| 算子拆分与融合选择 | 选择 QKV 拼接、FFN 激活和任务组合 | 执行描述符指定的后处理 | 融合种类不写入固定状态机 |
| tile 大小选择 | 根据 shape 和 SRAM 容量选择 | 执行给定 tile | 尾块由 mask 标记有效元素 |
| 指令与 CMD 生成 | 生成任务、字段与 Event | 译码并发射 | 新增模型主要修改编译器的任务拆分规则，不修改既定 CMD 格式 |
| GEMM、BMM | 下发任务 | Matrix 执行 | 线性层与注意力矩阵乘 |
| Norm、Softmax、激活 | 下发任务 | Vector/Statistics/SFU 执行 | 沿指定维度求和或求最大值、函数近似与逐元素运算 |
| 循环层权重整理 | 按门顺序和物理布局保存权重 | 读取指定地址 | RNN、GRU、LSTM 的门数和次序不同 |
| 循环层时间步控制 | 给出层数、方向、每个样本的有效长度和初始状态 | 检查事件并更新状态槽 | 每一步读取前一步的状态 |
| RNN/GRU/LSTM 门控计算 | 下发描述符 | Matrix 计算仿射项，Vector 计算门与状态 | GRU 描述符必须给出 reset 计算规则 |
| 隐藏状态和记忆状态保存 | 分配状态区 | 执行片上读写与最终回写 | RNN/GRU 保存 $h_t$，LSTM 还保存 $c_t$ |
| 张量布局转换 | 选择方式 | DMA / Vector 执行 | 简单转置和搬运优先 DMA |
| KV Cache 地址管理 | 分配块表和容量 | 按地址与 stride 读写 | NPU 不解析页管理策略 |
| KV Cache 数据搬运 | 下发描述符 | DMA 预取、追加和回写 | 块大小由软件给出 |
| mask 生成 | 生成参数或显式 mask | 读取 mask 或按位置比较 | 因果 mask 可由 Query/Key 位置比较得到 |
| Top-k、Top-p、采样 | 执行完整算法 | 可执行比较、选择和局部排序 | 第一版不设置专用模块 |
| tokenizer | 执行文本编码和解码 | 无操作 | 字符串与词表控制分支多 |
| 性能计数与异常 | 读取并分析 | 写入计数器、状态寄存器或中断 | 定位空闲周期、地址错误和超时 |

### 7.3 采用通用基础指令的原因

硬件提供 Matrix、Integer Vector、Complex、DMA、Control 和 L1BUF，编译器把模型拆成这些任务。LayerNorm/RMSNorm、MHA/GQA、位置编码、FFN 激活或 KV Cache 布局发生变化时，软件只可调整由既定操作码支持的任务序列和 CMD 位域；没有对应操作码的模型步骤不能下发。

---

## 8. 数据格式、精度与误差控制

> [!note] 数值接口
> 软件可见的数据格式编码仍只有 INT8、INT16、INT32；FP32_ADD、FP32_SUM 和 FP32_MAC 约定使用 INT32 容器保存 binary32 位型。DMA 只按 raw 32-bit 搬运这些位型，Matrix 和 Integer Vector 不解释其浮点含义。近似方法、舍入和饱和由硬件固定，不存在 `approx_mode`、Vector 浮点转换或由软件选择的近似档位。

### 8.1 数据格式与累加格式

| 数据类型 | 用途 | 设计原因 |
| --- | --- | --- |
| INT8 | 常规激活、权重和状态 | 数据处理简单，适合作为主要格式 |
| INT16 | 需要更细数值间隔的输入、权重、中间张量或输出 | 每个元素占两个字节，避免过早缩小数值范围 |
| INT32 | GEMM/BMM 累加、bias 和部分和 | 避免乘累加过早截断 |
| FP32 | Complex 内部激活函数、Softmax 和 Norm 临时值，以及 INT32 容器中的显式 binary32 位型 | 复合函数通过 `INT→FP32→INT` 完成；FP32_ADD、FP32_SUM、FP32_MAC 直接读写原始位型，CPU 不执行浮点算术 |

Matrix 数据通路采用 INT8/INT16 输入和 INT32 写回。Direct Matrix Array 使用 signed48 局部和，Scalar Matrix 使用 signed64 局部累加；两者在写回前按各自的格式化规则处理。Complex Math Engine 可把整数张量转为 FP32 后再写回整数，也可通过 INT32 容器直接读写显式 binary32 位型。

### 8.2 特殊函数近似

Complex Math Engine 支持 Exp、Sigmoid、Tanh、GELU、SiLU、Softmax 与 Norm 所需的内部 FP32 运算。倒数、倒数平方根不是独立指令，硬件也不向软件暴露查找表大小、运算轮数或近似档位。软件必须按命令、输入格式和输出格式遵守规定的函数输入范围、误差上限和整数写回规则，不得写入不存在的 CMD 字段。

> [!note] 近似误差应按算子和端到端两层验收
> 对规定值 $y$ 与 NPU 输出 $\hat y$，误差以绝对误差 $|\hat y-y|$、相对误差 $|\hat y-y|/\max(|y|,\delta)$、最大误差和均方误差描述。$\delta>0$ 用于避免 $y$ 接近 $0$ 时相对误差失去意义。Softmax、Norm 与循环状态更新还必须满足长序列一致性要求，防止单步近似误差在反复递推后累积为明显偏差。

### 8.3 累加精度

- Direct Matrix Array：INT8 或 INT16 乘法结果在 signed48 局部和中累加，最终显式饱和为 INT32。
- Scalar Matrix：乘法结果符号扩展后在 signed64 局部累加，按指令流程写回 INT32 或指定整数格式。
- LayerNorm/RMSNorm：整数输入在 Complex Math Engine 内转为 FP32，平方和与
  均值使用内部 FP32 临时值。
- Softmax：最大值、分母和倒数使用 FP32 或等效精度。
- LSTM：$c_t$ 在长序列上可能积累误差，状态更新应避免过早截断。
- GRU、RNN：$h_t$ 会沿时间步反复使用，状态保存和激活结果也应避免过早截断。

---

## 9. 指令集与描述符

本节定义软件可提交的 128-bit CMD、片上生成的 Task Context，以及任务的执行与完成规则。CMD 是唯一的软件任务接口：软件不提供外部描述符地址、可变长微码、SREG/VREG 或模型专用宏命令。

### 9.1 指令集合与设计限制

| opcode | 指令类别 | 有效操作 | 主要限制 |
| ---: | --- | --- | --- |
| 0～4 | Control | `NOP`、`EVENT_SIGNAL`、`EVENT_REARM`、`EVENT_JOIN`、`GLOBAL_FENCE` | 只操作任务和 Event 状态，不读写模型张量 |
| 5～11、45 | DMA | `DMA_COPY_1D`、`DMA_COPY_ND`、`DMA_FILL`、`DMA_TRANSPOSE_2D`、`DMA_PACK`、`DMA_SPLIT`、`DMA_GATHER_ND`、`DMA_SCATTER_ND` | Gather 从 DDR 读取固定记录，Scatter 按 L1 索引写回 DDR；其他 ND 访问由编译器拆分 |
| 12～15、33、34 | Matrix | `GEMM`、`BMM`、`GEMM_ACCUM`、`GEMM_ZERO`、`GEMM_ZERO_LOCAL`、`GEMM_ACCUM_HOLD` | 公开 Matrix 操作走 Scalar 路径，输入只接受 INT8/INT16 |
| 16～25 | Integer Vector | ADD、SUB、MUL、FMA、MAX、MIN、CMP、SELECT、CLAMP、RELU | 不提供通用浮点、倒数或逐维 Reduce 指令 |
| 26～32、36～43、47 | Complex | ACT、SOFTMAX、NORM、ROPE、STAT、I2F、ADD_RESCALE、MUL_RESCALE、REQUANTIZE、FP32_ADD、FP32_SUM、FP32_MAC、FP32_REQUANTIZE、ARGMAX、FP32_REDUCE_MAC、MIXED_FMA | 常规张量为整数；I2F 把 signed Q INT16/INT32 转为同宽浮点位型；MIXED_FMA 支持 INT32/binary32×2 或 INT16/binary16×8，并可隐式转换定点输入/输出；FP32_REQUANTIZE 生成定点输出；RoPE 使用 INT16 与静态 Q1.15 系数；因果 Softmax 返回 `BAD_DESC` |
| 35 | Direct Matrix | `DIRECT_GEMM` | M/N 固定为 16，K 为 1～16384，A/B 为 INT8/INT16、C 为 INT32；可选择载入旧 C 后续算 |
| 44 | Control | `SET_WEIGHT_WINDOW` | 有序切换 16 MiB 权重窗口；切换前后形成程序屏障 |
| 46 | Control | `SET_KV_WINDOW` | 有序切换 16 MiB KV 窗口；切换前后形成程序屏障 |
| 48～63 | 保留 | — | 返回 `ILLEGAL_OPCODE`，不得发起数据访问 |

指令选择执行部分，而非选择模型类型。QKV、FFN、循环门控、残差、Norm、Softmax 和 RoPE 由编译器在上述操作的约束内拆分。固定记录宽度的 Gather/Scatter 已可提交；专用 Attention、硬件循环模板和通用 KV 块表解析仍没有对应指令。

### 9.2 指令执行模型

每条 CMD 固定为 128 bit。CPU 向固定 CMD FIFO 地址发送低 64 bit，再发送高 64 bit；合法 burst 为 2～16 个 64-bit beat 的 FIXED burst，一次可提交 1～8 条命令。Command Fetch Engine 收到低 beat 后最多等待 32 个周期；高 beat 未按时到达、先后次序错误或 AXI 属性不符合要求时，接收失败且不会创建任务。

CMD 的公共位域见第 9.10 节。Task Scheduler 接收完整 CMD 后检查 opcode、数据格式、保留位、地址引用、Event 用法和操作专有字段，并把通过检查的命令写入 8 项任务表。任务等待 Event、资源和前序任务条件满足后才可发射；调度器每周期最多选择一项任务，生成仅在 NPU 内部使用的 2048-bit Task Context。DMA、Matrix/Vector 和 Complex 接收 Task Context 后执行，完成信息经调度器保存为任务终态。

> [!note] 命令粒度与软件职责
> CMD 对应一次受限的 DMA、Matrix、Integer Vector、Complex 或 Control 操作，而不是一个标量运算或模型层。软件负责把模型算子展开为命令序列、分配 L1BUF 地址、安排 Event 依赖和读取终态；NPU 不读取外部描述符块，也不从模型名称推导任务顺序。

### 9.3 地址空间与数据对象

| 对象 | 设计规定 | 软件约束 |
| --- | --- | --- |
| 全局地址 | DMA 通过 MIF 使用 48-bit 全局字节地址访问外部 AXI4 存储器 | 软件分配输入、权重和输出，DMA 命令中的地址引用由提交时的基址扩展 |
| L1 地址 | L1BUF 使用 20-bit 本地字节地址，容量 1 MiB | 软件分配所有活跃 tile、部分和和中间结果；访问必须满足操作的对齐与范围检查 |
| 地址引用 | `AREF28` 与 `LREF14/LREF12` 是 CMD 操作专有位域中的紧凑地址引用 | 驱动提供命令使用的基址配置；软件不能把外部描述符地址写入 CMD |
| Event Table | 255 项 Event，ID 为 0～254；`8'hff` 表示无 Event | 提交时由调度器锁存当前 4-bit 代次，软件通过 REARM 才能复用已终态 Event |
| Task Context | 2048-bit 片上展开信息 | 由解码器从 CMD、基址快照和检查结果生成；软件不可访问或保存该对象 |
| 模型张量 | INT8、INT16、INT32 | L1BUF、DMA、Matrix 与 Integer Vector 不接受 FP32 软件张量；FP32 仅在 Complex 内部使用 |

L1BUF 是共享片上存储，不设置固定 State、SREG 或 VREG 区。循环状态、Softmax 中间结果与普通中间张量均由软件分配 L1 地址并通过命令依赖保护。DMA 是唯一访问全局地址空间的执行单元；Matrix、Integer Vector 和 Complex 均只访问 L1BUF。

### 9.4 公共字段、完成规则和精度控制

所有 CMD 使用以下公共位域：

| CMD 位域 | 字段 | 有效条件与作用 |
| ---: | --- | --- |
| `[127:122]` | `opcode` | 选择操作；不支持或保留值返回 `ILLEGAL_OPCODE` |
| `[121:112]` | `command_id` | 在尚未 ACK 的任务与 CFE 接收队列中必须唯一 |
| `[111:104]`、`[103:96]` | `wait0`、`wait1` | 有效 Event ID 为 0～254；`8'hff` 表示字段不用 |
| `[95:88]` | `signal` | 任务进入终态后发布对应 Event；`8'hff` 表示不发布 |
| `[87]`、`[86]` | `irq_success`、`irq_error` | 请求成功或错误中断 |
| `[85]` | `strict_numeric` | 任务表保存该位，但该位不改变 Complex 或整数执行单元的数值处理 |
| `[84]` | `ordered` | 要求该任务作为顺序点处理 |
| `[83:82]` | `timeout_class` | 任务表保存该字段，但硬件不提供按任务类别计时；停滞检查由 WDT 负责 |
| `[81:80]` | `dtype` | 公共数据格式；0 保留、1=INT8、2=INT32、3=INT16 |
| `[79:0]` | 操作专有位域 | 由 opcode 解释；未使用位必须为 0 |

任务接收时，Task Scheduler 将两个等待 Event 与信号 Event 的当前代次保存在任务表。普通任务只有在全部有效等待 Event 均成功、前序任务已终态、目标执行单元可接收且资源条件满足时才变为可发射；任一有效依赖失败则任务以 `DEPENDENCY_FAILED` 终态结束。`EVENT_JOIN(join_mode=1)` 是例外：任一等待 Event 成功即可继续，只有全部有效等待 Event 都失败时才返回 `DEPENDENCY_FAILED`。已进入终态的任务继续占用任务槽和 `command_id`，直到 QUERY 的 ACK 操作释放该任务槽。

模型张量使用有符号 INT8、INT16 和 INT32。Matrix 输入 A/B 只接受 INT8 或 INT16：Direct Matrix Array 以 signed48 维护局部和，最终显式饱和为 INT32；Scalar Matrix 的局部累加使用 signed64，并按 Matrix 指令规定写回。Matrix 计算不使用非零 zero point。Complex 将整数转换为内部 FP32 完成计算，再根据目标格式饱和为整数。软件不能把 FP32 张量、任意 scale 数组或近似模式作为通用 CMD 字段提交。

运行阶段的错误使用 `BAD_DESC`、`BAD_SHAPE`、`ADDR_FAULT`、`ADDR_OVERLAP`、`DTYPE_UNSUPPORTED`、`BUS_SLVERR`、`TIMEOUT` 等终态报告。接收阶段发现的 opcode、数据格式和保留位错误不创建任务；执行阶段的 L1BUF、DMA 或 MIF 返回错误由执行单元回报。软件在重用 `command_id`、Event 或 L1BUF 区域前，必须完成相应的依赖、FENCE 或 QUERY/ACK 流程。

### 9.5 DMA 与布局转换指令

DMA 在全局地址空间与 L1BUF 之间搬运数据；它是唯一能够经 MIF 发起 AXI4 主设备访问的执行单元。DMA Controller 一次只维持一项未完成存储请求，MIF 同样一次只处理一项外部 AXI 事务。公开指令的读请求为 1～8 个 64-bit beat，写请求为一个 64-bit beat；MIF 内部接口保留 1～16 beat 的表示范围。

| 指令 | 操作专有字段 | 规定行为与检查 |
| --- | --- | --- |
| `DMA_COPY_1D` | 源/目的 `AREF28`、20-bit 元素数、目标格式 | 连续元素复制。元素数为 1～1048575；源格式来自 CMD `dtype`，格式加宽时符号扩展，缩窄时饱和 |
| `DMA_COPY_ND` | 与 COPY 1D 相同 | 复制连续元素范围；不含 rank、shape、stride 或循环字段 |
| `DMA_FILL` | 目的 `AREF28`、20-bit 元素数、32-bit 立即数 | 将立即数的低 8/16/32 bit 按目标格式连续写入 L1BUF |
| `DMA_TRANSPOSE_2D` | 源/目的 `AREF28`、rows、columns、目标格式 | 转置连续行优先二维数组；rows/columns 为 1～255，源和目的格式必须相同 |
| `DMA_PACK` | 源/目的 `AREF28`、段数、段字节数、段间隔 | 从等间隔源区取段并连续写入目的区 |
| `DMA_SPLIT` | 与 PACK 相同 | 从连续源区读段并写到等间隔目的区 |
| `DMA_GATHER_ND` | 全局源 `AREF28`、L1 索引/目标 `LREF16`、块数、每块字节数 | 按 L1 UINT32 索引从 DDR 读取固定大小记录并连续写入 L1 |

软件将任意 rank/stride 的张量访问展开为连续 COPY、二维转置或 PACK/SPLIT 序列，并显式建立这些命令与消费者之间的 Event 依赖。`DMA_GATHER_ND` 支持每条指令 1～256 个 UINT32 索引和 1～4096 byte 固定记录，可用于预量化 Embedding 查表；记录内部按原始字节复制，不执行 dtype 转换。任意形状索引和 KV 块表的布局解释仍由编译器展开。DMA 不提供广播或 Cache hint。

> [!warning] 地址范围和重叠
> DMA 在发起读写前检查全局和 L1 地址范围。源与目的地址范围重叠时，任务以 `ADDR_OVERLAP` 结束，不修改目标数据。软件需要重叠复制时必须使用临时 L1BUF 或全局缓冲。L1BUF 的 bank 冲突通过握手反压处理，任务不得依靠固定的 bank 服务周期安排后续访问。

### 9.6 Matrix 指令与 Matrix Engine

Matrix/Vector Engine 对 Matrix 任务在 Direct Matrix Array 与 Scalar Matrix 之间选择执行路径。`DIRECT_GEMM` 使用四个物理 PE 覆盖最多 16×16 逻辑输出；当前 Direct 数据类型与 K 上限由 geometry 检查约束。兼容 Scalar Matrix 使用 `array_uop` 复用同一 PE 阵列，Vector MUL/FMA 也经共享请求口使用该阵列。Direct、Scalar Matrix 与 Vector 乘法不能在同一拍各自独立发射；Vector 轻量 ALU 不占共享乘法阵列。

| 指令 | 关键字段和数据排布 | 规定行为 |
| --- | --- | --- |
| `GEMM` | A/B/C 的 `LREF14`、bias 的 `LREF12`、M/N/K、C 格式、右移位；A 为连续行优先，B 为 `KT=16`、`NT=8` tile 排布 | Scalar Matrix 计算；A/B 为 INT8 或 INT16，可加 INT32 bias |
| `BMM` | A/B/C 的 `LREF14`、batch、M/N/K、C 格式、右移位 | Scalar Matrix 对连续保存的多组矩阵依次计算；不含 bias |
| `GEMM_ACCUM` | 与 GEMM 相同，但 C=INT32、bias=0、右移位=0 | 把新乘加结果加入 L1 中已有 INT32 C |
| `GEMM_ZERO` | C 的 `LREF14`、M/N | 将 L1 中的 `[M][N]` INT32 C 区清零 |
| `GEMM_ZERO_LOCAL`、`GEMM_ACCUM_HOLD` | C 的 `LREF14`、M/N 或 ACCUM 字段 | 建立或更新 Scalar 本地部分和 RAM，不立即写回最终 C |
| `DIRECT_GEMM` | A/B/C 的 `LREF14`、M-1、N-1、K-1、`accumulate_c`；`[11:1]` 为 0 | M/N 固定为 16，K 为 1～16384，A/B 为相同 INT8 或 INT16 格式，C 固定 INT32 |

Direct 的 A、B、C L1 地址均按 64B 对齐，并按 Direct Matrix Array 面板组织存放。Direct 不含 bias、缩放、右移或激活字段；`accumulate_c=0` 时从零开始，`accumulate_c=1` 时先载入旧 C 面板，数据通路在 signed48 中继续累加并显式饱和为 INT32。Scalar Matrix 使用 signed64 局部累加，常规 `GEMM_ACCUM` 和局部部分和指令只能走 Scalar 路径。非整 Direct tile、逻辑转置、残差、激活和未支持的数据整理必须由 DMA、Integer Vector 或 Complex 的独立任务完成。

### 9.7 Integer Vector 与 Complex 指令

Integer Vector 使用 L1BUF 中的向量段，命令字段与操作语义由当前指令规格定义。ADD、SUB、MAX、MIN、CMP、SELECT、CLAMP、RELU 使用轻量整数 ALU；MUL、FMA 的乘法部分经 Matrix 共享 PE 完成。描述符所允许的输入 dtype、输出格式和元素打包以当前 Vector 检查合同为准；不得将早期独立 Vector Multiply Unit 的吞吐量表用于当前 RTL。

| 指令 | 输入与输出 | 计算规则 |
| --- | --- | --- |
| `VECTOR_ADD`、`VECTOR_SUB` | 两个同格式向量，输出保持该格式 | 逐元素加/减，可按命令的广播方式重复读取一侧输入 |
| `VECTOR_MUL` | 当前 descriptor 合同允许的同类型 INT8/INT16 输入 | 逐元素乘法请求经 Matrix 共享 PE 返回；结果打包按当前指令规格 |
| `VECTOR_FMA` | 前两输入为 INT8/INT16，第三输入和输出为 INT32 | `src0 × src1 + src2` |
| `VECTOR_MAX`、`VECTOR_MIN`、`VECTOR_CLAMP`、`VECTOR_RELU` | 整数向量 | 最大/最小、立即数范围裁剪或 `max(x,0)` |
| `VECTOR_CMP`、`VECTOR_SELECT` | 两输入和可选 INT8 mask | 比较类型为 EQ、NE、LT、LE、GT、GE；SELECT 按 mask 选输入 |

Complex Math Engine 以独立任务处理 `COMPLEX_ACT`、`COMPLEX_SOFTMAX`、`COMPLEX_NORM`、`COMPLEX_ROPE`、`COMPLEX_STAT`、`COMPLEX_I2F`、定点缩放、显式 FP32 运算和 `COMPLEX_MIXED_FMA`。两个 mixed FMA 单元分别支持一路 FP32 或四路 FP16，合计形成 FP32×2/FP16×8；旧加法、乘法和复合数学运算共享这些单元。MIXED_FMA 可在元数据中声明输入/输出 signed Q 小数位数，I2F 复用其输入转换路径，FP32_REQUANTIZE 提供带 scale/zero-point 的专用 F2I。ACT 支持 Sigmoid、Tanh、GELU 和 SiLU；Exp、Reciprocal 和 ReciprocalSqrt 仅作为复合函数内部数学操作。

### 9.8 控制、同步和异常处理

| 操作 | 提交方式 | 设计规定 |
| --- | --- | --- |
| `EVENT_SIGNAL` | CMD opcode 1 | 把 `signal` 指定的 Event 置为成功，不启动 DMA 或计算执行单元 |
| `EVENT_REARM` | CMD opcode 2 | 已终态 Event 且不存在等待者时进入下一代；命令中不保存 Event 代次 |
| `EVENT_JOIN` | CMD opcode 3 | 等待两个 Event；`join_mode=0` 要求二者成功，`join_mode=1` 要求至少一个成功 |
| `GLOBAL_FENCE` | CMD opcode 4 | 等待 engine mask 指定执行部分中在 FENCE 前已提交的任务终态 |
| WAIT、QUERY、FENCE | AXI Slave Frontend 控制参数和启动寄存器 | WAIT 检查 Event，QUERY 读取任务或 ACK，FENCE 检查选定执行部分的更早任务；三者不是 CMD opcode |

`LOOP`、`REPEAT`、`STATE_LOAD`、`STATE_STORE`、`PERF_SNAPSHOT`、`TRAP` 和独立的 `STATUS_QUERY` 指令均不存在。软件用连续 CMD、L1BUF 地址和 Event 依赖展开时间步及模型控制流。LSC 不提供软件可读的 MAC、DMA 或 L1 等待性能计数器；异常通过任务终态、完成记录、错误中断和故障寄存器报告。

### 9.9 从模型算子到指令序列

下表给出有效操作可以承担的模型片段。每一条箭头都表示必须由 Event、前序任务关系或 FENCE 保证数据完成后再读取。

| 模型片段 | 指令序列 | 软件必须处理的部分 |
| --- | --- | --- |
| 对齐的 QKV/FFN 矩阵乘 | 连续 DMA 装入 A/B $\to$ `DIRECT_GEMM` $\to$ DMA/Vector/Complex 后处理 | Direct 面板排布、16 对齐 M/N、bias/激活拆分和输出布局 |
| 非对齐或带部分和矩阵乘 | DMA 整理 $\to$ `GEMM`/`BMM`/部分和指令 $\to$ 独立后处理 | Scalar B tile 排布、任务拆分与 L1BUF 区域分配 |
| 残差或门控中的整数逐元素计算 | `VECTOR_ADD`/`MUL`/`FMA`/`SELECT` 等 | 广播方式、各中间张量地址、时间步展开 |
| LayerNorm、RMSNorm、Sigmoid、Tanh、GELU、SiLU | `COMPLEX_NORM` 或 `COMPLEX_ACT` | 参数地址、缩放指数、任务输入输出格式 |
| 无因果 mask 的 Softmax | `COMPLEX_SOFTMAX` | 行数据准备、boolean mask 或 valid length；因果 mask 预处理 |
| RNN、GRU、LSTM 时间步 | DMA/Matrix/Vector/Complex 的多条任务 | 门顺序、状态地址更新、有效长度、循环与双向顺序 |

> [!note] L1BUF 中间结果
> Matrix、Integer Vector 和 Complex 之间的数据经 L1BUF 传递。软件为每个中间结果分配地址，在最后一个消费者确认完成前不得复用该区域。NPU 不以模型算子名称建立数据驻留或融合规则。

### 9.10 CMD 字段与操作专有位域

| 操作族 | CMD 的操作专有位域 | 关键约束 |
| --- | --- | --- |
| Control | `engine_mask` 或 `join_mode`；其余位为 0 | `GLOBAL_FENCE` 至少选择一个执行部分；Event 操作要求相应 Event 字段有效 |
| DMA Copy | 源/目的 `AREF28`、20-bit count、目标格式 | count 为 1～1048575；Copy ND 与 Copy 1D 均为连续范围 |
| DMA Fill/转置/Pack/Split | 目的 AREF 与 count/立即数，或源/目的 AREF 与二维/分段字段 | 转置只处理连续二维数组；段数、段字节数、段间隔均为 8-bit 非零字段 |
| Scalar Matrix | A/B/C `LREF14`、可选 bias `LREF12`、M/N/K、C 格式、右移位 | A/B 为 INT8 或 INT16；B 使用固定 `KT=16`、`NT=8` tile 排布 |
| Direct Matrix | A/B/C `LREF14`、M/N 减一编码、14-bit K 减一编码、C 累加使能 | M/N 固定为 16，K 为 1～16384，地址 64B 对齐，`[11:1]` 为 0 |
| Integer Vector | 源/目的 LREF、rows、length、广播或比较/立即数控制 | 只覆盖已定义的十个整数操作 |
| Complex | 源、辅助或参数 LREF、目的 LREF、rows、length、函数/Norm/统计/缩放字段 | 任务在内部 FP32 执行，软件可见输入输出保持整数 |

CMD 的 `[79:0]` 字段只在对应 opcode 下解释。所有保留比特为 0 是接收条件的一部分；若地址、尺寸、数据格式或字段组合不符合该操作的限制，接收阶段返回 `BAD_DESC` 或 `BAD_SHAPE`。例如，`DIRECT_GEMM` 的 `[11:1]` 必须为 0，`[0]` 为 C 累加使能；`DMA_COPY_1D` 和 `DMA_COPY_ND` 的最低两个比特必须为 0，`DMA_TRANSPOSE_2D` 的未定义比特也必须为 0。

Event 依赖由 `wait0`、`wait1` 和 `signal` 表达。下面给出一个无因果 mask 的 Softmax 前置数据组织示例：

    E0: DMA_COPY_1D 将输入行搬入 L1BUF
    E1: COMPLEX_SOFTMAX 等待 E0，读取输入行并写入输出行
    E2: DMA_COPY_1D 等待 E1，将输出行写回全局地址空间

`signal` 只在任务终态时发布。软件除 Event 依赖外还必须管理 L1BUF 地址复用：生产任务和最后一个消费任务之间的同一缓冲区不得被 DMA 或其他执行单元改写。任务完成后，软件通过 QUERY/ACK 释放 `command_id` 和任务槽；若需要等待指定执行部分的已有任务，使用 `GLOBAL_FENCE` 或控制端口 FENCE。

### 9.11 CMD 提交、Task Context 与完成接口

软件接口是一条固定 128-bit CMD，而不是“命令头加外部描述符”。CPU 经 AXI4-Lite CMD FIFO 按低 64 bit、再高 64 bit 的顺序提交；连续 burst 必须为 FIXED，长度为 2～16 个 64-bit beat，因此一次可提交 1～8 条 CMD。AXI Slave Frontend 为低、高 beat 产生 first/last 标志，Command Fetch Engine 在高 beat 到达后组成完整 CMD。若收到低 beat 后 32 个周期仍未收到高 beat，或 beat 数、次序、`WSTRB`、`WLAST`、burst 属性不符合要求，命令不进入 Task Scheduler。

| CMD 位域 | 字段 | 设计规定 |
| ---: | --- | --- |
| `[127:122]` | `opcode` | 软件可见 6-bit 操作码；0～47 中只有表内有效值可提交，48～63 返回 `ILLEGAL_OPCODE` |
| `[121:112]` | `command_id` | 10-bit 命令编号；从接收成功起占用，直到软件 ACK 终态任务后才能复用 |
| `[111:104]`、`[103:96]` | `wait0`、`wait1` | 两个等待 Event ID；`8'hff` 表示不用 |
| `[95:88]` | `signal` | 任务终态时更新的 Event ID；`8'hff` 表示不用 |
| `[87]`、`[86]` | `irq_success`、`irq_error` | 分别在成功或非成功终态请求中断 |
| `[85]`、`[84]` | `strict_numeric`、`ordered` | `strict_numeric` 仅保存且不改变数值处理；`ordered` 建立顺序点 |
| `[83:82]` | `timeout_class` | 保存到任务表但不启动按任务计时；停滞检查由 WDT 负责 |
| `[81:80]` | `dtype` | 1=INT8、2=INT32、3=INT16；0 为保留编码 |
| `[79:0]` | 操作专有位域 | 由 opcode 解释；未使用位必须为 0 |

Task Scheduler 在 CMD 被接收时读取 Event Table 的当前代次，把事件编号和代次保存到任务表中。任务表有 8 个任务槽；任务会经历等待依赖、就绪、运行和终态状态。调度器逐槽检查 READY 任务，只保留依赖与目标执行单元接收条件均满足的候选，并选择 `submit_seq` 最小的一项发射；每周期最多完成一项任务发射。发射时，片上解码器把 80-bit 操作专有位域、地址基址快照和检查结果展开成 2048-bit Task Context。Task Context 仅在 NPU 内部使用，不存放在 DDR，也不经 MIF 读取。

#### 9.11.1 操作码集合

| opcode | 指令 | 执行部分 | 要点 |
| ---: | --- | --- | --- |
| 0～4 | `NOP`、`EVENT_SIGNAL`、`EVENT_REARM`、`EVENT_JOIN`、`GLOBAL_FENCE` | Control | 创建占位/事件任务或等待指定执行单元中更早提交的任务；不是 CPU 自定义指令 |
| 5～11 | `DMA_COPY_1D`、`DMA_COPY_ND`、`DMA_FILL`、`DMA_TRANSPOSE_2D`、`DMA_PACK`、`DMA_SPLIT`、`DMA_GATHER_ND` | DMA | 受限连续搬运、固定记录索引和布局整理；`DMA_COPY_ND` 不带 rank、shape 或 stride |
| 12～15、33、34 | `GEMM`、`BMM`、`GEMM_ACCUM`、`GEMM_ZERO`、`GEMM_ZERO_LOCAL`、`GEMM_ACCUM_HOLD` | Scalar Matrix | INT8/INT16 输入；公开 Matrix 操作走 Scalar 路径，可使用 INT32 bias 或局部部分和流程 |
| 16～25 | `VECTOR_ADD`、`SUB`、`MUL`、`FMA`、`MAX`、`MIN`、`CMP`、`SELECT`、`CLAMP`、`RELU` | Integer Vector | 基本整数逐元素操作；MUL/FMA 复用 Matrix PE 并参与共享阵列仲裁 |
| 26～32、36～43、47 | `COMPLEX_ACT`、`SOFTMAX`、`NORM`、`ROPE`、`STAT`、`I2F`、`ADD_RESCALE`、`MUL_RESCALE`、`REQUANTIZE`、`FP32_ADD`、`FP32_SUM`、`FP32_MAC`、`FP32_REQUANTIZE`、`ARGMAX`、`FP32_REDUCE_MAC`、`MIXED_FMA` | Complex | 常规张量为整数；I2F 与 MIXED_FMA 支持 signed Q 小数位参数，FP32_REQUANTIZE 提供专用输出重量化；FP32×2/FP16×8 FMA 共享执行资源 |
| 35 | `DIRECT_GEMM` | Direct Matrix Array | 十六条逻辑 lane 映射到四个物理 PE；接受当前 geometry 定义的 W4A8、W6A8、同类型 INT8/INT16 模式 |

#### 9.11.2 地址引用、DMA 与 L1BUF

CMD 中的地址引用由提交时保存的全局和 L1 基地址扩展；软件不可把绝对 48-bit 物理地址或外部描述符地址写入 80-bit 操作专有位域。DMA 是唯一能通过 MIF 访问外部 AXI4 存储器的执行单元。DMA 一次只有一项存储请求未完成；MIF 同样一次只处理一项 AXI 事务。公开指令的读突发支持 1～8 beat，写请求为 1 beat。

`DMA_COPY_1D` 与 `DMA_COPY_ND` 的位域均为源地址引用、目的地址引用、20-bit 元素数量、目标格式和两个保留位。`DMA_COPY_ND` 与连续 Copy 具有相同的地址行为；多维非连续访问必须由编译器拆成多条连续 Copy，或组合 `DMA_PACK`、`DMA_SPLIT`、`DMA_TRANSPOSE_2D`。格式相同则原样复制，目标更宽时符号扩展，缩窄到 INT8/INT16 时饱和。`DMA_TRANSPOSE_2D` 只处理连续行优先二维数组，行、列均为 1～255，源和目的格式必须一致。`DMA_GATHER_ND` 的源为 DDR、索引和目标为 L1；索引按 little-endian UINT32 解释，源与目标 dtype 一致，记录内部作为原始字节复制。

所有执行单元的工作数据位于配置的 L1BUF；当前 SoC 为 1 MiB、4 bank。普通客户端每个请求访问一个 64-bit beat；各客户端槽位与独立写口数量以当前 Spec 的端口表为准。Direct Matrix Array 另用面板端口，其载荷宽度和收集阶段以当前模块接口为准。L1BUF 不含形状解释、ECC、Cache 一致性或循环状态专用区。

#### 9.11.3 Matrix、Vector 与 Complex 位域规则

`GEMM`、`GEMM_ACCUM` 和局部部分和类操作使用 A/B/C 的 `LREF14`、bias 的 `LREF12`、M/N/K、C 格式与整数右移位。A 采用连续行优先排布，B 采用 `KT=16`、`NT=8` tile 排布，C 为连续行优先。A/B 只允许 INT8 或 INT16。`GEMM` 可选择 INT32 bias；`GEMM_ACCUM` 的 C 必须为 INT32，且 bias、右移位为 0；`GEMM_ZERO` 清零 L1 中的 INT32 C 区；`GEMM_ZERO_LOCAL` 与 `GEMM_ACCUM_HOLD` 使用 Scalar Matrix 的本地部分和 RAM。

`DIRECT_GEMM` 的 A/B/C 各占一个 `LREF14`，M、N、K 分别编码为减一后的 6、6、14 bit 数；`[11:1]` 必须为 0，`[0]` 为 `accumulate_c`。A、B 使用相同的 INT8 或 INT16 格式，C 固定 INT32；M、N 必须固定为 16，K 必须是 1～16384，三项 L1 地址均按 64B 对齐。该指令不含 bias、缩放、整数右移或激活字段。`accumulate_c=1` 时先从 C 面板读取已有 INT32 值；Direct 数据通路以 signed48 继续累加，完成后显式饱和为 INT32，不得按低 24 bit 截取结果。

Integer Vector 的 ADD/SUB/MAX/MIN/CMP/SELECT/CLAMP/RELU 使用轻量整数 ALU；MUL/FMA 的乘法请求进入 Matrix 共享 PE。Vector 控制器与 Matrix 任务可各自保持任务状态，但两者的乘法请求通过共享阵列入口仲裁，不能视为独立硬件并行。`VECTOR_MUL` 结果、`VECTOR_FMA` 第三输入与结果，以及 CMP/SELECT 的数据格式和范围规则以当前指令规格为准。Complex Task 从 L1BUF 读取整数，在相应数值流水中运行后按目标整数格式写回；它不接受外部 FP32 张量。

#### 9.11.4 完成、查询、等待与错误处理

执行单元以 ready/valid 向 Task Scheduler 返回状态、故障地址和进度；Matrix 完成还带回命令编号。终态任务继续占用任务槽，直到软件使用 QUERY 的 ACK selector 确认。WAIT、QUERY 和 FENCE 通过 AXI Slave Frontend 的控制参数寄存器发起：WAIT 检查一个 Event，QUERY 检查一个 `command_id`，FENCE 检查在控制请求握手时已经提交到所选执行单元的任务。FENCE 对 8 个任务槽逐槽扫描，一轮需要 8 个周期；控制请求之后新提交的任务不属于该次 FENCE。

常见完成状态包括 `SUCCESS`、`ILLEGAL_OPCODE`、`BAD_DESC`、`BAD_SHAPE`、`ADDR_FAULT`、`ADDR_OVERLAP`、`DTYPE_UNSUPPORTED`、`DEPENDENCY_FAILED`、`TIMEOUT`、`BUS_SLVERR` 与 `ABORTED`。接收阶段的字段错误不会创建任务；运行阶段的地址或 L1/AXI 返回错误则由对应执行单元完成任务并回报状态。软件在复用 L1BUF 区域、命令编号或 Event 前，必须先经依赖、QUERY/ACK 或 FENCE 确认相关任务终态。

---

## 10. 典型执行流程

### 10.1 Transformer Encoder Block 的任务边界

![Transformer Encoder Block 基础任务流程](./_assets/npu_transformer_task_flow.svg)

编译器根据活跃区间分配 L1BUF：Norm 输出、QKV 输出、线性层输出和 FFN 中间结果在最后一个消费者完成前保存在片上。NPU 不含 Attention 专用流水、因果 Softmax、KV 块表解释或模型层融合状态机；仅把能够满足指令字段和地址限制的基础任务下发。

若 Block 使用 SwiGLU，软件提交两个上投影 Matrix 任务、一个 `COMPLEX_ACT` SiLU 任务、一个 `VECTOR_MUL` 任务和一个下投影 Matrix 任务；每个中间结果均由 Event 和 L1BUF 地址约束保护。

### 10.2 LSTM 时间步

![LSTM 单时间步基础任务流程](./_assets/npu_lstm_task_flow.svg)

$h_t$ 与 $c_t$ 保存在由软件分配的 L1BUF 地址，下一时间步在前序写响应完成后读取。L1BUF 不设置循环状态专用区；权重是否跨时间步保留在 L1BUF 由软件的地址分配和 DMA 任务决定。

### 10.3 RNN 与 GRU 时间步

普通 RNN 和 GRU 共用输入预取、Matrix、Integer Vector、Complex 与软件分配的状态地址；GRU 还需按门顺序安排多个 Matrix、Complex 和 Vector 任务。

![RNN 与 GRU 单时间步基础任务流程](./_assets/npu_rnn_gru_task_flow.svg)

RNN 的激活由 `COMPLEX_ACT` 或 `VECTOR_RELU` 完成；GRU 需要按 $r_t,z_t,n_t,h_t$ 的顺序安排多个基础任务。两者均可在状态地址复用前由 Event 确认写入完成。

---

## 11. 性能约束与基准任务

### 11.1 性能指标

| 类别 | 指标 |
| --- | --- |
| Matrix | 有效 MAC 利用率、tile 空闲周期、权重复用次数、累加精度 |
| Integer Vector | 元素吞吐、轻量整数 ALU 与共享 Matrix PE 等待周期 |
| Complex | ACT、SOFTMAX、NORM、STAT 的行级时延与整数输出误差 |
| DMA | 有效带宽、burst 利用率、预取命中率、转置开销 |
| SRAM | bank 冲突、读写端口利用率、各类缓冲占用 |
| Transformer | token/s、单 token 延迟、Prefill 延迟、KV Cache 访问量 |
| LSTM | 每时间步延迟、状态回写次数、四门融合比例 |
| GRU | 每时间步延迟、输入侧/状态侧 GEMM 利用率、三门与状态更新耗时 |
| RNN | 每时间步延迟、小 GEMM 利用率、激活函数耗时、状态回写次数 |
| 调度器 / 指令队列 | 每秒发射任务数、CMD 接收延迟、Event 等待周期、队列背压 |
| 软件 | 编译时间、CMD 数量、CPU 调度开销 |

> [!note] 指标应同时报告吞吐、时延与利用率
> 对重复运行 $N$ 次、总耗时为 $t_{\mathrm{total}}$ 的稳定基准任务，吞吐记为 $N/t_{\mathrm{total}}$；单 token 生成分别报告首 token、稳态 token 和尾部 token 的时延。Matrix 利用率定义为 $\text{有效 MAC 数}/(\text{峰值 MAC/cycle}\times\text{运行 cycle})$。只报告 TOPS 或平均 token/s 会隐藏小 Batch Size、非整 tile 和 KV Cache 访问造成的空转周期。

### 11.2 基准形状

| 场景 | 基准形状 | 评估用途 |
| --- | --- | --- |
| Encoder 短序列 | $B\in\{1,4\}$，$S\in\{64,128\}$，$H\in\{256,768\}$ | 表征常规文本和视觉 token 计算 |
| Encoder 长序列 | $S\in\{512,1024,2048\}$ | 观察 Attention 的存储压力 |
| Decoder Prefill | $B\in\{1,4\}$，多种 prompt 长度 | 测量大矩阵与分块 Attention |
| Decoder 逐 token | $B=1$，不同 KV 长度 | 测量小 GEMM 启动开销和 KV 读取 |
| LSTM 小隐藏层 | $I,H\in\{64,128\}$ | 表征四门小矩阵调度效率 |
| LSTM 大隐藏层 | $I,H\in\{512,1024\}$，$T\in\{50,100\}$ | 表征状态驻留和权重复用 |
| GRU | $I,H\in\{64,128,512\}$，$T\in\{50,100\}$ | 表征三门两侧 GEMM、reset 与更新状态 |
| RNN | $I,H\in\{32,64,128,512\}$，$T\in\{50,100\}$ | 表征单次递推 GEMM 和小 Batch Size 启动开销 |

### 11.3 数值与功能一致性约束

设计必须满足以下一致性要求：

1. 每类算子的逐元素结果必须符合本文公式、数据格式、舍入和饱和规则；
2. 连续多层网络不得因中间格式转换或任务拆分改变规定结果；
3. 各操作码必须接受规定尺寸和 Direct 对齐尺寸，并拒绝超出范围的字段与地址组织；
4. mask、全零输入、大幅值输入和极小方差输入必须按相应操作的特殊数据规则处理；
5. 任务交叠执行时，Event 依赖、L1BUF 地址复用和 DMA 数据传递不得产生先读后写或提前覆盖；
6. 长序列 RNN、GRU、LSTM 状态与 Decoder KV Cache 必须在持续读写中保持时间步次序；
7. GRU 的两种 reset 次序、不同门顺序、两组 bias 保存格式，以及 reset/update 门接近 0 和 1 时，状态更新必须符合第 2.5 节公式；
8. RNN 的 Tanh/ReLU、双向、多层和变长序列在 $L_b=0$、$L_b<T$ 时必须保持无效时间步状态并按约定写零输出；
9. 标准 LSTM、投影 LSTM 与 peephole LSTM 必须分解为本文件规定的基础任务，不得依赖模型专用操作码；
10. 普通 FFN、SwiGLU、Cross-Attention、GQA Head 复用以及由 CPU/Runtime 完成的 Q/K 位置编码，必须在任务接口处保持输入格式与布局一致；
11. 每条有效指令都必须遵守合法字段范围、地址对齐、数据格式、保留位和格式转换规则；
12. `DMA_COPY_ND`、Transpose、Pack/Split 和连续 KV 块搬运必须按规定地址公式访问；源与目的重叠时应在写入前返回 `ADDR_OVERLAP`；
13. Event 失败传播、Event 代次复用、任务完成 ACK、L1BUF 双缓冲和 bank 冲突不得破坏任务终态或数据次序；
14. 对称 scale、zero point、INT32 bias、整数右移、饱和写回和 Direct signed48 到 INT32 的结果必须符合数值规则；
15. 空 K/V 块、全 mask 行、NaN/Inf、非法 opcode、越界地址和不支持的数据格式必须形成规定结果或错误状态。

### 11.4 性能评估条件

固定硬件参数见《NPU 指令与硬件架构设计 Spec》。本节定义模型级测量项目和条件；报告 token/s 或周期数时必须同时给出模型、张量形状、数据格式、L1BUF 地址组织、DMA 字节数和 CPU/Runtime 承担的步骤。

| 参数 | 数值定义 | 评估条件 |
| --- | --- | --- |
| $P_{\mathrm{mat}}$ | Matrix 峰值 MAC/cycle | 阵列所有乘加 lane 同周期工作 |
| $\eta_{\mathrm{mat,target}}$ | tile 对齐 GEMM 的最低有效 MAC 利用率 | $M,N,K$ 均不小于 4 个对应 tile，数据已在 L1BUF |
| $C_{\mathrm{mat,start}}$ | Matrix 从任务可发射到首个 tile 开始计算的最大周期数 | 命令、描述符和操作数均就绪 |
| $P_{\mathrm{vec}}$、$P_{\mathrm{stats}}$ | Vector 每周期元素数、Statistics 每周期输入元素数 | 连续 L1BUF 数据，无 bank 冲突 |
| $\eta_{\mathrm{dma,target}}$ | DMA 最低有效带宽占接口峰值的比例 | 对齐且连续、单次不少于 4 KiB 的搬运 |
| $C_{\mathrm{L1}}$ | L1BUF 字节数 | 至少容纳双缓冲 A/B tile、C 累加 tile、Vector 暂存和当前循环状态 |
| $N_{\mathrm{event}}$ | 同时有效的事件数 | 不小于编译器最大并行任务图的活跃事件数 |
| $E_{\mathrm{SFU}}$ | Exp、RSqrt、Sigmoid、Tanh 各档位的最大绝对/相对误差 | 覆盖规格规定输入区间与特殊值 |
| $T_{\mathrm{token,target}}$ | Decoder 单 token 最大时延 | 分别记录指定模型、Batch Size、KV 长度和数据格式 |
| $T_{\mathrm{step,target}}$ | RNN/GRU/LSTM 单时间步最大时延 | 分别记录指定 $B,I,H$、单元类型和数据格式 |

L1BUF 的工作集需要满足：

$$
C_{\mathrm{L1}}
\ge
2\bigl(|A_{\mathrm{tile}}|+|B_{\mathrm{tile}}|\bigr)
+|C_{\mathrm{acc}}|
+|V_{\mathrm{tmp}}|
+|S_{\mathrm{state}}|.
$$

竖线 $|X|$ 表示对象 $X$ 占用的字节数，系数 $2$ 表示 A/B 双缓冲。若该不等式不成立，编译器必须减小 tile 或增加写回，性能模型也要计入新增 DMA 字节数。

---

## 12. 硬件接口范围与软件处理路径

### 12.1 由 NPU 执行的基础任务

- DMA：`DMA_COPY_1D`、连续范围的 `DMA_COPY_ND`、`DMA_FILL`、`DMA_TRANSPOSE_2D`、`DMA_PACK` 和 `DMA_SPLIT`；
- Matrix：INT8/INT16 的 Scalar `GEMM`、`BMM`、INT32 部分和指令，以及对齐形状的 `DIRECT_GEMM`；
- Integer Vector：ADD、SUB、MUL、FMA、MAX、MIN、CMP、SELECT、CLAMP 和 RELU；
- Complex：ACT、无因果模式的 SOFTMAX、NORM、STAT、ADD_RESCALE、MUL_RESCALE 和 REQUANTIZE；
- Control：`NOP`、Event SIGNAL/REARM/JOIN、`GLOBAL_FENCE`，以及 AXI 控制端口的 WAIT、QUERY、FENCE 和 ACK；
- 存储：DMA、Matrix、Integer Vector 和 Complex 通过 1 MiB L1BUF 传递工作数据，Direct Matrix Array 使用 24-lane 面板端口。

### 12.2 由编译器、Runtime 或 CPU 处理的工作

- 模型导入、权重转换、整数格式策略、Tensor shape 解释和 L1BUF 地址分配；
- 任意 rank/stride、Gather、Embedding 查表、KV 块表、页管理、因果 mask、在线块式 Softmax 和 Attention 专用流水；
- RoPE、倒数、倒数平方根、Vector 浮点计算和未被 Complex 操作覆盖的函数；
- RNN、GRU、LSTM 的时间循环、状态地址更新、双向顺序、有效长度和投影/peephole 变体；
- tokenizer、采样、Top-k、Top-p、Beam Search、字符串处理和复杂图控制流。

### 12.3 接口使用原则

软件将可执行部分拆为固定 128-bit CMD，并为每条命令配置地址引用、数据格式、Event 和操作专有字段。每个中间张量在 L1BUF 中有明确地址，且在最后一个消费者完成前保持有效。未被 opcode 覆盖的步骤不得以保留位、未定义数据格式或假设的模型宏命令表达；它们必须由软件完成，或改写为已定义操作的合法组合。

---

## 13. 设计决策汇总

1. Matrix/Vector Engine、Complex Math Engine、DMA、L1BUF 和 Task Scheduler 构成固定执行结构。
2. 编译器选择 tile、布局、门次序和任务依赖；NPU 执行固定 CMD 位域表达的基础任务。
3. Transformer 线性层、Attention 与 FFN，以及 RNN、GRU、LSTM 的递推计算复用 Matrix、Integer Vector、Complex 和 L1BUF。
4. 仅有 `DIRECT_GEMM` 使用 Direct 面板路径；其 16×16 是逻辑输出上限，由四个物理 PE 分 phase 执行。其余兼容 Matrix 指令走 Scalar 控制路径并复用同一 PE 阵列；Direct、Scalar 和 Vector MUL/FMA 不能同时占用该阵列。
5. tokenizer、采样、复杂搜索、页管理和未被操作码覆盖的模型步骤由 CPU 或 Runtime 执行。

---

## 14. 框架计算规则参考

- [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)：门公式、两组 bias 和输出说明。
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)：标准 LSTM、`proj_size`、双向输出和参数 shape。
- [PyTorch RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html)：Tanh/ReLU、双向输出和状态 shape。
- [Keras GRU](https://keras.io/api/layers/recurrent_layers/gru/)：`reset_after`、`return_sequences`、`return_state` 和 mask 参数。
