# LLM 量化推理精度优化方法

日期：2026-09-12  
对象：Qwen2.5-0.5B-Instruct AWQ INT4、Transformer NPU W4A8 推理路径  
硬件基线：8 个物理 PE、16 个 L1 bank、1 MiB L1BUF、100 MHz、64-bit DDR 接口

## 1 摘要

本项目采用固定 AWQ W4 affine 码、group size 128 和 per-token dynamic A8。整数 Matrix
先计算 INT32 group partial sum，再用静态整数 multiplier/shift 把各 group 对齐到公共指数域，
在宽定点累加器内完成合并；token 激活 scale、bias 和输出归一化只在所有 group 合并后应用，
最后执行一次 round-to-nearest-even（RNE）和饱和。该方法避免每个 group 分别重量化所产生的
累计舍入误差，也避免在常规 GEMM 中调用吞吐较低的 FP32 MAC。

实验表明，per-token A8、宽域 group 合并和动态 2 的幂 INT16 输出可以通过三轮精确事实保持测试。
在固定“你好”teacher-forced 轨迹上，较好的候选达到 25/30 个位置 top-1 一致，平均 top-32
重合为 24.0/32。然而，v11、v13、v15、v16、v17 和 v20 的正式三轮中文开放对话仍出现主题
漂移、术语错误或重复模板，因此当前高精度量化方案尚未通过长对话质量验收。v14 还证明：如果
离线重构特征与真实 Matrix 数值合同不一致，局部 Linear 误差下降会使端到端结果明显恶化。

截至本次记录，1 MiB L1、双 AR DDR 流和跨层 Q 预取下，旧 MQR3 静态 position-0 CModel 曾测得
36,147,372 cycle，即 **2.76645 token/s@100 MHz**。该数据使用修正前的 MIXED_FMA 周期模型，
只能作为历史调度基线，不能作为最新 CModel 已通过 2.7 token/s 的证据。DDR timing SoC 已完成
一次旧 MQR3 数值首 token：实际 token 与同一
artifact 的 expected token 均为 `49653`，程序周期为 87,821,021，对应 **1.13868 token/s**；
包含复位与启动的 wall 周期为 89,884,253，对应 1.11254 token/s。因此首 token 功能门禁已通过，
但距 2.1 token/s 仍有约 45.8% 的周期压缩需求，且不能据此声称 v20/MQR4 已在 SoC 落地。

表 1  当前结论

| 项目 | 当前结果 | 状态 |
| --- | --- | --- |
| 固定 W4 code/zero point | 保留官方 AWQ group-128 数据 | 已确定 |
| A8 策略 | per-token symmetric dynamic INT8 | 已确定 |
| group 合并 | 公共指数宽累加，末端一次 RNE | CPU 与 MQR4 CModel golden 已定义；静态包接入在验证 |
| 短事实保持 | v20 三轮输出“已记住。”、`314159`、`Qwen 314159` | 通过 |
| 开放三轮中文对话 | v20 第三轮发生重复模板 | 未通过 |
| CModel 单位置速度 | 旧周期模型 36,147,372 cycle，2.76645 token/s | 待按最新 Complex 时序重测 |
| CModel v20 首 token | “你好”→token `108386`/文字“你好”，与 CPU 同包精确一致 | 功能通过，周期未建模 |
| CModel 完整对话 | 1 MiB MQR4 v2 分片与非零周期闭环尚未完成 | 未完成 |
| SoC DDR 首 token | 旧 MQR3 actual=expected=`49653`；87,821,021 程序周期 | 功能通过，性能未达标 |
| SoC 三轮 1024-token 平均速度 | 尚无完整测量 | 未完成 |

## 2 数值表示与运行合同

### 2.1 W4 affine 权重

官方 AWQ 权重以 group-128 保存。对输入通道 $i$、输出通道 $j$ 以及所属 group $g$，解码值为

$$
\widehat{w}_{i,j}=s^W_{g,j}\left(q^W_{i,j}-z^W_{g,j}\right),
\qquad q^W_{i,j}\in[0,15].
$$

$q^W$ 是实际进入 NPU 的 4-bit code，$z^W$ 是该 group 和输出通道的 affine zero point，
$s^W$ 是浮点 teacher 中的权重 scale。部署时不再次编码 $q^W$，避免对已经量化的权重再引入
一次码本误差。编译器只允许在受控实验中调整 scale，并保留 code、zero point、group 分隔和
packed INT4 存储布局。

### 2.2 Per-token dynamic A8

对 token row $t$ 的 Linear 输入 $x_{t,i}$，采用

$$
s^A_t=\max\left(\frac{\alpha_l\max_i|x_{t,i}|}{127},2^{-24}\right),
$$

$$
q^A_{t,i}=\operatorname{clip}_{[-128,127]}
\left(\operatorname{RNE}\left(\frac{x_{t,i}}{s^A_t}\right)\right).
$$

$\alpha_l$ 是编译期为 Linear $l$ 选择的 clipping 系数。同一 token row 只生成一个动态
激活 scale；它能跟踪 token 之间的幅值变化，同时比 per-group activation 少生成和传输大量
动态参数。该设计与 QQQ 的 W4A8 基本合同一致：activation 使用 per-token，weight 使用
per-channel 或 per-group。[1]

### 2.3 Group partial sum

Matrix 对 group $g$ 计算

$$
P_{t,g,j}=\sum_{i\in g}q^A_{t,i}
\left(q^W_{i,j}-z^W_{g,j}\right).
$$

若硬件直接处理 unsigned W4 code，也可以先计算 $\sum_iq^Aq^W$，再用
$z^W_{g,j}\sum_iq^A$ 完成 zero-point 校正。两种写法必须逐 bit 等价，不能由离线工具使用
一种定义、运行时再使用另一种近似定义。

### 2.4 公共指数宽累加

编译器把静态权重 scale 近似为整数尾数与 2 的幂：

$$
s^W_{g,j}\approx M^W_{g,j}2^{-N^W_{g,j}}.
$$

对输出通道 $j$ 选择公共指数 $N^{\mathrm{com}}_j$ 后，每个 group 的未舍入贡献为

$$
U_{t,g,j}=P_{t,g,j}M^W_{g,j}
2^{N^{\mathrm{com}}_j-N^W_{g,j}},
$$

并在宽累加器内完成

$$
T_{t,j}=\sum_gU_{t,g,j}.
$$

所有 group 合并完成后，才应用一次 token scale、bias 和输出 scale：

$$
q^Y_{t,j}=\operatorname{sat}
\left[
\operatorname{RNE}\left(
T_{t,j}M^A_t2^{-N^A_t-N^{\mathrm{com}}_j-N^Y_t}
+\frac{b_j}{s^Y_t}
\right)
\right].
$$

实现可以把 bias 预先转换到公共指数域，避免运行时浮点运算。$s^Y_t$ 使用 2 的幂 INT16
动态输出时，可由整行最大绝对值和 leading-zero count 得到。当前 CPU golden 使用 128-bit
中间数验证，按真实 profile 极值估计，RTL 有效累加位宽约为 64～72 bit；最终位宽仍需由所有
层的上界扫描证明。

### 2.5 为什么只在末端舍入一次

旧路径对每个 group 单独执行重量化：

$$
\widetilde{q}^{Y}_{t,j}=\sum_g
\operatorname{RNE}\left(P_{t,g,j}\frac{s^A_ts^W_{g,j}}{s^Y_t}\right).
$$

若每次舍入误差 $e_g$ 近似位于 $[-0.5,0.5]$，且相互独立，则 $G$ 个 group 的误差方差为

$$
\operatorname{Var}\left(\sum_ge_g\right)=\frac{G}{12},
\qquad
\sigma=\sqrt{\frac{G}{12}}.
$$

Qwen2.5 down projection 的 $K=4864$、group size 128，因此 $G=38$，仅舍入噪声的标准差
约为 1.78 个输出 LSB，最坏绝对误差可达 19 LSB。宽累加后只舍入一次，末端舍入误差上限为
0.5 LSB。这也是 MQR4 数值合同相对于逐 group direct requant 的主要精度依据。

## 3 误差传播分析

### 3.1 Linear 层

设输入误差为 $e_x$、权重误差为 $E_W$，则

$$
(W+E_W)(x+e_x)-Wx=We_x+E_Wx+E_We_x.
$$

运行时还存在 accumulator 和 requant 误差，得到

$$
e_y=We_x+E_Wx+E_We_x+e_{\mathrm{acc}}+e_{\mathrm{rq}}.
$$

固定 W4 code 后，$E_W$ 不会随 token 更新；per-token A8 使 $e_x$ 的尺度跟随当前 token。
宽累加显著压低 $e_{\mathrm{rq}}$，但不能消除 W4 code 本身的近似误差，也不能修复错误的
clipping 或 block 间 scale。

### 3.2 Pre-norm residual block

对简化的 pre-norm block

$$
h_{l+1}=h_l+F_l(\operatorname{Norm}(h_l)),
$$

误差的一阶递推为

$$
e_{l+1}\approx
\left[I+J_{F_l}J_{\operatorname{Norm},l}\right]e_l+\eta_l,
$$

$\eta_l$ 表示该 block 新引入的权重、激活和舍入误差。Residual 不会自动保证误差收敛；只有
当相关 Jacobian 的有效增益受到约束，且 $\eta_l$ 没有稳定的同向偏置时，误差才可能保持有界。
因此“全整数可以推理”不等于“任意逐层 scale 都会收敛”。校准目标必须覆盖 block 输出和
最终 logits，而不能只优化孤立 Linear 的均方误差。

### 3.3 Attention

Attention score 为 $S=QK^T/\sqrt d$。一阶扰动近似为

$$
\Delta S\approx\frac{\Delta QK^T+Q\Delta K^T}{\sqrt d}.
$$

Softmax 的 Jacobian 会把 score 误差重新分配到所有历史位置；当两个候选 logit 很接近时，
很小的 $\Delta S$ 也可能改变 top-1。随后 $\Delta V$ 和概率误差又进入 PV。Q/K/V 的
独立 Linear MSE 不能可靠预测 attention residual 输出，因此需要对 Q/K/V/O 联合优化。

### 3.4 自由采样为何放大首个差异

若第 $k$ 个生成位置选择了不同 token，位置 $k+1$ 的输入历史已经不同，此后输出差异同时包含
数值误差和条件序列差异。为定位数值问题，Python teacher 和量化后端必须采用相同的
teacher-forced token 历史；自由采样只用于最终用户体验检查。

## 4 校准与重构方法

### 4.1 校准数据

校准集包含中文短问答、技术说明、多轮事实保持和真实 persistent-session 前缀。训练行与
held-out 行按会话前缀分开，避免同一对话的相邻 token 同时进入拟合和验证。官方 BF16/AWQ
后端提供 teacher 中间值、block 输出和 logits；CPU 量化后端提供实际 W4A8 运行特征。

### 4.2 Output-aware ridge reconstruction

固定 W4 code 和 zero point，以真实 A8 partial sum $P_{t,g,j}$ 为特征，拟合每个 group/output
channel 的 scale：

$$
\min_{s_{g,j}}
\sum_t\left(
\sum_gP_{t,g,j}s_{g,j}-y^{\mathrm{teacher}}_{t,j}
\right)^2
+\lambda\sum_g(s_{g,j}-s^0_{g,j})^2.
$$

scale 被限制在原值的一定比例范围内。只有 held-out 误差下降且未破坏运行合同的候选才允许写入
profile。v14 证明，仅有 ridge objective 下降仍不够：若 $P$ 的构造与真实 CPU Matrix 不一致，
优化得到的是错误 surrogate。

### 4.3 Clipping 搜索

每个 Linear 分别在 $\{1.0,0.995,0.99,0.98,0.97,0.95\}$ 中搜索 $\alpha_l$。每个候选均需
重新生成真实 per-token A8 code 和 partial sum，在独立 held-out rows 上比较。gate/up 多数偏向
0.99～1.0，down 多数偏向 0.95～0.99，说明统一 clipping 系数不能代表不同投影的输入分布。

### 4.4 Block 联合重构

MLP 的实际执行为

$$
y_{\mathrm{mlp}}=W_{\mathrm{down}}
\left[\operatorname{SiLU}(W_{\mathrm{gate}}x)\odot(W_{\mathrm{up}}x)\right].
$$

分别拟合 gate、up、down 会忽略 SiLU 和逐元素乘法对误差的耦合。正确目标应联合调整三组
scale/clipping，直接最小化 residual 后的 block output，并增加 teacher-forced logits KL、
目标 token gap 和 top-k 重合约束。Attention 同理，应联合处理 Q/K/V/O。

### 4.5 四级验收

1. ABI 与逐 bit 数值：W4 code/zp、A8 code、partial、公共指数、宽累加、输出 code/scale 一致；
2. held-out block output：相对 L2 和 cosine 同时改善；
3. teacher-forced persistent logits：KL、目标 token gap、top-1 和 top-k 重合不退化；
4. 正式采样三轮中文对话：文字相关、承接历史、无异常重复，并由 stop token 正常结束。

任何较低一级测试都不能代替较高一级测试。

## 5 实验结果

### 5.1 固定历史 logits 对照

图 1 汇总相同“你好”30-position teacher-forced 序列的结果。v7 的 top-1 较高，但依赖每个
group 的 FP32 scale；v11 将它替换为硬件友好的宽定点路径后仍保持接近的候选集合。后续逐
Linear 重构只带来小幅 top-k 改善，没有解决开放三轮对话。

![图 1  不同 W4A8 候选的固定历史 logits 对照](_assets/llm_w4a8_accuracy_comparison.svg)

表 2  主要精度候选

| 版本 | 主要变化 | Top-1/30 | 平均 Top-32 重合 | 短事实测试 | 开放三轮 |
| --- | --- | ---: | ---: | --- | --- |
| v7 | FP32 group scale 基线 | 26 | 24.2 | 通过 | 未通过 |
| v11 | per-token A8、宽定点、动态 INT16 输出 | 25 | 23.6 | 通过 | 未通过 |
| v12 | O/Down output-aware ridge | 24 | 23.7 | 通过 | 判负 |
| v13 | persistent-session 校准扩展 | 25 | 23.9333 | 通过 | 判负 |
| v15 | 实际 Matrix clipping $\alpha=0.98$ | 25 | 24.0 | 通过 | 判负 |
| v16 | 增加 gate/up 独立重构 | 25 | 24.0 | 通过 | 判负 |
| v17 | 每投影 clipping 搜索 | — | — | 通过 | 判负 |
| v18 | 使用量化 SwiGLU 输入重拟合 down | — | — | 未导出 | 局部指标变差 |
| v20 | bias-runtime 修正候选 | — | — | 通过 | 判负，第三轮重复 |

v20 三轮事实输出分别为“已记住。”、`314159` 和 `Qwen 314159`，均正常停止；包 SHA-256 为
`1f7a9184e8f9421cefd2e4d977b67b17afb81fee26f7d446b935db1b11773763`。同一候选的开放三轮
测试在第三轮反复生成“超大规模人人工能……”模板，不能进入发布包。根据“再得到一轮结果后
停止量化迭代”的要求，v20 是本阶段最后一个 scale/profile 候选；后续先完成 CModel/RTL 同构
和性能验证，不再继续无端到端依据的 scale-only 搜索。

### 5.2 CModel 与 SoC 性能

![图 2  100 MHz 下 CModel 与 SoC 单 token 性能](_assets/llm_w4a8_performance_comparison.svg)

表 3  关键性能节点

| 路径 | cycle/token | token/s@100 MHz | 数值覆盖 | 结论 |
| --- | ---: | ---: | --- | --- |
| MQR2 position-0 | 39,422,765 | 2.5366 | 静态完整单位置 | 历史基线 |
| MQR3 position-0 | 37,894,841 | 2.6389 | 静态完整单位置 | 未达 2.7 |
| 双 AR、1 MiB position-0 | 36,147,372 | **2.76645** | 旧 MIXED_FMA 周期模型 | 历史值，需重测 |
| 相同图 position-1 | 36,493,118 | 2.74024 | 旧 MIXED_FMA 周期模型 | 历史值，需重测 |
| 旧 feedback position-30 | 53,247,200 | 1.8780 | 带 30-position KV | 未达标 |
| staged SoC | 49,660,750 | 2.0137 | 非 Linear 输入离线采集 | 不能作为整图验收 |
| 完整 DDR SoC 首 token | 87,821,021 | 1.13868 | 旧 MQR3、24 层连续数值图 | actual=expected=`49653`，功能通过 |

v20/MQR4 对话入口已在同一量化包、官方 sampling 和 seed 42 下完成一次“你好”首 token。
CModel 与同步 CPU 量化后端均生成 token `108386`，解码文字均为“你好”，context/KV 都推进到
30/30，说明首 token 数值与会话状态一致。CModel host wall 为 269.939 s，CPU 为 35.318 s；
CModel 共记录 720 条 layer profile，累计 layer wall 264.384 s，其中 attention 为 32.863 s、
MLP 为 231.494 s。当前这条 direct MQR4 API 路径每层 `rtl_cycles=0`，所以该 wall time 只能用于
定位软件执行开销，不能换算为 100 MHz token/s，也不能作为 2.7 token/s 达标证据。下一步必须
使用持久 CModel/L1/DDR artifact 并接入静态任务周期累计。

最新 CModel position-0 的阶段计数为：DMA active 34,838,658 cycle、Matrix MAC active
8,274,432 cycle、Complex active 353,747 cycle、DDR read 258,581,888 byte。active 计数
可以重叠，不能直接求和。按总周期归一化，DMA active 为 96.38%，Matrix MAC active 为
22.89%，Complex active 为 0.98%；这说明阵列计算已与 DMA 部分重叠，外存读取仍决定上限。

DDR SoC 首 token 的权威 telemetry 为：24 层合计 75,923,763 cycle，占程序周期 86.45%；
LM head 与尾部为 11,897,258 cycle，占 13.55%。DMA active 为 44,779,911 cycle（50.99%），
Matrix active 为 23,766,880 cycle（27.06%），Complex active 为 23,668,324 cycle（26.95%）；
这些区间有重叠，不能相加。DMA/Matrix 同时 active 仅 5,957,126 cycle（6.78%），说明当前主要
问题是引擎间流水重叠不足。DDR 读取 270,647,648 byte，按 64-bit 峰值只需 33,830,956 cycle，
实际有效吞吐为 3.0818 byte/cycle，即 308.18 MB/s，仅为 800 MB/s 理论值的 38.52%。PE 在
Matrix 计算窗口内为 61,788,160/62,108,032=**99.48%**，因此应优先减少重复读取、扩大连续
burst 并增加 DMA/Matrix/Complex 并行。

### 5.3 历史阶段占比

在尚未合并 GQA 的 81,595,577-cycle 单位置路径中，Linear 占 44.73%，QK/PV 占 48.99%，
其他 Complex 算子合计约 6.28%。GQA 把 14 个 Query Head 按 2 个 KV Head 分组后，QK/PV
Matrix 调用从 672 次降为 96 次，总周期降至 48,023,109；此时 Linear 占 77.32%，QK/PV
占 12.01%，其余 Complex 占 10.68%。继续采用 L1 历史复用、跨投影依赖恢复、MQR3 参数压缩、
跨层 Q 预取和双 AR 流后，position-0 降到约 36.15M cycle。

表 4  DDR SoC 首 token 阶段与利用率

| 指标 | 实测值 | 对性能的含义 |
| --- | ---: | --- |
| 程序周期 | 87,821,021 | 1.13868 token/s@100 MHz |
| 24 层主体 | 75,923,763（86.45%） | 主要优化对象 |
| LM head/尾部 | 11,897,258（13.55%） | 需配合 MQR4 vocabulary 分片 |
| DDR 有效吞吐 | 3.0818 byte/cycle | 仅达到理论带宽 38.52% |
| DMA/Matrix overlap | 5,957,126（6.78%） | 指令流并行不足 |
| PE 计算窗口利用率 | 99.48% | PE 内部已不是首要瓶颈 |

表 5  主要阶段优化效果

| 阶段 | 总周期 | 变化原因 |
| --- | ---: | --- |
| 逐 Head QK/PV | 81,595,577 | K/V 被不同 Query Head 重复搬运 |
| GQA 分组 | 48,023,109 | 同一 K/V 面板供 7 个 Query Head 复用 |
| GQA L1 历史复用 | 45,048,646 | 每层每个历史 K/V pair 只 gather 一次 |
| 连续补槽 | 44,499,903 | 32-entry task table 完成即补充 |
| 恢复投影内部依赖 | 40,927,564 | 增加 DMA/Matrix 重叠 |
| MQR3 与跨层预取 | 37,802,703 | 缩小参数流并预取下一投影 |
| 双 AR | 36,147,372 | 隐藏相邻 DDR burst 的首响应延迟 |

## 6 与硬件实现的符合程度

### 6.1 已可直接执行的部分

- Matrix 已支持 W4A8、AWQ group-128、affine zero-point 校正和 8-PE 两 phase 执行；
- DMA 支持 DDR→L1 连续突发，并已增加一笔 following-burst look-ahead；
- 1 MiB L1 使用 16 个 1R1W bank，编译器负责 bank 地址和张量存活区间；
- Complex 已包含 RMSNorm、RoPE、Softmax、SwiGLU/SiLU、残差、统计分片以及 FP32
  ADD/SUM/MAC；Mixed FMA 实现已同步到主仓库；
- 静态程序、task FIFO、event 依赖和 DDR timing SoC 仿真入口已经存在。

### 6.2 尚需完成的同构部分

MQR4 CModel 已形成 opcode 48、256-byte Descriptor v1 和 FULL golden 的静态最小闭环；driver、
assembler 与 CModel 定向测试已经通过。v1 要求完整输出行的 A8 scratch、I128 accumulator 与
输出归一化状态同时可见，因此不能承载 1 MiB L1 下的 vocabulary-wide LM head。Descriptor v2
已冻结 PREP、ACCUM、REDUCE、FINAL 四阶段、64-byte persistent state 和 32-byte tile summary，
RTL 已有 opcode 保留、descriptor decoder、128-bit summary reduction 与最终 RNE primitive；尚未
接入完整 Matrix controller、DMA staging 和对话程序。在该闭环完成前，不能声称 SoC 已应用
v20 数值合同。

动态 INT16 输出还需要跨多个 N=16 tile 的 row absmax 归约。建议把宽结果先写入 L1 scratch，
完成整行最大值后再执行一次流式压缩；若每个 tile 独立选择 scale，后续层无法使用一个一致的
token row scale。

### 6.3 不应进入运行关键路径的内容

- 离线 ridge、clipping 搜索、teacher hook 和 QAT 只在模型编译阶段运行；
- 常规 AWQ group scale 不使用 Complex FP32 MAC；
- CPU 不扫描大张量、不执行大规模 memcpy，也不逐 group 计算动态 scale；
- CPU 只负责 tokenizer、Top-K 小集合采样、会话控制和 UART；
- UART 输出采用 token FIFO，在 NPU 计算下一个 token 时发送上一个 token。

## 7 KV cache 与长对话性能

Qwen2.5 采用 2 个 KV Head。KV cache 应按 layer、K/V、head 和 position 连续存放，位置增长只追加
新 K/V，不重复生成历史。每层处理当前 token 时，历史 K/V 按连续 DDR burst 分片读入 L1；
同一个 KV Head 的数据同时供 7 个 Query Head 使用。QK、分片 Softmax 统计和 PV 应形成流水，
避免每个历史位置生成一组独立短命令。

在 1024-token 测试中应逐 token 记录：保留历史长度、KV 读取 byte、QK/PV cycle、DMA/Matrix
重叠、PE active slot、Complex cycle 和 UART cycle。三轮平均速度按实际生成 token 数计算，
prompt prefill 与 decode 分开报告。最终条件为：DDR timing 开启，三轮总计最多 1024 个生成
token，平均不低于 2 token/s，并以单 token 2.1 token/s 作为优化目标。

## 8 下一阶段执行顺序

1. 完成 MQR4 v2 PREP/ACCUM/REDUCE/FINAL controller、DMA staging 与逐元素 ABI 对照；
2. 让 `qwen25-cmodel-chat` 真正执行 v20/MQR4，先完成“你好”首 token，再运行完整长对话；
3. 用 M>1 分块 prefill，避免每个 prompt position 重读全部权重；
4. 以已通过的旧 MQR3 SoC 首 token 为性能基线，将同一数值图压到不高于 47,619,048 cycle；
5. 按 telemetry 优先提升 DDR burst 效率与 DMA/Matrix overlap，再复测 MQR4 SoC 数值一致性；
6. 增加 CPU UART token FIFO，使输出和下一 token 推理并行；
7. 通过首 token 数值与 2.1 token/s 后，后台启动三轮完整中文对话并保存日志；
8. 长对话精度若仍不合格，再进入 block 联合重构、少数敏感层混合精度或轻量 QAT，不再进行
   独立 Linear scale-only 迭代。

## 9 可复核证据

- CModel 双 AR position-0：`.work/logs/qwen25_static_full_mqr3_all_layer_cross_q_prefetch_1m_dual_ar_position0_20260912.log`；
- 当前完整 CModel：远端 `/tmp/transformer_npu_cmodel_27tps/.work/qwen25_static_prompt_batched_1m/full_prefill_feedback_batched.log`；
- v20 事实测试：远端 `.work/logs/qwen25_cpu_v20_bias_runtime_fact_gate_remote_20260912.json`；
- v20 开放三轮：远端 `.work/logs/qwen25_cpu_v20_bias_runtime_open_three_turn_1023_remote_20260912.log`；
- 已完成 SoC DDR 首 token：`/media/proj_tmp/Transformer_NPU_soc_ddr_first_token/.work/logs/qwen25_soc_numeric_ddr_bc57eb9_local_20260912.log`；
- Python AWQ CPU 两 token 流式参考：远端 `.work/logs/qwen25_python_awq_cpu_nihao_two_token_stream_20260912.log`；
- v20 MQR4 首 token：远端 `.work/logs/qwen25_mqr4_v20_nihao_1token_{stdout,metrics}_20260912.log`；
- 同包 CPU 首 token：远端 `.work/logs/qwen25_mqr4_v20_nihao_cpu_1token_{stdout,metrics}_20260912.log`；
- 详细实验历史：[LLM量化推理优化.md](LLM量化推理优化.md)；
- 周期演进：[Qwen2.5-0.5B计算耗时与性能缺口分析.md](Qwen2.5-0.5B计算耗时与性能缺口分析.md)；
- 硬件差距：[Qwen2.5-W4A8硬件映射与性能风险审查.md](Qwen2.5-W4A8硬件映射与性能风险审查.md)。

## 参考文献

[1] QQQ: Quality Quattuor-Bit Quantization. 2024. <https://arxiv.org/abs/2406.09904>  
[2] Xiao G, Lin J, Seznec M, et al. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. ICML 2023. <https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf>  
[3] Yao Z, Yazdani Aminabadi R, Zhang M, et al. ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers. NeurIPS 2022. <https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf>  
[4] Lin J, Tang J, Tang H, et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. 2023. <https://arxiv.org/abs/2306.00978>  
[5] Shao W, Chen M, Zhang Z, et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. 2023. <https://arxiv.org/abs/2308.13137>  
[6] Lin Y, Tang H, Yang S, et al. QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving. 2024. <https://arxiv.org/abs/2405.04532>  
[7] Kim M, Lee S, Kim S, et al. I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models. 2024. <https://arxiv.org/abs/2405.17849>  
[8] Liu Z, Oguz B, Zhao C, et al. LLM-QAT: Data-Free Quantization Aware Training for Large Language Models. Findings of ACL 2024. <https://aclanthology.org/2024.findings-acl.26/>
