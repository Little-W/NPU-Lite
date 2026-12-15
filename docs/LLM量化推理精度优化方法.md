# LLM量化推理精度优化方法

## 摘要

面向 Qwen2.5-0.5B-Instruct AWQ 模型，计算主干采用 W4A8：Decoder 保留原生 group-128 affine W4 编码和零点，激活使用逐 token 动态对称 INT8，组部分和采用整数乘数、公共指数宽累加与最终一次最近偶数舍入。线性输出使用动态二次幂 INT16 尺度。LM Head 与 Decoder 的来源不同：tied LM Head 来自高精度 embedding，必须单独离线量化，不能把全部权重都表述为“原生 W4”。

精度优化包含三个相互独立的任务：确定数值执行规则，保证离线重构与真实运行一致，以及检验完整模型的中文回答和事实记忆。实验表明，逐 Linear 重构、裁剪搜索和局部 MLP 改善均不足以保证多轮回答正确；逐输出通道 LM Head 尺度是已找到的关键修复。另一组 168 投影实验虽使平均 NMSE 降低 8.24%，但整模 KL 和事实完整性检查没有同时改善，候选未获接受。已核验的 CPU 三轮记录正常停止并消除了若干量化路径新增的伪造术语，但源模型本身仍会混淆训练与推理。CModel 完整 ChatML 前缀已得到与同包 CPU 一致的“你好！”两个输出 token；所列 SoC 实测只覆盖一个孤立输入位置，不能代表完整中文长对话或实际 32K 历史验收。

逐次修改、执行命令、失败候选与运行输出保存在[量化实验日志](logs/LLM量化推理优化.md)，原始文件与校验值见[证据索引](logs/LLM量化报告证据索引.md)。本报告只汇总可复核的方法与结果，不把不同模型包和后端的记录合并成同一发布配置。

另有一组独立同输入校准研究，覆盖 168 个投影、两组文本 PPL、完整词表 KL 和事实复述检查。其权重包、输入样本和执行配置与固定历史、CModel 及 SoC 测试不同，以下结果分别统计，不跨组排序。语料划分与完整机器结果见[独立精度对照报告](reports/量化推理精度仿真对比与改进算法报告_20261013.md)。

## 1. 研究范围与参照关系

### 1.1 三种参照不能混用

| 参照 | 权重与计算 | 用途 |
| --- | --- | --- |
| 原始高精度模型 | 原始 BF16/FP16 权重，高精度算子 | 测量原生模型质量 |
| Python AWQ 浮点算子参照 | 已量化 AWQ 权重还原后，以高精度算子推理 | 分离 AWQ 权重误差与追加 A8/整数输出误差 |
| CPU W4A8 数值参照 | 相同 W4、A8、尺度与舍入规则 | 快速检验部署量化设计，并与 CModel/RTL 对照 |

已有“你好”固定历史和开放三轮对照主要使用第二种参照。它不是未经量化的原始模型；AWQ 已经引入的权重误差不能由这些对照测得。CPU 参考实现中的 FP32 block 运算也不等于整个模型已完成纯整数推理。

高精度参照、CPU、CModel 与 SoC 使用相同 tokenizer、ChatML 模板、历史 token、位置编号与停止条件。自由采样的差异同时受到数值误差、采样顺序和不同历史影响，因此固定历史诊断与完整对话验证分开进行。

### 1.2 符号与数据格式

线性层采用行向量定义：

$$
Y=XW+b,\qquad X\in\mathbb R^{T\times K},\quad W\in\mathbb R^{K\times N}. \tag{1}
$$

$t$ 为 token 行，$i$ 为输入通道，$j$ 为输出通道，$g$ 为输入方向的权重组。组长 $H=128$，组数 $G=\lceil K/H\rceil$。$q$ 表示整数编码，$s>0$ 表示真实值/整数单位的尺度，$z$ 表示 affine 零点。RNE（round to nearest, ties to even）表示最近偶数舍入；饱和在指定输出格式范围内执行。

## 2. W4A8 的数值执行规则

### 2.1 原生 W4 与有符号乘法叶

AWQ 权重还原为：

$$
\widehat w_{i,j}=s^W_{g,j}(q^W_{i,j}-z^W_{g,j}),\qquad q^W,z^W\in\{0,\ldots,15\}. \tag{2}
$$

$q^W-z^W$ 的范围是 $[-15,15]$，不能普遍放入 signed INT4。部署保持四位原码时，将硬件坐标改成 $c_{i,j}=q^W_{i,j}-8\in[-8,7]$，零点改成 $z'_{g,j}=z^W_{g,j}-8$，于是：

$$
P_{t,g,j}=\sum_{i\in g}q^A_{t,i}c_{i,j}-z'_{g,j}S_{t,g},\qquad
S_{t,g}=\sum_{i\in g}q^A_{t,i}. \tag{3}
$$

该式与 $\sum q^A(q^W-z^W)$ 精确相等。乘法叶执行 INT8×signed INT4，组结束时使用激活整数和做零点校正；不是将中心化后的五位数截成四位。压缩存储仍为每字节两个 W4 数据，奇数元素只填充尾部半字节。

不重新编码 Decoder W4 可以避免追加一次权重舍入，但不意味着原码是对新 A8 算法的全局最优解。码、零点、分组与通道次序必须共同保持，单独保存某一项不够。

### 2.2 逐 token 动态 A8 与裁剪

每个 Linear 输入行采用：

$$
s^A_t=\max\!\left(\frac{\alpha_l\max_i|x_{t,i}|}{127},2^{-24}\right),\qquad
q^A_{t,i}=\operatorname{clip}_{[-128,127]}\operatorname{RNE}(x_{t,i}/s^A_t). \tag{4}
$$

$\alpha_l\in(0,1]$ 是编译期为投影 $l$ 选择的常量。动态统计只生成一个行尺度，量化本身仍需要完整行最大值。运行时不能把需要整行统计的 A8 任意改成逐 tile 的不同尺度。

这个编码范围有一个额外负值。误差分析按实际区间 $[-128s^A_t,127s^A_t]$ 进行，而非假定两端完全对称。未饱和元素的还原误差不超过 $s^A_t/2$。将 $x$ 投影到此区间得到 $x_c$，则一般有：

$$
|s^A_tq^A-x|\le |x_c-x|+s^A_t/2. \tag{5}
$$

第一项为裁剪误差，第二项为离散舍入误差。减小 $\alpha$ 会改善大多数非异常元素的分辨率，同时增加异常值的裁剪误差，所以不存在适用于全部投影的统一最佳值。零行由最小尺度与零编码处理，不能除以零。

硬件中的动态 A8 还必须遵守具体 FP32 序列：`absmax × clipping`、乘固定 FP32 `1/127`、近似倒数、逐元素 FP32 乘法、整数 RNE。理想公式不能替代这些中间舍入；CPU 与重构工具的特征实现见[硬件数值合同](CPU与CModel硬件数值合同.md)。

### 2.3 组部分和的位宽证明

由 $|q^A|\le128$、$|q^W-z^W|\le15$ 可得：

$$
|P_{t,g,j}|\le128\times128\times15=245760. \tag{6}
$$

因此完整 affine group-128 部分和至少需要 signed 19 bit。16-bit 累加不能无条件容纳它；小累加器只适用于已证明更短归约长度或分段进位的组织。原始 signed INT4 部分积归约与零点修正的中间值也分别检查。现有 INT32 组部分和提供余量，但余量不能代替较宽 K 总和与缩放的溢出验证。

### 2.4 联合系数对照合同：公共指数与动态 INT16

本节保留历史 CPU 联合编码 $s_A s_W$ 的对照推导。正式硬件数值参照使用第 2.5 节的静态 W 因子与最终 token 缩放，不能把两种编码顺序的局部误差或实验结果混合归因。

已实现的严格 CPU 合同首先组合 $r_{t,g,j}=s^A_ts^W_{g,j}$。对 $r=m2^e$、$m\in[1/2,1)$，构造正 Q31 乘数 $M=\lfloor m2^{31}+1/2\rfloor$、右移量 $N=31-e$；若 $M=2^{31}$ 则同步调整尾数与指数。系数形成时的舍入和最终数据 RNE 是不同操作，不能混为一谈。

公共指数模式选择列指数 $n_{t,j}=\min_gN_{t,g,j}$，并在此指数重新计算各组整数系数：

$$
\overline M_{t,g,j}=\operatorname{RNE}(r_{t,g,j}2^{n_{t,j}}),\qquad
T_{t,j}=\sum_gP_{t,g,j}\overline M_{t,g,j}. \tag{7}
$$

此时 $T_{t,j}2^{-n_{t,j}}$ 表示该列近似真实值。将各列对齐到行指数 $R_t=\max_j n_{t,j}$：

$$
V_{t,j}=T_{t,j}2^{R_t-n_{t,j}},\qquad
B_t=\max_j|V_{t,j}|. \tag{8}
$$

选择满足 $B_t\le32767\,2^{d_t}$ 的最小合法右移 $d_t\ge1$，并执行：

$$
s^Y_t=2^{d_t-R_t},\qquad
q^Y_{t,j}=\operatorname{sat}_{16}\operatorname{RNE}(V_{t,j}2^{-d_t}),\qquad
\widehat y_{t,j}=q^Y_{t,j}s^Y_t+b_j. \tag{9}
$$

式（9）是所核验 CPU 合同的 bias 顺序：bias 在动态 INT16 归一化后以 FP32 添加。提前把 bias 加入宽域会改变 $B_t$、$d_t$ 和其他列的尺度，不能宣称等价。静态 SoC/CModel 的 bias 后处理也必须按同一数值顺序对照。

对非零 $B_t$，动态二次幂尺度通常位于满足输出范围的最小理想尺度与其两倍之间；在 $d_t\ge1$ 下限起作用时，此两倍关系不保证成立。理想 A8 absmax 尺度、FP32 尺度、二次幂 INT16 尺度分别定义，不能互相替换。

### 2.5 静态权重因子与最终一次 token 缩放

在真实数域，token 尺度可以精确提出：

$$
y_{t,j}=s^A_t\sum_gP_{t,g,j}s^W_{g,j}+b_j. \tag{10}
$$

硬件友好的组织先离线编码 $s^W_{g,j}\approx M^W_{g,j}2^{-N^W_{g,j}}$，选择公共指数 $C_j\ge\max_gN^W_{g,j}$，得到：

$$
U_{t,j}=\sum_gP_{t,g,j}M^W_{g,j}2^{C_j-N^W_{g,j}},\qquad
\widehat y_{t,j}\approx U_{t,j}M^A_t2^{-C_j-N^A_t}+b_j. \tag{11}
$$

式（11）中指数对齐是左移，不丢失组乘积低位；token 的动态因子只在合并后应用一次。若改用右移，必须保存舍弃位或将该误差计入，不能再称“组间无舍入”。

式（7）与式（11）不是自动逐位相等：$\operatorname{RNE}(s_As_W2^n)$ 一般不等于分别量化两个尺度后相乘。CPU 严格参照、静态 profile、动态状态和 RTL 最终选用的整数顺序必须一致，允许的差异必须量化并独立验证。静态因子提取是可降低动态参数和乘法次数的组织方法，不是证明现有全部包已经按此方法执行。

### 2.6 尾数压缩与宽累加容量

某一 profile 若严格满足 $M^{31}=2^7M^{24}$，则有：

$$
P M^{31}2^{-N}=P M^{24}2^{-(N-7)}. \tag{12}
$$

这种变换精确减少乘数位数，并同步改变指数。它只适用于低七位确实为零的参数；任意动态 Q31 系数不能根据历史统计直接截低位。64×24 乘法可拆成两个 32×24 limb 后按位权合并，不需要通用 128×128 乘法器。

对于式（11），记静态系数上界为 $M_{g,j}^{\max}$，宽和的绝对值上界为：

$$
B^U_j=\sum_gB^P_{g,j}M_{g,j}^{\max}2^{C_j-N^W_{g,j}},\qquad
b_U\ge1+\left\lceil\log_2(B^U_j+1)\right\rceil. \tag{13}
$$

需要另加列间对齐、token 乘法和可选 bias 的上界。CPU golden 的 128-bit 中间值用于检测正确性，不意味着硬件必须使用相同宽度。历史 64～72 bit 估计也不是通用证明；最终用实际 profile 的尾数、指数差、组长与列对齐逐层推导，超出时显式拒绝或选择更宽配置。

## 3. 误差来源与传播

### 3.1 单次最终舍入的收益与限制

记已缩放、以输出整数单位表示的组贡献为 $a_g$。逐组舍入与最终一次舍入分别为：

$$
q_{\mathrm{group}}=\sum_g\operatorname{RNE}(a_g),\qquad
q_{\mathrm{final}}=\operatorname{RNE}\!\left(\sum_ga_g\right). \tag{14}
$$

在没有饱和和其他截断时，前者相对精确组和的绝对误差最多 $G/2$ LSB，后者最多 $1/2$ LSB。若额外假设各组舍入误差独立且均匀分布，则方差由 $G/12$ 降至 $1/12$；这是噪声模型，不是实测或普遍成立的独立性结论。

对 down projection 的 $K=4864$、$H=128$，$G=38$。逐组舍入的最坏值为 19 LSB，在上述独立模型下标准差为 $\sqrt{38/12}=1.7795$ LSB；最终一次舍入的对应值为 0.5 与 0.2887 LSB。

最终一次舍入不消除激活裁剪、W4 编码和尺度近似误差。对于式（7）的系数误差 $\delta r_g$，仍有：

$$
|\Delta y_{\mathrm{scale}}|\le\sum_g|P_g|\,|\delta r_g|,
\qquad |\delta r_g|\le2^{-n_j-1}. \tag{15}
$$

宽加法完全精确的前提是不存在溢出；发生溢出后，舍入误差上界不再有意义。

### 3.2 线性层与残差递推

采用式（1）的方向，$\widehat X=X+E_X$、$\widehat W=W+E_W$，则：

$$
\widehat X\widehat W-XW=E_XW+XE_W+E_XE_W. \tag{16}
$$

在兼容矩阵范数下，上界为 $\|E_X\|\|W\|+\|X\|\|E_W\|+\|E_X\|\|E_W\|$，再加尺度、舍入和函数近似误差。这说明相同元素 MSE 在不同权重方向上可能得到不同输出误差。

对 pre-norm 残差块 $h_{l+1}=h_l+F_l(\mathrm{Norm}(h_l))$，一阶误差为：

$$
e_{l+1}\approx A_le_l+\eta_l,\qquad
A_l=I+J_{F_l}J_{\mathrm{Norm},l}. \tag{17}
$$

若 $\|A_l\|\le\rho<1$ 且 $\|\eta_l\|\le\eta$，则 $\|e_L\|\le\rho^L\|e_0\|+\eta(1-\rho^L)/(1-\rho)$。但实际 Transformer 不保证这个条件；$\rho=1$ 的一般上界随层数增加，$\rho>1$ 还可能放大误差。因此定点推理可以达到可接受精度，却不能声称误差会无条件自动消失。

### 3.3 RMSNorm、Attention 与 SwiGLU

RMSNorm 写作 $f(x)=D_\gamma x/r$，$r=\sqrt{\|x\|^2/d+\epsilon}$，其 Jacobian 为：

$$
J_f=D_\gamma\left(\frac I r-\frac{xx^T}{dr^3}\right),
\qquad\|J_f\|_2\le\frac{\|\gamma\|_\infty}{r}. \tag{18}
$$

归一化在部分方向抑制扰动，但输入幅度很小时，$1/r$ 仍可能很大。这支持平方和与 rsqrt 的较高精度处理，不构成全部 FP32 block 都能修复错误 Linear 的证明。

Attention 的 $S=QK^T/\sqrt d$ 满足：

$$
\Delta S=\frac{\Delta QK^T+Q\Delta K^T+\Delta Q\Delta K^T}{\sqrt d}. \tag{19}
$$

对单行概率 $p=\mathrm{softmax}(s)$，$J_p=\operatorname{diag}(p)-pp^T$，其谱范数不超过 $1/2$：每行对角值与非对角绝对值之和为 $2p_i(1-p_i)\le1/2$，对称矩阵的谱界因此成立。局部 Softmax 不必放大二范数，但 Q/K 范数、V 误差、输出投影与残差仍可放大最终偏差。$\Delta(PV)=\Delta P\,V+P\,\Delta V+\Delta P\,\Delta V$，故仅优化 Q/K/V 的独立 Linear 误差不保证 attention 输出改善。

对 $u=\mathrm{SiLU}(g)\odot v$，一阶扰动为：

$$
\Delta u\approx\operatorname{diag}(v)\operatorname{diag}(\mathrm{SiLU}'(g))\Delta g
+\operatorname{diag}(\mathrm{SiLU}(g))\Delta v. \tag{20}
$$

较大的 gate/up 元素会放大另一输入的误差；down 应消费真实量化 SwiGLU 输入，不能用高精度 teacher 的输入替代。需要共同优化三投影，而非期待 down 的单独尺度拟合抵消全部误差。

### 3.4 Logits 排序与自回归

若两个候选的高精度 logit 间隔为 $\Delta>0$，且各自误差绝对值不超过 $\varepsilon$，只有 $\Delta>2\varepsilon$ 才能保证排序不变。接近的候选翻转不一定改变句意，但第一处分叉后，后续条件历史已经不同，不能再把全部文字差异解释为同一输入下的误差积累。

teacher forcing 使两端写入相同 KV token。它用于数值诊断；自由采样用于检查主题、事实、记忆与结束行为。两种测试互相补充，不互相替代。

## 4. 校准与重构方法

### 4.1 固定码本与 SmoothQuant 的区别

对正对角矩阵 $D$，高精度等价变换为 $XW=(XD^{-1})(DW)$。SmoothQuant 通过离线通道缩放降低激活异常值影响，原论文主干为 W8A8。[SmoothQuant](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf)

固定一个 W4 group 的编码 $c_i=q_i-z$，若希望仅修改单一尺度以表示各输入通道因子 $f_i$，最小二乘解为：

$$
s'_W=s_W\frac{\sum_i c_i^2 f_i}{\sum_i c_i^2}. \tag{21}
$$

当非零 $c_i$ 对应的 $f_i$ 不相同时，$s'_Wc_i$ 不可能同时等于 $s_Wc_if_i$。因此“权重不改码、Norm gamma 却逐通道除因子、只拟合一个 group scale”不是精确等价变换，必须经过输出重构验证。全零 group 的尺度拟合单独处理，不进行零分母除法。

### 4.2 基于实际 A8 特征的 ridge 重构

特征必须包含动态尺度：$\Phi_{t,g,j}=s^A_tP_{t,g,j}$。仅用 $P$ 拟合真实值会遗漏随 token 变化的单位。对固定输出列，扣除 bias 后的目标为 $y^*_j$，以原 scale $s^0_j$ 为正则中心：

$$
\min_{s_j}\|\Phi_js_j-y^*_j\|_2^2+\lambda_j\|s_j-s^0_j\|_2^2,
\quad
s_j=(\Phi_j^T\Phi_j+\lambda_j I)^{-1}(\Phi_j^Ty^*_j+\lambda_j s^0_j). \tag{22}
$$

实现按特征能量归一化正则强度，并将拟合比值限制在给定区间，例如 $[0.75,1.25]$。闭式解后裁剪是可行性投影，并非严格的带约束 ridge 最优解；候选还需重新经过整数系数编码、动态输出尺度与实际 bias 次序验证。

训练和保留样本按会话前缀分离。历史兼容性检查的 relative-L2 ≤0.25 只是拦截明显特征失配的安全条件，不是精度合格线；一个如此大的误差也可能导致对话失败。

另一项固定码本候选同时拟合尺度比 $a_j$ 与输出补偿 $\beta_j$。令 $F_j$ 为按基础 group scale 归一化后的实际 A8 特征，$y_j^*$ 为高精度目标，正则项约束尺度比靠近 1：

$$
\min_{a_j,\beta_j}\|F_ja_j+\beta_j\mathbf1-y_j^*\|_2^2+\lambda_j\|a_j-\mathbf1\|_2^2.
$$

对 $F_j$ 和 $y_j^*$ 做样本均值中心化，记为 $F_{c,j}$、$y_{c,j}$，可先求：

$$
a_j=(F_{c,j}^{T}F_{c,j}+\lambda_jI)^{-1}
(F_{c,j}^{T}y_{c,j}+\lambda_j\mathbf1),\qquad
\beta_j=\bar y_j-\bar F_j a_j.
$$

$a_j$ 随后投影到允许的尺度比区间，$\beta_j$ 必须在投影后重新计算。这个顺序给出带尺度范围约束的可用候选，不等同于完整求解 box-constrained ridge。$\beta_j$ 还增加每个输出通道的补偿数据与加法；若目标指令集没有对应整数偏置参数，这项软件候选不能直接视为无额外硬件成本的加速方法。

### 4.3 裁剪搜索与严格运行一致性

每投影在 $\{1,0.995,0.99,0.98,0.97,0.95\}$ 中选择裁剪参数。每个候选重新生成 A8、组部分和、整数系数和最终输出；保留集选择不能复用训练误差。

严格检查逐项比较：W4/zp、输入 A8 与 scale、校正前后组部分和、系数和指数、宽和、行最大值、INT16 code/scale，以及 bias 后结果。矩阵布局、转置、通道置换、gamma 变换与 padding 都是计算定义的一部分。浮点 ridge 特征只是优化近似，不允许作为最终执行结果。

### 4.4 MLP 与 Attention 联合目标

MLP 采用行向量定义：

$$
B_{\mathrm{MLP}}(h)=h+
\left[\mathrm{SiLU}(xW_g+b_g)\odot(xW_u+b_u)\right]W_d+b_d,
\quad x=\mathrm{Norm}(h). \tag{23}
$$

联合变量包括三组 scale 与裁剪，目标为残差后的完整 block：

$$
\mathcal L_{\mathrm{block}}=
\frac{\|\widehat B_\theta(h)-B^*(h)\|_F^2}{\|B^*(h)\|_F^2+\delta}
+\lambda_s\sum_l\|\log(s_l/s_l^0)\|_2^2. \tag{24}
$$

优化输入使用真实部署路径，固定码本；可用直通估计辅助求梯度，但最终选择仍用严格整数前向。Attention 对 Q/K/V/O、RoPE、mask、历史 KV 与残差共同构造对应目标。Joint MLP 已有候选实验；完整 Attention 联合优化和全局 logits 目标没有在所列证据中完成，不能作为已实现效果描述。

### 4.5 固定历史 logits 与完整对话验收

高精度与候选 logits 经相同温度 $\tau$ 得到 $p^*,p_\theta$，可定义：

$$
\mathcal L_{\mathrm{logit}}=\tau^2\sum_vp_v^*\log\frac{p_v^*}{p_{\theta,v}},\qquad
E_{\mathrm{gap}}=\frac1{|\mathcal K|}\sum_{v\in\mathcal K}|(z_v-z_{\max})-(z_v^*-z_{\max}^*)|. \tag{25}
$$

$\mathcal K$ 为预先确定的候选集合。只保存 top-k 时，不能计算完整词表 KL；重归一化 top-k 的 KL 必须注明。已有实验主要提供 top-1、top-32 重合与公共候选 gap MAE，不能补写不存在的完整 KL 数据。

最终三轮检查使用同一采样设置：temperature=0.7、top-p=0.8、top-k=20、repetition penalty=1.1、seed=42。每轮上限 341、总上限 1023，不等于实际生成满 1023。检查回答相关性、事实保持、干扰后的记忆、异常重复和自然停止；对源模型自身也出现的错误分别标注，不要求与高精度逐 token 相等。

## 5. 与已有文献方法的比较

| 方法 | 主要计算与优化方法 | 与本设计的关系和区别 |
| --- | --- | --- |
| [AWQ](https://arxiv.org/html/2306.00978v4) | 激活感知的低位宽权重量化，通过通道缩放保护重要权重；主要属于 weight-only 方法 | 原生 AWQ W4 是 Decoder 起点；其精度不能直接证明追加动态 A8 与 INT16 输出后的精度 |
| [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf) | 数学等价的通道缩放，重点解决 W8A8 激活异常值 | 借鉴离线平滑和动态范围处理；固定 W4 码本时不能任意折入逐通道变换 |
| [QQQ](https://arxiv.org/abs/2406.09904) | per-token A8，per-channel/per-group 权重，自适应平滑与 Hessian 补偿 | 激活粒度相同，但 QQQ 使用对称权重；其 GPU group kernel 包含 W4→FP16→INT8 转换，不能称为本项目 affine W4 部分和直接宽累加的相同实现 |
| [QServe / QoQ](https://arxiv.org/html/2405.04532v2) | 两级 progressive group quantization、INT8 中间权重、SmoothAttention 和低比特 KV | 支持量化与内核共同设计；需要专门生成分层整数系数，不能直接把任意既有 AWQ profile 当成同格式 |
| [OmniQuant](https://arxiv.org/html/2308.13137v3) | block-wise 误差目标，联合学习 weight clipping 与 equivalent transformation | 支撑从 Linear MSE 转向 block 目标；其参数空间更大，本项目固定码本限制使可优化能力更小 |
| [I-LLM](https://arxiv.org/html/2405.17849v2) | 面向整数执行的细粒度平滑、动态整数归一化与整数非线性 | 支撑低比特整数 LLM 的可行性；不是本项目整模型已通过纯整数或长上下文验证的证据 |
| 本项目 | 原生 affine W4、token A8、公共指数宽和、动态 INT16；尺度重构与逐输出 LM Head | 不在常规组循环逐次调用 FP32_MAC；但 CPU 某些 block/bias 仍保留浮点，逐后端部署一致性需单独验收 |

另一组独立整数研究还在相同 Qwen 模型上实现并比较了五种近期方法。APTQ+ 以 attention/FFN 目标和 Hessian 二阶信息进行权重校准；GoQuant 用正交双基表示权重；TR-PTQ 以共享整数 exp/log 原语处理非线性；KVarN 对历史 KV 作旋转和方差归一化后压缩；Flash 组合 W8A8、整数非线性与稀疏字典 KV。[7–11] 这些方法分别优化权重、非线性或缓存，不能只按 W4A8 的权重位数归为同一档。对应数值结果和位宽/存储代价见第 6.6 节；完整算法还原与 bit 精确测试细节见[整数方法对照报告](reports/NPU整数定点量化五篇近期文献Bit精确仿真报告_优化版_20261014.md)。

QQQ 的 GPU INT8 Tensor Core 与 FPGA/ASIC 的直接 4×8 乘法叶有不同成本结构；QServe 的 KV4 也不代表当前 KV 格式。论文中的模型、硬件、batch 与数据集不同，报告不把其 GPU 加速倍数换算成本 SoC 的 token/s。现有文献证明方案类型可行，具体精度仍须由本模型本配置验证。

## 6. 实验结果与解释

### 6.1 固定历史的数值对照

相同“你好”前缀、固定 30 个生成位置的 teacher-forcing 统计如下。该诊断固定每一步写入 KV 的 token，使后续位置保持同一历史；缺少独立原始统计文件的项目按归档报告引用，没有作为本轮新测量。

| 条件 | Top-1 一致/30 | Top-32 平均重合/32 | 公共候选 gap MAE | 结论 |
| --- | ---: | ---: | ---: | --- |
| FP32 组缩放参照 | 26 | 24.2000 | 1.27309 | 目标 token 位于 top-32 的位置数为 30/30；只表明局部数值接近 |
| 逐 token A8、宽整数和、动态 INT16 | 25 | 23.6000 | 未记录于汇总 | 短事实测试通过，开放回答未通过 |
| 扩展会话校准 | 25 | 23.9333 | 未记录于汇总 | top-k 有小幅变化，第三轮仍出现模板重复 |
| 实际启用 $α=0.98$ 裁剪 | 25 | 24.0000 | 未记录于汇总 | 局部改善有限，开放三轮未通过 |
| 严格运行合同、无输出重构 | 25 | 23.9667 | 1.37540 | 开放三轮未通过 |
| 联合 MLP 候选 | 24 | 24.1333 | 1.31738 | 候选重合与 gap 指标有改善，开放回答未改善 |

![图1 固定历史的 Top-1 和 Top-32 对照](_assets/llm_quantization_method/accuracy.svg)

图1 是不同算法条件的对照，不是时间趋势。Top-k 改善不能代替文字质量；30 个位置样本也不足以证明一般长对话精度。

### 6.2 局部重构与端到端失败

| 实验 | 局部指标 | 端到端观察 |
| --- | --- | --- |
| 扩展 O/down 重构 | held-out relative-L2 平均 0.02455818→0.02420543 | 第三轮模板重复，失败 |
| 全投影重构 | Q/K/V 未拟合 baseline relative-L2 为 0.83560/0.59817/0.49081 | 特征与真实运行失配；事实测试失败，不能部署 |
| 单独 block-aware down | fitted relative-L2 0.03030709→0.03318408 | 局部指标恶化，未导出候选 |
| 严格 joint MLP | 24 层中只接受第21层，relative-L2 0.035005626→0.0051409232 | 三轮开放回答仍失败 |

![图2 局部 MLP 改善与单独 down 退化](_assets/llm_quantization_method/block_error.svg)

图2 的两个子图分别使用各自的相同保留集；二者的绝对值不能跨实验比较。joint 第21层误差降低约85.31%，仍没有改善整模型回答，说明局部最优与全模型目标不同。

严格 CPU 与离线检查历史记录覆盖168个投影，报告的最大绝对差为0.0001220703125，最大 INT16 code 差为1。该结果是容差通过，不是逐 bit 完全一致；原始 JSON 当前证据目录缺失，因此以归档记录为依据，正式部署仍应补齐严格逐阶段对照。

### 6.3 LM Head 尺度粒度的关键影响

源 checkpoint 的 Decoder 已有原生 W4，而 tied LM Head 来自 FP16 embedding。将2016个词表输出列共用 W4 scale 会改变不同词的量化分辨率，直接损伤接近候选的排序。独立逐输出列尺度仍使用 W4 group-128，不增加权重位宽。

| Decoder / LM Head 条件 | Top-1 一致/30 | teacher 目标平均名次，0为第一 |
| --- | ---: | ---: |
| 原生 AWQ / 2016列共享尺度 | 24 | 0.3667 |
| 原生 AWQ / 每输出列独立尺度 | 25 | 0.3333 |
| 重新 SmoothQuant 编码 / 每输出列独立尺度 | 22 | 0.6000 |

原生 AWQ+逐输出列 LM Head 的事实测试输出“已记住。”、`314159`、`Qwen 314159`，三轮全部自然结束。开放测试的三轮也结束，第三轮给出五条建议；旧错误中的“神经人算”“NPU桌面”等未再出现。其第二轮仍把训练与推理混淆，Python AWQ 参照也有类似问题，所以可支持“修复特定新增错误”，不能支持“全部回答事实准确”。

在后续同采样检查中，逐输出列 LM Head correction 将“你好”的首个生成片段由 `Hello` 改为 `你好`，独立确认重复得到同一结果。该变化只证明特定 CPU 参数包的首 token 排序得到修正，不能替代完整长会话评价，也不能据此认定该 correction 已进入所有静态 SoC 参数包；具体包和采样条件列于量化实验日志。

逐列参数镜像由34048 B增至4254208 B，额外4220160 B，约为236 MiB权重镜像的1.71%。在800 MB/s理想带宽下，新增搬运至少5.28 ms/token；参数预取和无损压缩可以减轻它，跨词表共享尺度会重新引入已观测的排序问题。

### 6.4 CModel 与 SoC 的实际覆盖

| 测试 | 数值结果 | 实际覆盖 |
| --- | --- | --- |
| CModel完整ChatML“你好” | prompt末端108386=`你好`，反馈6313=`！`，与CPU同包一致 | 30个真实prompt位置+1个反馈位置，不是长对话 |
| SoC单位置DDR时序测试 | 输入151644，输出21467，与同包expected相等 | 一孤立位置，81405条命令；不是“你好”对话 |
| CPU配置32K的事实三轮 | 保持314159及Qwen，正常结束 | 上限32768；实际历史远短于32768 |

CModel 的 31 项完整程序共 1,167,962,417 周期，其中 prefill 为 1,129,932,966 周期，最后反馈位置为 38,029,451 周期。SoC 孤立位置程序为 51,333,024 周期，完整 turn 计数区间为 51,365,366 周期；两者分别报告，不能混作同一计时范围。

![图3 历史数值程序的100MHz周期等效速度](_assets/llm_quantization_method/performance.svg)

| 数值程序 | 周期 | 100 MHz周期等效token/s | 使用限制 |
| --- | ---: | ---: | --- |
| CModel单位置发布数值图 | 36833039 | 2.71495 | 来自历史性能记录；孤立位置 |
| CModel完整prompt后反馈位置 | 38029451 | 2.62954 | 原始prompt日志；带30-token历史 |
| SoC单位置程序，DDR timing=1 | 51333024 | 1.94806 | 原始SoC日志；不含完整真实prefill |
| SoC同一turn完整计数区间 | 51365366 | 1.94684 | 仍是数值基准，不是完整文字输出体验 |

这些值按 $f/C$ 计算，是仿真周期折算的硬件速度，不是宿主机运行速度。SoC日志宿主墙钟约1425.21 s，不能与1.95 token/s混写。各条程序的指令、历史与周期模型不同，图3不表示同输入下的硬件加速倍数，也不能证明最新RTL达到2 token/s。

同一SoC数值测试读取265521040 B，按51333024周期计算有效读带宽约517.25 MB/s，为64-bit/100MHz理想带宽的64.66%。PE计算窗口有效槽为26834944/27157504=98.81%，DMA与Matrix重叠35010552周期。高计算窗口利用率与较低整token带宽效率可以同时存在，不能据此认定增减PE一定改善完整推理。

### 6.5 独立同输入精度对照

固定码本校准实验使用独立锁定的权重、tokenizer、输入样本和逐项参照，单独评价固定 affine W4 码本下的校准改进。其高精度权重与 AWQ checkpoint 分别校验，校准集、保留集、测试文本和评分程序也独立确定。因此下表仅在本组内比较，不与前述固定历史会话或周期数据排序。

168 个 Decoder Linear 投影使用 12 条中英文校准文本、6 条保留文本和另 12 条局部测试文本；每个投影最多抽取 16 行。权重 group 大小为 128，逐投影拟合与保留测试的定义见独立报告。改进候选固定原 W4 code/zero point，拟合 group scale、裁剪比例和输出补偿项；不重新编码权重。该组结果以 AWQ 高精度算子输出为参照：

| 方法 | 平均 NMSE | 中位 NMSE | 平均相对 L2 |
| --- | ---: | ---: | ---: |
| 项目基础 W4A8 | 0.00042734 | 0.00026141 | 0.017665 |
| 固定码本尺度重构 | 0.00043741 | 0.00022831 | 0.017315 |
| 尺度、裁剪与均值补偿 | 0.00039210 | 0.00022250 | 0.016578 |

末项相对基础方案的平均 NMSE 降低 8.24%；普通尺度重构的平均 NMSE 则增加 2.36%。后者说明仅报告中位数会掩盖少数投影退化。独立测试不是拟合用的保留集，且局部 168 个投影的平均值不给出整模精度结论。

![168 个投影的局部误差分布与三种固定码本方案](reports/_assets/quant_accuracy_20261013/fig03_project_layers.png)

图4 固定码本校准在 168 个投影上的测试结果

整模评分覆盖 12 条自编文本的 464 个 next-token 位置，以及 WikiText2 raw-v1 首批 2048 个输入 token 中 2032 个评分位置。两组文本分别使用自己的高精度参照，不能跨文本集合比较绝对 PPL。

| 方法 | 自编文本 PPL | WikiText2 子集 PPL | 相对原始模型的 KL | Top-1 一致率 |
| --- | ---: | ---: | ---: | ---: |
| 原始高精度 | 70.2308 | 32.2085 | — | 100.00% |
| AWQ 权重、高精度算子 | 79.2002 | 39.0323 | 0.18674 | 73.71% |
| 项目基础 W4A8 | 93.3738 | 45.4547 | 0.39700 | 62.07% |
| 固定码本尺度重构 | 92.7528 | 44.4010 | 0.40617 | 61.21% |
| 尺度、裁剪与均值补偿 | 92.2819 | 44.6879 | 0.41539 | 63.58% |

![两组固定文本上的完整模型困惑度对照](reports/_assets/quant_accuracy_20261013/fig06_full_ppl.png)

图5 两组文本使用各自高精度参照计算的 PPL

改进候选相对于项目基础方案，自编文本 PPL 降低 1.17%，WikiText2 子集 PPL 降低 1.69%，Top-1 一致率增加 1.51 个百分点；但 KL 由 0.39700 升至 0.41539。候选在另一组 AWQ teacher 相对评分中 NLL 有所下降，而 KL 也由 0.214076 升至 0.220582，未满足预先设置的“保留集 NLL 不增且 KL 下降”双条件。事实复述测试还出现候选只回答姓名、漏掉颜色的情况；另一个编号与颜色提示则回答正确。两种提示的差别说明单一成功例不足以证明信息保持稳定。

困惑度由同一输入序列上的平均负对数概率计算。若目标序列含 $T$ 个评分位置，模型给真实下一个词元 $y_t$ 的概率为 $p(y_t\mid y_{<t})$，则

$$
\mathrm{NLL}=-\sum_{t=1}^{T}\log p(y_t\mid y_{<t}),\qquad
\mathrm{PPL}=\exp(\mathrm{NLL}/T).
$$

比较完整词表分布时，teacher 分布 $p_t^*$ 与候选 $p_t$ 的平均 KL 为

$$
\mathrm{KL}=\frac{1}{T}\sum_{t=1}^{T}\sum_{v\in\mathcal V}
p_t^*(v)\log\frac{p_t^*(v)}{p_t(v)}.
$$

PPL 只评价真实目标词元的平均概率，KL 则比较整个词表分布；二者可能朝不同方向变化。Top-1 一致率还只记录最大 logit 的类别是否相同，不能代表回答事实完整或自然停止。

因此 168 投影的局部改善没有通过整模接受检查，改进候选不作为已接受的发布算法。这个结果与前述 LM Head 逐输出通道 scale 修复并不冲突：两组研究的权重包、输入和评价参照不同，后一修复针对的是另一次真实对话中发现的输出候选排序问题。完整实验条件、配对区间、三个生成样例和原始结果目录保存在独立对照报告中；逐次试验仍归入日志目录。

### 6.6 独立 bit 精确整数算法比较

独立整数算法研究将 APTQ+、GoQuant GEO、TR-PTQ、KVarN KV2 和 Flash 整数 W8A8+KV 应用于 Qwen2.5-0.5B 与 Qwen3-0.6B，并加入项目数值组织的迁移实现。该迁移使用 signed32 Q16.16 状态、整数激活与 bias；配置不同于本报告第 2 节的 CPU 数值合同，不能视为同一 package 的回归。每个模型计分 425 个位置，历史最长 256；不同方法的权重和 KV 位宽也不相同。完整适配方法和逐项结果见[独立 bit 精确仿真报告](reports/NPU整数定点量化五篇近期文献Bit精确仿真报告_优化版_20261014.md)。

| 方法 | Qwen2.5 PPL / KL | Qwen3 PPL / KL | 主要差异 |
| --- | ---: | ---: | --- |
| 高精度参照 | 30.666 / 0 | 46.566 / 0 | 各模型自己的参照，不跨模型比较绝对 PPL |
| 项目整数迁移 | 44.778 / 0.4092 | 73.849 / 0.5087 | 项目 W4 组织的独立 Q16.16 整数配置 |
| RTN W4A8 | 52.242 / 0.5747 | 73.849 / 0.5087 | 新量化 W4 起点；Qwen3 同时是项目迁移的起点 |
| APTQ+ | 1,821,703.603 / 11.1792 | 5,112,233.544 / 12.2530 | 本地定点适配严重退化，不能据此否定论文原配置 |
| GoQuant GEO | 56.952 / 0.7850 | 92.521 / 0.8256 | 双基权重表示，执行需两组基点积 |
| TR-PTQ 适配 | 54.069 / 0.6466 | 97.896 / 0.7253 | 误差还包括整数非线性和归一化参数适配 |
| KVarN KV2 | 71.863 / 0.9512 | 123.546 / 1.0721 | 该短测试触发历史压缩，增加 KV 量化误差 |
| Flash W8A8+KV | 34.401 / 0.0885 | 51.399 / 0.1172 | 权重升至 W8，使用稀疏字典压缩历史 KV |
| down 双遍残差 | 43.164 / 0.3946 | 73.345 / 0.4866 | 只对 down projection 增加第二次 A8 编码和矩阵计算 |
| down 分组 A8 | 43.495 / 0.3895 | 72.938 / 0.5025 | 以 128 通道为组动态统计 A8 |

![Qwen2.5 与 Qwen3 的近期整数方法 PPL 对照](reports/_assets/quant_accuracy_bitexact_20261013/fig03_ppl.png)

图6  第一组 425 评分位置的完整模型 PPL；纵轴采用对数刻度，详细方法条件见独立报告

在此测试上，Flash W8A8+KV 的 PPL 最低，但其精度与 W4 方案并非相同存储或运算成本下的直接胜负。APTQ+ 在本地复现的 per-tensor INT4 与校准条件下严重退化，说明当前适配没有复现论文配置；不应把这一失败外推为该方法本身无效。双遍残差和分组 A8 在两个模型均有小幅 PPL 改善，但前者增加矩阵运算，后者增加动态分组统计及参数流量。逐项方法原理、内存估算、bit 精确范围与实测停止输出均见[独立整数方法报告](reports/NPU整数定点量化五篇近期文献Bit精确仿真报告_优化版_20261014.md)。

该研究第二阶段冻结一套整数非均匀 KV 编码，在另一份新测试上重新评价 12 篇文本、每模型 3360 个评分位置。Qwen2.5 的 PPL/KL 从完整 Flash 的 32.4978/0.51509 降至 20.8758/0.06828；Qwen3 从 36.0686/0.23927 降至 29.6361/0.06279。双轴 min-max 编码的 Qwen2.5、Qwen3 PPL 分别为 20.9460、29.5672。该结果表明 KV 表示可显著影响长序列误差，但其主干使用 Flash 的 W8A8 与整数非线性，不能直接替代本项目 AWQ W4A8 decoder 的验收，也没有证明新 codec 已在 RTL 中实现。

![冻结后的整数 KV 编码在独立新文本上的 PPL 对照](reports/_assets/quant_optimization_20261014/fig13_new_test.png)

图7  12 篇独立文本上的整数 KV 编码结果；与第一组 425 位置图分开统计

## 7. 软硬件执行与验收约束

正式 CPU/CModel 包采用同一静态 W／动态 token A 数值合同。CPU Matrix 保持独立整数实现；浮点块共用真实 Complex descriptor 的功能实现，并通过 RTL 向量做独立核验。RMSNorm 必须全行归约后重放输出，QK 必须遵守 FP32_SUM 的归约树，Softmax/PV 必须共享跨片状态。高精度 RoPE 系数在编译期写入 FP32 表，不能在量化参照中偷偷调用宿主 sin/cos。具体指令、dtype、饱和范围及配置约束见[CPU、CModel 与 RTL 的硬件数值合同](CPU与CModel硬件数值合同.md)。这些功能核验不能替代完整 SoC 周期测量。

编译期确定 W4 编码/零点/布局、权重尺度、裁剪常量、整数系数范围、bias次序、算子参数和存储布局。运行时仅根据当前激活与历史生成行尺度、位置和必要统计状态。动态数值不要求改写整段指令；静态指令可以引用可更新的状态区。

Matrix 的组部分和、零点校正、宽和、行统计和最终重量化应在本引擎完成，Complex负责归一化、非线性、RoPE、Attention等。CPU负责提交、采样、控制和UART，不执行大规模浮点张量计算或内存搬运。CPU使用浮点函数作为精度参照的测试结果，不能据此认定裸机CPU已经能够以相同速度运行这些步骤。

动态A8与动态INT16需要整行统计屏障。缓存避免DDR重读，但不能消除这个数学依赖。Matrix与Complex的分块流水只对不依赖完整行统计的已就绪部分放行；通用RAM/FIFO、不同bank和独立生命周期支持下块预取与上块写回。

1024-token三轮与实际32K历史分别验收。配置32K只验证容量与接口；占满32K还需验证长KV索引、尾片、位置、mask、统计状态与实际文字。所有性能结论同时绑定模型包SHA、程序、RTL、DDR参数、CPU配置、历史长度和采样参数；缺少这些条件的数字只能作为定位线索。

## 8. 方法结论与未完成项

已得到支持的设计选择是：保持Decoder原生AWQ码本，采用逐token动态A8，在公共指数域合并组贡献后进行最终一次数据舍入，使用动态INT16输出，并为LM Head保留逐输出列尺度。固定码本的scale-only平滑不普遍等价，Linear MSE或单层block改善不能证明完整对话质量。

已有证据支持特定CPU三轮新增错误被修复、CModel完整“你好”前缀的两个token正确，以及SoC孤立位置数值一致。没有足够证据声称最新CPU/CModel/SoC在实际32K历史下全部一致，也没有完整1024-token SoC文字输出吞吐达到目标的测量。Attention联合重构、完整持久历史logits目标与选择性更高精度属于后续可验证方法，不作为既有实测效果。

数学上，定点LLM具有可行性，误差不必导致不可用；同时残差和自回归不提供无条件误差衰减。可靠策略是减少可解释的数值误差、证明表示范围、保持运行一致、采用块级和最终logits目标，并由完整文字与记忆测试确认质量。

## 参考文献

1. Lin J, Tang J, Tang H, et al. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. MLSys, 2024. [论文](https://arxiv.org/html/2306.00978v4)，[官方实现](https://github.com/mit-han-lab/llm-awq)。
2. Xiao G, Lin J, Seznec M, et al. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. ICML, 2023, PMLR 202: 38087–38099. [论文](https://proceedings.mlr.press/v202/xiao23c.html)，[官方实现](https://github.com/mit-han-lab/smoothquant)。
3. Zhang Y, Zhang P, Huang M, et al. QQQ: Quality Quattuor-Bit Quantization for Large Language Models. 2024. [论文](https://arxiv.org/html/2406.09904v2)，[官方实现](https://github.com/HandH1998/QQQ)。
4. Lin Y, Tang H, Yang S, et al. QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving. 2024. [论文](https://arxiv.org/html/2405.04532v2)，[官方实现](https://github.com/mit-han-lab/omniserve)。
5. Shao W, Chen M, Zhang Z, et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. ICLR, 2024. [论文](https://arxiv.org/html/2308.13137v3)，[官方实现](https://github.com/OpenGVLab/OmniQuant)。
6. Hu X, Cheng Y, Yang D, et al. I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models. 2024. [论文](https://arxiv.org/html/2405.17849v2)。
7. Levy E, Teman A, Pugachov Y. TR-PTQ: High-Accuracy Integer-Only Transformer Post Training Quantization via Taylor Region Reformulation. 2026, arXiv preprint v1. [论文](https://arxiv.org/abs/2610.09969)。
8. Zhao S, Kim M, Hooper C, et al. LLM Inference in a Flash! 2026, arXiv preprint v1. [论文](https://arxiv.org/abs/2609.16161)。
9. Guan Z, Chen Z, Wu D, Shen A, Guo Y, Su Y, Chesi G, Huang M, Wong N, Yu H. APTQ+: Attention-FFN-aware Post-Training Quantization for a Layer-wise LLM Accelerator on FPGA. IEEE TCAD, Early Access, 2026. [论文](https://doi.org/10.1109/TCAD.2026.3697679)。
10. Xiang M, Luo T, Wang B. GoQuant: Geometric Orthogonal Residual Projection for Multiplier-Free Power-of-Two Transformer Quantization. 2026. [论文](https://arxiv.org/abs/2605.26092v5)。
11. Muller L K, Bich P, Boretti C, et al. KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks. 2026, arXiv preprint v1. [论文](https://arxiv.org/abs/2606.03458)。

文献方法对照按原始论文核验。QQQ 强调逐 token 激活及权重侧通道/分组量化；QServe 联合设计 QoQ 格式、GPU 解包与 KV4 注意力；OmniQuant 以可训练裁剪和等价变换优化 block 输出；I-LLM 把动态归一化和非线性纳入整数执行。五种补充方法中，APTQ+ 是 IEEE TCAD Early Access 论文；TR-PTQ、LLM Inference in a Flash!、GoQuant 与 KVarN 在本报告撰写时为 arXiv 预印本。它们的对象分别涉及层级/子层二阶量化、Flash 存算一体、乘法器减少的双基表示、KV cache，而非同一 W4A8 算法的直接竞赛。实验适配结果只评价本地实现，不代表对原论文完整复现。文献所报精度或加速数字不能直接当作本项目指标。逐次实验和原始数据索引独立保存在日志目录；本报告汇总图表的 CSV 与绘图脚本位于 [_assets/llm_quantization_method](_assets/llm_quantization_method/README.md)。
