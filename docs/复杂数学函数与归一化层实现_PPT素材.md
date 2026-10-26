# 复杂数学函数与归一化层的硬件实现方法——PPT素材

**使用方式**：34页主讲素材＋8组技术附录，适合面向数字IC、FPGA与NPU开发人员的40～60分钟技术交流。每页按“中心结论—页内内容—讲解补充—配图建议”组织。正文公式可直接转成PPT公式对象；讲解补充放备注区，避免把推导全部挤入页面。附录按需要拆页，三张数值图建议各占一页。

**内容范围**：I2F/F2I、定点缩放、FMA、查表、分段逼近、多项式、Newton迭代、CORDIC，以及LayerNorm、RMSNorm、Softmax、SwiGLU、RoPE的流水和融合实现。

**证据说明**：数学推导、算法数值示例、项目现有实现与候选设计分别标注。本文不是新的RTL综合/吞吐或模型精度验收报告；CORDIC是比较方案，当前Complex源码中没有CORDIC实现。项目状态以2026-10-26读取的源码为准，历史面积和并行度不直接继承。

## 素材导航

| 主讲页 | 内容 | 推荐图形 |
| --- | --- | --- |
| 01～08 | 计算层次、格式、FMA、转换和定点缩放 | 算子拆解图、位域图、转换流水 |
| 09～17 | 逼近算法、Newton与CORDIC | 算法比较表、迭代图、误差曲线 |
| 18～24 | RoPE、激活、Norm与融合量化 | 旋转图、归约/广播图、两遍行缓存 |
| 25～30 | Softmax、在线PV、宽归约与精度 | 分片合并图、数据流图、误差来源图 |
| 31～34 | 吞吐、指令、项目映射与选择方法 | 阶段速率表、分片时序、实现状态表 |
| A1～A8 | 补充推导、可复现实验、代码与文献 | 数据表、3张可直接插入的数值图 |

---

## 01｜复杂数学函数的实现，是数值算法与数据流的共同设计

**中心结论**：一个算子“能算”与“能持续供给矩阵阵列”是两个不同目标。

**页内内容**

- 数学层：确定函数、输入范围、误差目标和特殊值行为。
- 算术层：选择定点、浮点、LUT、多项式、迭代与共享单元。
- 数据流层：组织归约、广播、缓存、分片和算子间并行。

**讲解补充**：Softmax不只是一个EXP，RMSNorm不只是一个RSQRT。它们还包含整行统计、结果复用和输出尺度。若每个元素都通过状态机等待完整数学函数返回，即便底层乘法器很快，整个算子也可能长期空闲。实现方法应同时给出数值合同和每阶段服务速率。

**配图建议**：三层纵向框图：复杂Layer → 基础函数 → 算术流水；旁边并列“误差、带宽、状态、吞吐”四项约束。

---

## 02｜把复杂Layer拆成元素运算、归约与广播

**中心结论**：非线性计算可以分解为少量可复用的基本模式。

| Layer | 元素运算 | 行/块归约 | 广播量 |
| --- | --- | --- | --- |
| RMSNorm | 平方、乘gamma | 平方和 | 一个倒数平方根 |
| LayerNorm | 减均值、平方、仿射 | 均值、方差 | 均值与倒数标准差 |
| Softmax | 减最大值、EXP、乘倒数 | 最大值、指数和 | 最大值与分母倒数 |
| SwiGLU | SiLU与乘up | 可选动态量化absmax | 输出A8尺度 |
| RoPE | 成对乘加 | 通常无整行归约 | 同位置的sin/cos |

**讲解补充**：这里的“广播”是同一统计量供多个元素使用，并不意味着一根无寄存大扇出网络。硬件中可以逐级登记、按lane复制控制寄存器。RMSNorm的定义参考[原始论文](https://arxiv.org/abs/1910.07467)，但具体数值格式是硬件实现选择。

**配图建议**：使用三种颜色标出“元素并行”“归约”“广播”，后续所有Layer图沿用此配色。

---

## 03｜逐元素函数与逐行函数，需要不同并行度

**中心结论**：优先流水化高频元素流，低频行级标量允许迭代复用。

对一行长度为 $L$ 的RMSNorm：

\[
\text{平方/乘gamma次数}=O(L),\qquad
\text{RSQRT次数}=1.
\]

对Softmax：

\[
\text{EXP次数}=L,\qquad \text{最终RECIP次数}=1.
\]

**页内内容**

- EXP、元素乘加、格式转换：适合连续流或并行lane。
- RECIP、RSQRT：每行一次时，可共享迭代资源。
- 若函数被放入逐元素内循环，必须重新计算调用频率。

**讲解补充**：没有必要给RMSNorm的每个元素实例化一个RSQRT，也不能用一个阻塞式EXP微程序承担很长Softmax行的全部元素。需要比较的是每行总服务周期，不是单独一条算术指令的延迟。

**配图建议**：长条元素流水上方标出L次，行末标量节点标出1次，避免把两种频率画成相同规模。

---

## 04｜定点、FP16与FP32解决的是不同问题

**中心结论**：存储格式、元素运算格式与归约格式可以不同。

本文用 $(W,F)$ 表示总位宽和小数位数，避免不同Q格式记法的歧义：

\[
x=q\,2^{-F},\quad q\in[-2^{W-1},2^{W-1}-1].
\]

| 格式 | 有效数精度 | 单位舍入误差 $u$，RNE且结果为normal时 | 主要特点 |
| --- | --- | --- | --- |
| 定点 $(W,F)$ | 绝对步长 $2^{-F}$ | 单次无饱和误差≤$2^{-F-1}$ | 简单、范围必须设计 |
| binary16 | 11 bit，含隐含位 | $2^{-11}$ | 带宽小，指数范围较窄 |
| binary32 | 24 bit，含隐含位 | $2^{-24}$ | 适合统计、敏感边界 |

**讲解补充**：FP16最大有限值为65504，最小正subnormal为 $2^{-24}$。不能只看“小数位够不够”，还要看平方、指数和及epsilon是否溢出或下溢。FP16存输入、FP32或宽整数做统计，是合理组合。项目支持哪些格式、是否启用subnormal，仍须按具体路径检查。浮点模块组织可参考[HardFloat](https://www.jhauser.us/arithmetic/HardFloat-1/doc/HardFloat-Verilog.html)。

**配图建议**：三条数轴，分别表示固定间距、随指数变化的间距、宽统计范围。

---

## 05｜FMA减少一次舍入，但不会消除所有误差

**中心结论**：融合乘加保留乘积扩展精度，直到加法结束再舍入。

\[
\operatorname{FMA}(a,b,c)=\operatorname{RNE}(ab+c),
\]

\[
\operatorname{ADD}(\operatorname{MUL}(a,b),c)
=\operatorname{RNE}\!\left(\operatorname{RNE}(ab)+c\right).
\]

**页内内容**

- 公共步骤：解包、尾数乘法、指数比较、对齐、加减、规格化、舍入。
- MUL可作为 $a\times b+0$ 的受控算术模式；ADD可复用乘加硬件。
- NaN、带符号零、无穷等必须由操作模式单独处理，不能只靠代数恒等式替换。

**讲解补充**：把原来分别舍入的多项式直接换成FMA，虽然通常更接近实数结果，也会改变已有CPU/CModel的逐位合同。本文把“保持原语义的流水化”和“改变舍入次数的精度改进”分开讨论。多格式FMA的参考组织见[CVFPU](https://github.com/openhwfoundation/cvfpu)。

**配图建议**：上排MUL→RNE→ADD→RNE，下排扩展乘积→对齐加法→RNE，突出舍入位置。

---

## 06｜I2F：符号、首位位置和尾数舍入

**中心结论**：整数转浮点不是重解释位模式，而是求规格化有效数与指数。

对 $x=q2^{-F}$、$q\ne0$，令 $a=|q|$、$p=\lfloor\log_2a\rfloor$：

\[
x=(-1)^s\left(\frac{a}{2^p}\right)2^{p-F}.
\]

**页内内容**

1. 提取符号，使用无符号幅度承接INT_MIN。
2. LZC/首位检测得到 $p$。
3. 对齐尾数，保留guard、round、sticky。
4. RNE后处理尾数进位，再打包指数与符号。

**讲解补充**：INT32转换到FP32时，大于24位有效数的整数可能无法精确表示；INT16普通整数能精确转FP32，但不都能精确转FP16。带任意实数scale的转换还需要缩放运算；$2^{-F}$ 可通过指数处理。零、目标格式上溢/下溢及subnormal不能遗漏。项目既有多拍标量I32→FP32路径，也有混合算术入口，不能一概标成II=1。

**配图建议**：用一个32-bit整数位域展示“首个1—24位有效数—被丢弃低位”。

---

## 07｜F2I：先明确尺度，再执行RNE和饱和

**中心结论**：必须同时定义取整方式、目标范围和异常值策略。

\[
q=\operatorname{sat}_{W}\!\left(\operatorname{RNE}(x2^F)\right).
\]

对幅度右移 $d>0$，写成 $a=k2^d+r$：

\[
k'=k+\mathbf1\{r>2^{d-1}\ \lor\ (r=2^{d-1}\land k\text{为奇数})\}.
\]

**页内内容**

- RNE后恢复符号，不能把算术右移当成最近偶数取整。
- 大指数先判断必然饱和，避免生成超宽左移器。
- 转换出口按公共beat定宽：64 bit可容纳4个INT16或2个INT32。

**讲解补充**：项目定点出口规定NaN→0、无穷→对应饱和值；这是项目转换合同，不是所有F2I实现的统一规则。其四级word流水已按FP16/FP32匹配64-bit出口；FMA内部lane数量不能直接当成转换出口的吞吐。

**配图建议**：解包→移位/GRS→舍入→饱和/打包四级图；旁边给出2.5→2、3.5→4、−2.5→−2。

---

## 08｜定点缩放：multiplier/shift与宽域合并

**中心结论**：不必为每个group都做FP32 scale，也不应过早把每个group舍入到窄整数。

\[
r\approx M2^{-N},\qquad
q_y=\operatorname{sat}\!\left(\operatorname{RNE}\!\left(\frac{q_xM}{2^N}\right)+z_y\right).
\]

不同group尺度对齐到公共小数位数 $F_c$：

\[
T=\sum_g P_gM_g2^{F_c-N_g},\qquad
q_y=\operatorname{RNE}(T2^{-F_c}).
\]

**讲解补充**：$T$ 需要足够位宽；若某项必须右移，仍可能产生对齐误差，“最终一次RNE”不等于所有中间操作精确。应优先选择可无损对齐的范围，或明确保留位及sticky规则。动态A8的token scale可以在group合并后应用一次。此处展示通用数学合同，不规定必须使用64、72或128位硬件。

**配图建议**：多路group部分和→静态scale→公共宽累加器→唯一窄化出口，对比逐组RNE再相加。

---

## 09｜基础函数有多条实现路线

**中心结论**：没有一个算法能同时在所有函数、范围和吞吐下最优。

| 方法 | 核心硬件 | 优势 | 主要限制 |
| --- | --- | --- | --- |
| LUT | ROM/RAM、地址映射 | 小定义域可直接覆盖 | 表容量、读端口、输入重编码 |
| PWL | 分段表、乘加 | 结构简单，易流水 | 段边界及系数量化误差 |
| 多项式 | MUL/ADD/FMA | 缩小定义域后效率高 | 系数、阶数、求值顺序 |
| Newton | 初值＋乘加反馈 | 快速提高倒数/RSQRT精度 | 初值、反馈延迟、舍入下限 |
| CORDIC | 移位、加减、常数表 | 可覆盖多种基本函数 | 收敛域、增益、级数与内部位宽 |
| 逐位开方/除法 | 比较、移位、加减 | 定点结果容易明确 | 达到高吞吐需展开或多上下文 |

**讲解补充**：这里不列未经同平台实现的面积排名。FPGA上乘法常可映射DSP；ASIC上的代价又不同。CORDIC“没有通用乘法器”不自动等于面积最小，展开后几十级加法器、寄存器和路由也有成本。

**配图建议**：以“吞吐需求”和“函数集合”两个维度给出算法选择图，不填虚构的LUT/DSP数字。

---

## 10｜EXP：范围约简通常比直接提高阶数更重要

**中心结论**：先把输入缩小到紧凑区间，再计算低阶近似。

\[
x=k\ln2+r,\quad
k=\operatorname{RNE}(x\log_2e),\quad
|r|\lesssim\frac{\ln2}{2},
\]

\[
e^x=2^k e^r\approx2^kP_d(r).
\]

Horner求值：

\[
P_d(r)=c_0+r(c_1+r(c_2+\cdots+rc_d)).
\]

**页内内容**

- $2^k$ 对应指数调整或定点移位。
- Horner资源复用好，Estrin能缩短依赖深度但需更多并行乘法。
- 系数可以来自Taylor、minimax或区间拟合，不能混称。

**讲解补充**：当前项目EXP使用六阶Horner、分裂的 $\ln2_{hi/lo}$ 和逐步FP32 RNE；已流水化但不擅自改为FMA合并。对输入采用项目特定裁剪/异常处理，因此它是有合同的近似EXP，不是对全部FP32输入都正确舍入的通用数学库。

**配图建议**：大范围数轴→中心小区间→Horner流水→指数恢复。

---

## 11｜LUT与分段线性：把精度换算成表规模

**中心结论**：LUT适合有限码值，PWL适合可控连续范围。

对区间 $[a,a+h]$ 的线性插值，若 $|f''(x)|\le M$：

\[
|f(x)-\hat f(x)|\le\frac{Mh^2}{8}.
\]

**页内内容**

- INT8输入只有256种码值，可按具体scale/zero point编译函数表。
- PWL按高位选段、低位求局部偏移，读取斜率和截距。
- ROM复制、bank化或打包，才可能支持多lane同拍查表。

**讲解补充**：表项必须绑定输入/输出scale、函数参数和舍入方式。若输入scale随token变化，同一码值对应的实数输入也变化，静态表不再天然有效。需把scale变化吸收入参变换、增加表组或改用连续近似，不能只复用一张“INT8 SiLU表”。项目已有静态量化表路径，动态参数适用性应单独检查。

**配图建议**：曲线与分段直线、一个“码值＋scale标识→表地址”的示意。

---

## 12｜RECIP：Newton把除法转成乘加

**中心结论**：归一化、好初值和固定迭代次数共同决定成本。

对 $a>0$，用Newton更新近似倒数：

\[
r_{k+1}=r_k(2-ar_k).
\]

若定义 $e_k=1-ar_k$，在精确算术下：

\[
e_{k+1}=e_k^2.
\]

**页内内容**

- 先将 $a=m2^e$，将初值表或线性初值限定在尾数范围内。
- 最后恢复 $2^{-e}$ 与符号。
- 可选“少量共享迭代”或“固定次数展开流水”。

**讲解补充**：二次收敛不保证有限字长下无限改善。量化、乘法舍入和抵消最终会成为误差下限。倒数也可完全在定点中更新，附录A2给出具体移位与取整公式。当前数学sequencer中RECIP使用线性初值与三次Newton更新；这是共享标量recipe，不等价于每拍接受一个RECIP的完全展开单元。

**配图建议**：初值ROM/线性器→三次修正→指数恢复；使用附录A6的Newton误差图。

---

## 13｜RSQRT：直接求倒数平方根，避免先开方再除法

**中心结论**：Norm需要的是 $1/\sqrt a$，不必先生成完整 $\sqrt a$。

\[
y_{k+1}=y_k\left(\frac32-\frac12ay_k^2\right).
\]

将输入规范化为 $a=u2^{2e}$，其中 $u\in[1,4)$：

\[
\frac1{\sqrt a}=2^{-e}\frac1{\sqrt u}.
\]

**页内内容**

- 指数奇偶性决定是否把尾数乘2。
- 每次修正需要平方、乘输入、修正项及乘估计值。
- $a=0$、负数和非有限值属于显式边界处理。

**讲解补充**：当前项目RSQRT有位级初值及三次Newton修正，按既有FP32步骤舍入。Norm通常通过epsilon保证合法正输入，但异常路径仍不能省略。对定点实现，需要给 $y^2$ 和 $ay^2$ 设计独立中间格式，避免迭代尚未开始就溢出。

**配图建议**：尾数与指数分离图；把 $y^2$、$ay^2$、$1.5-0.5ay^2$ 画成可复用流水。

---

## 14｜圆周CORDIC：把旋转分解成移位和加减

**中心结论**：选择 $\tan\theta_i=2^{-i}$，就可以用移位实现微旋转。

本文 $d_i\in\{-1,+1\}$，旋转模式取 $d_i=\operatorname{sign}(z_i)$，方向判定约定零时取 $+1$：

\[
\begin{aligned}
x_{i+1}&=x_i-d_i y_i2^{-i},\\
y_{i+1}&=y_i+d_i x_i2^{-i},\\
z_{i+1}&=z_i-d_i\arctan(2^{-i}).
\end{aligned}
\]

**页内内容**

- 两个移位、三个加减、一个方向判定、角度常数表。
- $x/y$ 更新必须同时使用旧的 $x_i,y_i$。
- 角度、坐标可分别设计定点位宽。

**讲解补充**：CORDIC全称是Coordinate Rotation Digital Computer。这里省去每次真实旋转中的余弦因子，因此存在确定增益，下一页补偿。算法源头见[Volder原文DOI](https://doi.org/10.1109/TEC.1959.5222693)。不把移位加法误写为“零乘法代价”，因为范围约简和增益补偿也需要资源。

**配图建议**：二维向量通过多次正/负微旋转逼近目标角度；单级结构旁标三个状态寄存器。

---

## 15｜CORDIC的增益、象限与vectoring模式

**中心结论**：增益和收敛范围是功能的一部分，不能留给软件猜测。

\[
G_n=\prod_{i=0}^{n-1}\sqrt{1+2^{-2i}},\qquad G_\infty\approx1.64676.
\]

计算sin/cos时选：

\[
x_0=G_n^{-1},\quad y_0=0,\quad z_0=\theta,
\quad (x_n,y_n)\approx(\cos\theta,\sin\theta).
\]

**页内内容**

- 粗旋转先处理象限，再把残余角交给微旋转。
- vectoring使 $y\to0$，可得到模长与角度；方向选择与旋转模式不同。
- 零向量、轴线和象限边界需要明确结果。

**讲解补充**：vectoring从 $z_0=0$ 开始，在 $x>0$ 的规范化区域可取 $d_i=-\operatorname{sign}(y_i)$；最终 $x_n\approx G_n\sqrt{x_0^2+y_0^2}$、$z_n\approx\operatorname{atan2}(y_0,x_0)$。通用输入先做象限修正。AMD IP提供粗旋转与增益相关配置，具体范围应按[PG105](https://www.amd.com/content/dam/xilinx/support/documents/ip_documentation/cordic/v6_0/pg105-cordic.pdf)核对，而不是直接套用某个角度编码。

**配图建议**：左图旋转使 $z\to0$，右图vectoring使 $y\to0$；增益补偿单独标出。

---

## 16｜双曲CORDIC：扩展到EXP、log和sqrt

**中心结论**：换成双曲旋转可扩展函数集合，但不能直接照抄圆周迭代。

双曲模式从 $i\ge1$ 开始：

\[
\begin{aligned}
x_{i+1}&=x_i+d_i y_i2^{-i},\\
y_{i+1}&=y_i+d_i x_i2^{-i},\\
z_{i+1}&=z_i-d_i\operatorname{atanh}(2^{-i}).
\end{aligned}
\]

\[
e^z=\cosh z+\sinh z.
\]

**页内内容**

- 经典收敛序列需重复 $i=4,13,40,\ldots$ 等迭代。
- $i=0$ 不可用，因为 $\operatorname{atanh}(1)$ 发散。
- 需要双曲增益补偿和输入范围约简。

**讲解补充**：Walther将移位加减迭代统一到不同坐标系统，见[1971年原文](https://www.ece.ucdavis.edu/~vojin/CLASSES/EPFL/Papers/21-Welther-El_funct.pdf)。双曲CORDIC可用于EXP/log/sqrt，不代表当前NPU已实现这些路径，也不代表比已有EXP多项式与RSQRT更省。补偿常数和重复级影响延迟，附录A3给出推导。

**配图建议**：圆周与双曲两种常数表对照，在双曲流水中用复用节点标出重复级。

---

## 17｜CORDIC的迭代结构与展开流水，吞吐差别很大

**中心结论**：有 $n$ 次迭代，不意味着一定每 $n$ 拍才能接收一个新输入。

| 结构 | 算术复用 | 单输入延迟 | 启动间隔II | 成本特征 |
| --- | --- | --- | --- | --- |
| 单级迭代 | 一组移位加减复用n次 | 约n拍＋边界 | 约n拍 | 面积小，反馈控制多 |
| 完全展开 | 每次迭代独立硬件 | 约n级＋边界 | 可为1拍 | 寄存器与加法器较多 |
| 部分展开/多上下文 | 分组复用 | 与分组和反馈有关 | 依设计而定 | 折中面积与供给 |

**讲解补充**：固定级中的移位量是常数，综合后可以主要表现为连线；共享迭代级则可能需要可变移位器和角度ROM索引。内部guard bit必须随级数设计，坐标误差常可理解为迭代残差与有限字长误差两部分，增加迭代次数到一定程度后不再改善。

**配图建议**：一份硬件绕环与n份硬件直线排列；插入附录A6的CORDIC误差曲线。表中II为结构能力，不是本项目实测。

---

## 18｜RoPE：角度生成与向量旋转分开设计

**中心结论**：sin/cos的生成频率通常低于被旋转元素的使用频率。

\[
\theta_{p,j}=p\omega_j,
\]

\[
\begin{bmatrix}y_{2j}\\y_{2j+1}\end{bmatrix}=
\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}
\begin{bmatrix}x_{2j}\\x_{2j+1}\end{bmatrix}.
\]

**页内内容**

- 方案一：按position读取预计算sin/cos。
- 方案二：CORDIC生成sin/cos，多个头复用。
- 方案三：直接对元素对做CORDIC旋转，省系数读取但增加逐对迭代需求。

**讲解补充**：也可用角度递推，但有限精度下会有相位/模长漂移，需要锚点校正；不能把长上下文position随意取模。当前项目已有RoPE乘加流水，不能据此宣称已有CORDIC。长位置可在角度生成端保留更高精度，而元素旋转端继续用较窄格式。

**配图建议**：系数生成/缓存→按位置广播→Q/K成对旋转；标出复用次数，而不是每个元素配置sin/cos单元。

---

## 19｜Sigmoid、Tanh、SiLU与GELU的基本函数复用

**中心结论**：复用EXP和倒数，或者选择特定范围的近似。

\[
\sigma(x)=\frac1{1+e^{-x}},\quad
\operatorname{SiLU}(x)=x\sigma(x),
\]

\[
\tanh x=\operatorname{sign}(x)\frac{1-e^{-2|x|}}{1+e^{-2|x|}}.
\]

GELU常用的tanh近似为：

\[
\operatorname{GELU}(x)\approx\tfrac{x}{2}
\left[1+\tanh\!\left(\sqrt{2/\pi}(x+0.044715x^3)\right)\right].
\]

**讲解补充**：Sigmoid计算 $t=e^{-|x|}$ 后，正半轴用 $1/(1+t)$，负半轴用 $t/(1+t)$，避免大正指数溢出。Tanh近零时直接相减可能损失有效数，可用小区间奇多项式。GELU的erf定义和tanh近似不能在数值验收时混成一个golden；必须匹配模型配置。

**配图建议**：函数依赖图EXP→Sigmoid→SiLU，EXP/RECIP→Tanh→GELU，旁标LUT/PWL替代路径。

---

## 20｜SwiGLU：融合SiLU、乘法和动态A8

**中心结论**：把相邻元素运算连成流，比逐算子写回更有效。

\[
g=XW_g+b_g,\quad u=XW_u+b_u,
\]

\[
h_i=\operatorname{SiLU}(g_i)u_i,
\quad s_A=\max_i|h_i|/127.
\]

**页内内容**

- 成对gate/up读取，计算SiLU和乘法。
- 同时缓存中间 $h_i$、归约absmax。
- 整行scale确定后，第二遍形成A8并发布ready。

**讲解补充**：动态per-token scale依赖整行数据，不能在第一个tile完成时就把其局部scale当成全行scale交给down projection。可缓存结果、重复计算，或者显式改成分组尺度合同；三种方法的带宽、算力和精度不同。若每层静态表只在某种输入scale下合法，也不能直接用于动态scale场景。

**配图建议**：gate/up双输入→SiLU×up→行RAM/absmax双分支→量化输出，标出统计屏障。

---

## 21｜Norm家族：先确定统计轴与统计量

**中心结论**：Norm共享硬件模式，但不共享所有数学语义。

| 类型 | 统计区域 | 统计量 | 推理时能否通常静态折叠 |
| --- | --- | --- | --- |
| BatchNorm | 训练时跨batch等维度 | 固定running mean/variance用于推理 | 冻结统计且条件满足时可以 |
| LayerNorm | 每样本指定feature维 | 均值、方差 | 通常不可以，统计依赖当前输入 |
| RMSNorm | 指定feature维 | 均方 | 通常不可以 |
| GroupNorm | 每样本每组通道/空间 | 组内均值、方差 | 通常不可以 |

**讲解补充**：必须明确epsilon放在根号内还是根号外，方差是否带修正、gamma/beta是否存在以及统计轴。把BatchNorm折入线性权重会改变权重scale；固定AWQ码本下，还要重新检查是否能保持原编码，不是任何量化格式都能无代价折叠。

**配图建议**：一个B×C×S张量立方体，用不同颜色标统计轴，避免只用相同的“Norm”方框。

---

## 22｜LayerNorm：均值与方差是主要全局依赖

**中心结论**：数值稳定和缓存访问次数必须共同权衡。

\[
\mu=\frac1L\sum_i x_i,\quad
v=\frac1L\sum_i(x_i-\mu)^2,
\]

\[
y_i=(x_i-\mu)(v+\epsilon)^{-1/2}\gamma_i+\beta_i.
\]

**页内内容**

- 两遍统计：先求均值，再计算中心化平方和；稳定但增加遍历。
- 单遍原始矩：$v=E[x^2]-E[x]^2$；数据遍历少，但浮点相减可严重抵消。
- Welford/Chan：更稳健、可分片合并，状态和算术也更复杂。

**讲解补充**：在公共尺度整数输入下，可精确累计 $S=\sum q_i$、$Q=\sum q_i^2$，最后计算 $LQ-S^2$，避免先把两个接近统计量分别舍入。但中间乘积需宽整数，不能用小位宽截断后再相减。Welford不是“没有开销的单遍LayerNorm”，其反馈、除法/倒数和分片状态见附录A4。

**配图建议**：两遍法、原始矩法、在线合并法三列比较“读取次数/状态/数值风险”。

---

## 23｜RMSNorm：去掉中心化，但保留宽归约

**中心结论**：少一个统计量，不等于归约可以任意窄化。

\[
r=\left(\frac1L\sum_i x_i^2+\epsilon\right)^{-1/2},
\qquad y_i=x_ir\gamma_i.
\]

对signed INT16公共尺度输入：

\[
0\le\sum_i q_i^2\le L2^{30},\qquad
B_{sum}=\left\lceil\log_2(L2^{30}+1)\right\rceil.
\]

**页内内容**

- $L\le8191$ 时，unsigned43可承接最坏平方和。
- $L=8192$ 的精确边界需44位；不能忽略上界等号。
- 若某归约真的达到32768个INT16，则最坏需46位。

**讲解补充**：后两个数字是位宽推导，不代表当前RMS_A8单条指令已支持这些长度。32K KV容量与Norm的feature长度不是一个维度。浮点输入可用FP32或精确宽归约，平方后再按动态范围决定累加格式。RMSNorm也不能任意代替训练时的LayerNorm。

**配图建议**：平方树→宽整数累加→一次统计转换/RSQRT→元素广播；在树上标真实最大位宽。

---

## 24｜RMSNorm＋动态A8：公共因子可以从码值计算中消去

**中心结论**：融合有时能减少数学运算本身，而不仅是减少访存。

设公共尺度 $x_i=s_xq_i$、$\gamma_i=s_\gamma g_i$、$p_i=q_ig_i$：

\[
y_i=c p_i,\quad
c=\frac{s_xs_\gamma}
{\sqrt{\frac{s_x^2}{L}\sum_kq_k^2+\epsilon}}>0.
\]

未触发最小scale下限、对称零点为0且裁剪系数为1时：

\[
s_A=\frac{c\max_k|p_k|}{127},\quad
q_i^A=\operatorname{sat}_{8}\!\left(\operatorname{RNE}\frac{127p_i}{\max_k|p_k|}\right).
\]

**讲解补充**：epsilon并未被删除，它仍影响真实 $s_A$，必须发布给后续Matrix。固定公共裁剪系数也可纳入上述比例，但动态下限生效、非零zero point、非公共scale或额外beta会改变推导。零行单独处理。上述消去首先是实数/量化公式的等价关系，不保证与任意逐步FP32舍入实现逐位相同。当前项目RMS_A8已采用这类“整数码值主流＋行级浮点元数据”组织，参考后端仍须遵循相同数值合同。

**配图建议**：上路整数 $p_i$→absmax→A8码；下路平方和→RSQRT→真实scale，两路在ready发布处汇合。

---

## 25｜稳定Softmax：减最大值与mask必须同时正确

**中心结论**：先控制EXP输入范围，再考虑近似和低比特存储。

\[
m=\max_{i\in\mathcal V}x_i,\quad
u_i=\begin{cases}e^{x_i-m},&i\in\mathcal V,\\0,&i\notin\mathcal V,\end{cases}
\]

\[
p_i=u_i/\sum_j u_j.
\]

**页内内容**

- 非空有效集合下，$u_i\in[0,1]$，至少一个项为1。
- causal mask与尾部无效lane不能参加max、sum和PV。
- 整行全mask需定义输出零/错误等策略，禁止直接算 $-\infty-(-\infty)$。

**讲解补充**：仅将masked输入替换成一个很负的有限数，在全mask时仍可能得到一组非零概率。mask应当是有效性语义，而不是依赖EXP下溢的偶然结果。独立Softmax需要输出每个概率，融合PV则可以只输出最后的加权向量。

**配图建议**：mask门控→row max→减法→EXP→sum→RECIP→归一化；把全mask路径单独画出。

---

## 26｜定点Softmax：EXP近似、概率格式与长行尾部

**中心结论**：可以不用浮点，但要同时设计指数、分母和概率的表示。

保持原函数的一种实现是：

\[
e^x=2^{x\log_2e},\quad x\log_2e=k+f,
\quad 2^{k+f}=2^k\,2^f.
\]

**页内内容**

- $2^f$ 用LUT/PWL/多项式；$2^k$ 用移位。
- 指数结果用无符号定点，分母用更宽累加器。
- 很小概率直接A8化可能全部归零，优先保留宽指数权重或融合PV。

**讲解补充**：I-BERT给出了整数多项式等路线，证明特定Transformer任务可以整数化，但不自动证明本项目W4A8长对话质量。[I-BERT论文](https://proceedings.mlr.press/v139/kim21d/kim21d.pdf)。必须区分 $e^x=2^{x\log_2e}$ 与直接把Softmax里的 $e^x$ 换成 $2^x$；后者改变了函数温度，Softermax采用的是包含模型适配的协同设计，不能无损替换。[Softermax论文](https://arxiv.org/abs/2103.09301)。

**配图建议**：相同logits下自然指数与直接二进制底替换的差别；放附录A5的长行尾部误差界。

---

## 27｜在线Softmax：每片保留max和未归一化分母

**中心结论**：不能把各片独立Softmax后直接相加或拼接。

片A/B分别保存 $(m_A,\ell_A)$、$(m_B,\ell_B)$，合并为：

\[
m=\max(m_A,m_B),
\]

\[
\ell=e^{m_A-m}\ell_A+e^{m_B-m}\ell_B.
\]

**页内内容**

- max变化时，对旧分母做一致重缩放。
- PARTIAL保存统计，FINAL才形成最终归一化结果。
- 实数公式允许分块合并；浮点更改合并树仍会改变舍入。

**讲解补充**：在线normalizer减少输入遍历的思想见[Milakov与Gimelshein](https://arxiv.org/abs/1805.02867)。独立Softmax即使在线算出分母，也仍要保存/重读足够信息才能输出所有概率；只有与PV等消费者融合，才可能避免完整概率矩阵落地。

**配图建议**：两个统计块经公共max合并；明确把“重缩放旧统计”画在加法之前。

---

## 28｜Softmax＋PV：融合成状态更新，不落地完整概率

**中心结论**：保留 $(m,\ell,\mathbf n)$，在最后一次统一除以分母。

对新片 $s_i,\mathbf v_i$，令 $m'=\max(m,\max_i s_i)$：

\[
\ell'=e^{m-m'}\ell+\sum_i e^{s_i-m'},
\]

\[
\mathbf n'=e^{m-m'}\mathbf n+\sum_i e^{s_i-m'}\mathbf v_i,
\qquad \mathbf o=\mathbf n'/\ell'.
\]

**页内内容**

- 一个score的指数权重复用到全部V通道。
- 分子、分母与max属于同一个跨片事务。
- 多head可以独立推进，同一head的更新存在真实读后写依赖。

**讲解补充**：这与FlashAttention所用的分块归一化思想相通，但不是宣称当前NPU直接复现其GPU内核或速度。[FlashAttention论文](https://arxiv.org/abs/2205.14135)。当前项目分子使用FP32 fused更新，EXP近似、旧分子重缩放和最终归一化仍有独立舍入，不能称整条Attention“只舍入一次”。

**配图建议**：score流→EXP权重RAM→对V通道广播→分子bank/FMA；旁路分母ADD，共用FINAL倒数。

---

## 29｜宽归约：浮点输入也可以进入精确整数累加器

**中心结论**：不要把“FP16输入”理解为“必须逐项FP16相加”。

任意有限FP16均可表示成：

\[
x=I2^{-24},\quad
I=(-1)^s\begin{cases}f,&e=0,\\(1024+f)2^{e-1},&1\le e\le30.\end{cases}
\]

若最多4096个元素：

\[
\left|\sum I_i\right|\le4096\cdot65504\cdot2^{24}<2^{52}.
\]

**页内内容**

- signed53精确保存有限输入之和，最后一次转换到FP32。
- 不受合法范围内的分片边界或加法分组影响。
- NaN与正负无穷用独立状态位处理。

**讲解补充**：示例 $65504+2^{-24}-65504$：顺序FP32求和也可能丢掉小量，精确整数域则能保留。这不是任意FP32全动态范围都能用53位承接的结论。项目有此通用宽SUM实现，但具体SoC部署可能关闭通用SUM路径，不能据源码存在就宣称模型已使用。

**配图建议**：FP16解码为共同 $2^{-24}$ 网格→精确加法树/累加器→一次FP32 RNE。

---

## 30｜精度分配：误差不能只在单个函数上验收

**中心结论**：局部误差较小，不保证长链路语义正确。

| 数值环节 | 典型风险 | 推荐观察量 |
| --- | --- | --- |
| A8输入量化 | outlier、clip与scale | 饱和率、输入重构误差 |
| EXP/PWL/CORDIC | 区间及近似偏差 | 最大误差、单调性、对称性 |
| 平方和/指数和 | 溢出、吞掉小量 | 极值、取消样例、统计相对误差 |
| group/分片合并 | 多次RNE、顺序变化 | 位级对照、分片边界差异 |
| Transformer block | 局部误差经非线性传播 | residual后误差、logits KL/top-k gap |
| 长对话 | 历史分叉、记忆混淆 | 固定历史对照＋自由对话语义 |

**讲解补充**：FP16可优先用于范围受控的元素流；统计和小概率权重优先保留宽整数/FP32。不是把所有算子回退FP32就一定解决问题，错误的scale、mask或surrogate合同不会因位宽增加自动修复。也不能根据Softmax局部平滑性宣称整个LLM误差一定收敛。

**配图建议**：从量化输入到最终logits的误差来源链，不填未经测量的误差占比。

---

## 31｜吞吐匹配：II=1不等于Layer每拍处理一个元素

**中心结论**：速率由供给、算术、反馈和出口共同限制。

\[
R_{sustained}\le\min(R_{read},R_{compute},R_{feedback},R_{write}).
\]

对延迟 $D$、每上下文独立结果数 $C$ 的反馈流水，隐藏依赖大致需要：

\[
\text{可交错独立工作量}\gtrsim D.
\]

**页内内容**

- 三输入FP32 FMA每结果读12 B，若只用一个64-bit独立读口，输入上界仅2/3结果/拍。
- 缓存V/分子并广播score后，带宽需求与上述独立三输入场景不同，必须重算。
- 同一head分子未写回，不能无条件开始下一score更新。

**讲解补充**：增加lane可能把发射周期减少，却增加RAW等待。更合理的补充资源可能是独立head上下文、行双缓冲或归约器，而非复制整套FMA。MAC利用率、有效输出速率、引擎busy和DDR占用是四个不同指标。

**配图建议**：读入、EXP、FMA、写回四条时间轴；用真实依赖箭头区分可重叠与不可重叠区段。

---

## 32｜指令与分片：静态算法参数和动态统计状态分开

**中心结论**：软件可以静态生成指令，但动态归约状态必须由硬件维护。

| 配置类型 | 例子 | 保存与更新 |
| --- | --- | --- |
| 静态格式/参数 | dtype、epsilon、系数、scale表地址、布局 | 编译期定义，指令/配置给出 |
| 本片范围 | 元素数、有效尾长、position | 指令或受控运行时上下文 |
| 跨片动态状态 | sum/max、online分母/分子、absmax | 硬件计算，RAM/状态记录保存 |
| 生命周期 | SINGLE/INIT/PARTIAL/FINAL | 指令合同决定何时清除/发布 |

**讲解补充**：表中是通用抽象，不表示所有现有指令使用同一组标志编码。最终指令必须等待所有读写和算术在途项排空；错误应清除事务有效性，避免下一片误用旧状态。浅FIFO只吸收抖动，不能替代整行缓存；静态系数表与动态统计也不是同一种“descriptor”。

**配图建议**：静态配置→执行流，动态状态RAM形成回环；FINAL才连到可见输出和完成信号。

---

## 33｜与本项目当前Complex设计的对应关系

**中心结论**：已实现通路、配置关闭通路和候选算法要分别呈现。

| 能力 | 当前材料可确认的状态 | PPT中的表述边界 |
| --- | --- | --- |
| FP16/FP32 FMA、格式转换 | 有参数化实现及共享组织 | 按实际实例参数说明lane，不能搬历史峰值 |
| EXP | 六阶Horner、范围约简、逐步RNE的流式实现 | EXP流II=1不代表所有复合函数II=1 |
| RECIP/RSQRT | 共享数学sequencer中有三次Newton路径 | 不是完全展开的每拍RECIP/RSQRT |
| RMS_A8 | 整数码值主流、行缓存、行级浮点元数据 | 公共scale与下限等条件必须满足 |
| Online Softmax/PV | 分片统计、权重复用与FMA分子更新 | 同head反馈仍限制持续供给 |
| FP16→FP32宽SUM | 有signed53精确累加实现 | 是否进入SoC镜像取决于开关 |
| CORDIC | 未在当前Complex源码中发现实现 | 候选设计和教学比较，不能标成已部署 |

**讲解补充**：旧文档中存在不同面积阶段、word lane数量及共享配置；本素材以源码功能与明确参数为主，不引用它们形成“当前全核已达某峰值/面积”的结论。当前SoC 8PV配置和引擎默认4PV参数也不能混为一谈。主要代码对应见附录A7。

**配图建议**：现有框用实线、候选CORDIC用虚线，配置可裁剪模块用浅色边框，并写清图例。

---

## 34｜实现选择：先证明数值合同，再比较整层收益

**中心结论**：用同输入、同输出格式、同误差目标和同带宽比较算法。

**页内内容**

1. 确定函数与Layer的数学语义、范围、mask、epsilon、舍入和特殊值。
2. 建立与CPU/CModel一致的位精确模型，覆盖分片和边界。
3. 比较LUT/PWL/多项式/Newton/CORDIC的误差、II、面积与存储。
4. 加入行缓存、独立上下文和算子融合，再比较端到端服务周期。
5. 最后做模型语义、长历史与同器件布局布线验证。

**讲解补充**：建议把CORDIC先作为RoPE系数生成和低频多函数共享的候选；高频EXP先与已有多项式流比较；Norm优先用宽统计和低频RECIP/RSQRT；动态A8优先验证代数融合及真实scale发布。以上是设计建议，不是未经同平台实验的面积或性能排名。

**配图建议**：数值合同→函数误差→Layer吞吐→模型质量→PPA五级验证流程。

---

## A1｜补充：I2F/F2I的数值例子与特殊值合同

**可用例子**

- I2F：$q=13,F=2$，$x=3.25=1.625\times2^1$；FP32位型为 `0x40500000`。
- FP32整数精度：$2^{24}+1$ 在RNE下转为 $2^{24}$；不能把全部INT32都标成无损。
- F2I，$F=0$：2.5→2、3.5→4、−2.5→−2、−3.5→−4。
- 若目标INT16，正向超界饱和到32767，负向超界到−32768，不能简单截低16位。

**舍入电路**：若GRS分别为guard/round/sticky，保留部分的最低位为 $b_0$，RNE增量为

\[
\mathrm{inc}=G\land(R\lor S\lor b_0).
\]

**实施注意**：相同字段承载INT32定点或raw FP32位型时，数值解释由指令模式决定。NaN、无穷、subnormal、带符号零、异常标志、FTZ/DAZ策略应逐路径列出。项目转换出口“NaN→0”的约定不能扩展成“EXP、FMA、RSQRT全部统一如此”。

**备注**：完整IEEE算术与神经网络近似函数的异常策略并不自动相同。

---

## A2｜补充：Newton误差为什么会二次收敛

**倒数推导**：令 $r_k=(1-e_k)/a$，代入更新式：

\[
ar_{k+1}=(1-e_k)(1+e_k)=1-e_k^2,
\quad e_{k+1}=e_k^2.
\]

在无舍入且 $|e_0|<1$ 时，误差趋向0。若每步有有限字长扰动 $\eta_k$，则实际成为

\[
e_{k+1}\approx e_k^2+\eta_k.
\]

因此误差下降到舍入/量化量级后，不再持续平方缩小。

**RSQRT推导**：令 $y_k=(1+\delta_k)/\sqrt a$：

\[
\frac{y_{k+1}}{1/\sqrt a}
=(1+\delta_k)\left[\frac32-\frac12(1+\delta_k)^2\right],
\]

\[
\delta_{k+1}=-\frac32\delta_k^2-\frac12\delta_k^3.
\]

二次主项要求初值位于合适收敛域；极差初值可能导致发散或反号。规范化、初值表与位宽不能被“再迭代几次”替代。硬件吞吐还取决于每次修正所需的多个乘法和反馈延迟。

**纯定点更新示例**：令 $Q_f=2^F$，$A\approx aQ_f$、$R\approx rQ_f$、$Y\approx yQ_f$。
倒数可使用

\[
U=\operatorname{RNE}(AR/Q_f),\qquad
R'=\operatorname{RNE}\!\left(R(2Q_f-U)/Q_f\right).
\]

RSQRT的一种分级格式为

\[
U=\operatorname{RNE}(Y^2/Q_f),\quad
V=\operatorname{RNE}(AU/Q_f),\quad
Y'=\operatorname{RNE}\!\left(Y(3Q_f-V)/(2Q_f)\right).
\]

除以 $Q_f$ 是带RNE的定点移位，原始乘积保留双倍位宽。修正项包含2或3，不能把所有寄存器
都按只容纳 $[0,1)$ 的格式设计。这里存在逐级舍入，与理想误差递推不同，需重新仿真和确定
guard bit。对于规范化后 $a\in[1,4)$ 的输入，格式更容易保持有界。

**另一类定点sqrt：逐位开方**。把非负整数 $n$ 的二进制位从高到低每两位作为一组 $b$。
维护根前缀 $y$ 与余数 $r$，每组更新：

\[
t=4r+b,\quad c=4y+1;\qquad
(y',r')=\begin{cases}(2y+1,t-c),&t\ge c,\\(2y,t),&t<c.\end{cases}
\]

这是比较、移位和减法构成的精确整数开方；处理完全部位组后得到
$\lfloor\sqrt n\rfloor$，但若要最近舍入的定点sqrt，还需检查余数与输出scale。
每拍处理一组的共享实现约需 $\lceil W/2\rceil$ 次迭代；完全展开可提高启动速率。
它与带整数除法的Newton开方是不同路线，不能只因“都是整数算法”就把硬件成本视作相同。

---

## A3｜补充：统一CORDIC与双曲函数关系

用坐标参数 $\mu_c\in\{1,0,-1\}$，统一写作：

\[
x'=x-\mu_c d y2^{-i},\qquad
y'=y+d x2^{-i},\qquad z'=z-d\alpha_i.
\]

| 坐标系统 | $\mu_c$ | $\alpha_i$ | 常见用途 |
| --- | ---: | --- | --- |
| 圆周 | 1 | $\arctan(2^{-i})$ | sin/cos、atan2、模长 |
| 线性 | 0 | $2^{-i}$ | 规范化后的乘除相关迭代 |
| 双曲 | −1 | $\operatorname{atanh}(2^{-i})$ | sinh/cosh、EXP、log、sqrt |

双曲变换满足：

\[
x'^2-y'^2=(1-2^{-2i})(x^2-y^2).
\]

令实际迭代序列含规定重复级，$H=\prod_i\sqrt{1-2^{-2i}}$。双曲旋转从
$(x_0,y_0)=(1/H,0)$ 出发，可得到 $(\cosh z,\sinh z)$，再相加得到 $e^z$。

对 $u>0$，双曲vectoring使用 $(x_0,y_0)=(u+1,u-1)$：

\[
z_n\approx\operatorname{atanh}\frac{u-1}{u+1}=\tfrac12\ln u,
\]

\[
x_n\approx H\sqrt{(u+1)^2-(u-1)^2}=2H\sqrt u.
\]

所以 $\ln u\approx2z_n$、$\sqrt u\approx x_n/(2H)$。公式成立仍以输入经过范围规范化、有效收敛、正确重复级与有限字长设计为前提。对 $x=u2^e$，log额外加 $e\ln2$；sqrt/RSQRT必须处理指数奇偶。这里是数学构造，不是当前RTL实现声明。[Walther原文](https://www.ece.ucdavis.edu/~vojin/CLASSES/EPFL/Papers/21-Welther-El_funct.pdf)。

---

## A4｜补充：LayerNorm的精确整数统计与Welford合并

**公共尺度整数输入**：$x_i=sq_i$，$S=\sum_iq_i$、$Q=\sum_iq_i^2$。

\[
\mu=sS/L,\qquad
v=s^2\frac{LQ-S^2}{L^2},
\quad LQ-S^2\ge0.
\]

如果 $S,Q,LQ,S^2$ 全部精确保留，则非负性来自实数恒等式，而不是把负数强行夹零。
有限字长不足、舍入后相减可能破坏这一点。中心化元素也可先形成整数 $Lq_i-S$，避免提前对均值取整；代价是更宽乘加。

**Welford逐元素更新**：状态 $(n,\mu,M_2)$。

\[
n'=n+1,\quad \delta=x-\mu,\quad \mu'=\mu+\delta/n',
\]

\[
M_2'=M_2+\delta(x-\mu'),\qquad v=M_2/n.
\]

**两个分片的Chan式合并**：$n=n_A+n_B$、$\Delta=\mu_B-\mu_A$。

\[
\mu=\mu_A+\Delta\frac{n_B}{n},\qquad
M_2=M_{2,A}+M_{2,B}+\Delta^2\frac{n_An_B}{n}.
\]

这些式子在实数上等价；浮点顺序、近似倒数和中间格式仍需明确。用于分片LayerNorm时，要一起保存计数、均值和中心矩，不能只保存两份“已归一化输出”。本页为代数推导与设计比较，不声称项目已接入Welford硬件。

---

## A5｜补充：Softmax误差、尾部截断与32K长度

**logit误差传播**：$p=\operatorname{softmax}(x)$ 的Jacobian为

\[
J_{ij}=p_i(\mathbf1_{i=j}-p_j),
\qquad \sum_j|J_{ij}|=2p_i(1-p_i)\le\tfrac12.
\]

因此对有限输入，有全局界

\[
\|\operatorname{softmax}(x+\Delta x)-\operatorname{softmax}(x)\|_\infty
\le\tfrac12\|\Delta x\|_\infty.
\]

这不代表Attention或整个Transformer都收敛：其后有V投影、残差与其他非线性，logit排序接近时也可能发生采样分叉。

**截断尾部**：稳定Softmax中保留集合的权重和 $S\ge1$，丢弃项满足 $x_i-m<-T$。至多 $N-1$ 个丢弃项，其总权重

\[
\Delta\le(N-1)e^{-T}.
\]

丢弃概率质量与重新归一化后的L1误差分别满足

\[
P_{drop}\le\frac{\Delta}{1+\Delta},\qquad
\|p-\hat p\|_1\le\frac{2\Delta}{1+\Delta}.
\]

$N=32768,T=16$ 时，这个最坏丢弃概率质量界约为 $3.67\times10^{-3}$，不能因为单项
$e^{-16}$ 很小就判定长行必然无影响。实际分布通常更温和，但须用真实模型统计验证。

**PV误差**：若 $\max_i\|v_i\|_\infty\le V_{max}$，将新概率记为 $p'_i$，则有

\[
\|\Delta o\|_\infty\le V_{max}\|\Delta p\|_1
+\sum_i p'_i\|\Delta v_i\|_\infty.
\]

这解释了为何需要把Softmax近似与V格式一起评估。

---

## A6｜可直接插入PPT的算法数值图

以下图由本项目脚本在远端独立生成，均为数学/算法示例，**不是RTL面积、时序或模型精度测量**。
原始CSV与实验说明放在 `_assets/complex_math_methods/`。

### 图1：CORDIC迭代误差与有限字长下限

![CORDIC迭代误差](_assets/complex_math_methods/cordic_error.png)

- 扫描4097个角度，范围 $[-\pi,\pi]$；包含象限约简与有限迭代增益补偿。
- 比较FP64迭代与signed $(W=32,F=28)$ 移位加减。
- 后者角度常数与输入采用RNE，内部移位采用有符号算术右移；每级检查32位不溢出。
- 这验证的是所列算法格式，不代表某个CORDIC IP在同宽下有相同误差。

| 迭代次数 | FP64迭代最大绝对误差 | signed $(32,28)$ 最大绝对误差 |
| --- | ---: | ---: |
| 16 | $3.050\times10^{-5}$ | $3.050\times10^{-5}$ |
| 24 | $1.186\times10^{-7}$ | $1.428\times10^{-7}$ |
| 32 | $4.654\times10^{-10}$ | $5.188\times10^{-8}$ |

本例从28次增至32次时，定点误差没有继续下降；说明仅增加迭代次数不能替代内部精度设计。

可编辑图源：[SVG](_assets/complex_math_methods/cordic_error.svg)；数据：[CSV](_assets/complex_math_methods/cordic_error.csv)。

### 图2：Newton的理想二次收敛

![Newton理想收敛](_assets/complex_math_methods/newton_error.png)

- 初始相对误差设为10%，用100位Decimal计算误差递推。
- 不包含实际乘法、初值和量化误差。
- FP32单位舍入误差线仅作参考，不是每步Newton误差的严格统一上界。

可编辑图源：[SVG](_assets/complex_math_methods/newton_error.svg)；数据：[CSV](_assets/complex_math_methods/newton_error.csv)。

### 图3：Softmax尾部截断的长度相关上界

![Softmax尾部截断上界](_assets/complex_math_methods/softmax_tail_bound.png)

比较 $N=128/1024/32768$、阈值 $T=8/12/16/20/24$ 的最坏丢弃概率质量界。图中曲线是解析界，不能作为某模型的精度下降预测。

可编辑图源：[SVG](_assets/complex_math_methods/softmax_tail_bound.svg)；数据：[CSV](_assets/complex_math_methods/softmax_tail_bound.csv)。

复现实验脚本：[generate_math_figures.py](_assets/complex_math_methods/generate_math_figures.py)；条件：[experiment_manifest.json](_assets/complex_math_methods/experiment_manifest.json)。

---

## A7｜本项目代码与设计文档索引

| PPT内容 | 主要实现/文档 | 读取时的说明 |
| --- | --- | --- |
| 算术资源组织 | [arithmetic_fabric](../rtl/engines/complex/arithmetic/npu_complex_arithmetic_fabric.sv) | 区分通用共享入口与online PV专用lane |
| I32→FP32 | [i32_to_fp32_seq](../rtl/engines/complex/arithmetic/npu_complex_i32_to_fp32_seq.sv) | 存在顺序多拍路径 |
| FP16/FP32→定点 | [float_to_fixed_word_pipeline](../rtl/engines/complex/arithmetic/npu_complex_float_to_fixed_word_pipeline.sv) | 公共64-bit出口，4级流水 |
| EXP范围约简/多项式 | [exp_pipeline](../rtl/engines/complex/arithmetic/npu_complex_exp_pipeline.sv)、[polynomial_stage](../rtl/engines/complex/arithmetic/npu_complex_exp_polynomial_stage.sv) | 保留逐步RNE与近似常数 |
| RECIP/RSQRT/复合函数 | [math_seq](../rtl/engines/complex/arithmetic/npu_complex_math_seq.sv) | 三次Newton；标量调用存在等待 |
| RMS_A8 | [rms_a8_stream](../rtl/engines/complex/streams/npu_complex_rms_a8_stream.sv) | 整数主流与浮点元数据；新增操作数寄存级 |
| 动态A8 | [dynamic_a8_stream](../rtl/engines/complex/streams/npu_complex_dynamic_a8_stream.sv) | 统计、尺度发布与行缓存依合同工作 |
| Online Softmax/PV | [online_softmax_pv](../rtl/engines/complex/streams/npu_complex_online_softmax_pv.sv) | 状态合并、EXP权重流与FMA分子更新 |
| RoPE | [rope_pipeline](../rtl/engines/complex/arithmetic/npu_complex_rope_pipeline.sv) | 旋转计算；不等同CORDIC角度发生器 |
| 精确FP16宽SUM | [wide_sum_datapath](../rtl/engines/complex/arithmetic/npu_fp16_wide_sum_datapath.sv)、[宽归约设计](FP16宽归约数值与指令设计.md) | 4096个有限值的signed53证明；SoC可关闭该路 |
| 算子融合与供给 | [Complex融合设计](Complex算子融合与FP16流水优化设计.md)、[算子级优化](算子融合与编译器算子级优化.md) | 区分稳态II与完整任务周期 |

**使用边界**：文件存在说明实现可供检查，不等于所有模式都在当前SoC镜像启用，也不等于完整长对话或最新时序已经通过。主讲页不混入按日期滚动的实验日志；要展示实测，应另附版本、参数、输入、测量边界和原始报告。

---

## A8｜文献与开源参考

以下均为原始论文、作者/维护者文档或器件厂商文档；本文公式重写与推导未复制原图。

1. Volder J E. **The CORDIC Trigonometric Computing Technique**. IRE Transactions on Electronic Computers, 1959, EC-8(3):330–334. [DOI](https://doi.org/10.1109/TEC.1959.5222693)。用于圆周微旋转方法与历史出处。
2. Walther J S. **A Unified Algorithm for Elementary Functions**. AFIPS Spring Joint Computer Conference, 1971:379–385. [原文扫描](https://www.ece.ucdavis.edu/~vojin/CLASSES/EPFL/Papers/21-Welther-El_funct.pdf)。用于统一坐标形式、双曲函数与收敛条件。
3. AMD/Xilinx. **CORDIC v6.0, LogiCORE IP Product Guide, PG105**, 2021-08-06版。 [官方PDF](https://www.amd.com/content/dam/xilinx/support/documents/ip_documentation/cordic/v6_0/pg105-cordic.pdf)。用于实现配置、范围与精度注意事项，不把厂商IP等同当前RTL。
4. Hauser J R. **Berkeley HardFloat Release 1: Verilog Modules**, 2019. [作者文档](https://www.jhauser.us/arithmetic/HardFloat-1/doc/HardFloat-Verilog.html)。用于浮点格式、转换、FMA及特殊值实现参考。
5. OpenHW Foundation. **CVFPU / FPnew**. [维护者仓库](https://github.com/openhwfoundation/cvfpu)。用于多格式FMA、SIMD、舍入与算术模块组织参考；不自动继承其合规性结论。
6. Zhang B, Sennrich R. **Root Mean Square Layer Normalization**. NeurIPS, 2019. [论文](https://arxiv.org/abs/1910.07467)。用于RMSNorm定义与其相对LayerNorm的数学区别，不把论文速度迁移到本项目。
7. Milakov M, Gimelshein N. **Online Normalizer Calculation for Softmax**. 2018. [论文](https://arxiv.org/abs/1805.02867)。用于在线max/normalizer状态与分片合并。
8. Dao T, Fu D Y, Ermon S, Rudra A, Ré C. **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**. NeurIPS, 2022. [论文](https://arxiv.org/abs/2205.14135)。用于分块注意力与减少中间矩阵访存的思想；不引用其GPU性能作为NPU测量。
9. Kim S, Gholami A, Yao Z, Mahoney M W, Keutzer K. **I-BERT: Integer-only BERT Quantization**. ICML/PMLR 139, 2021. [论文](https://proceedings.mlr.press/v139/kim21d/kim21d.pdf)。用于整数非线性函数的可行路线与比较，不据此宣称W4A8自回归模型已通过。
10. Stevens J R, Venkatesan R, Dai S, Khailany B, Raghunathan A. **Softermax: Hardware/Software Co-Design of an Efficient Softmax for Transformers**. 2021. [论文](https://arxiv.org/abs/2103.09301)。用于base replacement、低精度与模型适配的区别，不能将函数改变描述为无损实现。

**补充阅读问题**：选定函数集合后，比较同工艺/同器件、同输入范围、同目标误差和同吞吐的实现；对没有这一对照的方案，只给结构性判断，不给虚构PPA百分比。
