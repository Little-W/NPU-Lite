# NPU GQA 分块与跨引擎流水调度

## 1. 范围与数值前提

本设计把共享同一 KV 头的多个 Q 头组织为 Direct GEMM 的 M 行，在现有统一 PE 阵列上计算，
并在 L1 中保留一个 Attention chunk 的原始 INT32 score，使 Matrix、DMA 和 Complex 可以
独立推进。它复用已有指令和计算单元，不增加 CPU 张量计算，不复制模型权重，也不展开全部
position 的程序。32K 指上下文容量；实际有效历史由上下文循环决定。

这一调度适用于 GQA 的多个 Q 头共享一个 K 头、Q/K 为 INT16、score 使用同一标量 QRQ1
参数的情况。不能把 per-channel qparams 或逐 tile 不同的量化记录直接合并成整行调用。
Matrix 的 INT32 饱和、score 的既有 Q31 舍入、online PV 的每头更新顺序均保持不变。

**QRQ1 的舍入不能统称为 RNE。** 现有整数 Complex 路径先执行 Q31 high-mul 舍入，再按
POT 规则移位；high-mul 的半整数向正方向进位。Matrix 分组宽累加路径的末端一次 RNE 是
另一套合同。本次只重排独立操作、合并相同逐元素调用，不改变其中任一数值规则。

## 2. GQA 外积组织

设每个 KV 头对应 \(H_g\) 个 Q 头，head dimension 为 \(D\)，一个历史 tile 含 \(T=16\)
个 token。原程序对每个 Q 头分别计算

\[
p_{h,t}=\operatorname{sat}_{32}\left(\sum_{k=0}^{D-1}q_{h,k}K_{t,k}\right).
\]

批量程序把同一个 KV 头下的 Q 组织成矩阵：

\[
P_{H_g\times T}=Q_{H_g\times D}K^T_{D\times T}.
\]

不同 M 行没有归约关系。M 的分配会改变并行加法树分组，但这里先在足够宽的累加器内做
精确整数加法，最后才饱和到 INT32；即使 D=4864，INT16 点积的绝对值上界也小于
\(4864\times2^{30}<2^{43}\)，不溢出 48-bit 部分和。因此批量与单头的 INT32 结果一致。
Qwen2.5 的实例为 \(H_g=7,D=64\)，每个 KV 头、每个 16-token tile 使用一个 `M=7,N=16,K=64`
命令。普通后端仍保留单头模式；批量路径由 `--batch-qk-heads` 显式选择，语义验收前不替换
默认部署包。

Q 在一次 decode 中保持不变，只在进入上下文循环前准备一次。K 面板对同一命令的所有 M 行
复用；不会为七个 Q 头分别从 L1 重读七次 K。
通用生成器默认每条命令最多八行，按 KV 组的实际头数取尾块；七行是该 Qwen 实例的结果，
不作为其他模型的固定分组常数。调用者仍可显式限制 `heads_per_command`。

## 3. 原生数据布局与缓冲生命周期

### 3.1 Direct A

INT16 compact A 的 K 步长为

\[
s_A=8\left\lceil\frac{2M}{8}\right\rceil.
\]

`TRANSPOSE_2D` 只允许紧密的转置输出行。故编译器先用 DMA 清零一段临时行主序区域，复制
真实 Q 行，再把补齐后的行数 \(s_A/2\) 一同转置。M=7 时使用 8 行转置，最后一行不参与计算。
不能直接要求转置核把 7 行输出成带 2-byte 空洞的行。

256-bit Matrix 读取端口还会读取最后一个完整 32-byte beat。实际 A 读取跨度为

\[
B_A=(D-1)s_A+32\left\lceil\frac{2M}{32}\right\rceil.
\]

分配器按这个物理跨度预留空间，再向 64 byte 对齐；不能只预留逻辑 \(D s_A\) 字节。

### 3.2 K 和 C

两个 K 面板分别占 \(D\times16\times2\) byte。新 K 写入必须等待该 bank 最后一个 Matrix
读者完成。全尺寸 Direct C 为 1024 byte，列对组织的地址为

\[
\operatorname{addr}(r,c)=C_{base}+128\lfloor c/2\rfloor+8r+4(c\bmod2).
\]

它不是普通的 M×N 行主序。DMA 用 8 个长度为 8 byte、跨度为 128 byte 的 PACK 段提取
一个 Q 头的 16 个 INT32 score。两个 C bank 的释放事件是其最后一个 PACK 读者完成，
不需要等待后续 Complex 算术完成。

### 3.3 整行 raw score

每个 Q 头的 INT32 score 在 chunk 内连续存储，所需总容量为

\[
B_{raw}=H_Q C_{chunk}\times4.
\]

14 个 Q 头、128-token chunk 需要 7168 byte。Complex 对整行执行 REQUANTIZE，代替每头八条 16-element 调用。若两个相邻 score 行
在物理上连续、并使用同一标量参数，进一步合并为 256-element 调用；有行间空洞时不做
此合并。每个元素仍使用相同参数，舍入与饱和顺序不变。

这段 raw score 缓冲让 Matrix 继续产生后续 QK 结果时，不必等待上一小段 score 完成重量化。
首头 score 完整后，可将它的 `CONTEXT_PATCH + ONLINE_SOFTMAX_PV` 原子对移到第二个 KV 头
QK 期间。移动前显式等待首头 score 的生产者；其余 raw score、K 面板、V 面板和 PV state
均有独立地址。PV FINAL 后才允许复用这些 score 存储。

## 4. 依赖证明与窗口调度

不能假定同一引擎的指令天然按提交顺序完成。RTL 选择的是最老的**已就绪**任务；阻塞的旧
任务可以被其他已就绪任务绕过。因此编译器为每个 bank 写入、最后一个读者、score 整行
生产者和共享参数消费者建立显式事件。

局部 QK region 逐对检查全部 RAW/WAR/WAW。若内存冲突的旧任务不在新任务的显式祖先集合
中，拒绝调度。经证明的 DAG 才允许移除估计器保守使用的同引擎 FIFO 边，比较 Matrix、
Complex、DMA 与关键路径优先级，并在八槽窗口中评分。每条指令最多两个直接事件等待；
只有被其他等待传递覆盖的父事件才可删去。

全模型还必须保护两种复用：

1. 后续投影的 REDUCE 会发布 output scale，必须等待同 bank 上一 epilogue 的读者结束；
   只保护 FINAL 不能保护这次更早的 scale 写入。
2. Gate glue 提前后不再传递 UP 已完成的旧条件，每条 UP requant 链仍须显式等待
   UP 输出终点，不能把新的 gate 就绪事件当成 UP 已就绪。
3. “最后一个 MAC/输出 DMA”的事件必须传递覆盖之前的所有 MAC/输出 DMA。按名称选择
   最后任务不构成完成性证明。MAC 链保护 multiplicand/scale 的全部读者；输出链保护全部
   FP32/F2I/输出缓冲读者。

公开事件池在真实 ordered 边界排空、重置并复用。循环体的物理命令数在插入事件维护指令后
重新计算。不能在 CONTEXT_PATCH 与其目标之间插入 rearm；达到 ordered 边界时，该边界已
覆盖的旧依赖不再跨事件池保留。

## 5. 估计器必须对应硬件

估计器区分“禁止重排的原子边界”和“等待引擎完成的屏障”。PATCH/GUARD 是 sequencer
元数据，处理后直接继续取命令；它们不等待所有活跃引擎排空。固定程序重排时仍把其作用范围
保留为原子区，运行时估计则只保留元数据到物理后继的顺序关系。LOOP END 的重放排空、
真正 ordered 指令和未知内存效果仍保守串行。

分组重量化也按阶段区分内存效果：REDUCE 写外部 output scale，FINAL 只读 packed shift，
不写外部 scale。当前集成 Matrix 把 `DIRECT_RESULT_BYPASS` 固定为 1，部分和经私有总线返回，
不写兼容 L1 C scratch。编译器用 `target.matrix_result_transport=private_return` 明确声明
这个实现合同；未声明的文档仍按兼容 scratch 路径估计，不能擅自删除冲突。

200 MHz 下 10 token/s 的预算为 20,000,000 cycle/token。DDR 流量下界、各引擎服务时间、
Matrix/Complex 交集和 CPU/UART 尾部必须分别报告。局部形状测试、包含解析成本的估计、
完整 UART 吞吐以及长对话语义是不同层次的证据，不互相替代。

## 6. 验证入口

编译器测试包含：物理布局的随机整数 golden、随机就绪任务执行顺序、事件编码、32K 容量
下 32/128-token 循环体、有效长度 patch 邻接、读者终点的祖先关系以及 metadata 的非排空
语义。RTL 分别验证 M=1/2/4/7 的 Direct、真实 bank 转置/PACK 和整行/切片 score 的逐位等价。

生成批量候选时，在原静态导出命令上追加：

```bash
--reusable-context --kv-capacity 32768 --attention-chunk-tokens 128 --batch-qk-heads
```

短历史和长历史需要分别比较 32、128 两种 chunk，不能把短问候的最优值当成长会话的默认值。
当前使用者应先通过完整事件审计与数值测试，再升级实际部署包。

## 7. 后续吞吐匹配的设计约束

编译器优先隐藏没有依赖的任务；真实的整行 A8 范围、online PV 反馈和 buffer 最后读者
仍然构成依赖，不允许为提高估计值删除。若完整图仍超过 deadline，应按完整任务的服务预算
定位需要修改的硬件阶段，而不是继续增加不可被数据流供给的峰值 MAC。

Matrix 的下一阶段方案是让下一 group 的 A/B/profile 供给与当前 group 的缩放/归约重叠，
使用带 tag 的双缓冲信用管理前后两组。结果与量化参数必须来自同一 tag；profile 只在最后
读者释放后覆盖，错误路径排空已接受事务。较宽的内部 L1 端口需要匹配 bank 并行能力，
不能仅把数据端口声明加宽。进一步压缩 FINAL、公共 state 读取及命令准备，才可能缩短完整
Matrix 任务；仅缩短两个乘加发射拍不能代表其余服务也按比例降低。

Complex 的下一阶段方案是交错不同 head 的独立 PV context，令同一共享算术流水在某个
head 等待 RAW 反馈时处理另一个 head。每个 head 内保持原 score、max、sum 和 numerator
更新顺序；context tag 随算术与存储返回，禁止将不同头的分子或归约标志混合。增加算术 lane
必须同时解决返回反馈、scalar exp/sum、value 读取和 state bank 供给，不能按 lane 倍数
线性推断任务性能。若考虑 FP16 替换现有 FP32 运算，还须另行通过 CPU/CModel 数值门禁；
调度重构本身不引入该精度变化。

编译器随后评估 K/V 在 DDR/L1 的原生面板布局，减少反复的 PACK/TRANSPOSE。新增布局必须
由独立 ABI 描述其写入与增量更新，不得只删除读取侧转置而继续使用旧 token-interleaved
存储。低 1 MiB 的 group continuation 地址限制未解除前，也不能把物理 2 MiB 视作该指令
已经可寻址的连续 scratch。

这些约束是后续设计方向，未接入的流水或预算中的加速比例不作为当前 RTL 性能。

具体实验配置、周期、失败候选和源码证据见
[实验日志](logs/GQA批量QK与窗口流水调度实验_20261026.md)。
