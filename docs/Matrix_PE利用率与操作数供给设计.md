# Matrix PE 利用率与操作数供给设计

## 统计边界

128 个物理 PE 共用多位宽乘法网络。W4A8 每个 PE 每拍执行 8 个 MAC，峰值为
1024 MAC/cycle；W8A8 和 INT16 的每 PE 有效 MAC 数不同。因此，不能把不同 dtype
的物理 PE 活动槽直接当成同一精度的 MAC 数，也不能把 Matrix 引擎 busy 当成 PE 利用率。

令观察区间为 \(C\) 拍，物理 PE 数为 \(P\)，第 \(t\) 拍真正参与计算的 PE 数为
\(p_t\)，物理阵列执行标志为 \(e_t\)，计算窗口标志为 \(w_t\)。分别统计：

\[
 U_{\mathrm{space}}=\frac{\sum_t p_t}{P\sum_t e_t},\qquad
 U_{\mathrm{window}}=\frac{\sum_t p_t}{P\sum_t w_t},\qquad
 U_{\mathrm{all}}=\frac{\sum_t p_t}{PC}.
\]

- 空间利用率反映每次阵列执行有多少 PE 真正工作，包含 M/N/K 尾块的影响。
- 窗口利用率还包含一次操作数流内部的供给气泡和流水起止开销。
- 全时间利用率进一步包含加载、缩放、归约、控制、引擎等待等所有时间。

`matrix_perf_contract=3` 从 parallel 流的首包可见开始（包括首包背压），直到末包物理执行结束计入窗口；
首末包之间即使 FIFO 暂时为空也计入分母。contract 2 虽已按拍统计活动 PE，却可能漏掉
中间 FIFO 空泡，不能直接与 contract 3 的窗口百分比比较。legacy 路径仍使用其计算步和
物理执行拍定义窗口。组间取数、profile 和 epilogue 不属于这个局部窗口，须看全时间指标。

SoC 的逐拍计数不依赖 Direct 子任务的局部 clear 或外层 Matrix done。可选仿真宏
`NPU_MATRIX_PE_TELEMETRY` 进一步将物理执行分成 private group、通用 tile 和 legacy，
并按 dtype 分类；观察器仅用于仿真，不进入 FPGA 数据通路。分析入口：

```bash
python3 soc/tools/analyze_npu_pipeline_utilization.py <SoC.sim.log>
```

模式分类采用独立的周期报告，其 JSON 标明累计起止周期；不能把它当作 `--delta` 的区间
分类。UART 输出不包含这些诊断行。

## 双缓冲信用与连续供数

通用 tile buffer 和 private W4 group buffer 都使用同步简单双口 RAM，加注册输出 FIFO。
每个 RAM bank 保持一写一读，不复制成真多端口存储器。两项信用涵盖尚未消费的 RAM 读和
FIFO 数据，不能只计算 FIFO 中可见的数据。

设拍前预约数为 \(r_t\)，接受新 RAM 读为 \(a_t\)，消费者接受输出为 \(d_t\)，容量为 2：

\[
 r_{t+1}=r_t+a_t-d_t,\qquad 0\leq r_t\leq2.
\]

若只在 \(r_t<2\) 时允许新读，即便本拍输出正被消费，也要下一拍才归还信用。稳态将出现
`110110…` 的发射节奏。现在允许同拍使用将归还的信用：

\[
 \mathrm{request\_ready}_t=(r_t<2)\lor d_t.
\]

clear、context 已加载及写冲突条件继续参与 ready 判定，不因信用前瞻而放宽。
这里 \(d_t=\mathrm{FIFO\_valid}_t\land\mathrm{consumer\_ready}_t\)；FIFO valid 和
数据来自已注册存储，不依赖本拍 RAM 请求，因此没有请求与输出之间的组合环。
消费者突然阻塞时，最多仍只保留两项未消费数据；数据、tag、first/last、plane/column mask
在阻塞期间保持不变。

该改动没有增加 PE、FIFO 深度或操作数 RAM 容量，也没有改变 W4 code、zero point、
累加、缩放、舍入、饱和等数值合同。测试用独立公式构造 A 字节和 W4 半字节，逐包核对
真实输出；同时覆盖连续消费、下游背压、clear 取消在途数据以及不复位复用。

## 供数规模与全模型限制

private W4 路径的一个 \(M=1,K=128,N=16\) group 包含：

\[
 A=128\ \mathrm{B},\quad B=1024\ \mathrm{B},\quad
 \mathrm{MAC}=128\times16=2048.
\]

128 个 PE 只需两拍即可计算这个 group。通用组件的 256-bit fast L1 取数口读取 A/B 共需
至少 \(4+32=36\) 个有效拍；SoC 已选择 4096-bit 原生读口，私有 group 改为一拍部分 mask
读取 A、两拍全宽读取 B。实际仍有请求/响应、group scale、归约与输出开销。
因此，即使这两拍均使用全部 PE，组级时间利用率仍低。对两拍短流，消除长流的周期性信用
气泡不意味着所有 group 的总周期都会下降。

只计算数据拍，旧 256-bit 组织串行加载与计算的上限为 \(2/(36+2)=5.26\%\)，完全重叠为
\(2/36=5.56\%\)。SoC 私有 4096-bit 组织相应为 \(2/(3+2)=40\%\) 与 \(2/3=66.67\%\)。
这些是只保留装载和计算两项的理想模型，排除了仲裁、组间缩放等实际成本；A/profile 复用
或跨组预取会改变模型，不能将这些比例写成已测 PE 利用率。通用 tile 仍每次消费 256 bit，
不能套用私有 group 的三拍输入量。

同样，若每个 group 的权重均来自 256-bit DDR 总线，仅 B 也需 32 拍，算术强度上限是
\(2048/1024=2\ \mathrm{MAC/B}\)，即 64 MAC/cycle，远低于 1024 MAC/cycle 峰值。
prefill 应让多个 M 行共享同一权重块，使 DDR 读一次的 B 支撑更多计算；decode 的 M=1
则应重用 A/profile、流水预取 B，并让独立 Complex 任务填充窗口，不能以增加 PE 解决供给不足。

## 路径选择以任务完成时间为准

相同 PE 网络可按形状采用不同供数路径。空间利用率更高的路径，若加载、重排、分块合并或
输出控制更慢，也可能让任务总周期增加。选择门禁必须同时检查：

1. 同一输入、同一 descriptor、同一精度下输出逐项一致；
2. 同一计数合同下的活动槽和窗口周期；
3. 从任务接受到结果完成的总周期及 L1/DDR 实际流量。

原生 command ID 属于公共元数据，不是计算参数。当前通用宽阵列入口的严格 descriptor
比较会使部分非零 ID 的 INT16 任务使用 legacy 路径；实测单纯放宽此检查反而减速，故没有
将该实验纳入运行默认值。这是待解决的入口兼容及供数性能问题，不应理解为依赖 ID 选择
性能路径的合理长期设计。

后续优先将通用 tile 的 A/B 读取和结果合并与现有宽 panel 供给能力对齐，再统一入口；
private W4 则优先减少 group 的重复读取及缩放等待，并接入真正共享 B 的多行 prefill。
这些方向须以任务总周期下降为验收条件，不以活跃 PE 数增长代替加速。

分组缩放采用四路 ACCUM 与一路 REDUCE/FINAL，当前组的参数与下一组 profile 通过两个
小寄存 bank 隔离。外部操作数捕获完成后即可释放旧参数，但 DONE 必须等计算及错误排空。
这减少参数读取对缩放流水的阻塞，不增加 PE 或复制权重缓存。协议与数值详见
[总规格第 11.2.5 节](<NPU 指令与硬件架构设计 Spec.md#1125-分组重量化流水与参数双缓冲>)。

具体实测、负例及约束记录见[功能优化日志](logs/NPU功能优化日志.md)与
[机器可读证据](logs/data/npu_pe_supply_20261025.json)。局部 OOC 可使用
`soc/vivado/run_matrix_operand_buffers_ooc.tcl` 复核，不能替代完整 Matrix/SoC 时序验收。

## 多上下文状态与 seed 时序边界

八个 plane 的可达上下文并不相同。plane 0 同时兼容 legacy 的 16 个 context；其余 plane
只接收 parallel 流，context 来自两位 `compute_context`/`result_context`。因此其余七个
plane 各保留 4 个 context 即可，不改变队列容量、128 个物理 PE、每拍乘法数或支持的形状。
高位在端口处显式截取；legacy 在这些 plane 上没有使能，不会因截取而别名覆盖可见结果。

通用流水 PE 的公开结果原本为 48 bit。令 seed 为 \(S\)，各步贡献为 \(d_k\)，旧实现先在
64-bit 状态中累加，再与独立的 seed 相加并输出低 48 bit。模运算的同态性给出

\[
 (S+\sum_k d_k)\bmod2^{48}
 =\bigl(\cdots((S\bmod2^{48}+d_0)\bmod2^{48}+d_1)\cdots\bigr)\bmod2^{48}.
\]

故通用流式配置直接保存 48-bit 的 seed+dot 状态。seed load 初始化该状态，group 首步
覆盖为首个贡献，后续步执行同一 48-bit 加法；读出不再增加一套 seed 加法器。这个等价只针对
原公开 48-bit 模语义，不是在新位置饱和或舍入。W4A8-only 的独立 lane 合同不受影响。

seed 请求、掩码、context 和载荷另有一个寄存边界，使上游 descriptor/path 选择不直接
驱动全部 PE 的状态写控制。该寄存级每拍接收一份 seed；连续 seed 不互相阻塞，算术仍须
排空后才允许 seed。pending 包含未退休 seed，clear 可取消；同 context 同列的读出口用
在途 seed 旁路，保持接收 seed 后立即可读的行为。valid、产品和 seed 载荷不混用复位逻辑。

活动 PE 计数采用固定平衡加法树，避免描述为 128 项线性累加；这只改变组合组织，不改变
统计拍、掩码或分母。宽结果捕获 FIFO 显式使用同步 BRAM，容量和读出协议不变，避免旧
分布式 RAM 读出短路径的 hold 风险。

复核命令为 `make -C rtl/engines matrix-parallel-pe-bank`，覆盖连续 masked seed、立即
读回、clear、16 个 legacy context、48 个乱符号/尾部/反压 split-K group 及 context 复用。
完整 Matrix 的父寄存物理核验可设置 `NPU_MATRIX_REGISTERED_CONTEXT=1`，调用
`run_matrix_vector_ooc_xc7a200t.tcl <out> 2 0 1 0 128 impl`。核验壳观察签名与反馈分离，
不进入生产 SoC；必须区分核心内部、父上下文、外部 IO 以及整个报告的时序结果。

## L1 读事务的有界信用

操作数 FIFO 读信用与外部 L1 事务信用是两个不同边界。通用 tile loader 和私有 W4 group
loader 的 L1 事务上限均为 8；每个已接受请求必须按序接收一个响应，才可回收这项信用。
以 \(p\) 表示未返回请求数，\(a\) 表示本拍接受请求，\(r\) 表示本拍接受已注册响应：

\[
 p_{t+1}=p_t+a_t-r_t,\qquad
 \mathrm{credit}_t=(p_t<8)\lor r_t.
\]

响应 valid/载荷来自 L1 的寄存返回，响应 ready 只由装载/排空状态和拍前 pending 决定；
不依赖新请求 valid，因此信用前瞻没有返回到自身的组合环。请求被反压后不能撤回，地址保持；
已经回收的信用在下一拍体现在 pending 中。错误响应也必须退休，但 stop/held 规则继续限制
后续请求；若错误到达时本拍已有请求被接受，排空须包含这项事务，不能提前发布 DONE。

该边界只减少读队列满时的人工空泡，不增加 L1 端口、存储副本或未完成事务数。A/B 仍按公开
面板 ABI 取数；计算所需的同一组 A/B 从内部 RAM 并行读给 PE。外部响应长期停顿时信用优化
不能创造带宽，不能以无停顿用例的降幅代替完整对话的加速比。具体周期和故障对照见功能日志。

## 带宽匹配与10 token/s的边界

私有 K128 W4A8 组缓存分别跟踪前后半的 B 有效位。最后一拍 B 成功返回时，前半已经完整，
可以与末拍写入同时启动前半同步 RAM 读取；下一拍后半也已就绪，保持两个完整 PE 发射拍
连续。不能提前到末拍之前就发送前半，否则会让两半之间产生气泡。错误响应不触发提前读取，
仍排空已接受请求；下一任务的 clear 取消未完成的包。此项不增加 L1 信用、端口或缓存容量。

200MHz下，10 token/s的预算为20M周期/输出token；应分别报告真实prefill、解码及UART
完整文本端点。不能用MAC峰值或首个短窗口预测已完成的对话速度。

W4A8在M=1、权重每次从外存读取时，理想算术强度约为2 MAC/B。256bit通路每拍32B，
即使忽略profile、A和输出，外存也只能持续供给64 MAC/拍。因此1024 MAC/拍的大阵列
在这种decode合同下不可能全程95%忙碌；95%的发射目标必须限定为内部连续计算区间。
多M行共享权重时，强度上限增为2M MAC/B；M=16才在不计附加流量时匹配1024 MAC/拍。
前提是编译器实际只搬一次B，并且L1内部读出、组间缩放与输出不阻塞，而非只把形状改为M16。

短上下文不能仅增加Complex并行度。须用Matrix/Complex的互斥驻留类别判断关键路径，
优先暴露已有任务窗口中的独立计算，重叠下一组输入与当前组缩放/输出。长历史则须重新测量
QK、KV搬运和PV，不能沿用短前缀比例。prefill的layer-major重排还必须验证每个token行的
量化状态、因果依赖及KV可见性；现有单Linear批处理不能充当全模型验收。
