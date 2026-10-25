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

128 个 PE 只需两拍即可计算这个 group。当前 256-bit 内部 fast L1 取数口读取 A/B 共需
至少 \(4+32=36\) 个有效拍；实际还有请求/响应、group scale 及输出开销。
因此，即使这两拍均使用全部 PE，组级时间利用率仍低。对两拍短流，消除长流的周期性信用
气泡不意味着所有 group 的总周期都会下降。

只计算数据拍并忽略控制开销，串行加载与计算上限为 \(2/(36+2)=5.26\%\)；完全重叠之后也
只有 \(2/36=5.56\%\)。这是当前取数组织的算术界限，不是完整模型的实测值。扩大 L1
容量或 bank 数不会自动扩大这个固定取数口；需要同时改变请求合并、内部分发和预取流水。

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

具体实测、负例及约束记录见[功能优化日志](logs/NPU功能优化日志.md)与
[机器可读证据](logs/data/npu_pe_supply_20261025.json)。局部 OOC 可使用
`soc/vivado/run_matrix_operand_buffers_ooc.tcl` 复核，不能替代完整 Matrix/SoC 时序验收。
