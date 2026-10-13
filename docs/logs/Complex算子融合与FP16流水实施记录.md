# Complex 算子融合与 FP16 流水优化设计

## 1. 问题与实测依据

Qwen2.5-0.5B 的当前静态 SoC 图在每个 Transformer 层中执行两次
以下链路：

```text
8 条 NORM 分片
  -> 4 条 INT16->INT8 REQUANTIZE
  -> 1 条 DYNAMIC_A8
  -> W4A8 Matrix
```

DDR 时序打开的 Verilator SoC 分类计数表明，旧路径在前 400 万周期中
`FP32_REQUANTIZE` 占 Complex 活跃周期的 65.1%，`NORM` 占 29.2%，两者
合计 94.3%。L1 握手停顿只有 22 周期，所以当前主要问题是标量数值通路，
而非 L1 bank 冲突。

已完成的 scaled-F2I 候选把 Matrix 尾处理的输出 scale 折叠到 SIMD
`FP32_MAC/FP32_MUL_SCALE`，再以 SIMD `F2I` 和 DMA 窄化取代逐元素
`FP32_REQUANTIZE`。在相同执行位置，旧图需要约 400 万周期，新图需要
约 200 万周期；`FP32_REQUANTIZE` 计数已归零，`NORM` 因而成为新的
首要瓶颈。

## 2. 当前硬件能力与缺口

Complex 已有两路 FP32 FMA、八路 FP16 mixed-FMA、FP16/FP32 宽归约、专用
Dynamic A8 和 RoPE 流水。当前缺少的不是另一组通用浮点计算器，而是：

1. RMSNorm 的 beat 级并行归约和逐元素流水；
2. RMSNorm、Dynamic A8 和 Matrix 动态 scale 状态之间的直接交接；
3. SiLU、逐元素乘和 Dynamic A8 之间的无中间落地通路；
4. 计算通路与 L1 端口的吞吐匹配。Complex 顶层目前每周期只提交一个
   64-bit L1 请求；两输入 FP16 操作若两个操作数都从 L1 串行读取，
   八路 FP16 算术单元不可能持续满载。后续要通过双 bank 读口、局部 FIFO
   或 producer-consumer bypass 供数。

Q/K/V 已共享一次 Dynamic A8：`q_proj` 是 owner，`k_proj/v_proj` 复用其
A8 code 和动态 state。这部分不应重复实现。RoPE 也已有专用 beat 流水，
后续应在此基础上增加 KV write/quant 旁路，而不应重新搭建 RoPE 算术单元。

## 3. RMSNorm+A8 融合的数学合同

对对称 INT16 residual 和 gamma，记

$$
x_i=s_x q_i,\qquad \gamma_i=s_\gamma g_i,
$$

$$
R=\left(\frac{1}{d}\sum_i x_i^2+\epsilon\right)^{-1/2},\qquad
y_i=R\gamma_i x_i.
$$

per-token Dynamic A8 的 scale 为

$$
s_A=\frac{\alpha\max_i|y_i|}{127}
   =R\frac{\alpha s_xs_\gamma\max_i|q_ig_i|}{127}.
$$

因此 A8 code 可直接写成

$$
q_i^A=\operatorname{RNE}\left(
\frac{127q_ig_i}{\alpha\max_j|q_jg_j|}
\right).
$$

公共因子 $R$ 、$s_x$ 和 $s_\gamma$ 都不进入 A8 code 逐元素计算；它们只
进入 Matrix 最终 group merge 所需的 $s_A$。这一合同的硬件含义是：

- 一路宽归约累加 $\sum q_i^2$，每 token 只调用一次标量 rsqrt；
- 另一路流水计算 $q_i g_i$ 和 absmax；
- absmax 完成后即可生成 A8 code；rsqrt 只生成 scale metadata；
- Matrix ACCUM 不依赖浮点 scale，可在 code ready 后启动；Matrix FINAL/group
  merge 才等待 scale ready。

第一版 fused instruction 建议命名为 `COMPLEX_RMS_A8`，使用 256-byte 外置
descriptor 携带 residual、gamma、A8 output、M4TS state 和 QNorm parameter 地址。
它直接处理最长 4864 元素，不再把 896 宽 RMSNorm 拆成 8 条标量 NORM 指令。

## 4. FP16 与宽累加的精度边界

FP16 只用于范围已受控的逐元素边界，归约不使用 FP16 累加：

| 操作 | 元素路径 | 归约/累加 |
| --- | --- | --- |
| RMSNorm $\gamma x$ | FP16 SIMD | FP32 或至少 48-bit 宽域 |
| RMSNorm $\sum x^2$ | FP16 乘或定点平方 | FP32 或宽定点 |
| SiLU、SwiGLU | FP16 SIMD | 无归约；乘积允许 FP32 内部中间值 |
| RoPE | FP16 FMA | 无跨元素归约 |
| Softmax max | FP16 compare | 宽比较树 |
| Softmax $\sum\exp$ | FP16 exp 输入/输出 | FP32 或宽定点 |
| QK/PV | FP16 乘 | FP32 或宽定点 |

量化精度门禁要分别比较 fused 与现有高精度 CPU 合同的 block output、
teacher-forced logits KL/top-k 以及三轮开放中文对话。仅比较单个 Linear 的
MSE 不能放行。

## 5. 实施顺序

1. **RMSNorm+A8**：消除当前实测最大的 Complex 串行瓶颈，保留宽归约和
   标量 rsqrt，产生 Matrix 直接消费的 A8 code/M4TS state。
2. **SiLU×Mul+A8**：让 gate/up 尾处理产生 FP16 或直接 bypass 数据，不落地
   4864 元素的完整 SwiGLU 中间张量。
3. **RoPE+KV write/quant**：复用已有 RoPE beat 流水，追加 KV 写回出口。
4. **Online attention**：长上下文阶段融合 QK、online softmax 和 PV，避免保存
   完整 score 向量。这一阶段保留 FP32/宽累加，不做纯 FP16 Softmax。

每一阶段都要同时检查四项指标：数值门禁、DDR 时序 SoC 周期、Complex 有效
lane 利用率和 L1 每 bank 请求利用率。算术 lane 数不能单独作为吞吐证据。

## 6. 对外部设计报告的采纳结论

报告提出的“FP16 Vector Datapath + Wide Reduction + Operator Fusion”适合作为
Complex 的数据流方向，但不需要重建一套算术核心。共享 mixed-FMA 核使用同一组乘法
tile 支持 FP32 与四lane FP16；当前生产 beat 为 64 bit：FP32 每拍一个结果，FP16
每拍四个 16-bit 结果。两输入请求队列和结果归属 tag 在两种 dtype 下共用。后续设计采用以下边界：

| 能力 | 当前实现 | 后续动作 |
| --- | --- | --- |
| FP16 mixed FMA | 每拍四个 16-bit lane，单个 64-bit packed beat | 默认优先 FP16；由同一 FMA 核连续输出 |
| FP32 mixed FMA | 共享核每拍一个 32-bit 结果 | 保留为显式高精度路径 |
| FP16/FP32 SUM | 已有独立 stream | 接入融合 descriptor |
| Dynamic A8 | 已有两遍扫描和 M4TS state | 合并到 producer，不再单独调度 |
| RoPE | 已有 ping-pong 输入和连续请求 | 增加 KV 写回旁路 |
| Online Softmax+PV | 已有内部 opcode | 保持宽累加，扩展编译器覆盖 |
| Complex L1 供数 | 仅一条 64-bit 请求通道 | 增加 bank 并行或 producer bypass |

因此采纳的是融合拓扑、精度分层和 producer-consumer 直连，不采纳“删除现有
FP32 能力后重新搭建 FP16 单元”的做法。FP32 fallback 仍用于 rsqrt、exp、
Softmax 归约和少数精度门禁失败的边界。

### Mixed-FMA 结果位宽与精度默认策略

初始面积优先实现曾把四lane FP16 拆成两组 32-bit 请求，并以 first/last tag 暂存和
拼接结果。新的同源 A/B 已验证直接 64-bit beat 的价值：四行×256元素 FP16任务由
1145 降到1081周期（−5.6%），FMA 核 eligible/issue/result 为256/256/256，内部
II=1；代价是 Complex OOC 从40,959 LUT/28,046 FF/78 DSP 增至42,734 LUT/
29,646 FF/79 DSP（+1,775 LUT、+1,600 FF、+1 DSP）。两版 setup WNS均+2.157ns；
两版未布局 hold 均为−0.041ns、54个失败端点。结果说明32-bit出口确实把FP16吞吐减半，
而L1供数与握手只部分遮蔽了这个损失。当前保留四lane直通以满足每拍4结果的目标，
并把后续面积优化集中在FP16算术/规格化/舍入网络；不得把该改动记为面积收益，
也不得仅凭OOC宣称SoC时序闭合。详细同源证据见《NPU面积优化日志》7.235、7.240、
7.242及2026-10-10“四lane单拍输出”条目。

编译器应优先为范围受控且通过精度门禁的逐元素算子选择 FP16，以匹配四lane输出并
减少存储流量；归约、累加、Softmax 状态以及精度敏感边界继续显式使用 FP32 或更宽
定点。不能把dtype默认改成FP16后静默截断FP32输入。

## 7. RMSNorm+A8 优先使用整数码值路径

报告中的公共因子消除还能进一步利用当前 INT16/shared-scale 主干。令

$$
p_i=q_i g_i,\qquad m=\max_i|p_i|,
$$

则 $p_i$ 可由 INT16×INT16 精确写入 INT32，A8 code 直接为

$$
q_i^A=\operatorname{sat}_{[-127,127]}\left[
\operatorname{RNE}\left(p_i\frac{127}{\alpha m}\right)
\right].
$$

逐元素路径不需要先执行 INT16→FP16、FP16 乘和 FP16→INT8。动态比例
$127/(\alpha m)$ 可用 LZC、reciprocal 近似和 multiplier/shift 表示。只有
Matrix FINAL 所需的 scale metadata 使用标量高精度路径：

$$
R=\left(s_x^2\frac{\sum_iq_i^2}{d}+\epsilon\right)^{-1/2},
\qquad
s_A=R\,s_xs_\gamma\frac{\alpha m}{127}.
$$

该等价式成立的前提是 residual 和 gamma 分别使用单一对称 shared scale，
且 A8 为对称 per-token dynamic。当前编译器生成的 INT16 gamma 和 residual
满足这一前提；将来若引入 per-channel gamma scale、非零 zero point 或逐元素
预裁剪，必须退出这条捷径或扩展公式。

`R` 从码值路径中消失不等于 A8 可以在第一次扫描尚未结束时输出：per-token
量化仍要先得到整行 $m$。推荐执行为：

1. 第一遍同时累加 $\sum q_i^2$、计算 $p_i$ 和 absmax；
2. 行尾并行启动标量 rsqrt 和第二遍 A8 编码；
3. A8 beat 产生后立即允许 Matrix ACCUM 消费；
4. Matrix REDUCE/FINAL 只在 $s_A$ metadata ready 后提交。

这使 rsqrt 延时被 A8 第二遍和 Matrix ACCUM 隐藏，而不是把 rsqrt 扩成多 lane。

## 8. Per-token 融合的缓存与带宽约束

per-token A8 需要全行 absmax，因此“完全不保存中间结果”只有两种实现：重新
计算第二遍，或在 Complex 内缓存整行。短 FIFO 只能吸收握手抖动，不能替代
整行存储。Qwen2.5 的两个主要缓冲上界为：

| 融合中间值 | 元素数和格式 | 单缓冲容量 |
| --- | --- | ---: |
| RMSNorm 的 $p_i=q_i g_i$ | 896×INT32 | 3,584 B |
| SwiGLU 的 $\operatorname{SiLU}(g_i)u_i$ | 4,864×FP16 | 9,728 B |

第一版 `COMPLEX_RMS_A8` 可采用无新增大 RAM 的两遍读取。对 896 元素、INT16
$x/\gamma$，一遍分别需要 224 个 64-bit beat；两遍加 112 个 A8 输出 beat，
理论下界为 **1,008 个 L1 请求**。连续请求和四 lane 定点流水的 RTL 实测为
**3,048 周期/次**，已低于 4,000-cycle 预算，且远低于当前约 436,000 周期/次的
分片标量实现。

对于 `COMPLEX_SWIGLU_A8`，优先配置约 10 KiB 单缓冲或约 20 KiB ping-pong
内部 SRAM。否则第二遍必须重做 SiLU 和乘法，节省 L1 落地流量却把非线性计算
翻倍。这个缓冲应作为 Complex 的显式子模块并可综合为 RAM，不能展开成大量 FF。

当前 Complex 只有一条 64-bit L1 请求通道。两路 FP16 输入每元素需要 32 bit，
所以直接从 L1 供数时最多为 2 元素/周期，只能达到 8-lane 峰值的 25%；若再融合
residual、branch 和 gamma 三路 INT16 输入，上限仅约 1.33 元素/周期。高并行路径
按以下顺序解除供数限制：

1. 编译器将同时读取的张量分配到不同 bank；
2. Complex 增加成对读请求，先达到 128 bit/cycle；
3. 对 RMSNorm、SwiGLU 使用内部行缓冲和宽读取；
4. 增加 Matrix→Complex 结果旁路，使 gate/up、O/down 输出不经 L1 往返；
5. 旁路满时回压 Matrix，L1 路径保留为兼容回退。

仅增加第二个 64-bit 端口只能把双输入 FP16 上限提高到 4 元素/周期，仍不足以
持续喂满 8 lane。最终要依赖宽本地缓冲或 producer bypass，而不是继续堆端口。

## 9. 周期收益与 2.1 token/s 缺口

2026-09-13 的 v4 DDR 时序 SoC 运行在 1,900 万周期时累计
`complex_norm=4,799,341`。相邻进度点显示一次 896 元素分片 RMSNorm 约耗时
436,000 周期；24 层各两次再加 final norm，共 49 次，外推约为
**21.4M cycles/token**。

按 RTL 实测 3,048 周期/次，整 token Norm 链约 0.149M 周期，可回收约
**21.25M cycles/token**。当前完整 token 仍估计为 100--110M 周期，单做该融合后
约为 78.8--88.8M 周期，即 100 MHz 下约 **1.13--1.27 token/s**。所以它是
必要的第一步，但不能单独达到 2.1 token/s 的 47.62M 周期上限。

剩余约 31--41M 周期必须由 `SiLU×Mul+A8`、online attention、Matrix→Complex
旁路和权重 DMA/计算重叠共同回收。每个候选都以完整 UART token 完成周期计时；
不能用 CModel 的 36.5M 结构周期或局部 lane 利用率代替 SoC 结果。

## 10. 控制最小化与热循环流水实现

融合 stream 不再用“发请求状态→等响应状态→单 lane 计算状态”描述每个元素。
当前实现把控制限制在行级边界，数据搬运和计算由有效位、计数器和 FIFO 推进：

```text
L1 continuous request
  -> ordered request-tag FIFO
  -> residual/gamma pair
  -> 4-lane INT16 product/reduction register
  -> 4-lane 32x25 scale + RNE/saturation
  -> packed-output FIFO
  -> L1 writeback interleaved with next reads
```

配置合法性检查、依赖于前一步结果的 scalar rsqrt 链以及 `A8_READY` 最后发布仍有
少量边界 phase。它们不位于逐元素热循环，不会按 $K$ 放大控制周期。后续继续把
scalar scale metadata 作为独立 valid/ready worker，使其与第二遍 A8 编码并行；
Matrix ACCUM 在 code ready 后启动，Matrix FINAL 只等待 metadata ready。

这里的“少状态”不是简单减少枚举项，而是规定状态不能参与逐元素吞吐调度。
后续 Complex RTL 统一遵守以下实现合同：

1. 每个输入 beat 只由 `valid && ready` 接收，发射计数器仅在该握手发生时递增；
2. 每个结果 beat 只由输出握手退休，退休计数器与输入发射计数器相互独立；
3. 多笔 L1 请求用有界 tag FIFO 关联返回数据，不能通过 `REQ -> RSP` 状态阻塞后续请求；
4. 乘法、加法、移位、舍入、饱和等组合链按时序边界插入寄存器，流水中携带地址、
   lane mask、行号和异常标志；
5. 下游阻塞只沿 `ready` 链或 skid/output FIFO 传播，不能退回到“等待某一个元素完成”
   的控制状态；
6. 状态数量和状态跳转次数不能随 $K$、行数或 token 长度线性增长；
7. reciprocal、rsqrt 等确实有数据依赖的迭代计算放入独立 scalar worker，通过
   `request/response` 队列与行流水解耦，并尽量与第二遍扫描或下一行预取重叠。

允许保留的状态仅包括 `IDLE/CONFIG/RUN/DRAIN/DONE/ERROR` 这类任务边界，以及
RMSNorm/Softmax 的 scan、reduce、emit 行级阶段。`MASK_REQ/RSP`、`SRC0_REQ/RSP`、
`SRC1_REQ/RSP`、`COMPUTE`、`WRITE_REQ/RSP` 这类按元素重复的状态不允许出现在新热路径中。

当前实现审查如下：

| 路径 | 当前数据级组织 | 结论 |
| --- | --- | --- |
| RMSNorm+A8 | 连续请求、tag FIFO、四 lane 乘加与重量化、输出 FIFO | 符合 |
| Dynamic A8 | 连续扫描与编码流水 | 符合 |
| RoPE | 双 slot 取数、算术流水、输出 FIFO | 基本符合；继续减少 slot 控制 |
| FP32 ADD | 四 slot 取数、双 lane 加法流水 | 基本符合；继续改成显式 beat FIFO |
| FP32 SUM | 扫描/归约阶段流水 | 行级状态合理；写回阶段仍可解耦 |
| 通用 REQUANTIZE/ACT/MUL/ADD/Softmax | 通用控制器逐元素读、算、写状态 | 不符合，必须逐项迁移到专用 stream |

迁移优先级按完整 SoC 活跃周期决定。第一优先是融合 `SiLU(gate) * up + Dynamic A8`，
第二优先是 `ADD_RESCALE` 与 `MUL_RESCALE` 的 beat 流水，第三优先是 online Softmax。
迁移后通用控制器只作为兼容慢路径和异常处理入口；编译器生成的 Qwen 正式图不得再把
大向量热循环落到该兼容路径。

## 11. Dynamic A8 的任务控制压缩

`npu_complex_dynamic_a8_stream` 原先已经把两遍行扫描做成连续请求与 FIFO 流水，
但任务边界仍为每个 M4TS word、每个标量数学步骤和每个 metadata word 分别定义
`REQ/RSP` 状态，共 32 个状态。这些状态不会按元素数增加周期，却扩大状态译码和
下一状态逻辑，并让后续增加字段时继续线性增加枚举项。

现将其压缩为 12 个粗粒度阶段。配置读取由 `state_index` 驱动同一请求/响应阶段，
`absmax*clip`、`/127`、reciprocal 和输入 scale 合并由 `math_step` 驱动同一
scalar worker 接口，scale/Q31/summary/ready 写回由 `meta_index` 驱动同一发布流水。
两遍数据扫描继续使用独立 issue/receive/retire 计数器、request-tag FIFO 和 output
FIFO；因此逐 beat 吞吐、在途请求数和反压路径均未改变。

该修改把控制从“每个微步骤一个状态”进一步收敛为“阶段 + 索引”，但仍保留共享
scalar math 的请求/响应边界。后者有真实数据依赖，只有把它做成可接收多 token 的
独立队列 worker 后，才能安全地进一步消除等待阶段；直接串成组合逻辑会恶化 100 MHz
时序，也不能提高单 token 两遍扫描的吞吐。

## 12. 量化 SiLU 的缓存 beat 流水

Qwen2.5 FFN 的 SiLU 被分成 19 个 256 元素以内的 tile，同一层的全部 tile 使用同一
份 QLT1 数值参数。旧兼容控制器会在每个 tile 内按元素执行读请求、等待响应、浮点
数学序列和写请求，状态跳转次数随元素数增长。当前编译器按 Complex binary32 运算
和 RNE 规则，在编译期枚举全部 INT8 输入，生成逐字节一致的 256 B QLT1 表。六个
64 B FFN 参数记录和查找表构成 640 B 参数区；word 7 保存 8 B 对齐的表内 L1 地址。
19 个 tile 全部标记为 `silu_stream`，直接进入 64-bit beat 流水：

```text
L1 read beat
  -> request-tag FIFO
  -> 8-lane QLT1 lookup
  -> packed-output FIFO
  -> L1 write beat
```

首次使用时，通用控制器只用一个 `ST_QACT_LUT_PRELOAD` 配置阶段和计数器把 64 个
INT32 word 装入本地 256 项表；outstanding 标志确保每个 word 只被请求一次。地址为
0 的 QLT1 仍保留在线建表兼容路径。预装完成后的 beat 模块只有 `IDLE/RUN/DONE`
三个任务边界状态。读发射、读返回、结果保留、写发射和
写完成使用五个独立计数器以及 valid/ready 握手推进；读写请求在现有单个 L1 端口上
交错，任一响应等待不会把数据通路退化成逐元素状态机。tag FIFO 深度为 16，输出 FIFO
深度为 8；发生首个存储错误后停止发射新请求并继续排空已发出的 tag，避免错误恢复
依赖额外的 drain 状态。

远端 Verilator 的 256 元素无停顿回归结果为：

| 路径 | 周期 | 相对旧路径 |
| --- | ---: | ---: |
| 旧逐元素量化 SiLU | 245,299 | 1.00× |
| 在线 QLT1 建表并计算 | 245,555 | `lut_addr=0` 兼容路径 |
| 静态 QLT1 预装并计算 | **2,926** | **83.92×** |
| QLT1 缓存命中 beat 流水 | **134** | **1,830.6×** |

按每层 19 块计算，旧实现为 4,660,681 周期；在线缓存方案为
$245555+18\times134=247967$ 周期；静态预装方案进一步降为
$2926+18\times134=5338$ 周期，相对在线缓存再下降 **97.85%**。24 层按相同
tile 数推导可减少 5,823,096 个 Complex 周期。RTL 测试覆盖全部 256 个 INT8 输入码，
静态表输出逐字节与旧运算路径一致；编译器 31 项与 CModel 44 项回归也通过。以上数字
是 Complex 单元局部任务延时，尚不能替代带 DDR 时序的完整 SoC/UART token 计时。
CModel 对缓存命中仍使用单端口读写握手模型：每 8 个元素计 4 周期，并加入 L1 响应及
任务边界固定项；256 元素对应 134 个执行周期。

这一实现确认了后续改造原则：状态只管理任务生命周期或真正的跨行数据依赖，向量热
循环全部做成有界 FIFO 连接的 beat 流水。下一步将同样迁移 `MUL_RESCALE`，并把
`SiLU(gate)×up` 与 Dynamic A8 合并，消除 SiLU 输出写回和再次读取。
