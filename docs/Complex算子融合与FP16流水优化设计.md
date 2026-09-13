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
