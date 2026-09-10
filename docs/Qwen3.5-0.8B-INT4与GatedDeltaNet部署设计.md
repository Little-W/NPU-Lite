# Qwen3.5-0.8B INT4 与 Gated DeltaNet 部署设计

## 1 目标与验收口径

部署对象为 Qwen3.5-0.8B 的文本 Decoder。当前阶段不导出视觉 Encoder。权重目标为
INT4，Matrix 乘法输入为 W4A8，Decoder 中间结果默认保留 INT16。性能验收使用
100 MHz 逻辑时钟和 64-bit DDR 接口：

- 短上下文解码不低于 2 token/s，即不超过 50,000,000 cycle/token；
- 4K 上下文解码不低于 1.8 token/s，即不超过 55,555,556 cycle/token；
- CModel 与 SoC 都必须与官方模型逐 token 比对，性能门限不能代替正确性门限。

官方配置来源为 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) 和其
[config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)。本地静态规划器严格读取
`text_config`，不使用手写模型尺寸代替官方配置。

## 2 官方文本结构

表 1  Qwen3.5-0.8B 关键尺寸

| 项目 | 数值 |
| --- | ---: |
| Decoder 层数 | 24 |
| hidden size | 1024 |
| FFN intermediate size | 3584 |
| vocabulary | 248320 |
| Gated DeltaNet 层 | 18 |
| Full Attention 层 | 6 |
| Gated DeltaNet K/V Head | 16/16 |
| Gated DeltaNet K/V Head Dim | 128/128 |
| Full Attention Q/KV Head | 8/2 |
| Full Attention Head Dim | 256 |
| Causal Conv kernel | 4 |
| 官方 recurrent state dtype | FP32 |

每四层由三层 Gated DeltaNet 和一层 Full Attention 组成。Full Attention 的 `q_proj`
同时产生 Query 和 2048 元素输出 gate，Attention 输出先与 `sigmoid(gate)` 相乘，
再进入 `o_proj`。这一 gate 不能按普通 Qwen2.5 Attention 忽略。

## 3 Gated DeltaNet 解码语义

每个 Gated DeltaNet 层首先执行四组线性投影：

1. `in_proj_qkv`：输出 6144 元素；
2. `in_proj_z`：输出 2048 元素的输出 gate；
3. `in_proj_b`：输出 16 个 beta 参数；
4. `in_proj_a`：输出 16 个 decay 参数。

Q/K/V 混合投影通过 6144-channel、4-tap depthwise causal convolution 和 SiLU，然后拆成
Q、K 和 V。Q/K 按 Head 做 L2Norm，`beta=sigmoid(b)`，
`g=-exp(A_log)*softplus(a+dt_bias)`。单 token 递推必须按以下顺序完成：

```text
S = exp(g) * S
delta = sigmoid(b) * (v - k^T * S)
S = S + k * delta^T
y = q^T * S / sqrt(128)
```

每层的 `S` 为 `16×128×128=262144` 个元素。18 层共 4,718,592 个元素：

- 官方 FP32 常驻容量为 18,874,368 byte；
- BF16 候选常驻容量为 9,437,184 byte；
- INT8 per-row scale 候选包含 4,718,592 byte 状态和 73,728 byte BF16 scale，
  合计 4,792,320 byte。

1536 KiB L1 只能容纳一层状态和当前 A/B panel，不能将 18 层状态全部常驻。
因此每个 token 必须读入旧状态并写回新状态，性能预算必须计算双向流量。

## 4 精确权重与 DDR 下界

静态规划器根据官方尺寸计算出 752,393,024 个文本模型参数。其中
751,894,528 个 Matrix 权重压缩为 375,947,264 byte INT4；Norm、Conv、`A_log`
和 `dt_bias` 等 498,496 个小参数暂保留 BF16，占 996,992 byte。

现有 MQR1 每个 K-group/输出通道使用 12 byte，对该模型需要 70,490,112 byte。
这一格式在短上下文、FP32 GDN 状态时的纯 DDR 下界已为 60,649,424 cycle，
理论最高只有 1.649 token/s，无法达到目标。

规划的 `CQ32` 紧凑记录用 32 byte 表达 16 个输出通道：一个共享指数、
16 个有符号 INT8 scale mantissa、16 个打包 INT4 zero point 及控制位。它保留 affine
zero point，并把参数流降为 11,748,352 byte。

表 2  64-bit/100 MHz DDR 的理论流量下界

| 方案 | context | byte/token | cycle/token | 理论上限 token/s |
| --- | ---: | ---: | ---: | ---: |
| 现有 MQR1 + FP32 state | 1 | 485,195,392 | 60,649,424 | 1.649 |
| CQ32 + FP32 state | 1 | 426,453,632 | 53,306,704 | 1.876 |
| CQ32 + BF16 state | 1 | 407,579,264 | 50,947,408 | 1.963 |
| CQ32 + INT8 per-row state | 1 | 398,289,536 | 49,786,192 | 2.009 |
| CQ32 + FP32 state | 4096 | 451,613,312 | 56,451,664 | 1.771 |
| CQ32 + BF16 state | 4096 | 432,738,944 | 54,092,368 | 1.849 |
| CQ32 + INT8 per-row state | 4096 | 423,449,216 | 52,931,152 | 1.889 |

4K 项额外计入 6 层 Full Attention 的 INT8 K/V 读取，共 25,165,824 byte/token。
表中尚未包含 burst 首拍、地址配置、仲裁空泡和任何未重叠计算，所以是严格的上限。
结论是：现有 MQR1 和官方 FP32 state 必然不达标；`CQ32 + INT8 per-row state`
才同时为 2 token/s 和 4K 1.8 token/s 留出理论窗口，但短上下文仅有约 0.43% 余量。

## 5 硬件和编译器实现顺序

1. 完成官方 FP32-state CPU/Python oracle，保存每层 Conv state、GDN state、Mixer
   输出和首 token。
2. 对 BF16 和 INT8 per-row state 分别进行首 token、4K teacher-forced 和多轮逐 token
   对比。任何输出不一致时，不得将该状态格式写成可部署结论。
3. 在 Matrix 重量化通路实现 `CQ32`，一次解码 16 通道的共享指数、scale
   mantissa 和 zero point，保持与 8 PE 逻辑 16-lane 写回速率匹配。
4. 为 Complex/Matrix 共享通路增加 GDN 流水：4-tap depthwise Conv + SiLU、
   Q/K L2Norm、sigmoid/softplus/exp、`k^T*S`、外积更新和 `q^T*S`。
5. 将每层状态分片为可装入 L1 的行块。DMA 预取下一状态块时，Matrix 处理当前块，
   Complex 对上一块执行 scale 转换和写回，三者用 Event 流水连接。
6. 生成整 token 静态图。CPU 只写入 token ID、position 和 valid context，启动程序、
   等待中断并读取下一 token。

## 6 当前制品与进度

已新增 `compiler/tvm_backend/qwen35_native_npu_planner.py`。它从官方配置生成完整静态
operator inventory，显式列出 18 个 Gated DeltaNet 递推、6 个 Full Attention、MLP、
LM Head 与所需新硬件，并对 context=1 和 context=4096 输出可机读周期预算。
两个已生成的本地规划文件位于：

```text
.work/qwen3_5_0_8b_int4/decode_plan_ctx1.json
.work/qwen3_5_0_8b_int4/decode_plan_ctx4096.json
```

规划器单测检查官方层型分布、752,393,024 参数、262,144 元素/层的 GDN
状态、4K KV 流量和每层递推算子数量。当前状态是“静态计划与周期下界已建立”；
真实权重量化、状态精度实验、CModel token 和 SoC token 尚未完成，不属于已通过项。

复现静态规划：

```sh
python compiler/tvm_backend/qwen35_native_npu_planner.py \
  --model .work/models/qwen3_5_0_8b \
  --context-tokens 4096 \
  --output .work/qwen3_5_0_8b_int4/decode_plan_ctx4096.json
```
