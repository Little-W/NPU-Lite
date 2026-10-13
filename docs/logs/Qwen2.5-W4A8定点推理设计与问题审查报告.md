# Qwen2.5-0.5B W4A8 定点推理设计与问题审查报告

## 1  审查对象与当前结论

本报告供低位 LLM 推理、编译器和加速器设计专家审查。审查对象为
Qwen2.5-0.5B-Instruct-AWQ 在 Transformer NPU 上的 W4A8 推理方案，重点考察以下问题：

1. 原生 AWQ W4 权重与动态 A8 激活能否支持稳定的多轮中文对话；
2. 当前逐层 scale、zero point、累加和重量化设计是否符合 W4A8 的数值要求；
3. 定点误差能否保持有界，以及哪些条件会使误差逐层放大；
4. 下一轮编译器校准、块级重构和硬件数据通路应采用什么方案。

截至 2026-09-11，结论如下。

- 模型 checkpoint 的 Linear 权重原生为 **AWQ affine UINT4、group size 128、带 zero point**，
  不是从项目内 FP16/BF16 模型临时压缩所得。部署方向固定为 W4A8。
- AWQ W4 权重采用浮点算子执行时能够产生基本合理的中文回答，证明原生 W4 权重可用。当前
  定点路径的主要问题来自 A8 激活、固定输出 scale、Attention/MLP 中间结果和块间误差，不能
  归因于“INT4 权重必然不可用”。
- 当前 `llm-balanced-v2` 在“你好”首 token 和简短事实记忆题上通过，但开放三轮问题出现
  明显跑题。`llm-group-dynamic-v3` 减少了部分逐层误差，仍未通过开放三轮内容质量检查，
  因此没有替换默认 profile。
- 由原生 W4 解码后再编码为 W8 的 Attention 实验没有恢复任何 W4 之前的信息，且把第二轮
  数字 `314159` 错成 `214159`。该方案已经否决，不属于后续部署设计。
- 有限位宽定点数可以实现 LLM 推理，但残差网络不会使误差自然消失。工程上需要通过代表性
  校准数据、按 token/组动态 A8、块输出重构、误差补偿和必要的训练校正，使每层新增误差保持
  在可接受范围内。

## 2  被测模型与可复核文件

模型配置见 `.work/models/qwen25_awq/config.json`。关键参数见表 1。

表 1  模型与权重格式

| 项目 | 当前值 |
| --- | --- |
| 模型 | Qwen2.5-0.5B-Instruct-AWQ |
| 模型类型 | `qwen2` |
| 隐藏维数 | 896 |
| FFN 中间维数 | 4864 |
| 层数 | 24 |
| Attention head / KV head | 14 / 2 |
| 权重位宽 | 4 bit |
| 权重编码 | affine UINT4，带 zero point |
| 权重分组 | K 方向每 128 个元素一组 |
| `config.json` SHA-256 | `bd20ae34a91eb38230b870d39f56677d1cda1e8b6688ad627e6efb6ca9f44090` |
| `model.safetensors` SHA-256 | `c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b` |

当前默认定点包为
`.work/qwen2_5_0_5b_int4/qwen25_npu_quantized_cpu_reference.npu`，SHA-256 为
`e92664a24602d4672a4825721525d4e3f781035d58b939fa1e2662b4cb999f7c`。该值用于区分本报告结果
与历史包，不能用旧日志替代当前包的测试结果。

## 3  当前 W4A8 数值设计

### 3.1  权重表示

对输出通道 $j$ 和 K 方向分组 $g$，AWQ 权重近似为

$$
\hat w_{i,j}=s_{w,g,j}(q_{w,i,j}-z_{w,g,j}),\quad i\in g,
$$

其中 $q_w\in[0,15]$，$z_w\in[0,15]$，$s_w>0$。部署包把代码和 zero point 平移到有符号
INT4 表示，但逻辑值不变。每个分组、每个输出通道保存独立的 $s_w$ 和 $z_w$。

### 3.2  激活表示与矩阵累加

当前默认 v2 对每个 Linear 输入 token 计算一个对称 A8 scale。实验 v3 把粒度改为每个 token、
每个 K-group 一个 scale：

$$
s_{x,r,g}=\frac{\max_{i\in g}|x_{r,i}|}{127},\qquad
q_{x,r,i}=\operatorname{clip}_{[-128,127]}
\left(\operatorname{round}\frac{x_{r,i}}{s_{x,r,g}}\right).
$$

每组先执行 INT8×INT4、INT32 累加：

$$
a_{r,g,j}=\sum_{i\in g}q_{x,r,i}(q_{w,i,j}-z_{w,g,j}).
$$

组结果通过 Q31 multiplier 和整数移位换算到统一输出 scale $s_y$，再加入高精度部分和：

$$
q_{y,r,j}=\operatorname{sat}_{16}
\left(\sum_g
\operatorname{RQ}\left(a_{r,g,j},
\frac{s_{x,r,g}s_{w,g,j}}{s_y}\right)+q_{b,j}\right).
$$

hidden size 896 对应 7 个 group scale，intermediate size 4864 对应 38 个 group scale。该粒度可
与矩阵 A-panel 装载和 group partial sum 合并，不要求 CPU 搬运逐通道参数，也不要求再次读取
DDR 数据。

### 3.3  中间数据精度

当前 CPU 定点参考使用以下数值安排。

| 位置 | 当前表示 | 说明 |
| --- | --- | --- |
| embedding 输出 | INT8 | 使用编译期全局 scale |
| residual 主干 | 逻辑 INT16 | C++ 容器为 `float`，数值严格落在 INT16 网格 |
| RMSNorm 输出 | v2 先转静态 INT8；v3 保留 INT16 到 Linear 入口 | v2 存在重复 A8 编码问题 |
| Linear 输入 | INT8 | v2 为逐 token；v3 为逐 token、逐 group |
| Linear 组内累加 | INT32 | zero point 在乘加中扣除 |
| Linear 输出 | INT16 | 各组经 Q31 重编码后相加并饱和 |
| Q/K/V 与 RoPE | 逻辑 INT16 | 使用逐层静态 scale |
| QK score、Softmax、PV | 定点专用核 | scale 来自逐层 Attention 表 |
| SwiGLU | 当前候选暂用 FP32 | 用于隔离 A8/Linear 问题，尚非纯定点最终实现 |
| final norm | v2 转 INT8；v3 保留 INT16 到 LM head | 避免词表 logits 前过早损失信息 |
| logits | INT16 | INT8 曾不足以分辨接近的候选 token |

### 3.4  参数传递

编译器在包内生成 `npu.quantization.contract.v1`。该表包含一行全局参数和 24 行逐层参数，
每行 24 个字段。全局行保存 embedding、final norm、LM head scale 及 profile 标志；逐层行保存
输入、两个 RMSNorm、Q/K/V/O、QK、Softmax、PV、gate/up/SwiGLU/down、两个 residual 和层输出
scale。第 23 列保存运行方式标志。

逐通道平滑参数存入 `npu.quantization.channel_smooth.v1`。运行时动态 activation scale 由实际
输入计算，不能在模型编译时预先确定。硬件实现时适合由矩阵输入缓冲区旁的归约电路计算，并
把少量 group scale 保存在本地参数 RAM/FIFO；不适合把数千个瞬时 scale 固定占用 LSC 寄存器。

```mermaid
flowchart LR
    X[INT16 层输入] --> N[RMSNorm]
    N --> S[每 token / group 求绝对值最大值]
    S --> Q[A8 编码]
    Q --> M[W4A8 分组 GEMM]
    W[AWQ W4 codes / zp / scale] --> M
    M --> R[INT32 分组结果重编码与合并]
    R --> Y[INT16 Linear 输出]
    Y --> A[Attention 或 MLP]
    A --> D[INT16 residual]
```

## 4  已发现的实现问题

### 4.1  校准数据不足及多样本绝对最大值反例

默认 `qwen25_w4a8_attention_calibration.json` 明确记录 `calibration_samples=1`，采用 per-tensor
absolute maximum 和 1.05 倍余量。这不足以覆盖中文多轮对话、不同 token 位置、长上下文 KV
分布和 MLP 异常通道。单一样本的最大值既可能被偶然异常值拉大，也可能漏掉后续对话出现的
更大数值。

编译器现已支持版本化多样本语料，并完成 8 条独立对话的先导校准，共 20 条消息、10 个用户
轮次，prompt 长度为 30～163 token。该实验避免把不同主题硬拼成一条长对话，并为 531 个
张量及 24 层 Attention 分别合并 8 次观测。然而，直接合并所有样本的绝对最大值仍然失败：
它扩大了多个静态 scale，降低了典型值使用 INT8 code 的分辨率。例如 layer 0 Q-proj input
scale 从 0.008579 增至 0.011561，layer 23 down-proj output scale 从 0.463306 增至
0.510981，LM head output scale 从 0.227496 增至 0.247612。该结果说明扩大样本覆盖是必要
条件，但不能继续使用朴素的全语料最大值作为最终裁剪规则。

### 4.2  v2 在 Linear 前执行了两次 A8 编码

v2 的合同声明 Linear 使用逐 token 动态 A8；实际 CPU 路径先按编译期静态 scale 把 RMSNorm
结果压成 INT8，Linear 随后再根据已经损失信息的数值计算动态 scale。第二次动态处理不能恢复
第一次裁剪和舍入造成的信息损失。v3 保留 INT16 到 Linear 入口并按 group 计算 A8 scale，早期
逐层误差有所下降。

### 4.3  当前逐通道平滑会再次处理原生 W4 权重

SmoothQuant 要求把 activation 的逐通道因子除到前级输出，并把同一因子乘到 consumer weight。
现有输入已经是 AWQ W4，任意逐通道因子不能只通过 group scale 精确吸收，因此当前编译器会
解码 W4、乘因子，再压回 W4。这会引入第二次权重误差。测试也说明简单取消平滑并不能修复
开放三轮回答，表明该问题存在，但不是唯一原因。

后续仍可改变 W4 codes/scale，但目标函数必须从逐权重 MSE 改为真实输入上的 $XW$ 或完整
Transformer block 输出误差，并同时优化裁剪范围、codes、zero point 和 scale。

### 4.4  动态 A8 仍按绝对最大值决定范围

绝对最大值保证当前 group 不裁剪，但一个异常通道会使多数数值只使用少量 INT8 code。对 LLM，
较小的受控裁剪可能比零裁剪获得更低的层输出误差。当前编译器尚未按层搜索 clipping ratio，
也没有采用 percentile、MSE、KL divergence 或 Hessian 加权目标。

### 4.5  Attention 和 MLP 的误差来源没有完全分离

“你好”同输入逐层比较显示，v2 和 v3 在第 2～4 层开始显著偏离 AWQ 浮点算子参考。MLP 的
SwiGLU 输出在早期比 residual 输出更敏感；Attention 的 V/PV 误差也在部分层突然增大。当前
checkpoint 已覆盖 Norm、Q/K/V、RoPE、Attention context、O projection、SwiGLU、down
projection、两次 residual 和 logits，可用于下一轮逐层搜索。

表 2  “你好”最后一个 prompt token 的逐层比较（cosine / relative L2）

| 位置 | v2 | group-dynamic v3 |
| --- | ---: | ---: |
| layer 0 output | 0.9973 / 0.078 | 0.9982 / 0.063 |
| layer 2 output | 0.9729 / 0.241 | 0.9733 / 0.238 |
| layer 3 output | 0.9024 / 0.468 | 0.9473 / 0.328 |
| layer 4 output | 0.8994 / 0.442 | 0.9513 / 0.309 |
| layer 23 output | 0.8879 / 0.477 | 0.8922 / 0.456 |
| final logits | 0.8848 / 0.576 | 0.8866 / 0.540 |

两条路径在该输入下的 top-1 均为 token `108386`（“你好”）。因此首 token 相同不能证明逐层
数值或长对话质量已经通过。

## 5  定点误差的数学分析

### 5.1  单个 Linear 的误差项

设定点输入为 $x+e_x$，定点权重为 $W+E_W$，则

$$
\hat y-y=W e_x+E_Wx+E_We_x+e_{acc}+e_{rq}.
$$

没有饱和时，均匀舍入的单元素误差不超过半个 scale；发生裁剪后，该上界不再成立。由上式可
知，最终误差同时取决于输入误差、权重误差、矩阵范数、累加位宽和输出重编码。只降低某个
activation 张量自身的 MSE，不能保证 $XW$、block 输出或最终 token 更准确。

### 5.2  残差结构不会自动消除误差

Pre-Norm block 可写为

$$
x_{l+1}=x_l+F_l(\operatorname{RMSNorm}(x_l)).
$$

若第 $l$ 层本地定点扰动上界为 $\varepsilon_l$，则保守估计为

$$
\lVert e_{l+1}\rVert\le
\left(1+L_{F_l}L_{N_l}\right)\lVert e_l\rVert+\varepsilon_l.
$$

RMSNorm 能限制进入 Attention/MLP 分支的幅值，但 residual 的恒等项使保守系数至少为 1。
因此不能证明误差逐层趋近于零。若误差近似零均值且层间不相关，方差可能近似相加；实际裁剪、
固定 scale 和近似非线性会产生有偏且相关的误差，可能逐层累积。

工程目标应改为：在代表性输入分布上限制每个 block 新增的误差，并检查全模型 logits、困惑度、
事实保持和异常复读。Block reconstruction、Hessian 补偿和 QAT 的作用是让误差在真实数据上
受控，而不是假设舍入误差会自然抵消。

### 5.3  Attention 与自回归的敏感性

QK score 的扰动为

$$
\delta s=\frac{e_q^Tk+q^Te_k+e_q^Te_k}{\sqrt d}.
$$

Softmax 的 Jacobian 二范数不超过 $1/2$，所以 Softmax 本身不会无限放大小扰动；Q/K 范数、
长序列 exp/sum 近似和 KV 中持续保存的有偏误差仍会改变注意力分布。token 选择是离散操作，
当前两名 logits 很接近时，很小的数值变化即可选择不同 token。此后两条自回归轨迹的输入不同，
不再要求后续 token 与浮点参考逐项相同。验收应比较内容正确性、任务分数、logit/KL、异常复读
和停止行为，不能只用逐 token 完全一致作为唯一条件。

## 6  实验结果

### 6.1  简短事实记忆门禁

`llm-group-dynamic-v3` 的有平滑与无平滑版本均通过三轮简短事实题：第一轮回答“已记住”，
第二轮准确输出 `314159`，第三轮同时包含 `Qwen` 和 `314159`，三轮均生成停止 token。这证明
KV 会话状态和基本事实传递可以工作，但题目过短，不能代替开放问答。

### 6.2  开放三轮对话

三条路径使用相同的 temperature 0.7、top-p 0.8、top-k 20、repetition penalty 1.1、seed 42，
每轮最多 64 token。问题要求记住 `NPU314159` 和 `KV271828`，随后说明矩阵乘法、权重复用、
DDR 和 KV Cache。

表 3  开放三轮结果

| 路径 | 第一轮 | 第二轮 | 第三轮 | 结论 |
| --- | --- | --- | --- | --- |
| AWQ W4 + 浮点算子 | 能说明 NPU 和矩阵乘法；首轮正常停止 | 准确复述两个代号；达到 64-token 上限 | 仍围绕内存优化，但答案不完整 | 模型自身能力有限，但主题保持最好 |
| 当前 v2 W4A8 | 首轮即转向 C++/.NET 缓存话题 | 未复述代号 | 持续讨论无关编号 | 不通过 |
| v3 W4A8 + 平滑 | 首轮保留两个代号，但解释错误 | 丢失两个代号和 DDR/权重复用 | 继续偏离问题 | 局部改善，仍不通过 |
| v3 W4A8 + 无平滑 | 首轮只保留部分信息 | 后两轮丢失代号并出现异常表达 | 出现无关 `OPTIONS` 文本 | 不通过 |

机器可读对照见 `.work/logs/qwen25_quant_open_semantic_compare_20260911.json`。原始日志分别为：

- `.work/logs/qwen25_awq_float_open_3x64_20260911.log`；
- `.work/logs/qwen25_quant_v2_open_3x64_20260911.log`；
- `.work/logs/qwen25_group_dynamic_v3_open_3x64_20260911.log`；
- `.work/logs/qwen25_v3_nosmooth_open_3x64_20260911.log`。

### 6.3  已否决的派生 W8 实验

为了判断第二次 W4 处理的影响，曾把平滑后的 Attention 权重临时编码为 W8，FFN 仍为 W4。
该数据只能表达原生 W4 的逻辑值，不能恢复 W4 之前的信息。短事实门禁第二轮把 `314159` 输出
为 `214159`，第三轮完全丢失事实，因此该实验已撤销。后续不使用 W8，也不保留相应 profile。

### 6.4  八样本绝对最大值校准实验

2026-09-11 的先导语料位于
`compiler/examples/qwen3_int8/qwen25_w4a8_calibration_corpus.json`。生成的统计文件记录
`calibration_samples=8`，校准 SHA-256 为
`4cba6e7c338446302c18a00ef0700aa6ad9dcfbcf4738c301f98698d5f567583`。候选包采用原生 AWQ
W4、逐 token/逐 group 动态 A8 和重新生成的平滑 profile，包 SHA-256 为
`97b4f8346e5c6a25af8aaa1d3f0d2afed02593e2443fbc6fefe4b104c62d0d78`。

三轮事实门禁的前两轮分别输出“已记住”和 `314159`，第三轮输出
“Qwen, the most beautiful number in the world!”并丢失 `314159`；三轮均生成正常停止符。
因此该候选判负，没有替换默认 profile。机器可读结果见
`.work/logs/qwen25_cpu_v3_multisample_multiturn_precision.json`。这一反例排除了“只增加校准
样本并取更大 amax 即可恢复精度”的方案，下一轮必须记录分布并联合搜索百分位裁剪、饱和率
和 block 输出误差。

### 6.5  K-group 单次最终舍入实验

保持 6.4 节候选的 W4 codes、zero point、scale、多样本 calibration、逐 group 动态 A8、
FP32 SwiGLU 和 INT16 logits 不变，只把每个 Linear 的分组缩放结果改为公共指数域累加，并在
全部 group 合并后执行一次 nearest-even 舍入。CPU golden 使用 128 bit 中间值和显式溢出
检查，避免在尚未测量范围前预设 RTL 位宽。

single-round v4 候选包 SHA-256 为
`9a85f833ed4f71c8a185e45805b89d6273cdc515a9bb4158c5c28b977888f41d`。相同三轮事实门禁中，
前两轮继续输出“已记住”和 `314159`，第三轮由多次舍入 v3 的
“Qwen, the most beautiful number in the world!”改善为
“Qwen’s favorite number is 314159.”，三轮均正常停止。门禁 wall time 从 127.80 s 降为
85.96 s；wall time 受主机执行波动影响，只作为附带观测，不用于推导 SoC 性能。

该严格单变量实验说明分组多次舍入确实是当前语义误差源。候选还需通过相同开放三轮测试和
teacher-forced logits 检查，才可替换默认 profile；RTL 位宽必须根据实际累加范围另行确定。
机器可读结果见
`.work/logs/qwen25_cpu_group_single_round_v4_multiturn_precision.json`。

### 6.6  块级 FP32 边界与 Python 成对验收

事实门禁第三问已改为无歧义格式要求。Python AWQ 基线和
`llm-w4a8-fp32-block-v6` CPU 后端均逐字输出“已记住。”、`314159`、`Qwen 314159`，三轮
全部停止。v6 保留 W4A8 Linear，仅把 Norm、Attention、SwiGLU、残差和层间状态恢复为
FP32；候选包 SHA-256 为
`4e7f6568e4c03cc10b11990b32e6b65677cd96cfd438ce2ba55b7974cb5691cb`。

在相同 tokenizer、chat template、采样参数、seed 和 3×128-token 提示下，两侧均能保留
“星河”“山海”，均在第二轮漏写 DDR，并在第三轮包含全部指定关键词。共同漏项属于模型或
提示词表现，不能计为量化误差。CPU v6 仍出现 Python 基线没有的重复短语及更严重概念偏移，
说明剩余量化误差没有消除。下一隔离变量是 Linear 各 group 到统一 INT16 output scale 的
最终压缩；项目已有 `FP32_MAC` 可按组在 FP32 域完成 `INT32 partial × sx × sw + prior`，
因此该验证不要求改变 W4A8 乘法阵列。

### 6.7  FP32 group 累加和无平滑反例

v7 将 CPU Linear 的跨 group 合并改为与 NPU `FP32_MAC` 相同的
`INT32 partial × row scale × feature scale + FP32 prior`，保留 W4×A8 组内乘加。平滑 v7
通过三轮事实门禁。10 条独立提示的首 token 对照中，Python top-1 命中率为 8/10，与 v6
相同；共同 top-8 token 的相对 logit-gap MAE 从 0.7964 降到 0.7268。

无 channel smooth 的严格 A/B 没有改善总体数值：top-1 命中降为 7/10，logit-gap MAE 升到
0.9005，且事实门禁把 `314159` 错成 `1234567891`。这说明“二次 W4 编码必然是当前主误差”
不成立；当前平滑带来的 A8 outlier 抑制收益大于其重编码损失。v7 的单次开放采样仍发生 QWQ/
QQQ 退化，尚未满足发布条件。

## 7  文献与开源实现提供的依据

SmoothQuant 通过数学等价的逐通道变换把 activation outlier 转移到权重，证明多类 LLM 的
W8A8 可行；该工作同时说明平滑变换必须与权重表示共同处理，而不是只修改 activation scale
[[1]](https://arxiv.org/abs/2211.10438)。

ZeroQuant 使用逐 token 动态 activation 编码、分组权重和逐层蒸馏。其 W4/8A8 配置将 Attention
权重保留为 INT8、FFN 权重设为 INT4，说明低位 activation 可用，但简单地把每个 Linear 都设为
同一精度并非论文给出的方案[[2]](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf)。

QQQ 的 W4A8 方法采用异常通道选择性平滑，并最小化
$\lVert Q(X/s)Q(sW)-XW\rVert^2$，还使用 Hessian 信息补偿权重误差。该目标直接说明当前只按
activation/weight amax 生成因子的算法不充分[[3]](https://arxiv.org/abs/2406.09904)。

QServe/QoQ 给出了 W4A8KV4 的端到端系统和官方实现，其中 group scale、权重重排与 GEMM
共同设计，证明 W4A8 可以工程化执行[[4]](https://arxiv.org/abs/2405.04532)
[[5]](https://github.com/mit-han-lab/omniserve)。

I-LLM 研究动态整数 MatMul、整数 Softmax、Exp、Norm 和块级重构，说明复杂函数也可以采用
纯整数实现；其方法包含专门近似和重构算法，不能由普通定点替换直接得到
[[6]](https://arxiv.org/abs/2405.17849)。LLM-QAT 使用无原始训练数据的蒸馏改善低位权重、
activation 和 KV 表示，可作为 PTQ 无法满足质量要求时的后备方法
[[7]](https://aclanthology.org/2024.findings-acl.26/)。

这些工作共同支持“定点 LLM 可行”，同时不支持“误差会自然消失”或“单样本 amax 足以完成
W4A8”这两个假设。

## 8  建议的 W4A8 优化方案

### 8.1  固定权重格式，扩大代表性校准集

保持 AWQ affine W4 group-128。校准集应覆盖中文多轮指令、事实记忆、长文总结、代码、数学、
短 prefill、长 prefill 和 4K 位置附近的 decode。建议先用 128～512 条代表性序列完成第一轮
搜索；该数量是实验起点，不是已验证的最低样本数。

每个候选至少记录：逐 token amax（per-group 只作诊断 A/B）、percentile、裁剪率、零值比例、scale 分布、逐层
cosine、relative L2、block 输出误差、最终 logits KL、top-1/top-2 margin 和停止 token 比例。

### 8.2  用块输出目标重新优化 W4A8

保留原生 AWQ W4 作为初值，对每层执行以下搜索：

1. 搜索 activation clipping ratio，而不是强制零裁剪；
2. 搜索 SmoothQuant alpha、异常通道集合和最大平滑因子；
3. 在改变 W4 codes/scale 时，使用真实校准输入最小化 $XW$ 或完整 block 输出误差；
4. 对误差敏感层加入 Hessian 加权或轻量逐层蒸馏；
5. 只有完整 block 和对话质量改善时才接受参数，不能仅按权重 MSE 接受。

### 8.3  采用 per-token dynamic A8，并修正 group 合并合同

后续 v8～v11 隔离实验已取代本节早期的 group-dynamic 候选。激活采用每个 token row 一个
对称 A8 scale，W4 继续使用 group-128 scale。该方式与 QQQ 的 W4A8 定义一致，并允许把
动态 activation scale 提到全部 group 求和之后应用。需要把以下行为写入统一合同：

- RMSNorm 结果保持 INT16 到 GEMM 输入端；
- 每个 token row 在装载 A-panel 时计算一次 amax 和 A8 scale；
- 每组 INT32 partial sum 只使用静态 weight/output multiplier 与 shift；
- group 结果在宽定点域对齐合并，最后统一应用 token scale 并输出动态范围 INT16；
- 输入全零时使用确定的最小 scale，所有舍入采用 nearest-even；
- 编译器、CPU 参考、CModel 和 RTL 使用相同 saturation 与 zero point 规则。

### 8.4  分开处理 Attention、MLP 和非线性

所有矩阵权重仍保持 W4，激活仍为 A8；不同子层可以使用不同的 clipping/profile 参数。
Attention 重点优化 Q/K scale、QK score、Softmax 分段 MAX/SUM 和 KV 保存精度。MLP 重点优化
gate/up 的联合分布、SwiGLU 输出范围和 down projection 输入。RMSNorm、Softmax、RoPE、SwiGLU
可在 Complex 单元内使用高于 A8 的中间精度，Linear 入口再编码为 A8；这不改变 W4A8 GEMM
定义。

## 9  建议的验证顺序与通过条件

1. **算子级**：每个定点算子与高精度参考比较，覆盖零值、极值、裁剪和分片；记录最大误差与
   saturation 次数。
2. **层级**：对 24 层保存相同位置的 Norm、Attention、MLP、residual 和 logits；找出首个明显
   误差跃迁位置。
3. **短会话**：必须通过“你好”首 token 和三轮事实记忆题，三轮均正常停止。
4. **开放三轮**：检查每轮是否回答当前问题、是否保留前文事实、是否出现异常复读和乱码；与
   AWQ 浮点算子路径比较，不要求采样 token 永久完全相同。
5. **长会话**：前三项通过后再运行总计不超过 1024 个生成 token 的三轮中文对话，并统计质量
   与 KV 长度的关系。
6. **CModel/SoC**：CPU W4A8 质量通过后，才把同一 package/profile 送入 CModel 和开启 DDR
   特性模拟的 SoC。性能测试不得替代回答内容检查。

## 10  请专家重点评审的问题

1. 在只有原生 AWQ W4 checkpoint、没有未压缩权重参与部署的条件下，是否应采用 QQQ 风格的
   block reconstruction 重新优化 W4 codes/scale，还是应进行少量 QAT/蒸馏？
2. 对 hidden=896、W4 group=128 的矩阵，per-token dynamic A8 配合动态 2 的幂输出 scale
   是否是精度、参数量和硬件吞吐的合理折中？
3. activation clipping 的目标应优先使用 block MSE、Hessian 加权误差、logits KL，还是混合
   目标？各项目标建议采用什么权重？
4. KV 应保存 INT8、INT16 还是分组低位格式？Q/K 与 V 是否应采用不同 scale 粒度？
5. RMSNorm、Softmax 和 SwiGLU 的最低内部位宽分别应是多少，才能在 4K 上下文保持回答质量？
6. 0.5B 模型自身能力有限时，开放三轮测试应采用哪些任务集和人工检查规则，才能区分模型能力
   与定点误差？

## 11  外部审查意见复核与采纳结果

收到的外部审查意见进一步检查了 zero point、分组重量化、BF16 teacher、A8 粒度、KV 精度
和非线性位宽。结合当前代码复核后，处理结论见表 4。

表 4  外部建议与当前实现的对应关系

| 建议 | 代码复核结果 | 处理决定 |
| --- | --- | --- |
| 防止把 $q_w-z_w\in[-15,15]$ 截成 INT4 | CPU 路径在 INT32 中执行 `code-zero_point`；CModel/RTL 使用 signed W4 MAC，再减 `weight_zero_point × activation_sum`，没有把差值截回 4 bit | 现有数值实现正确；补强合同与极值测试，避免后续重构引入回归 |
| 避免每个 K-group 独立舍入 | CPU `execute_quantized_awq` 当前确实对每组执行 Q31 乘法和 RNE，再加入 `prior`；down-proj 最多发生 38 次舍入 | 列为最高优先级数值修复；先实现 INT64 golden，再据范围报告选择 48～64 bit 硬件累加器 |
| 使用官方 BF16 teacher | 官方同结构 checkpoint 的 `torch_dtype` 为 BF16，AWQ checkpoint 为 W4 group-128 | 最终部署仍限定 W4A8；BF16 只适合离线 teacher、块重构和验收，不进入 NPU 包。是否长期保留本地副本需结合磁盘约束决定 |
| 对比 per-token 与 per-group A8 | v2/v3 同时改变了早期 INT8 边界和 A8 粒度，现有结果不能归因于单一变量 | 增加 `v3-token`：与 v3-group 都从 RMSNorm INT16 直接进入 A8，执行同输入 A/B |
| 用 $amax\times\rho$ 搜索裁剪 | 与硬件动态归约兼容，只增加一个编译期常量乘法；不需要在线直方图或排序 | 采用 block relative-L2 选择候选，logits KL/NLL/top-k overlap 做二次筛选 |
| 用随机采样长对话定位误差 | 采样一旦分叉，后续输入已不同，不能定位首个数值偏差 | 引入 teacher-forcing 固定 token 序列，逐位置比较 logits；采样对话只做最终体验验收 |
| 第一版使用 KV8，暂缓 KV4 | 与当前先保证长对话功能的目标一致 | 保持 KV8；核心 W4A8 通过后再评估 K/V 异粒度 KV4 |

当前最需要修复的是分组多次舍入，而不是 zero point。以 group $g$ 的 multiplier 和 shift 为
$M_{g,j}$、$k_{g,j}$，INT64 golden 将各项对齐到公共指数 $K_j$ 后累加：

$$
A_j=\sum_g a_{g,j}M_{g,j}2^{K_j-k_{g,j}},\qquad
q_{y,j}=\operatorname{RNE}(A_j2^{-K_j}+b_j).
$$

实现前必须根据真实 profile 统计 $A_j$ 的最大位宽，不能直接假定 48、52 或 56 bit 一定安全。
CPU golden 先使用带溢出检查的 INT64；若实际最坏值可能超过 INT64，则使用更宽中间值完成范围
测量，再决定 RTL 位宽。修复验收依次采用：单 Linear 随机/边界向量、24 层 teacher-forced
checkpoint、事实门禁和开放中文对话。

### 11.1 固定轨迹证据与 scale-only 折叠边界

新增的跨后端 teacher-forcing 使用同一条 Python 生成 token 序列驱动 Python AWQ 与 CPU
W4A8，两端均在强制 token 写入 KV 前记录 top-32 logits。“你好”的 30 个生成位置中，v7
有 26 个位置保持相同 top-1，强制 token 在 CPU top-32 中为 30/30；首次翻转时参考 token
仍位于 CPU 第 3 名。该结果支持“局部 logit 排序误差经采样放大”的判断，也给后续 scale
优化提供了不受采样分叉干扰的验收方式。

保持 W4 code/zero point、仅按静态权重最小二乘改变 group scale 的候选没有通过事实门禁。
根因是 AWQ 每个 group/output 只有一个 scale，无法表达 SmoothQuant 在同一 group 内施加的
不同逐输入通道 factor；继续把 Norm gamma 除以这些 factor 会破坏原模型等价关系。因而
“只改 scale”仍可采用，但优化目标必须是代表性激活上的完整 Linear/block 输出，而不能是
逐权重重构。正式硬件候选使用 Matrix multiplier/shift 的公共指数宽累加和一次最终舍入，
避免把每组部分和送往 Complex `FP32_MAC`；后者只作为精度上界与选择性兜底。

外部意见同时说明，本报告原先提出的“多样本 percentile”并非唯一实现。更适合当前硬件的
第一步是离线搜索每层或每类 Linear 的裁剪系数 $\rho$，运行时仍只计算 group/token amax：

$$
s_x=\frac{\rho\max|x|}{127}.
$$

候选 $\rho$ 不能用 calibration 自身文本验收，应在独立验证集上比较 block 输出和固定 token
序列 logits。这样能区分模型能力、随机采样分叉与真正的量化误差。

### 11.2 QQQ per-token A8 复核与整数 Matrix 候选

QQQ 明确采用对称 per-token activation quantization，W4 权重使用 per-channel 或 per-group
量化；官方代码也以 token-wise activation fake quant 为默认路径。该证据支持把当前候选从
逐 token/group A8 收敛到 **W4 group-128 + A8 per-token dynamic**。per-token 的价值不只
是减少 scale 数量：一个 token row 的 $s^A_t$ 可以提出 group 求和，使 Matrix 先用静态
weight multiplier/shift 宽累加，再在末端应用一次动态 activation scale。

四组 CPU 同输入 A/B 表明，per-token A8 配合 FP32 group 累加能够通过事实门禁；配合宽整数
但继续使用静态 INT16 output scale 时失败；加入动态 2 的幂输出 scale 后，纯整数 group 合并
重新通过，输出依次为“已记住。”、`314159`、`Qwen 314159`。该 v11 候选与 v7 FP32-group
基线的 30-position teacher-forced top-1 一致率为 29/30。因而当前证据不支持“per-token A8
必须依赖 FP32_MAC”，而支持“宽定点单次舍入还必须配合合适的输出动态范围”。

建议专家重点评审以下硬件合同：

1. 每个 token 在线计算一个对称 A8 scale，并以 row metadata 旁路给 Matrix；
2. W4 group-128 的 multiplier/shift 保持编译期静态、按输出通道组织；
3. group 乘积在约 72-bit 的候选宽域中对齐累加，末端只做一次 RNE；
4. 用 row absmax 与 LZC 选择 2 的幂 INT16 输出 scale，避免静态 scale clipping；
5. 对宽度、动态 scale 近似和开放长对话分别做 profile 极值证明、固定 token logits 和多 seed
   语义验收。

v11 目前仅是 CPU golden，尚未成为公开 NPU ABI，也没有完成 RTL、CModel 或 SoC 验收。
使用官方 sampling 参数执行 3×128-token 开放中文对话后，v11 未能在第二轮重复“星河、山海”，
第三轮还出现“哨河”和“DRA”等偏移，故长对话质量没有通过。该结果说明动态输出 scale 修复了
短门禁和主要算术误差，但还不足以免除 block reconstruction、裁剪搜索或敏感层混合精度。

### 11.3  对 output-aware 固定码本方案的首轮实验结论

按本报告建议实现的 output-aware ridge 工具保持 AWQ W4 code/zero point 不变，以真实
per-token A8 partial sum 拟合 `o_proj` 和 `down_proj` 的 group/output scale。它在独立的
Linear 保留集上获得小幅误差下降，却没有通过更关键的端到端门禁：固定“你好”的 30-token
Python AWQ 历史下，全部通过局部筛选的候选为 24/30 top-1 一致、23.7/32 top-32 重合，低于
v11 的 25/30、23.6/32；只启用后层 4 个投影同为 24/30。由此确认该方案值得保留为主线架构，
但“逐 Linear MSE 下降”不能作为 profile 的接受标准。

`alpha=0.98`、`0.95` 的 clipping 搜索也在 Linear 保留集上显示更大改善，但当前 Matrix
合同未将每层 alpha 传递到运行时，不能将其误当成部署结果。下一版必须先增加该静态配置，再以
代表性扩充语料、held-out block output、teacher-forced logits 和开放多轮语义四级门禁共同选择
scale、alpha 和 layer-rescue。详见 `LLM量化推理优化.md` 第 10.14 节。

## 12  资料与术语说明

报告中的测试值来自列出的本地日志，未把 CModel 或 SoC 结果写成已完成结果。`量化`、
`SmoothQuant`、`ZeroQuant`、`QQQ: Quality Quattuor-Bit Quantization`、代码标识和论文题名属于
本技术问题不可替代的术语或来源控制文字，因此按原文保留。其余表述采用项目当前术语。

参考资料：

1. XIAO G, LIN J, SEZNEC M, et al. SmoothQuant: Accurate and Efficient Post-Training
   Quantization for Large Language Models[EB/OL]. 2023.
2. YAO Z, AMINABADI R Y, ZHANG M, et al. ZeroQuant: Efficient and Affordable Post-Training
   Quantization for Large-Scale Transformers[C]//Advances in Neural Information Processing
   Systems. 2022.
3. ZHANG Y, ZHAO L, CAO S, et al. QQQ: Quality Quattuor-Bit Quantization for Large Language
   Models[EB/OL]. 2024.
4. LIN Y, TANG H, YANG S, et al. QServe: W4A8KV4 Quantization and System Co-design for
   Efficient LLM Serving[EB/OL]. 2024.
5. MIT HAN LAB. OmniServe[CP/OL]. <https://github.com/mit-han-lab/omniserve>.
6. KIM S, HOOPER C, GHOLAMI A, et al. I-LLM: Efficient Integer-Only Inference for Fully-Quantized
   Low-Bit Large Language Models[EB/OL]. 2024.
7. LIKHTMAN S, et al. LLM-QAT: Data-Free Quantization Aware Training for Large Language
   Models[J]. Findings of the Association for Computational Linguistics: ACL 2024, 2024.
8. QWEN TEAM. Qwen2.5-0.5B-Instruct model configuration[EB/OL].
   <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json>.
9. QWEN TEAM. Qwen2.5-0.5B-Instruct-AWQ model configuration[EB/OL].
   <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-AWQ/blob/main/config.json>.
10. VLLM PROJECT. INT8 W4A8 quantization with LLM Compressor[EB/OL].
    <https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/int8_w4a8/>.
11. ZHANG Y, ZHAO L, CAO S, et al. QQQ official implementation[CP/OL].
    <https://github.com/HandH1998/QQQ>.
