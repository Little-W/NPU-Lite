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

### 4.1  校准数据不足

当前 `qwen25_w4a8_attention_calibration.json` 明确记录 `calibration_samples=1`，采用 per-tensor
absolute maximum 和 1.05 倍余量。这不足以覆盖中文多轮对话、不同 token 位置、长上下文 KV
分布和 MLP 异常通道。单一样本的最大值既可能被偶然异常值拉大，也可能漏掉后续对话出现的
更大数值。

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

每个候选至少记录：逐 token/group amax、percentile、裁剪率、零值比例、scale 分布、逐层
cosine、relative L2、block 输出误差、最终 logits KL、top-1/top-2 margin 和停止 token 比例。

### 8.2  用块输出目标重新优化 W4A8

保留原生 AWQ W4 作为初值，对每层执行以下搜索：

1. 搜索 activation clipping ratio，而不是强制零裁剪；
2. 搜索 SmoothQuant alpha、异常通道集合和最大平滑因子；
3. 在改变 W4 codes/scale 时，使用真实校准输入最小化 $XW$ 或完整 block 输出误差；
4. 对误差敏感层加入 Hessian 加权或轻量逐层蒸馏；
5. 只有完整 block 和对话质量改善时才接受参数，不能仅按权重 MSE 接受。

### 8.3  保留 group-dynamic A8，但修正合同

v3 的逐 token、group-128 A8 与硬件部分和组织相容，且第 3～4 层误差优于 v2，应作为后续搜索
的实验基础。需要把以下行为写入统一合同：

- RMSNorm 结果保持 INT16 到 GEMM 输入端；
- 每组装载 A-panel 时同步计算 amax 和 A8 scale；
- 每组 INT32 partial sum 使用独立 $s_xs_w/s_y$；
- group 结果在 INT32/更高精度域合并，最终才输出 INT16；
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
2. 对 hidden=896、group=128 的矩阵，逐 token/group 动态 A8 是否是精度、参数量和硬件吞吐的
   合理折中？
3. activation clipping 的目标应优先使用 block MSE、Hessian 加权误差、logits KL，还是混合
   目标？各项目标建议采用什么权重？
4. KV 应保存 INT8、INT16 还是分组低位格式？Q/K 与 V 是否应采用不同 scale 粒度？
5. RMSNorm、Softmax 和 SwiGLU 的最低内部位宽分别应是多少，才能在 4K 上下文保持回答质量？
6. 0.5B 模型自身能力有限时，开放三轮测试应采用哪些任务集和人工检查规则，才能区分模型能力
   与定点误差？

## 11  资料与术语说明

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
