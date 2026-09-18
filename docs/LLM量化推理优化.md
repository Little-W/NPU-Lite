# LLM 量化推理优化

> 文档类型：数值方案与部署验证总记录  
> 最近更新：2026-09-11
> 适用对象：Qwen2.5、Qwen3、Qwen3.5、LFM2.5 及后续由通用 LLM 编译器导出的模型

## 1. 目标与记录范围

本文件统一记录 LLM 低位宽推理的数值设计、跨模型实验结论、精度门槛和定位方法。单次模型的
完整 token trace、逐层误差表和可复现命令仍保存在对应专项记录中；本文件只引用已经取得的
测量结果，不把计划、推测或硬件通路存在视为模型质量已经通过。

第一版部署采用以下原则：

- 权重以 INT4 为主，激活默认使用 INT8，即 W4A8；
- 权重、零点、scale、裁剪参数和重量化参数均由编译器离线生成；
- Matrix 在最终 GEMM 输出处完成与吞吐匹配的重量化，不能依赖标量 Complex 后处理；
- CPU 不执行大张量数值计算或搬运，只负责会话控制、token 交接和串口输出；
- Python 原生模型负责生成 token oracle，CPU、CModel 和 SoC 必须逐 token 对照；
- 单个首 token 仅用于快速排错，不能代替多提示、长上下文和多轮会话测试。

## 2. 数据格式与数值规则

### 2.1 当前发布基线

| 项目 | 发布基线 | 说明 |
| --- | --- | --- |
| Linear 权重 | INT4 | 优先保留模型原生 AWQ/GGUF 分组和零点 |
| Linear 激活 | INT8 | W4A8 是当前默认计算路径 |
| Matrix 累加 | INT32 | K 分组之间保持累加精度，只在最终组输出时重量化 |
| Matrix 输出 | INT8 或 INT16 | 由静态 profile 选择；敏感残差允许 INT16 |
| KV Cache | 按模型校准选择 INT8/INT16 | 必须通过长上下文逐 token 对照后才能确定 |
| RMSNorm、Softmax、RoPE、SiLU | NPU Complex | 参数由编译器固化，分片归约保持跨片状态 |
| 舍入 | nearest-even | 软件参考、CModel 和 RTL 使用同一规则 |
| 饱和 | 按目标有符号类型饱和 | 禁止依赖 C/C++ 溢出行为 |

AWQ 的 UINT4 权重码不能直接当作对称 INT4。导入时必须保留每组 scale 与 zero point，或在离线
转换后生成数学等价的 signed INT4、零点修正项和 weight sum。运行时不得把官方 weight-only
AWQ 的 FP16/BF16 激活结果误称为 W4A8 结果；W4A8 还包含激活转为 INT8 所产生的误差。

### 2.2 分组与动态范围

一个 scale 覆盖过长 K 区间时，少量异常值会压低其余元素的有效精度。减小 K group 通常可以
降低局部点积误差，但同时增加 scale 容量、Matrix 命令数、参数读取量和组间累加成本。组大小
必须同时满足模型质量和实际周期要求，不能只按单层均方误差选择。

当前编译器应按张量记录以下信息：

- 权重位宽、激活位宽、输出位宽和累加位宽；
- group size、scale 维度、zero point 维度和有无 `g_idx`；
- 对称或非对称编码、舍入和饱和方式；
- 最终输出是否重量化、输出 scale/zero point 与目标类型；
- 异常通道或敏感层使用的高精度覆盖配置；
- calibration 数据集、模型 revision、tokenizer hash 和生成脚本版本。

## 3. 已完成实验与结论

### 3.1 Qwen3-0.6B

固定输入 token `151643` 的 FP32 首 token 为 `14582`。未经校准的全层 W4A4 在完整 K 共用
激活 scale 时输出 `33847`，logits cosine 为 `-0.341887`；把 K group 从 256 缩小到 2 仍未
恢复正确首 token。只有 group=1 得到精确结果，但其 scale 容量和调用数量没有部署价值。

K=32 的按算子混合方案曾取得以下结果：

- Attention Q/K/V/O 与 LM Head 使用 W4A4；
- SwiGLU gate/up/down 使用 W8A8；
- NumPy 和 CModel 首 token 都为 `14582`；
- logits cosine 为 `0.9233806`；
- 输入“你好”时，C++ CPU 与 CModel 都生成“你好”。

这组结果证明 W4A4 存在可工作的局部范围，但只覆盖一个主要数值输入和很短的聊天输出，不能
据此批准全层 W4A4 或长对话发布。详细数据见
[Qwen3混合精度定点化实验记录.md](Qwen3混合精度定点化实验记录.md)。

### 3.2 Qwen2.5-0.5B-Instruct-AWQ

官方 Python GPU AWQ 与 C++ AWQ affine CPU 参考后端使用相同三轮中文 prompt、greedy、
`max_new_tokens=341` 和 `max_context_tokens=1024`。结果如下：

| 轮次 | CPU token 数 | Python GPU token 数 | 相同前缀 | 结果 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 61 | 61 | 61 | 完全一致，正常结束 |
| 2 | 83 | 83 | 83 | 完全一致，正常结束 |
| 3 | 341 | 94 | 4 | 第 5 个生成 token 开始分歧，CPU 达到上限 |

第三轮 `generated_index=4` 的首个差异为 CPU token `99461`、Python token `20412`。这次
测试的 CPU/Python 实际生成总量为 485/238，均未超过 1,024-token 上限。前两轮一致说明
聊天模板和短上下文路径基本正确，但不能排除第三轮位置的近似误差；当前长对话精度门槛判定为
未通过。

top-k 诊断进一步显示，Python GPU 的 20412 与 99461 logits 都为 18.6875，在 FP16 输出中
完全同值；CPU 的对应值为 18.6906796 与 18.6939945，后者只高 0.0033149。分歧来自两种
参考实现的计算精度和归约次序在平局位置产生不同选择，尚不能据此判定 W4A8 不可用。只在 CPU
最终 argmax 前转换 FP16 会在第一轮制造新的错误平局，实验已判负并回退。

详细 prompt、日志 SHA-256 和后续检查点计划见
[Qwen2.5三轮长对话量化精度核验.md](Qwen2.5三轮长对话量化精度核验.md)。CModel 和 SoC 的完整
数值图尚未执行到三轮结束，不能用分阶段 activation 包的正确 token 或 2.177 token/s 性能
结果代替本项精度验收。

### 3.3 当前跨模型判断

| 方案 | 当前判断 | 使用条件 |
| --- | --- | --- |
| 朴素全层 W4A4 | 不作为发布方案 | Qwen3 实验已显示严重精度损失 |
| 按算子 W4A4/W8A8 | 保留研究与可选优化 | 每个模型必须重新校准并通过完整多轮 token 对照 |
| 全层 W4A8 | 第一版默认方案 | 保留原生分组/零点，敏感输出允许 INT16 |
| 原生 AWQ weight-only | 精度 oracle | 用于确认模型与聊天模板，不代表 NPU W4A8 误差 |
| W4A8 + KV INT8 | 待长上下文验证 | 必须单独测量 KV 误差随 position 的增长 |

## 4. W4A4 与 PE 基础乘法器决策

现有证据不足以认定 W4A4 完全没有实用价值。公开研究中的 Atom、QuaRot、SpinQuant 和 BCQ
表明，W4A4 可以在细粒度分组、异常通道处理、旋转或训练期优化后达到可用精度；QServe 采用
W4A8KV4，说明 W4A8 是更容易工程实现的一种折中。上述论文不能直接证明本项目当前实现已经
达到相同质量，只能说明不能根据一次朴素 W4A4 失败就删除该能力。

当前 `npu_matrix_outer_pe` 中的 4×4 叶乘法器由 W4A4、W4A8、INT8 和 INT16 共同使用。
W4A8 会把 INT8 activation 分解为两个 nibble，与 INT4 weight 复用同一批叶乘法器。项目中
没有一套只服务于 W4A4 的独立乘法阵列。因此当前保持 4×4 最小单元，不直接改成 4×8。

只有候选 4×8 结构同时满足以下条件，才进入替换评审：

1. W4A8、INT8 和 INT16 的每周期有效 MAC 数不下降，指令 ABI 不变；
2. 在同一 FPGA、同一综合策略和同一 100 MHz 约束下，LUT/FF 减少且 WNS 为正；
3. Qwen2.5、Qwen3.5 和至少一个小模型的完整多轮测试证明全部可部署 W4A4 候选均不能通过；
4. packed INT4 存储、逐元素操作和现有软件包的兼容性不受影响；
5. ASIC 结构估算同样显示部分积、符号扩展、选择和归约逻辑的总面积下降。

## 5. 精度定位流程

### 5.1 参考顺序

每次模型升级或数值策略修改按以下顺序验收：

1. Python 原生量化模型生成 greedy token oracle；
2. C++ CPU 使用相同 tokenizer、聊天模板和模型数值规则逐 token 对照；
3. CModel 使用同一部署包和静态 NPU 程序逐 token 对照；
4. RTL 单元测试核对整数点积、重量化、Complex 分片和 KV 读写；
5. 启用 DDR timing 的完整 SoC 仿真逐 token 对照，并记录每 token 周期。

任一级首次出现分歧时，应停止用该后端继续生成“参考答案”。可读文本不能替代 token 一致性。

### 5.2 首个分歧点的检查项

在首个不同 token 的绝对 position 保存以下数据：

- 最终 logits top-k、top-1/top-2 margin 和参考 token 的排名；
- 每层输入 residual、RMSNorm 输出和 scale；
- Q/K/V 投影、RoPE 输出、注意力 score 与 Softmax 输出；
- KV 写入值、物理 ring slot、读取值和有效上下文长度；
- Attention 输出、MLP gate/up/SiLU/down 和层输出 residual；
- 每次 Matrix 的 INT32 accumulator、最后一组重量化参数与 packed 输出。

先查找第一个超过误差阈值的层，再对单一因素执行 A/B 实验。优先比较：activation group、裁剪
headroom、敏感层 INT16 输出、KV INT8/INT16、RMSNorm/Softmax 近似和累加次序。禁止同时修改
采样规则、聊天模板和多个数值参数后把 token 恢复归因于其中一项。

### 5.3 建议的误差统计

每个检查点至少记录余弦相似度、RMSE、最大绝对误差和饱和比例。最终 logits 还应记录参考
top-1 与近似 top-1 的 logit、参考 top-1/top-2 margin、top-5 交集和参考 token 排名。对于 KV，
按 position 绘制误差和饱和比例，区分新写入误差与多次读取后模型对误差的放大。

## 6. 多轮与长上下文验收条件

第一版模型发布必须同时通过以下检查：

- 固定模型 revision、tokenizer hash、部署包 hash 和编译器提交；
- 至少三轮连续中文对话，不调用 `/clear`，累计生成不超过 1,024 token；
- greedy 模式下逐 token 与 Python oracle 对照，正常结束与达到长度上限分开报告；
- 覆盖短输入、长回答、历史总结、代码或数学中的至少三类提示；
- 分别记录 prefill 和 decode 的每 token 周期、KV DDR 字节数、Matrix/Complex/DMA 周期和 PE 利用率；
- CModel 与带 DDR timing 的 SoC 使用相同 token contract；
- 性能优化不得通过跳过算子、减少有效 token、使用预置 activation 或关闭 DDR 时序取得。

对于允许数值不完全一致的后续采样模式，应另行定义任务准确率、困惑度和文本质量阈值；在当前
greedy bring-up 阶段仍以逐 token 一致为硬条件。

## 7. 当前问题与下一轮实验

| 优先级 | 实验 | 要回答的问题 | 当前状态 |
| ---: | --- | --- | --- |
| P0 | Qwen2.5 第三轮首分歧 top-k 与逐层检查点 | 哪一层第一次产生足以翻转 token 的误差 | top-k 已完成；逐层待执行 |
| P0 | Qwen2.5 完整数值图 CModel 三轮 | NPU 编译结果是否复现 Python oracle | 尚受完整 Attention/层图缺口阻塞 |
| P0 | Qwen2.5 DDR SoC 三轮 | KV 增长下的精度和周期变化 | 等待完整图后执行 |
| P1 | 多提示 activation calibration | 现有 scale 是否对长对话覆盖不足 | 待对照单样本与多样本结果 |
| P1 | KV INT8/INT16 A/B | 第三轮漂移是否主要由 KV 精度导致 | 待执行 |
| P1 | W4A4 按算子敏感度扫描 | Attention、LM Head 是否可稳定保留 W4A4 | 待执行 |
| P2 | 4×4 与 4×8 综合及 ASIC 结构比较 | 改变叶单元是否真正减少面积且保持吞吐 | 仅在 W4A4 删除条件满足后执行 |

每项正向结果必须记录模型、输入、命令、提交、日志和测量条件，再提交对应代码与本文更新。
失败实验也应保留能改变设计判断的数值结果，防止重复尝试已经证伪的配置。

## 8. 参考资料

1. [Understanding INT4 Quantization for Language Models](https://proceedings.mlr.press/v202/wu23k.html)
2. [Atom: Low-bit Quantization for Efficient and Accurate LLM Serving](https://arxiv.org/abs/2310.19102)
3. [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456)
4. [SpinQuant: LLM Quantization with Learned Rotations](https://arxiv.org/abs/2405.16406)
5. [BCQ: Block Clustered Quantization for 4-bit W4A4 LLM Inference](https://arxiv.org/abs/2502.05376)
6. [QServe: W4A8KV4 Quantization and System Co-design](https://arxiv.org/abs/2405.04532)
## 9. Qwen2.5 三轮长会话严格门禁（2026-09-10）

`qwen25_awq_oracle_three_turn_long.json` 固化 Python GPU 原生 AWQ 的三轮中文 greedy
trace。三轮分别生成 **61 / 83 / 94** token，共 **238** token，均以 151645 结束；runner
总生成上限是 **1,024**，不是每轮 1,024。三段 prompt delta 分别包含 **46 / 33 / 29**
个待消费 token，连同官方 trace 的后续 decode，需要连续执行 **343** 个 position program，
覆盖 position 0..342。为允许输出用满总生成上限且仍保留全部 prompt/生成状态，package
必须覆盖 position 0..1128，KV capacity 至少为 **1,129** token。

官方 oracle 日志 SHA-256 为
`2f3e651838f4f64d54ed85aa82648c02c4840e5d5b4b7b430c1070d60146f0d3`。CPU AWQ
trace 的前两轮与其完全一致，第三轮前 4 个 token 一致，随后 CPU 产生 99461，而 GPU
oracle 产生 20412；两者对应文本为“已经”与“是”，Python FP16 logits 同为 18.6875，CPU
logit 差仅 0.0033149。CPU 日志 SHA-256 为
`57bc9962a0f2c39d873b1d7c9c74e393a366a0b8ed5e3cb177bddf7b203e0d0c`。完整图验收因此
在首 token 108386 和 tie 前所有位置严格采用 GPU trace；第三轮 index 4 明确允许
{20412, 99461}。若选择 99461 后上下文发生变化，后续不再套用 GPU token 序列，但必须
正常生成 stop token、保留完整 trace，并通过人工或规则语义检查及错误/乱码检查。

`qwen25_full_session_validation.py` 只接受完整 `Q25FUL1` package：禁止 activation replay，
要求同一 persistent session、CPU 大张量搬运为 0、position 0..1128 连续可执行且 KV
capacity 不少于 1,129。trace 必须逐轮记录 prefill/decode cycle、随 context length 的 token/s、KV
驻留/读/写字节和 PE issued/occupied slots；首个 token 分歧必须附 logits 与非空逐层 tensor
checkpoint；未批准的高 margin 分歧仍立即失败。当前 Q/K/V/RoPE/scatter 垂直切片会在进入 NPU 前被该门禁拒绝，真实图仍
fail-closed 于 `layer_0_attention_qk`，尚未获得完整 token 或多轮性能结果。

## 10. 区分量化误差与解码策略退化（2026-09-10）

长文本复读不能仅凭 INT4 输出直接归因于量化。对“详细介绍人工智能的发展历程，300字”
使用同一 Qwen2.5 AWQ checkpoint 测试时，Python GPU 原生权重在 greedy 解码下同样反复生成
相同句式并耗尽 512-token 上限。这证明该案例的直接触发因素是解码策略，而不是 CPU AWQ
反量化、KV cache 或 NPU W4A8 lowering。

该 checkpoint 随附的发布配置为 temperature 0.7、top-p 0.8、top-k 20、repetition penalty
1.1。CPU 与 Python 参考后端统一实现这些参数后，seed 42 的两次回归均生成完整多段中文并
正常结束。对应日志在 `.work/logs/qwen25_sampling_20260910_200458/`。这项结果只解除“复读”
故障；回答中的事实准确度仍受 0.5B 模型容量限制，不能用采样通过替代模型质量评估。

因此后续使用两类互不替代的门禁：硬件数值一致性采用 greedy 和固定 token oracle，交互质量
采用 checkpoint 发布采样参数并检查正常终止、重复率、乱码和语义。SoC 若要提供同等交互
质量，需要在 NPU token-selection 路径实现 repetition penalty、Top-K/Top-P 与采样；禁止由
CPU 扫描完整 vocabulary logits。

## 11. 同步量化图的 CModel 语义实测（2026-09-11）

本轮用当前 MQR2 composition、输入“你好”和 checkpoint 发布参数（temperature 0.7、top-p
0.8、top-k 20、repetition penalty 1.1、seed 42）运行连续 CModel。模型在第 46 个生成 token
输出 `<|im_end|>`，说明 tokenizer、UTF-8 和停止符路径可运行，但正文为：

> 你好，请问我的问题是否会有系统的功能？请根据阿里巴巴的“Q”系列访谈，提供一个关于“Q”系列访谈中可能会涉及的信息，并以英语小写字母形成数字拼图作答。

该输出把简单问候误解为另一个请求，且重复“Q 系列访谈”，因此人工语义结论为 **失败**。
不能使用“非空、Unicode 合法、产生 stop token”代替语义验收。旧报告中的结构检查字段曾把
这类输出写成 `passed=true`；现已拆成 `structural_passed`，未经完整文本审核时固定保留
`semantic_review_status=pending` 和 `passed=false`。

这轮 CModel 的 prefill 为 1,425,184,644 cycle；45 个实际 decode step 为
2,258,228,598 cycle，稳态为 **1.9927 token/s@100 MHz**。最差非线性误差集中在 Attention
PV，最低 cosine 约 0.9683；后续量化精度实验优先检查 PV、KV 精度与 Attention 输出
重量化。日志 SHA-256 为
`4c19b1100e3480816dcf132bcaf0ab8bfe6a3cd4d8e0f5036c9e06efe75e4096`。

同步 NPU 量化图的 CPU 后端在同一输入下先输出“你好！请问您有什么问题或需要帮助吗？”，
随后也退化为中英混杂且在 64-token 上限前没有正常收束，故同样判为失败。这说明除 CModel
问题外，当前导出量化图本身仍有精度缺口；它与 2026-09-10 通过的原生 AWQ affine CPU
参考不是同一个数值图，不能混用结论。CPU 日志 SHA-256 为
`6aeea981a0f3e77f5aadb8c6d7907af817c8dd2c4e0e187667aecbf3010e3ccc`。

本轮同时发现开发期 CModel 使用 Python `random.Random`，CPU 使用 C++
`std::mt19937_64`，导致相同 seed 的第二个 token 已分叉。CModel 已改用与 libstdc++ 位级一致
的 MT19937-64 和 float32 sampling 计算；修复后的短 trace 必须复现 CPU 的前四个 token：
`108386, 6313, 109194, 87026`（“你好！请问您”），然后才允许继续比较量化算子误差。
实际复测未通过该门槛：CModel 产生 `100437, 104071, 102493, 3837`（“欢迎来到地球，”）。

首位置 Top-20 诊断把差异定位到 sampling 之前：

| 后端 | token 108386 logit | token 100437 logit | 原始间隔 | repetition penalty 后间隔 |
| --- | ---: | ---: | ---: | ---: |
| 同步量化 CPU | 22.9770832 | 18.4271660 | 4.5499172 | 2.4610915 |
| 当前 Python 组合式 CModel | 22.0625000 | 19.1093750 | 2.9531250 | 0.9474432 |

输入“你好”已经包含 token 108386，因此 repetition penalty 会压低该 token。CPU 的剩余间隔仍
足够大，seed 42 选择 108386；组合式 CModel 的间隔显著变小，采样转而选择 100437。代码
审查确认二者此前只共享 Linear composition：CPU 使用 INT8 embedding 和编译期静态边界
scale，Python 组合式 CModel 使用原始浮点 embedding，并对非线性算子逐次动态量化。该路径
只能作为算子和周期诊断，不能代表与 CPU 同步的完整硬件图。后续以静态全图为唯一量化
contract；CPU 快速参考与静态 CModel 必须共享 embedding、每个量化边界、KV 表示和采样器。
Top-20 CModel/CPU 日志 SHA-256 分别为
`34ff9fd8d766d6c898963ee45f5cab1ea67fecfce7c27e095db69a1902c5dba0` 和
`b9778cbc9b2cfd8a901b48ab18e7461f2475439ba8f4cfdf10af03e0aeb26cbe`。

编译链此前让 composition 和 CPU package 分别引用不带/带 Attention 表的两个校准文件。
二者现有 531 个 Linear scale 相同，但工具版本、内容 SHA 和完整性不同，存在后续静默漂移
风险。默认值已合并为带 Attention 表的单一校准文档；重建后 composition 绑定 calibration
SHA `75650b87bb03c8d99572e16e1c4bfe1f1aedc6668da5c38ba4616e8f6bbae64e`。
统一后用相同 seed 重跑 64-token CPU，token 序列和上述退化文本没有改善，故该问题不能归因
于旧、新校准文件当前的 Linear 数值差异。下一轮应使用覆盖多类中文 prompt、参考回答 token
和长位置的标定集，并分别统计每层边界、KV 与 PV 的饱和率；在这些指标完成前不调整采样参数
来掩盖数值误差。重建后的 composition/CPU package SHA-256 分别为
`e0dd477c9ef98d7b704954a3719fe118879b7dae4a4201862792bc91c5f60234` 和
`313c55e546e3339d7a5d234f73b44fe9526b2ad472fa03fcc73978dc05d144f1`；CPU 语义日志
SHA-256 为 `e72ed2d41b32ca43093a4d943fd9dda068a015bc249446cb028e3950f9e7fffb`。
## 2026-09-11：CPU 量化参考与静态 CModel 的路径边界

Qwen2.5 的量化精度判断先在 CPU NPU-quant simulator 上完成。该后端读取与 composition
绑定的 marker=3 包，执行编译期 INT8 scale、AWQ affine INT4 code/zero point、INT32
累加、Q31 重量化以及与 CModel 共用的 Complex 整数 kernel。它用于快速判断量化后的完整
文字是否可用；Python CPU/GPU 后端始终执行 AWQ 权重反量化后的原生浮点模型，只作为语义
基线。

原 `qwen25-cmodel-chat` 实际是 Python 组合诊断：Linear 进入 CModel，但 embedding 和
非线性边界使用浮点模型与运行时动态量化。首位置 Top-20 logits 已证明它与静态 CPU 图在
采样前就不一致，因此该入口改名为 `qwen25-cmodel-composition-diagnostic`。正式
`qwen25-cmodel-chat` 在连续 KV 的静态全图达到 `whole_token_executable=true` 前保持
fail-closed，不能用组合诊断结果验收量化语义。

校准器新增 `--messages-json`，允许用一条完整的 system/user/assistant 多轮 ChatML 序列
覆盖生成文本和后续 user turn，同时仍只导出编译期静态参数。首个 6-message、222-token
中文候选的 calibration SHA-256 为
`3d638dbaa25a82a6fa38098f9e7e49c9474da86323f953745d6f3c485f86814c`。其部分 Linear
scale 最大放大 3.616 倍，Attention scale 最大放大 2.575 倍；CPU 正式采样输出为
“你来自中国，有非常大的能力。请随意 Asking!”，13 token 正常停止但语义和语言一致性
均不合格。该候选被拒绝，不替换默认校准。结果表明简单对长 transcript 取统一绝对最大值
会牺牲 decode 分辨率，后续应分别设计 prefill/decode profile，并对 QK、PV、residual 等
角色做受约束的独立校准。

## 2026-09-11：恢复 AWQ 浮点算子 CPU 基线

新增 `qwen25-cpu-float-package` 和 `qwen25-cpu-float-chat`，恢复早期精度较好的 CPU
参考路径。该路径仍读取当前 Qwen2.5-0.5B-Instruct AWQ checkpoint：大线性层保存原生
affine UINT4 code、零点和 group-size=128 scale，并在 CPU 上反量化；embedding、共享
lm_head 和 norm 参数保持 checkpoint 的 FP16，RMSNorm、RoPE、Softmax、SwiGLU、残差及
KV 运算使用浮点参考语义。它不是已删除的 dense 浮点模型，也不作为硬件性能结果。

使用 checkpoint 官方采样参数，输入“你好，请简短介绍你自己。”，恢复后的 CPU 路径输出：

> 你好，我是Qwen，一个由阿里云开发的AI助手。我的名字是Qwen，我将用我的知识和能力为用户提供帮助。

同一 AWQ checkpoint 的 Python GPU 路径输出也正确介绍 Qwen 和阿里云，说明 AWQ 权重本身
可用。CPU 日志为 `.work/logs/qwen25_cpu_float_chat_nihao_20260911.log`，GPU 日志为
`.work/logs/qwen25_python_gpu_nihao_20260911.log`。相比之下，当前静态 W4A8 图仍存在显著
语义误差，因此后续逐层排查必须同时对照该 CPU 基线和 Python GPU 基线。

在 `--greedy`、`--max-new-tokens 32` 下，两条路径逐字输出相同前缀：“你好，我是Qwen，
由阿里云创建的AI助手。我是一个语言模型，可以回答问题、提供信息、进行对话等。我的目标”。
这表明恢复路径已经正确连接 tokenizer、AWQ 解包、Transformer 和共享 lm_head；静态 W4A8
与它的第一次逐层分歧才是后续修复对象。

CPU reference package、CPU 对话日志和 GPU 对话日志的 SHA-256 分别为
`e603afe433dce12719bc055100e2ea2fabc0e411d436fdb5cb26035f07a665fd`、
`0811631dff1e38161920047f0bce8e027c25740d0eeb8d29553c47c7e5bc9b52` 和
`19d573cc54fb37f8b753758484323d765089b6b664e6ff764b18f5b2ade36685`。
greedy CPU/GPU 日志 SHA-256 分别为
`f70d1c54537c83431ac1db41102420cf36157849c2f941c6b8887609682a429a` 和
`68b131d89a0d5a565e461cd67682228c9d3b7a3ab4e1da0889e02585a5d35570`。

恢复包使用独立 marker=1，运行时通过 `--require-awq-float-reference` 拒绝静态定点包或
非 CPU 后端；静态 W4A8 `qwen25-cpu-chat` 继续要求 composition-bound marker=3。两者不会
因路径名称相近而静默互换。

同一会话继续执行三轮中文、每轮最多 256 token、总上限 768 token。CPU 和 GPU 都能正确
完成自我介绍，并生成连贯的人工智能发展概述；两者在第三轮“总结前两轮并说明怎样帮助 NPU
项目”上都错误地声称无法回顾前两轮。两种独立浮点算子实现出现相同能力缺口，说明该项不能
归因于静态激活量化，更可能是 0.5B 模型的上下文遵循能力。后续量化门禁应要求量化结果不比
这个 AWQ 基线明显恶化，同时使用更简单、模型基线本身可以通过的上下文承接问题测量 KV
误差。CPU/GPU 三轮日志 SHA-256 分别为
`2858e9ee7d993cf19aa4f82f400253c0504d6901c6a267e2c5a9eb3e151b3aa4` 和
`ea49741ef2492797e0873958eeaf97abc7770aa5dbf84f03898f02a9fc52b0bf`。

## 2026-09-11：SwiGLU 精度路径 A/B

逐边界对比首先在 layer 2 发现明显塌缩：gate、up 相对 AWQ 浮点参考的 cosine 分别约为
0.9782、0.9628，经过静态 INT8 SiLU/SwiGLU 后降至约 0.2957，down-projection 保持约
0.2933。CPU 量化模拟中临时保留 gate/up 浮点值，仅在 down-projection 输入处执行既有静态
INT8 量化后，输入“你好，请简短介绍你自己。”的首 token 从错误候选恢复为
`108386（你好）`，top-1 logit 24.622591，第二名 20.035780，间隔 4.586811。说明
SiLU 与乘法前的过早 INT8 截断是首要敏感边界之一。

随后使用现有 Complex INT16 QACT/QMUL 做纯 NPU 候选：Matrix gate/up INT16 输出直接进入
INT16 SiLU 和 INT16 乘法，只在 W4A8 down-projection 前重量化一次 INT8。单 token 人工输入
的 24 层平均 cosine 从 0.972710 提升到 0.972920，末层从 0.691356 提升到 0.695385；周期从
37,894,841 降至 37,861,553。然而完整 30-position“你好”ChatML A/B 中，原 INT8 基线输出
正确首 token `108386（你好）`，INT16 候选却输出 `102104（回答）`，下一 token 为
`31991（此）`。候选总周期 1,437,143,178，基线为 1,438,206,726，只快约 0.074%，不足以
抵消 token 错误，因此代码已回退。

该实验否定“仅把静态 QACT/QMUL 位宽扩大到 INT16 即可修复”的方案，但支持继续验证真正的
浮点 SiLU/SwiGLU，或采用按 token/通道平滑、校准/训练得到的量化参数。下一候选必须先通过
完整 ChatML 首 token，再扩展到整段文本；不得再用单层 cosine 上升替代 token 门禁。基线、
INT16 候选和 CPU 浮点 SwiGLU 日志 SHA-256 分别为
`ebc3f94bd8109972afb5572d8cb2dd5aed9cd11be7b25b3d4a15a50126b19823`、
`6cbacfe7fbfa1a00bf26743ad95984bf193a9d6223ec5d55f5a52c0435e58e13` 和
`06d599678475b6b5d1da63d6f5a64ba88958f7b08b0d9e7a14cfc5f4f0b8228f`。

## 2026-09-11：重量化 Profile 校准方法调研与落地设计

### 当前实现缺口

当前 Qwen2.5 校准器只用一段“你好”ChatML prompt，所有 prompt position 共用一个静态
profile。每个张量取全局绝对最大值，再乘 1.05 headroom，并以对称 INT8、zero point 0
生成 scale。默认校准文件明确记录为 `calibration_samples=1`、
`quantization=symmetric_per_tensor`、`range=absolute_maximum`。这会同时产生两类误差：

- 少量异常通道决定整个张量的量化步长，普通通道只使用很少的有效量化级；
- prefill、短 decode 和长上下文 decode 的分布被压进同一个静态范围，扩大校准语料后，
  绝对最大值反而可能继续变大并降低常见 token 的分辨率。

现有 MQR3 记录虽然为 16 个输出 lane 分别保存 multiplier/shift，但这些 lane 参数用于补偿
AWQ 的每 K-group、每输出通道权重 scale：

$$
m_{g,j}\approx\frac{s_x s_{w,g,j}}{s_y}.
$$

当前每个 Linear 的 $s_y$ 仍是单一标量。因此 `per_output_channel=true` 不能解释为已经完成
“逐输出通道激活校准”。如果令 $s_{y,j}$ 独立变化，下一层 GEMM 会在 K 维对这些通道求和，
不能在求和后再消除各通道 scale；必须把等价逆变换折叠进下一层权重，或在消费者之前执行
逐通道缩放。

本地 A/B 与这个判断一致。AWQ 浮点 CPU 三轮门禁依次输出“已记住。”、`314159` 和
`Qwen+314159`。早期静态 W4A8 候选在相同事实门禁失败；当前量化包已经能依次输出
“已记住”、`314159` 和“Qwen+算+题+上的+数+是：314159”，通过最低事实保持和停止符
检查，但第三轮有明显不自然分词，尚不能替代开放式长对话验收。临时按 token/row 动态选择
INT8 activation scale 能恢复简单问候语义；把 Linear activation 扩大到 INT16 且 Complex
使用浮点后，也能恢复第二轮事实回忆。这说明 Linear 静态 scale 和非线性定点近似是两个
独立误差源，不能只调整全局 headroom。

### 文献与开源实现结论

本轮检索截至 2026-09-11，纳入直接讨论 LLM 权重/激活量化粒度、异常值迁移、profile
搜索和硬件融合的论文与作者官方实现。

| 方法 | 与本项目直接相关的做法 | 采用判断 |
| --- | --- | --- |
| ZeroQuant | activation 在运行时按 token 求 min/max；权重按组量化；把量化融合进前一算子，把 INT32 输出缩放融合进 GEMM，避免额外内存往返 | 作为 M=1 decode 的首选基线 |
| SmoothQuant | 用逐输入通道等价变换 $\hat X=X\operatorname{diag}(s)^{-1}$、$\hat W=\operatorname{diag}(s)W$ 把 activation 异常值迁移到权重；$s_j=\max|X_j|^\alpha/\max|W_j|^{1-\alpha}$ | 用于 Q/K/V、gate/up 等共享输入 Linear；离线搜索 $\alpha$ |
| AWQ | 使用 activation 统计识别重要权重通道，并以等价缩放保护它们；官方实现按模块输出重构 MSE 搜索 scale，而不是只最小化单个张量的量化误差 | 保留原生 affine INT4 group-128 权重，并用 block 输出误差选择额外变换 |
| Outlier Suppression+ | 同时使用逐通道 shift 处理不对称分布、scale 收缩异常通道，并把变换迁移到相邻模块 | 对 RMSNorm 后仍明显偏斜的层作为 SmoothQuant 增强候选 |
| OmniQuant | 通过 block-wise reconstruction 学习权重 clipping 和等价变换，官方量化器支持 per-token/per-group 动态 activation | 当纯 PTQ 搜索不能通过长对话门禁时使用，避免直接进入全模型 QAT |
| QServe/QoQ | 采用 W4A8KV4，并以 progressive group quantization 兼顾 INT4 权重精度与 INT8 计算吞吐 | 支持继续以 W4A8 为主路径；不支持朴素 W4A4 |

SmoothQuant 论文还明确指出，GEMM 高吞吐路径可在外维使用 token scale 和 output-channel
weight scale，而不能在 K 内维任意插入 activation channel scale。作者实现用 512 条 Pile
validation 句子统计 channel maxima；近期 Llama 系列示例会按模型搜索不同 $\alpha$，说明
不能把论文中的单一经验值机械写死。ZeroQuant 的消融显示，在其 W4/8A8 设置中，加入
token-wise activation quantization 带来显著准确率恢复，并要求与前后算子融合以消除搬运
开销。这两条正好对应本项目“静态单 profile 失真”和“不能牺牲总线吞吐”的约束。

主要原始资料：

1. [SmoothQuant 论文（ICML 2023）](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf)
2. [SmoothQuant 作者官方实现](https://github.com/mit-han-lab/smoothquant)
3. [ZeroQuant 论文（NeurIPS 2022）](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf)
4. [AWQ 论文](https://arxiv.org/abs/2306.00978)
5. [AWQ 作者官方 scale 搜索实现](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py)
6. [Outlier Suppression+ 论文](https://arxiv.org/abs/2304.09145)
7. [OmniQuant 论文（ICLR 2024）](https://arxiv.org/abs/2308.13137)
8. [OmniQuant 作者官方实现](https://github.com/OpenGVLab/OmniQuant)
9. [QServe/QoQ 论文](https://arxiv.org/abs/2405.04532)

### 推荐的 Profile 生成流程

第一版 profile 优化按以下顺序实施，每一步都必须与 AWQ 浮点 CPU oracle 比较，不能只看
量化张量自身的 RMSE。

1. **建立代表性校准集。** 至少包含短问候、事实记忆、长回答、代码/数字、三轮中文会话，
   分开记录 prefill、首个 decode、稳定 decode 和长位置 decode。校准 artifact 固化每条
   prompt token、模型/tokenizer hash 和位置范围。
2. **记录逐通道统计。** 对每个 Linear 输入和输出记录 channel min/max、绝对最大值、
   percentile、饱和率；对 QK、PV、SwiGLU product、residual 和 KV 另设角色统计，避免用
   Linear output 范围替代实际消费者输入范围。
3. **搜索等价通道变换。** Q/K/V 共用一套 input smoothing，gate/up 共用一套；对
   $\alpha$ 和可选 channel shift 做离线网格搜索。目标函数以整个 Attention/MLP block 的
   输出 MSE、cosine、下游 logits KL 和 top-k margin 组合，不以局部 activation MSE 单独
   决策。变换能折叠进 RMSNorm gamma/下一层权重时，运行时不增加指令。
4. **选择 activation 量化粒度。** 静态 per-tensor 通过门禁的层继续使用现有低开销模式；
   敏感层在 NPU 内使用 per-token 动态 INT8。动态 scale 归约应与 RMSNorm、SiLU/product
   或 residual 输出流水融合，scale 由硬件根据当前数据生成，CPU 仍只提交编译期静态指令。
5. **生成 GEMM 重量化参数。** 对每个 K group、输出 lane 计算
   $s_xs_{w,g,j}/s_y$ 的 Q31 multiplier/shift，并继续在 INT32 域累计所有 group，只在最后
   group 饱和到目标类型。`s_y` 先按 tensor 或可硬件高效处理的 output-channel group 搜索；
   真正逐通道 $s_{y,j}$ 只有在下一消费者的逆 scale 已经折叠后才能启用。
6. **敏感边界升级。** 若平滑加动态 A8 仍失败，按层选择 W4A16；RMSNorm、Softmax、RoPE、
   SiLU/SwiGLU 和 residual 的 FP32/INT16 选择单独搜索。LM head 保持较高 activation 精度，
   以免小 logit margin 被重量化翻转。
7. **用端到端门禁选 profile。** 依次检查 block reconstruction、完整首 token、三轮事实门禁、
   多类采样对话、CModel 数值一致性和 DDR SoC 周期。任何候选只改善局部 cosine 而改变高
   margin token，立即判负。

### 对编译器和硬件的具体约束

- calibration schema 需要把 `input_activation_scale`、AWQ `weight_scale/zero_point`、
  `accumulator_scale`、`output_activation_scale/zero_point` 分开命名，禁止继续用一个含糊的
  `scale` 字段跨边界传播。
- 每个 profile 绑定 layer、operator role、prefill/decode phase、position bucket、dtype、
  channel/group axis、校准算法和数据集 hash；导出器遇到缺 profile 必须 fail-closed。
- Matrix 动态 per-token 模式至少需要一个当前 row scale 状态，并在 8-PE 输出重量化流水中
  与每 lane 的 AWQ scale 合成。实现前分别比较“完整 Q31 row scale”与“共享幂次移位”的
  精度/面积，不能预先假定幂次近似足够。
- profile 参数预取和双缓冲应与权重 DMA 重叠；不得为改进精度给每个 8-lane 输出额外发一条
  标量 Complex 指令。
- 输出采用逐通道 scale 时，package 必须显式记录消费者侧 fold 关系；链接器校验生产者与
  消费者的 scale 向量和轴，否则拒绝生成模型。

当前建议不是简单把“每层每通道输出”全部打开，而是采用 **AWQ group-128 + SmoothQuant/OS+
等价通道变换 + 敏感层 NPU per-token A8 + MQR3 每输出 lane 权重补偿 + 少量 W4A16/FP32
边界**。这与现有硬件最接近，也最可能同时满足长对话精度与 2.1 token/s 的 SoC 目标。

本轮已经先补齐观测基础：校准器 1.4.0 对每个量化 Linear 输入/输出记录逐通道 min/max、
absolute max 和对称 INT8 scale candidate，并明确写入 `runtime_selected=false`。这批数据只
供后续 smoothing/profile 搜索，不改变当前运行时 scale。对应 12 项校准器测试通过。用真实
Qwen2.5 AWQ checkpoint 重新校准后得到 336 个 Linear 边界的逐通道数据，artifact 为
`.work/qwen2_5_0_5b_int4/qwen25_w4a8_channel_stats_candidate.json`，校准 SHA-256 为
`e8e94a839e8c415fa590c6f8b67ee84e61a9c2639d9614ed3e80e8613a44168f`。最严重边界如下：

| 边界 | max/median channel amax | p99/median | 结论 |
| --- | ---: | ---: | --- |
| layer 21 down-proj output | 867.32 | 21.28 | per-tensor INT8 下中位通道峰值仅约 0.14 quant step |
| layer 3 down-proj output | 649.77 | 18.57 | 输出在残差相加前已严重丢失普通通道 |
| layer 2 down-proj output | 371.48 | 10.34 | 与已观测的 layer 2 SwiGLU/Down 精度塌缩一致 |
| layer 21 down-proj input | 344.82 | 7.07 | 应在 SwiGLU 输出与 down-proj 权重之间做等价平滑 |
| layer 2 down-proj input | 277.64 | 7.74 | 单一全张量 absmax 不适合作为运行时 profile |
| layer 3 gate/up input | 93.53 | 2.44 | gate/up 可共用一套 RMSNorm 后平滑向量 |

`down_proj.output` 还要与 residual 相加，不能只改该输出的通道 scale；要么同时缩放 residual
分支并把逆变换迁移到后续 RMSNorm/Linear，要么把这些边界保留为 INT16/FP32。该统计也说明
下一轮优先级应是 layer 2、3、21 的 MLP block reconstruction，而不是继续全模型扫描统一
headroom。

### 2026-09-11：多轮校准的 per-channel SmoothQuant 正向结果

编译器新增 Qwen2.5 per-channel SmoothQuant profile 生成与 AWQ W4 重重量化。校准 transcript
包含 271 个 ChatML prompt token、3 个用户轮次，覆盖中文叙述、数字记忆、代码和算术；相比
旧的单句“你好”校准，它能观测历史承接阶段实际激活的通道。每个 RMSNorm 后的 Q/K/V 共用
一套输入通道 factor，gate/up 共用另一套：

$$
s_j=\frac{\max|X_j|^\alpha}{\max|W_j|^{1-\alpha}},\qquad
X'_j=X_j/s_j,\quad W'_j=s_jW_j,
$$

其中 $\alpha=0.5$，factor 以几何均值归一并限制在 $[1/8,8]$。$X'$ 通过修改 RMSNorm gamma
得到，$W'$ 在每个 AWQ group-128 内重新搜索 affine UINT4 code、zero point 和 scale；导出器
在原 zero point/scale 邻域和 min/max 候选间按重构 MSE 逐输出列选择，因此 factor 全为 1 时
逐码保持原 AWQ 权重。

实测注意力输入的 channel amax 最大值/中位数全层均值由 12.67 降至 4.74，MLP 输入由
12.92 降至 4.45。运行时仍仅为每个 token/row 求一个动态 A8 scale，不在 K 维携带逐通道
scale。默认量化包 SHA-256 为
`e92664a24602d4672a4825721525d4e3f781035d58b939fa1e2662b4cb999f7c`，三轮事实门禁依次输出
“已记住”、`314159`、`Qwen+314159=Qwen214159`，名称、数字和停止符检查全部通过；输入
“你好”可自然输出“你好！有什么问题需要我帮忙？请告诉我你想了解什么信息。”。

两种看似更高精度的候选被实测否决。把平滑后 RMSNorm 直接改用更小的静态 A8 scale 会在
校准外生成 token 上饱和，第二轮退化为 `123456`；保留 Norm INT16 到动态量化入口但沿用旧
范围会因 factor 小于 1 的通道被放大而截断，第二轮变成 `20211211`。同时更新范围并保留
INT16 后能保存 `314159`，但把名称扰动为 `QWERTY`。因此当前批准组合保留原有保守边界
scale，只采用离线 per-channel 平滑、AWQ 重重量化、Linear per-token A8、FP32 SwiGLU 和
INT16 logits。开放式知识回答仍比 AWQ 浮点参考有更明显事实漂移，尚未完成长对话精度验收。

随后以同一三轮门禁比较统一 `alpha=0.4/0.5/0.6`。0.4 的第三轮退化为“Q系统”，0.6 的
第二轮只输出 `7`；只有 0.5 保留数字和名称。按通道离群比选择性关闭 layer 0
attention/MLP 与 layer 8 attention 平滑也失败，第三轮丢失数字。激活能量加权的 W4
重重量化虽然降低局部加权 MSE，但第三轮同样退化为“Q系统”。这些结果确认 profile 不能按
单层 amax 或 MSE 贪心选择，必须用端到端 token 门禁约束。

RoPE 后按 token、按 head 动态生成 Q/K INT16 scale 的候选也被否决：第二轮输出
`1234567891`。该实验只改变 Q/K，却沿用固定 attention-score、Softmax 与 PV profile，破坏了
整条 attention 链的联合标定。后续若启用动态 Q/K，必须联合生成 Q/K、score、Softmax、PV
参数，并把 K scale 与对应 KV 数据一起打包；不能把单个动态边界作为独立精度补丁。

三轮浮点与量化门禁报告分别为
`.work/logs/qwen25_cpu_float_multiturn_precision.json` 和
`.work/logs/qwen25_cpu_quant_multiturn_precision.json`；package SHA-256 分别为
`e603afe433dce12719bc055100e2ea2fabc0e411d436fdb5cb26035f07a665fd` 和
`e92664a24602d4672a4825721525d4e3f781035d58b939fa1e2662b4cb999f7c`。

## 10. 纯定点 LLM 的可行性与误差稳定性分析（2026-09-11）

### 10.1 问题范围与证据边界

本节回答两个不同的问题：一是有限位宽整数是否能完成 LLM 的全部数值运算，二是本项目当前
的 W4A8 PTQ 是否足以保持三轮长对话语义。前者已有论文原型和开源系统支持；后者仍需针对
Qwen2.5-0.5B 的逐层、逐 token 实测，不能由其他模型的平均困惑度直接推出。

检索截至 2026-09-11，使用 `integer-only LLM`、`W4A8`、`dynamic per-token activation`、
`adaptive smoothing`、`block reconstruction`、`KV quantization` 等组合检索 arXiv、
OpenReview、ACL Anthology 和作者官方仓库。纳入能够说明权重/激活量化粒度、非线性整数化、
误差补偿或端到端推理的原始论文和官方实现；仅讨论 weight-only W4、没有激活量化结果的工作
只作为基线。I-LLM 的公开稿给出了算法和实验，但当前可检索的仓库是非官方复刻，因此其结果
可证明技术路线存在，不作为本项目可直接复用代码的依据。

### 10.2 单个算子的误差不会自动消失

对对称均匀量化器

$$
Q_\Delta(x)=\Delta\,\operatorname{clip}\!\left(\operatorname{round}(x/\Delta)\right),
$$

没有发生饱和时，每个元素的舍入误差满足 $|Q_\Delta(x)-x|\leq\Delta/2$；一旦校准范围过小，
饱和误差不再受 $\Delta/2$ 限制。设 Linear 的量化输入为 $x+e_x$，量化权重为 $W+E_W$，则

$$
\hat y-y=W e_x+E_Wx+E_We_x+e_{acc}+e_{req},
$$

从而

$$
\|\hat y-y\|\leq
\|W\|\|e_x\|+\|E_W\|\|x\|+\|E_W\|\|e_x\|
+\|e_{acc}\|+\|e_{req}\|.
$$

这个式子说明误差大小同时取决于 activation scale、权重量化误差、矩阵谱范数、累加位宽和
输出重量化，不能通过单独降低某个 activation 张量的 MSE 保证最终 token 正确。AWQ 权重是
针对 weight-only 路径优化的；在其后额外加入 A8 时，必须重新优化 $XW$ 或整个 block 的输出
误差。

### 10.3 残差网络没有无条件的“误差收敛”保证

Pre-Norm Transformer block 可写为

$$
x_{l+1}=x_l+F_l(\operatorname{RMSNorm}(x_l)).
$$

令定点实现的局部算子误差上界为 $\varepsilon_l$，则一个保守递推界为

$$
\|e_{l+1}\|\leq
\left(1+L_{F_l}L_{N_l}\right)\|e_l\|+\varepsilon_l.
$$

其中 RMSNorm 的 Jacobian 范数可由
$L_{N_l}\leq\|\gamma_l\|_\infty/
\sqrt{\operatorname{mean}(x_l^2)+\epsilon}$ 控制。RMSNorm 会约束进入 Attention/MLP 分支的
尺度，因而常能抑制幅值爆炸；残差中的恒等路径仍使上述最坏情况系数至少为 1，不能据此证明
误差逐层收敛到 0。只有实际 block 的局部 Jacobian、量化误差相关性和饱和行为共同满足稳定
条件时，误差才可能保持有界。

若把量化误差理想化为零均值且层间不相关，方差可能近似相加，典型误差范数按
$O(\sqrt L)$ 增长；实际 PTQ 的裁剪、固定 scale 和近似非线性会产生有偏且相关的误差，可能
按 $O(L)$ 累积，保守 Lipschitz 界甚至允许指数放大。Block reconstruction、Hessian 补偿和
量化感知训练的作用，正是让各算子误差在真实输入分布下相互补偿，而不是依赖舍入误差自然
抵消。

Attention 也需要分开看。缩放点积的扰动为

$$
\delta s=\frac{e_q^Tk+q^Te_k+e_q^Te_k}{\sqrt d}.
$$

Softmax Jacobian 为 $\operatorname{diag}(p)-pp^T$，二范数最大不超过 $1/2$，所以 Softmax
本身对 logit 小扰动不是任意放大器；但 Q/K 范数、长序列上的近似 exp/sum、KV 中持续保存的
有偏误差仍会改变注意力分布。更关键的是 token 选择是离散操作：当 top-1/top-2 margin 很小
时，任意微小数值差都可能选择另一个 token，之后自回归输入已经改变，后续 token 不再具有
逐项收敛到浮点轨迹的数学保证。因此长对话验收应同时检查困惑度/任务质量、文本语义和异常
复读，不能要求采样文本永久逐 token 相等。

### 10.4 公开结果证明“可以做”，也说明朴素 W4A8 不够

| 工作 | 已完成的证据 | 对本项目的约束 |
| --- | --- | --- |
| SmoothQuant（ICML 2023） | 通过等价逐通道变换把 activation outlier 迁移到权重，实现多类 LLM 的 W8A8 | 离线逐通道平滑可用，但运行时仍应按 token 处理范围差异 |
| ZeroQuant（NeurIPS 2022） | activation 逐 token 动态量化、weight 分组量化；W4/8A8 中 Attention 权重保留 INT8，FFN 权重使用 INT4，并用逐层蒸馏恢复精度 | 不能默认所有 Attention Linear 都适合 W4；动态量化需与前后算子融合 |
| QQQ | W4A8 采用异常通道选择性平滑，并以 $\|Q(X/s)Q(sW)-XW\|^2$ 和 Hessian 补偿优化权重 | 当前只按 amax 公式统一平滑，缺少 product/block 目标和二阶补偿 |
| QServe/QoQ | 公开 W4A8KV4 量化与端到端服务实现，并把分组 scale、权重重排和 GEMM 融合共同设计 | W4A8 可工程部署；scale/zero point 处理必须进入 GEMM 主数据流 |
| I-LLM | 提出 FSBR、动态整数 MatMul 以及整数 Softmax、Exp、Norm，在公开稿中报告低位全整数结果 | 纯整数非线性可行，但需要整块重构和动态整数 scale，不能只替换数据类型 |
| LLM-QAT（ACL Findings 2024） | 用无原始训练数据蒸馏改善低位权重、激活和 KV 量化 | PTQ 若仍失败，少量 block/QAT 校正是有证据的后备方案 |

因此，有限位宽定点当然可以实现 LLM 推理：只要位宽足够，定点对有限范围连续运算可达到任意
所需精度；公开工作进一步证明 8-bit activation 甚至更低位也能工作。但 **当前全 Attention
W4 + 所有 Linear A8 + 静态中间 profile** 没有获得上述论文方法的完整补偿，三轮语义失败并
不构成“定点不可行”的证据，而是说明当前量化算法不完整。

### 10.5 为什么不采用真正的逐输入通道动态 A8

若每个输入通道都有运行时 scale，点积为

$$
y_j=\sum_i s_{x,i}s_{w,i,j}q_{x,i}q_{w,i,j}.
$$

$s_{x,i}$ 位于 K 维，不能从求和中提出。硬件要么对每个乘积缩放，要么为每个 scale 域保存
部分和后再合并；前者会破坏 PE 吞吐，后者在逐通道时需要 896 或 4864 个 scale 域。适合本
设计的粒度是 **离线逐通道等价平滑 + 运行时逐 token、逐 K-group 动态 A8**：

$$
y_j=\sum_g s_{x,g}s_{w,g,j}
\left(\sum_{i\in g}q_{x,i}q_{w,i,j}\right).
$$

这里 $g$ 与 AWQ group-128 对齐。hidden=896 时每 token 只有 7 个 activation scale，
intermediate=4864 时为 38 个；每组 INT32 部分和可用该组 Q31/dyadic multiplier 缩放后加入
高精度总和。scale 归约与 A panel 载入内部双缓冲融合，DDR 只读一次，不要求 CPU 动态生成
参数。这个方案比逐通道动态量化更符合现有 8-PE 阵列、L1BUF 和 Matrix 重量化流水。

### 10.6 当前实现审计与下一轮可证伪实验

当前 `llm-balanced-v2` 存在一个合同与执行不一致的高风险点：合同声明 RMSNorm 结果保持
INT16 到 GEMM 入口再做动态 A8，但 CPU 路径仍先按静态 scale 执行 INT16→INT8，再由 Linear
重新计算逐 token scale。第二次动态量化无法恢复第一次静态量化丢失的信息。此前单独“保留
INT16 + 单一逐 token scale”的候选会改变事实 token，说明仅删除这次重量化仍不足；下一轮
必须把它与 group-128 动态 scale 作为一个完整候选测试，不能再次只改一个边界。

按以下顺序执行，每一步均先在 CPU 量化路径验证，不提前进入 CModel/SoC：

1. 固化当前 `e92664…` 包的同提示 3×64-token 与最终 3×341-token 基线，记录每轮文本、停止
   原因、重复率、事实保持和包 SHA-256。
2. 增加不改变运算的 float/quant 逐层 residual、Attention 和 MLP checkpoint 对比，定位首个
   cosine/RMSE 明显转折层；不能只看最终 token。
3. 实现 `group-dynamic-a8` CPU 候选：RMSNorm/FP32 SwiGLU/final Norm 保留高精度到 Linear
   入口，activation 按 token、按 AWQ group-128 求动态 scale；PV context 先保留 INT16，再在
   O-proj 入口量化。所有组内点积仍是 INT4×INT8、INT32 累加。
4. 候选必须依次通过“你好”greedy 首 token、三轮事实门禁、同提示 3×64-token 语义对照；
   只有均不弱于 AWQ 浮点基线，才运行 3×341-token 正式门禁并固化为 profile v3。
5. 若 group 动态 A8 仍失败，保持全部 Linear 为原生 W4 权重，转向 QQQ 风格的选择性平滑、
   activation clipping 和 product/block reconstruction；若 PTQ 仍不够，再采用轻量逐 block
   蒸馏或 QAT。不得用原生 W4 解码后派生的 W8 冒充更高精度权重。

该顺序把“定点是否可行”转化为可测量的工程问题：每个候选都报告饱和率、组 scale 分布、
逐层误差、最终 logit margin 和长对话语义。任何方案只改善局部 MSE、却增加异常复读或丢失
跨轮事实，都立即判负并回退。

### 10.7  2026-09-11 W4A8 隔离实验结果

`llm-group-dynamic-v3` 已在 CPU 参考路径实现逐 token、逐 AWQ group-128 的动态 A8。RMSNorm
与 PV context 保持 INT16 到下一个 Linear 输入端，Linear 内部仍为原生 W4×A8、INT32 分组
累加。该候选不改变默认 `llm-balanced-v2`。

同一“你好”输入与 AWQ 浮点算子路径比较时，v2/v3 的 layer 3 output cosine 分别为
0.9024/0.9473，relative L2 分别为 0.468/0.328；layer 4 为 0.8994/0.9513 和
0.442/0.309；最终 logits cosine 为 0.8848/0.8866，relative L2 为 0.576/0.540。v3 改善了
早期层误差，但不足以修复三轮开放对话。

有平滑 v3 和无平滑 v3 均通过三轮简短事实门禁。开放 3×64-token 测试中，有平滑 v3 只在
第一轮保留 `NPU314159` 与 `KV271828`，后两轮丢失代号并偏离 DDR/权重复用问题；无平滑 v3
后两轮同样丢失代号，第三轮出现无关 `OPTIONS` 文本。两者三轮都达到长度上限而没有生成停止
token，因此均不得作为发布 profile。

为隔离 SmoothQuant 后第二次 W4 重编码的误差，曾临时把 Attention 的平滑后逻辑权重编码为
W8，FFN 保持 W4。该 W8 由原生 W4 解码所得，不能恢复 W4 之前的信息；事实门禁中第二轮把
`314159` 输出为 `214159`，第三轮完全丢失事实，故实验代码和 profile 已撤销。后续固定使用
原生 AWQ W4 权重与 A8 activation，优化重点转为代表性校准集、activation clipping、W4A8
block reconstruction 和必要的逐层蒸馏。

详细设计、数据与专家评审问题见
[`Qwen2.5-W4A8定点推理设计与问题审查报告.md`](Qwen2.5-W4A8定点推理设计与问题审查报告.md)。

### 10.8  多样本校准基础设施与绝对最大值反例

校准器新增 `transformer_npu.qwen25_calibration_corpus.v1`，允许一个文件保存多条相互独立的
ChatML 对话；旧的单 transcript JSON 保持兼容。模型只加载一次，每条样本分别执行前向，
Linear 边界按通道合并范围，Attention 在每条样本上独立重建 QK/Softmax/PV 后再合并静态
范围。首轮先导语料包含 8 个样本、20 条消息和 10 个用户轮次，长度覆盖 30～163 token；
531 个张量与 24 层 Attention 均记录 8 次样本覆盖。

直接对 8 个样本取绝对最大值的 `llm-group-dynamic-v3` 候选没有通过三轮事实门禁：前两轮
准确输出“已记住”和 `314159`，第三轮保留 `Qwen` 但丢失数字，三轮停止行为正常。新校准
使 layer 0 Q-proj input、layer 23 down-proj output 和 LM head output 的 scale 分别从
0.008579、0.463306、0.227496 增至 0.011561、0.510981、0.247612。该结果表明单纯增加
样本并用全局最大值会被离群值支配。候选不进入默认 profile；后续统计器需增加直方图或
可合并分位数摘要，并以真实 $XW$、block output、logits KL 和语义门禁联合选择 clipping
ratio。

### 10.9  分组缩放单次舍入 CPU Golden

`llm-group-single-round-v4` 保持 v3 的所有权重、激活和非线性设置，只改变 K-group 结果合并
方式。每组仍使用相同 Q31 multiplier/shift，但先对齐到公共指数，在 128 bit CPU 中间域中
与 bias code 一起累加，最后执行一次 nearest-even 舍入。128 bit 是诊断实现的安全上限，
不是预定的 RTL 位宽。

相同 8 样本 absolute-max profile 下，多次舍入 v3 的事实门禁第三轮丢失 `314159`；单次舍入
v4 第三轮输出“Qwen’s favorite number is 314159.”，全部四项检查通过。包 SHA-256 为
`9a85f833ed4f71c8a185e45805b89d6273cdc515a9bb4158c5c28b977888f41d`，门禁记录为
`.work/logs/qwen25_cpu_group_single_round_v4_multiturn_precision.json`。该结果建立了因果证据，
但尚未完成开放三轮及固定 token 序列 logits 验收，所以暂不替换默认 profile。

### 10.10  Python 同模型基线与 W4A8 块边界隔离实验

原三轮事实门禁的第三问“把刚才的数字加上 Qwen 这个名称”存在歧义。Python AWQ 基线也会
把“加上”理解为文字说明而不输出数字，不能据此判定量化失败。门禁改为明确格式
“Qwen 数字”后，Python 基线依次输出“已记住。”、`314159`、`Qwen 314159`。后续只有
Python 基线通过而 CPU 量化失败的样例才归入量化误差；两侧共同失败的样例登记为模型能力或
提示词边界。

`llm-group-single-round-fp32-attention-v5` 仅将 RoPE、QK、Softmax 和 PV 恢复为 FP32，
开放三轮仍在后两轮退化。`llm-w4a8-fp32-block-v6` 进一步让 RMSNorm、Attention、SwiGLU、
残差和层间状态保持 FP32，只在每个 Linear 入口执行逐 token、逐 group-128 的 A8；所有
Linear 权重仍为原生 AWQ W4，组内仍执行 INT4×INT8、INT32 累加。

v6 包 SHA-256 为
`4e7f6568e4c03cc10b11990b32e6b65677cd96cfd438ce2ba55b7974cb5691cb`。修订后的事实门禁三轮
与 Python 基线逐字一致，全部正常停止，远端 12 线程耗时 17.41 s。开放 3×128-token 对照中，
Python 与 v6 都保留“星河”“山海”，第二轮都漏写 DDR，第三轮都包含“星河”“山海”、DDR
和 KV Cache；因此第二轮漏项不归因于量化。v6 第一轮出现短句重复，第二轮概念偏移明显重于
Python，仍不能通过开放语义验收。

该结果把主要剩余误差收窄到 Linear 的 group 合并和输出重量化。CPU 同步量化路径仍把各组
缩放后合并到一个静态 INT16 output scale；实际 NPU/CModel 分组路径已经可以用
`FP32_MAC` 把 INT32 partial sum、逐行 activation scale 和逐输出通道 weight scale 累加到
FP32。下一候选应让 CPU 参考复用相同公式，取消 Linear 输出的统一 INT16 截断，再进行同组
Python/CPU 三轮比较。这是现有硬件指令可表达的 W4A8 路径，不是额外的浮点 Linear。

### 10.11  FP32 group 累加与原生 W4 无平滑 A/B

`llm-w4a8-fp32-group-accum-v7` 让 CPU 参考与现有 NPU 分组路径使用相同公式：Matrix 组内
执行 W4×A8 并产生 INT32 partial，随后按组计算
$p_g\,s_{x,g}\,s_{w,g,j}$ 并在 FP32 中累加。该 profile 不再把 Linear 输出截到统一 INT16
scale，也不对 LM head logits 做静态 INT16 编码。Norm、Attention、SwiGLU 和 residual 延续
v6 的 FP32 block 边界。

平滑 v7 包 SHA-256 为
`01b39b989fcdb7da23a153764756f5d35cb501a3b824f86177a397ef589849e6`，修订后的三轮事实门禁
继续与 Python 基线逐字一致。对 10 条独立中文提示分别清空上下文，并在生成前比较 top-8
logits：v6 和 v7 的 Python top-1 命中率均为 8/10、平均 top-8 重合均为 4.7/8；共同 token
相对 top-1 的 logit-gap MAE 从 v6 的 0.7964 降为 v7 的 0.7268，改善 8.74%。探针语料固定在
`compiler/examples/qwen3_int8/qwen25_quant_backend_probe_prompts.txt`。

单次开放 3×128-token 采样中，v7 第一轮正常，第二轮把“山海”改成 QWQ，第三轮退化为 QQQ
枚举；该随机轨迹比 v6 差。因此 v7 只能登记为数值和软硬件合同的正向候选，不能据此通过
开放语义或长对话门禁。后续需用固定 teacher token 比较逐位置 logits，再用多 seed 采样统计
质量，避免把一条采样分叉当作总体结论。

为检验二次 W4 重编码是否是主因，又导出了不应用 channel smooth 的 v7。无平滑包 SHA-256
为 `38055120d3459a329e37a1aada02c53c8ef7ff73b0cc883d3d96934dcc616599`，10 条探针 top-1 降到
7/10，top-8 重合升到 5.3/8，但 logit-gap MAE 恶化到 0.9005；三轮事实第二轮把 `314159`
输出为 `1234567891`，第三轮继续传播错误数字。该候选判负，当前不能直接移除平滑。

### 10.12  固定 token 诊断与保持 W4 码本的 scale-only 反例

Python 与 CPU 对话后端新增相同的 teacher-forcing 诊断入口。环境变量
`QWEN_CHAT_TEACHER_FORCE_IDS` 固定两端每一步写入 KV 的 token，`QWEN_CHAT_LOGITS_TOPK` 在写入
前导出候选 logits；因此后续位置始终使用相同历史，不会把第一次采样分叉误判为量化误差继续
增长。对“你好”的 Python 30-token 轨迹执行固定历史后，v7 在 30 个位置中有 26 个 top-1
与 Python 相同，目标 token 在 CPU top-32 中为 30/30，平均 top-32 重合为 24.2/32。第一次
top-1 翻转发生在第 3 个生成位置：Python 的 token `112169` 在 CPU 中仍排第 3。共同 token
相对各自 top-1 的 logit-gap MAE 均值为 1.2731。结果表明当前主要问题是相近候选的局部排序
误差被自由采样放大，不是 tokenizer、上下文或模型结构整体失效。详细逐位置数据保存在
`.work/logs/qwen25_v7_nihao_teacher30_comparison_20260911.json`。

随后验证了保持全部 W4 code 和 zero point、只按固定码本最小二乘拟合 AWQ group scale 的
候选。对一个 group 内的逐输入通道平滑因子 $f_i$，固定
$c_i=q_i-z$ 时采用

$$
s'_w=s_w\frac{\sum_i c_i^2f_i}{\sum_i c_i^2}.
$$

候选包 SHA-256 为
`ad49c5d4bb0ef6bd1503c9f87f84d5f5b85df1fb0686d80363a47e08717c45b9`。它虽然避免了二次 W4
编码，却无法精确表示 group 内不同的 $f_i$；同时 Norm gamma 已除以逐通道 factor，近似权重
不能恢复等价变换。三轮事实门禁立即退化为“回答问题/回答该”循环，全部四项检查失败且没有
停止，因此该简单 scale-only 折叠判负，实验接口不进入正式导出器。

后续保持原生 W4 码本的可行方向改为**校准激活上的输出重构**：以实际 group-dynamic A8
部分和作为回归特征，直接拟合每个 group/output-channel 的 scale，使完整 $XW$ 或 block 输出
逼近 Python/AWQ teacher，而不是只拟合静态权重元素。正式 SoC 路径优先采用 Matrix Q31
multiplier/shift；所有 group 的定点乘积先对齐到公共指数域并宽累加，最后只执行一次 RNE 和
饱和。`FP32_MAC` 保留为精度基线和少量无法通过整数门禁的敏感边界，不作为每个 AWQ group
的默认缩放通路。

### 10.13  Per-token dynamic A8 与宽定点输出实验

QQQ 的 W4A8 合同把激活量化定义为对称 per-token，权重则允许 per-channel 或 per-group；
论文还把 Atom 的 per-group activation 与 QQQ 及其他主流 per-token 路径明确区分。官方实现
默认使用 token-wise activation fake quant，并为 W4 权重保留 group-size 选项。因此下一版
正式候选改为 **W4 group-128 + A8 per-token dynamic**。这一选择不等于直接把现有
per-group A8 标志改成 per-token：Matrix 的 group 合并和输出重量化也必须同步修改。

对同一 AWQ 权重、同一 prompt 和同一块级 FP32 边界进行了四组隔离实验：

| Profile | A8 粒度 | Group 合并 | Linear 输出 | 三轮事实门禁 |
| --- | --- | --- | --- | --- |
| v8 `token-dynamic-matrix` | per-token | 公共 shift 宽整数、一次 RNE | 静态 INT16 scale | 第三轮丢失 `314159` |
| v9 `token-dynamic-fp32-group` | per-token | FP32 group 累加 | FP32 | 通过，输出 `Qwen 314159` |
| v10 `token-dynamic-wide` | per-token | 独立 group shift 对齐、宽整数、一次 RNE | 静态 INT16 scale | 第三轮丢失 `314159` |
| v11 `token-dynamic-wide-output` | per-token | 独立 group shift 对齐、宽整数、一次 RNE | 动态 2 的幂 INT16 scale | 通过，输出 `Qwen 314159` |

v11 包 SHA-256 为
`726a3b5b3c0f528ea112b8701cf40f3f8d5733792cb3ea6d8e8a28f677833518`，事实门禁记录为
`.work/logs/qwen25_cpu_v11_token_dynamic_wide_output_fact_gate_remote_20260911.json`。输入
“你好”的 30-position teacher-forced 对照中，v11 与 Python AWQ 为 25/30 top-1 一致，
平均 top-32 重合为 23.6/32；v11 与 v7 FP32-group 基线为 29/30 top-1 一致，平均 top-32
重合为 29.3667/32。结果说明 per-token A8 本身可用，v8/v10 的失败主要来自静态 Linear
输出 scale，而不是必须依赖每个 group 的 FP32 缩放。

per-token A8 对硬件最关键的简化是同一 token row 只含一个激活 scale $s^A_t$。令
$P_{g,j}$ 为 group $g$ 对输出通道 $j$ 的 INT32 部分和，编译器将静态
$s^W_{g,j}/s^Y$ 近似成 $M^W_{g,j}2^{-N^W_{g,j}}$，硬件可执行：

$$
T_j=\sum_g P_{g,j}M^W_{g,j}2^{-N^W_{g,j}},
\qquad
q^Y_j=\operatorname{RNE}\!\left(
T_jM^A_t2^{-N^A_t}+\frac{b_j}{s^Y}
\right).
$$

$s^A_t$ 只在所有 weight group 合并后应用一次；down projection 的 38 个 group 不再需要
38 次动态 FP32 scale 和 38 次独立舍入。v11 CPU golden 使用 128-bit 中间值验证数学合同，
并用 row absmax、LZC/shift 等价的 2 的幂输出 scale 完成一次 INT16 归一化。它还不是 RTL、
CModel 或 SoC 已完成功能。按现有 MQR3 multiplier/shift 范围保守估算，宽累加器上界约为
72 bit；最终 RTL 位宽仍须用真实 profile 的逐层极值报告收紧和证明。

因此正式落地方向为：Norm/输入量化流水在线生成一个 per-token A8 scale；Matrix 保留
W4 group-128 的静态 per-output multiplier/shift；各 group 的未舍入定点乘积在宽域对齐并
累加；末端应用一次 token scale、bias、动态输出归一化和 RNE。`FP32_MAC` 继续作为数值上界
与敏感算子的选择性回退，不进入常规 GEMM group 循环。

随后使用官方 sampling 参数对 v11 执行 3×128-token 开放中文对话。第一轮没有遵守“只回答
已记住”，而是输出“星河, 山海”；第二轮解释 DDR，但没有按要求重复两个词；第三轮把“星河”
写成“哨河”，并把 DDR 写成 DRA，说明开放语义门禁没有通过。完整输出保存在
`.work/logs/qwen25_cpu_v11_open_three_turn_remote_20260911.log`。此前同类 Python AWQ 开放
对照可以保留“星河”“山海”并正确出现 DDR 与 KV Cache，因此不能把本次差异全部归因于
0.5B 模型能力。v11 的结论限定为“per-token A8 整数 Matrix 数值合同正向”，不能替代开放
长对话验收；下一步仍需做 block reconstruction、clipping 搜索或敏感层混合精度。

### 10.14  固定 W4 码本的 output-aware ridge reconstruction 首轮判读

依据外部审查建议，实现了
`compiler/tvm_backend/qwen25_w4a8_output_reconstruction.py`。该工具不改动 AWQ 的
INT4 code、affine zero point、group-128 边界或存储 ABI；它从应用同一份 channel-smooth
profile 的 AWQ teacher 中采集 `o_proj`、`down_proj` 的真实输入和输出，将 runtime 的
per-token symmetric A8 partial sum 作为特征，并对每个 group/output-channel 的 W4 scale
作有界 ridge 拟合。拟合范围限制为原 scale 的 `[0.75, 1.25]`，独立保留两条 calibration
样本；未降低该 Linear 保留集误差的 scale 不写入候选 profile。

该实验验证了方案的一个必要条件：拟合依据是量化后的 $P_{g,j}$，不是静态权重元素 MSE；group
累加仍遵循公共指数宽定点、末端一次 RNE 的 Matrix 合同。基线 $\alpha=1.0$ 中有 12 个投影
通过 Linear 保留集筛选，平均相对 L2 从 `0.02488169` 降至 `0.02483280`；候选包 `v12` 的
SHA-256 为 `d479204a781d238edef0308dbd65cadcc58fc37896cb11f3274064d558e7ffcd`，短事实门禁
四项均通过。

但是端到端固定历史否定了把这项局部收益直接部署。以 Python AWQ 的“你好”30-token 轨迹写入
相同 KV 后，v12 是 **24/30** top-1 一致、top-32 平均重合 **23.7/32**；v11 原基线为
**25/30**、**23.6/32**。只替换后层 4 个投影的消融同样为 **24/30**、**23.77/32**。因此
该校准集和“逐 Linear 相对 L2”目标不足以预测 token logits；v12 仅作为否定实验保存，不进入
默认导出路径。

同步测试了 $\alpha=0.98$ 和 $\alpha=0.95$。它们的局部保留集指标分别为
`0.02514087 → 0.02465754`（16 个投影）和 `0.02849886 → 0.02582122`（30 个投影），说明
clipping 与输出重构存在可利用的联合空间。但当前 CPU/Matrix 量化合同尚未传递 layer 的
$\alpha$，实际 runtime 仍以 $\alpha=1$ 生成 A8 scale；这些数值不能直接用于部署。后续
必须先把 $\alpha$ 作为每 Linear 的静态 Matrix 配置传递，并用 held-out **block output +
teacher-forced logits** 的双门禁选择；更大的代表性校准语料、按 block 的 reconstruction 和
仅对确实改善端到端 logits 的 layer-rescue 是下一轮条件。`FP32_MAC` 仍只作为少数无法通过
该门禁的边界回退。

### 10.15  持久会话校准扩展与开放三轮复核

输出重构工具随后支持直接读取
`transformer_npu.qwen25_multiturn_oracle_tokens.v1`：将官方 persistent-session oracle 的
每一轮转换为独立的 ChatML 历史前缀，使用其实际生成 token 解码出的 assistant 文本继续后续
轮次。扩展 profile 使用 8 条基础语料、3 条 oracle 前缀和 1 条中文技术多轮 transcript；最后
两条长上下文作为 held-out 样本。$\alpha=1$、同一 smooth profile 下，16 个 Linear 通过局部
筛选，平均 held-out Linear 相对 L2 从 `0.02455818` 降至 `0.02420543`。

该扩展候选 `v13` 的包 SHA-256 为
`d6d14ca25367b4ad2db5b4a0a51afb56d0d42d29ca2cb5939ef982c5b77bb8a6`。固定“你好”30-token
轨迹为 **25/30** top-1 一致、**23.9333/32** 平均 top-32 重合：top-1 与 v11 相同，候选集
重合高于 v11 的 23.6/32。三轮事实门禁仍通过并正常停止，依次输出“已记住。”、`314159`、
`Qwen 314159`。

然而正式 sampling 参数、每轮最多 341 token、总上限 1023 的中文三轮开放会话仍未通过语义
验收。v13 前两轮能给出相关中文且都自然停止；第三轮虽然结束，却重复“超大规模语言模型”
及“引入一种新的计算方式”的模板，五条建议也不完整。日志为
`.work/logs/qwen25_cpu_v13_extended_open_three_turn_1023_remote_20260912.log`。相同输入下，
保持 W4×A8 Linear、将 Norm/Attention/SwiGLU/residual 全部留在 FP32 的 v6 候选在第二轮
进入“NPU有一种称为……”循环并在 token 上限截断，日志为
`.work/logs/qwen25_cpu_v6_fp32_block_open_three_turn_1023_remote_20260912.log`。因此不能把
全块 FP32 回退当作精度修复方案；v13 也尚不构成 CPU 长对话功能完成。

下一步的量化选择门禁必须覆盖 persistent history 的实际 logits 与 block 输出，而不只是孤立
Linear MSE。优先项是：为每 Linear 传递 clipping $\alpha$、按 block 做 output reconstruction，
再以端到端改善确定极少数 layer-rescue；不可因为局部浮点回退而牺牲吞吐或绕过 Matrix 合同。

### 10.16  v13 的逐层对照：重构范围必须覆盖输入投影

为区分浮点算子边界与 Matrix W4A8 本身的误差，对同一 ChatML “你好”前缀做了终点检查点对照。
float-AWQ reference 一次处理 30 个 prefill token；v13 按 token 流式写入 KV。两者比较的是同一
第 30 个 token 的输出向量，float package SHA-256 为
`e603afe433dce12719bc055100e2ea2fabc0e411d436fdb5cb26035f07a665fd`，完整机器可读结果为
`.work/logs/qwen25_v13_vs_float_last_prefill_layer_diagnostic_nihao_20260912.json`。

该包的全局 quant flag 为 `631`，其中包括 `FP32BlockOps`；所以 v13 的 RMSNorm、残差、
Attention/Softmax 和 SwiGLU 都已经走 float reference。它不能用于证明整数 Complex 边界已经
正确，但可以明确隔离 Matrix 线性路径的误差。第 0 层 `q_proj`、`k_proj` 的 relative-L2 仅为
`0.004`、`0.001`，而 `v_proj` 已为 `0.090`，attention output 为 `0.059`，layer output 为
`0.073`。误差随后累积：第 23 层 layer output 为 `0.404`，final norm 为 `0.360`，最终 logits
为 `0.547`（cosine `0.89978`）。这否定了“主要误差来自静态 Norm/Residual 边界”的假设；当前
首要矛盾是尚未被重构的 W4A8 Linear，特别是 V、Q/K 和 SwiGLU 输入投影。

原 reconstruction 工具默认只拟合 `self_attn.o_proj` 与 `mlp.down_proj`。为避免让错误的输入投影
穿过 RoPE、注意力和 SiLU 后再期待输出投影补偿，工具新增了可选的完整投影集：
`q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`。默认仍保持后两者，以免日常校准无意扩大；
全投影实验显式选择七类投影。相同 12 条会话前缀、160 条训练行、32 条保留行、同一 scale ratio
`[0.75, 1.25]` 下，136/168 个 Linear 通过独立保留集筛选：Q、K、V 分别为 24/24、24/24、24/24，
其平均保留 relative-L2 分别从 `0.83560→0.79475`、`0.59817→0.53895`、
`0.49081→0.40637`。这只是候选生成的必要条件；随后仍须以 teacher-forced logits 和三轮开放
对话门禁决定是否可部署，不能将局部下降宣称为端到端质量通过。

该必要条件在 v14 反例中得到验证。把上述 136 个 scale 导出为同一 `wide-output-v11` 合同的包
（SHA-256 `be2265ae797b605f88d97e88ea0d417c0816a652d3445210774ad1db0dcf407c`）后，三轮事实
门禁全部失败：首轮起即生成“该机、该条是”的循环，三轮都未正常停止。报告为
`.work/logs/qwen25_cpu_v14_all_linear_fact_gate_remote_20260912.json`，总 wall time 为
259.11 秒。故 v14 明确判负，不进入默认导出。

根因不是 W4 code/zp 格式变化，而是 Q/K/V 的 reconstruction feature 与实际导出的 Matrix
合同并不一致：在相同 held-out 集上，未经重构的 Q、K、V baseline relative-L2 已分别高达
`0.83560`、`0.59817`、`0.49081`。此时 ridge 虽可降低这个错误目标，却不能代表 runtime 的
原始 Linear；把拟合 scale 写回会把错误放大。工具因此增加 baseline-compatibility gate：只有
未重构的 A8 partial-sum model 已与 teacher 的 held-out relative-L2 不大于 `0.25` 时，scale
才允许写入 profile。这个阈值是防止 ABI/feature 失配的安全门，而不是精度通过线；Q/K/V 的
正确 reconstruction 仍需先统一 teacher hook、SmoothQuant 变换和导出 Matrix 的 feature 定义。

### 10.17  将 clipping $\alpha$ 接入实际 Matrix A8 路径

此前 $\alpha=0.98/0.95$ 只在离线 feature 中生效，CPU Matrix runtime 仍按 `amax/127` 量化，
所以不能构成部署实验。本轮将 output-reconstruction profile 的每个 Linear `activation_clipping_ratio`
导出成可选的 `weight:clip` FP32 标量 tensor；未配置该 tensor 的旧 package 默认 $\alpha=1$，保持
ABI 行为。CPU Matrix 读取该静态配置后用

$$
s^A_t=\max(\alpha\max_i|x_{t,i}|/127,2^{-24}),
\qquad q^A_{t,i}=\operatorname{clip}_{[-128,127]}(
\operatorname{RNE}(x_{t,i}/s^A_t)).
$$

因此 clipping 只改变 A8 scale 和饱和点，不增加每元素浮点运算；后续硬件可将相同静态 $\alpha$
存入 Linear 配置表，由 Matrix A8 scale/LZC 流水读取。实现提交为 `0d9d70a`，远端单元测试与
`-O3` C++ 编译均通过。

使用原 $\alpha=0.98$、仅包含兼容 `o_proj/down_proj` 的 profile 导出 v15，包 SHA-256 为
`008a7c607ab9a7eb60028c6b7d7a6882ae53971350dacef505c8f5d71851a9ba`。三轮事实门禁通过，输出
“已记住。”、`314159`、`Qwen 314159` 并全部自然停止，报告为
`.work/logs/qwen25_cpu_v15_clip098_fact_gate_remote_20260912.json`。相同 Python AWQ 强制历史的
30-position 对照仍是 **25/30** top-1 一致，但 top-32 平均重合从 v13 的 `23.9333/32` 增至
**24.0000/32**，错位位置仍为 `[2,17,24,25,26]`。这证明 $\alpha$ 已进入实际运行路径且没有破坏
短会话；改善幅度不足以替代开放三轮语义门禁。v15 已以同一 3×341-token sampling 合同完成
开放对话，日志为 `.work/logs/qwen25_cpu_v15_clip098_open_three_turn_1023_remote_20260912.log`。首轮
自我介绍自然结束且语义相关；第二轮仍讨论加速器，但反复把重点错误放在“调整超参数”；第三轮
没有总结前两轮或给出 NPU 设计建议，而是编造 `NLU/NDA/NMT/NPA/NPP` 并多次重复“提供一个统一的
数据源”，最终在“利用超……”处达到上限。故 v15 开放三轮语义门禁仍失败，不能转入 CModel/SoC。

### 10.18  每投影 held-out clipping 搜索

固定的全局 $\alpha=0.98$ 只能证明 clipping 已接入 Matrix 路径，不能说明它同时适合
attention 输出、SwiGLU 两个输入和 down projection。它们即使位于同一 Transformer block，输入
分布和 downstream 灵敏度也不同。output-aware profile builder 因而新增可重复的
`--clipping-candidate` 参数；给出多个候选时，工具对每个 Linear 分别执行：

1. 仅在训练 token rows 上，以候选 $\alpha$ 重新生成真实 per-token A8 partial sum 并拟合
   group scale；
2. 仅在 held-out rows 上比较拟合后的 relative-L2；
3. 先施加已有的 Matrix-contract compatibility gate（未经重构的特征必须与 AWQ teacher
   relative-L2 $\le0.25$），再在合格候选中选择误差最低的 $\alpha$；
4. 把选中的值写入该权重记录和最终包的 `weight:clip`，而不是使用 layer 全局运行时开关。

这保持 W4 affine code、zero-point、group-128 布局与 Matrix 指令不变；运行时仍只读取一个
静态 clip 常量并计算 token absmax。候选、训练和保留集指标都会写进 profile，保证后续结果可
复核。单元测试覆盖了不同 outlier 行分布下的 held-out 选择、旧 `--clipping-ratio` 兼容行为和
非法阈值拒绝。下一轮将以扩大后的持久会话 corpus 运行 `$\{0.95,0.97,0.98,0.99,0.995,1.0\}$`
搜索；只有同时改善 teacher-forced logits 和三轮开放语义的包才允许进入默认候选。

### 10.19  MLP 输入投影扩展的 v16 反例

为验证仅重构输出投影是否遗漏 SwiGLU 的主要误差源，v16 在同一固定 AWQ code/zero、
per-token A8、wide fixed-point 与一次 RNE 合同下，加入兼容的 `gate_proj`、`up_proj`，并保留
`o_proj/down_proj`。12 条会话前缀、160 条训练行和 32 条 held-out 行中，共 **66/96** 个投影
通过兼容性与局部改进门禁：O 为 10/24、gate 为 24/24、up 为 24/24、down 为 8/24；全局
$\alpha=0.98$。包 SHA-256 为
`6729a3e34a39fee0dddd92399037a2b0e8108e1c4d2635a5790f3da2f2700b92`。

短事实门禁仍输出“已记住。”、`314159`、`Qwen 314159`；“你好”固定 30 token 对照为
**25/30** top-1、**24.0/32** 平均 top-32 重合，和 v15 没有端到端增益。更关键的是，正式采样
的三轮中文会话第二轮把加速器解释退化为反复的“超大规模训练”，第三轮的五条 NPU 建议均变成
“对超大规模数据集进行预处理”等同义句。语义失败在第三轮中段已经明确，验证进程被终止以释放
CPU 给下一轮校准；日志为
`.work/logs/qwen25_cpu_v16_mlp_inputs_clip098_open_three_turn_1023_remote_20260912.log`。因此
“将 MLP 两个输入 projection 的逐 Linear ridge 与全局 clipping 一并写回”判负：它不能替代
block/logit 目标，也不进入默认 package。

### 10.20  Per-projection $\alpha$ 搜索 v17 反例

v17 使用 15 条真实会话前缀，最后三个 1024-token persistent-history 前缀只作 held-out；对每个
Linear 在 $\{1.0,0.995,0.99,0.98,0.97,0.95\}$ 中独立选择 $\alpha$。82/96 个投影通过门禁：
O 为 15/24、gate/up 都为 24/24、down 为 19/24。gate/up 多数选择 $0.99\sim1.0$，而 down
主要选择 $0.95\sim0.99$，验证了统一 clip 参数不合理。候选包 SHA-256 为
`464a57dd56c6540ac843836236d95db231c8273016cb6e6320b0a8a9c40828ac`，三轮事实门禁仍全部通过，
wall time 为 22.39 s。

但开放会话否定该候选：第一轮未自然停止、开始罗列无关的“情感智能机器人”等能力；第二轮把
NPU 加速器回答为不存在的“倒数压缩”“条件表达式”。第三轮前已达到明确语义失败条件，进程停止
以避免无效 token 计算，日志为
`.work/logs/qwen25_cpu_v17_projection_clip_search_open_three_turn_1023_remote_20260912.log`。因此
逐 Linear 的 held-out XW 误差即便改善，也不能替代 block/logit 门禁。下一轮必须使用量化 gate/up
输出经过 SiLU 和逐 token A8 后得到的 **实际 down 输入** 拟合 down scale，而不能继续使用 teacher
SwiGLU 输入。

### 10.21  Block-aware MLP down 候选

新增 `--block-aware-mlp-down`。它先使用同层 gate/up 的 A8×W4 重构 scale 生成量化输出，计算
`SiLU(gate)×up` 后再量化为 down 的真实输入；down 的 ridge target 仍是 AWQ teacher 的 MLP 输出。
默认路径不变。该候选消除了 v17 中“用 teacher SwiGLU 输入拟合 runtime down”的主要合同失配，
仍须经 held-out、logit 与开放会话三重门禁。

v18 保持 v17 语料、clip 搜索和 scale ratio 不变，仅启用该输入替换，82/96 个投影仍通过筛选；
但 19 个 accepted down 的 held-out fitted relative-L2 平均为 `0.03318408`，反而差于 v17 的
`0.03030709`。其 baseline 也从 `0.03279202` 增为 `0.03757142`，说明 gate/up 的独立重构误差
经过 SiLU 相乘后已改变 down 的特征空间，单独重拟合 down 不能恢复 teacher block。v18 判负，
不导出 package。下一步必须把 gate、up、down 的 scale 作为一个 MLP block 联合变量，以
block-output/logit 而不是独立 Linear loss 做优化。

### 10.22  MQR4 v20 开放三轮判负与 Matrix 数值合同闭环

本机以官方 sampling 参数（temperature 0.7、top-p 0.8、top-k 20、repetition penalty 1.1、
seed 42）运行了 3×341-token 开放中文对话。被测包
`.work/qwen2_5_0_5b_int4/qwen25_mqr4_v20_longchat_20260914.npu` 的 SHA-256 为
`9565e556fc099855b78e2ea710881f934013ecb3c7194d9aa474c9e25f79d690`。第一轮自我介绍基本
连贯，第二轮虽相关但把加速器错误描述成依靠训练和数据增强，第三轮则生成“神经人算”、
“NPU 桌面”和“NPU 案板面”等不存在的术语并重复同一模板。日志末尾的 `status=0` 只表示
进程正常退出，不表示语义验收通过。完整证据为
`.work/logs/qwen25_cpu_mqr4_v20_open_three_turn_1023_local_20260914_004932.log`，该包判负，
不得进入 CModel/SoC 长对话验收。

导出日志进一步确认上述包是 `output_reconstruction=False`。本机原先名为
`qwen25_mqr4_v20_bias_runtime.npu` 的文件也被同一 SHA-256 的无重构包覆盖；远端保留的旧
重构包 SHA-256 为
`2f46548b72eea36e6266fcc244abbd4357cc5d03e087e5ba4228e3ff8699b41e`。使用远端包进行
同参数 A/B 时，第一轮立即进入“我是Qwen”复读，故也提前判负并停止，证据为
`.work/logs/qwen25_cpu_mqr4_v20_reconstructed_open_three_turn_1023_remote_20260914.log`。
这说明退化不能通过简单补回旧 profile 修复。

相同 prompt、sampling 和持久会话下，官方 AWQ 解量化 Python/FP32 参考的三轮输出均可读且
保持编号结构，但第二、三轮仍把推理加速与模型训练混淆，并给出 GPU/FPGA/CPU/VRP 等泛化建议。
这部分属于 0.5B 模型能力上限；量化路径额外出现的伪造术语、第一轮复读和模板崩溃仍是必须
修复的数值退化。参考日志为
`.work/logs/qwen25_python_awq_cpu_exact_open_three_turn_1023_remote_20260914_fixed.log`。

严格 ABI 对照发现，离线 Matrix surrogate 原先把 Q/K/V bias 加到宽累加域后再做动态 INT16
归一化，而 v20 CPU/CModel runtime 的实际顺序是先对无 bias 的 Linear 结果选择动态输出 scale、
执行一次 RNE 并解码，再加 FP32 bias。该次序差异会同时改变输出 scale 和 Q/K/V 值。修正后，
`qwen25_matrix_abi_check.py` 对实际 C++ dump 重放 24 层的 Q/K/V/O/gate/up/down 共 **168 个**
Linear，全部通过；最大绝对误差为 `0.0001220703125`，最大动态 INT16 code 差为 **1**。机器可读
报告为 `.work/logs/qwen25_v20_matrix_abi_check_20260914.json`。

MLP 联合重构的候选验收也已改为真实 Matrix 合同：gate、up、down 都执行 per-token A8、Q31
公共指数宽累加、动态 INT16 输出和归一化后 bias，再在 gate/up 之间执行 SwiGLU。梯度搜索仍可
使用 STE，但只有该 bit-accurate block 指标改善的候选才允许写入 profile。Python 参考终端同时
修复 byte-level BPE 跨 token UTF-8 字符被临时解码为 U+FFFD 时的流式输出：不再提交不稳定的
替换字符，等后续 token 补齐字符后立即输出。相关 28 项远端回归全部通过。

新增原始资料：

10. [ZeroQuant（NeurIPS 2022）](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf)
11. [QQQ: Quality Quattuor-Bit Quantization](https://arxiv.org/abs/2406.09904)
12. [I-LLM: Efficient Integer-Only Inference](https://arxiv.org/abs/2405.17849)
13. [QServe 官方实现](https://github.com/mit-han-lab/omniserve)
14. [LLM-QAT（ACL Findings 2024）](https://aclanthology.org/2024.findings-acl.26/)
15. [QQQ 官方实现](https://github.com/HandH1998/QQQ)

### 10.23  严格 Matrix 合同 v21 联合重构候选判负

在 10.22 完成 surrogate 与真实 CPU Matrix 数值顺序对齐后，生成了本轮最后一个量化候选
`v21-exact-joint`。它保持 AWQ W4 group-128 code/zero point、per-token dynamic A8、Q31
公共指数宽累加、动态 power-of-two INT16 输出与归一化后 FP32 bias；输出重构仅改写静态
group scale 和 clipping。Profile 共接受 154 个通过兼容性门禁的权重记录。MLP 联合重构按
真实 gate/up → SwiGLU → down 路径检查 24 个 block，只有第 21 层被接受，其 held-out
block relative-L2 从 `0.035005626` 降至 `0.0051409232`；其余 23 层候选均因没有改善而拒绝，
证明 fail-closed 门禁正常工作。Profile SHA-256 为
`2ebbb8cdbf5a9ef41d3a9bf29c63ec26f2c838f5783e3c4f1aa0f2ee06fefbf5`，导出包 SHA-256 为
`aa1ba776200cfae33af237213fdb150b588ab89ad3d079b28189de28b4b15ab2`，包内明确记录
`output_reconstruction=True`。

三轮短事实门禁全部通过且自然停止，输出依次为“已记住。”、`314159` 和 `Qwen 314159`；报告
位于 `.work/logs/qwen25_cpu_v21_exact_joint_fact_gate_remote_20260914.json`。随后在完全相同
的 Python AWQ teacher-forced“你好”30-position 轨迹上比较 v20 无重构基线与 v21：

| 候选 | Python top-1 一致 | 平均 top-32 重合 | 公共候选相对 logit-gap MAE |
| --- | ---: | ---: | ---: |
| v20 无输出重构 | 25/30 | 23.9667/32 | 1.37540 |
| v21 exact-joint | 24/30 | 24.1333/32 | 1.31738 |

v21 的候选集合和相对 gap 略有改善，但 top-1 反而少通过一个位置；它与 v20 之间仍有三个
top-1 分歧位置，不能视为明确的端到端升级。为了排除短门禁偶然性，最后执行相同官方 sampling
参数和 3×341-token 上限的开放中文三轮。第一轮基本连贯，第二轮仍把推理加速错误归因于把
大量数据集中到超大设备上训练；第三轮把五条 NPU 建议全部退化成“超大规模数据集中训练”的
重复模板，没有给出有效硬件建议。因此开放语义门禁判负，日志为
`.work/logs/qwen25_cpu_mqr4_v21_exact_joint_open_three_turn_1023_remote_20260914.log`。

该结果说明严格 ABI 一致性消除了错误 surrogate 带来的假改善，但固定 W4 码本上的静态
scale/clipping 和单层 MLP 联合重构仍不足以恢复长对话。按照本轮约束，量化参数迭代在 v21
停止，v20/v21 都不进入 CModel 或 SoC 长对话验收。后续若重新开启精度工作，应使用持久会话
logits/block-output 的全局目标，或采用少量敏感层高精度、QAT/蒸馏以及允许重新优化 W4 code；
不能继续用逐 Linear MSE 或短事实门禁替代开放语义验收。

### 10.24  逐通道 LM Head 恢复开放三轮语义

对 v20 的失败包继续审查后发现，量化误差不只来自 Decoder Linear。源 AWQ checkpoint 的
Transformer 投影已有原生 group-128 W4 affine code/zero point/scale，但 tied LM Head 原本是
FP16 embedding。旧导出器为了让整个 LM Head segment 共用一套重量化记录，把相邻 **2,016 个
词表输出通道**绑定到同一个 W4 scale。这个近似不会减少 INT4 权重字节，却会让幅度差异很大的
词表列共用动态范围，直接损伤相近候选 logit 的排序。与此同时，默认 channel SmoothQuant 会
重新搜索 Decoder 的 W4 code/zero point，违背“优先保留原生 AWQ 码本”的发布约束。

本轮把正式合同收紧为：Decoder 保留 checkpoint 原生 AWQ W4 code/zero point/scale，A8 继续
采用 per-token dynamic；LM Head 仍离线量化为 W4，但每个输出通道独立选择 group-128 scale；
Matrix 输出继续走 MQR4 公共指数宽累加和一次 RNE。CPU/CModel package 与静态 SoC compositor
同时使用该规则，不增加 FP32 运行时旁路。用于定位的 A16/FP32 Linear 环境开关没有进入正式
源码。

固定 Python AWQ 30-token 历史的消融结果如下。所有候选中，Python 目标 token 在 30 个位置均
位于 CPU top-32；表内平均名次以 0 表示 top-1：

| 候选 | Decoder W4 | LM Head scale | Python top-1 一致 | 目标平均名次 |
| --- | --- | --- | ---: | ---: |
| v22 | 原生 AWQ | 2,016 列共享 | 24/30 | 0.3667 |
| v23 | 原生 AWQ | per-output-channel | **25/30** | **0.3333** |
| v24 | SmoothQuant 后重编码 | per-output-channel | 22/30 | 0.6000 |

v23 随后通过三轮事实记忆门禁，依次输出“已记住。”、`314159`、`Qwen 314159`，四项检查
全部通过且三轮均自然停止，wall time 为 9.57 s。相同官方 sampling 参数和 3×341-token 上限
的开放中文会话中，三轮也全部自然停止：第一轮自我介绍连贯，第二轮仍存在与 Python/FP32
基线相同的“推理/训练混淆”，第三轮能完整给出五条 NPU 建议；没有再出现 v20 的“神经人算”、
“NPU 桌面”“NPU 案板面”、模板复读和截断。事实门禁与开放输出分别记录在
`.work/logs/qwen25_cpu_mqr4_v23_native_perchannel_head_fact_gate_20260914.json` 和
`.work/logs/qwen25_cpu_mqr4_v23_native_perchannel_head_open_three_turn_1023_remote_20260914.log`。
因此本轮判定为相对 Python 模型能力上限的语义修复通过，停止继续调整量化参数。
与新 SoC composition 重新绑定后的发布包为
`.work/qwen2_5_0_5b_int4/qwen25_mqr4_v25_perchannel_head_release.npu`，SHA-256 为
`8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2`；它与 v23 的数值数据
逐字节相同，仅 header 中 20-byte composition identity 不同，因此复用上述语义结论。

静态 SoC composition 已用真实 assembler 生成：169 个 Linear、378 个 segment、28,504 条
Matrix command，composition SHA-256 为
`1a88543c1439196f75c755060a26b635c6733619bf88ce66ebe4ff3b3a55ffaa`。LM Head 使用普通逐 tile
MQR profile 后，segment 从 76 降为 66，操作数从 10,101 增至 10,669；参数镜像从 34,048 B
增至 4,254,208 B，即每 token 增加约 4.22 MB profile 流量。权重镜像仍约 236 MiB，1 MiB L1
窗口和事件容量均通过编译。该流量代价约为权重镜像的 1.8%，后续性能优化应把 profile 与对应
weight block 一并预取或压缩 multiplier 表；不能再通过跨词表列共享 scale 换取带宽。

### 10.25  逐通道 LM Head 的静态 CModel 地址闭环

逐通道 scale 接入完整静态指令流时又暴露出两个过去被共享 scale 掩盖的 ABI 问题。首先，
LM Head 的 MQR3 profile 从 34,048 B 增至 4,254,208 B，无法再与约 255 MiB 的解码器和 LM Head
权重同时装入 16 个 16 MiB weight window。新布局保持全部 W4 权重位于 selector 2，将 LM Head
profile 放到 selector 5 的 parameter/KV 镜像：静态算子参数和 600 个 MQR4 descriptor 位于
window 0，LM Head profile 从文件偏移 `12,971,904` 开始，必要时跨到 window 1，KV ring 从
`17,237,760` 开始。权重仍为 16 个窗口，没有扩大硬件地址字段或回退逐通道 scale。

其次，旧静态链接把 final RMSNorm 的 896-byte INT8 行放在 L1 `0x06000`。逐通道 LM Head 的
profile ping-pong 区为 `0x06000..0x07f80` 和 `0x0e000..0x0ff80`；首个 profile DMA 因而会在
DIRECT_GEMM 前覆盖完整激活。错误版本的首个 2,336-column segment 有 868 个 `-128` 和 676 个
`127` 饱和值，最终 Argmax 固定返回 token 0。修复后，编译器在 embedding lookup 结束后复用
生命周期已经结束的 token-index 区，把 LM Head 激活放到 `0x10000`；同一 segment 的范围恢复为
`[-53,46]`，正负饱和值均为 0。CModel feeder 同时把 `SET_KV_WINDOW` 作为提交屏障，避免窗口切换
与后一条 profile DMA 同批进入任务表而读取旧窗口。

修复后的 v26 position-0 图完整执行 81,405 条命令，结果为
`QWEN25_STATIC_FULL_CMODEL_PASS`，周期为 **36,833,039**，100 MHz 等效吞吐为
**2.714954 token/s**，仍通过 2.7 token/s 的周期门槛。它比旧共享 scale 图多读取约 4.22 MB
profile，因此比 2.744107 token/s 基线略慢。该 position-0 输入仅为孤立的 `<|im_start|>`，输出
token `21467` 只用于证明数值流不再饱和，不作为自然语言语义门禁；正式语义结论仍来自 10.24
中通过的持久三轮 CPU 量化图，完整 CModel ChatML 会话仍需在多 position 链接器更新后复核。

### 10.26  完整 ChatML CModel 首词语义闭环

多 position 链接器现已与 10.24 的发布数值合同统一：Decoder 直接使用 composition 中已经按
tile-major 排列的原生 AWQ W4 code/zero/scale；LM Head 使用逐输出通道 W4 scale；MQR4 profile、
LM Head MQR3 profile 和 KV ring 均位于 selector 5 的统一参数镜像，权重保持在 selector 2。
链接器支持按 absolute position 并行生成指令，但生成后的 31 个程序仍按位置顺序共享同一个
L1、DDR 和 KV ring 执行。CModel feeder 将 `SET_WEIGHT_WINDOW`、`SET_KV_WINDOW` 和 event rearm
视为显式提交屏障，窗口切换不会越过后续 DMA。

使用标准非 thinking ChatML 模板输入“你好”，其 30 个 prompt token 后增加一个动态反馈位置。
本机 CModel 依次得到：

| 检查点 | 输入 | CModel 输出 | CPU v25 参考 | 解码文字 |
| --- | ---: | ---: | ---: | --- |
| prompt 末端 | token `198` | `108386` | `108386` | `你好` |
| 第一个反馈位置 | `108386` | `6313` | `6313` | `！` |

两个位置逐 token 完全一致，组合输出为“你好！”。因此 v20 日志中的“神经人算”“NPU 桌面”与
“NPU 案板面”等异常不能归因于采样；其根因确实位于旧 LM Head 共享 scale 和旧静态数值链接。
本次验证执行 31 个完整 Decoder 程序、2,597,187 条命令，共
`1,167,962,417` cycle；最后一个 decode position 为 `38,029,451` cycle。日志位于
`.work/logs/qwen25_static_prompt_v34_fresh_cmodel_20260914.log`，包目录为
`.work/qwen2_5_0_5b_int4/qwen25_static_prompt_nihao_v34_numeric_fix`。

该结果完成了完整 ChatML 的首两个 greedy token 语义闭环，但还没有完成官方 sampling 下的
三轮 1024-token CModel/SoC 验收。后续语义门禁必须继续使用 v25 数值合同，禁止回退到 v20 包或
跨词表列共享 LM Head scale。

### 10.27  旧 v20 长对话误启动与发布入口收敛

日志 `qwen25_cpu_mqr4_v20_open_three_turn_1023_local_20260914_004932.log` 实际加载的是已经判负的
`qwen25_mqr4_v20_longchat_20260914.npu`，SHA-256 为
`9565e556fc099855b78e2ea710881f934013ecb3c7194d9aa474c9e25f79d690`。它没有包含 10.24 的
LM Head 逐输出通道 scale 修复，因此第三轮出现 6 次“神经人算”以及“NPU 桌面”“NPU 案板面”等
伪造术语和模板循环。这不是 v25 发布候选的新回归，而是临时启动脚本仍硬编码旧包造成的错误
实验选择。

新增 `make qwen25-cpu-open-three-turn`，三轮中文提示保存为受版本控制的固定输入，目标始终从
`QWEN25_PACKAGE` 取得当前发布包；远端 CPU 默认使用 32 个 OpenMP 线程。以 v25 发布包
`8bb7900988d21a1d2f06850a274ed86812c5a53fe6fa5aaaf67c630277ea4ae2` 和相同官方采样参数复跑，
三轮均自然停止，第三轮输出五条完整 NPU 建议，旧日志中的三个伪造术语计数全部为 0。复跑日志为
`.work/logs/qwen25_cpu_v25_open_three_turn_remote_32t_20260914.log`。

同一提示下的 Python AWQ 浮点参考仍把第二轮的推理加速混入训练加速，并在第三轮生成不存在的
“VRP”设备；记录为
`.work/logs/qwen25_python_awq_cpu_exact_open_three_turn_1023_remote_20260914_fixed.log`。v25 的剩余
回答泛化没有比浮点参考增加事实混淆，故本轮语义修复的边界是消除量化路径新增的伪造术语、模板
复读与不停止；不能把 0.5B 源模型对专业硬件问题的能力上限误判为新的定点数值错误。

### 10.28  v26 首词复核与 SoC 数值包导出

在导出 SoC 包之前，先用相同的官方采样参数（temperature=0.7、top-p=0.8、top-k=20、
repetition penalty=1.1、seed=42、最大生成 1 token）复测 v25 和 v26 CPU 包。两次进程均
正常退出；v25 对输入“你好”输出 `Hello`，v26 输出 `你好`。v26 的 LM Head 逐词表输出
通道 scale correction 只修改已有 W4 scale，保留 W4 code、zero point、group-128 和
Matrix MQR4 合同，因此该结果直接复现并修复 v25 的首词候选排序问题。日志分别为
`.work/logs/qwen25_cpu_v25_nihao_recheck_20260914.log` 和
`.work/logs/qwen25_cpu_v26_nihao_recheck_20260914.log`。

静态链路使用 `qwen25_static_full_perchannel_head_v26_l1fix`。该图在 CModel 已完成 24 层
数值校验：81,405 条命令、36,833,039 cycles、输入 token `151644`、输出 token `21467`，
DDR timing 模型下的基准约为 2.714954 token/s。为使旧 v2 mixed-weight manifest 与现有
selector-2/selector-5 ABI 一致，静态 SoC packager 增加了 v2 清单兼容检查，并继续验证
每个权重/参数范围和 SHA-256。导出的单 position Q25FUL1 数值包为
`.work/qwen2_5_0_5b_int4/qwen25_static_numeric_v26_l1fix.bin`，大小 435,947,648 bytes，
SHA-256 为 `f75f595c62807cdb34c4981329f39ef257e2626a91ab4a3eadf07ef8d63416a2`。本机 SoC
UART 启停 smoke 已通过，DDR 模型确实打开，日志为
`.work/logs/qwen25_soc_v26_l1fix_uart_smoke_20260914.log`。

这个包的验证范围是**一位置完整数值图和 SoC 加载 ABI**，不是多 position ChatML 发布包：
它的 `position_count=1`，因此 `make qwen25-soc-chat` 会按设计拒绝它；交互终端仍必须等待
连续 position 程序通过完整 CModel/SoC 语义门禁后再导出。当前 v26 CPU scale correction
也尚未写入静态 LM Head MQR3 参数镜像，不能把 CPU v26 的首词修复宣称为 SoC 语义已验证。

### 10.29  v26 完整 CModel 对话后台复核状态

首词复核后使用同一 v26 包启动了官方采样参数的完整中文三轮输入，命令采用
`--max-new-tokens 341 --max-context-tokens 4096`，总上限为 1023 token；输入文件为
`compiler/tests/data/qwen25_open_three_turn_zh.txt`。后台任务 PID 为 `3176632`，日志为
`.work/logs/qwen25_cmodel_v26_open_three_turn_1023_background_20260914.log`。

任务已实际输出第一轮中文回答并进入下一轮提示，说明 CModel 交互输入、ChatML 解码和 v26
量化包均已启动；该 MQR4 CModel feeder 的命令执行路径当前仍为单 OS 线程，因此完整 1023-token
会话需要较长时间，不能以启动后短时间内没有新行判断为死锁。任务保持后台运行，最终仍需检查三轮
自然停止、记忆事实和混淆计数，再决定是否允许进入 SoC 导出。

当前 v26 SoC 数值包仍只包含一个 position，故本节后台 CModel 结果不能替代多 position Q25FUL1
SoC 验收；SoC 继续沿用 v41 的一 token DDR timing 结果作为性能基线，直到 v26 的连续 position
数值图通过同样门禁。

### 10.30  v26 SoC 单 position DDR 数值复核

v26 静态包在 SoC DDR timing 模型下完成了完整的一位置、24 层数值图。日志为
`.work/logs/qwen25_soc_v26_l1fix_numeric_background_20260914_1819.log`。输入 token
`151644` 的输出 token 为 **`21467`**，与 CModel 期望值一致；`81,405` 条命令全部接受，
`SOC_QWEN25_FULL_PASS` 正常产生，SoC 的 DDR 加载和 MQR4 数值路径没有出现 ABI 或结果错误。

本次 token 区间为 `51,337,681` cycles，在 100 MHz 下等效

$$
\mathrm{tok/s}=\frac{100\,000\,000}{51\,337\,681}=1.9479.
$$

与 2.1 token/s 目标相比仍多 `3,718,633` cycles，缺口约 **7.25%**，因此不能宣称 SoC
性能目标已达成。周期计数显示 DMA active 为 `44,331,649`（86.35%），Matrix active 为
`38,858,207`（75.69%），MIF busy 为 `35,454,309`（69.06%），MIF request idle 为
`15,779,562`（30.74%）。PE 发射槽位为 `26,834,944 / 27,157,504`，利用率 **98.81%**；
DMA 与 Matrix 重叠 `35,010,552` cycles（总区间 68.20%）。DDR 读流量为 `265,521,040` bytes，
读请求 `160,574`，按 100 MHz 及 64-bit 数据口折算有效读带宽约 `517.2 MB/s`。这说明当前
主要缺口仍在 DDR 请求间空洞、DMA 调度和 MIF 等待，而不是 PE 发射不足。

该结果把 v26 的验证范围从“仅导出包/启停 smoke”提升为“DDR timing 下单 position 完整
数值 PASS”。包仍保留 `position_count=1`，没有 activation replay 和连续 KV position，
因此不能作为三轮 ChatML SoC 对话验收，也不能证明 v26 的 CPU LM Head scale correction
已经进入 SoC 的静态参数镜像。多 position 导出和 2.1 token/s 优化仍需单独完成。

### 10.31  v26 复核后重新导出（2026-09-14）

为避免把 v25 的首词错误误判为随机采样差异，使用完全相同的官方采样参数重新执行“你好”
单 token 对照。v25 输出 `Hello`，v26 输出 `你好`；随后对 v26 再执行一次独立 CPU 终端
复核，仍输出 `你好` 并正常退出。复核日志为
`.work/logs/qwen25_cpu_v26_nihao_confirm_20260914.log`。这确认 v26 的 LM Head 逐输出通道
scale correction 已稳定修复 v25 的首词候选排序问题。

复核通过后重新导出了两个独立文件，导出日志分别为
`.work/logs/qwen25_export_v26_reexport_20260914.log` 和
`.work/logs/qwen25_soc_export_v26_reexport_continuous_20260914.log`：

* CPU/CModel 包：`.work/qwen2_5_0_5b_int4/qwen25_mqr4_v26_nihao_scale_correction_reexport.npu`，
  409,014,400 bytes，SHA-256 为
  `2b9b249fb155ac072581f8a3a482517448d2c50013484d4ca1448ac3dc29cc84`；
* SoC 数值包：`.work/qwen2_5_0_5b_int4/qwen25_static_numeric_v26_l1fix_reexport_continuous.bin`，
  435,947,648 bytes，SHA-256 为
  `f75f595c62807cdb34c4981329f39ef257e2626a91ab4a3eadf07ef8d63416a2`。

两次重新导出均通过 composition、范围、SHA-256 和 CModel golden token 校验；SoC 包仍是
`position_count=1` 的连续数值基准包，不能直接宣称多 position ChatML 语义已修复。它与原
v26 SoC 包逐字节一致，故无需重新执行同一 SoC 单 position 仿真；后续交互 SoC 测试仍需使用
连续 position 链接器生成 Q25FUL1 包。

### 10.32  CModel MQR4 compact-wide 快速路径与 SoC 测试镜像

在不改变 W4 code/zero-point、per-token A8 和 MQR4 ABI 的前提下，CModel 为
`COMPACT_PROFILE + COMPACT_WIDE` 增加 int64 热路径：每个输出 lane 的 group partial
先乘静态 multiplier、按公共指数域对齐并累加；检测到左移或加法溢出时回退既有精确宽路径，
因此不会改变可表示结果。原 profile size 按 `tile_columns * entry_bytes` 计算，对奇数列会把
下一 group 数据误当作当前 profile；现在按 packed nibble 的 `ceil(tile_columns/2) * 8`
字节计算。远端 `-O3 -march=native -mtune=native` 编译并运行 `cmodel/build/test_npu_cmodel`，
44 项测试全部通过。

为验证 SoC 交互位置/KV 管理，新增 `soc/tools/make_qwen25_test_multiposition.py`，它把
一位置 Q25FUL1 复制成 1,024 条记录并修补绝对 descriptor 地址。manifest 明确标记
`test_only_repeated_position_image=true`、`whole_token_executable=false` 和
`three_turn_acceptance=false`，防止测试镜像误用作精度或发布包；该工具不会改变正式量化策略。

### 10.33  32K 上下文 CPU 语义门禁（2026-09-18）

32K 语义测试首先暴露了前端限制：`compiler/examples/qwen3_int8/chat.cpp` 原先把
`--max-context-tokens` 限制为 4096，即使运行时和 SoC 的 Q25FUL2 规划已经按 32768
设计，CPU 参考后端也无法真正启动 32K 配置。现已将命令行上限扩展为 32768；这只扩大
可配置的历史窗口，不改变量化算子或 KV 数值合同。

远端使用 `-O3` 构建后的 v25 量化包，以 `--max-context-tokens 32768`、官方采样参数和
三轮事实提示执行，日志为
`.work/logs/qwen25_cpu_v25_32k_semantic_gate_remote_20260918.log`。输出为：

* 第一轮：`已记住。`，自然输出结束；
* 第二轮：`314159`，自然输出结束；
* 第三轮：`Qwen 314159`，自然输出结束。

同一命令行和同一 32K 上限的 AWQ 浮点算子参考日志为
`.work/logs/qwen25_cpu_float_32k_semantic_gate_remote_20260918.log`。浮点参考第三轮包含
额外的“已记住。”前缀，而量化路径直接输出约定格式 `Qwen 314159`；名称和数字事实均
保持一致。两次进程退出码均为 0，说明 32K 参数解析、ChatML 多轮 KV 保留和量化路径的
事实语义门禁已通过。该结果不等同于 32K SoC DDR 性能或完整 1024-token 开放语义验收，
后者仍需使用可复用 Q25FUL2 包在 SoC 上单独验证。
