# LLM 量化推理优化

> 文档类型：数值方案与部署验证总记录  
> 最近更新：2026-09-10  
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
