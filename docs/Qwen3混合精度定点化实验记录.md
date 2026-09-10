# Qwen3-0.6B 混合精度定点化实验记录

跨模型的统一数值规则、W4A4/W4A8 决策和发布验收条件见
[LLM量化推理优化.md](LLM量化推理优化.md)。本文件保留 Qwen3-0.6B 的原始实验数据。

> 文档类型：数值分析与实现验证记录  
> 实验日期：2026-09-06  
> 模型：`Qwen/Qwen3-0.6B`  
> 模型快照：`c1899de289a04d12100db370d81485cdf75e47ca`  
> 对应修复提交：`63f4b71`

## 1. 问题与结论

最初的 INT4 实现让所有线性层采用 W4A4，并让一个线性层的完整 K 维共用一个激活 scale；权重则由每个输出通道各用一个 scale。输入 token `151643` 时，FP32 参考首 token 为 `14582`，该实现却得到 `33847`，logits 余弦相似度为 -0.341887。使用这个部署包运行提示“你好”时，C++ CPU 和 CModel 都输出错误字符“(”。两个后端得到相同错误结果，说明主要问题来自低精度数值方案，而非 CModel 指令执行或 INT4 打包次序。

本轮修复采用以下方案：

- K 维按 32 个元素分组；
- 每个 token、每个 K 组独立计算激活 scale；
- 每个输出通道、每个 K 组独立计算权重 scale；
- Attention 的 Q/K/V/O 和 LM Head 使用 W4A4；
- SwiGLU 的 gate/up/down 使用 W8A8；
- 每组 Matrix 产生 INT32 部分和，乘以该组的两个 scale 后累加为 FP32。

修复后，NumPy 和 CModel 对输入 token `151643` 都得到首 token `14582`，与 FP32 一致，logits 余弦相似度为 0.923381。由同一策略导出的部署包在 C++ CPU 和 driver/CModel 后端上，对提示“你好”均生成“你好”。当前方案恢复了可用输出，但仍属于 INT4 主路径的混合精度方案；它没有证明未经校准的全层 W4A4 已达到可部署精度。

## 2. 实验条件

### 2.1 模型与输入

固定使用 Qwen3-0.6B 的同一快照。主要比较输入为单个 token `151643`，它的 FP32 首 token 固定为 `14582`。选择单 token 是为了缩短完整模型的反复试验时间，并使所有候选使用相同输入。完成策略选择后，另用完整 tokenizer 和聊天模板检查提示“你好”。

线性层总计 234 次调用：28 层各含 Q/K/V/O 和 gate/up/down，共 196 次；共享 Embedding 的 LM Head 按词表分成 38 个列块，共 38 次。该计数描述一次静态 next-token 前向计算中的软件调用数。

### 2.2 数值规则

低精度转换采用有符号对称表示，零点为 0，并使用 nearest-even 舍入：

- INT4 有效整数范围为 -7～7；
- INT8 有效整数范围为 -127～127；
- 全零输入的 scale 取 1；
- 权重 scale 对每个输出通道独立计算；
- 分组候选在上述维度之外再按 K 组独立计算 scale。

每个 K 组的结果按下式恢复，其中 $g$ 表示 K 组，$r$ 表示输入行，$n$ 表示输出通道：

$$
y_{r,n}=\sum_g A^{\mathrm{int}}_{r,g}W^{\mathrm{int}}_{n,g}\,s^A_{r,g}s^W_{n,g}.
$$

整数点积使用 INT32 累加。上式中的组间求和目前在 Host 以 FP32 执行。

### 2.3 比较指标

各候选至少检查以下项目：

1. 首 token 是否与 FP32 一致；
2. logits 余弦相似度；
3. top-5 交集大小；
4. 平均绝对误差和最大绝对误差；
5. CModel 的每次 Matrix INT32 结果是否与独立 NumPy 整数点积完全一致。

首 token 一致是本轮最基本的通过条件。它只能说明当前输入没有发生贪心输出翻转，不能代替多提示生成测试、困惑度测试或任务准确率测试。

## 3. 全模型统一精度实验

表 1  全模型统一精度与 K 分组实验

| 方案 | K 组大小 | 输出 token | 与 FP32 首 token 一致 | 余弦相似度 | top-5 交集 | 说明 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| W4A4，每层完整 K 共用激活 scale | 完整 K | 33847 | 否 | -0.341887 | 0 | 旧 INT4 路径，误差已改变 logits 总体方向 |
| W8A8，每层完整 K 共用激活 scale | 完整 K | 1479 | 否 | 0.857899 | 0 | 说明问题不只由 INT4 整数范围造成 |
| W8A8，权重和激活均按组处理 | 128 | 9 | 否 | 0.854894 | 0 | 组大小 128 仍不足以限制异常值影响 |
| W8A8，权重和激活均按组处理 | 32 | 14582 | 是 | 0.940007 | 1 | 作为可靠的统一精度参照方案 |

完整 K 的 W8A8 也不能保持首 token，说明 Qwen3-0.6B 的线性层存在明显的数值范围差异。只增加整数位宽，没有解决一个 scale 覆盖过长 K 区间的问题。K=32 的 W8A8 恢复首 token，证明分组 scale 是本模型当前转换方法的必要组成。

## 4. 全层 W4A4 分组实验

全层 W4A4 分别试验 K 组大小 256、128、64、32、16、8、4、2 和 1。组大小从 256 降到 2 时，首 token 仍未与 FP32 一致；只有退化到每组 1 个 K 元素时才得到精确结果。

组大小 1 没有工程可用性。每个乘积都需要独立 scale，scale 存储接近或超过低精度权重节省的容量，Matrix 调用数与 Host 求和次数也按 K 成倍增加。该结果仅证明误差确实来自组内共享 scale 和 4 bit 截断的共同作用，不能作为部署配置。

这组实验还说明，减小 K 组只能逐步降低局部误差，不能保证深层网络的最终首 token 单调改善。残差、RMSNorm、SiLU 和多层矩阵运算会让各层误差以不同方向传播；只根据单层均方误差选择组大小，无法保证最终 logits 排序。

## 5. 按算子选择精度

全层 W4A4 在可接受的组大小下没有通过，因此继续固定 K=32，并逐项检查哪些线性投影可以使用 W4A4。表 2 中未列出的线性层均使用 W8A8。

表 2  K=32 时的算子精度组合

| 使用 W4A4 的投影 | 首 token 与 FP32 一致 | 余弦相似度 | 观察 |
| --- | --- | ---: | --- |
| 无，即全层 W8A8 | 是 | 0.940007 | 稳定参照 |
| Attention Q/K/V | 是 | 0.934436 | Q/K/V 可降至 INT4 |
| 仅 Attention O | 是 | 0.950294 | 单独降低 O 投影精度没有改变首 token |
| Attention Q/K/V/O | 是 | 0.941894 | 本输入下略高于全层 W8A8，属于误差相互抵消，不能推广为一般规律 |
| 仅 LM Head | 是 | 0.924012 | 大词表投影可使用 INT4 |
| Attention Q/K/V/O 与 LM Head | 是 | 0.923381 | 最终采用；MLP 保持 W8A8 |

表 3  单独降低一种 MLP 投影精度的结果

| 使用 W4A4 的 MLP 投影 | INT4/INT8 调用数 | 输出 token | 余弦相似度 | top-5 交集 |
| --- | ---: | ---: | ---: | ---: |
| gate | 28/206 | 16 | 0.390804 | 0 |
| up | 28/206 | 38297 | 0.924070 | 0 |
| down | 28/206 | 87454 | 0.774121 | 0 |
| gate 与 up | 56/178 | 220 | 0.500143 | 0 |
| gate、up 与 down | 84/150 | 16 | 0.389072 | 0 |

gate 和 down 会明显改变 logits，up 的余弦相似度较高，但仍发生首 token 翻转。把 up 加入“Attention 与 LM Head 使用 INT4”的组合后，首 token 同样变为 `38297`，余弦相似度降为 0.898027。因此当前策略按权重名称选择精度：名称含 `.mlp.` 的三个投影使用 INT8，其余线性投影使用 INT4。

Attention Q/K/V/O 使用 INT4 后的余弦相似度略高于全层 INT8，只能解释为当前输入上的误差相互抵消。精度决策仍依据首 token、多输入稳定性和后续质量测试，不能依据单个输入中更高的余弦值断言 INT4 比 INT8 更准确。

## 6. 最终实现

### 6.1 Python 与 CModel

`qwen_linear_bits()` 集中定义 Qwen3 的算子精度策略。NumPy 和 CModel 后端均通过 `linear_named()` 取得权重名称，避免两个后端各自维护不同规则。空名称用于独立 Matrix 测试，保持调用者明确请求的位宽。

两个后端均按以下顺序执行：

1. 按 K=32 取得输入与权重片段；
2. 按行转换激活，按输出通道转换权重；
3. 生成 INT4 或 INT8 Matrix 输入；
4. 得到 INT32 部分和；
5. 乘以本组的激活和权重 scale；
6. 累加到该线性层的 FP32 输出。

CModel 的 `--verify-matmul` 会把每次硬件模型结果与独立 INT32 点积比较。这样可把数值策略错误与打包、尾部补零、列分块或驱动执行错误分开定位。

### 6.2 部署包

部署包不再假设所有线性权重共用包头位宽。每个权重张量分别记录 packed INT4 或 packed INT8 类型；scale 张量由一维 `[输出通道]` 扩展为二维 `[K组, 输出通道]`。192 byte 包头的偏移 160 保存 K 组大小，值为 0 时按旧包的完整 K 和一维 scale 读取。

Matrix 模板索引同时包含行数、K 组宽度、列数和数据位宽。这样相同形状的 INT4、INT8 模板不会互相覆盖。K 末组、M 尾部和 N 尾部仍由 Direct Panel 补零，Runtime 只恢复有效元素。

### 6.3 原生 C++ Runtime

C++ Runtime 以每个权重张量的类型选择 INT4 或 INT8 解包，不再用包头的全局位宽解释所有权重。Runtime 按 K 组转换输入，并在每个组、每个列块完成后把 INT32 结果乘以对应 scale，再累加到最终输出。CPU 参考后端和 driver/CModel 后端使用相同循环次序与 scale 索引。

终端启动信息将该配置显示为“INT4/INT8 混合精度”，防止把 `--linear-bits 4` 误解为所有 MLP 权重也使用 INT4。

## 7. 最终验证结果

表 4  最终方案的完整模型结果

| 项目 | 结果 |
| --- | ---: |
| FP32 首 token | 14582 |
| NumPy 混合精度首 token | 14582 |
| CModel 混合精度首 token | 14582 |
| logits 余弦相似度 | 0.9233806 |
| 平均绝对误差 | 0.8314238 |
| 最大绝对误差 | 5.8262818 |
| top-5 交集 | 2 |
| INT4 线性调用 | 150 |
| INT8 线性调用 | 84 |
| CModel Matrix 调用 | 10,176 |
| packed 权重字节数 | 430,112,768 B |

150 次 INT4 调用由 28 层 Attention 的 112 个 Q/K/V/O 投影和 38 个 LM Head 列块组成；84 次 INT8 调用来自 28 层的 gate/up/down。CModel 的 10,176 次 Matrix 调用来自 K 分组和输出列分块，所有调用都通过独立 INT32 结果检查。

最终部署包含 150 个 packed INT4 权重张量、84 个 packed INT8 权重张量、234 个二维 scale 张量、Embedding、Norm、tokenizer 和静态模板，总大小为 822,013,568 B。旧的全层 INT4 包为 617,361,728 B；新增的分组 scale 和 MLP INT8 权重使包增加 204,651,840 B。

端到端检查结果如下：

| 输入 | C++ CPU | driver/CModel |
| --- | --- | --- |
| `你好` | `你好` | `你好` |

针对性自动测试共 22 项，覆盖 INT4 nibble 次序、K 尾部、K 分组、列分块、旧包读取、CPU/CModel 一致性和终端前端。原生程序同时通过 `-Wall -Wextra -Werror -Wpedantic` 构建。

## 8. 代价与限制

### 8.1 当前性能代价

K=32 显著增加 Matrix 调用次数。当前 Python 和 C++ 实现分别提交每个 K 组与列块，单 token 实验共有 10,176 次 Matrix 调用。该做法适合先确认数值正确性，但驱动启动、任务轮询和组间 FP32 累加开销会降低 SoC 实际速度。

后续性能修改必须保持本轮数值关系，可优先采用以下方法：

- 把同一线性层的多个 K 组命令批量提交，减少 Host 与驱动交互次数；
- 为各组 INT32 结果安排连续输出区，再由一次 Host 循环或 Complex 程序完成 scale 处理和求和；
- 在不改变输出的前提下，让相邻 K 组复用 A/B 预取缓冲和命令模板；
- 以多提示精度结果重新评估更大的组，不直接用单 token 结论放宽 K=32。

### 8.2 当前精度限制

本轮主要试验只使用一个固定 token，聊天检查也只生成一个新 token。首 token 一致不能证明长文本生成稳定，也不能证明下游任务准确率达到要求。正式部署前还需增加：

- 中文、英文、代码和数学提示集合；
- 多 token 贪心生成逐步比较；
- 校准集困惑度或其他模型质量指标；
- 各层输出误差和异常通道统计；
- Prefill 与 Decode 分别测试；
- 裸机、RT-Thread Nano、CModel 和 RTL 的相同检查点比较。

### 8.3 全层 INT4 的后续方向

全层 INT4 仍是长期目标，但不能继续使用未经校准的统一 W4A4。后续可按以下顺序试验：

1. 统计 gate、up、down 的输入异常值和每层敏感度，只保留少量高精度层；
2. 使用代表性文本确定各层裁剪范围，而不是仅用当前 token 的最大绝对值；
3. 比较逐层不同 K 组大小，并把 scale 容量和 Matrix 调用数同时计入；
4. 评估异常通道单独保存为 INT8、其余通道使用 INT4；
5. 训练或微调阶段加入低精度误差，使 MLP 适应 W4A4；
6. 每个候选同时检查生成质量、包大小、NPU 调用次数和 100 MHz 下的实际周期。

## 9. 可复现命令

运行完整 CModel 首 token 比较：

```bash
make qwen3-int4-test \
  QWEN3_MODEL=Qwen/Qwen3-0.6B \
  QWEN3_ARGS='--token-ids 151643 --compare-float --require-top1-match --verify-matmul'
```

生成 K=32 的混合精度部署包：

```bash
make qwen3-deploy-package \
  QWEN3_MODEL=Qwen/Qwen3-0.6B \
  QWEN3_LINEAR_BITS=4 \
  QWEN3_DEPLOY_ARGS='--quant-group-size 32'
```

运行原生 CModel 对话：

```bash
make qwen3-chat \
  QWEN3_CHAT_ARGS='--backend cmodel --max-new-tokens 1 --max-context-tokens 32'
```

本轮保留的本地结果文件为：

- `.work/qwen3_int4/numpy_compare.json`：旧全层 W4A4；
- `.work/qwen3_int4/current_int8_compare.json`：旧完整 K W8A8；
- `.work/qwen3_int8/numpy_group_result.json`：K=128 W8A8；
- `.work/qwen3_int8/numpy_group32_result.json`：K=32 W8A8；
- `.work/qwen3_int4/mixed_numpy_fixed.json`：最终 NumPy 结果；
- `.work/qwen3_int4/mixed_cmodel_fixed.json`：最终 CModel 结果；
- `.work/qwen3_int4/qwen3_mixed_group32.npu`：最终部署包。

`.work` 中的文件属于本机试验产物，不作为源码发布内容。可长期复核的实现、自动测试与结论位于提交 `63f4b71`。

## 10. 工程经验

1. 如果 NumPy、C++ CPU 和 CModel 得到相同的错误 token，应先检查 scale、裁剪和算子精度选择，不应直接修改 RTL。
2. 完整 K 共用一个激活 scale 会让少数异常值压低其余元素的有效精度；本模型甚至在 W8A8 下也会发生首 token 翻转。
3. 低精度组越小，数值误差通常越低，但 scale 存储、Matrix 调用和组间求和都会增加。组大小必须同时由精度与执行成本决定。
4. 不同投影对 INT4 的敏感程度不同。Attention 和 LM Head 可以先使用 INT4，SwiGLU MLP 需要校准、异常值处理或训练支持。
5. 单个首 token 适合快速淘汰明显错误方案；正式选择仍需多提示、多 token 和模型质量测试。
6. 部署包必须按张量记录真实位宽和 scale 形状。全局 `linear_bits` 只能表示用户请求的策略，不能作为每个权重张量的唯一解释来源。
7. 精度策略应由一个公共函数定义，并由 NumPy、CModel、导出器和原生 Runtime 共同使用或按包内记录执行，避免软件组件之间出现不一致。
8. 每次 CModel 调用都与独立 INT32 点积比较，可以把整数计算错误与深层网络误差分开，显著缩短定位时间。
9. 先恢复数值正确性，再压缩调用次数和 Host 开销。把多个变化同时加入，会使错误来源无法区分。

## 11. W4A4 实用性与 PE 叶乘法器决策

项目内已有结果只能否定“未经校准的全层统一 W4A4”，不能否定 W4A4 数据通路本身：

- 全层 W4A4 使用整 K 单 scale 时 logits cosine 为 -0.341887；将 K group 从 256 缩小到
  2 仍未恢复首 token，说明直接把 activation 压到 INT4 不适合作为默认部署策略。
- 按层选择后，Attention Q/K/V/O 与 LM Head 使用 W4A4、SwiGLU MLP 保留 W8A8，曾恢复
  正确首 token。这证明至少存在可工作的混合使用范围，但单 token 证据不足以批准长对话发布。
- 公开研究同样表明 W4A4 不是天然不可用，但通常依赖细粒度分组、动态 activation scale、
  离群通道高精度保留、旋转或量化感知优化。Atom、QuaRot、SpinQuant 和 LO-BCQ 均报告了
  可用的 W4A4 结果；QServe 则选择 W4A8KV4，代表更容易工程化的精度/吞吐折中。

因此第一版 release 的 Matrix 默认路径确定为 **W4A8**，W4A4 仅在模型级校准和完整多轮
token gate 通过后按算子启用。当前不把 `npu_matrix_base_mul4` 从 4×4 改为 4×8：每个 PE
的 4×4 叶乘法器已经被 W4A4、W4A8、INT8 和 INT16 共用，W4A8 会在现有网络中把 INT8
activation 拆成两个 nibble 与 INT4 weight 相乘，并不存在一套只服务 W4A4 的独立乘法阵列。
同数量 4×8 叶单元通常增加部分积逻辑；为控制面积而减少叶单元数量又会降低 W4A4 峰值并
要求重做 INT8/INT16 组合网络，不能仅凭接口看起来更直接就认定面积更小。

只有候选 4×8 实现同时满足以下条件，才重新讨论替换：

1. 保持当前 W4A8、INT8、INT16 的每周期有效 MAC 吞吐和指令 ABI；
2. Direct engine 在同一器件、同一约束下 LUT/FF 明确下降，且 100 MHz WNS 为正；
3. Qwen2.5 与 Qwen3.5 的三轮中文长对话、最多 1,024 个生成 token 验证表明所有可部署
   W4A4 候选均无法满足逐 token 正确性和误差门限；
4. 删除 W4A4 不会破坏其他小模型、逐元素或 packed INT4 ABI。

参考文献：

- [Understanding INT4 Quantization for Language Models（ICML 2023）](https://proceedings.mlr.press/v202/wu23k.html)
- [Atom: Low-bit Quantization for Efficient and Accurate LLM Serving](https://arxiv.org/abs/2310.19102)
- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456)
- [SpinQuant: LLM Quantization with Learned Rotations](https://arxiv.org/abs/2405.16406)
- [BCQ: Block Clustered Quantization for 4-bit W4A4 LLM Inference](https://arxiv.org/abs/2502.05376)
- [QServe: W4A8KV4 Quantization and System Co-design](https://arxiv.org/abs/2405.04532)
