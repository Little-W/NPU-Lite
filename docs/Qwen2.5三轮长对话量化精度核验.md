# Qwen2.5 三轮长对话量化精度核验

跨模型的统一数值规则、W4A4/W4A8 决策和发布验收条件见
[LLM量化推理优化.md](LLM量化推理优化.md)。本文件保留 Qwen2.5 三轮实验的原始条件与结果。

**日期：** 2026-09-10  
**模型：** Qwen2.5-0.5B-Instruct-AWQ  
**范围：** Python GPU 官方 AWQ 路径与 C++ AWQ affine CPU 参考路径；本报告不把尚未完成的 NPU 全图视为已验证。

## 1. 测试配置

三轮提示在同一聊天 session 中连续执行，不调用 `/clear`：

1. `你好，请用约300字介绍你自己，并说明你能帮助我做什么。`
2. `请结合上一轮内容，用约300字解释人工智能加速器如何提高大模型推理速度。`
3. `请总结前两轮，并给出五条NPU设计建议，每条说明原因。`

CPU 与 Python GPU 均采用 greedy argmax、`max_new_tokens=341` 和
`max_context_tokens=1024`。三个 turn 的理论生成上限为 1,023 token，小于用户规定的
1,024-token 上限；实际 Python oracle 生成 238 token，CPU 参考生成 485 token。

CPU package SHA-256：

```text
e603afe433dce12719bc055100e2ea2fabc0e411d436fdb5cb26035f07a665fd
```

## 2. 逐 token 对照结果

| 轮次 | CPU token 数 | Python GPU token 数 | 相同前缀 | 结果 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 61 | 61 | 61 | 完全一致，均正常输出 `<|im_end|>` |
| 2 | 83 | 83 | 83 | 完全一致，证明两条路径在该长度前保持相同 history |
| 3 | 341 | 94 | 4 | 第 5 个生成 token 开始分歧；CPU 达到上限，GPU 正常终止 |

第三轮首个分歧为：

```text
turn=3, generated_index=4
CPU token_id=99461
Python GPU token_id=20412
```

由于前两轮和第三轮前四个 token 完全一致，聊天模板、三轮 prompt 文本、历史拼接和第三轮
起始 KV 序列至少在分歧前保持一致。现有证据仍不能把根因限定为某一个算子；可能来源包括
W4A8 activation 重量化、RMSNorm/Softmax/RoPE 数值近似、KV 保存精度或很接近的 top-2
logit 被整数误差翻转。必须在该位置保存两条路径的 logits margin 和逐层检查点后才能定责。

复核 top-k 后，第三轮 index 4 的单点差异按用户确认作为 **批准的近似并列分支**：20412
（“是”）和 99461（“已经”）都可接受。tie 前位置仍须严格一致；走 99461 后不再要求逐 token
复现已经改变上下文的 Python 分支，但必须正常产生 stop token、保留完整 trace，并通过语义、
乱码和错误检查。当前 CPU 记录达到 341-token 上限而没有正常 stop，因此这份既有 trace 本身
仍未通过完整会话门禁，不能直接作为 SoC 成功证据。

### 2.1 首个分歧的 top-k 复核

CPU 与 Python 增加只读的 `QWEN_CHAT_LOGITS_TOPK=5` 诊断后，第三轮首个分歧位置的结果为：

| 后端 | token 20412 logit | token 99461 logit | 两者差值 | 选择结果 |
| --- | ---: | ---: | ---: | ---: |
| Python GPU FP16 | 18.6875 | 18.6875 | 0 | 20412 |
| C++ AWQ affine CPU | 18.6906796 | 18.6939945 | 0.0033149 | 99461 |

Python 的两个候选在模型输出 FP16 精度下完全同值，`argmax` 按最小索引选择 20412；CPU 参考
实现保留 FP32 激活并使用双精度局部累加，微小的计算次序差使 99461 高出 0.0033149。该证据
说明第三轮分歧是确定性 token 门槛失败，但尚不能归因于静态 W4A8 精度下降。当前静态 W4A8
标定文件只覆盖一次“你好”前向，这仍是独立风险；它不参与 AWQ affine CPU 参考执行，不能
用于解释这次 CPU/Python 分歧。

曾尝试只在 CPU 最终 `argmax` 前把 FP32 logits 转成 FP16。该方法在第一轮 index 15 就把
CPU 的 18.6790886/18.6696854 合并成同一个 FP16 值并错误选择 token 35946，而 Python 此处
仍选择 token 73670。因此该候选已判负并回退。后续只能对齐完整前向的运算精度和算子次序，
不能靠最终输出舍入修补。

## 3. 可复核日志

| 文件 | SHA-256 | 用途 |
| --- | --- | --- |
| `.work/logs/qwen25_cpu_three_turn_1023_trace_20260910.log` | `57bc9962a0f2c39d873b1d7c9c74e393a366a0b8ed5e3cb177bddf7b203e0d0c` | CPU 逐 token trace |
| `.work/logs/qwen25_python_gpu_three_turn_1023_trace_20260910.log` | `2f3e651838f4f64d54ed85aa82648c02c4840e5d5b4b7b430c1070d60146f0d3` | Python GPU AWQ oracle trace |
| `.work/logs/qwen25_cpu_three_turn_topk5_20260910.log` | `62cb26439a6c67faf27721611f1ab5eff0e73a36b6009d9b36451bd6a43ff878` | CPU 首分歧 top-5 诊断；取得所需位置后停止 |
| `.work/logs/qwen25_python_gpu_three_turn_topk5_20260910.log` | `2eee485e70a794692db2f0f557bda1b156d98c801498ef81d800e3521c9bbbfb` | Python GPU 完整三轮 top-5 诊断 |
| `.work/logs/qwen25_cpu_vs_python_three_turn_1023_20260910.json` | 运行时生成 | 每轮长度和首个分歧摘要 |
| `.work/logs/qwen25_sampling_20260910_200458/python_awq_greedy_verified.log` | `03699dbbd9bde8c2d581fd9af0fb48d8932bf50b7e8b044bd0719fd2d57c6fc1` | 相同长问题的 Python AWQ greedy 复读对照 |
| `.work/logs/qwen25_sampling_20260910_200458/cpu_awq_official_sampling_verified.log` | `4d65c92cd7c07c48c7abd91eb1cd3e958ad5eedc618971ab4a6817fb9670afb0` | CPU 官方采样参数回归 |
| `.work/logs/qwen25_sampling_20260910_200458/python_awq_official_sampling_verified.log` | `36a64a509d9972925333d12a860182eae1a70093c0a49f834a22ffc7d7ee5902` | Python GPU 官方采样参数回归 |

日志是本机运行制品，不进入 Git。长期回归需要把 Python token IDs、prompt delta IDs、模型与
tokenizer hash 固化成测试 contract；contract 必须限制三轮生成 token 总数不超过 1,024，
并拒绝 activation-staged package。

## 4. 下一步定位与验收

1. 用官方 Python AWQ 路径固化三轮 token contract，并保存第三轮 index 3/4 的 top-k logits
   及 top-1/top-2 margin。
2. 在 CPU 路径对相同绝对 position 保存每层 RMSNorm、Q/K/V、RoPE、Attention output、
   residual、MLP 和最终 logits；先找首个超出误差门限的层，再修改量化策略。
3. 分别 A/B W4A8 activation group、敏感层 INT16、KV INT16/INT8 和 Softmax/RMS 参数；禁止
   通过修改采样规则掩盖 logits 错误。
4. Q25FUL1 producer 覆盖完整 24 层后，CModel 与 SoC 使用同一 contract 逐 token 比较；
   同时记录上下文长度、每 token 周期、DDR/KV 流量和 PE 利用率，验证 KV 增长造成的性能下降。
5. 最终 release 要求三轮 token 全部通过、总生成量不超过 1,024，并单独报告达到上限而截断
   与模型正常输出 `<|im_end|>` 的差别。

## 5. 交互式长文本复读复核

严格数值门禁使用 greedy，而面向用户的交互终端应采用 checkpoint 自带生成策略。对“详细
介绍人工智能的发展历程，300字”的相同 512-token 输入，Python GPU 原生 AWQ greedy 与旧
CPU reference 都出现重复句式并达到长度上限；这排除了 CPU KV cache 独有故障。改用
temperature 0.7、top-p 0.8、top-k 20、repetition penalty 1.1 后，CPU 与 Python 都生成完整
多段中文并正常停止。日志位于 `.work/logs/qwen25_sampling_20260910_200458/`。

该采样结果用于交互质量门禁，不替代上述 greedy logits/逐层数值门禁。greedy 固定 oracle
只保留作确定性的数值定位；发布用 CModel/SoC 三轮对话采用 checkpoint 的正式采样参数，并
由 NPU token-selection 路径完成。每轮必须保存实际解码原文，检查问题相关性、上下文承接、
异常复读、UTF-8 和正常 stop token；不要求与浮点路径逐 token 完全一致。

## 6. CModel 逐轮语义门禁

`qwen25_full_session_validation.py` 已把语义检查提升为所有三轮的必选项，而不是仅在第三轮
批准的近似并列分支上触发。每轮 trace 需要同时提供 `generated_token_ids`、`decoded_text`、
`termination_reason=stop_token` 和结构化 `semantic_validation`。后者必须确认：

1. 输出不是乱码或错误文本；
2. 没有异常复读；
3. 回答与本轮提示相关；
4. 后续轮次正确承接之前的上下文。

门禁会拒绝空文字、Unicode 替换字符、非法控制字符、达到上限却没有 stop token，以及语义
检查未通过的结果。通过结果返回三轮实际解码文字，后续 CModel 性能日志必须保留这些字段，
才能同时审查计算正确性、吞吐和中文语义质量。
