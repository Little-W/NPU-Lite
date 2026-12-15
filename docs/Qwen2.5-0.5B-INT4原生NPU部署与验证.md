# Qwen2.5-0.5B INT4 原生 NPU 部署与验证

## 1. 模型与数值参数

模型来源为 `Qwen/Qwen2.5-0.5B-Instruct-AWQ`，Decoder 保持 group-128 affine W4，激活采用逐 token 动态 A8。高精度 embedding 派生的 tied LM Head 单独进行逐输出通道 W4 量化。量化参数、公共指数宽累加、输出舍入和 bias 顺序见 [LLM量化推理精度优化方法](LLM量化推理精度优化方法.md)。

原生 compositor 新导出的 LM Head 默认保留 INT16 logits，使用与 CPU INT16 profile 相同的
`s16=float32(s8×127/32767)`；每输出列的权重尺度继续独立编码。ARGMAX 直接读取 Matrix
compact-C 的 INT16 有效列，跳过 padding，不增加 CPU 张量处理。兼容导出可设置
`QWEN25_LM_HEAD_OUTPUT_DTYPE=int8`，或给 compositor 传 `--lm-head-output-dtype int8`。
旧包按其 manifest 的输出 dtype 执行，不会因软件升级自动变成 INT16；完整包需重新导出。
该调整只提高出口分辨率，不能代替长对话语义验收，也不消除旧 Direct 分组路径内部的独立舍入。
设计与兼容边界见 [LM Head 高精度输出](LMHead逐列尺度与高精度输出设计.md)。

CPU 量化参考与 CModel/RTL 必须使用相同数值参数。Python AWQ 浮点算子参考用于确认模型能力及追加整数运算误差；它不等于未经 AWQ 量化的原始模型。模型不使用 Qwen3 的 thinking 模板。

## 2. CPU 与 Python 对话

在仓库根目录执行。长度参数与采样参数分开设置：

```sh
make qwen25-cpu-chat \
  QWEN25_CHAT_ARGS='--max-new-tokens 512 --max-context-tokens 32768'

make qwen25-cpu-float-chat \
  QWEN25_FLOAT_CHAT_ARGS='--max-new-tokens 512 --max-context-tokens 32768'

make qwen25-python-gpu \
  QWEN25_CHAT_PYTHON_ARGS='--max-new-tokens 512 --max-context-tokens 32768'
```

CPU 包由 `QWEN25_PACKAGE` 指定；Python 权重与 tokenizer 路径分别由 Makefile 的 checkpoint/tokenizer 参数指定。`QWEN25_CHAT_ARGS` 不使用 `QWEN3_CHAT_ARGS`。正式对话保留 `QWEN25_SAMPLING_ARGS` 的采样设置，greedy 仅用于确定性数值诊断。命令的成功启动不构成长历史质量通过。

## 3. CModel 对话

```sh
make qwen25-cmodel-chat \
  QWEN25_CMODEL_CHAT_ARGS='--max-new-tokens 512 --max-context-tokens 32768'
```

此目标使用 `QWEN25_MQR4_PACKAGE`，与 CPU 的 `QWEN25_PACKAGE` 参数名不同。必须检查两包的数值参数及 composition 对应关系，不因标签相同假定全部算子执行相同。CModel 对话按 token 连续输出，并保留 KV；完整静态程序与 CPU 控制的逐 Linear CModel 调用分开评估。

## 4. 可复用 32K SoC 部署包

```sh
make qwen25-static-reusable-package \
  QWEN25_STATIC_KV_CAPACITY=32768

make qwen25-soc-chat \
  QWEN25_SOC_CHAT_CONTEXT_TOKENS=32768 \
  QWEN25_SOC_CHAT_ARGS='--max-new-tokens 512 --max-context-tokens 32768'
```

默认部署包为 `.work/qwen2_5_0_5b_int4/qwen25_static_full_q25ful2_32k/qwen25_static_full_q25ful2.bin`。使用已有包时显式传入 `QWEN25_SOC_CHAT_PACKAGE=/absolute/path/model.bin`。一个孤立 position 的 numeric 包或重复 position-0 的测试镜像不能运行真实 ChatML 多轮会话。

SoC 前端先检查包容量、可复用程序与 RTL，再构建仿真器。终端输入作为模拟 UART 输入，逐 token 接收 UART 文字；默认原始日志由 `QWEN25_SOC_CHAT_LOG` 指定。完整对话使用真实 prefill 和持久 KV，不预置固定提示的 KV 来替代真实环境。

## 5. 正确性与性能检查

固定历史检查比较同一输入位置、相同 KV、组部分和、尺度、输出和 logits。完整质量检查使用中文三轮输入，逐轮检查记忆、事实干扰、主题承接与自然停止。实际生成量与上限分别记录，32K 配置测试与实际占满 32K 测试分别记录。

SoC 测试启用 DDR timing，统计结束点为完整文字在 UART 输出结束的周期。prefill、首字延迟、稳态 decode 与完整会话时间分别报告。历史 staged Linear 图、单位置图和算子微基准不能替代完整对话验收。

实验与历史命令保存在 [部署与验证历史记录](logs/Qwen2.5原生NPU部署与验证历史记录.md)，实测结果汇总在 [量化精度方法报告](LLM量化推理精度优化方法.md)。
