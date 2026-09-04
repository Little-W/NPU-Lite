# Qwen3-0.6B INT8 推理测试

该测试执行 Qwen3-0.6B 的一次 next-token 推理，并使用实际模型配置、权重和词表。线性层沿 K 轴分成 32 元素整数转换组；每组输入激活按对称 per-tensor scale 转换为 INT8，模型权重按输出通道分别使用对称 scale 转换为 INT8。TVM Relax 自动划分每种静态分组 MatMul，后端再把同一线性层的分组合并为一个静态 NPU 程序；模型编译器生成分块命令，C11 驱动将命令提交给 CModel。Matrix 输出为 INT32，Host 按当前组输入 scale 与各输出通道权重 scale 的乘积恢复为 FP32，再对各 K 组求和，供后续不在 NPU 指令集内的步骤使用。

Host 负责 tokenizer、Embedding Gather、RMSNorm、RoPE、因果 Attention、KV Head 复用、采样和词表分块。Qwen3-0.6B 的隐藏宽度为 1024，超过单条 NORM 的 256 元素上限，因此该测试不得把 RMSNorm 标记为 NPU 任务。词表投影按列分块，使每个权重窗口均落在 24-bit 区域内。单次 next-token 测试采用静态 Prefill 计算；终端对话进程在每轮内保存各 Decoder Layer 的 K/V 张量，用于后续 token 的增量解码。

## 纯 C++ 终端对话

终端程序不在运行时启动 Python，也不读取 Hugging Face checkpoint、Safetensors 或 tokenizer JSON。开发主机必须先生成固定格式部署包：

```bash
make qwen3-deploy-package \
  QWEN3_MODEL=/path/to/Qwen3-0.6B \
  QWEN3_PACKAGE=/path/to/qwen3.npu
```

该离线步骤使用开发主机上的 Python 环境，把模型配置、tokenizer、预排的 INT8 线性层权重、scale 和静态 NPU 命令模板写入一个包。生成结果可以复制到目标设备，不再依赖 Python、TVM、Transformers 或 Safetensors。

构建并启动交互式终端：

```bash
make qwen3-chat-build
make qwen3-chat \
  QWEN3_PACKAGE=/path/to/qwen3.npu \
  QWEN3_CHAT_ARGS='--backend cpu --max-new-tokens 8 --max-context-tokens 64'
```

程序启动后可直接输入中文或英文消息。`/clear` 清除聊天历史和 KV Cache，`/help` 显示命令，`/exit` 或 Ctrl-D 退出。模型包、tokenizer、NPU 命令模板和各层 KV Cache 在多轮输入之间保持打开。

终端默认使用 C++ CPU INT8 参考后端，并在每轮最多生成 8 个 token。使用 C11 驱动和 CModel 执行 NPU 命令时可运行：

```bash
make qwen3-chat \
  QWEN3_PACKAGE=/path/to/qwen3.npu \
  QWEN3_CHAT_ARGS='--backend cmodel --max-new-tokens 1 --max-context-tokens 64'
```

CModel 对每个生成 token 执行完整的 NPU 线性层命令，运行时间显著长于 CPU 参考后端；输入完成后程序会先显示“正在计算首个 token”，这一阶段根据主机性能持续数分钟至十几分钟仍属于正常执行。上述命令的调用形式正确，`--max-context-tokens 16` 也可用于最小冒烟检查。日常对话应使用 `cpu` 后端，驱动与命令回归再使用 `cmodel` 后端，并把 `--max-new-tokens` 设为 1。`--max-context-tokens` 控制聊天模板长度，超过限制时优先移除最早的完整问答，当前输入自身超限则返回错误。可通过 `--system-prompt` 设置 system 消息，通过 `--enable-thinking` 使用 Qwen thinking 模板。

更完整的模型导出、算子范围、目标端集成和 SoC 移植说明见 [模型编译与部署](../../../docs/模型编译与部署.md)。

运行完整的驱动/CModel 测试：

```bash
make qwen3-int8-test
```

模型默认从 `Qwen/Qwen3-0.6B` 获取，也可使用已经下载的目录：

```bash
make qwen3-int8-test QWEN3_MODEL=/path/to/Qwen3-0.6B
```

默认输入为一个 `151643` token，并同时运行 FP32 参考路径，要求 INT8 与 FP32 的 next-token 结果一致。可通过 `QWEN3_ARGS` 传入其他参数，例如：

```bash
make qwen3-int8-test \
  QWEN3_MODEL=/path/to/Qwen3-0.6B \
  QWEN3_ARGS='--prompt "你好" --max-input-tokens 8 --compare-float'
```

只检查整数模型算法而不运行 CModel 时，可直接选择 NumPy INT32 后端：

```bash
conda run -n tf_2_18 python compiler/examples/qwen3_int8/run.py \
  --model /path/to/Qwen3-0.6B \
  --backend numpy \
  --token-ids 151643 \
  --compare-float
```

官方 GPTQ checkpoint 使用 group-wise GPTQ 参数，不等同于本 NPU 的稠密 W8A8 输入，本测试因此要求原始 dense checkpoint 并执行明确的对称 INT8 转换。完整 CModel 路径会提交 Qwen 全部线性层和分块词表投影，属于长时间测试，不纳入普通 `make test`。
