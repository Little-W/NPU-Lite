# Qwen3-0.6B INT8 推理测试

该测试执行 Qwen3-0.6B 的一次 next-token 推理，并使用实际模型配置、权重和词表。线性层沿 K 轴分成 32 元素整数转换组；每组输入激活按对称 per-tensor scale 转换为 INT8，模型权重按输出通道分别使用对称 scale 转换为 INT8。TVM Relax 自动划分每种静态分组 MatMul，后端再把同一线性层的分组合并为一个静态 NPU 程序；模型编译器生成分块命令，C11 驱动将命令提交给 CModel。Matrix 输出为 INT32，Host 按当前组输入 scale 与各输出通道权重 scale 的乘积恢复为 FP32，再对各 K 组求和，供后续不在 NPU 指令集内的步骤使用。

Host 负责 tokenizer、Embedding Gather、RMSNorm、RoPE、因果 Attention、KV Head 复用、采样和词表分块。Qwen3-0.6B 的隐藏宽度为 1024，超过单条 NORM 的 256 元素上限，因此该测试不得把 RMSNorm 标记为 NPU 任务。词表投影按列分块，使每个权重窗口均落在 24-bit 区域内。单次 next-token 测试采用静态 Prefill 计算；终端对话进程在每轮内保存各 Decoder Layer 的 K/V 张量，用于后续 token 的增量解码。

## 两种终端对话程序

| 程序 | 运行组成 | 默认后端 | 用途 |
| --- | --- | --- | --- |
| `qwen3-chat-python` | C++ 终端、常驻 Python worker、Transformers tokenizer 和 NumPy | `numpy` | 开发主机快速对话与逐 token 输出 |
| `qwen3-chat` | 纯 C++ tokenizer、模型会话、C11 驱动和 CModel | `cmodel` | 不依赖 Python 的完整 NPU 仿真路径 |

### qwen3-chat-python

该程序恢复原有的 C++ 终端与 Python worker 结构。Python worker 在进程启动时打开原始 checkpoint 和 tokenizer，并在多轮对话之间保留模型、KV Cache 与 NumPy 后端。生成每个 token 后会立即向 C++ 终端发送增量文本。

```bash
make qwen3-chat-python \
  QWEN3_MODEL=/path/to/Qwen3-0.6B \
  QWEN3_CHAT_PYTHON_ARGS='--backend numpy --max-new-tokens 8 --max-context-tokens 64 --local-files-only'
```

该路径需要开发主机提供 Python、NumPy、Transformers 和 Safetensors，不属于目标设备的无 Python 部署程序。

### qwen3-chat

该程序不启动 Python，也不读取 Hugging Face checkpoint、Safetensors 或 tokenizer JSON。开发主机必须先生成固定格式部署包：

```bash
make qwen3-deploy-package \
  QWEN3_MODEL=/path/to/Qwen3-0.6B \
  QWEN3_PACKAGE=/path/to/qwen3.npu
```

离线步骤把模型配置、tokenizer、预排的 INT8 线性层权重、scale 和静态 NPU 命令模板写入部署包。生成结果可复制到目标设备，不再依赖 Python、TVM、Transformers 或 Safetensors。

构建并启动完整仿真路径：

```bash
make qwen3-chat-build
make qwen3-chat QWEN3_PACKAGE=/path/to/qwen3.npu
```

`qwen3-chat` 默认使用 `cmodel`、生成 1 个 token，并把上下文限制为 16 个 token。它会通过 C11 驱动提交全部 NPU 线性层命令；CModel 逐周期解释任务，因此不得用其主机耗时估计 C++ 或真实 NPU 的性能。该路径在用户提交文本后立即显示“正在计算首个 token”。

纯 C++ 程序仍保留 `--backend cpu`，用于把 Host C++ 模型计算与 CModel 仿真耗时分离：

```bash
make qwen3-chat \
  QWEN3_PACKAGE=/path/to/qwen3.npu \
  QWEN3_CHAT_ARGS='--backend cpu --max-new-tokens 8 --max-context-tokens 64'
```

两个程序均支持 `/clear`、`/help` 和 `/exit`。`--max-context-tokens` 控制聊天模板长度，`--system-prompt` 设置 system 消息，`--enable-thinking` 使用 Qwen thinking 模板。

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
