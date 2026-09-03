# Qwen3-0.6B INT8 推理测试

该测试执行 Qwen3-0.6B 的一次 next-token 推理，并使用实际模型配置、权重和词表。线性层沿 K 轴分成 32 元素量化组；每组输入激活按对称 per-tensor scale 转换为 INT8，模型权重按输出通道分别使用对称 scale 转换为 INT8。TVM Relax 自动划分每种静态分组 MatMul，后端再把同一线性层的分组合并为一个静态 NPU 程序；模型编译器生成分块命令，C11 驱动将命令提交给 CModel。Matrix 输出为 INT32，Host 按当前组输入 scale 与各输出通道权重 scale 的乘积恢复为 FP32，再对各 K 组求和，供后续不在 NPU 指令集内的步骤使用。

Host 负责 tokenizer、Embedding Gather、RMSNorm、RoPE、因果 Attention、KV Head 复用、采样和词表分块。Qwen3-0.6B 的隐藏宽度为 1024，超过单条 NORM 的 256 元素上限，因此该测试不得把 RMSNorm 标记为 NPU 任务。词表投影按列分块，使每个权重窗口均落在 24-bit 区域内。测试采用静态 Prefill 计算，不实现 KV Cache 增量解码。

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

只检查量化模型算法而不运行 CModel 时，可直接选择 NumPy INT32 后端：

```bash
conda run -n tf_2_18 python compiler/examples/qwen3_int8/run.py \
  --model /path/to/Qwen3-0.6B \
  --backend numpy \
  --token-ids 151643 \
  --compare-float
```

官方 GPTQ checkpoint 使用 group-wise GPTQ 参数，不等同于本 NPU 的稠密 W8A8 输入，本测试因此要求未量化的 dense checkpoint 并执行明确的对称 INT8 转换。完整 CModel 路径会提交 Qwen 全部线性层和分块词表投影，属于长时间测试，不纳入普通 `make test`。
