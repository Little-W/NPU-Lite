# LFM2.5-350M 部署与 W4A8 设计

## 1. 目标与量化原则

目标模型为 `LFM2.5-350M-QAD-Q4_0.gguf`，目标平台频率为 100 MHz，持续解码目标为 2 token/s。部署采用 INT8 activation 与 INT4 weight 的 W4A8 Matrix 路径；模型编译阶段完成权重解析、布局转换、地址分配、scale 参数生成和静态指令调度，裸机软件只提交编译后的 NPU 程序并处理中断或轮询。

量化选择遵循以下优先级：

1. 默认保持 LFM2.5 发布模型的原生量化格式和原生 scale，不执行隐式二次重量化。
2. 原生 Q4_0 权重只做无损的字节重排。每个 32 元素 block 的 FP16 scale 转成数值等价的 FP32 参数，交给 Complex 浮点流水使用。
3. 原生 Q6_K 张量默认保持 Q6_K。当前 W4A8 后端不能原生执行 Q6_K 时，编译器应报告缺少 native lowering，不得静默转成 Q4_0。
4. Q6_K→Q4_0 只允许通过显式实验开关启用，部署产物必须标记为 `experimental_q6_k_to_q4_0`。只有精度门禁与原生实现等价或满足既定阈值后，实验产物才能用于性能验证。
5. 如果额外量化导致回答质量、困惑度、终止 token 或思考模式异常，直接退回原生量化路径，再补充 Q6_K 硬件 lowering；不得通过放宽精度标准掩盖问题。

这一规则与 Liquid AI 的 QAD 目标一致：模型在量化约束下训练，部署应优先保留发布权重所使用的量化表示。[LFM2.5-350M 模型卡](https://huggingface.co/LiquidAI/LFM2.5-350M)、[GGUF 发布页](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF)、[Liquid AI QAD 说明](https://huggingface.co/blog/LiquidAI/qad)。

## 2. 已解析模型结构

当前验证文件：

```text
.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf
size   = 219312832 bytes
sha256 = 3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d
```

无第三方依赖的 `compiler/traditional/lfm2_gguf.py` 已解析 GGUF v3、F32、Q4_0 和 Q6_K。当前文件包含 148 个 tensor：

| GGML 类型 | Tensor 数 | 逻辑元素数 | 载荷字节数 | 默认处理 |
|---|---:|---:|---:|---|
| Q4_0 | 92 | 287309824 | 161611776 | 保留原始量化码和 block scale，重排为 W4A8 Direct B |
| Q6_K | 1 | 67108864 | 55050240 | 保留原生格式，等待 Q6_K lowering |
| F32 | 55 | 65280 | 261120 | 作为 Norm、scale 和其他编译期参数 |

模型为 16 层、hidden size 1024、FFN size 4608、16 个 attention head、8 个 KV head、词表 65536、最大 context 128K；10 层为 short convolution，6 层为 attention。架构语义以 Transformers 的 [LFM2 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py) 为准。

## 3. 原生 Q4_0 到 NPU 的映射

GGML Q4_0 每个 block 含 32 个 signed 4-bit 权重和一个 FP16 scale。量化 nibble 在文件中使用偏移码，逻辑权重为 `q-8`；同一 packed byte 的低半字节对应 block 的 0～15 位置，高半字节对应 16～31 位置。编译器把它变换为 NPU 的 K-group-major、N-tile-major Direct B：

```text
logical weight: B[K,N]
Direct group:   8 K elements
Direct N tile:  16 output channels
group bytes:    64
scale record:   16 × FP32 = 64 bytes for each (N-tile,K-block)
```

该变换不改变量化码。尾部 N lane 填零，scale 同步填 0。实现依据 llama.cpp 的 [Q4_0/Q6_K 参考代码](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) 和 [公共 block 定义](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) 校验。

Matrix 先产生 INT32 block dot，Complex 再执行：

```text
fp32_acc[n] += fp32(int32_partial[n]) * fp32(weight_block_scale[n])
```

activation scale 需要时作为第二个编译期参数乘入。不得把一个 tensor 的所有 Q4_0 block scale 合并成单个 per-channel scale；这样会改变发布模型的量化语义。

## 4. W4A8 算力与带宽预算

一个物理 PE 用两个 4×4 叶乘法器组合一个 signed 8×4 乘法，每拍完成 8 个 W4A8 MAC。16 个 PE 合计 128 MAC/cycle，在 100 MHz 下为 12.8 GMAC/s，即按一次乘法和一次加法分别计数为 25.6 GOPS。

当前模型稠密权重约需 354418688 MAC/token，其中普通 Q4_0 投影为 287309824 MAC，绑定 embedding/LM Head 为 67108864 MAC。若全部密集计算都达到 W4A8 峰值，纯计算上限约为 36.1 token/s，因此 2 token/s 的主要限制仍是 DDR 权重流量和任务调度。

若将全部稠密权重按 Q4_0 估算，权重约为 199621632 byte/token。800 MB/s 的有效 DDR 读带宽对应约 4.01 token/s 的裸权重上限；2 token/s 需要约 399.2 MB/s，即原始带宽的 49.9%。这给命令、激活、KV Cache、输出及总线竞争保留约一半带宽，但前提是每个 token 只读取一次主要权重，且 Matrix/Complex 使用 L1 双缓冲连续消费。

## 5. 原生分块执行现状与后续流水

Q4_0 的 block scale 语义要求每 32 个 K 元素形成一次独立部分和。当前已经实现 `DIRECT_GEMM.q4_block_partials`：一条 W4A8 Matrix 命令可连续覆盖最多 4096 个 K，并为每个 32-K block 写出一行 16-lane INT32 部分和。编译器的 `plan_native_q4_w4a8_linear()` 按 N tile 和不超过 4096 的 K 段生成计划，K=4608、N=17 时生成 4 个 Matrix 段；scale record 按 N-tile/K-block 顺序连续排布。后继 `COMPLEX_FP32_REDUCE_MAC` 每条连续消费最多 32 行部分和与原生 scale，并归约到同一 FP32 输出行。K=4096 的一个 N tile 从 128 条逐块 scale-MAC 降到 4 条静态命令；K=4608 的 4096+512 两段共使用 5 条归约命令。CModel 已通过 Matrix→批量 scale 归约的端到端数值门禁。

这一实现先建立原生量化正确性基线，还没有达到最终吞吐目标。RTL 的 M=1、N=13、K=65 用例为 65 总周期、9 个计算周期，计算窗口内 `pe_steady_x1000=1000`，但把每个 block 的 64B 部分和写到 L1 时会暂停 PE，命令时间利用率只有 13.8%。长 K 能摊薄任务启动开销，却不能消除逐 block 的 L1 写回开销。因此下一步采用以下流水：

1. Direct Matrix 保持单条长 K 命令和每 32-K 一组的部分和边界。
2. 已用 `COMPLEX_FP32_REDUCE_MAC` 实现多行归约并复用现有 FP32 MAC 算术流水，删除逐 block 命令开销；当前行间设置写回排空屏障以保证累加依赖。
3. Matrix 与 Complex 之间加入两块小型 ping-pong partial buffer；Matrix 处理下一个 block 时 Complex 缩放并累加上一个 block，避免每组都停机写回 L1。
4. 在不改变原生 Q4_0 舍入次序的前提下评估目标行前递或片上累加缓存，减少 `FP32_REDUCE_MAC` 行间读取旧目标的流量。
5. N tile 完成后直接连接 Requantize、RMSNorm、激活或 Argmax，避免写回 DDR 后再次装入。
6. 原生 Q6_K 路径优先覆盖绑定 embedding/LM Head：输入 embedding 可做行选择与解量化，LM Head 需要流式 Q6_K dot、scale 应用及分块 Argmax。完成前不得把实验性 Q4 权重作为精度基准。

## 6. 精度与性能门禁

每个候选部署包必须记录源 GGUF SHA256、每个 tensor 的源类型、转换方式和量化来源。精度检查至少包括：

- 与原生 GGUF Runtime 使用相同 tokenizer、prompt、采样参数和随机种子；
- 比较校准样本的逐层输出或选定 checkpoint，定位首次超差层；
- 比较验证集困惑度或固定 token 的 logit/top-k 误差；
- 验证 `<|im_end|>`、think/no-think 模板和至少一轮完整对话；
- 单独比较保留 Q6_K 与实验性 Q6_K→Q4_0 的 LM Head 结果。

性能验收使用 100 MHz SoC 周期数，不用主机仿真 wall time 代替。报告需给出 embedding、每层 Norm、QKV/卷积、Attention、O 投影、FFN、LM Head、Argmax、DMA 与 CPU glue 的周期和占比，并至少通过 RTL SoC 仿真输出一个 token。目标为持续解码不低于 2 token/s，即每个 token 不超过 50000000 个 100 MHz 周期。
