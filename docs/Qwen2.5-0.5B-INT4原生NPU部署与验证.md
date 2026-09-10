# Qwen2.5-0.5B-Instruct INT4 原生 NPU 部署与验证

## 目标、模型和验收边界

部署模型为官方 `Qwen/Qwen2.5-0.5B-Instruct-AWQ`。Linear 保留官方 affine AWQ
的 `bits=4`、`group_size=128` 和非对称 zero point，activation 使用编译期校准的
INT8，形成 W4A8。tied LM Head 在编译期从 FP16 权重转换为对称 W4A8。运行时不读取
dense FP32 模型，也不动态计算量化 scale。

历史 staged 首 token 门禁覆盖 **24 层共 168 个 Decoder Linear 和 W4A8 LM Head**。这些
Linear 的 DMA、Matrix、分组重量化和最终全词表 ARGMAX 均由 NPU CModel 或真实 RTL
SoC 执行。Embedding、RMSNorm、RoPE、Attention/Softmax、SwiGLU、残差和 KV cache
尚未并入这一静态图；验证包使用官方 PyTorch AWQ oracle 在指定 prompt 位置捕获这些
节点提供给各 Linear 的 INT8 输入。因此 staged 包只能作为 Linear 数据面和控制通路
微基准，不能作为完整 token、完整模型算子硬件化或多 token 对话闭环的性能结论。

正式 producer 已能编译 24 层、169 个 Linear、436 个 segment、最终 RMSNorm、LM Head
和流式 Argmax 的完整指令拓扑，共 92,641 条 cmd128。它当前仍在
`layer_1_input_rmsnorm_static_parameters` fail-closed；完成剩余层参数记录、RoPE/KV
常量和地址窗口重排并通过数值验证后，才能生成 `Q25FUL1` SoC 包。

面向用户的完整对话不使用 greedy。正式 Q25FUL1 还必须实现发布参数
`temperature=0.7、top_p=0.8、top_k=20、repetition_penalty=1.1、seed=42`。规划的
分工是 Complex 流式输出 top-20，RV64 只对 160-byte 候选表执行定点 top-p/随机选择；
同时 NPU 预取下一 token 的权重、常量和命令。当前 Argmax 只用于首 token 数值定位，
不能作为正式对话终端验收。

输入固定为“你好”。同一 checkpoint 的 oracle 首 token 为 `108386`，解码文本也是
“你好”。验收同时比较 token ID，并执行两个独立周期门禁：

| 链路 | 周期门槛（100 MHz） | 吞吐门槛 |
| --- | ---: | ---: |
| CModel 完整数值 token | `<= 37,037,037` | `>= 2.7 token/s` |
| RV64 RTL SoC 完整三轮 generation 平均 | `<= 47,619,047/token` | `>= 2.1 token/s` |

## 硬件与指令合同

Qwen2.5-0.5B 的 hidden size 为 896，FFN 为 4864，包含 24 层、14 个 Query head、
2 个 KV head，head dimension 为 64。模型类型是 `qwen2`，没有 Qwen3 的 Q/K
RMSNorm 权重。

- 每字节保存两个 INT4 code。Matrix 读取 INT8 activation 和 packed INT4 weight。
- 每条 grouped Matrix 指令连续处理 2～10 个 K=128 AWQ group；每组使用独立的
  192-byte MQR1 profile，保持官方 per-group/per-output-channel scale 和 zero point。
- Matrix epilogue 在同一数据通路完成 zero-point correction、RNE、饱和及 INT8 写回。
  一次 grouped 指令只在最后一个 AWQ group 写出，避免中间 INT8 回写和重新量化。
- 编译器把相邻权重 tile 放入双 L1 窗口，并以 Event 连接 DMA 和 Matrix，使下一 tile
  的权重读取与当前 tile 计算重叠。
- LM Head 的 INT8 logits 保持 Matrix compact-C 布局。Complex `ARGMAX` 的
  `matrix_tiled_c` 标志按 `base + floor(i/16)*64 + i%16` 读取逻辑元素，避免先用 DMA
  把 151,936 个 logit 重新打包。
- 436 个 Linear segment 之间不做 NPU soft reset。Program Sequencer 清理当前程序，
  scheduler event table 使用独立 clear；命令完成与 abort 同拍以及重复 completion 均有
  RTL 回归覆盖。

当前 v7 composition 内容 SHA-256 是
`e84c70617cc59023ca0c81aba4b3c8909eaf80761a24d03d86f5aae784337b94`，包含
169 个 Linear、436 个 segment、32,536 条 Matrix 指令和总计 84,397 条 NPU 指令。

## 构建与 CModel staged 首 token

在仓库根目录执行：

```sh
export QWEN25_AWQ_CHECKPOINT=$PWD/.work/models/qwen25_awq
export QWEN25_TOKENIZER=$PWD/.work/models/qwen25_tokenizer

# 首次准备 tokenizer；不会下载权重到 tokenizer-only 目录。
PYTHONPATH=$PWD python3 -m compiler.tvm_backend.qwen25_tokenizer \
  --download-to "$QWEN25_TOKENIZER"

# 生成 v5 grouped-requant composition。
make qwen25-deploy-package

# 运行历史 staged CModel 首 token；该入口不属于完整模型验收。
make qwen25-cmodel-first-token
```

2026-09-10 对当前实现的实测结果：

```text
actual_token_id=108386
oracle_token_id=108386
cmodel_segments=436
cmodel_commands=84397
cmodel_cycles=39635221
staged_simulated_token_s_at_100mhz=2.5230085131
```

CModel 读取 280,986,240 byte，DMA active 为 39,630,006 cycle，Matrix MAC active
为 130,144 cycle。周期模型用于检查指令和存储调度预算，不替代 RTL SoC 结果。

## 构建与运行 RTL SoC staged 首 token

以下目标先重跑 CModel、导出与 composition SHA 绑定的 activation bundle，再生成连续
DDR package。随后编译 RV64 裸机程序和 Verilator SoC，周期达到 50M 时自动失败：

```sh
# 只生成 SoC staged package。
make qwen25-soc-staged-package

# 生成 package、构建整 SoC 并完成 token 验证。
make qwen25-soc-first-token
```

也可在 package 已存在时单独重跑 SoC：

```sh
make -C soc sim-qwen25-staged \
  NPU_SOC_QWEN25_PACKAGE=$PWD/.work/qwen2_5_0_5b_int4/qwen25_soc_staged_token_v7.bin \
  QWEN25_STAGED_MAX_CYCLES=50000000
```

当前 package 包含 436 个 Linear 程序和 3 个 NPU ARGMAX 程序。RV64 CPU 只配置每段
的地址根、启动/等待 Program Sequencer，并在最终 ARGMAX 完成后从 L1 读取一个 token；
CPU 不扫描词表、不搬运 activation/weight tensor，也不执行浮点算子。

2026-09-10 staged Verilator SoC 实测输出：

```text
SOC_QWEN25_STAGED_TOKEN token_id=108386 expected=108386 cycles=49660750
SOC_QWEN25_STAGED_PASS
VERILATOR_SOC_QWEN25_STAGED_PASS sim_cycles=49672790
```

应用观测的 49,660,750 cycle 对应 **2.0136627 token/s@100 MHz**。该历史数据不通过
当前完整三轮 2.1 token/s 门槛。测试台完成周期为 49,672,790。最终 telemetry 为 DMA 完成 51,861 项、Matrix
完成 32,536 项、Complex 完成 594 项；NPU session active 为 48,823,879 cycle，
占测试台周期 98.29%，任一 NPU 引擎 active 为 47,691,466 cycle，占 96.01%。
Matrix L1 stall 为 0。

## 参考路径与后续验收

Python GPU 与 C++ CPU 必须使用同一 AWQ checkpoint。交互式终端默认读取该 checkpoint
配套 `generation_config.json` 的发布参数：`temperature=0.7`、`top_p=0.8`、`top_k=20`、
`repetition_penalty=1.1`，并以 seed 42 保证单后端回归可复现。对“你好”的 greedy 前 8 token
参考为 `[108386, 6313, 112169, 102804, 47874, 1773, 109194, 87026]`，文本开头为
“你好！很高兴为您服务。请问您”。严格 token 对齐时须显式关闭采样：

```sh
make qwen25-awq-cpu-package
make qwen25-cpu-chat \
  QWEN25_SAMPLING_ARGS="--greedy" \
  QWEN25_CHAT_ARGS="--max-new-tokens 16 --max-context-tokens 256"

make qwen25-python-gpu \
  QWEN25_SAMPLING_ARGS="--greedy" \
  QWEN25_CHAT_PYTHON_ARGS="--max-new-tokens 64 --max-context-tokens 512"
```

`qwen25-cpu-chat` 只读取 `QWEN25_CHAT_ARGS`。`QWEN3_CHAT_ARGS` 只用于 `qwen3-chat`，传给
Qwen2.5 目标时 Makefile 会报错并提示正确变量名，避免静默回退到 1-token/64-context 默认值。
Qwen2.5-0.5B-Instruct 没有 Qwen3 的 `<think>`/`</think>` 模板，`--enable-thinking` 不能为
该模型增加思考模式。512-token、4096-context 的 CPU 对话命令为：

```sh
make qwen25-cpu-chat \
  QWEN25_CHAT_ARGS="--max-new-tokens 512 --max-context-tokens 4096"
```

上述长对话命令会保留官方采样参数。`QWEN25_SAMPLING_ARGS` 与长度参数分开，因此覆盖
`QWEN25_CHAT_ARGS` 不会再意外退化为 greedy。若要调试确定性 CModel/SoC token，使用
`QWEN25_SAMPLING_ARGS="--greedy"`；交互质量测试与严格 token 数值门禁必须分别记录，不能
混用同一结论。

对“详细介绍人工智能的发展历程，300字”的 512-token 回归中，Python AWQ greedy 明显重复
“人工智能开始应用于计算机领域……”直到达到上限；CPU 的旧行为相同。启用 checkpoint
参数后，CPU 和 Python 均生成五段完整中文并正常停止，没有重复循环。证据位于
`.work/logs/qwen25_sampling_20260910_200458/`。

完整三轮测试只接受 `Q25FUL1` 包，要求三轮共享同一 KV session、CPU 不执行 tensor math、
DDR 时序模型开启，并同时出现裸机与 Verilator 的 FULL PASS 标志。运行完成后生成正式
性能报告：

```sh
make -C soc qwen25-full-report \
  QWEN25_FULL_LOG=.work/logs/qwen25_soc_full_three_turn.log
```

报告分别统计 prompt prefill、首 token program、后续稳态 decode 和包含 prefill 的端到端
速度。当前尚无可运行的全图 `Q25FUL1`，因此 staged 的 2.177302 token/s 也不能登记为正式
SoC 性能。
