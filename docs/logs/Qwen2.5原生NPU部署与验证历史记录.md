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

正式 producer 已能为每个 position 编译 24 层、169 个 Linear、388 个 segment、RMSNorm、
RoPE、Attention/Softmax、KV、SwiGLU、残差、LM Head 和流式 Argmax 的完整指令图。
`qwen25_static_prompt_bundle.py` 将连续 position 的命令、编译期参数和同一个 persistent KV
ring 打成一组 CModel 制品；当前尚未把该制品封装为可交互的 `Q25FUL1` SoC 包。

面向用户的完整对话不使用 greedy。正式 Q25FUL1 还必须实现发布参数
`temperature=0.7、top_p=0.8、top_k=20、repetition_penalty=1.1、seed=42`。规划的
分工是 Complex 流式输出 top-20，RV64 只对 160-byte 候选表执行定点 top-p/随机选择；
同时 NPU 预取下一 token 的权重、常量和命令。当前 Argmax 只用于首 token 数值定位，
不能作为正式对话终端验收。

输入固定为“你好”。同一 checkpoint 的 oracle 首 token 为 `108386`，解码文本也是
“你好”。CModel 用于比较 token、逐层数值和调度趋势；唯一性能门禁是开启 DDR timing
的 RTL SoC 三轮 generation：

| 链路 | 周期门槛（100 MHz） | 吞吐门槛 |
| --- | ---: | ---: |
| CModel 完整数值 token | 无独立性能门槛 | 功能与数值预检 |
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

当前 v7 composition 已按 MQR2 重建，内容 SHA-256 是
`2f876290b80410b7df37537538943920e784e6d73df681a5ee51e2c87c171dee`，包含
169 个 Linear、388 个 segment、28,504 条 Matrix 指令和总计 32,613 条 segment 内指令；
完整静态图还会加入 RMSNorm、Attention、KV、SwiGLU、残差、LM Head Argmax 和事件管理指令。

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

## 完整 ChatML prompt 的 CModel 功能门禁

完整门禁使用 tokenizer 生成的 30-token ChatML “你好”前缀，逐 position 执行静态全图，
所有 position 共用一个 KV ring。2026-09-11 修复宽 residual 参数布局后，30 个位置全部完成：

```text
QWEN25_PROMPT_POSITION position=29 input=198 output=108386 \
  commands=189370 cycles=204143167 cumulative=3875843528
QWEN25_STATIC_PROMPT_CMODEL_PASS positions=30 output=108386 \
  cycles=3875843528 core_active=3875843528 \
  dma_active=3568880594 matrix_mac_active=293028480
```

最终 token `108386` 解码为“你好”，与 Python 原生路径和量化 CPU 路径的首回答 token
一致。总 prompt prefill 为 3,875,843,528 cycle；position 0 为 54,247,429 cycle，
position 29 为 204,143,167 cycle。当前图为每个 prompt position 重放完整权重流，数据用于
功能闭环与瓶颈定位，不满足 2 token/s 性能目标，也不能替代后续完整多 token 对话终端。

历史上的连续组合诊断入口使用正式采样参数并打印逐 token 文字：

```sh
make qwen25-cmodel-composition-diagnostic \
  QWEN25_CMODEL_PROMPT='你好' \
  QWEN25_CMODEL_CHAT_ARGS='--max-new-tokens 64 --max-cycles 1000000000'
```

该路径只有 Linear 进入 CModel；embedding 和非线性边界仍由 Python 浮点模型及动态量化
拼接，因此它不是与 CPU reference 同步的静态量化图，只能用于部件和周期诊断。两 token
历史冒烟结果为 `108386, 37945`，解码文字是“你好，请”；
首 token 后 decode 为 48,102,302 cycle，即 2.0789 token/s@100 MHz。由于输出在两 token
上限处截断，这只证明连续生成循环和语义开头正常。完整语义验收必须等待模型生成 stop token，
并检查最终中文回答的相关性、上下文承接和异常复读。最终 SoC 版本还需由 NPU 输出 Top-K
候选，使 RV64 不扫描完整词表。

当前静态全图的有界 CModel 对话入口为：

```sh
make qwen25-cmodel-chat \
  QWEN25_CMODEL_CHAT_ARGS='--max-new-tokens 2 --max-context-tokens 1129'
```

命令启动后进入 `你>` 交互循环，支持 `/help`、`/clear` 和 `/exit`。多轮 user/assistant
历史通过同一 ChatML 模板重新编译；单轮生成过程通过一个 persistent CModel 实例执行
完整 prefill 和后续 position，保留该轮 KV，并逐 token 解码文字。当前实现会在新一轮用户
输入后重建完整历史，因此它是数值验证终端，还不是低延迟运行时。

自动化或单轮非交互测试使用独立变量：

```sh
make qwen25-cmodel-chat \
  QWEN25_CMODEL_CHAT_PROMPT='你好' \
  QWEN25_CMODEL_CHAT_ARGS='--max-new-tokens 2 --max-context-tokens 1129'
```

静态图当前输出 Argmax，所以该入口用于量化数值与连续 KV 功能核验；
正式三轮 SoC 验收仍使用 NPU Top-K 加官方采样参数，不能用此入口的 greedy 文字评价发布质量。

当前可用的真实静态量化 CModel 性能/功能入口是 position-0 整图：

```sh
make qwen25-cmodel-static-position0
```

它生成并执行 24 层、静态非线性、KV、LM Head 与 Argmax 的同一条 NPU 指令图。该入口
不提供对话循环；其结果可用于逐层数值定位和周期分析。2026-09-11 重跑得到 output token
`49653`、49,759,702 cycle，输出镜像与既有 MQR2 基线逐 byte 一致。

SoC 逐层数值定位与连续性能执行使用两个明确入口：

```sh
# 携带逐层 CModel golden，逐层停机并比较 896 个 INT16 输出
make qwen25-soc-numeric-package

# 保留最终 token 校验，整条命令流只提交一次，用于 DDR timing 周期测量
make qwen25-soc-numeric-performance-package
make -C soc sim-qwen25-numeric VERILATOR_BUILD_JOBS=12
```

连续模式不包含逐层 Program clear、Event 重建、L1 检查点读取和 UART 层日志，因此只有
该模式的 `program_cycles` 可用于 2.1 token/s 门限判断。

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

五个验证层次的职责固定如下。C++ AWQ 浮点后端作为可快速运行和逐层插桩的独立基线恢复，
但不能替代与 CModel 同源的定点 CPU 金标准：

| 后端 | 数值路径 | 用途 |
| --- | --- | --- |
| Python CPU/GPU | 从当前 AWQ checkpoint 按官方 affine 参数反量化权重，随后所有模型算子均走原生浮点计算；不加入 NPU activation 定点边界 | 浮点语义基线和量化误差对照，不作为 CModel 功能金标准 |
| C++ AWQ float CPU | 同一 AWQ UINT4/zero/scale，FP16 embedding/共享 lm_head，线性层反量化且其余算子使用浮点参考语义 | 无 GPU 时快速检查模型、tokenizer 和对话语义；作为逐层数值诊断基线 |
| CPU NPU-quant simulator | 与静态 NPU 图同源的 W4A8 Linear、scale、zero point、定点乘数、累加/舍入/饱和顺序，并直接复用 CModel Complex 模板 | 快速验证量化设计能否正常对话；是 CModel 的功能/语义金标准 |
| CModel | 真实 NPU 指令、L1/DMA/Matrix/Complex 状态和周期模型 | 指令功能、硬件合同及性能验证 |
| RTL SoC | RV64、DDR 时序模型、NPU RTL 和中断/FIFO 软件栈 | 最终系统功能和 100 MHz 性能验收 |

CPU NPU-quant simulator 不再使用旧的 `qwen25_awq_cpu_reference.npu`。当前发布包名为
`qwen25_mqr4_v25_perchannel_head_release.npu`，其中 `npu.quantization.contract.v1` 表由正式
attention calibration 与 NPU composition 生成，保存 embedding、逐层 residual、Norm、
Q/K/V、Softmax、context、MLP 和最终 logits 的静态 scale。Embedding 直接保存编译期 INT8
表；Decoder Linear 使用 INT8 activation、官方 affine INT4 code/zero point、逐 group 定点
重量化和 INT16 输出边界；tied LM Head 使用每个词表输出通道独立的 group-128 scale、对称
INT4 权重和 INT8 输出。旧的 2016 列共享 scale 会压缩相近 logits 的相对分辨率，已从默认
导出和 SoC composition 中移除。CPU reference 不再用 FP16 embedding 兼任 LM Head。
运行时若 `--require-awq` 读取旧 marker 包会直接报错，防止量化配置与 CModel 静默漂移。

marker=3 包还必须包含 INT8 embedding、逐 chunk 的 INT4 LM Head 权重/scale/zero point、
25 个编译后整数模板、RoPE 定点系数，以及当前 composition SHA-256 的 160-bit 标识。CPU simulator 的 RMSNorm、
residual、INT8 SwiGLU、Softmax 与 RoPE 直接调用这些 CModel 模板；Attention QK/PV 使用与
静态 CModel 图一致的 INT16 乘法、INT32 饱和累加和定点重量化顺序。缺少模板会在加载阶段
报错，不能回退到 CPU 浮点算子。Python 后端不读取这些模板，始终保留原生 AWQ 算子路径。

CPU 首 token 参考产物同时绑定量化 `.npu` 包 SHA-256 和 composition 的
`composition_sha256`。CModel 只接受同一代 composition 产生的 CPU 结果；任一方重新导出后，
旧参考会以 `different generations` 失败，必须重跑 CPU 量化参考。CPU 快速模拟编译后的
量化数值图，CModel 执行真实指令、DMA、L1 和引擎状态机。Python 输出允许与二者使用不同
token，只用于判断量化前后的语义质量。

这里的“同步”指量化合同、权重、静态 scale/zero point、Q31 重量化和整数算子实现同源，
终端会显示 `CPU synchronized NPU quant graph + shared CModel kernels`。它不再宣称所有内部
张量天然逐 bit 相等；需要定位差异时，可用 `QWEN25_CMODEL_COMMAND_L1_DUMP_INDEX` 与
`QWEN25_CMODEL_COMMAND_L1_DUMP` 在指定命令完成后保存完整 L1，也可用
`QWEN25_CMODEL_LAYER0_L1_DUMP` 保存最终位置的 layer-0 快照。当前两 token 前缀的 Embedding
输入逐值一致，第一层 RMSNorm 只有 2/896 个 INT8 元素相差 1 LSB；完整“你好”prompt 的最终
token/text 则必须与量化 CPU 参考严格一致。

Python GPU 与 CPU simulator 仍使用同一 AWQ checkpoint，但只有 Python 使用原生 AWQ
浮点算子语义。
交互式终端默认读取 checkpoint 配套 `generation_config.json` 的发布参数：
`temperature=0.7`、`top_p=0.8`、`top_k=20`、`repetition_penalty=1.1`，并以 seed 42
保证单后端回归可复现。对“你好”的 greedy 首 token 均为 `108386`，解码为“你好”。
严格 token 对齐时须显式关闭采样：

```sh
make qwen25-awq-cpu-package
make qwen25-cpu-chat \
  QWEN25_SAMPLING_ARGS="--greedy" \
  QWEN25_CHAT_ARGS="--max-new-tokens 16 --max-context-tokens 256"

make qwen25-python-gpu \
  QWEN25_SAMPLING_ARGS="--greedy" \
  QWEN25_CHAT_PYTHON_ARGS="--max-new-tokens 64 --max-context-tokens 512"
```

恢复的 C++ 浮点算子参考路径仍只使用当前 AWQ checkpoint，不依赖已删除的 dense 模型：

```sh
# 首次或 AWQ checkpoint 更新后生成一次独立 marker=1 包
make qwen25-cpu-float-package

# 交互式运行；后续启动不会重排模型权重
make qwen25-cpu-float-chat \
  QWEN25_FLOAT_CHAT_ARGS="--max-new-tokens 512 --max-context-tokens 4096"
```

该入口显示 `CPU AWQ W4 weights + floating operators`。它用于回答“AWQ 模型本身是否可用”
和定位静态 activation 量化误差，不计入 NPU、CModel 或 SoC 性能。浮点入口会拒绝 marker=3
静态量化包；`qwen25-cpu-chat` 仍会拒绝 marker=1 浮点参考包。

运行 CModel 门禁前，Make 会先用当前同步量化 CPU 后端、当前 `.npu` 包和相同 prompt 自动
生成 greedy 首 token JSON；其中包含 token ID、实际解码文字和模型包 SHA-256。CModel 随后
读取该产物，`semantic_validation.passed` 只有在 token、文字、prompt 和 Unicode 合法性全部
通过时才为 `true`。测试其他提示时只需统一覆盖 prompt：

```sh
make qwen25-cmodel-full-token \
  QWEN25_CMODEL_PROMPT="PROMPT" \
  QWEN25_CMODEL_FIRST_TOKEN_ARGS="--device cpu"
```

2026-09-11 按当前源码重建 composition、CPU 包和 CModel runner 后，自动门禁实测输出
`108386（你好）`，量化 CPU、CModel 和 Python 三者在这个确定性首 token 上一致；CModel
完整算子周期为 49,476,934，即 2.0211438 token/s@100 MHz。
该结果通过功能和单 token 文字语义门禁，尚未通过 37,037,037-cycle 的 2.7 token/s 性能
门禁。日志为 `.work/logs/qwen25_cmodel_semantic_auto_reference_20260911.log`。

随后补齐 CPU reference 的 INT8 embedding 和 INT4 LM Head，并修复完整静态图的 AWQ
parameter/activation L1 重叠、FFN 分段输出覆盖及 LM Head 共享窗口地址。新 CPU 包 SHA-256
为 `45cd371e77eb517fffa739d973af35bc8958d77d6f36ea0ff204320ecdb96db4`。
在完整 30-token ChatML prompt 和持久 KV ring 上，CPU 与 CModel 最终均输出
`108386（你好）`；CModel 的 30 个 position 全部执行通过。该完整 prompt 验证累计
3,787,941,818 cycle，最后一个 position 为 201,213,110 cycle，属于逐 position 数值验证图，
只登记功能和文字正确，不能替代稳态 decode 性能门禁。日志为
`.work/logs/qwen25_static_full_prompt_lmstreamfix_cmodel_20260911.log` 和
`.work/logs/qwen25_static_full_prompt_lmstreamfix_semantic_20260911.log`。

2026-09-11 使用正式采样参数的实测语义结果如下。量化 CPU 输出“你好，请问什么可以帮助
您？”，Python 原生路径输出“你好！很高兴为您服务……”。两条路径措辞可以不同；验收要求
量化路径无乱码、无异常复读、能正常终止且回答与输入语义相关。严格逐 token 相等只用于
首 token、确定性算子定位及量化边界回归，不能作为整段采样对话的唯一质量标准。

进一步对齐 QK/PV 后，greedy 首 token 仍为 `108386`。3×48-token 中文回归中，CPU
simulator 已无乱码和短周期复读，但第二轮对 NPU 问题回答过于泛化，第三轮没有准确总结
前文，因此当前只证明量化路径可连续生成中文，不代表三轮语义验收通过。相同提示下 Python
原生 AWQ 路径的第二轮也缺少 NPU 细节，但第三轮总结更完整；下一阶段以两条路径的逐层
checkpoint 差异定位量化误差，不能用小模型本身的弱指令跟随掩盖数值偏移。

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
