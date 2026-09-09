# Qwen2.5-0.5B-Instruct INT4 原生 NPU 部署与验证

## 目标和范围

部署目标是官方 `Qwen/Qwen2.5-0.5B-Instruct-AWQ`。原始 AWQ UINT4 权重
以不改变仿射值的方式重编码为 packed signed INT4，
保存，矩阵模板、Direct-B 面板、Complex 参数、RoPE 表和 cmd128 全部在
编译期生成。目标平台为 100 MHz NPU，端到端 decode 性能目标为 **2 token/s**，
即每 token 的 SoC 周期预算不超过 **50,000,000 cycle**。

本文的四条链必须使用同一来源 checkpoint；其中 C++/CModel/SoC 使用同一个
`.npu` 文件，避免重复量化使结果失去可比性。

| 链路 | 用途 | 数据面 | 当前验收标准 |
| --- | --- | --- | --- |
| Python GPU | 原生 BF16/FP16 语义参考与交互 | CUDA | 逐 token 文本与 stop token 正确 |
| C++ CPU | 离线 INT4 包的独立参考 | C++/OpenMP | tokenizer、包格式、Qwen2 无 Q/K norm 语义正确 |
| CModel | 原生 NPU 指令的功能和周期参考 | cmd128、DMA、Matrix、Complex | 同一 `.npu` 的 Matrix/Complex 均由 CModel 执行 |
| RV64 SoC | 最终硬件闭环 | DDR 常驻 `.npu`、NPU DMA、UART | 首 token、周期 telemetry、完整对话 |

CPU 和 GPU 路径不能作为 SoC 性能证据；CModel 周期也不能代替 RTL SoC 周期。

## Qwen2.5 原生硬件合同

Qwen2.5-0.5B 的配置是 hidden `896`、FFN `4864`、24 层、14 个 Query head、
2 个 KV head、head dimension `64`。它是 `model_type=qwen2`，与 Qwen3 的区别是
**没有** `q_norm` 和 `k_norm` 权重。通用导出器从 `config.json` 读取该标记，并将
它写入包头；运行时按包头跳过 Q/K RMSNorm，只执行 RoPE。

- 官方 AWQ 权重为 `bits=4`、`group_size=128`、`zero_point=true`、GEMM packing。
  Linear 输入使用静态校准 INT8，形成 **W4A8**；每个 K-group/per-output-channel 的
  scale 和 zero point 都必须保留。UINT4 code 与 zero point 同时减 8 后进入 signed
  INT4 PE，Matrix epilogue完成零点修正和最终重量化。
- 旧的对称 group-32 W4A4 包只保留为失败对照，不再是部署产物。它对“你好”输出
  `izi`，不得进入 CModel 或 SoC 验收。
- `4864` 宽 MLP 输出列由导出器物理分成 `4096 + 768` 两个 Direct-B 面板；同一个
  K-group 中两个面板连续存放，运行时的 N 列块地址直接定位到对应 panel。
- 4864 宽 SwiGLU 由两条 Complex 片段模板执行：`4096 + 768`。RMSNorm 只对 896 宽
  hidden state 生成模板，因此不会把错误的宽 RMSNorm 交回 CPU。
- `--npu-complex-ops` 生成 RMSNorm、残差、SwiGLU、Softmax、RoPE、FP32 MAC 与
  全词表 Argmax 的 NPU Complex 模板；旧的 `--integer-host-ops` 名称仅兼容旧脚本。

## 构建与参考验证

在仓库根目录执行。模型已在 Hugging Face 缓存时可用模型 ID；离线环境可以把
`QWEN25_MODEL` 指向本地 snapshot。

```sh
export QWEN25_MODEL=Qwen/Qwen2.5-0.5B-Instruct-AWQ

# 生成统一 INT4 原生 NPU 部署包。
make qwen25-deploy-package

# 从同一模型配置生成与模型名称无关的 NPU decode IR；后续 TVM 静态
# AOT 后端把该 IR 的 macro 降为 cmd128 和薄 C glue。
make qwen25-native-ir

# C++ CPU 包参考。交互输入 /help、/clear、/exit。
make qwen25-cpu-chat \
  QWEN25_CHAT_ARGS="--max-new-tokens 16 --max-context-tokens 256"

# 同一包的 NPU CModel 路径。
make qwen25-cmodel-chat \
  QWEN25_CHAT_ARGS="--max-new-tokens 1 --max-context-tokens 64"

# CUDA 上的原生 Transformers 参考；要求可见 CUDA GPU。
make qwen25-python-gpu \
  QWEN25_CHAT_PYTHON_ARGS="--max-new-tokens 64 --max-context-tokens 512"
```

AWQ 导出结果固定为
`.work/qwen2_5_0_5b_int4/qwen25_0_5b_awq_w4a8_native.npu`，除非通过
`QWEN25_PACKAGE=` 覆盖。`qwen25-int4-test` 是单步 CModel 回归门禁；它比完整聊天
快，但不能替代完整对话验证。

完整 CModel 首 token 的执行时间会明显长于 CPU reference。需要在后台观察实际
layer 推进时，使用以下环境变量；每个状态行均已 `flush`，可以安全地用 `tail -f`
监看重定向日志：

```sh
QWEN_NPU_LAYER_PROGRESS=1 \\
  make qwen25-cmodel-chat \\
  QWEN25_CHAT_ARGS="--max-new-tokens 1 --max-context-tokens 64" \\
  >.work/logs/qwen25_cmodel_one_token.log 2>&1
```

`QWEN_NPU_LAYER_PROGRESS` 是 host/CModel 执行进度，不是 RTL cycle 计数或 SoC
性能数据；需要精确 host 分解时，额外设 `QWEN3_PROFILE_LAYERS=1`。

在 `tf_2_18` 环境中，Python dense FP32 reference 对固定提示“你好”生成 30-token
ChatML 输入，并以 greedy argmax 得到首 token **ID 108386**、文本 **“你好”**、UTF-8
`e4bda0e5a5bd`。使用下列命令重新生成机器可读 oracle：

```sh
OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 conda run -n tf_2_18 \
  python compiler/examples/qwen3_int8/qwen_first_token_reference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --dtype float32 \
  --local-files-only --prompt '你好' \
  --output .work/qwen2_5_0_5b_int4/first_token_reference.json
```

CModel 与 SoC 均必须输出唯一一行：
`NPU_FIRST_TOKEN prompt_utf8_hex=e4bda0e5a5bd token_id=<id> token_utf8_hex=<hex> cycles=<n>`。
使用 `compiler/tvm_backend/first_token_contract.py` 同时硬比较 prompt、token ID、解码字节，
并可用 `--max-cycles 50000000` 验证 2 token/s decode 周期预算。只输出任意 token、只比较
logits shape、或文本碰巧相同但 token ID 不同，均不算首 token 通过。

当前对称分组 W4A4 包的 CPU reference 输出 `izi`，与上述 oracle 不一致，
因此该量化导出不通过质量门禁，也不得进入 SoC 性能验收。后续策略应以该原生输出、
首 token ID 和 logits 误差为硬比较项，使用官方 AWQ/校准 W4A8；不可把 W4A4 的
算力或 CModel 完成当作模型正确性。

通用 LLM 前端已把 AWQ 配置规范化为标准仿射量化合同：
`real=scale*(q-zero_point)`，明确权重/激活 storage dtype、scale dtype、量化轴、
group size、RNE 和饱和策略，并指定 `requant_owner=matrix`。当前后续门禁是将该合同
用于完整官方 checkpoint 导出。Direct Matrix RTL/CModel 已经完成 `MQR1` 参数读取、
非对称 zero-point correction、32 路并行 epilogue 和 packed 写回，并验证不同 scale
K-group 的后量化续算；这些局部回归仍不能替代完整 AWQ `.npu` 的 logits、首 token
与 SoC 验收，因此目前不能宣称 AWQ CModel/SoC 首 token 已通过。

## 2 token/s 的可检验预算

INT4 权重的理想下界约为 250 MB/token。2 token/s 要求有效 DDR 读取吞吐至少约
500 MB/s；100 MHz、64-bit AXI 的理论峰值为 800 MB/s，因而必须保持至少 62.5%
有效读取利用率，且不能重复回读同一权重 panel。此预算还没有包含 KV、激活和控制
开销，实际导出/SoC telemetry 需要同时满足：

- 权重仅从 DDR 读取一次并由 Matrix K/N 分块复用；scale 与下一块 weight DMA 预取。
- `MQR1` 常驻 DDR，以两个或更多 192-byte L1 slot 做静态 DMA ping-pong；Event 保证
  参数记录在对应 Matrix 消费完成前不被覆盖，CPU 不参与 profile 换页。
- Matrix 结果在 L1 直接交给 Complex，禁止 CPU 搬运中间激活。
- NPU DMA、Matrix、Complex 以 Event 连接，减少命令级串行等待。
- CPU 每 token 只写输入 token、读取 Argmax token 并 UART 输出；不得参与 tensor
  copy、RMSNorm、RoPE、Softmax 或 SwiGLU。

后续 SoC 测试会在每个 token 输出 `soc_cycles`、DMA 读字节、DMA/Matrix/Complex
active cycle 与 overlap cycle。仅当完整 decode 小于 50M cycle，且 UART token 与
GPU/CPU 参考一致时，才能声明达到此目标。

## SoC 接入顺序

SoC 端将由编译器为该 `.npu` 生成静态 RV64 runner 和 DDR layout：权重与 cmd128
常驻 DDR，程序通过 NPU Program Sequencer 启动；Complex 和 Matrix 的依赖使用 Event，
而非每层 CPU 轮询。完成后将增加 `qwen25` 独立 app 与 Verilator/VCS target，并按以下
顺序验收：包/header 解析 → 首个 Matrix+Complex → 首 token → 多 token 对话。

当前已有的 Qwen3 SoC 模板只能证明旧 Qwen3 的局部指令路径，不能作为 Qwen2.5
SoC 验证结果。
