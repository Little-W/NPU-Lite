# Qwen3-0.6B INT4/INT8 推理测试

该测试执行 Qwen3-0.6B 的一次 next-token 推理，并使用实际模型配置、权重和词表。`--linear-bits 4` 选择经过整模数值验证的混合方案：Attention 的 Q/K/V/O 与 LM Head 使用 W4A4，SwiGLU 的 gate/up/down 保留 W8A8；`--linear-bits 8` 使用全模型 W8A8。两种方案均沿 K 轴按 32 个元素分组，每个 token、每个权重输出通道和每个 K 组使用独立对称 scale。Matrix 输出为 INT32；NPU 后端使用四输入 Complex FP32MAC 完成逐组反量化与 FP32 累加，CPU 参考后端执行等价 Host 运算。未经校准的全层 W4A4 与整 K 单 scale 会产生错误首 token，因此不再作为默认部署路径。

当前 Qwen3-0.6B checkpoint 以输入 token `151643` 进行整模回归时，CModel 与 FP32 的首 token 均为 `14582`，logits 余弦相似度为 0.92338。当前 3072 列分块配置对每个 decode token 执行 11,360 次 Matrix K-group/列块调用；启用缩放累加卸载时另有同样数量的 FP32MAC 调用。由同一配置导出的部署包在纯 C++ CPU 与 driver/CModel 两个后端上，对提示“你好”均生成“你好”。

Host 负责 tokenizer、Embedding Gather、Attention 点积与加权和、KV Head 复用和词表分块。启用 `--integer-host-ops` 后，完整 RMSNorm、RoPE、残差、SwiGLU、带因果 mask 的 Softmax 和全词表 raw-binary32 Argmax 由静态 Complex 模板执行；隐藏宽度超过单条指令的 256 元素上限时，编译器生成带 PARTIAL/FINAL 语义的连续分片。词表投影按列分块，使每个权重窗口均落在 24-bit 区域内，最终 Argmax 只向 Host 返回一个 INT32 token ID。单次 next-token 测试采用静态 Prefill 计算；终端对话进程在每轮内保存各 Decoder Layer 的 K/V 张量，用于后续 token 的增量解码。

## 两种终端对话程序

| 程序 | 运行组成 | 默认后端 | 用途 |
| --- | --- | --- | --- |
| `qwen3-chat-python` | C++ 终端、常驻 Python worker、Transformers 和 PyTorch CUDA | `cuda` | GPU 加速的开发主机快速对话与逐 token 输出 |
| `qwen3-chat` | 纯 C++ tokenizer、模型会话、C11 驱动，以及可选的 CModel 或 VCS RTL | `cmodel` | 不依赖 Python 的 NPU 命令仿真与 Host 混合执行路径 |

### qwen3-chat-python

该程序使用 C++ 终端与 Python worker。Python worker 在进程启动时把原始 checkpoint 以 BF16 或 FP16 加载到 CUDA GPU，并在多轮对话之间保持模型驻留。Prefill、Attention、线性层、激活函数和增量解码均由 PyTorch CUDA 执行；KV Cache 在单轮增量解码期间复用，生成每个 token 后会立即向 C++ 终端发送增量文本。

```bash
make qwen3-chat-python \
  QWEN3_MODEL=/path/to/Qwen3-0.6B \
  QWEN3_CHAT_PYTHON_ARGS='--max-new-tokens 8 --max-context-tokens 64 --local-files-only'
```

该路径需要开发主机提供 NVIDIA CUDA GPU、可用的 PyTorch CUDA、Python、Transformers 和 Safetensors，不属于目标设备的无 Python 部署程序，也不作为 NPU W8A8 数值参考。CUDA 不可用时程序必须停止并报告错误，不得静默退回 CPU。

### qwen3-chat

该程序不启动 Python，也不读取 Hugging Face checkpoint、Safetensors 或 tokenizer JSON。开发主机必须先生成固定格式部署包：

```bash
make qwen3-deploy-package \
  QWEN3_MODEL=/path/to/Qwen3-0.6B \
  QWEN3_PACKAGE=/path/to/qwen3.npu \
  QWEN3_LINEAR_BITS=4
```

离线步骤把模型配置、tokenizer、各权重张量的 packed INT4/INT8 类型、二维 `[K组, 输出通道]` scale 和静态 NPU 命令模板写入部署包。包头记录请求的精度策略与 K 分组大小，`qwen3-chat` 无需再次指定；生成结果可复制到目标设备，不再依赖 Python、TVM、Transformers 或 Safetensors。

Prefill 默认以 64 行为一个权重复用组，并根据 1 MiB L1 容量为 K=32 的 INT4、INT8 模板共同选择安全的 16 列对齐列块；导出器同时生成 16/32/48/64 行模板。Decode 的 `M=1` 独立规划列块，物理 A 面板补齐到 16 行，只有第 0 行有效。M/N 尾块和最后一个 K 组由面板补零处理。Direct 专用的逻辑输入和输出只保留 DDR 绑定；L1 用于当前 K 组的常量 B、打包 A 和打包 C。Runtime 按原输出通道将各 K 组结果乘以对应的激活/权重 scale 后累加。更新模板需要重新导出包；旧包的 K 分组字段为零时仍按整 K 和一维 scale 读取。

构建并启动完整仿真路径：

```bash
make qwen3-chat-build
make qwen3-chat QWEN3_PACKAGE=/path/to/qwen3.npu
```

`qwen3-chat` 默认使用 `cmodel`、生成 1 个 token，并把上下文限制为 16 个 token。它会通过 C11 驱动提交全部 NPU 线性层命令；CModel 逐周期解释任务，因此不得用其主机耗时估计 C++ 或真实 NPU 的性能。生成结果按 token 立即刷新到终端。

需要用 RTL 获取 NPU 的准确周期数时，先构建 VCS 仿真器和 DPI 平台插件，再选择 `rtl_sim`：

```bash
make qwen3-chat-rtl-build
make qwen3-chat \
  QWEN3_PACKAGE=/path/to/qwen3.npu \
  QWEN3_CHAT_ARGS='--backend rtl_sim --max-new-tokens 1 --max-context-tokens 16'
```

该后端通过与 CModel 相同的 C11 驱动提交命令，由 VCS 执行完整 NPU RTL；C++ DPI 仅提供系统内存和进程间控制，不替代 NPU 的命令解析、调度或执行逻辑。VCS 启用 `+rad`、全核并行编译和增量编译，生成代码及 DPI 使用 `-O3 -march=native -flto -DNDEBUG`。每轮回答结束后，程序报告精确的 RTL 周期数，并按 100 MHz 换算 NPU 时间；Host C++ 时间会扣除等待 VCS 的墙钟时间，再乘以 500，作为目标 CPU 性能为当前机器 `1/500` 时的软件耗时估计。两部分相加得到估计端到端时间。

`VCS_JOBS` / `-j` 只控制编译并行度。运行时多线程使用 VCS FGP，须单独构建并启用：

```bash
make qwen3-chat-rtl-build QWEN3_RTL_SIM_THREADS=2
make qwen3-chat QWEN3_RTL_SIM_THREADS=2 \
  QWEN3_CHAT_ARGS='--backend rtl_sim --max-new-tokens 1 --max-context-tokens 16'
make qwen3-rtl-sim-benchmark QWEN3_RTL_SIM_THREADS=2
```

`QWEN3_RTL_SIM_THREADS=2` 请求两个 FGP 工作线程和一个主线程；4 则请求五个核心。FGP 使用独立的 `qwen3_rtl_simv_fgp` 和编译目录，插件按线程配置选择程序；显式的 `QWEN3_RTL_SIMV` 可覆盖选择。设为 0 或不设置时使用原单线程程序。VCS 通过 `single_socket_mode,num_cores` 分配核心，线程数应结合物理核心数和其他进程负载选择；`QWEN3_RTL_SIM_VERBOSE=1` 可显示 VCS 启动诊断。编译后启动的新会话才会使用新配置。

当前 i7-11800H 上，`32×1024×384` Prefill 的单线程、两个和四个 FGP 工作线程分别为 4.22、5.66、5.02 秒；`1×1024×384` Decode 分别为 24.99、32.88、40.78 秒，结果和周期均一致。上述单次矩阵测量未体现多线程加速，因此默认保留单线程；完整记录及统计范围见 [性能记录](../../../docs/performance/qwen3_rtl_sim_20260905.json)。

当前工程的 VCS 安装位于 `almalinux8` LXC 环境，插件会自动在该容器中启动 `simv`。`simv` 的标准输入与交互终端隔离，所有控制请求只通过本地 Socket 传递，因而不得改变对话前端的换行、输入回显或规范输入模式。如容器名或用户不同，可分别设置 `QWEN3_RTL_SIM_LXC_CONTAINER` 和 `QWEN3_RTL_SIM_LXC_USER`。全模型 RTL 仿真的宿主机墙钟时间可能很长；可先运行下列小规模命令测试，核对真实 RTL 写回结果与周期计数：

```bash
make qwen3-rtl-sim-test
```

仿真控制默认把参数写入、启动、轮询、结果读取放在 VCS 内连续执行，减少 Socket 往返并保持原来的 AXI 事务与 RTL 周期。设 `QWEN3_RTL_SIM_BATCH_CONTROL=0` 可运行逐寄存器控制对照。测试覆盖两种方式的数值、周期、DMA 计数一致性，以及 Direct 的 K 尾部处理。

`make qwen3-rtl-sim-benchmark` 默认测量 `32×1024×384` 的 256 列 Direct 分块。用 `QWEN3_RTL_BENCH_ARGS='--rows 32 --inner 1024 --columns 384 --column-block 0 --scalar'` 测量历史 Scalar 基线；用 `--rows 1 --inner 1024 --columns 384 --column-block 256` 测量 Decode 的 Direct 尾块路径。附加 `--legacy-control` 比较通信开销，`--output /path/report.json` 保存周期、DMA、计算占比与数值核对结果。基准只测一个矩阵，完整 token 还包含其他矩阵及 Host 操作。

`rtl_sim` 执行部署包内已经生成的 NPU 命令，不会在运行时重新划分 TVM 图。默认包只为各线性层生成 Matrix 命令。导出时使用 `--integer-host-ops` 可加入完整 RMSNorm、RoPE、残差、SwiGLU 和因果 Softmax 的整数 Complex 子图。Attention head 的 `RMSNorm → RoPE` 使用同一个静态模板，归一化中间张量只驻留 L1BUF，不经过 Host 反量化和再次量化。Softmax 预编译 16～4096 元素的二次幂模板，输入固定为 Q7.8、输出固定为 Q0.15；Runtime 选择能够容纳当前序列的最小模板，以 INT16 最小值填充未来 token，并在输出端保持 mask 为精确零。RoPE 的 cos/sin 在导出阶段按 position 生成 Q1.15 表，默认覆盖 4096 个位置，可用 `--rope-positions` 缩短；Runtime 不再计算 `pow/sin/cos`。超出静态模板或系数表范围以及读取旧包时回退到 Host。Attention 点积和 Attention 加权和当前仍保留在 Host。

纯 C++ 程序仍保留 `--backend cpu`，用于把 Host C++ 模型计算与 CModel 仿真耗时分离：

```bash
make qwen3-chat \
  QWEN3_PACKAGE=/path/to/qwen3.npu \
  QWEN3_CHAT_ARGS='--backend cpu --max-new-tokens 24 --max-context-tokens 64'
```

`--backend cmodel` 读取 v20 MQR4 包时，Linear 已按真实指令顺序执行 field 50
`DYNAMIC_A8`、field 48 的 `ACCUM/REDUCE/FINAL`，并用 DMA sign-extend 与 Complex
`FP32_MAC` 完成 `INT16 code × dynamic row scale + FP32 bias`。激活、weight/profile、
wide/shift spill、bias 和 epilogue 常量均通过 CModel DMA 命令搬运；weight/profile tile
交替装入两套 L1 bank。ACCUM 阶段把当前 tile 的 Matrix 与下一 tile 的 weight/profile DMA
同时提交给 CModel scheduler，待这一组任务完成后再复用 bank；周期统计包含全部搬运并扣除了
实际调度重叠。REDUCE、FINAL 与 epilogue 当前仍逐条提交，完整 token 的最终吞吐还需以全图
周期和输出门禁为准。

CPU 参考后端会在首次使用各线性层时将 Matrix-B 排列转换为连续的输出通道点积布局，并在后续 token 和对话轮次中复用。主机构建默认使用本机指令集；交叉构建或生成可移植二进制时必须通过 `QWEN3_CHAT_ARCH_FLAGS` 指定目标架构参数，或将其置空。

设置 `QWEN3_PROFILE_LAYERS=1` 可输出每层 Host 墙钟时间和 RTL 周期。CPU 冷启动与同一会话的热态 decode 应分开观察：

```bash
QWEN3_PROFILE_LAYERS=1 OMP_NUM_THREADS=12 \
  .work/qwen3_int8/qwen3_chat \
  --package /path/to/qwen3.npu \
  --backend cpu --max-new-tokens 2 --max-context-tokens 16 \
  2>&1 | tee .work/logs/qwen3_cpu_per_layer.log
python3 soc/tools/analyze_qwen_profile.py \
  .work/logs/qwen3_cpu_per_layer.log
```

两个程序均支持 `/clear`、`/help` 和 `/exit`。`--max-context-tokens` 控制聊天模板长度，`--system-prompt` 设置 system 消息。默认关闭 thinking，并在 assistant 前缀中写入 tokenizer 定义的 `<think>\n\n</think>\n\n` token 序列；如果量化模型随后错误地产生 `<think>` 或 `</think>`，Runtime 会把它归一化为本轮 `<|im_end|>` 边界，不显示标记及其后的内容。指定 `--enable-thinking` 后，模型生成的 `<think>`、推理正文和 `</think>` 会随其他 token 一同流式显示。Thinking 通常超过 128 token，应同时指定足够的生成和上下文长度，例如 `--enable-thinking --max-new-tokens 512 --max-context-tokens 1024`。部署包导出器从 tokenizer 解析 `<|im_start|>` 和 `<|im_end|>`，并强制把 `<|im_end|>` 写入终止 token 集合；终止 token 作为协议边界被 Runtime 消费，不会显示在回答正文中。

纯 C++ Runtime 在连续对话轮次间保留每层 KV Cache，并验证新聊天模板是否以已经执行的 token 为前缀。第二轮起只对回答边界、新用户消息和新的 assistant 前缀执行 Prefill，不再重复计算完整历史。当 `/clear`、异常恢复或上下文上限裁掉早期轮次使前缀失配时，Runtime 自动重建会话缓存，保证绝对 RoPE 位置与保留的上下文一致。

Qwen 专用部署包中的矩阵模板由 TVM Relax NPU 后端生成，并通过统一 Runtime 和 C11 驱动执行。该对话程序不是通用 TVM AOT 整图入口：默认只有 MatMul 进入 CModel；`--integer-host-ops` 包还包含明确量化的完整 RMSNorm、RoPE、残差、SwiGLU 与因果 Softmax 子图。完整 RMSNorm 的平方和、分片状态、倒平方根和 gamma 乘法均由 Complex 执行，Host 只负责量化边界和提交静态模板，不再逐行调用 `sqrt`。紧随 head RMSNorm 的 RoPE 与它编译成同一指令程序，Event 直接连接两个 Complex 操作并保持中间数据驻留。Softmax 的最大值、指数和、归一化与跨片状态也由 Complex 执行，Host 只量化可见 score 并设置静态 mask 填充值。RoPE 的角度与三角函数在模型导出阶段固化，Runtime 只选择 position 对应的系数行并提交 Complex 指令。Attention 点积和 Attention 加权和仍保留在 Host。当前激活量化边界仍会扫描输入动态范围，后续需由校准结果给出固定 scale，才能让 Runtime 完全只做搬运与提交。

部署导出器按量化 K-group 和 16 列块直接生成 Direct Array 的 B Panel 布局。每个 Matrix 调用需要的权重是模型包中的一个连续区间，Runtime 通过 `memcpy` 装入模板常量区，不再逐元素解开旧 16×8 Scalar B tile 后重新排列。Tensor kind 6/7 分别表示 Direct INT8/INT4；Runtime 仍可读取 kind 2/4 的旧包。在裸机 Qwen 模板 smoke 中，该布局把总周期从 3,528,175 降到 2,790,481，DDR 读次数从 63,179 降到 27,851。

更完整的模型导出、算子范围、目标端集成和 SoC 移植说明见 [模型编译与部署](../../../docs/模型编译与部署.md)。

运行完整的 INT4 主路径混合精度驱动/CModel 测试：

```bash
make qwen3-int4-test
```

模型默认从 `Qwen/Qwen3-0.6B` 获取，也可使用已经下载的目录：

```bash
make qwen3-int4-test QWEN3_MODEL=/path/to/Qwen3-0.6B
```

默认输入为一个 `151643` token。可通过 `QWEN3_ARGS` 传入其他参数，例如：

```bash
make qwen3-int4-test \
  QWEN3_MODEL=/path/to/Qwen3-0.6B \
  QWEN3_ARGS='--prompt "你好" --max-input-tokens 8 --compare-float'
```

只检查整数模型算法而不运行 CModel 时，可直接选择 NumPy INT32 后端：

```bash
conda run -n tf_2_18 python compiler/examples/qwen3_int8/run.py \
  --model /path/to/Qwen3-0.6B \
  --backend numpy \
  --linear-bits 4 \
  --token-ids 151643 \
  --compare-float
```

官方 GPTQ checkpoint 使用 group-wise GPTQ 参数，不等同于本 NPU 的稠密 W4A4/W8A8 输入，本测试因此要求原始 dense checkpoint 并执行明确的对称转换。`--linear-bits 4` 会按文首策略保留 MLP W8A8，而不是强制所有权重为 INT4。完整 CModel 路径会提交 Qwen 全部线性层和分块词表投影，属于长时间测试，不纳入普通 `make test`。需要回归全模型 INT8 时使用 `make qwen3-int8-test`。

整数 Host 算子卸载通过 `QWEN3_DEPLOY_ARGS='--integer-host-ops'` 显式启用。它使用 INT16 对称量化、受限整数范围的分段统计、明确 scale 的 QADD 残差加法、同一子图内的 SiLU→Mul 驻留、固定 Q7.8/Q0.15 的分片因果 Softmax，以及编译期 Q1.15 RoPE 系数表；不表示完整模型质量已验证。参数、包格式和限制见模型编译与部署文档的 7.7 节。

### Whole-Linear CModel PE utilization

The following figures are the archived eight-PE baseline; the current four-PE
configuration requires a fresh end-to-end profile.  The named-weight runtime runner reports scheduler program cycles, overlapping
per-stage task-active cycles, and the two physical-PE utilization denominators.
For the real v20 layer-0 `o_proj` (`K=N=896`, one row), the complete-DMA
ping-pong path is bit exact and executes 802,816 MACs in 166,998 program cycles:
4.8073 MAC/cycle, or 7.5115% of the 64-MAC/cycle architectural peak.  Its
100,352 active slots equal all 100,352 available slots in the dot-product
windows (100% local physical-slot utilization), while those slots occupy only
12,544 of 166,998 whole-Linear cycles (7.5115% global PE-slot utilization).
The task-active fields can overlap and therefore must not be summed as program
cycles.  These numbers are CModel architectural cycles; host wall time is not a
performance result.

### Resident wide accumulators

The v20 one-row Linear working set keeps every column's 128-bit wide
accumulator and common-shift byte resident in the 1 MiB L1.  ACCUM and FINAL
descriptors address their own column ranges directly, so the runtime no longer
spills and reloads those values through DDR between the two phases.  The real
weight/profile streams remain explicit DMA commands and retain their ping-pong
prefetch schedule.  On the real package, `o_proj` drops from 166,998 to 73,702
architectural cycles and remains bit exact; its whole-Linear 64-MAC peak
utilization rose from 7.5115% to 17.0199% in that baseline.  This is a historical Linear milestone, not a
complete-token throughput claim.

Set `QWEN_MQR4_TOKEN_PROFILE=1` to print cumulative CModel Linear scheduler
cycles, overlapping phase-active cycles, and local/global physical PE slot
utilization for one chat request.  A one-token-prefix greedy run of the real
v20 package completes with the same first token as CPU (`52643`, `ascus`) and
reports 43,356,387 Linear program cycles.  This is 2.3065 token/s at 100 MHz
for the modeled Linear commands alone; FP32 block operators are still Host
code and have no architectural cycle charge, so it is neither a complete
hardware throughput number nor evidence for the 2.7 token/s target.

The token profile also reports DMA direction and object bytes.  On the same
first-token run it reads 282,634,112 bytes from DDR: 246,980,608 weight,
32,696,832 profile, 1,119,232 activation, 1,824,256 bias/FP32 seed, and 13,184
constant bytes.  Wide/shift DDR traffic is zero after L1 residency.  Both
weight and profile transferred bytes equal their unique payload bytes
(1.0000x), so removing duplicate commands cannot meet the remaining bandwidth
budget.  DDR write bytes are currently zero because final FP32 values are read
from L1 by Host control; throughput remains performance-incomplete until the
output boundary is represented by commands and charged.

Run the named-weight test binary with `profile_compact_probe` as its backend to
check the exact compact-profile preconditions across the whole v20 package.
Every current Q31 multiplier has an implicit leading one and seven zero low
bits, every zero point fits a signed nibble, and the maximum shift span within
a group of 16 columns is seven.  A 4-byte entry can therefore preserve the
current integer contract exactly as 23 multiplier residue bits, 4 zero-point
bits, and a shared-base shift delta.  This is an ABI feasibility result; the
runtime continues to transfer the existing 8-byte entries until the driver and
Matrix implementation support the new format.
