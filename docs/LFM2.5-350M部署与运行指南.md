# LFM2.5-350M 部署与运行指南

本文给出 `LFM2.5-350M-QAD-Q4_0.gguf` 从开发主机验证、静态 NPU 工件导出到 RV64 SoC
仿真的实际操作路径。默认模型位置为：

```text
.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf
```

本指南只把已经验证的路径称为“通过”。开发主机原生 reference、静态 W4A8 CModel 和 RTL
SoC 分别验证不同层次，不能互相替代。

## 1. 先选择运行路径

| 目的 | 入口 | 运算方式 | 当前边界 |
| --- | --- | --- | --- |
| 检查原生模型输出、手工聊天 | `make lfm2-reference-chat` | PyTorch CPU/CUDA 直接执行 GGUF 的 Q4_0/Q6_K 数学 | 每个新 token 重算完整 ChatML 前缀；主机时间不是 NPU 性能 |
| 检查编译器量化图、cmd128 与连续状态 | `make lfm2-cmodel-chat` | CModel 执行静态 W4A8/W6A8 指令包 | 现有 position bank 仅覆盖有限 `0..11`；可运行“你好”的短会话，不代表回答语义已通过 |
| 检查裸机、DDR 映射和 NPU RTL | `make -C soc sim-lfm2-static-{smoke,full}` | RV64 裸机 + Verilator + NPU RTL | 当前完整 pass 是固定 `position=16`、输入 token `0` 的单 token 静态程序，不是完整对话 |

三条路径使用同一份 GGUF，但 native float32 reference 与静态 W4A8 图本来就可能输出不同
token。定位数值问题时应从同一 token、同一 position 的边界 buffer 开始比较，不能只比较
终端文本。

## 2. 环境与模型检查

在仓库根目录执行：

```bash
cd /media/proj_tmp/Transformer_NPU

export LFM2_MODEL="$PWD/.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
export PYTHONPATH="$PWD/compiler/tvm_backend:$PWD/compiler/traditional"
export TOOLCHAIN_ROOT=/media/proj_tmp/alkaid_simulator/deps/software-level/bin/gcc_open

test -s "$LFM2_MODEL"
sha256sum "$LFM2_MODEL"
test -x "$TOOLCHAIN_ROOT/bin/riscv64-unknown-elf-gcc"
```

开发主机的导出与 native reference 需要 Python、PyTorch、NumPy 和 tokenizer 依赖。SoC
裸机编译默认使用 `gcc_open` 中的 `riscv64-unknown-elf-gcc`，采用 `rv64im_zicsr` 和
`-O3`；RV64 CPU 不需要、也不应承担模型浮点计算。

## 3. 原生 GGUF Python/CPU 对话

最直接的交互式 CPU reference：

```bash
LFM2_MODEL="$LFM2_MODEL" make lfm2-reference-chat
```

单轮快速检查：

```bash
LFM2_MODEL="$LFM2_MODEL" make lfm2-reference-chat \
  LFM2_REFERENCE_CHAT_ARGS="--device cpu --max-new-tokens 2 --prompt '你好'"
```

长生成可以直接使用：

```bash
LFM2_MODEL="$LFM2_MODEL" make lfm2-reference-chat \
  LFM2_REFERENCE_CHAT_ARGS="--device cpu --max-new-tokens 1024"
```

未指定 `--max-context-tokens` 时，终端现在读取 GGUF 的
`lfm2.context_length`。当前模型为 128000，因此上面的 1024-token 请求会为 ChatML
prompt 保留足够空间，不会再因默认 1024-token UI 预算把 prompt 压到 1 token。
如需故意限制历史，可显式加入例如 `--max-context-tokens 4096`；它不能超过 GGUF
声明的上限。

reference 为避免未验证的 KV/ShortConv 增量状态，每生成一个 token 都重新执行当前保留的
完整前缀。1024-token CPU 运行会非常慢，适合功能、tokenizer 和原生量化数值检查，不能以
其 host wall time 推导 NPU、CModel 或 SoC token/s。交互模式支持 `/help`、`/clear` 和
`/exit`，每轮会打印 `raw_ids`、首个 token、prompt/generated token 数及 host 时间。

## 4. 静态 W4A8 CModel 对话

当前 CModel 对话入口先构建 `-O3` 的 session runner，再使用编译器生成的连续 position
bank：

```bash
LFM2_MODEL="$LFM2_MODEL" make lfm2-cmodel-chat \
  LFM2_CMODEL_CHAT_ARGS="--max-new-tokens 2 --prompt '你好'"
```

省略 `--prompt` 即可进入交互模式：

```bash
LFM2_MODEL="$LFM2_MODEL" make lfm2-cmodel-chat \
  LFM2_CMODEL_CHAT_ARGS="--max-new-tokens 2"
```

该路径的 Python 前端只做 ChatML 编码、UTF-8 流式解码和历史管理。模型 token 由
`lfm2_static_decode_session_cmodel_runner` 在单个持续 CModel 会话中执行：ShortConv
state-init 只运行一次，后续 prompt token 和反馈 token 都保留同一份 L1、KV 与权重窗口状态。

当前默认包是：

```text
.work/lfm2_cmodel_chat_qlt1_ordered_20260909/position_package_p00_p11.json
```

它仅有 position `0..11`。若 ChatML prompt 长度为 `P`、要求生成 `K` 个 token，必须有
`P + K - 1` 个连续 position 程序；前端会在工件不足时拒绝运行，不会把旧 T17 单点 probe
误用于聊天。当前“你好”包含 11 个 prompt token，故最多只能在该包上请求 2 个生成 token。

现有真实会话已证明 `p0..p11` 的 state-init、指令提交、weight-window 恢复和 feedback
回灌能够完成；但 W4A8 CModel 对“你好”的 token 与 native reference 仍有差异，输出文本不能
作为语言质量通过结论。数值定位见
[LFM2.5-350M 部署与 W4A8/W6A8 设计](LFM2.5-350M部署与W4A8设计.md)。

## 5. 离线导出

目标设备不会读取 GGUF、执行 Python、临时量化权重或生成指令。所有这些工作在开发主机完成。

### 5.1 生成校准记录

```bash
export LFM2_OUT="$PWD/.work/lfm2_export_manual"
mkdir -p "$LFM2_OUT"

python3 compiler/tvm_backend/lfm2_reference_calibrate.py \
  "$LFM2_MODEL" "$LFM2_OUT/lfm2.calibration.json" \
  --device cpu --prompt '你好'
```

此步骤以原生 Q4_0/Q6_K 值执行 LFM2 方程，生成固定 INT8 activation scale。它只属于编译期，
不得链接进 RV64 裸机程序。

### 5.2 导出模型计划与 DDR 数据平面

以下命令生成可审计的拓扑计划、tokenizer、原生重排权重、Q6 embedding、KV/RoPE 初值和若干
局部命令镜像：

```bash
python3 compiler/tvm_backend/lfm2_static_frontend.py \
  "$LFM2_MODEL" "$LFM2_OUT/lfm2.static_export_plan.json" \
  --context-length 17 \
  --calibration-profile "$LFM2_OUT/lfm2.calibration.json" \
  --tokenizer-output "$LFM2_OUT/lfm2.tokenizer.bin" \
  --weight-output "$LFM2_OUT/lfm2.weights.bin" \
  --embedding-output "$LFM2_OUT/lfm2.embedding.bin" \
  --kv-initialization-output "$LFM2_OUT/lfm2.kv_rope.bin" \
  --linear-backbone-output "$LFM2_OUT/lfm2.linear_backbone.cmd128.bin" \
  --first-complete-layer-output "$LFM2_OUT/lfm2.first_complete_layer.cmd128.bin"
```

`lfm2_static_frontend.py` 的命令行入口负责计划与数据平面导出。完整 token 的 position-specific
cmd128、state-init、DDR layout 和 position bank 由后续静态调度器使用该计划生成；单独执行上面
这条命令不表示已经得到可运行的整 token 固件。产物中 capability gate 为 false 时必须继续完成
对应 lowering，不能绕过 gate 直接部署。

完整静态图的部署工件至少包括：

| 工件 | 目标端用途 |
| --- | --- |
| `*.cmd128.bin` / position command bank | NPU Program Sequencer 从 DDR 取指 |
| `*.weights.bin` | 原生 Q4_0/Q6_K 权重与静态 FP32 参数 |
| `*.embedding.bin` | token-indexed Q6 embedding |
| `*.kv_rope.bin` | KV backing store 与编译期 RoPE 系数 |
| `*.tokenizer.bin`、`lfm2_350m_decode_token_stream.c/.h` | target 的 token→UTF-8 立即 UART 输出 |
| `*.state_init.cmd128.bin` | NPU DMA/FILL 清零 ShortConv 持久状态 |
| `*.soc_ddr_layout.json`、`*.ddr.manifest.json` | 物理地址、校验和和单 DDR 镜像合同 |

在目标端，编译器生成的 C runner 只完成四项标量交互：写 4-byte input token、启动静态
program、等待完成、读 4-byte Argmax。它不会做 CPU panel packing、CPU tensor copy、CPU
vector math、CPU float 或 logits 读取；生成 token 的字节在下一次 NPU 启动前立即写入 UART。

## 6. 当前 T17 静态工件的裸机与 DDR 打包

仓库内已有一个可复现的 QLT1 ordered T17 工件，可用于验证打包、裸机和 RTL。它的
**计划/命令工件**与 **QLT1 DDR 数据平面**来自两个不同的导出根目录，必须显式分开：

```bash
export LFM2_PLAN_ROOT="$PWD/.work/lfm2_static_decode_t17_20260909"
export LFM2_DDR_ROOT="$PWD/.work/lfm2_static_decode_t17_qlt1_ordered_20260909"

python3 soc/tools/lfm2_static_decode_ddr_image.py verify \
  --manifest "$LFM2_DDR_ROOT/lfm2.decode_t17.ddr.manifest.json"
```

`$LFM2_PLAN_ROOT/lfm2.decode_t17.plan.json` 描述 91,710 条 ordered token 命令；DDR
layout、streaming 文件和 manifest 位于 `$LFM2_DDR_ROOT`。不要改用
`.work/lfm2_static_decode_t17_qlt1_20260909` 中残留的 112,020 条 static-dispatch
计划，否则构建会报 `layout.command.bytes does not match command artifact`。

若要由 layout 重新生成单一稀疏 DDR 镜像：

```bash
python3 soc/tools/lfm2_static_decode_ddr_image.py pack \
  --layout "$LFM2_DDR_ROOT/lfm2.decode_t17.soc_ddr_layout.json" \
  --image "$LFM2_DDR_ROOT/lfm2.decode_t17.ddr.bin" \
  --manifest "$LFM2_DDR_ROOT/lfm2.decode_t17.ddr.manifest.json"

python3 soc/tools/lfm2_static_decode_ddr_image.py verify \
  --manifest "$LFM2_DDR_ROOT/lfm2.decode_t17.ddr.manifest.json"
```

该镜像保持由 layout 指定的物理偏移，填充洞保留为零；DPI 通过一次只读 mmap 使用它，仿真器
不会把约 449 MiB 的逻辑地址范围整体复制到主机内存。

生成 RV64 裸机映像：

```bash
export LFM2_RUN_ID="raw_token_$(date +%Y%m%d_%H%M%S)"
export LFM2_APP_BUILD="$LFM2_DDR_ROOT/soc_app_build_$LFM2_RUN_ID"
export LFM2_GENERATED="$LFM2_DDR_ROOT/soc_generated_$LFM2_RUN_ID"
export LFM2_SIM_OBJ="$LFM2_DDR_ROOT/soc_verilator_$LFM2_RUN_ID"
export LFM2_DDR_MAP="$LFM2_DDR_ROOT/lfm2.decode_t17.$LFM2_RUN_ID.ddr_map.tsv"

make -C soc/sw/apps/lfm2_decode \
  TOOLCHAIN_ROOT="$TOOLCHAIN_ROOT" \
  BUILD_DIR="$LFM2_APP_BUILD" \
  GENERATED_DIR="$LFM2_GENERATED" \
  LFM2_DECODE_ARTIFACT="$LFM2_PLAN_ROOT/lfm2.decode_t17.plan.json" \
  LFM2_DDR_LAYOUT="$LFM2_DDR_ROOT/lfm2.decode_t17.soc_ddr_layout.json" \
  LFM2_STREAMING_DIR="$LFM2_DDR_ROOT" \
  all

strings "$LFM2_APP_BUILD/lfm2_decode.elf" \
  | rg 'SOC_LFM2_STATIC_DECODE_(START|TOKEN|PASS)'
```

生成的 `lfm2_decode_itcm.mem` 和 `lfm2_decode_dtcm.mem` 只包含 RV64 程序、driver 和
少量描述符；模型权重和命令镜像仍留在 DDR image 中。

## 7. Verilator SoC 验证

先运行有界冒烟，确认 ITCM/DTCM、DDR mmap、state-init 和第一条 decode 指令：

```bash
make -C soc sim-lfm2-static-smoke \
  TOOLCHAIN_ROOT="$TOOLCHAIN_ROOT" \
  LFM2_STATIC_DECODE_ROOT="$LFM2_DDR_ROOT" \
  LFM2_STATIC_DECODE_ARTIFACT="$LFM2_PLAN_ROOT/lfm2.decode_t17.plan.json" \
  LFM2_STATIC_DDR_LAYOUT="$LFM2_DDR_ROOT/lfm2.decode_t17.soc_ddr_layout.json" \
  LFM2_STATIC_STREAMING_DIR="$LFM2_DDR_ROOT" \
  LFM2_STATIC_DDR_MANIFEST="$LFM2_DDR_ROOT/lfm2.decode_t17.ddr.manifest.json" \
  LFM2_STATIC_DDR_MAP="$LFM2_DDR_MAP" \
  LFM2_STATIC_APP_BUILD_DIR="$LFM2_APP_BUILD" \
  LFM2_STATIC_APP_GENERATED_DIR="$LFM2_GENERATED" \
  SOC_LFM2_STATIC_OBJ="$LFM2_SIM_OBJ"
```

完整固定位置 token run：

```bash
make -C soc sim-lfm2-static-full \
  TOOLCHAIN_ROOT="$TOOLCHAIN_ROOT" \
  LFM2_STATIC_DECODE_ROOT="$LFM2_DDR_ROOT" \
  LFM2_STATIC_DECODE_ARTIFACT="$LFM2_PLAN_ROOT/lfm2.decode_t17.plan.json" \
  LFM2_STATIC_DDR_LAYOUT="$LFM2_DDR_ROOT/lfm2.decode_t17.soc_ddr_layout.json" \
  LFM2_STATIC_STREAMING_DIR="$LFM2_DDR_ROOT" \
  LFM2_STATIC_DDR_MANIFEST="$LFM2_DDR_ROOT/lfm2.decode_t17.ddr.manifest.json" \
  LFM2_STATIC_DDR_MAP="$LFM2_DDR_MAP" \
  LFM2_STATIC_APP_BUILD_DIR="$LFM2_APP_BUILD" \
  LFM2_STATIC_APP_GENERATED_DIR="$LFM2_GENERATED" \
  SOC_LFM2_STATIC_OBJ="$LFM2_SIM_OBJ" \
  LFM2_STATIC_FULL_MAX_CYCLES=260000000 \
  LFM2_STATIC_FULL_PROGRESS_CYCLES=1000000
```

新的完整 run 必须同时出现以下标记，而不只是第一条命令被接受：

```text
SOC_LFM2_STATIC_DECODE_START
SOC_LFM2_STATIC_DECODE_TOKEN last_token_id=<id>
SOC_LFM2_STATIC_DECODE_PASS tokens=1
VERILATOR_SOC_LFM2_STATIC_FULL_PASS
```

要在用户终端后台观察完整运行，可使用：

```bash
mkdir -p .work/logs
log="$PWD/.work/logs/lfm2_t17_full_$(date +%Y%m%d_%H%M%S).log"
nohup make -C soc sim-lfm2-static-full \
  TOOLCHAIN_ROOT="$TOOLCHAIN_ROOT" \
  LFM2_STATIC_DECODE_ROOT="$LFM2_DDR_ROOT" \
  LFM2_STATIC_DECODE_ARTIFACT="$LFM2_PLAN_ROOT/lfm2.decode_t17.plan.json" \
  LFM2_STATIC_DDR_LAYOUT="$LFM2_DDR_ROOT/lfm2.decode_t17.soc_ddr_layout.json" \
  LFM2_STATIC_STREAMING_DIR="$LFM2_DDR_ROOT" \
  LFM2_STATIC_DDR_MANIFEST="$LFM2_DDR_ROOT/lfm2.decode_t17.ddr.manifest.json" \
  LFM2_STATIC_DDR_MAP="$LFM2_DDR_MAP" \
  LFM2_STATIC_APP_BUILD_DIR="$LFM2_APP_BUILD" \
  LFM2_STATIC_APP_GENERATED_DIR="$LFM2_GENERATED" \
  SOC_LFM2_STATIC_OBJ="$LFM2_SIM_OBJ" \
  LFM2_STATIC_FULL_MAX_CYCLES=260000000 \
  LFM2_STATIC_FULL_PROGRESS_CYCLES=1000000 \
  >"$log" 2>&1 &
echo "pid=$! log=$log"
tail -f "$log"
```

该 Verilator harness 以 100 MHz 时钟推进 RTL，但当前 `DDR_SIM_ENABLE_TIMING=0`。因此 cycle
可用于比较调度与硬件瓶颈，不能当作含真实 DDR 延迟、板级频率闭合和实测带宽的性能结果。

## 8. 当前验证状态与性能解释

| 项目 | 已有证据 | 不应据此推出的结论 |
| --- | --- | --- |
| Native GGUF reference | “你好”可生成原生 token，用于对照 tokenizer 和原生数学 | 不是 W4A8、CModel 或 NPU 性能 |
| W4A8 CModel session | “你好”经 position `0..11`、state-init 和反馈回灌完成 | 不是语义质量通过，也不是 RTL SoC 通过 |
| RTL SoC 固定 T17 | harness `FULL_PASS`、91,710 条命令全部退休、raw token `10053`、DDR 未映射访问为零 | 不是现实 ChatML prompt、连续 KV 对话或板级性能 |

历史完整运行记录在
`.work/logs/lfm2_static_qlt1_ordered_raw_token_profile_20260909_full_20260909_151731.log`：
`FULL_PASS cycles=205260062`，其中 decode program 为 `203505679` cycle。该历史日志将
百万周期 progress 行与 bit-level UART 同时写入 stdout，物理文本中的 `SOC_LFM2_STATIC_DECODE_PASS`
被插入字符打断；它是 harness 的 full-pass 与 raw-ID 证据，不能替代上节所列的新 run 的完整
文本标记检查。

当前完整 RTL T17 静态 run 的 token program 为 203,505,679 cycle，按 100 MHz 仅作调度换算为
约 0.491 token/s；与 2 token/s 的 50,000,000 cycle/token 目标仍有明显差距。profile 显示
ordered 图中 DMA、Matrix、Vector 和 Complex 的 active 时间没有任务级重叠，后续优化应优先：

1. 用实际 L1 byte-range 依赖替代全局 ordered 链，让 DMA 预取与 Matrix/Complex 消费重叠；
2. 对权重、scale 与 KV 使用双 buffer，并把 Matrix 紧凑输出直接交给 Complex；
3. 让 Complex 的 ShortConv、Norm、SiLU、Softmax 和 tail reduce 连续流式处理；
4. 保持静态 C runner 的标量边界，避免把模型数据搬运或数值计算回退给 CPU；
5. 用同一 ChatML prompt、同一 position bank 和 raw token 对照 CModel 与 SoC，再评估真实 DDR
   timing 和 100 MHz 实现。

更多量化数据见 [LFM2.5-350M SoC首Token仿真性能分析](LFM2.5-350M%20SoC首Token仿真性能分析.md)
与 [LFM2.5-350M T17 性能证据与2token收敛报告](LFM2.5-350M_T17性能证据与2token收敛报告.md)。
