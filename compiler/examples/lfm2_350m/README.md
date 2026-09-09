# LFM2.5-350M CModel 对话终端

`lfm2_cmodel_chat.py` 是 LFM2.5 的开发主机终端。它只负责 GGUF
ByteLevel-BPE 的 ChatML prompt 编码、历史管理、token 文本解码和逐 token
终端输出；每一个模型 token 都由
`lfm2_static_decode_session_cmodel_runner` 在 CModel 中执行。Python 不加载
模型权重、不计算 logits，也不模拟 NPU 指令。

输出沿用编译器生成 tokenizer image 的 ByteLevel 字节语义，并以增量 UTF-8 解码逐段
打印；一个中文字符跨多个 token 时会等到字节完整后再显示，不会改写已经输出的前缀。

它依赖一组从 position 0 开始、连续排列的真实 cmd128 程序。若 prompt 有 `P`
个 token、要求生成 `K` 个 token，前端传入前 `P + K - 1` 个 position 程序：最后
一个 prompt program 的 Argmax 是第一个生成 token，后续 program 输入前一输出。
GGUF 的 EOS token 会自动作为 runner 的 `--stop-token` 传入；模型输出结束标记
后，CModel 不会再执行无用的后续位置程序。

```bash
export PYTHONPATH="$PWD/compiler/traditional"
# 必要时先重建 runner；产物本身不包含模型权重。
make -C cmodel build/libnpu_cmodel.a
cc -std=c11 -O3 -Wall -Wextra -Werror -Wpedantic \
  -I cmodel/include \
  compiler/tests/lfm2_static_decode_session_cmodel_runner.c \
  cmodel/build/libnpu_cmodel.a -lm \
  -o .work/lfm2_cmodel_chat_qlt1_ordered_20260909/lfm2_static_decode_session_cmodel_runner

python3 compiler/examples/lfm2_350m/lfm2_cmodel_chat.py \
  --model "$PWD/.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf" \
  --runner "$PWD/.work/lfm2_cmodel_chat_qlt1_ordered_20260909/lfm2_static_decode_session_cmodel_runner" \
  --position-manifest "$PWD/.work/lfm2_cmodel_chat_qlt1_ordered_20260909/position_package_p00_p11.json" \
  --max-new-tokens 2 \
  --prompt '你好'
```

`--position-manifest` 必须是编译器生成的
`lfm2_static_decode_position_package_v1`。终端会从中取得 state-init、embedding、权重、
KV 和 cmd128 文件，并拒绝 position 不是从 0 连续排列、缺失 weight-window 会话合同，或任一
variant 未声明并恢复 `effective_final_weight_window=0` 的包。这样 T16 单点 probe、自然结束在
window 15 的旧图像，或 `initial_token_id=0` 的 SoC smoke 包不会被误作对话。

前端将 runner 的 `STEP` 和最终 `PASS` 视为会话协议：它逐项核对 prompt 输入 token、前一输出到
feedback 输入的回灌链、连续 position，以及 PASS 中的 prompt/generated/program/available-program
计数和 terminal 标志。正常聊天只流式显示生成文本和一条汇总，不显示内部 `STEP`；state-init 与错误
诊断仍会显示，以便定位运行工件或 CModel 问题。

交互模式不传 `--prompt`，并支持 `/help`、`/clear`、`/exit`。`/clear` 清除 Python 的
ChatML 历史；下一轮仍会由 CModel 执行完整保留 prefix。当前 C runner 是一轮一个进程的
ABI，因此跨用户轮次还不会复用 CModel 内存中的 KV/ShortConv state；同一轮的 prompt 和
feedback token 始终位于一个真实持久 CModel session 内。

每轮在输出文本后显示 raw token IDs、实际 position 数、runner 汇总 CModel cycle、以
100 MHz 换算的目标时长和主机 wall time；它们分别代表硬件周期模型与本机 CModel 执行时间。
runner 的 `STATE_INIT` 和错误行会立即显示，便于区分初始化、position 执行和 tokenizer 输出问题。

上例要求真实 QLT1 ordered `0..11` 包：`你好` 的 ChatML prompt 有 11 个 token，而
生成两个 token 需要 `P+K-1=12` 个 position image。该包是有限 context 工件；终端会在
prompt 超出可用 image 时直接说明所需 `0..N` 范围，不会退回到旧 T16 probe 或编造 token。
只有在 position bank、CModel runner 和该终端用同一 GGUF/权重/KV 工件跑完并得到 PASS 后，
输出才可作为 LFM CModel 对话结果记录。
