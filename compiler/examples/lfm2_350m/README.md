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
python3 compiler/examples/lfm2_350m/lfm2_cmodel_chat.py \
  --model "$PWD/.work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf" \
  --runner "$PWD/.work/lfm2/lfm2_static_decode_session_cmodel_runner" \
  --position-manifest "$PWD/.work/lfm2_positions/lfm2.chat.positions.json" \
  --max-new-tokens 1 \
  --prompt '你好'
```

`--position-manifest` 必须是编译器生成的
`lfm2_static_decode_position_package_v1`。终端会从中取得 state-init、embedding、权重、
KV 和 cmd128 文件，并拒绝 position 不是从 0 连续排列的包。这样 T16 单点 probe 或
`initial_token_id=0` 的 SoC smoke 包不会被误作对话。

交互模式不传 `--prompt`，并支持 `/help`、`/clear`、`/exit`。`/clear` 清除 Python 的
ChatML 历史；下一轮仍会由 CModel 执行完整保留 prefix。当前 C runner 是一轮一个进程的
ABI，因此跨用户轮次还不会复用 CModel 内存中的 KV/ShortConv state；同一轮的 prompt 和
feedback token 始终位于一个真实持久 CModel session 内。

当前仓库还没有可宣称完成对话验证的真实 `0..N` LFM cmd128 bank。只有在 position
bank、CModel runner 和该终端用同一 GGUF/权重/KV 工件跑通 `你好` 后，输出才可作为
LFM CModel 对话结果记录。
