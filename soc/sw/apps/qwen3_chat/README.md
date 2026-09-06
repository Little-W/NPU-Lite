# Qwen3 bare-metal SoC chat

This application runs one fixed Qwen3 conversation entirely from the RV64
bare-metal image.  The prompt is `你好` with Qwen3 thinking disabled.  The
822,304,448-byte mixed INT4/INT8 package, NPU runtime arena, activations and KV
cache live in simulated DDR. Every quantized linear layer is submitted to the
integrated NPU. RMSNorm, residual addition, SwiGLU, causal Softmax and the fused
head RMSNorm/RoPE path use compiler-generated Complex templates. Attention QK
dot products and probability/value accumulation remain on RV64 in this
validation program.

The package stores linear weights in compiler-generated K-group/16-column
Direct B Panel order. The bare-metal runtime copies each weight window as one
contiguous range. Legacy Scalar-tile packages remain readable through the
slower element-wise conversion path.

The command streams, RoPE coefficients, reduction slices and template
parameters reside in the deployment package. The current validation runtime
still derives activation quantization scales from each live tensor before it
submits a template. Removing that scan requires calibrated activation scales
and an NPU-side scaled accumulation path for INT4 K groups.

Build the software and the Verilator model with 12 compile jobs, `-O3`, and the
measured two-thread simulation setting:

```sh
make -C soc sim-chat-build \
  NPU_SOC_QWEN_PACKAGE="$PWD/.work/qwen3_static_complex/qwen3_mixed_group32_complex.npu"
```

The full run is intentionally a long background test:

```sh
mkdir -p .work/logs
nohup env \
  NPU_SOC_QWEN_PACKAGE="$PWD/.work/qwen3_static_complex/qwen3_mixed_group32_complex.npu" \
  NPU_SOC_MAX_CYCLES=1000000000000 \
  NPU_SOC_PROGRESS_CYCLES=10000000 \
  "$PWD/.work/soc_npu_chat_obj/Vtb_npu_rv64_soc_chat" \
  >"$PWD/.work/logs/soc_qwen3_chat.log" 2>&1 &
echo $!
tail -f "$PWD/.work/logs/soc_qwen3_chat.log"
```

At the end of the turn the firmware reports emitted tokens, complete RV64 SoC
cycles, target execution time at 100 MHz, and target token/s.  The C++ harness
also reports the actual Verilator wall time and host token/s.  A valid run ends
with both `SOC_QWEN_CHAT_PASS` and `VERILATOR_SOC_QWEN_CHAT_PASS`.

This first version fixes the prompt at build time so the full model and NPU
data path can be validated before adding an interrupt-driven UART RX tokenizer.
