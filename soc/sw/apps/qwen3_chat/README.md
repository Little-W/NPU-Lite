# Qwen3 bare-metal SoC chat

This application runs one fixed Qwen3 conversation entirely from the RV64
bare-metal image.  The prompt is `你好` with Qwen3 thinking disabled.  The
mixed INT4/INT8 package, NPU runtime arena, activations and KV
cache live in simulated DDR. Every quantized linear layer is submitted to the
integrated NPU. RMSNorm, residual addition, SwiGLU, causal Softmax, the fused
head RMSNorm/RoPE path, and the final raw-binary32 vocabulary Argmax use
compiler-generated Complex templates. Attention QK dot products and
probability/value accumulation remain on RV64 in this validation program.

The package stores linear weights in compiler-generated K-group/16-column
Direct B Panel order. The bare-metal runtime copies each weight window as one
contiguous range. Legacy Scalar-tile packages remain readable through the
slower element-wise conversion path.

Memory copies and fills of at least 256 bytes are issued through the SoC
general DMA M3 AXI master when both endpoints are in DTCM or simulated DDR.
Short metadata operations stay on the CPU. The firmware reports the exact
DMA/CPU byte split and the number of large requests that had to fall back to
the CPU; a valid performance run should keep `dma_large_fallbacks=0`.

The command streams, RoPE coefficients, reduction slices and template
parameters reside in the deployment package. Matrix INT32 group results are
combined by a four-input Complex FP32MAC template with feature and row scale
broadcast. The vocabulary program reduces all 151,936 FP32 logits to one
INT32 token ID inside Complex; the CPU no longer compares them. The current
validation runtime still materializes the logits in DDR and derives activation
quantization scales from each live tensor before it submits a template.
Removing that scan requires calibrated activation scales or NPU-side
quantization, and Matrix/FP32MAC must be fused into one static command program
to keep the accumulator in L1BUF.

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

For performance diagnosis, build the `M=1`, one-layer profile image and run it
through the whole SoC before starting another full-model simulation:

```sh
make -C soc sim-chat-profile-build \
  NPU_SOC_QWEN_PACKAGE="$PWD/.work/qwen3_static_complex/qwen3_mixed_group32_profile.npu"
env \
  NPU_SOC_QWEN_PACKAGE="$PWD/.work/qwen3_static_complex/qwen3_mixed_group32_profile.npu" \
  NPU_SOC_MAX_CYCLES=1000000000 \
  NPU_SOC_PROGRESS_CYCLES=1000000 \
  "$PWD/.work/soc_npu_chat_profile_obj/Vtb_npu_rv64_soc_chat" \
  | tee "$PWD/.work/logs/soc_qwen3_decode_one_layer_profile.log"
python3 soc/tools/analyze_qwen_profile.py \
  .work/logs/soc_qwen3_decode_one_layer_profile.log
python3 soc/tools/analyze_qwen_package.py \
  .work/qwen3_static_complex/qwen3_mixed_group32_profile.npu
```

The profile reports CPU retired instructions, DMA/Matrix/Complex active
cycles, NPU session and control-gap cycles, AXI traffic, PE issues, and L1
stalls. It also reports SoC DMA copy/fill bytes and residual CPU small-copy
bytes. `QWEN_CHAT_PROFILE_ROWS` defaults to 1; override it while building a
separate profile image to measure multi-token Prefill.

The same complete RV64 SoC can be compiled with VCS Fine-Grained Parallelism
(FGP).  `VCS_BUILD_JOBS` controls parallel compilation only;
`VCS_FGP_CORES` controls the total runtime core allocation, including the VCS
main thread:

```sh
make -C soc sim-chat-vcs-build \
  NPU_SOC_QWEN_PACKAGE="$PWD/.work/qwen3_static_complex/qwen3_mixed_group32_complex.npu" \
  VCS_BUILD_JOBS=12

make -C soc sim-chat-vcs \
  NPU_SOC_QWEN_PACKAGE="$PWD/.work/qwen3_static_complex/qwen3_mixed_group32_complex.npu" \
  VCS_FGP_CORES=3
```

The VCS testbench uses the same TCM images, 64-bit DDR DPI package mapping,
UART completion markers and Matrix/Complex/DMA counters as the Verilator run.
On the current host, a one-million-cycle whole-SoC test took 58.46, 57.01,
56.81 and 61.19 seconds with 2, 3, 4 and 8 FGP cores respectively.  The same
interval took 17.96 seconds with the two-thread Verilator model.  FGP therefore
does not speed up this SoC as currently partitioned; the event chain remains
effectively serial and additional FGP barriers reduce throughput.

This first version fixes the prompt at build time so the full model and NPU
data path can be validated before adding an interrupt-driven UART RX tokenizer.
