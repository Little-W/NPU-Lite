# Qwen2.5 static full-token runtime

This directory contains the freestanding control layer for `Q25FUL1` packages
and the reusable `Q25FUL2` context ABI.
It deliberately does not accept the existing `Q25STG1` activation-replay image.

`configure_session` is called once.  The platform adapter must bind the package
sections to the command image's global address selectors, enable PE telemetry,
and start the NPU.  `write_l1_u32`, `launch_and_wait`, and `read_l1_u32` are the
only host/NPU token data path.  The position program writes K/V into the slot in
its position record.  For Q25FUL2, one command graph is reused and
`PROGRAM_CONTEXT` plus `CONTEXT_PATCH` provide the changing position, valid
length and KV chunk address.  The CPU updates only the logical ring counters.
The runtime rejects a Q25FUL2 image unless its command range contains both a
valid `CONTEXT_PATCH` and `ONLINE_SOFTMAX_PV` record.

The fixed selector ABI is `1=embedding`, `2=weights`, `3=constants`,
`4=initial_kv`, and `5=tokenizer` for Q25FUL1.  Q25FUL2 keeps those header
fields for compatibility, but binds selector 5 to the constants offset as a
16 MiB-windowed address space containing immutable parameter records followed
by the runtime KV ring.  `SET_KV_WINDOW` then addresses all 24 layer windows
without making MQR4 state DMA use a second root.  Every selector root is the
physical package base plus the corresponding header offset (or the Q25FUL2
constants/KV alias described above).

For one turn, call `qwen25_full_begin_turn`, then process the runnable oracle
contract as follows:

1. Run every `prompt_delta_token_ids` item before the last with `emit_uart=0`.
2. Run its last item with `emit_uart=1`; this produces response token zero.
3. Feed each response token except the last with `emit_uart=1` to produce the
   next response token.
4. Call `qwen25_full_end_turn`.  Do not reset or reconfigure the session.

The next turn's prompt delta starts with the preceding final response token,
which has been emitted but has not yet been consumed by the model.  This keeps
the physical KV cache and the ChatML history in the same append-only sequence.

`read_pe_counters` is mandatory.  It returns cumulative active cycles, issued
PE slots, and occupied PE slots.  The runtime takes a delta around each token
program and retains per-turn and whole-session totals.  Utilization is reported
as integer parts per million to keep soft floating-point out of RV64 code.

`compiler/tvm_backend/qwen25_static_vertical_slice.py` is the first executable
producer milestone.  It replaces the staged activation input with a fixed,
calibrated INT8 embedding table and connects NPU `GATHER_ND` to the layer-0
input RMSNorm and complete layer-0 Q/K/V projections.  Q, K, and V retain their
compact-C outputs in nonoverlapping L1 regions.  DMA `PACK` removes each
64-byte tile's padding before per-head Q/K RoPE.  The position-specialized
program then scatters the contiguous K-RoPE/V pair to
`position % kv_capacity` without a CPU KV copy.  Its manifest always carries
`whole_token_executable=false` and currently
`fail_closed_at=layer_1_input_rmsnorm`, so the `Q25FUL1` packager rejects it.
The CPU writes only the 32-bit token ID; it does not quantize or move the
896-element activation.

The real-checkpoint gate can be reproduced after building the CModel library:

```sh
python -m compiler.tvm_backend.qwen25_static_vertical_slice \
  --checkpoint .work/models/qwen25_awq \
  --calibration .work/qwen2_5_0_5b_int4/qwen25_w4a8_calibration.json \
  --composition .work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v7 \
  --output .work/tmp/qwen25_static_vertical_v1 \
  --position 29 --kv-capacity 1024
python compiler/tests/qwen25_static_vertical_validate.py \
  --artifact .work/tmp/qwen25_static_vertical_v1 \
  --checkpoint .work/models/qwen25_awq \
  --composition .work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v7
```

The current vertical slice limits its KV ring to one 16 MiB GADDR window; its
1,024-token ring uses 12,582,912 bytes for 24-layer INT16 K/V records.  Wider
rings require explicit KV window selection in each position program.

The remaining 23 layers, final normalization, LM head, and Argmax are still
missing.  Until that complete image
passes CModel and timed SoC token checks, this directory remains an ABI/runtime
milestone rather than evidence of a working full-model SoC deployment.

The release chat policy uses the checkpoint defaults: temperature 0.7,
top-p 0.8, top-k 20, repetition penalty 1.1, and seed 42 for reproducible
validation.  `qwen25_fixed_sampler.c` is the freestanding RV64 half of this
path.  The NPU must first reduce the complete vocabulary to 20 descending
`{score_q12, token_id}` records after repetition penalty; the CPU reads only
those 160 bytes and performs integer-only temperature/top-p sampling.  The CPU
never scans the vocabulary logits.  Candidate selection and UART output are
scheduled against the next token's invariant command and weight prefetch, so
their wall time is reported separately from the NPU position program.

Once a three-turn DDR SoC run reaches both Q25FUL1 pass markers, generate its
performance report with:

```sh
make -C soc qwen25-full-report \
  QWEN25_FULL_LOG=.work/logs/qwen25_soc_full_three_turn.log
```

The report keeps prompt prefill, first-token execution, and subsequent decode
separate.  It also checks that all per-token position-program cycles add up to
the turn totals before reporting 100 MHz token/s.

## Interactive DDR SoC terminal

The interactive build keeps one Verilated RV64 SoC process alive across all
turns. The host applies the official ChatML tokenizer, sends only token IDs
through the simulated UART RX wire, and immediately decodes token IDs received
from UART TX. Model execution, persistent KV state, NPU commands, DDR timing,
interrupts, and token-cycle measurement remain inside the SoC.

Build the simulator independently with:

```sh
make qwen25-soc-chat-build
```

Before a multi-position model image is available, the physical UART control
path can be checked with the existing one-position numerical package:

```sh
make qwen25-soc-chat-uart-smoke
```

This command exercises `READY -> C/READY -> X`; it does not generate model
text.

Run it with a compiler-produced, multi-position `Q25FUL1` image:

```sh
make qwen25-soc-chat \
  QWEN25_SOC_CHAT_PACKAGE=/absolute/path/qwen25_chat.bin \
  QWEN25_SOC_CHAT_ARGS='--max-new-tokens 512 --max-context-tokens 32768'
```

The runtime context register and KV address-window ABI accept up to 262,144
tokens. The terminal defaults to 32,768 tokens and accepts any explicit limit
from 1 through 262,144; it still caps the active session to the capacity
declared by the loaded package. Qwen2.5 uses 32K as its normal model-level
limit. The 256K ceiling is intended for extended-RoPE or later models and does
not change a checkpoint's trained context contract.

`Q25FUL1` remains position-specialized, so increasing the terminal option alone
does not create missing position programs. Long-context release packages must
use the runtime `PROGRAM_CONTEXT`, `CONTEXT_GUARD`, 8-bit `SET_KV_WINDOW`, and
128-token online Softmax/PV tiling. That representation keeps one reusable
token program and a 1 MiB L1 working set rather than exporting one complete
program and parameter image per position.

The terminal supports `/clear`, `/help`, and `/exit`. Its complete simulator
transcript is written to `.work/logs/qwen25_soc_chat_interactive.log`; normal
terminal output contains only the chat UI and one 100 MHz cycle/token-rate
record after each response.

The current repository does not contain the default
`.work/qwen2_5_0_5b_int4/qwen25_static_full_three_turn.bin`, because generated
model images are excluded from source synchronization. A package path may be
overridden as shown above. A `qwen25_static_numeric_*.bin` image contains only
one position program and is deliberately rejected by the frontend: it can
validate the UART boot/exit path, but it cannot execute a ChatML prompt or an
interactive conversation.

The UART transport sends the turn header first and then waits for
`SOC_QWEN25_CHAT_INPUT_READY index=N` before transmitting each decimal token
ID. This request/response flow keeps the SoC's 16-byte UART RX FIFO bounded
even when one NPU position takes millions of cycles. The last generated token
is carried at the head of the next ChatML delta because it has been displayed
but has not yet been consumed into KV. Both host and firmware cap a turn by
the remaining compiled position programs.
