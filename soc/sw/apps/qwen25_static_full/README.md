# Qwen2.5 static full-token runtime

This directory contains the freestanding control layer for `Q25FUL1` packages.
It deliberately does not accept the existing `Q25STG1` activation-replay image.

`configure_session` is called once.  The platform adapter must bind the package
sections to the command image's global address selectors, enable PE telemetry,
and start the NPU.  `write_l1_u32`, `launch_and_wait`, and `read_l1_u32` are the
only host/NPU token data path.  The position program writes K/V into the slot in
its position record.  The CPU updates only the logical ring counters.

The fixed selector ABI is `1=embedding`, `2=weights`, `3=constants`,
`4=initial_kv` (the mutable ring), and `5=tokenizer`.  Every selector root is
the physical package base plus the corresponding header offset.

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

The checked-in runtime is ready for a platform adapter, but the repository does
not yet contain a Qwen2.5 producer whose cmd128 image satisfies the complete
operator contract.  Until such an image passes CModel and timed SoC token
checks, this directory is an ABI/runtime milestone rather than evidence of a
working full-model SoC deployment.
