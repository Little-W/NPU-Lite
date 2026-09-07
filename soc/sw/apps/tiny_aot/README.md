# rv64_npu_tiny_aot application

The bare-metal program links a deterministic static-AOT package emitted through
the TVM external-codegen backend.  It executes a packed `16x16x16` INT4 Direct
MatMul, then compares all 256 INT32 outputs on the RV64 CPU before emitting
`SOC_NPU_AOT_PASS` and `SOC_NPU_SMOKE_PASS`.

Build it with the offline RV64 toolchain extracted at `.work/toolchain`:

```sh
make -C soc/sw/apps/tiny_aot
```

The target calls the generated whole-model entry and does not link TVM, a Relax
VM, Python, or `npu_tvm_runtime`. Its generated memory callbacks use the M3
general DMA for arena fill and all weight/input/output staging. Regenerate the checked-in
C package after compiler changes with:

```sh
make -C soc/sw/apps/tiny_aot generate
```

`generate_model.py` builds a serialized INT4 Relax external-function
description, invokes the same backend used by Qwen templates, and emits the
straight-line static scheduler plus the NPU model sources under `generated/`.
