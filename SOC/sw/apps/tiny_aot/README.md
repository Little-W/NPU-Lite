# rv64_npu_tiny_aot application

The current bare-metal program is the executable GEMM baseline for this future
static-AOT application. It links the canonical C11 driver directly, uses the
SOC platform callbacks, and runs DMA-in, `MATRIX_DIRECT_GEMM`, DMA-out and a
full CPU result comparison before emitting `SOC_NPU_SMOKE_PASS`.

Build it with the offline RV64 toolchain extracted at `.work/toolchain`:

```sh
make -C SOC/sw/apps/tiny_aot
```

The checked-in source is deterministic driver-level setup rather than generated
TVM AOT C. Generated model sources and a tiny deployed model remain the next
milestone; no generated or duplicate driver source is checked in here.
