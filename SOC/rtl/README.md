# RTL composition

`alkaid/` is the pinned, byte-identical CPU-side source snapshot.
`integration/` contains locally authored wrappers. `filelists/` uses paths
relative to the repository root.

`npu_rtl.f` points at the canonical root `rtl/` tree. Do not create an NPU
source mirror under `SOC/rtl`; `make -C SOC npu-source-guard` enforces this.

The stage-one wrapper connects both AXI interfaces but does not adapt the CPU
single-beat store stream into the NPU command FIFO's required FIXED burst. It
also leaves NPU IRQ-to-PLIC wiring for the next stage.
