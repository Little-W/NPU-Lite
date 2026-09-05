# rv64_npu_tiny_aot application placeholder

This directory will contain the first bare-metal system application. It will
link the canonical C11 driver sources from `SOC/sw/npu_sources.mk` and generated
static-AOT C/H files. No generated model or duplicate driver source is checked
in at the extraction stage.

The executable milestone requires a DTCM DMA carve-out, the CPU single-beat to
NPU FIXED2 command bridge, and a UART `NPU_TINY_AOT_PASS` completion marker.
