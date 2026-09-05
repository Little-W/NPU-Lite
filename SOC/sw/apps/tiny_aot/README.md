# rv64_npu_tiny_aot application placeholder

This directory will contain the first bare-metal system application. It will
link the canonical C11 driver sources from `SOC/sw/npu_sources.mk` and generated
static-AOT C/H files. No generated model or duplicate driver source is checked
in at the extraction stage.

The CPU single-beat to NPU FIXED2 bridge is now integrated. The executable
milestone still requires a DTCM DMA carve-out, a platform implementation that
maps each 128-bit command to the aliases in `npu_soc.h`, and a UART
`NPU_TINY_AOT_PASS` completion marker.
