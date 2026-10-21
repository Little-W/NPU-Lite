# AXI width conversion components

Source: https://github.com/alexforencich/verilog-axi
Pinned revision: `516bd5dadc3365b7f9e225d2af8fe0b8d804fe53`.
License: MIT; see COPYING and each source header.

Only `axi_adapter`, `axi_adapter_rd` and `axi_adapter_wr` are included.
The upstream files are unmodified. Upstream now recommends TAXI; this project
pins the Verilog interfaces while validating its own SoC integration.

Adapters preserve INCR and narrow transfers. Enable forwarded IDs. Native NPU
DMA does not traverse a 64-bit adapter; CPU and peripheral widths remain 64 bit.
