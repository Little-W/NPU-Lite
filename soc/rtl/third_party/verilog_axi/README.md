# AXI width conversion components

Source: https://github.com/alexforencich/verilog-axi
Pinned revision: `516bd5dadc3365b7f9e225d2af8fe0b8d804fe53`.
License: MIT; see COPYING and each source header.

Only `axi_adapter`, `axi_adapter_rd` and `axi_adapter_wr` are included.
Local compatibility patch: two replications in the unreachable EXPAND branch of
`axi_adapter_wr` use `(EXPAND ? M_WORD_WIDTH/S_WORD_WIDTH : 1)` instead of an
unconditionally evaluated zero replication when shrinking. The active branch
behavior is unchanged. This permits strict Verilator 5.048 elaboration.
Upstream now recommends TAXI; this project pins these Verilog interfaces.

Adapters preserve INCR and narrow transfers. Enable forwarded IDs. Native NPU
DMA does not traverse a 64-bit adapter; CPU and peripheral widths remain 64 bit.
