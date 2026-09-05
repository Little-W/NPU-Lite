# Verilator simulation

`upstream_reference/` is the byte-identical Alkaid testbench snapshot. It is
excluded from active file lists because it instantiates `alkaid_soc_top`
directly and leaves the NPU ports unconnected.

The executable milestone will add a small testbench for
`npu_rv64_soc_top`, reuse the ITCM/DTCM memory split format, drive UART, and
terminate on the bare-metal pass/fail marker.
