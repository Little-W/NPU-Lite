# Verilator simulation

`upstream_reference/` is the byte-identical Alkaid testbench snapshot. It is
excluded from active file lists because it instantiates `alkaid_soc_top`
directly and leaves the NPU ports unconnected.

The executable milestone will add a small testbench for
`npu_rv64_soc_top`, reuse the ITCM/DTCM memory split format, drive UART, and
terminate on the bare-metal pass/fail marker.

`tb_npu_soc_write_adapter.sv` is the active self-checking write-path regression.
It covers ordinary CSR/L1 pass-through, multi-beat streaming, all AW attributes,
AW/W independent arrival, random AW/W/B backpressure, WSTRB command assembly,
FIXED2 generation, downstream error retry, reset interruption and AXI payload
stability. Its read-arbitration model also covers a CPU AR arriving with
SUBMIT and an AR held behind a pending generated command AW.

Run it directly with:

```sh
make -C SOC lint-write-adapter
make -C SOC sim-write-adapter
```
