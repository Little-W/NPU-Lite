# Run from repository root.
-f soc/rtl/filelists/alkaid_rtl.f
-f soc/rtl/filelists/npu_rtl.f
soc/rtl/integration/npu_soc_write_adapter.sv
soc/rtl/integration/npu_rv64_soc_top.sv

soc/rtl/third_party/verilog_axi/axi_adapter.v
soc/rtl/third_party/verilog_axi/axi_adapter_rd.v
soc/rtl/third_party/verilog_axi/axi_adapter_wr.v
soc/rtl/alkaid/fabric/alkaid_axi_width_adapter.sv
soc/rtl/alkaid/fabric/alkaid_ddr_wide_fabric.sv
soc/rtl/integration/npu_soc_memory_fabric.sv
