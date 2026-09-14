# Source from the board-level Vivado project after adding npu_rv64_soc_top.
#
# The RTL endpoint is eth_rx_axis_{tdata[63:0],tkeep[7:0],tlast,tvalid,tready}.
# A PHY/board has not been fixed by the SoC RTL, so PHY pins, reference clock,
# reset polarity and the MAC physical interface intentionally remain owned by
# the board project.  This script creates the two vendor IP blocks required to
# drive that endpoint; the block-design connection is made after selecting the
# board-specific MAC physical interface.

proc npu_add_ethernet_rx_ip {} {
  if {[llength [get_ips -quiet npu_tri_mode_ethernet_mac]] == 0} {
    create_ip -name tri_mode_ethernet_mac -vendor xilinx.com -library ip \
      -module_name npu_tri_mode_ethernet_mac
    # The board is wired for GMII.  Disable the optional AXI-Lite/MDIO and
    # statistics interfaces so the generated wrapper has only the ports used
    # by npu_xc7k325t_eth_ddr_top.
    set_property -dict [list \
      CONFIG.Physical_Interface {GMII} \
      CONFIG.Int_Mode_Type {BASEX} \
      CONFIG.Management_Interface {false} \
      CONFIG.Enable_MDIO {false} \
      CONFIG.Statistics_Counters {false} \
      CONFIG.Statistics_Reset {true}] [get_ips npu_tri_mode_ethernet_mac]
  }

  # The MAC RX AXIS width is board/MAC configuration dependent.  Normalize it
  # to the fixed 64-bit DMA endpoint instead of adding width conversion logic
  # to the DMA datapath.
  if {[llength [get_ips -quiet npu_eth_rx_axis_width]] == 0} {
    create_ip -name axis_dwidth_converter -vendor xilinx.com -library ip \
      -module_name npu_eth_rx_axis_width
    set_property -dict [list \
      CONFIG.S_TDATA_NUM_BYTES {1} \
      CONFIG.M_TDATA_NUM_BYTES {8} \
      CONFIG.HAS_TKEEP {1} \
      CONFIG.HAS_TLAST {1}] [get_ips npu_eth_rx_axis_width]
  }

  # Ethernet RX normally runs in the MAC clock domain while the SoC endpoint
  # runs on clk_i.  Keep the CDC in the Vivado interconnect rather than
  # sampling MAC-domain AXIS signals directly in the DMA clock domain.
  if {[llength [get_ips -quiet npu_eth_rx_async_fifo]] == 0} {
    create_ip -name axis_data_fifo -vendor xilinx.com -library ip \
      -module_name npu_eth_rx_async_fifo
    set_property -dict [list \
      CONFIG.IS_ACLK_ASYNC {1} \
      CONFIG.FIFO_DEPTH {1024} \
      CONFIG.TDATA_NUM_BYTES {8} \
      CONFIG.HAS_TKEEP {1} \
      CONFIG.HAS_TLAST {1}] [get_ips npu_eth_rx_async_fifo]
  }

  generate_target all [get_ips {npu_tri_mode_ethernet_mac npu_eth_rx_axis_width npu_eth_rx_async_fifo}]
  puts "NPU Ethernet RX IP generated. Connect MAC RX AXIS -> width converter -> async FIFO -> eth_rx_axis_* top ports."
}

npu_add_ethernet_rx_ip
