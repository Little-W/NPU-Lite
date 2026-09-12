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

  generate_target all [get_ips {npu_tri_mode_ethernet_mac npu_eth_rx_axis_width}]
  puts "NPU Ethernet RX IP generated. Connect MAC RX AXIS -> npu_eth_rx_axis_width -> eth_rx_axis_* top ports."
}

npu_add_ethernet_rx_ip
