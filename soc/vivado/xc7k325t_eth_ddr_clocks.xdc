###############################################################################
## xc7k325tffg900-2 board clocks and Ethernet configuration
## The physical pin map is in xc7k325t_eth_ddr_pins.xdc.
###############################################################################
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

set_property IOSTANDARD LVCMOS33 [get_ports sys_rst_n]
set_property PACKAGE_PIN B13 [get_ports sys_rst_n]
set_property IOSTANDARD LVCMOS33 [get_ports e_rxc]
set_property PACKAGE_PIN C25 [get_ports e_rxc]
set_property IOSTANDARD LVCMOS33 [get_ports e_rxdv]
set_property PACKAGE_PIN F25 [get_ports e_rxdv]
set_property IOSTANDARD LVCMOS33 [get_ports e_rxer]
set_property PACKAGE_PIN F26 [get_ports e_rxer]
set_property IOSTANDARD LVCMOS33 [get_ports e_txc]
set_property PACKAGE_PIN D27 [get_ports e_txc]
set_property IOSTANDARD LVCMOS33 [get_ports e_gtxc]
set_property PACKAGE_PIN D26 [get_ports e_gtxc]
set_property IOSTANDARD LVCMOS33 [get_ports e_txen]
set_property PACKAGE_PIN E28 [get_ports e_txen]
set_property IOSTANDARD LVCMOS33 [get_ports e_txer]
set_property PACKAGE_PIN E25 [get_ports e_txer]
set_property IOSTANDARD LVCMOS33 [get_ports e_reset]
set_property PACKAGE_PIN A27 [get_ports e_reset]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[0]}]
set_property PACKAGE_PIN F23 [get_ports {e_rxd[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[1]}]
set_property PACKAGE_PIN E23 [get_ports {e_rxd[1]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[2]}]
set_property PACKAGE_PIN E24 [get_ports {e_rxd[2]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[3]}]
set_property PACKAGE_PIN D23 [get_ports {e_rxd[3]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[4]}]
set_property PACKAGE_PIN A23 [get_ports {e_rxd[4]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[5]}]
set_property PACKAGE_PIN B23 [get_ports {e_rxd[5]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[6]}]
set_property PACKAGE_PIN B24 [get_ports {e_rxd[6]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_rxd[7]}]
set_property PACKAGE_PIN D24 [get_ports {e_rxd[7]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[0]}]
set_property PACKAGE_PIN B27 [get_ports {e_txd[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[1]}]
set_property PACKAGE_PIN D28 [get_ports {e_txd[1]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[2]}]
set_property PACKAGE_PIN B28 [get_ports {e_txd[2]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[3]}]
set_property PACKAGE_PIN B29 [get_ports {e_txd[3]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[4]}]
set_property PACKAGE_PIN B30 [get_ports {e_txd[4]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[5]}]
set_property PACKAGE_PIN C29 [get_ports {e_txd[5]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[6]}]
set_property PACKAGE_PIN C30 [get_ports {e_txd[6]}]
set_property IOSTANDARD LVCMOS33 [get_ports {e_txd[7]}]
set_property PACKAGE_PIN D29 [get_ports {e_txd[7]}]

# The packaged MIG-generated XDC owns the 200 MHz differential sys_clk_p
# definition.  Only the board-level Ethernet clocks and the 125 MHz derived
# shell clock are declared here.
create_clock -name eth_rx_clk -period 8.000 [get_ports e_rxc]
create_clock -name eth_tx_clk_in -period 40.000 [get_ports e_txc]
# Keep these shell-level clocks as direct constraints.  The packaged IP XDC
# files describe the internal MMCM/PLL relationships; using direct clocks here
# avoids relying on generated-clock source pins that are black boxes during
# top-level synthesis.  CDC is implemented by the AXIS async FIFO and AXI
# clock-converter IP, so no top-level false-path Tcl or unsupported conditionals
# are needed in this board file.
create_clock -name soc_clk_125 -period 8.000 [get_pins u_soc_clk_wiz/clk_out1]
create_clock -name eth_gtx_clk -period 8.000 [get_ports e_gtxc]
