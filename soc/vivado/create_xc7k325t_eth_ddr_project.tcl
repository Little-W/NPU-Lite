###############################################################################
## Create the xc7k325tffg900-2 Ethernet -> UDP -> AXIS -> NPU DMA -> DDR3
## project.
##
## This flow intentionally uses Vivado's packaged MIG 7 Series IP.  The
## reference archive contains generated MIG RTL, but that RTL is a simulation /
## reference artifact and is not copied into this repository's default
## filelist.  MIG's GUI must first export its XML configuration for this board:
##
##   Vivado 2024.2 -> IP Catalog -> MIG 7 Series ->
##   xc7k325tffg900-2, DDR3, 4Gb x16, 64-bit, 200 MHz differential refclk,
##   4:1 UI ratio, native interface.
##
## Usage:
##   vivado -mode batch -source soc/vivado/create_xc7k325t_eth_ddr_project.tcl \
##     -tclargs /absolute/path/to/mig_7series_0.xml
##
## The XML path is mandatory because MIG stores the memory pin geometry and
## timing contract in that wizard-generated file.  This script only creates
## the IP and project; it never launches synthesis or implementation.
###############################################################################

set script_dir [file normalize [file dirname [info script]]]
set repo_root  [file normalize [file join $script_dir .. ..]]
set project_dir [file join $repo_root .work vivado_xc7k325t_eth_ddr]
set project_name "npu_xc7k325t_eth_ddr"
set part "xc7k325tffg900-2"

if {$argc != 1} {
  puts "ERROR: pass the MIG wizard XML as the only -tclargs argument"
  return -code error "missing MIG XML configuration"
}
set mig_xml [file normalize [lindex $argv 0]]
if {![file exists $mig_xml] || ![file isfile $mig_xml]} {
  return -code error "MIG XML does not exist: $mig_xml"
}

create_project $project_name $project_dir -part $part -force
set_property target_language Verilog [current_project]
set_property simulator_language Mixed [current_project]
set_property XPM_LIBRARIES {XPM_CDC XPM_MEMORY} [current_project]

# The repository filelist pulls in the canonical NPU and Alkaid sources once;
# integration_rtl.f adds the SoC shell and write adapter.  Paths in these
# filelists are repository-root relative, so read them from repo_root.
cd $repo_root
read_verilog -sv -f soc/rtl/filelists/integration_rtl.f
add_files -fileset sources_1 -norecurse [list \
  soc/rtl/integration/npu_xc7k325t_eth_ddr_top.sv \
  rtl/integration/npu_mig_axi64_bridge.sv]

# Create the board IPs used by npu_xc7k325t_eth_ddr_top.  The helper also
# fixes the MAC to GMII and makes the CDC FIFO 64-bit with TKEEP/TLAST.
source soc/vivado/add_ethernet_rx_ip.tcl

create_ip -name mig_7series -vendor xilinx.com -library ip \
  -module_name npu_mig_7series_0
set_property -dict [list \
  CONFIG.XML_INPUT_FILE $mig_xml \
  CONFIG.RESET_BOARD_INTERFACE {Custom} \
  CONFIG.BOARD_MIG_PARAM {Custom} \
  CONFIG.MIG_DONT_TOUCH_PARAM {Custom}] [get_ips npu_mig_7series_0]

set_property top npu_xc7k325t_eth_ddr_top [current_fileset]
add_files -fileset constrs_1 -norecurse [list \
  soc/vivado/xc7k325t_eth_ddr_pins.xdc \
  soc/vivado/xc7k325t_eth_ddr_clocks.xdc]
update_compile_order -fileset sources_1

generate_target all [get_ips {npu_tri_mode_ethernet_mac \
  npu_eth_rx_axis_width npu_eth_rx_async_fifo npu_mig_7series_0}]
puts "INFO: project created at $project_dir"
puts "INFO: top = npu_xc7k325t_eth_ddr_top, part = $part"
puts "INFO: synthesis/implementation were not run; apply the timing/area gate first"
