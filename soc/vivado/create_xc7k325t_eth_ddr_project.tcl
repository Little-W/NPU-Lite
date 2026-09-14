###############################################################################
## Create the xc7k325tffg900-2 Ethernet -> UDP -> AXIS -> NPU DMA -> DDR3
## project.
##
## This flow intentionally uses Vivado's packaged MIG 7 Series IP.  The
## reference archive contains generated MIG RTL, but that RTL is a simulation /
## reference artifact and is not copied into this repository's default
## filelist.  The no-argument flow derives the MIG wizard project file from
## Vivado's installed xc7k325tffg900-2 profile and the checked-in board pins;
## an explicit wizard XML/PRJ may also be supplied:
##
##   Vivado 2024.2 -> IP Catalog -> MIG 7 Series ->
##   xc7k325tffg900-2, DDR3, 4Gb x16, 64-bit, 200 MHz differential refclk,
##   4:1 UI ratio, native interface.
##
## Usage (fully configured project):
##   vivado -mode batch -source soc/vivado/create_xc7k325t_eth_ddr_project.tcl \
##     -tclargs /absolute/path/to/mig_7series_0.xml
##
## Usage (automatic board-profile generation):
##   vivado -mode batch -source soc/vivado/create_xc7k325t_eth_ddr_project.tcl
##
## With no XML the script derives a native-interface MIG wizard project file
## from Vivado's xc7k325tffg900-2 board profile and the checked-in board pin
## map, then generates the real MIG IP.  If the Vivado installation does not
## contain that profile, it falls back to an explicit open-only stub and writes
## MIG_CONFIGURATION_REQUIRED.txt.  This script never launches synthesis or
## implementation.
###############################################################################

set script_dir [file normalize [file dirname [info script]]]
set repo_root  [file normalize [file join $script_dir .. ..]]
set project_dir [file join $repo_root .work vivado_xc7k325t_eth_ddr]
set project_name "npu_xc7k325t_eth_ddr"
set part "xc7k325tffg900-2"

if {$argc > 1} {
  puts "ERROR: pass no arguments or the MIG wizard XML as the only -tclargs argument"
  return -code error "invalid MIG XML argument count"
}
set mig_configured [expr {$argc == 1}]
set mig_auto [expr {$argc == 0}]
set mig_xml ""
set mig_source ""
if {$mig_configured} {
  set mig_xml [file normalize [lindex $argv 0]]
  if {![file exists $mig_xml] || ![file isfile $mig_xml]} {
    return -code error "MIG XML does not exist: $mig_xml"
  }
  set mig_source "user supplied XML"
}

# Build a MIG wizard .prj for the board when the archive did not carry one.
# Vivado's packaged MIG accepts this XML dialect, and the template supplies
# the controller timing/mode fields; only the component part, native port and
# the verified board pin selection are replaced here.  Keeping this procedure
# in the project recipe makes the exported project self-contained while still
# using the official mig_7series IP generator.
proc npu_make_board_mig_prj {template output pins_file} {
  array set pin {}
  array set ios {}
  array set slew {}
  array set vaux {}
  set pf [open $pins_file r]
  while {[gets $pf line] >= 0} {
    if {[regexp {set_property[ \t]+IOSTANDARD[ \t]+([^ \t]+).*get_ports[ \t]+\{([^\}]*)\}} $line -> value port]} {
      set ios($port) $value
    } elseif {[regexp {set_property[ \t]+SLEW[ \t]+([^ \t]+).*get_ports[ \t]+\{([^\}]*)\}} $line -> value port]} {
      set slew($port) $value
    } elseif {[regexp {set_property[ \t]+VCCAUX_IO[ \t]+([^ \t]+).*get_ports[ \t]+\{([^\}]*)\}} $line -> value port]} {
      set vaux($port) $value
    } elseif {[regexp {set_property[ \t]+PACKAGE_PIN[ \t]+([^ \t]+).*get_ports[ \t]+\{([^\}]*)\}} $line -> value port]} {
      set pin($port) $value
    }
  }
  close $pf

  file mkdir [file dirname $output]
  set inf [open $template r]
  set outf [open $output w]
  set in_pin_selection 0
  while {[gets $inf line] >= 0} {
    if {[string match *<PinSelection>* $line]} {
      puts $outf $line
      foreach port [array names pin] {
        if {[info exists ios($port)]} { set iostandard $ios($port) } else { set iostandard "SSTL15" }
        if {[info exists slew($port)]} { set pin_slew $slew($port) } else { set pin_slew "FAST" }
        if {[info exists vaux($port)]} { set pin_vaux $vaux($port) } else { set pin_vaux "NORMAL" }
        puts $outf [format {      <Pin IN_TERM="" IOSTANDARD="%s" PADName="%s" SLEW="%s" VCCAUX_IO="%s" name="%s"/>} \
          $iostandard $pin($port) $pin_slew $pin_vaux $port]
      }
      puts $outf {      <Pin IN_TERM="" IOSTANDARD="DIFF_SSTL15" PADName="AH10" SLEW="" VCCAUX_IO="DONTCARE" name="sys_clk_n"/>}
      puts $outf {      <Pin IN_TERM="" IOSTANDARD="DIFF_SSTL15" PADName="AG10" SLEW="" VCCAUX_IO="DONTCARE" name="sys_clk_p"/>}
      set in_pin_selection 1
      continue
    }
    if {$in_pin_selection} {
      if {[string match *</PinSelection>* $line]} {
        puts $outf $line
        set in_pin_selection 0
      }
      continue
    }
    regsub {<ModuleName>[^<]*</ModuleName>} $line {<ModuleName>npu_mig_7series_0</ModuleName>} line
    regsub {<MemoryDevice>[^<]*</MemoryDevice>} $line {<MemoryDevice>DDR3_SDRAM/Components/MT41J256M16XX-107</MemoryDevice>} line
    regsub {<SysResetPolarity>[^<]*</SysResetPolarity>} $line {<SysResetPolarity>ACTIVE LOW</SysResetPolarity>} line
    regsub {<PortInterface>[^<]*</PortInterface>} $line {<PortInterface>Native</PortInterface>} line
    regsub {<Pin Bank="[^"]*" PADName="[^"]*" name="sys_clk_p/n"/>} $line {<Pin Bank="33" PADName="AG10/AH10(CC_P/N)" name="sys_clk_p/n"/>} line
    puts $outf $line
  }
  close $inf
  close $outf
}

# Vivado's read_verilog -f command reads a file list into the current in-
# memory design, but does not persist every entry in a project source set.
# Expand the repository lists explicitly so the exported .xpr contains the
# complete SoC (including the UDP parser used by the board shell) and so a
# later synth_1 run sees the same sources as the initial project creation.
proc npu_expand_filelist {file_name} {
  global repo_root npu_include_dirs
  set result {}
  set fh [open $file_name r]
  while {[gets $fh line] >= 0} {
    set line [string trim $line]
    if {$line eq "" || [string match "#*" $line]} {
      continue
    }
    if {[string match "+incdir+*" $line]} {
      set inc_dir [string range $line 8 end]
      if {[file pathtype $inc_dir] ne "absolute"} {
        set inc_dir [file join $repo_root $inc_dir]
      }
      lappend npu_include_dirs [file normalize $inc_dir]
      continue
    }
    if {[string match "-f *" $line]} {
      set nested [string trim [string range $line 2 end]]
      if {[file pathtype $nested] ne "absolute"} {
        set nested [file join $repo_root $nested]
      }
      lappend result {*}[npu_expand_filelist [file normalize $nested]]
    } elseif {[string match "*.sv" $line] || [string match "*.v" $line]} {
      lappend result [file normalize [file join $repo_root $line]]
    }
  }
  close $fh
  return $result
}

create_project $project_name $project_dir -part $part -force
set_property target_language Verilog [current_project]
set_property simulator_language Mixed [current_project]
set_property XPM_LIBRARIES {XPM_CDC XPM_MEMORY} [current_project]

if {$mig_auto} {
  # In batch mode Vivado often reports .../bin/unwrapped/lnx64.o/vivado.
  set vivado_root [file normalize [file join [file dirname [info nameofexecutable]] .. .. ..]]
  set board_profile [file join $vivado_root data xhub boards XilinxBoardStore boards Xilinx kc705 1.7 mig_2g.prj]
  if {![file exists $board_profile]} {
    set board_profile [file join $vivado_root data xhub boards XilinxBoardStore boards Xilinx kc705 1.6 mig_2g.prj]
  }
  if {[file exists $board_profile]} {
    set mig_xml [file join $project_dir npu_xc7k325t_eth_ddr_mig.prj]
    npu_make_board_mig_prj $board_profile $mig_xml \
      [file join $repo_root soc vivado xc7k325t_eth_ddr_pins.xdc]
    set mig_configured 1
    set mig_source "auto-generated from [file tail $board_profile] and the checked-in board pin map"
  } else {
    puts "WARNING: Vivado K7 board MIG profile not found; using the open-only MIG stub"
  }
}

# The repository filelist pulls in the canonical NPU and Alkaid sources once;
# integration_rtl.f adds the SoC shell and write adapter.  Paths in these
# filelists are repository-root relative, so read them from repo_root.
cd $repo_root
set npu_include_dirs {}
set soc_sources [npu_expand_filelist [file join $repo_root soc rtl filelists integration_rtl.f]]
add_files -fileset sources_1 -norecurse $soc_sources
set_property include_dirs [lsort -unique $npu_include_dirs] [get_filesets sources_1]
add_files -fileset sources_1 -norecurse [list \
  soc/rtl/integration/npu_xc7k325t_eth_ddr_top.sv \
  rtl/integration/npu_mig_axi64_bridge.sv]

# Create the board IPs used by npu_xc7k325t_eth_ddr_top.  The helper also
# fixes the MAC to GMII and makes the CDC FIFO 64-bit with TKEEP/TLAST.
source soc/vivado/add_ethernet_rx_ip.tcl

# The MIG UI clock is 200 MHz for the board profile.  Keep all SoC and GMII
# logic at 125 MHz in a dedicated Clock Wizard, then cross only the DDR AXI
# channel back into the MIG UI domain with the Xilinx AXI clock converter.
create_ip -name clk_wiz -vendor xilinx.com -library ip \
  -module_name npu_clk_wiz_125
set_property -dict [list \
  CONFIG.PRIM_IN_FREQ {200.000} \
  CONFIG.CLKIN1_JITTER_PS {50.0} \
  CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {125.000} \
  CONFIG.USE_RESET {true} \
  CONFIG.USE_LOCKED {true} \
  CONFIG.RESET_TYPE {ACTIVE_HIGH}] [get_ips npu_clk_wiz_125]

create_ip -name axi_clock_converter -vendor xilinx.com -library ip \
  -module_name npu_ddr_axi_clock_conv
set_property -dict [list \
  CONFIG.PROTOCOL {AXI4} \
  CONFIG.DATA_WIDTH {64} \
  CONFIG.ADDR_WIDTH {64} \
  CONFIG.ID_WIDTH {2} \
  CONFIG.ACLK_ASYNC {1} \
  CONFIG.SYNCHRONIZATION_STAGES {4} \
  CONFIG.SI_CLK.FREQ_HZ {125000000} \
  CONFIG.MI_CLK.FREQ_HZ {200000000}] [get_ips npu_ddr_axi_clock_conv]

if {$mig_configured} {
  create_ip -name mig_7series -vendor xilinx.com -library ip \
    -module_name npu_mig_7series_0
  set_property -dict [list \
    CONFIG.XML_INPUT_FILE $mig_xml \
    CONFIG.RESET_BOARD_INTERFACE {Custom} \
    CONFIG.BOARD_MIG_PARAM {Custom} \
    CONFIG.MIG_DONT_TOUCH_PARAM {Custom}] [get_ips npu_mig_7series_0]
} else {
  # Keep the project directly openable even though the supplied archive did
  # not contain the MIG wizard XML.  This stub deliberately holds the SoC in
  # reset and all DDR app handshakes inactive; it is replaced by the generated
  # MIG wrapper on the XML-configured run below.
  set mig_stub [file join $project_dir npu_mig_7series_0_stub.sv]
  set fh [open $mig_stub w]
  puts $fh {// Temporary open-only placeholder. Do not synthesize this file.
module npu_mig_7series_0 (
  inout wire [63:0] ddr3_dq,
  inout wire [7:0] ddr3_dqs_n,
  inout wire [7:0] ddr3_dqs_p,
  output wire [14:0] ddr3_addr,
  output wire [2:0] ddr3_ba,
  output wire ddr3_ras_n, output wire ddr3_cas_n, output wire ddr3_we_n,
  output wire ddr3_reset_n,
  output wire [0:0] ddr3_ck_p, output wire [0:0] ddr3_ck_n,
  output wire [0:0] ddr3_cke, output wire [0:0] ddr3_cs_n,
  output wire [7:0] ddr3_dm, output wire [0:0] ddr3_odt,
  input wire sys_clk_p, input wire sys_clk_n, input wire sys_rst,
  input wire [28:0] app_addr, input wire [2:0] app_cmd,
  input wire app_en, input wire [511:0] app_wdf_data,
  input wire app_wdf_end, input wire [63:0] app_wdf_mask,
  input wire app_wdf_wren,
  output wire [511:0] app_rd_data, output wire app_rd_data_end,
  output wire app_rd_data_valid, output wire app_rdy,
  output wire app_wdf_rdy, input wire app_sr_req,
  input wire app_ref_req, input wire app_zq_req,
  output wire app_sr_active, output wire app_ref_ack, output wire app_zq_ack,
  output wire ui_clk, output wire ui_clk_sync_rst,
  output wire init_calib_complete
);
  assign ddr3_addr = 15'b0;
  assign ddr3_ba = 3'b0;
  assign ddr3_ras_n = 1'b1;
  assign ddr3_cas_n = 1'b1;
  assign ddr3_we_n = 1'b1;
  assign ddr3_reset_n = 1'b0;
  assign ddr3_ck_p = 1'b0;
  assign ddr3_ck_n = 1'b0;
  assign ddr3_cke = 1'b0;
  assign ddr3_cs_n = 1'b1;
  assign ddr3_dm = 8'b0;
  assign ddr3_odt = 1'b0;
  assign app_rd_data = 512'b0;
  assign app_rd_data_end = 1'b0;
  assign app_rd_data_valid = 1'b0;
  assign app_rdy = 1'b0;
  assign app_wdf_rdy = 1'b0;
  assign app_sr_active = 1'b0;
  assign app_ref_ack = 1'b0;
  assign app_zq_ack = 1'b0;
  assign ui_clk = sys_clk_p;
  assign ui_clk_sync_rst = 1'b1;
  assign init_calib_complete = 1'b0;
endmodule}
  close $fh
  add_files -fileset sources_1 -norecurse $mig_stub
  set marker [file join $project_dir MIG_CONFIGURATION_REQUIRED.txt]
  set mf [open $marker w]
  puts $mf "This project was exported without a MIG wizard XML."
  puts $mf "npu_mig_7series_0_stub.sv is an open-only placeholder and is not synthesizable for DDR."
  puts $mf "Run Vivado 2024.2 MIG 7 Series for xc7k325tffg900-2, DDR3 64-bit, 200 MHz refclk, 4:1 UI."
  puts $mf "Export the wizard XML, then rerun create_xc7k325t_eth_ddr_project.tcl with that XML as -tclargs."
  close $mf
}

set_property top npu_xc7k325t_eth_ddr_top [current_fileset]
add_files -fileset constrs_1 -norecurse [list \
  soc/vivado/xc7k325t_eth_ddr_pins.xdc \
  soc/vivado/xc7k325t_eth_ddr_clocks.xdc]
update_compile_order -fileset sources_1

set generated_ips [list npu_tri_mode_ethernet_mac \
  npu_eth_rx_axis_width npu_eth_rx_async_fifo npu_clk_wiz_125 \
  npu_ddr_axi_clock_conv]
if {$mig_configured} {
  lappend generated_ips npu_mig_7series_0
}
generate_target all [get_ips $generated_ips]
puts "INFO: project created at $project_dir"
puts "INFO: top = npu_xc7k325t_eth_ddr_top, part = $part"
if {$mig_configured} {
  puts "INFO: MIG is configured from $mig_xml"
  puts "INFO: MIG source = $mig_source"
} else {
  puts "WARNING: MIG XML was not supplied; project is open-only until the stub is replaced"
  puts "INFO: see [file join $project_dir MIG_CONFIGURATION_REQUIRED.txt]"
}
puts "INFO: synthesis/implementation were not run; apply the timing/area gate first"
