source [file join [file dirname [info script]] ../../../soc/vivado/fpga_target.tcl]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
if {[llength $argv] < 3 || [llength $argv] > 5} {
  error "usage: probe_external_desc_loader.tcl REPO_ROOT RTL_SOURCE BUILD_DIR ?DESC_CONTEXT_W? ?DESC_CACHE_ENTRIES?"
}
set root [file normalize [lindex $argv 0]]
set source [file normalize [lindex $argv 1]]
set out [file normalize [lindex $argv 2]]
set context_w 2048
if {[llength $argv] == 4} {
  set context_w [lindex $argv 3]
}
set cache_entries 512
if {[llength $argv] == 5} {
  set context_w [lindex $argv 3]
  set cache_entries [lindex $argv 4]
}
if {$context_w < 1728 || $context_w > 2048 || ($context_w % 64) != 0} {
  error "DESC_CONTEXT_W must be a 64-bit multiple from 1728 through 2048"
}
if {$cache_entries < 64 || ($cache_entries & ($cache_entries - 1)) != 0} {
  error "DESC_CACHE_ENTRIES must be a power of two at least 64"
}
file mkdir $out

set_param general.maxThreads 2
set pkg_snapshot $out/npu_rtl_pkg.sv
set ram_snapshot $out/npu_sync_sdp_ram.sv
set rtl_snapshot $out/npu_external_desc_loader.sv
file copy -force $root/rtl/npu_rtl_pkg.sv $pkg_snapshot
file copy -force $source $rtl_snapshot
file copy -force $root/rtl/common/npu_sync_sdp_ram.sv $ram_snapshot
set manifest [open $out/source_sha256.txt w]
puts $manifest [exec sha256sum $pkg_snapshot]
puts $manifest [exec sha256sum $rtl_snapshot]
puts $manifest [exec sha256sum $ram_snapshot]
close $manifest

create_project -in_memory -part $part_name
read_verilog -sv [list $pkg_snapshot $ram_snapshot $rtl_snapshot]
set clock_xdc $out/core_clock.xdc
set clock_file [open $clock_xdc w]
puts $clock_file {create_clock -name core_clk -period 10 [get_ports clk_i]}
puts $clock_file {set_clock_uncertainty 0.2 [get_clocks core_clk]}
close $clock_file
read_xdc $clock_xdc
synth_design -top npu_external_desc_loader \
  -generic [list DESC_CONTEXT_W=$context_w DESC_CACHE_ENTRIES=$cache_entries] \
  -part $part_name -mode out_of_context \
  -flatten_hierarchy rebuilt
set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] [get_ports clk_i]
set data_inputs [get_ports -quiet -filter {
  DIRECTION == IN && NAME != clk_i && NAME != reset_n
}]
if {[llength $data_inputs] > 0} {
  set_input_delay 1.0 -clock core_clk $data_inputs
}
set data_outputs [get_ports -quiet -filter {DIRECTION == OUT}]
if {[llength $data_outputs] > 0} {
  set_output_delay 1.0 -clock core_clk $data_outputs
}
opt_design
report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -file $out/utilization_hier.rpt
report_timing_summary -file $out/timing.rpt
report_drc -file $out/drc.rpt
write_checkpoint -force $out/design.dcp
close_project
exit
