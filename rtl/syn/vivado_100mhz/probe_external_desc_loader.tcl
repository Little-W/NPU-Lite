source [file join [file dirname [info script]] npu_ooc_config.tcl]
set ooc_config [npu_ooc_config]
set period_ns [dict get $ooc_config period_ns]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
if {[llength $argv] < 3 || [llength $argv] > 6} {
  error "usage: probe_external_desc_loader.tcl REPO_ROOT RTL_SOURCE BUILD_DIR ?DESC_CONTEXT_W? ?DESC_CACHE_ENTRIES? ?PERIOD_NS?"
}
set root [file normalize [lindex $argv 0]]
set source [file normalize [lindex $argv 1]]
set out [file normalize [lindex $argv 2]]
set context_w 2048
if {[llength $argv] >= 4} {
  set context_w [lindex $argv 3]
}
set cache_entries 512
if {[llength $argv] >= 5} {
  set context_w [lindex $argv 3]
  set cache_entries [lindex $argv 4]
}
if {[llength $argv] == 6} {set period_ns [lindex $argv 5]}
if {![string is double -strict $period_ns] || !($period_ns>=1 && $period_ns<=1000)} {
  error "PERIOD_NS must be finite and in 1..1000 ns"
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
puts $clock_file "create_clock -name core_clk -period $period_ns \[get_ports clk_i\]"
puts $clock_file "set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] \[get_ports clk_i\]"
puts $clock_file {set_clock_uncertainty 0.200 [get_clocks core_clk]}
puts $clock_file {set_false_path -from [get_ports reset_n]}
puts $clock_file {set_input_delay 1.000 -clock core_clk [get_ports -filter {DIRECTION == IN && NAME != clk_i && NAME != reset_n}]}
puts $clock_file {set_output_delay 1.000 -clock core_clk [all_outputs]}
close $clock_file
read_xdc $clock_xdc
synth_design -top npu_external_desc_loader \
  -generic [list DESC_CONTEXT_W=$context_w DESC_CACHE_ENTRIES=$cache_entries] \
  -part $part_name -mode out_of_context \
  -flatten_hierarchy rebuilt
opt_design
report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -file $out/utilization_hier.rpt
report_timing_summary -delay_type min_max -report_unconstrained -file $out/timing.rpt
report_timing -delay_type max -max_paths 32 -file $out/setup_paths.rpt
set fd [open $out/bram_output_registers.tsv w]
puts $fd "cell\tDOA_REG\tDOB_REG"
foreach cell [get_cells -quiet -hierarchical -filter {NAME =~ *u_descriptor_payload_ram* && REF_NAME =~ RAMB*}] {
  puts $fd "$cell\t[get_property DOA_REG $cell]\t[get_property DOB_REG $cell]"
}
close $fd
set fd [open $out/summary.txt w]
puts $fd "stage=post_synth diagnosis_only=1 part=$part_name period_ns=$period_ns context_w=$context_w cache_entries=$cache_entries"
set worst [lindex [get_timing_paths -setup -max_paths 1] 0]
puts $fd "WNS_ns=[get_property SLACK $worst]"
puts $fd "start=[get_property STARTPOINT_PIN $worst]"
puts $fd "end=[get_property ENDPOINT_PIN $worst]"
close $fd
report_drc -file $out/drc.rpt
write_checkpoint -force $out/design.dcp
close_project
exit
