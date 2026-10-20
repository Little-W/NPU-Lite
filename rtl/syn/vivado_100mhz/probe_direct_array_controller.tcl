source [file join [file dirname [info script]] ../../../soc/vivado/fpga_target.tcl]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
set script_dir [file dirname [file normalize [info script]]]
set root [file normalize [file join $script_dir ../../..]]
if {[llength $argv] < 1 || [llength $argv] > 2} {
    error "usage: probe_direct_array_controller.tcl BUILD_DIR ?CONTROLLER_SOURCE?"
}
set out [file normalize [lindex $argv 0]]
file mkdir $out
set_param general.maxThreads 1
set controller_source $root/rtl/engines/matrix/direct/npu_matrix_direct_array_controller.sv
if {[llength $argv] == 2} {
    set controller_source [file normalize [lindex $argv 1]]
}
set sources [list \
    $root/rtl/engines/npu_engine_pkg.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_requant_pipeline.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_array_pkg.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_command_geometry.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_command_config.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_requant_issue.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_l1_interface.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_array_status.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_quant_output_pack.sv \
    $root/rtl/engines/matrix/direct/npu_matrix_direct_profile_store.sv \
    $controller_source]
set snapshots {}
set manifest [open $out/source_sha256.txt w]
foreach source $sources {
    set snapshot $out/[file tail $source]
    file copy -force $source $snapshot
    puts $manifest [exec sha256sum $snapshot]
    lappend snapshots $snapshot
}
close $manifest
create_project -in_memory -part $part_name
read_verilog -sv $snapshots
synth_design -top npu_matrix_direct_array_controller \
    -part $part_name -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name core_clk -period 10 [get_ports clk_i]
set_clock_uncertainty 0.2 [get_clocks core_clk]
set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] [get_ports clk_i]
opt_design
report_utilization -hierarchical -file $out/controller_util.rpt
report_timing_summary -file $out/controller_timing.rpt
report_drc -file $out/controller_drc.rpt
write_checkpoint -force $out/controller.dcp
close_project
exit
