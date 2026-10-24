source [file join [file dirname [info script]] ../../../soc/vivado/fpga_target.tcl]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
set script_dir [file dirname [file normalize [info script]]]
set root [file normalize [file join $script_dir ../../..]]
if {[llength $argv] < 1 || [llength $argv] > 2} {
    error "usage: probe_reconfigurable_matrix_vector_array.tcl BUILD_DIR ?W4A8_ONLY?"
}
set out [file normalize [lindex $argv 0]]
set w4a8_only 0
if {[llength $argv] == 2} {
    set w4a8_only [lindex $argv 1]
}
file mkdir $out
set_param general.maxThreads 2

set sources [list \
    $root/rtl/common/npu_sync_sdp_ram.sv \
    $root/rtl/common/npu_sync_fifo.sv \
    $root/rtl/engines/npu_engine_pkg.sv \
    $root/rtl/engines/matrix/array/npu_matrix_base_mul4x8.sv \
    $root/rtl/engines/matrix/array/npu_matrix_segmented_adder64.sv \
    $root/rtl/engines/matrix/array/npu_matrix_outer_pe.sv \
    $root/rtl/engines/matrix/array/npu_matrix_parallel_pkg.sv $root/rtl/engines/matrix/array/npu_matrix_parallel_pe_bank.sv $root/rtl/engines/matrix/array/npu_matrix_time_multiplexed_array.sv $root/rtl/engines/matrix/array/npu_reconfigurable_matrix_vector_array.sv \
    $script_dir/reconfigurable_matrix_vector_array_probe.sv]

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
synth_design -top npu_reconfigurable_matrix_vector_array_probe \
    -generic W4A8_ONLY=$w4a8_only \
    -part $part_name -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name core_clk -period 10 [get_ports clk_i]
set_clock_uncertainty 0.2 [get_clocks core_clk]
set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] [get_ports clk_i]
set_input_delay -clock core_clk 1.0 \
    [get_ports -filter {NAME != clk_i && DIRECTION == IN}]
set_output_delay -clock core_clk 1.0 \
    [get_ports -filter {DIRECTION == OUT}]
opt_design
report_utilization -hierarchical -file $out/utilization.rpt
report_timing_summary -file $out/timing.rpt
report_drc -file $out/drc.rpt
write_checkpoint -force $out/design.dcp
close_project
exit
