source [file join [file dirname [info script]] ../../../soc/vivado/fpga_target.tcl]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
set script_dir [file dirname [file normalize [info script]]]
set root [file normalize [file join $script_dir ../../..]]
if {[llength $argv] != 1} { error "usage: probe_outer_pe.tcl BUILD_DIR" }
set out [file normalize [lindex $argv 0]]
file mkdir $out
set_param general.maxThreads 1
set sources [list $root/rtl/engines/npu_engine_pkg.sv \
    $root/rtl/engines/matrix/array/npu_matrix_base_mul4x8.sv \
    $root/rtl/engines/matrix/array/npu_matrix_segmented_adder64.sv \
    $root/rtl/engines/matrix/array/npu_matrix_outer_pe.sv \
    $script_dir/outer_pe_probe.sv]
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
synth_design -top npu_outer_pe_probe -part $part_name \
    -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name core_clk -period 10 [get_ports clk_i]
set_clock_uncertainty 0.2 [get_clocks core_clk]
opt_design
report_utilization -hierarchical -file $out/pe_nodsp_util.rpt
report_timing_summary -file $out/pe_nodsp_timing.rpt
write_checkpoint -force $out/pe_nodsp.dcp
close_project
exit
