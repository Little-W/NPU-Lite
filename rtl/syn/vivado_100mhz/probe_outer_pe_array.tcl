set script_dir [file dirname [file normalize [info script]]]
set root [file normalize [file join $script_dir ../../..]]
if {[llength $argv] < 1 || [llength $argv] > 3} {
    error "usage: probe_outer_pe_array.tcl BUILD_DIR ?OUTER_ARRAY_SOURCE? ?OUTER_PE_SOURCE?"
}
set out [file normalize [lindex $argv 0]]
file mkdir $out
set_param general.maxThreads 2
set outer_array_source $root/rtl/engines/matrix/npu_matrix_outer_pe_array.sv
set outer_pe_source $root/rtl/engines/matrix/npu_matrix_outer_pe.sv
if {[llength $argv] == 2} {
    set outer_array_source [file normalize [lindex $argv 1]]
} elseif {[llength $argv] == 3} {
    set outer_array_source [file normalize [lindex $argv 1]]
    set outer_pe_source [file normalize [lindex $argv 2]]
}
set sources [list $root/rtl/engines/npu_engine_pkg.sv \
    $root/rtl/engines/matrix/npu_matrix_base_mul4.sv \
    $root/rtl/engines/matrix/npu_matrix_segmented_adder64.sv \
    $outer_pe_source \
    $outer_array_source \
    $script_dir/outer_pe_array_probe.sv]
set snapshots {}
set manifest [open $out/source_sha256.txt w]
foreach source $sources {
    set snapshot $out/[file tail $source]
    file copy -force $source $snapshot
    puts $manifest [exec sha256sum $snapshot]
    lappend snapshots $snapshot
}
close $manifest
create_project -in_memory -part xc7a200tfbg484-3
read_verilog -sv $snapshots
synth_design -top npu_outer_pe_array_probe -part xc7a200tfbg484-3 \
    -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name core_clk -period 10 [get_ports clk_i]
set_clock_uncertainty 0.2 [get_clocks core_clk]
set_property HD.CLK_SRC BUFGCTRL_X0Y0 [get_ports clk_i]
set_input_delay -clock core_clk 1.0 \
    [get_ports -filter {NAME != clk_i && DIRECTION == IN}]
set_output_delay -clock core_clk 1.0 \
    [get_ports -filter {DIRECTION == OUT}]
opt_design
report_utilization -hierarchical -file $out/array_util.rpt
report_timing_summary -file $out/array_timing.rpt
report_drc -file $out/array_drc.rpt
write_checkpoint -force $out/array.dcp
close_project
exit
