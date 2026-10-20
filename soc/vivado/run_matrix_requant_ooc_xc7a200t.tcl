source [file join [file dirname [info script]] fpga_target.tcl]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
if {$argc < 3 || $argc > 4} {
  puts stderr "usage: run_matrix_requant_ooc_xc7a200t.tcl BUILD_DIR JOBS ASSUME_ZERO_INPUT_ZERO_POINT ?ASSUME_Q31_LOW7_ZERO?"
  exit 2
}
set build_dir [file normalize [lindex $argv 0]]
set jobs [lindex $argv 1]
set assume_zero [lindex $argv 2]
set assume_q31 [expr {$argc == 4 ? [lindex $argv 3] : 0}]
set root [file normalize [file join [file dirname [info script]] ../..]]
if {![file exists [file join $root rtl/engines/matrix/direct/npu_matrix_requant_pipeline.sv]]} {
  set root [pwd]
}
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
if {$assume_zero ni {0 1}} {
  error "ASSUME_ZERO_INPUT_ZERO_POINT must be 0 or 1"
}
if {$assume_q31 ni {0 1}} {
  error "ASSUME_Q31_LOW7_ZERO must be 0 or 1"
}
set_param general.maxThreads $jobs
file mkdir $build_dir
create_project -in_memory -part $part_name
read_verilog -sv $root/rtl/engines/matrix/direct/npu_matrix_requant_pipeline.sv
synth_design -top npu_matrix_requant_pipeline -part $part_name \
  -mode out_of_context -flatten_hierarchy rebuilt \
  -generic LANES=16 -generic ACTIVATION_SUM_BITS=21 \
  -generic ASSUME_ZERO_INPUT_ZERO_POINT=$assume_zero \
  -generic ASSUME_Q31_LOW7_ZERO=$assume_q31
create_clock -name core_clk -period 8.333 [get_ports clk_i]
set_clock_uncertainty 0.235 [get_clocks core_clk]
opt_design
report_utilization -file $build_dir/utilization.rpt
report_timing_summary -delay_type min_max -file $build_dir/timing.rpt
report_timing -max_paths 20 -path_type full -file $build_dir/paths.rpt
write_checkpoint -force $build_dir/design.dcp
close_project
exit
