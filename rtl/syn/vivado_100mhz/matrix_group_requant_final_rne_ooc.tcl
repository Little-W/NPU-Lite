if {$argc != 5} {
  puts stderr "usage: group_requant_final_rne_ooc.tcl SOURCE BUILD_DIR PART PERIOD_NS JOBS"
  exit 2
}

set source_path [file normalize [lindex $argv 0]]
set build_dir [file normalize [lindex $argv 1]]
set part_name [lindex $argv 2]
set period_ns [lindex $argv 3]
set jobs [lindex $argv 4]
source [file join [file dirname [info script]] ../../../soc/vivado/fpga_target.tcl]
npu_fpga_require_part $part_name
if {![string is double -strict $period_ns] || $period_ns <= 0} {
  error "PERIOD_NS must be positive"
}
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
if {![file isfile $source_path]} {
  error "RTL source does not exist: $source_path"
}

file mkdir $build_dir
set snapshot_path [file join $build_dir npu_matrix_group_requant_final_rne.sv]
file copy -force $source_path $snapshot_path
set hash_fd [open [file join $build_dir source_sha256.txt] w]
puts $hash_fd [exec sha256sum $snapshot_path]
close $hash_fd

set_param general.maxThreads $jobs
create_project -in_memory -part $part_name
read_verilog -sv $snapshot_path
synth_design -top npu_matrix_group_requant_final_rne -part $part_name \
  -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name core_clk -period $period_ns [get_ports clk_i]
set_clock_uncertainty 0.2 [get_clocks core_clk]
opt_design
report_utilization -file [file join $build_dir utilization.rpt]
report_timing_summary -file [file join $build_dir timing_summary.rpt]
report_timing -delay_type max -max_paths 50 \
  -file [file join $build_dir setup_paths.rpt]
write_checkpoint -force [file join $build_dir post_opt.dcp]
exit
