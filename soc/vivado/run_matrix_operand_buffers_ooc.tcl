# 双缓冲信用回收的局部物理检查，不代表完整 Matrix/SoC 时序验收。
# vivado -mode batch -source soc/vivado/run_matrix_operand_buffers_ooc.tcl \
#   -tclargs /tmp/matrix_operand_buffers_ooc [xcvu13p-fhgb2104-2-i] [5.0]
set root [file normalize [file join [file dirname [info script]] ../..]]
set out [expr {$argc>0 ? [file normalize [lindex $argv 0]] : [file join $root .work matrix_operand_buffers_ooc]}]
set part [expr {$argc>1 ? [lindex $argv 1] : "xcvu13p-fhgb2104-2-i"}]
set period [expr {$argc>2 ? [lindex $argv 2] : 5.000}]
set sources [list $root/rtl/npu_rtl_pkg.sv $root/rtl/engines/npu_engine_pkg.sv \
  $root/rtl/engines/matrix/array/npu_matrix_parallel_pkg.sv \
  $root/rtl/common/npu_sync_sdp_ram.sv $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/engines/matrix/memory/npu_matrix_parallel_tile_buffer.sv \
  $root/rtl/engines/matrix/memory/npu_matrix_parallel_group_buffer.sv]
file mkdir $out
set manifest [open [file join $out configuration.txt] w]
puts $manifest "Vivado=[version -short] part=$part period=$period uncertainty=0.200 input_delay=1.000 output_delay=1.000"
puts $manifest [exec sha256sum {*}$sources]
close $manifest
foreach top {npu_matrix_parallel_tile_buffer npu_matrix_parallel_group_buffer} {
  create_project -in_memory -part $part
  set_param general.maxThreads 2
  read_verilog -sv $sources
  synth_design -top $top -mode out_of_context -part $part
  create_clock -period $period -name core_clk [get_ports clk_i]
  set_clock_uncertainty 0.200 [get_clocks core_clk]
  set_input_delay 1.000 -clock core_clk [get_ports -filter {DIRECTION == IN && NAME != clk_i}]
  set_output_delay 1.000 -clock core_clk [all_outputs]
  opt_design
  place_design
  phys_opt_design
  route_design
  set result [file join $out $top]
  file mkdir $result
  report_utilization -file [file join $result utilization.rpt]
  report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose -file [file join $result timing.rpt]
  report_timing -max_paths 10 -file [file join $result paths.rpt]
  write_checkpoint -force [file join $result routed.dcp]
  close_project
}
