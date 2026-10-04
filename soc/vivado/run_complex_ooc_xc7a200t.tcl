if {$argc != 2} {
  puts stderr "usage: run_complex_ooc_xc7a200t.tcl BUILD_DIR JOBS"
  exit 2
}

set build_dir [file normalize [lindex $argv 0]]
set jobs [lindex $argv 1]
set root [file normalize [file join [file dirname [info script]] ../..]]
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
set_param general.maxThreads $jobs
file mkdir $build_dir

set sources [list \
  $root/rtl/engines/npu_engine_pkg.sv \
  $root/rtl/common/npu_sync_sdp_ram.sv \
  $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/engines/complex/npu_complex_math_seq.sv \
  $root/rtl/engines/complex/npu_complex_datapath.sv \
  $root/rtl/engines/complex/npu_mixed_fma_pipeline.sv \
  $root/rtl/engines/complex/npu_complex_fp32_add_stream.sv \
  $root/rtl/engines/complex/npu_complex_fp32_mac_stream.sv \
  $root/rtl/engines/complex/npu_complex_fp32_sum_stream.sv \
  $root/rtl/engines/complex/npu_complex_fp16_sum_stream.sv \
  $root/rtl/engines/complex/npu_complex_mixed_fma_stream.sv \
  $root/rtl/engines/complex/npu_complex_dynamic_a8_stream.sv \
  $root/rtl/engines/complex/npu_complex_rms_a8_stream.sv \
  $root/rtl/engines/complex/npu_complex_rope_pipeline.sv \
  $root/rtl/engines/complex/npu_complex_rope_stream.sv \
  $root/rtl/engines/complex/npu_complex_int8_lut_stream.sv \
  $root/rtl/engines/complex/npu_complex_int8_argmax_stream.sv \
  $root/rtl/engines/complex/npu_complex_quant_stream.sv \
  $root/rtl/engines/complex/npu_complex_online_softmax_pv.sv \
  $root/rtl/engines/complex/npu_complex_controller.sv \
  $root/rtl/engines/complex/npu_complex_engine.sv]
foreach source $sources {
  if {![file exists $source]} { error "missing source $source" }
}

create_project -in_memory -part xc7a200tfbg484-3
read_verilog -sv $sources
synth_design -top npu_complex_engine -part xc7a200tfbg484-3 \
  -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name core_clk -period 8.333 [get_ports clk_i]
set_clock_uncertainty 0.235 [get_clocks core_clk]
opt_design
report_utilization -hierarchical -file $build_dir/utilization_hier.rpt
report_utilization -file $build_dir/utilization.rpt
report_timing_summary -delay_type min_max -file $build_dir/timing.rpt
report_timing -max_paths 20 -path_type full -file $build_dir/paths.rpt
write_checkpoint -force $build_dir/design.dcp
close_project
exit
