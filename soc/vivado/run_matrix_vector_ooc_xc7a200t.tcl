if {$argc < 2 || $argc > 5} {
  puts stderr "usage: run_matrix_vector_ooc_xc7a200t.tcl BUILD_DIR JOBS ?SCALAR_ENABLE? ?VECTOR_ENABLE? ?MATRIX_W4A8_ONLY?"
  exit 2
}

set build_dir [file normalize [lindex $argv 0]]
set jobs [lindex $argv 1]
set scalar_enable 1
if {$argc >= 3} { set scalar_enable [lindex $argv 2] }
set vector_enable 1
if {$argc >= 4} { set vector_enable [lindex $argv 3] }
set w4a8_only 0
if {$argc >= 5} { set w4a8_only [lindex $argv 4] }
set root [file normalize [file join [file dirname [info script]] ../..]]
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
if {$scalar_enable ni {0 1}} {
  error "SCALAR_ENABLE must be 0 or 1"
}
if {$vector_enable ni {0 1}} {
  error "VECTOR_ENABLE must be 0 or 1"
}
if {$w4a8_only ni {0 1}} {
  error "MATRIX_W4A8_ONLY must be 0 or 1"
}
set_param general.maxThreads $jobs
file mkdir $build_dir

set sources [list \
  $root/rtl/npu_rtl_pkg.sv \
  $root/rtl/engines/npu_engine_pkg.sv \
  $root/rtl/control/frontend/npu_inline_desc_decode.sv \
  $root/rtl/common/npu_sync_sdp_ram.sv \
  $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/engines/matrix/npu_matrix_mqr4_desc_decode.sv \
  $root/rtl/engines/matrix/npu_matrix_mqr4_scale_mul.sv \
  $root/rtl/engines/matrix/npu_matrix_mqr4_accum_pipeline.sv \
  $root/rtl/engines/matrix/npu_matrix_mqr4_controller.sv \
  $root/rtl/engines/matrix/npu_matrix_mqr4_summary_reduce.sv \
  $root/rtl/engines/matrix/npu_matrix_mqr4_final_rne.sv \
  $root/rtl/engines/matrix/npu_matrix_base_mul4x8.sv \
  $root/rtl/engines/matrix/npu_matrix_scalar_local_psum_ram.sv \
  $root/rtl/engines/matrix/npu_matrix_scalar_datapath.sv \
  $root/rtl/engines/matrix/npu_matrix_scalar_engine.sv \
  $root/rtl/engines/matrix/npu_matrix_segmented_adder64.sv \
  $root/rtl/engines/matrix/npu_matrix_outer_pe.sv \
  $root/rtl/engines/matrix/npu_reconfigurable_matrix_vector_array.sv \
  $root/rtl/engines/matrix/npu_matrix_direct_array_datapath.sv \
  $root/rtl/engines/matrix/npu_matrix_requant_pipeline.sv \
  $root/rtl/engines/matrix/npu_matrix_direct_array_controller.sv \
  $root/rtl/engines/matrix/npu_matrix_direct_array_engine.sv \
  $root/rtl/engines/matrix/npu_matrix_engine.sv \
  $root/rtl/engines/vector/npu_vector_exec_pipeline.sv \
  $root/rtl/engines/vector/npu_vector_datapath.sv \
  $root/rtl/engines/vector/npu_vector_controller.sv \
  $root/rtl/engines/vector/npu_vector_engine.sv \
  $root/rtl/engines/context/npu_mv_l1_request_fifo.sv \
  $root/rtl/engines/context/npu_mv_bypass_cache.sv \
  $root/rtl/engines/context/npu_mv_memory_path.sv \
  $root/rtl/engines/context/npu_matrix_vector_engine.sv]
foreach source $sources {
  if {![file exists $source]} { error "missing source $source" }
}

create_project -in_memory -part xc7a200tfbg484-3
read_verilog -sv $sources
synth_design -top npu_matrix_vector_engine -part xc7a200tfbg484-3 \
  -mode out_of_context -flatten_hierarchy rebuilt \
  -generic SCALAR_ENABLE=$scalar_enable \
  -generic VECTOR_ENABLE=$vector_enable \
  -generic MATRIX_W4A8_ONLY=$w4a8_only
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
