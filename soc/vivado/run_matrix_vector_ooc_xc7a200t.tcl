if {$argc < 2 || $argc > 6} {
  puts stderr "usage: run_matrix_vector_ooc_xc7a200t.tcl BUILD_DIR JOBS ?SCALAR_ENABLE? ?VECTOR_ENABLE? ?MATRIX_W4A8_ONLY? ?PHYSICAL_PE_COUNT?"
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
set physical_pe_count 16
if {$argc >= 6} { set physical_pe_count [lindex $argv 5] }
set root [file normalize [file join [file dirname [info script]] ../..]]
source [file join $root rtl/syn/vivado_100mhz/npu_ooc_config.tcl]
set ooc_config [npu_ooc_config]
set part_name [dict get $ooc_config part]
npu_fpga_require_part $part_name
set period_ns [dict get $ooc_config period_ns]
set uncertainty_ns [dict get $ooc_config uncertainty_ns]
set synth_directive [dict get $ooc_config directive]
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
if {$physical_pe_count ni {4 8 16 128}} {error "PHYSICAL_PE_COUNT must be 4, 8, 16 or 128"}
set_param general.maxThreads $jobs
file mkdir $build_dir

set sources [list \
  $root/rtl/npu_rtl_pkg.sv \
  $root/rtl/engines/npu_engine_pkg.sv \
  $root/rtl/control/frontend/npu_inline_desc_decode_pkg.sv \
  $root/rtl/control/frontend/npu_inline_complex_desc_decode.sv \
  $root/rtl/control/frontend/npu_inline_desc_decode.sv \
  $root/rtl/common/npu_sync_sdp_ram.sv \
  $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_desc_decode.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_align_pkg.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_store_pack_pkg.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_l1_port.sv \
  $root/rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_direct_desc.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_mul.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_accum_pipeline.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_parallel_accum.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_tile_max_pipeline.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_scale_align.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_store_pack.sv \
  $root/rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_profile_decode.sv \
  $root/rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_context_pkg.sv \
  $root/rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_address_pkg.sv \
  $root/rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_address.sv \
  $root/rtl/engines/matrix/group_requant/descriptor/npu_matrix_group_requant_context.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_control_pkg.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_setup_step.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_accum_step.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_reduce_step.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_final_step.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_control_registers.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_high_word_check.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_numeric_events.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_profile_retire_step.sv \
  $root/rtl/engines/matrix/group_requant/control/npu_matrix_group_requant_controller.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_final_pipeline.sv \
  $root/rtl/engines/matrix/group_requant/datapath/npu_matrix_group_requant_final_rne.sv \
  $root/rtl/engines/matrix/array/npu_matrix_base_mul4x8.sv \
  $root/rtl/engines/matrix/scalar/npu_matrix_scalar_local_psum_ram.sv \
  $root/rtl/common/npu_carry_save_adder.sv \
  $root/rtl/engines/matrix/scalar/npu_matrix_scalar_datapath.sv \
  $root/rtl/engines/matrix/scalar/npu_matrix_scalar_pkg.sv \
  $root/rtl/engines/matrix/scalar/npu_matrix_scalar_validate.sv \
  $root/rtl/engines/matrix/scalar/npu_matrix_scalar_l1_issue.sv \
  $root/rtl/engines/matrix/scalar/npu_matrix_scalar_engine.sv \
  $root/rtl/engines/matrix/array/npu_matrix_segmented_adder64.sv \
  $root/rtl/engines/matrix/array/npu_matrix_outer_pe.sv \
  $root/rtl/engines/matrix/array/npu_matrix_parallel_pkg.sv $root/rtl/engines/matrix/array/npu_matrix_parallel_pe_bank.sv $root/rtl/engines/matrix/array/npu_matrix_time_multiplexed_array.sv $root/rtl/engines/matrix/array/npu_reconfigurable_matrix_vector_array.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_result_tile_store.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_array_datapath.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_requant_pipeline.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_array_pkg.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_command_geometry.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_command_config.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_requant_issue.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_l1_interface.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_array_status.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_quant_output_pack.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_profile_store.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_array_controller.sv \
  $root/rtl/common/npu_signed_byte_sum_pipeline.sv \
  $root/rtl/engines/matrix/tiles/npu_matrix_plane_reduce_pipeline.sv $root/rtl/engines/matrix/memory/npu_matrix_parallel_group_buffer.sv $root/rtl/engines/matrix/memory/npu_matrix_parallel_group_feeder.sv $root/rtl/engines/matrix/tiles/npu_matrix_parallel_row_merge.sv \
  $root/rtl/engines/matrix/memory/npu_matrix_parallel_tile_buffer.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_parallel_tile_decode.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_parallel_tile_engine.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_parallel_execution.sv \
  $root/rtl/engines/matrix/direct/npu_matrix_direct_array_engine.sv \
  $root/rtl/engines/matrix/npu_matrix_engine.sv \
  $root/rtl/engines/vector/npu_vector_exec_pipeline.sv \
  $root/rtl/engines/vector/npu_vector_datapath.sv \
  $root/rtl/engines/vector/npu_vector_controller_pkg.sv \
  $root/rtl/engines/vector/npu_vector_controller.sv \
  $root/rtl/engines/vector/npu_vector_engine.sv \
  $root/rtl/engines/context/npu_mv_l1_request_fifo.sv \
  $root/rtl/engines/context/npu_mv_bypass_cache.sv \
  $root/rtl/engines/context/npu_mv_memory_path.sv \
  $root/rtl/engines/context/npu_matrix_vector_engine.sv]
foreach source $sources {
  if {![file exists $source]} { error "missing source $source" }
}

# Save the actual source/configuration used by this run; a stale remote file
# must not be mistaken for an area or timing change.
set source_manifest [open [file join $build_dir source_sha256.txt] w]
puts $source_manifest [exec sha256sum {*}$sources]
close $source_manifest
set config_manifest [open [file join $build_dir configuration.txt] w]
puts $config_manifest "part=$part_name clock_ns=$period_ns uncertainty_ns=$uncertainty_ns directive=$synth_directive"
puts $config_manifest "scalar=$scalar_enable vector=$vector_enable w4a8_only=$w4a8_only threads=$jobs"
close $config_manifest

create_project -in_memory -part $part_name
read_verilog -sv $sources
# Apply the target clock before synthesis so arithmetic sharing and timing
# optimization use the deployment frequency, not an unconstrained netlist.
set clock_xdc [file join $build_dir core_clock.xdc]
set clock_file [open $clock_xdc w]
puts $clock_file [format {create_clock -name core_clk -period %s [get_ports clk_i]} $period_ns]
puts $clock_file [format {set_clock_uncertainty %s [get_clocks core_clk]} $uncertainty_ns]
close $clock_file
read_xdc $clock_xdc
synth_design -top npu_matrix_vector_engine -part $part_name \
  -mode out_of_context -flatten_hierarchy rebuilt -directive $synth_directive \
  -generic SCALAR_ENABLE=$scalar_enable \
  -generic VECTOR_ENABLE=$vector_enable \
  -generic PHYSICAL_PE_COUNT=$physical_pe_count \
  -generic MATRIX_W4A8_ONLY=$w4a8_only
opt_design
report_utilization -hierarchical -file $build_dir/utilization_hier.rpt
report_utilization -file $build_dir/utilization.rpt
report_timing_summary -delay_type min_max -file $build_dir/timing.rpt
report_timing -max_paths 20 -path_type full -file $build_dir/paths.rpt
write_checkpoint -force $build_dir/design.dcp
close_project
exit
