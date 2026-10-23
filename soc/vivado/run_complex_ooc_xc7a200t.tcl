if {$argc < 2 || $argc > 3} {
  puts stderr "usage: run_complex_ooc_xc7a200t.tcl BUILD_DIR JOBS ?generic|qwen_base|qwen|qwen_stream|fpga_compact?"
  exit 2
}

set build_dir [file normalize [lindex $argv 0]]
set jobs [lindex $argv 1]
set profile [expr {$argc == 3 ? [lindex $argv 2] : "generic"}]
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
if {$profile ni {generic qwen_base qwen qwen_stream qwen_stream_nomixed qwen_soc qwen_soc_nomixed fpga_compact}} {
  error "PROFILE must be generic, qwen_base, qwen, qwen_stream, qwen_stream_nomixed, qwen_soc, qwen_soc_nomixed, or fpga_compact"
}
set_param general.maxThreads $jobs
file mkdir $build_dir

set sources [list \
  $root/rtl/npu_rtl_pkg.sv \
  $root/rtl/engines/npu_engine_pkg.sv \
  $root/rtl/common/npu_sync_sdp_ram.sv \
  $root/rtl/common/npu_byte_lookup_table.sv \
  $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/common/npu_unsigned_round_shift.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_math_seq_pkg.sv \
  $root/rtl/engines/complex/arithmetic/npu_fp32_mul_pipeline.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_exp_reduce_pipeline.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_exp_polynomial_stage.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_exp_pipeline.sv \
  $root/rtl/engines/complex/control/npu_complex_controller_pkg.sv \
  $root/rtl/engines/complex/control/npu_complex_task_mode_registers.sv \
  $root/rtl/engines/complex/descriptor/npu_complex_desc_decode_pkg.sv \
  $root/rtl/engines/complex/descriptor/npu_complex_validation_pkg.sv \
  $root/rtl/engines/complex/descriptor/npu_complex_qparam_validation_pkg.sv \
  $root/rtl/engines/complex/control/npu_complex_route_decode_pkg.sv \
  $root/rtl/engines/complex/memory/npu_complex_mem_request_pkg.sv \
  $root/rtl/engines/complex/memory/npu_complex_l1_route_pkg.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_math_request_decode.sv \
  $root/rtl/engines/complex/descriptor/npu_complex_desc_decode.sv \
  $root/rtl/engines/complex/memory/npu_complex_mem_request_encode.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_i32_to_fp32_seq.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_math_seq.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_math_dispatch.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_datapath.sv \
  $root/rtl/engines/complex/arithmetic/npu_mixed_fma_helpers_pkg.sv \
  $root/rtl/engines/complex/arithmetic/npu_mixed_fma_pipeline.sv \
  $root/rtl/engines/complex/arithmetic/npu_mixed_fma_word_pipeline.sv \
  $root/rtl/engines/complex/arithmetic/npu_fp32_add_pipeline.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_shared_fma_pipeline.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_fma_lane_pkg.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_fma_pair_pipeline.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_fma_pair_share.sv \
  $root/rtl/engines/complex/streams/npu_complex_fp32_mac_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_fp32_sum_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_fp16_sum_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_fp16_narrow_sum_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_fp16_wide_sum_stream.sv \
  $root/rtl/engines/complex/arithmetic/npu_fp16_wide_sum_datapath.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_float_to_fixed_lane.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_float_to_fixed_word_pipeline.sv \
  $root/rtl/engines/complex/streams/npu_complex_mixed_fma_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_dynamic_a8_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_rms_a8_pkg.sv \
  $root/rtl/engines/complex/streams/npu_complex_rms_a8_stream.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_rope_pipeline.sv \
  $root/rtl/engines/complex/streams/npu_complex_rope_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_int8_lut_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_integer_argmax_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_quant_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_online_softmax_pv.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_fp32_to_int_pipeline.sv \
  $root/rtl/engines/complex/memory/npu_complex_stream_l1_router.sv \
  $root/rtl/engines/complex/memory/npu_complex_l1_request_mux.sv \
  $root/rtl/engines/complex/descriptor/npu_complex_descriptor_validation.sv \
  $root/rtl/engines/complex/descriptor/npu_complex_qparam_validation.sv \
  $root/rtl/engines/complex/control/npu_complex_route_decode.sv \
  $root/rtl/engines/complex/control/npu_complex_register_write_pkg.sv \
  $root/rtl/engines/complex/control/npu_complex_control_step_pkg.sv \
  $root/rtl/engines/complex/control/npu_complex_control_admission_step.sv \
  $root/rtl/engines/complex/control/npu_complex_control_load_step.sv \
  $root/rtl/engines/complex/control/npu_complex_control_compute_step.sv \
  $root/rtl/engines/complex/control/npu_complex_control_math_step.sv \
  $root/rtl/engines/complex/control/npu_complex_control_retire_step.sv \
  $root/rtl/engines/complex/control/npu_complex_control_registers.sv \
  $root/rtl/engines/complex/control/npu_complex_controller.sv \
  $root/rtl/engines/complex/npu_complex_engine_partition_pkg.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_arithmetic_fabric.sv \
  $root/rtl/engines/complex/control/npu_complex_legacy_path.sv \
  $root/rtl/engines/complex/control/npu_complex_task_router.sv \
  $root/rtl/engines/complex/memory/npu_complex_l1_fabric.sv \
  $root/rtl/engines/complex/npu_complex_engine.sv]
foreach source $sources {
  if {![file exists $source]} { error "missing source $source" }
}

# Capture source identity before synthesis; generic and pruned profiles must
# not be mixed when assessing resource savings.
set manifest [open [file join $build_dir source_sha256.txt] w]
puts $manifest [exec sha256sum {*}$sources]
close $manifest
set config [open [file join $build_dir configuration.txt] w]
puts $config "part=$part_name clock_ns=$period_ns uncertainty_ns=$uncertainty_ns directive=$synth_directive profile=$profile threads=$jobs"
close $config

create_project -in_memory -part $part_name
read_verilog -sv $sources
# The clock must constrain synthesis, not just the subsequent timing report.
set clock_xdc [file join $build_dir core_clock.xdc]
set clock_file [open $clock_xdc w]
puts $clock_file [format {create_clock -name core_clk -period %s [get_ports clk_i]} $period_ns]
puts $clock_file [format {set_clock_uncertainty %s [get_clocks core_clk]} $uncertainty_ns]
close $clock_file
read_xdc $clock_xdc
set synth_args [list -top npu_complex_engine -part $part_name \
  -mode out_of_context -flatten_hierarchy rebuilt -directive $synth_directive]
if {$profile eq "qwen_base" || $profile eq "qwen"} {
  # The production Qwen command graph has no generic SUM opcodes.
  lappend synth_args -generic ENABLE_GENERIC_SUM_STREAMS=0
}
if {$profile eq "qwen" || $profile eq "qwen_stream" ||
    $profile eq "qwen_stream_nomixed"} {
  lappend synth_args -generic ENABLE_GENERIC_SOFTMAX_STAT=0
  lappend synth_args -generic ENABLE_FP16_MIXED_PIPELINE=0
  lappend synth_args -generic ENABLE_LEGACY_SLOW_CONTROLLER=0
  lappend synth_args -generic ENABLE_QWEN_NORM_ONLY_CONTROLLER=[expr {$profile eq "qwen" ? 1 : 0}]
}
if {$profile eq "qwen_stream_nomixed"} {
  lappend synth_args -generic ENABLE_MIXED_FMA_STREAM=0
}
if {$profile eq "qwen_soc" || $profile eq "qwen_soc_nomixed"} {
  # Match the FPGA SoC's Qwen stream profile exactly: generic sum/softmax,
  # legacy controller, FP16 mixed arithmetic, and mixed-FMA command stream
  # are absent; retain the generic NORM fallback and its 256-beat RMS cache.
  lappend synth_args -generic ENABLE_GENERIC_SUM_STREAMS=0
  lappend synth_args -generic ENABLE_GENERIC_SOFTMAX_STAT=0
  lappend synth_args -generic ENABLE_FP16_MIXED_PIPELINE=0
  lappend synth_args -generic ENABLE_LEGACY_SLOW_CONTROLLER=0
  lappend synth_args -generic ENABLE_QWEN_NORM_ONLY_CONTROLLER=0
  lappend synth_args -generic RMS_A8_CACHE_DEPTH=256
  if {$profile eq "qwen_soc_nomixed"} {
    lappend synth_args -generic ENABLE_MIXED_FMA_STREAM=0
  }
}
if {$profile eq "fpga_compact"} {
  # Match the current SoC top-level parameter defaults without tying the
  # reusable engine RTL to one model: compact FPGA images disable optional
  # SUM/STAT, FP16 mixed arithmetic, mixed-FMA stream, and the legacy scalar
  # controller while retaining the generic NORM fallback and 2048-beat cache.
  lappend synth_args -generic ENABLE_GENERIC_SUM_STREAMS=0
  lappend synth_args -generic ENABLE_GENERIC_SOFTMAX_STAT=0
  lappend synth_args -generic ENABLE_FP16_MIXED_PIPELINE=0
  lappend synth_args -generic ENABLE_MIXED_FMA_STREAM=0
  lappend synth_args -generic ENABLE_LEGACY_SLOW_CONTROLLER=0
  lappend synth_args -generic ENABLE_QWEN_NORM_ONLY_CONTROLLER=1
  lappend synth_args -generic RMS_A8_CACHE_DEPTH=2048
}
eval synth_design $synth_args
opt_design
report_utilization -hierarchical -file $build_dir/utilization_hier.rpt
report_utilization -file $build_dir/utilization.rpt
report_timing_summary -delay_type min_max -file $build_dir/timing.rpt
report_timing -max_paths 20 -path_type full -file $build_dir/paths.rpt
write_checkpoint -force $build_dir/design.dcp
close_project
exit
