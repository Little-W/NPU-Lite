if {$argc < 2 || $argc > 3} {
  puts stderr "usage: run_complex_ooc_xc7a200t.tcl BUILD_DIR JOBS ?generic|qwen_base|qwen|qwen_stream?"
  exit 2
}

set build_dir [file normalize [lindex $argv 0]]
set jobs [lindex $argv 1]
set profile [expr {$argc == 3 ? [lindex $argv 2] : "generic"}]
set root [file normalize [file join [file dirname [info script]] ../..]]
source [file join $root rtl/syn/vivado_100mhz/npu_ooc_config.tcl]
set ooc_config [npu_ooc_config]
set period_ns [dict get $ooc_config period_ns]
set uncertainty_ns [dict get $ooc_config uncertainty_ns]
set synth_directive [dict get $ooc_config directive]
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
if {$profile ni {generic qwen_base qwen qwen_stream qwen_stream_nomixed qwen_soc qwen_soc_nomixed}} {
  error "PROFILE must be generic, qwen_base, qwen, qwen_stream, qwen_stream_nomixed, qwen_soc, or qwen_soc_nomixed"
}
set_param general.maxThreads $jobs
file mkdir $build_dir

set sources [list \
  $root/rtl/engines/npu_engine_pkg.sv \
  $root/rtl/common/npu_sync_sdp_ram.sv \
  $root/rtl/common/npu_byte_lookup_table.sv \
  $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/engines/complex/npu_complex_math_seq.sv \
  $root/rtl/engines/complex/npu_complex_datapath.sv \
  $root/rtl/engines/complex/npu_mixed_fma_pipeline.sv \
  $root/rtl/engines/complex/npu_fp32_add_pipeline.sv \
  $root/rtl/engines/complex/npu_complex_shared_fma_pipeline.sv \
  $root/rtl/engines/complex/npu_complex_fma_pair_share.sv \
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

# Capture source identity before synthesis; generic and pruned profiles must
# not be mixed when assessing resource savings.
set manifest [open [file join $build_dir source_sha256.txt] w]
puts $manifest [exec sha256sum {*}$sources]
close $manifest
set config [open [file join $build_dir configuration.txt] w]
puts $config "part=xc7a200tfbg484-3 clock_ns=$period_ns uncertainty_ns=$uncertainty_ns directive=$synth_directive profile=$profile threads=$jobs"
close $config

create_project -in_memory -part xc7a200tfbg484-3
read_verilog -sv $sources
# The clock must constrain synthesis, not just the subsequent timing report.
set clock_xdc [file join $build_dir core_clock.xdc]
set clock_file [open $clock_xdc w]
puts $clock_file [format {create_clock -name core_clk -period %s [get_ports clk_i]} $period_ns]
puts $clock_file [format {set_clock_uncertainty %s [get_clocks core_clk]} $uncertainty_ns]
close $clock_file
read_xdc $clock_xdc
set synth_args [list -top npu_complex_engine -part xc7a200tfbg484-3 \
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
eval synth_design $synth_args
opt_design
report_utilization -hierarchical -file $build_dir/utilization_hier.rpt
report_utilization -file $build_dir/utilization.rpt
report_timing_summary -delay_type min_max -file $build_dir/timing.rpt
report_timing -max_paths 20 -path_type full -file $build_dir/paths.rpt
write_checkpoint -force $build_dir/design.dcp
close_project
exit
