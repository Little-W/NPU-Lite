if {$argc < 2 || $argc > 4} {
  puts stderr "usage: run_complex_ooc_xc7a200t.tcl BUILD_DIR JOBS ?PROFILE? ?impl?"
  exit 2
}

set build_dir [file normalize [lindex $argv 0]]
set jobs [lindex $argv 1]
set profile [expr {$argc >= 3 ? [lindex $argv 2] : "generic"}]
set implement [expr {$argc == 4}]
if {$implement && [lindex $argv 3] ne "impl"} {error "fourth argument must be impl"}
set online_lanes [expr {[info exists ::env(NPU_COMPLEX_ONLINE_LANES)] ? $::env(NPU_COMPLEX_ONLINE_LANES) : 4}]
if {$online_lanes ni {4 8}} {error "NPU_COMPLEX_ONLINE_LANES must be 4 or 8"}
set native_fma_fast_path [expr {[info exists ::env(NPU_COMPLEX_NATIVE_FMA_FAST_PATH)] ?
  $::env(NPU_COMPLEX_NATIVE_FMA_FAST_PATH) : 1}]
if {$native_fma_fast_path ni {0 1}} {error "NPU_COMPLEX_NATIVE_FMA_FAST_PATH must be 0 or 1"}
set registered_context [expr {[info exists ::env(NPU_COMPLEX_REGISTERED_CONTEXT)] &&
  $::env(NPU_COMPLEX_REGISTERED_CONTEXT) eq "1"}]
# 寄存父上下文做完整物理核验：保留真实IBUF/BUFG/OBUF，避免OOC虚拟时钟网
# 本身留下无法完整布线的缺口。裸核仍使用OOC，不混用二者的面积/时序报告。
set use_mmcm [expr {[info exists ::env(NPU_OOC_USE_MMCM)] && $::env(NPU_OOC_USE_MMCM) eq "1"}]
set physical_parent [expr {$registered_context && $implement}]
set root [file normalize [file join [file dirname [info script]] ../..]]
source [file join $root rtl/syn/vivado_100mhz/npu_ooc_config.tcl]
set ooc_config [npu_ooc_config]
set part_name [dict get $ooc_config part]
npu_fpga_require_part $part_name
set period_ns [dict get $ooc_config period_ns]
set uncertainty_ns [dict get $ooc_config uncertainty_ns]
if {$use_mmcm && (!$physical_parent || abs($period_ns-5.0)>1e-6)} {error "MMCM context requires physical registered parent and 5ns clock"}
set synth_directive [dict get $ooc_config directive]
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
if {$profile ni {generic qwen_base qwen qwen_stream qwen_stream_nomixed qwen_soc qwen_soc_nomixed fpga_compact}} {
  error "PROFILE must be generic, qwen_base, qwen, qwen_stream, qwen_stream_nomixed, qwen_soc, qwen_soc_nomixed, or fpga_compact"
}
set_param general.maxThreads $jobs
if {$implement} {
  set_msg_config -id {Timing 38-242} -new_severity ERROR
  set_msg_config -id {Route 35-197} -new_severity ERROR
}
file mkdir $build_dir

# 按实际引擎实例选择argmax接口，避免干净提交依赖工作区的未提交替代文件。
set engine_file [open $root/rtl/engines/complex/npu_complex_engine.sv r]
set engine_text [read $engine_file]
close $engine_file
set argmax_name [expr {[string first "npu_complex_integer_argmax_stream" $engine_text]>=0 ?
  "npu_complex_integer_argmax_stream" : "npu_complex_int8_argmax_stream"}]

set sources [list \
  $root/rtl/common/npu_reset_distribution.sv \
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
  $root/rtl/engines/complex/arithmetic/npu_complex_scaled_stream_pkg.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_exact_requant_pipeline.sv \
  $root/rtl/engines/complex/streams/npu_complex_fp32_requant_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_scaled_quant_streams.sv \
  $root/rtl/engines/complex/streams/npu_complex_dynamic_a8_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_rms_a8_pkg.sv \
  $root/rtl/engines/complex/streams/npu_complex_rms_a8_stream.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_rope_pipeline.sv \
  $root/rtl/engines/complex/streams/npu_complex_rope_stream.sv \
  $root/rtl/engines/complex/streams/npu_complex_int8_lut_stream.sv \
  $root/rtl/engines/complex/streams/${argmax_name}.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_quant_pair_pkg.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_quant_pair_pipeline.sv \
  $root/rtl/engines/complex/streams/npu_complex_quant_stream.sv \
  $root/rtl/engines/complex/memory/npu_complex_l1_row_reader.sv \
  $root/rtl/engines/complex/arithmetic/npu_complex_scaled_i16_pkg.sv \
  $root/rtl/engines/complex/control/npu_complex_pv_sum_prepare.sv \
  $root/rtl/engines/complex/control/npu_complex_pv_numerator_bypass.sv \
  $root/rtl/engines/complex/memory/npu_complex_pv_value_store.sv \
  $root/rtl/engines/complex/memory/npu_complex_pv_value_frontend.sv \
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
if {$registered_context} {
  lappend sources $root/rtl/syn/contexts/npu_ooc_clock_context.sv $root/soc/vivado/npu_complex_timing_context.sv
}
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
puts $config "online_lanes=$online_lanes"
puts $config "native_fma_fast_path=$native_fma_fast_path"
puts $config "implementation=$implement"
puts $config "registered_parent_context=$registered_context"
puts $config "physical_parent_io_clock=$physical_parent use_mmcm=$use_mmcm"
close $config

create_project -in_memory -part $part_name
read_verilog -sv $sources
# The clock must constrain synthesis, not just the subsequent timing report.
set clock_xdc [file join $build_dir core_clock.xdc]
set clock_file [open $clock_xdc w]
puts $clock_file [format {create_clock -name core_clk -period %s [get_ports clk_i]} $period_ns]
puts $clock_file [format {set_clock_uncertainty %s [get_clocks core_clk]} $uncertainty_ns]
if {$implement} {
  # 物理核验在综合前建立完整预算，不与原clock-only综合报告混为同一配置。
  if {!$physical_parent} {
    puts $clock_file "set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] \[get_ports clk_i\]"
  } else {
    puts $clock_file {set_property IOSTANDARD LVCMOS18 [get_ports]}
  }
  puts $clock_file {set_false_path -from [get_ports reset_n]}
  # XDC仅写约束命令；条件在生成脚本中处理，不能把Tcl if写进XDC。
  if {!$registered_context} {
    puts $clock_file {set_input_delay 1.000 -clock core_clk [get_ports -filter {DIRECTION == IN && NAME != clk_i && NAME != reset_n}]}
  }
  puts $clock_file {set_output_delay 1.000 -clock core_clk [all_outputs]}
}
close $clock_file
read_xdc $clock_xdc
set top_name [expr {$registered_context ? "npu_complex_timing_context" : "npu_complex_engine"}]
set synth_args [list -top $top_name -part $part_name \
  -flatten_hierarchy rebuilt -directive $synth_directive]
if {!$physical_parent} {lappend synth_args -mode out_of_context}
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
if {$registered_context} {lappend synth_args -generic USE_MMCM=$use_mmcm}
lappend synth_args -generic ONLINE_LANES=$online_lanes
lappend synth_args -generic NATIVE_FMA_FAST_PATH=$native_fma_fast_path
eval synth_design $synth_args
set_clock_uncertainty $uncertainty_ns [get_clocks]
report_clocks -file $build_dir/clocks.rpt
opt_design
report_utilization -hierarchical -file $build_dir/utilization_hier.rpt
report_utilization -file $build_dir/utilization.rpt
report_timing_summary -delay_type min_max -file $build_dir/timing.rpt
report_timing -max_paths 20 -path_type full -file $build_dir/paths.rpt
write_checkpoint -force $build_dir/design.dcp
if {$implement} {
  if {!$physical_parent} {set_property HD.PARTITION 1 [current_design]}
  set region [npu_ooc_slr]
  if {$region ne ""} {
    if {[llength [get_slrs -quiet $region]] != 1} {error "missing physical region $region"}
    create_pblock complex_region
    resize_pblock [get_pblocks complex_region] -add $region
    if {$physical_parent} {
      # 仅限制计算核；IO与真实时钟缓冲由器件合法站点放置，不放入逻辑SLR边界。
      add_cells_to_pblock [get_pblocks complex_region] [get_cells u_complex]
    } else {
      add_cells_to_pblock [get_pblocks complex_region] [get_cells]
    }
  }
  set port_context ""
  if {!$physical_parent} {set port_context [npu_ooc_apply_port_context {clk_i reset_n}]}
  place_design
  write_checkpoint -force $build_dir/post_place.dcp
  phys_opt_design -directive ExploreWithHoldFix
  route_design
  write_checkpoint -force $build_dir/post_route.dcp
  set route_report [report_route_status -return_string]
  set fd [open $build_dir/route_status_post_route.rpt w]
  puts $fd $route_report
  close $fd
  set route_metrics [npu_ooc_parse_route_status $route_report]
  set route_errors [dict get $route_metrics errors]
  set route_gaps [dict get $route_metrics explicit_gaps]
  report_utilization -file $build_dir/utilization_post_route.rpt
  report_timing_summary -delay_type min_max -report_unconstrained -file $build_dir/timing_post_route.rpt
  if {$registered_context} {
    # 同时保留完整IO门禁和核内路径报告；核内报告包含复位recovery/removal，
    # 仅用于定位短板，不以核内通过替代下面的全局setup/hold验收。
    set core_regs [get_cells -hierarchical -filter {IS_SEQUENTIAL == 1 && NAME =~ u_complex/*}]
    report_timing -from $core_regs -to $core_regs -max_paths 20 \
      -file $build_dir/core_paths_post_route.rpt
    set core_metrics [dict create]
    foreach kind {setup hold} option {-setup -hold} {
      set worst [get_timing_paths -quiet -from $core_regs -to $core_regs $option -max_paths 1]
      set slack NA
      set start NA
      set end NA
      if {[llength $worst]} {
        set path [lindex $worst 0]
        set slack [get_property SLACK $path]
        set start [get_property STARTPOINT_PIN $path]
        set end [get_property ENDPOINT_PIN $path]
      }
      dict set core_metrics $kind [dict create worst_slack $slack start $start end $end]
    }
    set fd [open $build_dir/core_timing_summary.txt w]
    puts $fd "core_metrics=$core_metrics global_timing_gate_unchanged=1"
    close $fd
    puts "COMPLEX_REGISTERED_CORE metrics=$core_metrics"
  }
  set metrics [dict create]
  foreach kind {setup hold} option {-setup -hold} {
    set worst [get_timing_paths -quiet $option -max_paths 1]
    set slack NA
    if {[llength $worst]} {set slack [get_property SLACK [lindex $worst 0]]}
    set failing [get_timing_paths -quiet $option -max_paths 1000000 -nworst 1 -slack_lesser_than 0.0]
    set total 0.0
    foreach path $failing {set total [expr {$total+[get_property SLACK $path]}]}
    dict set metrics $kind [dict create worst_slack $slack total_negative_slack $total failing_endpoints [llength $failing]]
  }
  set status PASS
  set reason ""
  if {[catch {npu_ooc_assert_timing $metrics} reason]} {set status FAIL}
  if {$route_errors!=0 || $route_gaps!=0} {
    set status FAIL
    append reason " routing_errors=$route_errors explicit_gaps=$route_gaps"
  }
  set fd [open $build_dir/implementation_summary.txt w]
  puts $fd "part=$part_name clock_ns=$period_ns profile=$profile region=$region port_context=$port_context registered_parent_context=$registered_context physical_parent_io_clock=$physical_parent use_mmcm=$use_mmcm"
  puts $fd "metrics=$metrics timing_check=$status reason=$reason"
  puts $fd "routing_errors=$route_errors explicit_gaps=$route_gaps"
  close $fd
  puts "COMPLEX_GENERIC_OOC timing_check=$status metrics=$metrics"
  if {$status ne "PASS"} {exit 2}
}
close_project
exit
