# 64-bit 混合 FMA 的独立物理核验；不代表完整 Complex 或 NPU 已通过。
if {$argc != 5 && $argc != 6} {
  puts stderr "usage: mixed_fma_word_ooc.tcl BUILD_DIR PART PERIOD_NS FP16_ELEMENTS JOBS ?post_synth_resume?"
  exit 2
}
set build_dir [file normalize [lindex $argv 0]]
set part_name [lindex $argv 1]
set period_ns [lindex $argv 2]
set fp16_elements [lindex $argv 3]
set jobs [lindex $argv 4]
set native_input_fast_path [expr {[info exists ::env(NPU_FMA_NATIVE_INPUT_FAST_PATH)] ?
  $::env(NPU_FMA_NATIVE_INPUT_FAST_PATH) : 0}]
if {$native_input_fast_path ni {0 1}} {error "NPU_FMA_NATIVE_INPUT_FAST_PATH must be 0 or 1"}
set registered_context [expr {[info exists ::env(NPU_FMA_REGISTERED_CONTEXT)] ?
  $::env(NPU_FMA_REGISTERED_CONTEXT) : 0}]
if {$registered_context ni {0 1}} {error "NPU_FMA_REGISTERED_CONTEXT must be 0 or 1"}
set use_mmcm [expr {[info exists ::env(NPU_OOC_USE_MMCM)] && $::env(NPU_OOC_USE_MMCM) eq "1"}]
if {$use_mmcm && (!$registered_context || abs($period_ns-5.0)>1e-6)} {error "MMCM context requires registered parent and 5ns clock"}
set resume [expr {$argc == 6}]
if {$resume && [lindex $argv 5] ne "post_synth_resume"} {
  puts stderr "unsupported run mode"
  exit 2
}
if {$fp16_elements ni {1 2 4} || ![string is double -strict $period_ns]
    || !($period_ns >= 1.0 && $period_ns <= 1000.0)
    || ![string is integer -strict $jobs] || $jobs < 1 || $jobs > 8} {
  puts stderr "invalid period, FP16 lane count or thread count"
  exit 2
}
set script_dir [file dirname [file normalize [info script]]]
source [file join $script_dir npu_ooc_config.tcl]
npu_fpga_require_part $part_name
file mkdir $build_dir
set_param general.maxThreads $jobs
set_msg_config -id {Timing 38-242} -new_severity ERROR
set_msg_config -id {Route 35-197} -new_severity ERROR
set config_file [file join $build_dir synth_config.txt]
set checkpoint [file join $build_dir post_synth.dcp]
if {$resume} {
  set fd [open $config_file r]
  set config [read $fd]
  close $fd
  # 旧检查点没有此键，其固定前端等价于0；不能把旧DCP续作快速路径结果。
  if {![dict exists $config native_input_fast_path]} {dict set config native_input_fast_path 0}
  if {![dict exists $config registered_context]} {dict set config registered_context 0}
  if {![dict exists $config use_mmcm]} {dict set config use_mmcm 0}
  foreach key {part period_ns fp16_elements tag_width native_input_fast_path registered_context use_mmcm} value [list $part_name $period_ns $fp16_elements 24 $native_input_fast_path $registered_context $use_mmcm] {
    if {[dict get $config $key] ne $value} {error "checkpoint $key differs from requested configuration"}
  }
  if {[dict get $config sha256] ne [lindex [exec sha256sum $checkpoint] 0]} {
    error "checkpoint hash differs from synthesis configuration"
  }
  open_checkpoint $checkpoint
  if {[get_property PART [current_design]] ne $part_name ||
      abs([get_property PERIOD [get_clocks core_clk]] - double($period_ns)) > 1e-6} {
    error "checkpoint device or clock differs from requested configuration"
  }
} else {
set arithmetic_dir [file normalize [file join $script_dir ../../engines/complex/arithmetic]]
foreach name {npu_mixed_fma_helpers_pkg npu_mixed_fma_pipeline npu_mixed_fma_word_pipeline} {
  read_verilog -sv [file join $arithmetic_dir ${name}.sv]
}
if {$registered_context} {
  read_verilog -sv [file join $script_dir ../contexts/npu_ooc_clock_context.sv]
  read_verilog -sv [file join $script_dir ../contexts/npu_mixed_fma_timing_context.sv]
}

# 综合前建立时钟与 IO 预算，不能在综合后修改频率来改变验收结论。
set xdc_file [file join $build_dir target_clock.xdc]
set fd [open $xdc_file w]
puts $fd "create_clock -name core_clk -period $period_ns \[get_ports clk_i\]"
if {!$registered_context} {
  puts $fd "set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] \[get_ports clk_i\]"
} else {
  puts $fd {set_property IOSTANDARD LVCMOS18 [get_ports]}
}
puts $fd {set_clock_uncertainty 0.200 [get_clocks core_clk]}
puts $fd {set_false_path -from [get_ports reset_n]}
if {!$registered_context} {
  puts $fd {set_input_delay 1.000 -clock core_clk [get_ports -filter {DIRECTION == IN && NAME != clk_i && NAME != reset_n}]}
}
puts $fd {set_output_delay 1.000 -clock core_clk [all_outputs]}
close $fd
read_xdc $xdc_file
set top [expr {$registered_context ? "npu_mixed_fma_timing_context" : "npu_mixed_fma_word_pipeline"}]
set synth_args [list -top $top -part $part_name -flatten_hierarchy rebuilt \
  -generic [list FP16_ELEMENTS=$fp16_elements TAG_WIDTH=24 NATIVE_INPUT_FAST_PATH=$native_input_fast_path]]
if {!$registered_context} {lappend synth_args -mode out_of_context}
if {$registered_context} {lappend synth_args -generic USE_MMCM=$use_mmcm}
synth_design {*}$synth_args
set_clock_uncertainty 0.200 [get_clocks]
report_clocks -file [file join $build_dir clocks.rpt]
opt_design
write_checkpoint -force $checkpoint
set fd [open $config_file w]
puts $fd [dict create part $part_name period_ns $period_ns \
  fp16_elements $fp16_elements tag_width 24 native_input_fast_path $native_input_fast_path \
  registered_context $registered_context use_mmcm $use_mmcm \
  sha256 [lindex [exec sha256sum $checkpoint] 0]]
close $fd
}
report_utilization -file [file join $build_dir utilization_post_synth.rpt]
set port_context ""
if {!$registered_context} {set port_context [npu_ooc_apply_port_context {clk_i reset_n}]}
place_design
phys_opt_design
route_design
write_checkpoint -force [file join $build_dir post_route.dcp]
report_route_status -file [file join $build_dir route_status_post_route.rpt]
set f [open [file join $build_dir route_status_post_route.rpt] r]
set route_metrics [npu_ooc_parse_route_status [read $f]]
close $f
report_utilization -file [file join $build_dir utilization_post_route.rpt]
report_timing_summary -delay_type min_max -report_unconstrained \
  -file [file join $build_dir timing_summary_post_route.rpt]
report_timing -max_paths 32 -file [file join $build_dir timing_paths_post_route.rpt]
check_timing -verbose -file [file join $build_dir check_timing_post_route.rpt]

set metrics [dict create]
foreach kind {setup hold} option {-setup -hold} {
  set worst [get_timing_paths -quiet $option -max_paths 1]
  set slack NA
  if {[llength $worst]} {set slack [get_property SLACK [lindex $worst 0]]}
  set failing [get_timing_paths -quiet $option -max_paths 1000000 -nworst 1 -slack_lesser_than 0.0]
  set total 0.0
  foreach path $failing {set total [expr {$total + [get_property SLACK $path]}]}
  dict set metrics $kind [dict create worst_slack $slack \
    total_negative_slack $total failing_endpoints [llength $failing]]
}
set status PASS
set reason ""
if {[catch {npu_ooc_assert_timing $metrics} reason]} {set status FAIL}
if {[dict get $route_metrics errors]!=0 || [dict get $route_metrics explicit_gaps]!=0} {
  set status FAIL
  append reason " routing incomplete: $route_metrics"
}
set fd [open [file join $build_dir summary.txt] w]
puts $fd "top=[expr {$registered_context ? {npu_mixed_fma_timing_context} : {npu_mixed_fma_word_pipeline}}]"
puts $fd "part=$part_name period_ns=$period_ns fp16_elements=$fp16_elements"
puts $fd "native_input_fast_path=$native_input_fast_path"
puts $fd "registered_context=$registered_context use_mmcm=$use_mmcm route_metrics=$route_metrics"
puts $fd "port_context=$port_context"
puts $fd "metrics=$metrics"
puts $fd "timing_check=$status"
puts $fd "reason=$reason"
close $fd
puts "MIXED_FMA_WORD_OOC timing_check=$status metrics=$metrics"
if {$status ne "PASS"} {exit 2}
exit
