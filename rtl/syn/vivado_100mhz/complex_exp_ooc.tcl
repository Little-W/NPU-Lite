# Complex EXP有效流的独立物理核验；不能代替整核时序结果。
if {$argc != 4 && $argc != 5} {
  error "usage: complex_exp_ooc.tcl BUILD_DIR PART PERIOD_NS JOBS ?TAG_W?"
}
lassign $argv build_dir part_name period_ns jobs
# 默认16-bit不透明tag，用于流内归属；不把模型position或地址硬编码进算术单元。
set tag_width [expr {$argc == 5 ? [lindex $argv 4] : 16}]
set build_dir [file normalize $build_dir]
set script_dir [file dirname [file normalize [info script]]]
source [file join $script_dir npu_ooc_config.tcl]
npu_fpga_require_part $part_name
if {![string is double -strict $period_ns] || !($period_ns >= 1 && $period_ns <= 1000)
    || ![string is integer -strict $jobs] || $jobs < 1 || $jobs > 8
    || ![string is integer -strict $tag_width] || $tag_width < 1 || $tag_width > 32} {
  error "invalid target period or thread count"
}
file mkdir $build_dir
set_param general.maxThreads $jobs
set_msg_config -id {Timing 38-242} -new_severity ERROR
set_msg_config -id {Route 35-197} -new_severity ERROR
set arithmetic_dir [file normalize [file join $script_dir ../../engines/complex/arithmetic]]
set rtl_root [file normalize [file join $script_dir ../..]]
foreach relative {engines/npu_engine_pkg.sv common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv} {
  read_verilog -sv [file join $rtl_root $relative]
}
foreach name {npu_complex_math_seq_pkg npu_fp32_mul_pipeline npu_fp32_add_pipeline npu_complex_exp_reduce_pipeline npu_complex_exp_polynomial_stage npu_complex_exp_pipeline} {
  set source [file join $arithmetic_dir ${name}.sv]
  puts "SOURCE_SHA256 [exec sha256sum $source]"
  read_verilog -sv $source
}
set fd [open [file join $build_dir target_clock.xdc] w]
puts $fd "create_clock -name core_clk -period $period_ns \[get_ports clk_i\]"
puts $fd "set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] \[get_ports clk_i\]"
puts $fd {set_clock_uncertainty 0.200 [get_clocks core_clk]}
puts $fd {set_false_path -from [get_ports reset_n]}
puts $fd {set_input_delay 1.000 -clock core_clk [get_ports -filter {DIRECTION == IN && NAME != clk_i && NAME != reset_n}]}
puts $fd {set_output_delay 1.000 -clock core_clk [all_outputs]}
close $fd
read_xdc [file join $build_dir target_clock.xdc]
synth_design -top npu_complex_exp_pipeline -part $part_name \
  -flatten_hierarchy rebuilt -mode out_of_context -generic TAG_WIDTH=$tag_width
set_property HD.PARTITION 1 [current_design]
opt_design
write_checkpoint -force [file join $build_dir post_synth.dcp]
report_utilization -file [file join $build_dir utilization_post_synth.rpt]
report_timing_summary -delay_type min_max -file [file join $build_dir timing_summary_post_synth.rpt]
set fd [open [file join $build_dir summary_post_synth.txt] w]
puts $fd "part=$part_name period_ns=$period_ns tag_width=$tag_width"
foreach {kind option} {setup -setup hold -hold} {
  set worst [get_timing_paths -quiet $option -max_paths 1]
  if {[llength $worst]} {puts $fd "${kind}_slack_ns=[get_property SLACK [lindex $worst 0]]"}
}
close $fd
# 与整核 OOC 使用相同物理上下文；保持原有时钟、IO 和 hold 预算。
# 不指定范围时允许全器件放置，不能把两种结果混为同一物理配置。
set physical_region [npu_ooc_slr]
if {$physical_region ne ""} {
  if {[llength [get_slrs -quiet $physical_region]] != 1} {
    error "missing physical region $physical_region"
  }
  create_pblock converter_region
  resize_pblock [get_pblocks converter_region] -add $physical_region
  add_cells_to_pblock [get_pblocks converter_region] [get_cells]
}
set port_context [npu_ooc_apply_port_context {clk_i reset_n}]
place_design
write_checkpoint -force [file join $build_dir post_place.dcp]
report_timing_summary -delay_type min_max -report_unconstrained \
  -file [file join $build_dir timing_summary_post_place.rpt]
phys_opt_design -directive ExploreWithHoldFix
route_design
write_checkpoint -force [file join $build_dir post_route.dcp]
report_route_status -file [file join $build_dir route_status_post_route.rpt]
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
set fd [open [file join $build_dir summary.txt] w]
puts $fd "top=npu_complex_exp_pipeline"
puts $fd "part=$part_name period_ns=$period_ns tag_width=$tag_width"
puts $fd "physical_region=$physical_region"
puts $fd "port_context=$port_context"
puts $fd "metrics=$metrics"
puts $fd "timing_check=$status"
puts $fd "reason=$reason"
close $fd
puts "COMPLEX_EXP_OOC timing_check=$status metrics=$metrics"
if {$status ne "PASS"} {exit 2}
exit
