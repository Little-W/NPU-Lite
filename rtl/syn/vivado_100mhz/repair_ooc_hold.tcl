# 从现有 OOC 检查点修复 hold，不修改时钟、IO 预算或时序例外。
if {$argc != 5} {
  error "usage: repair_ooc_hold.tcl CHECKPOINT BUILD_DIR PART PERIOD_NS JOBS"
}
lassign $argv checkpoint build_dir part_name period_ns jobs
source [file join [file dirname [file normalize [info script]]] npu_ooc_config.tcl]
npu_fpga_require_part $part_name
if {![string is double -strict $period_ns] || !($period_ns >= 1 && $period_ns <= 1000)
    || ![string is integer -strict $jobs] || $jobs < 1 || $jobs > 8} {
  error "invalid target period or thread count"
}
file mkdir $build_dir
set_param general.maxThreads $jobs
set_msg_config -id {Timing 38-242} -new_severity ERROR
set_msg_config -id {Route 35-197} -new_severity ERROR
open_checkpoint $checkpoint
if {[get_property PART [current_design]] ne $part_name} {error "checkpoint device mismatch"}
foreach clock [get_clocks] {
  if {abs([get_property PERIOD $clock]-double($period_ns)) > 1e-6} {
    error "checkpoint clock period differs from requested target"
  }
}
if {![llength [get_clocks]]} {error "checkpoint has no clock"}
puts "INPUT_CHECKPOINT_SHA256 [exec sha256sum $checkpoint]"
write_xdc -force [file join $build_dir before.xdc]
report_clocks -file [file join $build_dir clocks.rpt]
proc metrics {} {
  set result [dict create]
  foreach kind {setup hold} flag {-setup -hold} {
    set worst [get_timing_paths -quiet $flag -max_paths 1]
    set slack NA
    if {[llength $worst]} {set slack [get_property SLACK [lindex $worst 0]]}
    set paths [get_timing_paths -quiet $flag -max_paths 1000000 -nworst 1 -slack_lesser_than 0.0]
    set total 0.0
    foreach path $paths {set total [expr {$total+[get_property SLACK $path]}]}
    dict set result $kind [dict create worst_slack $slack \
      total_negative_slack $total failing_endpoints [llength $paths]]
  }
  return $result
}
set before [metrics]
puts "HOLD_REPAIR_BEFORE $before"
report_timing -delay_type min -max_paths 32 -file [file join $build_dir hold_before.rpt]
set after $before
foreach option {-hold_fix -aggressive_hold_fix} {
  if {[dict get $after hold worst_slack] >= 0} {break}
  # UG835: 默认 phys_opt 不进行 hold 修复，须显式选择该优化。
  phys_opt_design $option
  route_design
  set after [metrics]
  puts "HOLD_REPAIR_AFTER option=$option metrics=$after"
}
write_checkpoint -force [file join $build_dir post_route.dcp]
write_xdc -force [file join $build_dir after.xdc]
report_route_status -file [file join $build_dir route_status.rpt]
report_utilization -file [file join $build_dir utilization.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $build_dir timing.rpt]
report_timing -delay_type max -max_paths 32 -file [file join $build_dir setup.rpt]
report_timing -delay_type min -max_paths 32 -file [file join $build_dir hold.rpt]
set status PASS
set reason ""
if {[catch {npu_ooc_assert_timing $after} reason]} {set status FAIL}
set fd [open [file join $build_dir summary.txt] w]
puts $fd "checkpoint=$checkpoint part=$part_name period_ns=$period_ns"
puts $fd "before=$before"
puts $fd "after=$after"
puts $fd "timing_check=$status"
puts $fd "reason=$reason"
close $fd
puts "OOC_HOLD_REPAIR timing_check=$status metrics=$after"
if {$status ne "PASS"} {exit 2}
exit
