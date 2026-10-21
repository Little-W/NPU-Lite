# 1024 MAC 流式阵列组件的物理核验；结果不能代替整核或 SoC 验收。
if {$argc != 6 && $argc != 7} {
  puts stderr "usage: matrix_stream_tile_ooc.tcl BUILD_DIR PART PERIOD_NS ROWS COLUMNS JOBS ?post_synth_resume?"
  exit 2
}
set build_dir [file normalize [lindex $argv 0]]
set part_name [lindex $argv 1]
set period_ns [lindex $argv 2]
set rows [lindex $argv 3]
set columns [lindex $argv 4]
set jobs [lindex $argv 5]
set resume [expr {$argc == 7}]
if {$resume && [lindex $argv 6] ne "post_synth_resume"} {
  puts stderr "unsupported run mode"
  exit 2
}
if {$rows ni {1 2 4 8 16} || $columns ni {4 8 16 32} || ![string is double -strict $period_ns]
    || !($period_ns >= 1.0 && $period_ns <= 1000.0)
    || ![string is integer -strict $jobs] || $jobs < 1 || $jobs > 8} {
  puts stderr "invalid period, array dimensions or thread count"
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
  foreach key {part period_ns rows columns tag_width} value [list $part_name $period_ns $rows $columns 16] {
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
set rtl_dir [file normalize [file join $script_dir ../..]]
foreach name {
  npu_rtl_pkg.sv engines/npu_engine_pkg.sv
  common/npu_sync_sdp_ram.sv common/npu_sync_fifo.sv
  engines/matrix/array/npu_matrix_base_mul4x8.sv
  engines/matrix/array/npu_matrix_segmented_adder64.sv
  engines/matrix/array/npu_matrix_outer_pe.sv
  engines/matrix/tiles/npu_matrix_stream_tile.sv
} {
  read_verilog -sv [file join $rtl_dir $name]
}

# 综合前建立时钟与 IO 预算，不能在综合后修改频率来改变验收结论。
set xdc_file [file join $build_dir target_clock.xdc]
set fd [open $xdc_file w]
puts $fd "create_clock -name core_clk -period $period_ns \[get_ports clk_i\]"
puts $fd "set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] \[get_ports clk_i\]"
puts $fd {set_clock_uncertainty 0.200 [get_clocks core_clk]}
puts $fd {set_false_path -from [get_ports reset_n]}
puts $fd {set_input_delay 1.000 -clock core_clk [get_ports -filter {DIRECTION == IN && NAME != clk_i && NAME != reset_n}]}
puts $fd {set_output_delay 1.000 -clock core_clk [all_outputs]}
close $fd
read_xdc $xdc_file
synth_design -top npu_matrix_stream_tile -part $part_name \
  -flatten_hierarchy rebuilt -mode out_of_context \
  -generic [list ROWS=$rows COLUMNS=$columns TAG_WIDTH=16]
opt_design
write_checkpoint -force $checkpoint
set fd [open $config_file w]
puts $fd [dict create part $part_name period_ns $period_ns \
  rows $rows columns $columns tag_width 16 sha256 [lindex [exec sha256sum $checkpoint] 0]]
close $fd
}
report_utilization -file [file join $build_dir utilization_post_synth.rpt]
# 可选限定一个 SLR，减少大器件上不必要的跨区域连线；不修改时钟和 IO 预算。
set physical_region [npu_ooc_slr]
if {$physical_region ne ""} {
  if {[llength [get_slrs -quiet $physical_region]] != 1} {
    error "missing physical region $physical_region"
  }
  create_pblock matrix_tile_region
  resize_pblock [get_pblocks matrix_tile_region] -add $physical_region
  add_cells_to_pblock [get_pblocks matrix_tile_region] [get_cells]
  report_utilization -pblocks [get_pblocks matrix_tile_region] \
    -file [file join $build_dir physical_region_utilization.rpt]
}
set port_context [npu_ooc_apply_port_context {clk_i reset_n}]
place_design
write_checkpoint -force [file join $build_dir post_place.dcp]
report_timing_summary -delay_type min_max -report_unconstrained \
  -file [file join $build_dir timing_summary_post_place.rpt]
report_timing -max_paths 32 -file [file join $build_dir timing_paths_post_place.rpt]
phys_opt_design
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
puts $fd "top=npu_matrix_stream_tile"
puts $fd "part=$part_name period_ns=$period_ns rows=$rows columns=$columns"
puts $fd "physical_region=$physical_region port_context=$port_context"
puts $fd "metrics=$metrics"
puts $fd "timing_check=$status"
puts $fd "reason=$reason"
close $fd
puts "MATRIX_STREAM_TILE_OOC timing_check=$status metrics=$metrics"
if {$status ne "PASS"} {exit 2}
exit
