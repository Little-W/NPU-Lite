# 按真实整核层级报告源模块的 setup/hold，保留跨模块和端口路径。
# 这里只做分析，不改时钟、物理位置或时序例外，不能替代最终整核验收。
if {$argc != 2} {
  error "usage: report_hierarchy_timing.tcl CHECKPOINT OUTPUT_DIR"
}
set checkpoint [file normalize [lindex $argv 0]]
set output_dir [file normalize [lindex $argv 1]]
file mkdir $output_dir
set_param general.maxThreads 2
open_checkpoint $checkpoint
puts "CHECKPOINT_SHA256 [exec sha256sum $checkpoint]"
report_clocks -file [file join $output_dir clocks.rpt]
write_xdc -force [file join $output_dir analysis_constraints.xdc]

# 通配前缀同时兼容整核 engine_cluster 与独立引擎，不使用已删除的旧层级。
set groups {
  scheduler *u_task_scheduler/*
  axi_slave *u_axi_slave_frontend/*
  command_frontend *u_cmd_frontend/*
  descriptor_loader *u_external_desc_loader/*
  dma *u_dma_engine/*
  matrix_vector *u_matrix_vector_engine/*
  matrix_group_requant *u_group_requant_controller/*
  matrix_array *u_array/*
  complex *u_complex_engine/*
  complex_legacy *u_legacy_path/*
  complex_mixed_stream *u_mixed_fma_stream/*
  l1 *u_l1buf/*
  lsc *u_lsc/*
}
set summary [open [file join $output_dir source_groups.tsv] w]
puts $summary "group\tsequential_cells\tcheck\tworst_slack_ns\tstartpoint\tendpoint"
proc source_group_report {name starts output_dir summary {ends {}}} {
  foreach check {setup hold} delay_type {max min} {
    set args [list -quiet -from $starts -max_paths 1]
    if {[llength $ends]} {lappend args -to $ends}
    set path [get_timing_paths -$check {*}$args]
    if {![llength $path]} {
      puts $summary "$name\t[llength $starts]\t$check\tNA\tNA\tNA"
      continue
    }
    set path [lindex $path 0]
    puts $summary "$name\t[llength $starts]\t$check\t[get_property SLACK $path]\t[get_property STARTPOINT_PIN $path]\t[get_property ENDPOINT_PIN $path]"
    set args [list -delay_type $delay_type -from $starts -max_paths 20 -nworst 1 \
      -path_type full -input_pins -routable_nets \
      -file [file join $output_dir timing_${name}_${check}.rpt]]
    if {[llength $ends]} {lappend args -to $ends}
    report_timing {*}$args
  }
  flush $summary
}
foreach {group_name cell_pattern} $groups {
  set cells [get_cells -quiet -hierarchical -filter "NAME =~ $cell_pattern && IS_SEQUENTIAL"]
  if {![llength $cells]} {
    puts "WARNING: source group $group_name is absent: $cell_pattern"
    continue
  }
  source_group_report $group_name $cells $output_dir $summary
}
# 明确区分真正寄存器间路径与缺少父级时钟/端口上下文的独立接口路径。
# 该分类不会移除全局 IO 检查，也不把此子集称为整核通过。
set sequential [get_cells -quiet -hierarchical -filter IS_SEQUENTIAL]
source_group_report register_to_register $sequential $output_dir $summary $sequential
close $summary
report_timing_summary -delay_type min_max -report_unconstrained \
  -file [file join $output_dir global_timing.rpt]
puts "HIERARCHY_TIMING_REPORTS $output_dir"
exit
