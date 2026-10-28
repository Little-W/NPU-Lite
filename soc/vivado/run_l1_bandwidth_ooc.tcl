# 64-bank、4096-bit Matrix读口的资源/200MHz物理检查；仅代表L1互连边界。
set root [file normalize [file join [file dirname [info script]] ../..]]
set out [file normalize [lindex $argv 0]]
set mode [expr {$argc>1 ? [lindex $argv 1] : "synth"}]
if {$mode ni {synth impl}} {error "mode must be synth or impl"}
source [file join $root rtl/syn/vivado_100mhz/npu_ooc_config.tcl]
set cfg [npu_ooc_config]
set part [dict get $cfg part]
set registered_context [expr {[info exists ::env(NPU_L1_REGISTERED_CONTEXT)] && $::env(NPU_L1_REGISTERED_CONTEXT) eq "1"}]
set use_mmcm [expr {[info exists ::env(NPU_OOC_USE_MMCM)] && $::env(NPU_OOC_USE_MMCM) eq "1"}]
if {$use_mmcm && (!$registered_context || abs([dict get $cfg period_ns]-5.0)>1e-6)} {
  error "MMCM context requires registered parent and 5ns input/output clock"
}
npu_fpga_require_part $part
file mkdir $out
create_project -in_memory -part $part
set_param general.maxThreads 2
set sources [list $root/rtl/npu_rtl_pkg.sv $root/rtl/common/npu_sync_sdp_ram.sv $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/memory/npu_l1_bank_read_port.sv $root/rtl/memory/npu_l1_bank_arbiter.sv $root/rtl/memory/npu_l1buf.sv $root/rtl/top/interconnect/npu_l1_wide_port.sv \
  $root/rtl/top/interconnect/npu_l1_client_fabric.sv]
if {$registered_context} {
  lappend sources $root/rtl/syn/contexts/npu_ooc_clock_context.sv $root/soc/vivado/npu_l1_timing_context.sv
}
set manifest [open [file join $out sources.txt] w]
puts $manifest "part=$part clock=[dict get $cfg period_ns] banks=64 L1=2097152 Matrix=4096 DMA=256 PV=128 mode=$mode registered_context=$registered_context use_mmcm=$use_mmcm"
puts $manifest [exec sha256sum {*}$sources]
close $manifest
read_verilog -sv $sources
set xdc [file join $out clock.xdc]
set f [open $xdc w]
puts $f "create_clock -name core_clk -period [dict get $cfg period_ns] \[get_ports clk_i\]"
puts $f "set_clock_uncertainty [dict get $cfg uncertainty_ns] \[get_clocks core_clk\]"
if {$registered_context} {
  puts $f {set_property IOSTANDARD LVCMOS18 [get_ports]}
  puts $f {set_false_path -from [get_ports reset_n]}
  puts $f {set_output_delay 1.000 -clock core_clk [all_outputs]}
} else {
  puts $f "set_property HD.CLK_SRC [npu_fpga_clock_source $part] \[get_ports clk_i\]"
}
close $f
read_xdc $xdc
set synth_args [list -top [expr {$registered_context ? "npu_l1_timing_context" : "npu_l1_client_fabric"}] -part $part -directive [dict get $cfg directive] \
  -generic L1_BANKS=64 -generic L1_BYTES=2097152 -generic MATRIX_READ_DATA_W=4096 \
  -generic MATRIX_PARALLEL_READ_ENABLE=1 -generic COMPLEX_PARALLEL_READ_ENABLE=1 \
  -generic NATIVE_DMA_ENABLE=1 -generic NATIVE_DATA_W=256]
if {$registered_context} {lappend synth_args -generic USE_MMCM=$use_mmcm} else {lappend synth_args -mode out_of_context}
synth_design {*}$synth_args
# generated clocks保留同样的0.2ns预算，不能只约束MMCM上游输入时钟。
set_clock_uncertainty [dict get $cfg uncertainty_ns] [get_clocks]
report_clocks -file [file join $out clocks.rpt]
report_utilization -hierarchical -file [file join $out synth_utilization.rpt]
report_timing_summary -delay_type min_max -file [file join $out synth_timing.rpt]
write_checkpoint -force [file join $out synth.dcp]
if {$mode eq "impl"} {
  opt_design
  set region [npu_ooc_slr]
  if {$region ne ""} {
    create_pblock l1_region
    resize_pblock [get_pblocks l1_region] -add $region
    if {$registered_context} {add_cells_to_pblock [get_pblocks l1_region] [get_cells u_fabric]} else {add_cells_to_pblock [get_pblocks l1_region] [get_cells]}
  }
  place_design
  phys_opt_design -directive ExploreWithHoldFix
  route_design
  set route_report [report_route_status -return_string]
  set rf [open [file join $out route_status.rpt] w];puts $rf $route_report;close $rf
  set route_metrics [npu_ooc_parse_route_status $route_report]
  report_utilization -hierarchical -file [file join $out routed_utilization.rpt]
  report_timing_summary -delay_type min_max -report_unconstrained -file [file join $out routed_timing.rpt]
  report_timing -max_paths 20 -file [file join $out routed_paths.rpt]
  write_checkpoint -force [file join $out routed.dcp]
  check_timing -verbose -file [file join $out check_timing.rpt]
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
  if {[dict get $route_metrics errors]!=0 || [dict get $route_metrics explicit_gaps]!=0} {set status FAIL;append reason " routing incomplete: $route_metrics"}
  set f [open [file join $out implementation_summary.txt] w]
  puts $f "part=$part period_ns=[dict get $cfg period_ns] metrics=$metrics timing_check=$status reason=$reason registered_context=$registered_context use_mmcm=$use_mmcm region=$region route_metrics=$route_metrics"
  close $f
  puts "L1_NATIVE_OOC timing_check=$status metrics=$metrics"
  if {$status ne "PASS"} {exit 2}
}
