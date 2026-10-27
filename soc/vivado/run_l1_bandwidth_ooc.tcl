# 64-bank、4096-bit Matrix读口的资源/200MHz物理检查；仅代表L1互连边界。
set root [file normalize [file join [file dirname [info script]] ../..]]
set out [file normalize [lindex $argv 0]]
set mode [expr {$argc>1 ? [lindex $argv 1] : "synth"}]
if {$mode ni {synth impl}} {error "mode must be synth or impl"}
source [file join $root rtl/syn/vivado_100mhz/npu_ooc_config.tcl]
set cfg [npu_ooc_config]
set part [dict get $cfg part]
npu_fpga_require_part $part
file mkdir $out
create_project -in_memory -part $part
set_param general.maxThreads 2
set sources [list $root/rtl/npu_rtl_pkg.sv $root/rtl/common/npu_sync_sdp_ram.sv $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/memory/npu_l1_bank_read_port.sv $root/rtl/memory/npu_l1_bank_arbiter.sv $root/rtl/memory/npu_l1buf.sv $root/rtl/top/interconnect/npu_l1_wide_port.sv \
  $root/rtl/top/interconnect/npu_l1_client_fabric.sv]
set manifest [open [file join $out sources.txt] w]
puts $manifest "part=$part clock=[dict get $cfg period_ns] banks=64 L1=2097152 Matrix=4096 DMA=256 PV=128 mode=$mode"
puts $manifest [exec sha256sum {*}$sources]
close $manifest
read_verilog -sv $sources
set xdc [file join $out clock.xdc]
set f [open $xdc w]
puts $f "create_clock -name core_clk -period [dict get $cfg period_ns] \[get_ports clk_i\]"
puts $f "set_clock_uncertainty [dict get $cfg uncertainty_ns] \[get_clocks core_clk\]"
puts $f "set_property HD.CLK_SRC [npu_fpga_clock_source $part] \[get_ports clk_i\]"
close $f
read_xdc $xdc
synth_design -top npu_l1_client_fabric -part $part -mode out_of_context -directive [dict get $cfg directive] \
  -generic L1_BANKS=64 -generic L1_BYTES=2097152 -generic MATRIX_READ_DATA_W=4096 \
  -generic MATRIX_PARALLEL_READ_ENABLE=1 -generic COMPLEX_PARALLEL_READ_ENABLE=1 \
  -generic NATIVE_DMA_ENABLE=1 -generic NATIVE_DATA_W=256
report_utilization -hierarchical -file [file join $out synth_utilization.rpt]
report_timing_summary -delay_type min_max -file [file join $out synth_timing.rpt]
write_checkpoint -force [file join $out synth.dcp]
if {$mode eq "impl"} {
  opt_design
  place_design
  phys_opt_design
  route_design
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
  set f [open [file join $out implementation_summary.txt] w]
  puts $f "part=$part period_ns=[dict get $cfg period_ns] metrics=$metrics timing_check=$status reason=$reason"
  close $f
  puts "L1_NATIVE_OOC timing_check=$status metrics=$metrics"
  if {$status ne "PASS"} {exit 2}
}
