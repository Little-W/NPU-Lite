source [file join [file dirname [info script]] npu_ooc_config.tcl]
foreach name {TARGET_CLK_MHZ CLOCK_UNCERTAINTY_NS SYNTH_DIRECTIVE PART NPU_OOC_AXI_DATA_W} {
  unset -nocomplain ::env($name)
}
proc require {expression label} {
  if {![uplevel 1 [list expr $expression]]} { error $label }
}
set config [npu_ooc_config]
require {[dict get $config part] eq "xcvu13p-fhgb2104-2-i"} "default FPGA part"
require {[dict get $config frequency_mhz] == 200} "default must be 200MHz"
require {abs([dict get $config period_ns] - 1000.0/200) < .000001} "200MHz period"
require {[dict get $config uncertainty_ns] == .2} "default uncertainty"
require {[dict get $config directive] eq "Default"} "default directive"
set ::env(TARGET_CLK_MHZ) 100
require {[dict get [npu_ooc_config] period_ns] == 10.0} "explicit historical 100MHz period"
set ::env(TARGET_CLK_MHZ) 120
set ::env(SYNTH_DIRECTIVE) AreaOptimized_high
set config [npu_ooc_config]
require {abs([dict get $config period_ns] - 1000.0/120) < .000001} "120MHz period"
require {[dict get $config directive] eq "AreaOptimized_high"} "directive override"
foreach bad {0 -100 NaN Inf invalid 1001} {
  set ::env(TARGET_CLK_MHZ) $bad
  require {[catch {npu_ooc_config}]} "accepted invalid frequency $bad"
}
set ::env(TARGET_CLK_MHZ) 100
foreach bad {-1 NaN Inf invalid 10} {
  set ::env(CLOCK_UNCERTAINTY_NS) $bad
  require {[catch {npu_ooc_config}]} "accepted invalid uncertainty $bad"
}
unset ::env(CLOCK_UNCERTAINTY_NS)
set ::env(SYNTH_DIRECTIVE) invalid
require {[catch {npu_ooc_config}]} "accepted invalid directive"
puts "PASS: NPU OOC clock and synthesis directive configuration"

require {[npu_ooc_axi_data_width]==256} "default native AXI width"
foreach width {64 128 256} {
  set ::env(NPU_OOC_AXI_DATA_W) $width
  require {[npu_ooc_axi_data_width]==$width} "native AXI width override"
}
foreach width {0 32 512 invalid {256;exit}} {
  set ::env(NPU_OOC_AXI_DATA_W) $width
  require {[catch {npu_ooc_axi_data_width}]} "invalid native AXI width accepted"
}
unset ::env(NPU_OOC_AXI_DATA_W)
puts "PASS: NPU OOC native AXI width configuration"

set good [dict create worst_slack .001 total_negative_slack 0 failing_endpoints 0]
npu_ooc_assert_timing [dict create setup $good hold $good]
foreach field {worst_slack total_negative_slack failing_endpoints} bad {-0.001 -1 1} {
  foreach kind {setup hold} {
    set metrics [dict create setup $good hold $good]
    dict set metrics $kind $field $bad
    require {[catch {npu_ooc_assert_timing $metrics}]} "accepted $kind $field failure"
  }
}
foreach bad {NA NaN Inf invalid} {
  set metrics [dict create setup $good hold $good]
  dict set metrics setup worst_slack $bad
  require {[catch {npu_ooc_assert_timing $metrics}]} "accepted invalid slack $bad"
}
puts "PASS: NPU OOC requires nonnegative setup/hold and zero failing endpoints"
unset -nocomplain ::env(NPU_OOC_SLR)
require {[npu_ooc_slr] eq ""} "default region must be unrestricted"
foreach value {SLR0 SLR1 SLR2 SLR3} {
  set ::env(NPU_OOC_SLR) $value
  require {[npu_ooc_slr] eq $value} "valid SLR rejected"
}
foreach value {SLR4 SLR-1 0 all} {
  set ::env(NPU_OOC_SLR) $value
  require {[catch {npu_ooc_slr}]} "invalid SLR accepted"
}
unset ::env(NPU_OOC_SLR)

unset -nocomplain ::env(NPU_OOC_PARTPIN_SLR)
require {[npu_ooc_apply_port_context {clk_i reset_n}] eq ""} "default port context must be unchanged"
foreach value {SLR4 SLR-1 all {SLR0;exit}} {
  set ::env(NPU_OOC_PARTPIN_SLR) $value
  require {[catch {npu_ooc_apply_port_context {clk_i reset_n}}]} "invalid port context accepted"
}
unset ::env(NPU_OOC_PARTPIN_SLR)
puts "PASS: OOC port context is optional and rejects invalid regions"

set full_report {
  # of routable nets..................... : 106297 :
  # of fully routed nets................. : 106297 :
  # of nets with routing errors.......... : 0 :
}
require {[dict get [npu_ooc_parse_route_status $full_report] explicit_gaps]==0} "fully routed report omitted gaps"
set partial_report [string map {106297 106298} $full_report]
set partial_report [string replace $partial_report \
  [string first {fully routed nets} $partial_report] end {fully routed nets : 106297 :
  # of nets with routing errors : 0 :}]
require {[dict get [npu_ooc_parse_route_status $partial_report] explicit_gaps]==-1} "partial routing was accepted"
require {[dict get [npu_ooc_parse_route_status "$full_report\n# of nets with explicit gaps : 1 :"] explicit_gaps]==1} "explicit gap was hidden"
require {[dict get [npu_ooc_parse_route_status {# of nets with routing errors : 0 :}] explicit_gaps]==-1} "missing routing counts were accepted"
require {[dict get [npu_ooc_parse_route_status [string map {{errors.......... : 0} {errors.......... : 1}} $full_report]] explicit_gaps]==-1} "routing errors were hidden"
puts "PASS: route status requires complete routing evidence when gaps are omitted"

# Parse the production scripts with Vivado commands recorded instead of run.
# This verifies both scripts use the same pre-synthesis XDC and directive.
foreach command {set_param create_project read_verilog opt_design report_utilization report_timing_summary report_timing write_checkpoint close_project} {
  proc $command {args} {}
}
proc get_parts {args} { return [lindex $args end] }
proc read_xdc {path} { set ::recorded_xdc [read [set fd [open $path]]]; close $fd }
proc synth_design {args} { set ::recorded_synth $args }
proc exit {args} {}
set repo [file normalize [file join [file dirname [info script]] ../../..]]
set temp [file join $repo .work npu_ooc_config_test_[pid]]
set ::env(SYNTH_DIRECTIVE) AreaOptimized_high
unset ::env(TARGET_CLK_MHZ)
foreach kind {matrix_vector complex} {
  set argc 2
  set argv [list [file join $temp $kind] 2]
  source [file join $repo soc vivado run_${kind}_ooc_xc7a200t.tcl]
  require {[string match {*-period 5.000000*} $::recorded_xdc]} "wrong default OOC synthesis period"
  require {[string match {*set_clock_uncertainty 0.200*} $::recorded_xdc]} "wrong synthesis uncertainty"
  set part_index [lsearch -exact $::recorded_synth -part]
  require {$part_index >= 0 && [lindex $::recorded_synth [expr {$part_index+1}]] eq "xcvu13p-fhgb2104-2-i"} "wrong OOC device"
  set index [lsearch -exact $::recorded_synth -directive]
  require {$index >= 0 && [lindex $::recorded_synth [expr {$index+1}]] eq "AreaOptimized_high"} "directive missing from synth_design"
}
file delete -force $temp
puts "PASS: Matrix/Complex OOC scripts apply clock and directive before synthesis"
