# Run with tclsh; tests configuration and hard gates without Vivado licenses.
source [file join [file dirname [info script]] soc_fpga_acceptance.tcl]
proc expect {condition message} {
  if {![uplevel 1 [list expr $condition]]} { error $message }
}
unset -nocomplain ::env(TARGET_CLK_MHZ)
unset -nocomplain ::env(SOC_FPGA_SCOPE)
expect {[soc_fpga_scope] eq "soc_core"} {default must implement the internal SoC core}
expect {[soc_fpga_synthesis_mode] eq {-mode out_of_context}} {internal AXI ports must not become pads}
set ::env(SOC_FPGA_SCOPE) raw_boundary
expect {[soc_fpga_synthesis_mode] eq {}} {historical boundary synthesis mode changed}
set ::env(SOC_FPGA_SCOPE) board
expect {[catch {soc_fpga_scope}]} {unknown board scope accepted without a shell}
unset ::env(SOC_FPGA_SCOPE)
expect {[soc_fpga_period_ns] == 10.0} {default deployment target must be 100 MHz}
set ::env(TARGET_CLK_MHZ) 100
expect {[soc_fpga_period_ns] == 10.0} {100 MHz must be constrained to 10 ns}
set ::env(TARGET_CLK_MHZ) 120
expect {[soc_fpga_period_ns] == 8.333} {historical 120 MHz period changed}
foreach frequency {0 -1 NaN Inf 1001 invalid} {
  set ::env(TARGET_CLK_MHZ) $frequency
  expect {[catch {soc_fpga_period_ns}]} "invalid clock accepted: $frequency"
}
set input {ENABLE_ICACHE=0 ENABLE_DCACHE=0 AXI_PINGPONG_MASTER_STAGES=0 ENABLE_EXTERNAL_DDR=1 NPU_MATRIX_SCALAR_ENABLE=0 NPU_DESC_CONTEXT_W=1728}
set ::env(SOC_NPU_PROFILE) generic
set result [soc_fpga_npu_generics $input]
foreach name {ENABLE_ICACHE ENABLE_DCACHE AXI_PINGPONG_MASTER_STAGES ENABLE_EXTERNAL_DDR} {
  expect {[lsearch -exact $result [lsearch -inline -glob $input "$name=*"]] >= 0} "CPU/SoC option changed: $name"
}
foreach option {NPU_MATRIX_SCALAR_ENABLE=1 NPU_MATRIX_W4A8_ONLY=0 NPU_VECTOR_ENABLE=1 NPU_COMPLEX_GENERIC_SUM_STREAMS=1 NPU_COMPLEX_GENERIC_SOFTMAX_STAT=1 NPU_COMPLEX_FP16_MIXED_PIPELINE=1 NPU_COMPLEX_MIXED_FMA_STREAM=1 NPU_COMPLEX_LEGACY_SLOW_CONTROLLER=1 NPU_COMPLEX_QWEN_NORM_ONLY_CONTROLLER=0 NPU_DESC_CONTEXT_W=2048} {
  expect {[lsearch -exact $result $option] >= 0} "generic NPU option missing: $option"
  set name [lindex [split $option =] 0]
  expect {[llength [lsearch -all -glob $result "$name=*"]] == 1} "duplicate generic: $name"
}
set ::env(SOC_NPU_PROFILE) top
expect {[soc_fpga_npu_generics $input] eq $input} {top profile changed generics}
set ::env(SOC_NPU_PROFILE) invalid
expect {[catch {soc_fpga_npu_generics $input}]} {invalid NPU profile accepted}

set build [file normalize [file join [pwd] soc_fpga_acceptance_test_[pid]]]
file mkdir $build
proc read_xdc {path} { set ::constraint_path $path }
proc current_project {} { return mock_project }
proc get_parts {args} { return [lindex $args end] }
set ::test_part [npu_fpga_part]
proc get_property {property object} {
  switch -- $property {
    PART { return $::test_part }
    LUT_ELEMENTS { return 134600 }
    FLIPFLOPS { return 269200 }
    DSP { return 740 }
    BLOCK_RAMS { return 365 }
    SLACK { return $::test_hold }
    default { error "unexpected device query $property" }
  }
}
proc get_sites {args} { error "no open design before synthesis" }
proc get_ports {args} { error "no open design before synthesis" }
proc set_property {args} { error "no open design before synthesis" }
soc_fpga_read_clock_constraint $build 10.0
set fd [open $::constraint_path r]
set xdc [read $fd]
close $fd
expect {[string first {-period 10.000000000} $xdc] >= 0} {100 MHz XDC missing}
expect {[string first {set_clock_uncertainty 0.200} $xdc] >= 0} {uncertainty missing}
foreach direction {input output} {
  expect {[string first "set_${direction}_delay -clock core_clk -max 1.000" $xdc] >= 0} "maximum $direction interface delay missing"
  expect {[string first "set_${direction}_delay -clock core_clk -min 0.000" $xdc] >= 0} "minimum $direction interface delay missing"
}
expect {[string first {set_property HD.CLK_SRC BUFGCE_X0Y0 [get_ports clk_i]} $xdc] >= 0} {deferred OOC clock source missing}

# Primitive queries isolate the device-fit gate and exercise BRAM18 accounting.
proc get_hierarchy_lut_count {args} { return $::test_luts }
proc get_cells {args} {
  set filter [lindex $args end]
  if {[string first FD $filter] >= 0} { return [lrepeat $::test_ff ff] }
  if {[string first DSP48 $filter] >= 0} { return [lrepeat $::test_dsp dsp] }
  if {[string first RAMB36 $filter] >= 0} { return [lrepeat $::test_bram36 bram] }
  if {[string first RAMB18 $filter] >= 0} { return [lrepeat $::test_bram18 bram] }
  error "unexpected resource query: $args"
}
set ::test_luts 100000
set ::test_ff 269200
set ::test_dsp 740
set ::test_bram36 364
set ::test_bram18 2
soc_fpga_resource_check $build post_synth
foreach variable {test_luts test_ff test_dsp test_bram18} {
  set previous [set ::$variable]
  set ::$variable [expr {$previous + 40000}]
  expect {[catch {soc_fpga_resource_check $build post_synth}]} "overflow accepted: $variable"
  set ::$variable $previous
}
proc get_timing_paths {args} { return {hold_path} }
proc report_drc {args} { set ::drc_called 1 }
set ::test_hold -0.001
expect {[catch {soc_fpga_route_timing_check $build}]} {negative hold slack accepted}
set ::test_hold 0.0
soc_fpga_route_timing_check $build
expect {$::drc_called == 1} {routed DRC report missing}
proc assert_l1_bram_mapping {args} {
  lappend ::called_gates l1
  if {$::inject_failures} { error {L1 mapping failed} }
}
proc assert_distributed_ram_budget {args} {
  lappend ::called_gates lutram
  if {$::inject_failures} { error {LUTRAM budget failed} }
}
proc assert_matrix_complex_lut_budget {args} {
  lappend ::called_gates compute_lut
  if {$::inject_failures} { error {compute LUT budget failed} }
}
proc assert_matrix_complex_lutram_budget {args} {
  lappend ::called_gates compute_lutram
}
set ::inject_failures 1
set ::called_gates {}
expect {[catch {soc_fpga_check_stage $build post_synth 1048576 100000 70000 512 -0.1}]} {failed stage accepted}
expect {$::called_gates eq {l1 lutram compute_lut compute_lutram}} {a failed gate skipped later diagnostics}
set fd [open [file join $build acceptance_post_synth.txt] r]
set acceptance [read $fd]
close $fd
expect {[string first {failure_count=4} $acceptance] >= 0} {missing complete failure list}
set ::inject_failures 0
soc_fpga_check_stage $build post_route 1048576 100000 70000 512 0.0
file delete -force $build
puts SOC_FPGA_ACCEPTANCE_TEST_PASS
