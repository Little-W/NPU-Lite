# Shared target/configuration and device-fit checks for the SoC FPGA flow.
# Frequency is applied before synthesis; no clock is relaxed after synthesis.
source [file join [file dirname [info script]] fpga_target.tcl]
proc soc_fpga_scope {} {
  set scope soc_core
  if {[info exists ::env(SOC_FPGA_SCOPE)]} { set scope $::env(SOC_FPGA_SCOPE) }
  if {$scope ni {soc_core raw_boundary}} {
    error "SOC_FPGA_SCOPE must be soc_core or raw_boundary"
  }
  return $scope
}

proc soc_fpga_synthesis_mode {} {
  # AXI is an on-chip interface to the board DDR controller, not 421 pads.
  # OOC retains every logical SoC port without inserting physical I/O buffers.
  if {[soc_fpga_scope] eq "soc_core"} { return {-mode out_of_context} }
  return {}
}

proc soc_fpga_period_ns {} {
  set frequency 200
  if {[info exists ::env(TARGET_CLK_MHZ)]} { set frequency $::env(TARGET_CLK_MHZ) }
  if {![string is double -strict $frequency] || !($frequency > 0 && $frequency <= 1000)} {
    error "TARGET_CLK_MHZ must be finite and in (0, 1000], got $frequency"
  }
  # Preserve the historical 8.333 ns constraint for existing 120 MHz results.
  if {$frequency == 120} { return 8.333 }
  return [expr {1000.0 / $frequency}]
}

proc soc_fpga_read_clock_constraint {build_dir period_ns} {
  set path [file join $build_dir target_clock.xdc]
  set fd [open $path w]
  puts $fd [format {create_clock -name core_clk -period %.9f [get_ports clk_i]} $period_ns]
  puts $fd {set_clock_uncertainty 0.200 [get_clocks core_clk]}
  # 内部 SoC shell 的同步接口也必须纳入时序，不能只检查寄存器之间路径。
  # 1 ns 最大接口延迟、0 ns 最小延迟；板级 MIG/引脚约束仍由实际板卡 shell 提供。
  puts $fd {set_input_delay -clock core_clk -max 1.000 [get_ports -filter {DIRECTION == IN && NAME != clk_i}]}
  puts $fd {set_input_delay -clock core_clk -min 0.000 [get_ports -filter {DIRECTION == IN && NAME != clk_i}]}
  puts $fd {set_output_delay -clock core_clk -max 1.000 [get_ports -filter {DIRECTION == OUT}]}
  puts $fd {set_output_delay -clock core_clk -min 0.000 [get_ports -filter {DIRECTION == OUT}]}
  if {[soc_fpga_scope] eq "soc_core"} {
    # 约束文件在综合建立端口后求值；此时尚无 design，不能直接查询 get_ports/get_sites。
    # 固定 OOC 时钟源保留路由时钟延迟/偏斜建模，不能用删除约束绕过时序检查。
    set part [get_property PART [current_project]]
    puts $fd [format {set_property HD.CLK_SRC %s [get_ports clk_i]} [npu_fpga_clock_source $part]]
  }
  close $fd
  read_xdc $path
}

proc soc_fpga_npu_generics {generics} {
  set profile top
  if {[info exists ::env(SOC_NPU_PROFILE)]} { set profile $::env(SOC_NPU_PROFILE) }
  if {$profile ni {generic top}} { error "SOC_NPU_PROFILE must be generic or top" }
  if {$profile eq "top"} { return $generics }
  # Override only NPU parameters. The RTL top defaults disable several paths
  # independently of COMPLEX_QWEN_PROFILE; merely enabling the legacy controller
  # would still synthesize a workload-specific subset of the instruction set.
  set overrides [dict create \
    NPU_MATRIX_SCALAR_ENABLE 1 NPU_MATRIX_W4A8_ONLY 0 NPU_VECTOR_ENABLE 1 \
    NPU_COMPLEX_GENERIC_SUM_STREAMS 1 NPU_COMPLEX_GENERIC_SOFTMAX_STAT 1 \
    NPU_COMPLEX_FP16_MIXED_PIPELINE 1 NPU_COMPLEX_MIXED_FMA_STREAM 1 \
    NPU_COMPLEX_LEGACY_SLOW_CONTROLLER 1 NPU_COMPLEX_QWEN_NORM_ONLY_CONTROLLER 0 \
    NPU_DESC_CONTEXT_W 2048]
  set result {}
  foreach generic $generics {
    set name [lindex [split $generic =] 0]
    if {![dict exists $overrides $name]} { lappend result $generic }
  }
  dict for {name value} $overrides { lappend result "$name=$value" }
  return $result
}

proc soc_fpga_write_configuration {build_dir period part jobs directive generics} {
  set fd [open [file join $build_dir configuration.txt] w]
  puts $fd "part=$part\nperiod_ns=$period\njobs=$jobs\nsynth_directive=$directive"
  puts $fd "implementation_scope=[soc_fpga_scope]\nboard_deployment_accepted=0"
  foreach generic $generics { puts $fd $generic }
  close $fd
  puts "INFO: actual synthesis generics=$generics"
}

proc soc_fpga_resource_check {build_dir stage} {
  set lut [get_hierarchy_lut_count [file join $build_dir utilization_${stage}.rpt] npu_rv64_soc_top]
  set ff [llength [get_cells -quiet -hierarchical -filter {REF_NAME =~ FD*}]]
  set dsp [llength [get_cells -quiet -hierarchical -filter {REF_NAME =~ DSP48*}]]
  set bram36 [llength [get_cells -quiet -hierarchical -filter {REF_NAME =~ RAMB36*}]]
  set bram18 [llength [get_cells -quiet -hierarchical -filter {REF_NAME =~ RAMB18*}]]
  set bram18_equivalent [expr {2 * $bram36 + $bram18}]
  set fd [open [file join $build_dir resources_${stage}.txt] w]
  set part [get_property PART [current_project]]
  set limits [npu_fpga_resource_limits $part]
  set failures {}
  foreach {name count} [list LUT $lut FF $ff DSP $dsp BRAM18_EQUIVALENT $bram18_equivalent] {
    set limit [dict get $limits $name]
    puts $fd "$name=$count limit=$limit"
    puts "INFO: $stage resource $name=$count / $limit"
    if {$count > $limit} { lappend failures "$name=$count > $limit" }
  }
  puts $fd "RAMB36=$bram36 RAMB18=$bram18"
  close $fd
  if {[llength $failures]} { error "$stage $part resource overflow: [join $failures {; }]" }
}

proc soc_fpga_route_timing_check {build_dir} {
  set path [get_timing_paths -quiet -hold -max_paths 1]
  if {![llength $path]} { error "no constrained hold path found after routing" }
  set slack [get_property SLACK [lindex $path 0]]
  set fd [open [file join $build_dir summary.txt] a]
  puts $fd "post_route_hold_wns_ns=$slack"
  close $fd
  # Board I/O/MIG constraints are supplied by a board wrapper, not this shell.
  # Save all DRCs without claiming that unconstrained shell ports are signoff.
  report_drc -file [file join $build_dir drc_post_route.rpt]
  if {$slack < 0} { error "post-route hold timing failed: WHS=$slack ns" }
}

proc soc_fpga_check_stage {build_dir stage l1_bytes full_budget compute_budget lutram_budget wns} {
  set report [file join $build_dir utilization_${stage}.rpt]
  set failures {}
  # Evaluate every gate after saving reports, so a LUTRAM failure cannot hide
  # the timing/resource evidence needed to diagnose the same frozen design.
  foreach check [list \
    [list soc_fpga_resource_check $build_dir $stage] \
    [list assert_l1_bram_mapping $l1_bytes] \
    [list assert_distributed_ram_budget $report $stage] \
    [list assert_matrix_complex_lut_budget $report $compute_budget] \
    [list assert_matrix_complex_lutram_budget $report $lutram_budget]] {
    if {[catch {uplevel #0 $check} message]} { lappend failures $message }
  }
  set lut_count [get_hierarchy_lut_count $report npu_rv64_soc_top]
  if {$lut_count > $full_budget} { lappend failures "full SoC LUT target exceeded: $lut_count > $full_budget" }
  if {$wns < 0} { lappend failures "$stage setup timing failed: WNS=$wns ns" }
  if {$stage eq "post_route" && [catch {soc_fpga_route_timing_check $build_dir} message]} {
    lappend failures $message
  }
  set fd [open [file join $build_dir acceptance_${stage}.txt] w]
  puts $fd "failure_count=[llength $failures]"
  foreach failure $failures { puts $fd $failure }
  close $fd
  if {[llength $failures]} { error "$stage acceptance failed:\n[join $failures \n]" }
}
