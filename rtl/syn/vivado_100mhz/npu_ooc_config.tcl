# VU13P 的 NPU OOC 与 SoC 均以 200 MHz 为目标；综合前应用 5 ns 约束。
# 综合前约束与报告时钟必须相同，不能在综合后放宽时钟冒充通过。
source [file join [file dirname [info script]] ../../../soc/vivado/fpga_target.tcl]
proc npu_ooc_config {} {
  set frequency_mhz 200
  set uncertainty_ns 0.200
  set directive Default
  if {[info exists ::env(TARGET_CLK_MHZ)]} {
    set frequency_mhz $::env(TARGET_CLK_MHZ)
  }
  if {[info exists ::env(CLOCK_UNCERTAINTY_NS)]} {
    set uncertainty_ns $::env(CLOCK_UNCERTAINTY_NS)
  }
  if {[info exists ::env(SYNTH_DIRECTIVE)]} {
    set directive $::env(SYNTH_DIRECTIVE)
  }
  if {![string is double -strict $frequency_mhz] || !($frequency_mhz > 0 && $frequency_mhz <= 1000)} {
    error "TARGET_CLK_MHZ must be finite and in (0, 1000]"
  }
  if {![string is double -strict $uncertainty_ns] || !($uncertainty_ns >= 0 && $uncertainty_ns < 1000.0 / $frequency_mhz)} {
    error "CLOCK_UNCERTAINTY_NS must be finite, nonnegative and less than the clock period"
  }
  if {$directive ni {
    Default AreaOptimized_high AreaOptimized_medium PerformanceOptimized
    PerformanceOptimized_high Flow_AreaOptimized_high Flow_RuntimeOptimized
  }} {
    error "unsupported SYNTH_DIRECTIVE '$directive'"
  }
  return [dict create part [npu_fpga_part] frequency_mhz $frequency_mhz \
    period_ns [format %.6f [expr {1000.0 / $frequency_mhz}]] \
    uncertainty_ns $uncertainty_ns directive $directive]
}

# 布线后的 setup/hold 必须全部通过；缺失路径或报告不能视为零违例。
proc npu_ooc_assert_timing {metrics} {
  foreach kind {setup hold} {
    set check [dict get $metrics $kind]
    foreach field {worst_slack total_negative_slack} {
      set value [dict get $check $field]
      if {![string is double -strict $value] || !($value >= 0 && $value <= 1000000)} {
        error "OOC $kind timing failed: $field=$value"
      }
    }
    set count [dict get $check failing_endpoints]
    if {![string is integer -strict $count] || $count != 0} {
      error "OOC $kind timing failed: failing_endpoints=$count"
    }
  }
}

proc npu_ooc_slr {} {
  if {![info exists ::env(NPU_OOC_SLR)] || $::env(NPU_OOC_SLR) eq ""} { return "" }
  set slr $::env(NPU_OOC_SLR)
  if {![regexp {^SLR[0-3]$} $slr]} {
    error "NPU_OOC_SLR must be empty or SLR0..SLR3"
  }
  return $slr
}

# 可选的 OOC 端口物理上下文。保持时钟和 IO 延迟预算不变，仅使模块端口
# 在选定 SLR 的可布线站点内取得物理位置，避免虚拟输入零布线无法修 hold。
proc npu_ooc_apply_port_context {excluded_ports} {
  if {![info exists ::env(NPU_OOC_PARTPIN_SLR)] || $::env(NPU_OOC_PARTPIN_SLR) eq ""} {
    return ""
  }
  set slr $::env(NPU_OOC_PARTPIN_SLR)
  if {![regexp {^SLR[0-3]$} $slr]} {
    error "NPU_OOC_PARTPIN_SLR must be empty or SLR0..SLR3"
  }
  if {[llength [get_slrs -quiet $slr]] != 1} {error "missing port context SLR $slr"}
  set sites [get_sites -quiet -of_objects [get_slrs $slr] -filter {SITE_TYPE =~ SLICE*}]
  set xmin 100000
  set xmax 0
  set ymin 100000
  set ymax 0
  set found 0
  foreach site $sites {
    if {[regexp {SLICE_X([0-9]+)Y([0-9]+)} $site _ x y]} {
      set xmin [expr {min($xmin,$x)}]
      set xmax [expr {max($xmax,$x)}]
      set ymin [expr {min($ymin,$y)}]
      set ymax [expr {max($ymax,$y)}]
      set found 1
    }
  }
  if {!$found} {error "no SLICE sites in port context $slr"}
  set range "SLICE_X${xmin}Y${ymin}:SLICE_X${xmax}Y${ymax}"
  set ports [list]
  foreach port [get_ports] {
    if {[get_property NAME $port] ni $excluded_ports} {lappend ports $port}
  }
  if {![llength $ports]} {error "empty OOC port context"}
  set_property HD.PARTPIN_RANGE $range $ports
  puts "INFO: OOC port context=$slr range=$range ports=[llength $ports]"
  return $range
}

# 宽度为原生 DDR/MIF 拍宽，必须在综合前决定，不能仅修改报告标签。
proc npu_ooc_axi_data_width {} {
  set width 256
  if {[info exists ::env(NPU_OOC_AXI_DATA_W)]} {set width $::env(NPU_OOC_AXI_DATA_W)}
  if {$width ni {64 128 256}} {error "NPU_OOC_AXI_DATA_W must be 64, 128 or 256"}
  return $width
}

# Vivado在全布线时可能省略explicit gaps一行。只有routable/fully routed总数
# 齐全且相等、routing errors为0时才可证明零缺口；缺失/部分报告仍返回未知。
proc npu_ooc_parse_route_status {report} {
  set result [dict create errors -1 explicit_gaps -1 routable -1 fully_routed -1]
  foreach {key pattern} {
    errors {# of nets with routing errors[. ]*:[[:space:]]*([0-9]+)}
    explicit_gaps {# of nets with explicit gaps[. ]*:[[:space:]]*([0-9]+)}
    routable {# of routable nets[. ]*:[[:space:]]*([0-9]+)}
    fully_routed {# of fully routed nets[. ]*:[[:space:]]*([0-9]+)}
  } {
    if {[regexp -nocase $pattern $report _ value]} {dict set result $key $value}
  }
  if {[dict get $result explicit_gaps]==-1 && [dict get $result errors]==0 &&
      [dict get $result routable]>=0 &&
      [dict get $result routable]==[dict get $result fully_routed]} {
    dict set result explicit_gaps 0
  }
  return $result
}
