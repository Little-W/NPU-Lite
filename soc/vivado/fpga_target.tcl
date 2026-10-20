# 综合器件的公共入口；板卡引脚和 DDR PHY 配置由各板级工程单独提供。
set ::npu_fpga_default_part_file [file join [file dirname [info script]] fpga_target.part]

proc npu_fpga_part {{explicit_part ""}} {
  if {$explicit_part ne ""} { return $explicit_part }
  if {[info exists ::env(PART)] && $::env(PART) ne ""} { return $::env(PART) }
  set fd [open $::npu_fpga_default_part_file r]
  set part [string trim [read $fd]]
  close $fd
  if {$part eq "" || [llength $part] != 1} { error "invalid FPGA default part" }
  return $part
}

proc npu_fpga_require_part {part} {
  set matches [get_parts -quiet $part]
  if {[llength $matches] != 1} {
    error "FPGA part '$part' is unavailable in this Vivado installation; install its device support before synthesis"
  }
  return [lindex $matches 0]
}

proc npu_fpga_clock_source {part} {
  # UltraScale+ 不包含 7 Series 的 BUFGCTRL 站点，不能照搬旧 XDC。
  if {[string match xc7* $part]} { return BUFGCTRL_X0Y0 }
  if {[string match xcvu13p-* $part]} { return BUFGCE_X0Y0 }
  error "no OOC clock source configured for '$part'"
}

proc npu_fpga_resource_limits {part} {
  set object [npu_fpga_require_part $part]
  set result [dict create]
  foreach {resource property} {LUT LUT_ELEMENTS FF FLIPFLOPS DSP DSP BRAM36 BLOCK_RAMS} {
    set limit [get_property $property $object]
    if {![string is integer -strict $limit] || $limit < 0} {
      error "invalid device capacity $property='$limit' for '$part'"
    }
    dict set result $resource $limit
  }
  dict set result BRAM18_EQUIVALENT [expr {2 * [dict get $result BRAM36]}]
  return $result
}

# VU13P 扩容不再沿用 Artix-7 的 100k/70k 设计预算；仍保留物理容量硬检查。
# 全 SoC 留出 20% LUT 给板级 DDR/时钟等逻辑，计算引擎再留 10% 给其余 SoC。
proc npu_fpga_lut_budgets {part} {
  if {[string match xcvu13p-* $part]} {
    set capacity [dict get [npu_fpga_resource_limits $part] LUT]
    return [dict create SOC [expr {$capacity*8/10}] COMPUTE [expr {$capacity*7/10}]]
  }
  return [dict create SOC 100000 COMPUTE 70000]
}
