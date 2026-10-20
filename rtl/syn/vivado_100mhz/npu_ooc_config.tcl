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
