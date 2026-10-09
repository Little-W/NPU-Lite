# Common NPU OOC settings. Keep the synthesis clock and reported clock equal.
proc npu_ooc_config {} {
  set frequency_mhz 100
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
  return [dict create frequency_mhz $frequency_mhz \
    period_ns [format %.6f [expr {1000.0 / $frequency_mhz}]] \
    uncertainty_ns $uncertainty_ns directive $directive]
}
