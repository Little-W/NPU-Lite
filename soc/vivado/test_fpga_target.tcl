# 公共器件选择与资源查询合同；不启动综合。
source [file join [file dirname [info script]] fpga_target.tcl]
proc require {expression label} {
  if {![uplevel 1 [list expr $expression]]} { error $label }
}
unset -nocomplain ::env(PART)
require {[npu_fpga_part] eq "xcvu13p-fhgb2104-2-i"} "wrong default device"
require {[npu_fpga_clock_source [npu_fpga_part]] eq "BUFGCE_X0Y0"} "wrong UltraScale+ clock site"
set ::env(PART) xc7a200tfbg484-3
require {[npu_fpga_part] eq "xc7a200tfbg484-3"} "explicit historical device ignored"
require {[npu_fpga_clock_source [npu_fpga_part]] eq "BUFGCTRL_X0Y0"} "wrong 7 Series clock site"
require {[npu_fpga_part xcvu13p-fhgb2104-2-i] eq "xcvu13p-fhgb2104-2-i"} "explicit argument ignored"
require {[catch {npu_fpga_clock_source unsupported}]} "unknown clock architecture accepted"

# 故意使用人工容量，验证检查器读取器件属性而非继续套用 A200 容量。
set ::part_available 1
set ::mock_properties [dict create LUT_ELEMENTS 101 FLIPFLOPS 202 DSP 303 BLOCK_RAMS 404]
proc get_parts {args} {
  if {!$::part_available} { return {} }
  return [lindex $args end]
}
proc get_property {property object} { return [dict get $::mock_properties $property] }
set limits [npu_fpga_resource_limits xcvu13p-fhgb2104-2-i]
require {[dict get $limits LUT] == 101} "device LUT capacity ignored"
require {[dict get $limits FF] == 202} "device FF capacity ignored"
require {[dict get $limits DSP] == 303} "device DSP capacity ignored"
require {[dict get $limits BRAM18_EQUIVALENT] == 808} "BRAM18 equivalent capacity wrong"
set budgets [npu_fpga_lut_budgets xcvu13p-fhgb2104-2-i]
require {[dict get $budgets SOC] == 80} "VU13P SoC budget must follow queried capacity"
require {[dict get $budgets COMPUTE] == 70} "VU13P compute budget must follow queried capacity"
set budgets [npu_fpga_lut_budgets xc7a200tfbg484-3]
require {[dict get $budgets SOC] == 100000} "historical SoC budget changed"
require {[dict get $budgets COMPUTE] == 70000} "historical compute budget changed"
dict set ::mock_properties LUT_ELEMENTS invalid
require {[catch {npu_fpga_resource_limits xcvu13p-fhgb2104-2-i}]} "invalid property accepted"
set ::part_available 0
require {[catch {npu_fpga_require_part xcvu13p-fhgb2104-2-i} message]} "missing device silently accepted"
require {[string match {*install its device support*} $message]} "missing device diagnostic lost"
puts FPGA_TARGET_TEST_PASS
