# 在tclsh中验证BRAM选择器分类：名称相同但D端来源错误时，仍按数据FF拒绝。
source [file join [file dirname [info script]] ../../rtl/syn/vivado_100mhz/npu_ooc_memory_classify.tcl]
proc get_property {property objects} {
  if {$property ne "NAME"} { error "unexpected property $property" }
  return $objects
}
proc get_pins {args} {
  set cell [lindex $args [expr {[lsearch -exact $args -of_objects]+1}]]
  if {[string match {*missing*} $cell]} { return {} }
  return $cell/D
}
proc all_fanin {args} {
  set pin [lindex $args end]
  if {[string match {*wrong/*} $pin]} { return top/u_l1buf/payload_q_reg/Q }
  if {[string match {*empty/*} $pin]} { return {} }
  if {[string match {*mixed/*} $pin]} {
    return {top/u_l1buf/bank_command_q_reg[0][read_row][3]/Q top/unrelated_q/Q}
  }
  return {top/u_l1buf/bank_command_q_reg[0][read_row][3]/Q}
}
set prefix top/u_l1buf
set cells [list \
  $prefix/g_bank/memory_q_reg_mux_sel_a_pos_0 \
  $prefix/g_bank/memory_q_reg_mux_sel_b_neg_12 \
  $prefix/wrong/memory_q_reg_mux_sel_a_pos_1 \
  $prefix/empty/memory_q_reg_mux_sel_b_pos_2 \
  $prefix/mixed/memory_q_reg_mux_sel_a_neg_3 \
  $prefix/missing/memory_q_reg_mux_sel_a_pos_4 \
  $prefix/g_bank/memory_q_reg_0]
set result [npu_ooc_classify_l1_memory_ff $cells]
if {[dict get $result selectors] ne [lrange $cells 0 1]} {
  error "valid BRAM selector classification failed: $result"
}
if {[dict get $result storage] ne [lrange $cells 2 end]} {
  error "a data FF or unproved selector escaped the storage gate: $result"
}
if {[llength [dict get $result proof]] != 2} { error "missing source proof" }
puts SOC_L1_MEMORY_CLASSIFICATION_TEST_PASS
