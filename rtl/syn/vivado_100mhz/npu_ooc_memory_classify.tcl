# RAM 推断器可把输出多路器的地址寄存器命名为 memory_q_reg_mux_sel_*。
# 它们保存选择地址，不是退化为 FF 的数据阵列；必须同时验证名称和 D 端来源。
# 其他任何 memory_q 命名 FF 仍作为存储阵列 FF 计数，不放宽映射检查。
proc npu_ooc_classify_l1_memory_ff {cells} {
  set storage [list]
  set selectors [list]
  set proof [list]
  foreach cell $cells {
    set name [get_property NAME $cell]
    set selector [regexp {/memory_q_reg_mux_sel_[ab]_(pos|neg)_[0-9]+$} $name]
    set sources [list]
    if {$selector} {
      set dpin [get_pins -quiet -of_objects $cell -filter {REF_PIN_NAME == D}]
      if {[llength $dpin] != 1} {set selector 0}
      if {$selector} {
        set sources [get_property NAME [all_fanin -flat -startpoints_only -to $dpin]]
        if {![llength $sources]} {set selector 0}
        foreach source $sources {
          if {![string match {*u_l1buf/*bank_command_q_reg*read_row*} $source]} {
            set selector 0
          }
        }
      }
    }
    if {$selector} {
      lappend selectors $cell
      lappend proof "$name D_sources=$sources"
    } else {
      lappend storage $cell
      if {[llength $sources]} {puts "INFO: unclassified memory FF $name D_sources=$sources"}
    }
  }
  return [dict create storage $storage selectors $selectors proof $proof]
}
