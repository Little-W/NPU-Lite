source [file join [file dirname [info script]] ../../../soc/vivado/fpga_target.tcl]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
set script_dir [file dirname [file normalize [info script]]]
set root [file normalize [file join $script_dir ../../..]]
if {[llength $argv] != 1} { error "usage: probe_scheduler.tcl BUILD_DIR" }
set out [file normalize [lindex $argv 0]]
file mkdir $out
set_param general.maxThreads 1
set sources [list \
    $root/rtl/npu_rtl_pkg.sv \
    $root/rtl/control/frontend/npu_inline_desc_decode_pkg.sv \
    $root/rtl/control/frontend/npu_inline_complex_desc_decode.sv \
    $root/rtl/control/frontend/npu_inline_desc_decode.sv \
    $root/rtl/control/scheduler/npu_task_scheduler_pkg.sv \
  $root/rtl/control/scheduler/npu_task_scheduler_partition_pkg.sv \
    $root/rtl/control/scheduler/lifecycle/npu_task_engine_completion.sv \
    $root/rtl/control/scheduler/storage/npu_event_table_sync.sv \
    $root/rtl/control/scheduler/storage/npu_task_cmd_sync_mem.sv \
  $root/rtl/control/scheduler/storage/npu_task_desc_sync_mem.sv \
    $root/rtl/control/scheduler/storage/npu_scheduler_status_ram.sv \
    $root/rtl/control/scheduler/storage/npu_scheduler_result_ram.sv \
    $root/rtl/control/scheduler/storage/npu_scheduler_result_store.sv \
    $root/rtl/control/scheduler/lifecycle/npu_task_result_readback.sv \
    $root/rtl/control/scheduler/dispatch/npu_task_scheduler_oldest_scan.sv \
    $root/rtl/control/scheduler/dispatch/npu_task_scheduler_dispatch_scan.sv \
    $root/rtl/control/scheduler/lifecycle/npu_task_fence_scan.sv \
    $root/rtl/control/scheduler/admission/npu_task_event_admission_check.sv \
    $root/rtl/control/scheduler/admission/npu_task_event_write_arbiter.sv \
      $root/rtl/control/scheduler/lifecycle/npu_task_scheduler_control_transaction.sv \
  $root/rtl/control/scheduler/admission/npu_task_scheduler_event_admission.sv \
  $root/rtl/control/scheduler/dispatch/npu_task_scheduler_dispatch_frontend.sv \
  $root/rtl/control/scheduler/lifecycle/npu_task_scheduler_lifecycle.sv \
  $root/rtl/control/scheduler/npu_task_scheduler.sv]
set snapshots {}
set manifest [open $out/source_sha256.txt w]
foreach source $sources {
    set snapshot $out/[file tail $source]
    file copy -force $source $snapshot
    puts $manifest [exec sha256sum $snapshot]
    lappend snapshots $snapshot
}
close $manifest
create_project -in_memory -part $part_name
read_verilog -sv $snapshots
synth_design -top npu_task_scheduler -part $part_name \
    -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name core_clk -period 10 [get_ports clk_i]
set_property HD.CLK_SRC [npu_fpga_clock_source $part_name] [get_ports clk_i]
set_clock_uncertainty 0.2 [get_clocks core_clk]
set data_inputs [get_ports -quiet -filter {
  DIRECTION == IN && NAME != clk_i && NAME != reset_n
}]
if {[llength $data_inputs] > 0} {
  set_input_delay 1.0 -clock core_clk $data_inputs
}
set data_outputs [get_ports -quiet -filter {DIRECTION == OUT}]
if {[llength $data_outputs] > 0} {
  set_output_delay 1.0 -clock core_clk $data_outputs
}
opt_design
report_utilization -hierarchical -file $out/scheduler_util.rpt
report_utilization -file $out/scheduler_util_flat.rpt
report_timing_summary -file $out/scheduler_timing.rpt
report_drc -file $out/scheduler_drc.rpt
set primitive_file [open $out/ram_primitive_counts.txt w]
set primitive_counts [dict create]
foreach cell [get_cells -quiet -hierarchical] {
  set ref_name [get_property REF_NAME $cell]
  if {[string match "RAM*" $ref_name]} {
    dict incr primitive_counts $ref_name
  }
}
foreach ref_name [lsort [dict keys $primitive_counts]] {
  puts $primitive_file "$ref_name [dict get $primitive_counts $ref_name]"
}
close $primitive_file
write_checkpoint -force $out/scheduler.dcp
close_project
exit
