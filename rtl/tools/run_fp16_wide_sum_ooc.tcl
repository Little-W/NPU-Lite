# 精确 FP16 宽归约数据通路，125 MHz OOC 布局布线核验。
if {[llength $argv] < 2 || [llength $argv] > 3} {error "usage: ROOT OUTPUT_DIRECTORY ?datapath|stream?"}
set root [file normalize [lindex $argv 0]]
set out [file normalize [lindex $argv 1]]
file mkdir $out
set_param general.maxThreads 2
set profile [expr {[llength $argv]==3 ? [lindex $argv 2] : "datapath"}]
if {$profile ni {datapath stream}} {error "invalid profile $profile"}
source [file join $root soc/vivado/fpga_target.tcl]
set part_name [npu_fpga_part]
npu_fpga_require_part $part_name
set configuration [open $out/configuration.txt w]
puts $configuration "part=$part_name clock_ns=8.000 uncertainty_ns=0.200 profile=$profile"
close $configuration
create_project -in_memory -part $part_name
read_verilog -sv [list $root/rtl/engines/npu_engine_pkg.sv \
  $root/rtl/common/npu_sync_sdp_ram.sv $root/rtl/common/npu_sync_fifo.sv \
  $root/rtl/common/npu_unsigned_round_shift.sv \
  $root/rtl/engines/complex/arithmetic/npu_fp16_wide_sum_datapath.sv \
  $root/rtl/engines/complex/streams/npu_complex_fp16_wide_sum_stream.sv]
set top [expr {$profile=="stream" ? "npu_complex_fp16_wide_sum_stream" : "npu_fp16_wide_sum_datapath"}]
synth_design -mode out_of_context -top $top -flatten_hierarchy rebuilt
create_clock -period 8.000 -name core_clk [get_ports clk_i]
set_clock_uncertainty 0.200 [get_clocks core_clk]
set_input_delay 1.000 -clock core_clk [get_ports -filter {DIRECTION == IN && NAME != clk_i && NAME != reset_n}]
set_output_delay 1.000 -clock core_clk [all_outputs]
set_false_path -from [get_ports reset_n]
opt_design
place_design
phys_opt_design
route_design
report_utilization -file $out/utilization.rpt
report_timing_summary -delay_type min_max -file $out/timing.rpt
report_timing -max_paths 10 -file $out/paths.rpt
write_checkpoint -force $out/design.dcp
exit
