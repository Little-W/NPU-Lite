if {$argc < 4 || $argc > 16} {
  puts stderr "usage: run_xc7a200t_soc_120mhz.tcl BUILD_DIR PART JOBS SYNTH_DIRECTIVE ?MATRIX_SCALAR_ENABLE? ?COMPLEX_QWEN_PROFILE(0=generic,1=qwen_norm,2=qwen_stream)? ?ICACHE_ENTRIES? ?DCACHE_ENTRIES? ?NPU_L1_BYTES? ?NPU_DESC_CACHE_ENTRIES? ?NPU_MATRIX_MQR1_REQUANT_ENABLE? ?NPU_DESC_CONTEXT_W? ?ENABLE_ICACHE? ?ENABLE_DCACHE? ?AXI_PINGPONG_MASTER_STAGES? ?AXI_PINGPONG_SLAVE_STAGES?"
  exit 2
}

set build_dir [file normalize [lindex $argv 0]]
set part_name [lindex $argv 1]
set jobs [lindex $argv 2]
set synth_directive [lindex $argv 3]
set matrix_scalar_enable 0
if {$argc >= 5} { set matrix_scalar_enable [lindex $argv 4] }
set complex_qwen_profile 1
if {$argc >= 6} { set complex_qwen_profile [lindex $argv 5] }
set icache_entries 2048
set dcache_entries 4096
set npu_l1_bytes 2097152
set npu_desc_cache_entries 512
set matrix_mqr1_requant_enable 1
set npu_desc_context_w 1728
set enable_icache 0
set enable_dcache 0
set axi_pingpong_master_stages 0
set axi_pingpong_slave_stages 0
if {$argc >= 7} { set icache_entries [lindex $argv 6] }
if {$argc >= 8} { set dcache_entries [lindex $argv 7] }
if {$argc >= 9} { set npu_l1_bytes [lindex $argv 8] }
if {$argc >= 10} { set npu_desc_cache_entries [lindex $argv 9] }
if {$argc >= 11} { set matrix_mqr1_requant_enable [lindex $argv 10] }
if {$argc >= 12} { set npu_desc_context_w [lindex $argv 11] }
if {$argc >= 13} { set enable_icache [lindex $argv 12] }
if {$argc >= 14} { set enable_dcache [lindex $argv 13] }
if {$argc >= 15} { set axi_pingpong_master_stages [lindex $argv 14] }
if {$argc >= 16} { set axi_pingpong_slave_stages [lindex $argv 15] }
source [file join [file dirname [info script]] soc_fpga_acceptance.tcl]
set period_ns [soc_fpga_period_ns]
set implementation_scope [soc_fpga_scope]
source [file join [file dirname [info script]] fpga_target.tcl]
npu_fpga_require_part $part_name
set lut_budgets [npu_fpga_lut_budgets $part_name]
set full_soc_lut_budget [dict get $lut_budgets SOC]
set matrix_complex_lut_budget [dict get $lut_budgets COMPUTE]
set matrix_complex_lutram_budget 512
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
if {$matrix_scalar_enable ni {0 1}} {
  error "MATRIX_SCALAR_ENABLE must be 0 or 1"
}
if {$matrix_mqr1_requant_enable ni {0 1}} {
  error "NPU_MATRIX_MQR1_REQUANT_ENABLE must be 0 or 1"
}
foreach {name value} [list ENABLE_ICACHE $enable_icache ENABLE_DCACHE $enable_dcache] {
  if {$value ni {0 1}} { error "$name must be 0 or 1, got $value" }
}
foreach {name value} [list AXI_PINGPONG_MASTER_STAGES $axi_pingpong_master_stages AXI_PINGPONG_SLAVE_STAGES $axi_pingpong_slave_stages] {
  if {![string is integer -strict $value] || $value < 0 || $value > 2} {
    error "$name must be 0, 1, or 2, got $value"
  }
}
if {$complex_qwen_profile ni {0 1 2}} {
  error "COMPLEX_QWEN_PROFILE must be 0 (generic), 1 (Qwen NORM controller), or 2 (stream-only)"
}
foreach {name value} [list ICACHE_ENTRIES $icache_entries DCACHE_ENTRIES $dcache_entries] {
  if {![string is integer -strict $value] || $value < 64 || ($value & ($value - 1)) != 0} {
    error "$name must be a power of two >= 64, got $value"
  }
}
if {![string is integer -strict $npu_l1_bytes] || $npu_l1_bytes < 65536 || ($npu_l1_bytes & ($npu_l1_bytes - 1)) != 0} {
  error "NPU_L1_BYTES must be a power of two >= 65536, got $npu_l1_bytes"
}
if {![string is integer -strict $npu_desc_cache_entries] || $npu_desc_cache_entries < 64 || ($npu_desc_cache_entries & ($npu_desc_cache_entries - 1)) != 0} {
  error "NPU_DESC_CACHE_ENTRIES must be a power of two >= 64, got $npu_desc_cache_entries"
}
if {![string is integer -strict $npu_desc_context_w] || $npu_desc_context_w < 1728 || $npu_desc_context_w > 2048 || ($npu_desc_context_w % 64) != 0} {
  error "NPU_DESC_CONTEXT_W must be a 64-bit multiple from 1728 through 2048, got $npu_desc_context_w"
}
set valid_synth_directives {
  Default AreaOptimized_high AreaOptimized_medium PerformanceOptimized
  PerformanceOptimized_high Flow_AreaOptimized_high Flow_RuntimeOptimized
}
if {$synth_directive ni $valid_synth_directives} {
  error "unsupported SYNTH_DIRECTIVE '$synth_directive'"
}

set repo_root [file normalize [file join [file dirname [info script]] ../..]]
source [file join $repo_root rtl/syn/vivado_100mhz/npu_ooc_memory_classify.tcl]
file mkdir $build_dir
set_param general.maxThreads $jobs
set_msg_config -id {Timing 38-242} -new_severity ERROR

proc collect_filelist {filelist incdirs_var sources_var visited_var} {
  global repo_root
  upvar 1 $incdirs_var incdirs $sources_var sources $visited_var visited
  set filelist [file normalize $filelist]
  if {[dict exists $visited $filelist]} { return }
  dict set visited $filelist 1
  set base [file dirname $filelist]
  set fd [open $filelist r]
  while {[gets $fd raw] >= 0} {
    set line [string trim $raw]
    if {$line eq "" || [string index $line 0] eq "#"} { continue }
    if {[string match "+incdir+*" $line]} {
      set dir [string range $line 8 end]
      if {[file pathtype $dir] ne "absolute"} { set dir [file join $repo_root $dir] }
      lappend incdirs [file normalize $dir]
    } elseif {[string match "-f *" $line]} {
      set child [string trim [string range $line 3 end] "\"' "]
      if {[file pathtype $child] ne "absolute"} { set child [file join $repo_root $child] }
      collect_filelist $child incdirs sources visited
    } else {
      set source [string trim $line "\"' "]
      if {[file pathtype $source] ne "absolute"} { set source [file join $repo_root $source] }
      lappend sources [file normalize $source]
    }
  }
  close $fd
}

proc get_memory_cells {scope_pattern ref_filter} {
  return [lsort [get_cells -quiet -hierarchical -filter \
    "NAME =~ $scope_pattern && ($ref_filter)"]]
}

proc write_memory_primitive_report {report_path} {
  set all_ramb36 [get_memory_cells "*" {REF_NAME =~ RAMB36*}]
  set all_ramb18 [get_memory_cells "*" {REF_NAME =~ RAMB18*}]
  set all_lutram [get_memory_cells "*" {
    REF_NAME =~ RAMD* || REF_NAME =~ RAMS* ||
    REF_NAME =~ RAM32* || REF_NAME =~ RAM64* ||
    REF_NAME =~ RAM128* || REF_NAME =~ RAM256*
  }]
  set l1_ramb36 [get_memory_cells "*u_l1buf/*" {REF_NAME =~ RAMB36*}]
  set l1_ramb18 [get_memory_cells "*u_l1buf/*" {REF_NAME =~ RAMB18*}]
  set l1_lutram [get_memory_cells "*u_l1buf/*" {
    REF_NAME =~ RAMD* || REF_NAME =~ RAMS* ||
    REF_NAME =~ RAM32* || REF_NAME =~ RAM64* ||
    REF_NAME =~ RAM128* || REF_NAME =~ RAM256*
  }]
  set l1_memory_ff [get_memory_cells "*u_l1buf/*memory_q*" {REF_NAME =~ FD*}]
  set memory_ff_classes [npu_ooc_classify_l1_memory_ff $l1_memory_ff]
  set l1_memory_ff [dict get $memory_ff_classes storage]
  set l1_bram_selector_ff [dict get $memory_ff_classes selectors]
  set fd [open $report_path w]
  foreach {name cells} [list \
    all_ramb36 $all_ramb36 all_ramb18 $all_ramb18 all_lutram $all_lutram \
    l1_ramb36 $l1_ramb36 l1_ramb18 $l1_ramb18 \
    l1_lutram $l1_lutram l1_memory_ff $l1_memory_ff \
    l1_bram_selector_ff $l1_bram_selector_ff] {
    puts $fd "${name}_primitive_count=[llength $cells]"
    puts $fd "\[$name\]"
    foreach cell $cells {
      puts $fd "$cell ref_name=[get_property REF_NAME $cell]"
    }
  }
  puts $fd "\[l1_bram_selector_proof\]"
  foreach proof [dict get $memory_ff_classes proof] { puts $fd $proof }
  close $fd
}

proc assert_l1_bram_mapping {l1_bytes} {
  set l1_ramb36 [get_memory_cells "*u_l1buf/*" {REF_NAME =~ RAMB36*}]
  set l1_ramb18 [get_memory_cells "*u_l1buf/*" {REF_NAME =~ RAMB18*}]
  set l1_lutram [get_memory_cells "*u_l1buf/*" {
    REF_NAME =~ RAMD* || REF_NAME =~ RAMS* ||
    REF_NAME =~ RAM32* || REF_NAME =~ RAM64* ||
    REF_NAME =~ RAM128* || REF_NAME =~ RAM256*
  }]
  set l1_memory_ff [get_memory_cells "*u_l1buf/*memory_q*" {REF_NAME =~ FD*}]
  # RAM读地址选择寄存器不是数据阵列；仅排除名称及D端来源均获证明的选择FF。
  set memory_ff_classes [npu_ooc_classify_l1_memory_ff $l1_memory_ff]
  set l1_memory_ff [dict get $memory_ff_classes storage]
  set n36 [llength $l1_ramb36]
  set n18 [llength $l1_ramb18]
  set nlut [llength $l1_lutram]
  set nff [llength $l1_memory_ff]
  set expected_bram18_equiv [expr {2 * $l1_bytes / 4096}]
  set actual_bram18_equiv [expr {2 * $n36 + $n18}]
  if {($actual_bram18_equiv != $expected_bram18_equiv) || ($nlut != 0) || ($nff != 0)} {
    error "${l1_bytes}-byte L1 mapping failed: expected $expected_bram18_equiv RAMB18-equivalent blocks and no LUTRAM/memory FF; got RAMB36=$n36 RAMB18=$n18 LUTRAM=$nlut memory_FF=$nff. Reduce BRAM demand or resize/remap the memory; large LUTRAM spill is prohibited."
  }
  puts "INFO: ${l1_bytes}-byte L1 mapping passed: $actual_bram18_equiv RAMB18-equivalent blocks, no LUTRAM/memory FF"
}

proc assert_distributed_ram_budget {report_path stage} {
  set fd [open $report_path r]
  set distributed_ram_count -1
  while {[gets $fd line] >= 0} {
    # Vivado 2024.2's hierarchical report no longer emits the old
    # "LUT as Distributed RAM" summary row.  It reports a LUTRAMs column;
    # read the top-level aggregate row and keep the same hard budget.
    if {[string first "|" $line] < 0} { continue }
    set fields [split $line "|"]
    if {[llength $fields] < 6} { continue }
    set instance [string trim [lindex $fields 1]]
    if {$instance ne "npu_rv64_soc_top"} { continue }
    set count [string trim [lindex $fields 5]]
    if {![regexp {^[0-9,]+$} $count]} { continue }
    if {$count ne ""} {
      regsub -all {,} $count {} count
      set distributed_ram_count $count
      break
    }
  }
  close $fd
  if {$distributed_ram_count < 0} {
    error "$stage utilization report has no 'LUT as Distributed RAM' row: $report_path"
  }
  if {$distributed_ram_count > 2000} {
    error "$stage distributed RAM budget exceeded: LUT as Distributed RAM=$distributed_ram_count > 2000 LUT. Large LUTRAM is prohibited; move the storage to BRAM or reduce the memory footprint. See $report_path and memory_primitives_${stage}.rpt"
  }
  puts "INFO: $stage distributed RAM budget passed: LUT as Distributed RAM=$distributed_ram_count (limit 2000)"
}

proc get_hierarchy_lut_count {report_path instance_name} {
  set fd [open $report_path r]
  set result -1
  set pattern [format {^\|\s*[^|]*%s\s*\|\s*[^|]*\|\s*([0-9,]+)} $instance_name]
  while {[gets $fd line] >= 0} {
    if {[regexp $pattern $line -> count]} {
      regsub -all {,} $count {} count
      set result $count
      break
    }
  }
  close $fd
  if {$result < 0} {
    error "hierarchical utilization report is missing the $instance_name instance row: $report_path"
  }
  return $result
}

proc get_hierarchy_lutram_count {report_path instance_name} {
  set fd [open $report_path r]
  set result -1
  while {[gets $fd line] >= 0} {
    if {[string first "|" $line] < 0} { continue }
    set fields [split $line "|"]
    if {[llength $fields] < 6} { continue }
    set instance [string trim [lindex $fields 1]]
    if {$instance ne $instance_name} { continue }
    set count [string trim [lindex $fields 5]]
    regsub -all {,} $count {} count
    if {![string is integer -strict $count]} { continue }
    set result $count
    break
  }
  close $fd
  if {$result < 0} {
    error "hierarchical utilization report is missing the $instance_name LUTRAM row: $report_path"
  }
  return $result
}

proc assert_matrix_complex_lut_budget {report_path budget} {
  set matrix_luts [get_hierarchy_lut_count $report_path u_matrix_vector_engine]
  set complex_luts [get_hierarchy_lut_count $report_path u_complex_engine]
  set combined_luts [expr {$matrix_luts + $complex_luts}]
  puts "INFO: Matrix/Vector LUT=$matrix_luts Complex LUT=$complex_luts combined=$combined_luts limit=$budget"
  if {$combined_luts > $budget} {
    error "Matrix/Vector + Complex LUT budget exceeded: $combined_luts > $budget; see $report_path"
  }
}

proc assert_matrix_complex_lutram_budget {report_path budget} {
  set matrix_lutram [get_hierarchy_lutram_count $report_path u_matrix_vector_engine]
  set complex_lutram [get_hierarchy_lutram_count $report_path u_complex_engine]
  set combined_lutram [expr {$matrix_lutram + $complex_lutram}]
  puts "INFO: Matrix/Vector LUTRAM=$matrix_lutram Complex LUTRAM=$complex_lutram combined=$combined_lutram limit=$budget"
  if {$combined_lutram > $budget} {
    error "Matrix/Vector + Complex LUTRAM budget exceeded: $combined_lutram > $budget; large LUTRAM is prohibited, move data storage to BRAM or reduce the memory footprint. See $report_path"
  }
}

set incdirs [list $repo_root]
set sources {}
set visited [dict create]
collect_filelist [file join $repo_root soc/rtl/filelists/integration_rtl.f] incdirs sources visited
set incdirs [lsort -unique $incdirs]
# SV package必须先于使用该类型的模块读取；只去重，不按文件名重排规范源表。
set ordered_sources {}
set seen_sources [dict create]
foreach source $sources {
  if {![dict exists $seen_sources $source]} {
    dict set seen_sources $source 1
    lappend ordered_sources $source
  }
}
set sources $ordered_sources
foreach f $sources {
  if {![file exists $f]} { error "filelist source does not exist: $f" }
}
# 冻结本次读取的 RTL/头文件和流程脚本身份，防止后台同步后误用旧报告。
set manifest_sources $sources
foreach dir $incdirs {
  foreach header [glob -nocomplain -directory $dir *.vh *.svh] {
    lappend manifest_sources $header
  }
}
lappend manifest_sources [info script] [file join [file dirname [info script]] soc_fpga_acceptance.tcl]
set source_manifest [open [file join $build_dir source_sha256.txt] w]
puts $source_manifest [exec sha256sum {*}[lsort -unique $manifest_sources]]
close $source_manifest
puts "INFO: target=$part_name frequency_mhz=[expr {1000.0/$period_ns}] jobs=$jobs synth_directive=$synth_directive"
puts "INFO: ENABLE_ICACHE=$enable_icache ICACHE_ENTRIES=$icache_entries ENABLE_DCACHE=$enable_dcache DCACHE_ENTRIES=$dcache_entries AXI_PINGPONG_MASTER_STAGES=$axi_pingpong_master_stages AXI_PINGPONG_SLAVE_STAGES=$axi_pingpong_slave_stages NPU_L1_BYTES=$npu_l1_bytes NPU_DESC_CACHE_ENTRIES=$npu_desc_cache_entries"
puts "INFO: NPU_DESC_CONTEXT_W=$npu_desc_context_w"
puts "INFO: NPU_MATRIX_MQR1_REQUANT_ENABLE=$matrix_mqr1_requant_enable"
puts "INFO: source_count=[llength $sources] include_dir_count=[llength $incdirs]"
create_project -in_memory -part $part_name
set_property include_dirs $incdirs [current_fileset]
read_verilog -sv $sources
soc_fpga_read_clock_constraint $build_dir $period_ns

set complex_legacy_slow 1
set complex_norm_only 0
set complex_rms_a8_cache_depth 2048
if {$complex_qwen_profile == 1} {
  set complex_legacy_slow 0
  set complex_norm_only 1
} elseif {$complex_qwen_profile == 2} {
  set complex_legacy_slow 0
  set complex_norm_only 0
  set complex_rms_a8_cache_depth 256
}

set synth_generics [soc_fpga_npu_generics [list ENABLE_EXTERNAL_DDR=1 ENABLE_DDR_SIM=0 NPU_L1_BYTES=$npu_l1_bytes \
    ENABLE_ICACHE=$enable_icache ENABLE_DCACHE=$enable_dcache \
    AXI_PINGPONG_MASTER_STAGES=$axi_pingpong_master_stages \
    AXI_PINGPONG_SLAVE_STAGES=$axi_pingpong_slave_stages \
    ICACHE_ENTRIES=$icache_entries DCACHE_ENTRIES=$dcache_entries \
    NPU_DESC_CACHE_ENTRIES=$npu_desc_cache_entries \
    NPU_DESC_CONTEXT_W=$npu_desc_context_w \
    NPU_MATRIX_SCALAR_ENABLE=$matrix_scalar_enable \
    NPU_MATRIX_MQR1_REQUANT_ENABLE=$matrix_mqr1_requant_enable \
    NPU_COMPLEX_LEGACY_SLOW_CONTROLLER=$complex_legacy_slow \
    NPU_COMPLEX_QWEN_NORM_ONLY_CONTROLLER=$complex_norm_only \
    NPU_COMPLEX_RMS_A8_CACHE_DEPTH=$complex_rms_a8_cache_depth]]
soc_fpga_write_configuration $build_dir $period_ns $part_name $jobs $synth_directive $synth_generics
synth_design -top npu_rv64_soc_top -part $part_name \
  {*}[soc_fpga_synthesis_mode] \
  -flatten_hierarchy rebuilt \
  -directive $synth_directive \
  -generic $synth_generics
opt_design
report_utilization -hierarchical -file [file join $build_dir utilization_post_synth.rpt]
report_timing_summary -delay_type min_max -report_unconstrained \
  -file [file join $build_dir timing_post_synth.rpt]
report_timing -delay_type max -max_paths 100 -path_type full \
  -file [file join $build_dir paths_post_synth.rpt]
write_memory_primitive_report [file join $build_dir memory_primitives_post_synth.rpt]
write_checkpoint -force [file join $build_dir post_synth.dcp]

# Use the same canonical utilization report as the hierarchy budget checks.
# The rebuilt-hierarchy cell query disagrees with Vivado's device resource
# summary (155240 queried cells vs 134126 reported LUTs in the same run), so
# use report_utilization for both the device limit and the per-engine budgets.
set lut_count [get_hierarchy_lut_count \
  [file join $build_dir utilization_post_synth.rpt] npu_rv64_soc_top]
if {$lut_count < 0} {
  error "post-synthesis utilization report has no top-level LUT count"
}
set setup_path [get_timing_paths -quiet -setup -max_paths 1]
if {[llength $setup_path] == 0} { error "no constrained setup path found after synthesis" }
set synth_wns [get_property SLACK [lindex $setup_path 0]]
set summary [open [file join $build_dir summary.txt] w]
puts $summary "top=npu_rv64_soc_top"
puts $summary "implementation_scope=$implementation_scope"
puts $summary "board_deployment_accepted=0"
puts $summary "part=$part_name"
puts $summary "target_period_ns=$period_ns"
puts $summary "target_frequency_mhz=[expr {1000.0/$period_ns}]"
puts $summary "post_synth_lut_count=$lut_count"
puts $summary "full_soc_lut_budget=$full_soc_lut_budget"
puts $summary "post_synth_setup_wns_ns=$synth_wns"
close $summary
soc_fpga_check_stage $build_dir post_synth $npu_l1_bytes \
  $full_soc_lut_budget $matrix_complex_lut_budget $matrix_complex_lutram_budget $synth_wns

place_design
phys_opt_design
route_design
report_route_status -file [file join $build_dir route_status.rpt]
report_utilization -hierarchical -file [file join $build_dir utilization_post_route.rpt]
report_timing_summary -delay_type min_max -report_unconstrained \
  -file [file join $build_dir timing_post_route.rpt]
report_timing -delay_type max -max_paths 100 -path_type full \
  -file [file join $build_dir paths_post_route.rpt]
write_memory_primitive_report [file join $build_dir memory_primitives_post_route.rpt]
write_checkpoint -force [file join $build_dir post_route.dcp]
set route_path [get_timing_paths -quiet -setup -max_paths 1]
if {[llength $route_path] == 0} { error "no routed setup path found" }
set route_wns [get_property SLACK [lindex $route_path 0]]
set summary [open [file join $build_dir summary.txt] a]
puts $summary "post_route_setup_wns_ns=$route_wns"
puts $summary "post_route_lut_count=[get_hierarchy_lut_count [file join $build_dir utilization_post_route.rpt] npu_rv64_soc_top]"
close $summary
soc_fpga_check_stage $build_dir post_route $npu_l1_bytes \
  $full_soc_lut_budget $matrix_complex_lut_budget $matrix_complex_lutram_budget $route_wns
puts "INFO: SoC $implementation_scope [expr {1000.0/$period_ns}] MHz core implementation passed; summary=[file join $build_dir summary.txt]"
puts "INFO: Board deployment still requires the real board shell, MIG, pin constraints and complete board timing/DRC signoff."
