if {$argc != 4} {
  puts stderr "usage: run_xc7a200t_soc_120mhz.tcl BUILD_DIR PART JOBS SYNTH_DIRECTIVE"
  exit 2
}

set build_dir [file normalize [lindex $argv 0]]
set part_name [lindex $argv 1]
set jobs [lindex $argv 2]
set synth_directive [lindex $argv 3]
set period_ns 8.333
set required_part xc7a200tfbg484-3
if {$part_name ne $required_part} {
  error "this acceptance flow targets $required_part, got $part_name"
}
if {![string is integer -strict $jobs] || $jobs < 1} {
  error "JOBS must be a positive integer"
}
set valid_synth_directives {
  Default AreaOptimized_high AreaOptimized_medium PerformanceOptimized
  PerformanceOptimized_high Flow_AreaOptimized_high Flow_RuntimeOptimized
}
if {$synth_directive ni $valid_synth_directives} {
  error "unsupported SYNTH_DIRECTIVE '$synth_directive'"
}

set repo_root [file normalize [file join [file dirname [info script]] ../..]]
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

set incdirs [list $repo_root]
set sources {}
set visited [dict create]
collect_filelist [file join $repo_root soc/rtl/filelists/integration_rtl.f] incdirs sources visited
set incdirs [lsort -unique $incdirs]
set sources [lsort -unique $sources]
foreach f $sources {
  if {![file exists $f]} { error "filelist source does not exist: $f" }
}
puts "INFO: target=$part_name frequency_mhz=[expr {1000.0/$period_ns}] jobs=$jobs synth_directive=$synth_directive"
puts "INFO: source_count=[llength $sources] include_dir_count=[llength $incdirs]"
create_project -in_memory -part $part_name
set_property include_dirs $incdirs [current_fileset]
read_verilog -sv $sources
read_xdc [file join [file dirname [info script]] xc7a200t_soc_120mhz.xdc]

synth_design -top npu_rv64_soc_top -part $part_name \
  -flatten_hierarchy rebuilt \
  -directive $synth_directive \
  -generic {ENABLE_EXTERNAL_DDR=1 ENABLE_DDR_SIM=0 NPU_L1_BYTES=1048576}
opt_design
report_utilization -hierarchical -file [file join $build_dir utilization_post_synth.rpt]
report_timing_summary -delay_type max -report_unconstrained \
  -file [file join $build_dir timing_post_synth.rpt]
report_timing -delay_type max -max_paths 100 -path_type full \
  -file [file join $build_dir paths_post_synth.rpt]
write_checkpoint -force [file join $build_dir post_synth.dcp]

set lut_count [llength [get_cells -hierarchical -filter {REF_NAME =~ LUT*}]]
set setup_path [get_timing_paths -quiet -setup -max_paths 1]
if {[llength $setup_path] == 0} { error "no constrained setup path found after synthesis" }
set synth_wns [get_property SLACK [lindex $setup_path 0]]
set summary [open [file join $build_dir summary.txt] w]
puts $summary "top=npu_rv64_soc_top"
puts $summary "part=$part_name"
puts $summary "target_period_ns=$period_ns"
puts $summary "target_frequency_mhz=[expr {1000.0/$period_ns}]"
puts $summary "post_synth_lut_count=$lut_count"
puts $summary "post_synth_setup_wns_ns=$synth_wns"
close $summary
if {$lut_count > 134600} { error "LUT limit exceeded: $lut_count > 134600" }
if {$synth_wns < 0.0} { error "post-synthesis 120 MHz setup timing failed: WNS=$synth_wns ns" }

place_design
phys_opt_design
route_design
report_route_status -file [file join $build_dir route_status.rpt]
report_utilization -hierarchical -file [file join $build_dir utilization_post_route.rpt]
report_timing_summary -delay_type max -report_unconstrained \
  -file [file join $build_dir timing_post_route.rpt]
report_timing -delay_type max -max_paths 100 -path_type full \
  -file [file join $build_dir paths_post_route.rpt]
write_checkpoint -force [file join $build_dir post_route.dcp]
set route_path [get_timing_paths -quiet -setup -max_paths 1]
if {[llength $route_path] == 0} { error "no routed setup path found" }
set route_wns [get_property SLACK [lindex $route_path 0]]
set summary [open [file join $build_dir summary.txt] a]
puts $summary "post_route_setup_wns_ns=$route_wns"
puts $summary "post_route_lut_count=[llength [get_cells -hierarchical -filter {REF_NAME =~ LUT*}]]"
close $summary
if {$route_wns < 0.0} { error "post-route 120 MHz setup timing failed: WNS=$route_wns ns" }
puts "INFO: SoC 120 MHz synthesis and implementation passed; summary=[file join $build_dir summary.txt]"
