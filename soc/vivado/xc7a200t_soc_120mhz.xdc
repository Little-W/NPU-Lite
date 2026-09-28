create_clock -name core_clk -period 8.333 [get_ports clk_i]
create_clock -name low_speed_clk -period 8.333 [get_ports low_speed_clk_i]
set_clock_uncertainty 0.200 [get_clocks {core_clk low_speed_clk}]

set core_inputs [remove_from_collection \
  [get_ports -filter {DIRECTION == IN}] \
  [get_ports {clk_i low_speed_clk_i}]]
if {[llength $core_inputs] > 0} {
  set_input_delay -clock core_clk -max 0.500 $core_inputs
  set_input_delay -clock core_clk -min 0.100 $core_inputs
}
set core_outputs [get_ports -filter {DIRECTION == OUT}]
if {[llength $core_outputs] > 0} {
  set_output_delay -clock core_clk -max 0.500 $core_outputs
  set_output_delay -clock core_clk -min 0.100 $core_outputs
}
