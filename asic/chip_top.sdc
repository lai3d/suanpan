# Timing constraints of chip_top for LibreLane (PNR_SDC_FILE and
# SIGNOFF_SDC_FILE in asic/chip_cnn.yaml): its own (scripts/base.sdc), except
# that the inputs are not timed against clk. sclk, cs_n and mosi each go into
# two flip-flops in a row and may change at any time; rst_n resets without
# the clock, and the reset the logic sees ends on a clock edge (rst_s in
# asic/chip_top.sv). With the default, an input delay of a fifth of the
# period, the flow reported hold violations on these pins and spent buffers
# on them.
create_clock [get_ports clk] -name clk -period $::env(CLOCK_PERIOD)
set_propagated_clock [all_clocks]
set_clock_uncertainty $::env(CLOCK_UNCERTAINTY_CONSTRAINT) [get_clocks clk]
set_clock_transition $::env(CLOCK_TRANSITION_CONSTRAINT) [get_clocks clk]
set_timing_derate -early [expr {1 - $::env(TIME_DERATING_CONSTRAINT) / 100.0}]
set_timing_derate -late  [expr {1 + $::env(TIME_DERATING_CONSTRAINT) / 100.0}]

set_max_fanout $::env(MAX_FANOUT_CONSTRAINT) [current_design]
if { [info exists ::env(MAX_TRANSITION_CONSTRAINT)] } {
    set_max_transition $::env(MAX_TRANSITION_CONSTRAINT) [current_design]
}
if { [info exists ::env(MAX_CAPACITANCE_CONSTRAINT)] } {
    set_max_capacitance $::env(MAX_CAPACITANCE_CONSTRAINT) [current_design]
}

set cell [lindex [split $::env(SYNTH_DRIVING_CELL) "/"] 0]
set pin  [lindex [split $::env(SYNTH_DRIVING_CELL) "/"] 1]
set_driving_cell -lib_cell $cell -pin $pin [all_inputs]
set_load [expr {$::env(OUTPUT_CAP_LOAD) / 1000.0}] [all_outputs]

set async_inputs [get_ports {rst_n sclk cs_n mosi}]
set_false_path -from $async_inputs

# miso and busy change on clk and are read by a host that has no clk: a
# fifth of the period is left for the way out, as in the default.
set_output_delay [expr {$::env(CLOCK_PERIOD) * $::env(IO_DELAY_CONSTRAINT) / 100.0}] -clock [get_clocks clk] [all_outputs]
