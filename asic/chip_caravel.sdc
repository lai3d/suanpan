# Timing constraints of user_project_wrapper for LibreLane (PNR_SDC_FILE and
# SIGNOFF_SDC_FILE in asic/chip_cnn_caravel.yaml): those of chip_top
# (asic/chip_top.sdc) at the wrapper's pins. The clock is pad 8's input,
# which Caravel brings from the pad: its delay to here is not known to this
# layout and does not matter to it, since nothing else is timed against it.
# The frame's other inputs reach nothing; its other outputs are constants.
create_clock [get_ports {io_in[8]}] -name clk -period $::env(CLOCK_PERIOD)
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

# rst_n, sclk, cs_n, mosi: asynchronous, each synchronized inside
set async_inputs [get_ports {io_in[9] io_in[10] io_in[11] io_in[12]}]
set_false_path -from $async_inputs

# miso and busy change on clk and are read by a host that has no clk; from
# here they go through Caravel to a pad, a way this layout knows nothing of.
# As in asic/chip_pads.sdc the host reads miso at least a period of clk
# after the one it changes in, so the way out may take a period more.
set out_pins [get_ports {io_out[13] io_out[14]}]
set_output_delay 0 -clock [get_clocks clk] $out_pins
set_multicycle_path 2 -setup -to $out_pins
set_multicycle_path 1 -hold -to $out_pins
