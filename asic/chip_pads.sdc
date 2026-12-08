# Timing constraints of chip_pads for LibreLane (PNR_SDC_FILE and
# SIGNOFF_SDC_FILE in asic/chip_cnn_pads.yaml): those of chip_top
# (asic/chip_top.sdc), at the bond pads. The clock is defined at its pad and
# reaches the flip-flops through the pad's input buffer, as it will.
create_clock [get_ports clk_pad] -name clk -period $::env(CLOCK_PERIOD)
set_propagated_clock [all_clocks]
set_clock_uncertainty $::env(CLOCK_UNCERTAINTY_CONSTRAINT) [get_clocks clk]
set_timing_derate -early [expr {1 - $::env(TIME_DERATING_CONSTRAINT) / 100.0}]
set_timing_derate -late  [expr {1 + $::env(TIME_DERATING_CONSTRAINT) / 100.0}]

set_max_fanout $::env(MAX_FANOUT_CONSTRAINT) [current_design]
if { [info exists ::env(MAX_TRANSITION_CONSTRAINT)] } {
    set_max_transition $::env(MAX_TRANSITION_CONSTRAINT) [current_design]
}
if { [info exists ::env(MAX_CAPACITANCE_CONSTRAINT)] } {
    set_max_capacitance $::env(MAX_CAPACITANCE_CONSTRAINT) [current_design]
}

# what a board gives a pad and hangs on one: a 1 ns edge, 10 pF
set in_pads  [get_ports {clk_pad rst_n_pad sclk_pad cs_n_pad mosi_pad}]
set out_pads [get_ports {miso_pad busy_pad}]
set_input_transition 1.0 $in_pads
set_load 10.0 $out_pads

# asynchronous, each synchronized inside (see asic/chip_top.sdc)
set_false_path -from [get_ports {rst_n_pad sclk_pad cs_n_pad mosi_pad}]

# miso and busy change on clk and are read by a host that has no clk. The
# host reads miso half an SPI period after the falling edge of sclk that
# chip_top answers, which is at least four periods of clk, of which the
# synchronizer takes up to three: the way out, through an output pad, may
# take a period more than the one it starts in.
set_output_delay 0 -clock [get_clocks clk] $out_pads
set_multicycle_path 2 -setup -to $out_pads
set_multicycle_path 1 -hold -to $out_pads
