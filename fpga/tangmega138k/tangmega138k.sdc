// Clocks of fpga/tangmega138k/top.sv, as in Sipeed's DDR3 test for the board:
// the PLL's 100 MHz (the DDR3 IP's reference), its 400 MHz memory clock, and
// the IP's 100 MHz user clock, which everything of ours runs on. The three
// are treated as unrelated, as the IP's own example does.
create_clock -name clk50 -period 20 -waveform {0 10} [get_ports {clk}]
create_clock -name clk100 -period 10 -waveform {0 5} [get_nets {clk100}]
create_clock -name clk_x1 -period 10 -waveform {0 5} [get_pins {u_ddr3/gw3_top/u_ddr_phy_top/fclkdiv/CLKOUT}]
create_clock -name mem400 -period 2.5 -waveform {0 1.25} [get_nets {memory_clk}]
set_clock_groups -asynchronous -group [get_clocks {clk50}] -group [get_clocks {clk100}] -group [get_clocks {clk_x1}] -group [get_clocks {mem400}]
// more than the report's default 25 paths: they all end at the same slack, and
// the ones behind them say what else is slow
report_timing -setup -from_clock [get_clocks {clk_x1}] -to_clock [get_clocks {clk_x1}] -max_paths 400 -max_common_paths 1
