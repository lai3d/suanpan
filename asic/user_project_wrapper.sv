// chip_top in the user area of Caravel, the SKY130 shuttle's frame: the
// module every project there must be, with the frame's port list (from
// chipfoundry/caravel_user_project, verilog/rtl/user_project_wrapper.v).
// Caravel has the pads, the supplies and a management processor of its own;
// a project is 2,920 x 3,520 um inside it and reaches the outside through
// 38 general-purpose pads, each with an input, an output and an output
// disable (io_oeb, 1 = the pad does not drive).
//
// chip_top's seven signals are seven of those pads, on the right-hand side:
//   io[8] clk   io[9] rst_n   io[10] sclk   io[11] cs_n   io[12] mosi
//   io[13] miso   io[14] busy
// The pads' direction at power-up is a matter of Caravel's user_defines.v,
// not of this module: 8..12 user inputs, 13 and 14 user outputs. Nothing
// else of the frame is used: the Wishbone port, the logic analyzer, the
// interrupts and the other pads' outputs are tied to 0, the other pads do
// not drive, and the analog pins are left open.
//
// This file is for simulation. The netlist the layout is made from is
// written by asic/caravel_wrap.py around chip_top's netlist, with the same
// connections; tb_chip_top checks both, the tied outputs included.
`default_nettype none
module user_project_wrapper (
`ifdef USE_POWER_PINS
    inout  wire         vdda1, vdda2, vssa1, vssa2, vccd1, vccd2, vssd1, vssd2,
`endif
    input  wire         wb_clk_i,
    input  wire         wb_rst_i,
    input  wire         wbs_stb_i,
    input  wire         wbs_cyc_i,
    input  wire         wbs_we_i,
    input  wire [3:0]   wbs_sel_i,
    input  wire [31:0]  wbs_dat_i,
    input  wire [31:0]  wbs_adr_i,
    output wire         wbs_ack_o,
    output wire [31:0]  wbs_dat_o,
    input  wire [127:0] la_data_in,
    output wire [127:0] la_data_out,
    input  wire [127:0] la_oenb,
    input  wire [37:0]  io_in,
    output wire [37:0]  io_out,
    output wire [37:0]  io_oeb,
    inout  wire [28:0]  analog_io,
    input  wire         user_clock2,
    output wire [2:0]   user_irq
);
    wire miso, busy;

    chip_top u_core (
        .clk   (io_in[8]),
        .rst_n (io_in[9]),
        .sclk  (io_in[10]),
        .cs_n  (io_in[11]),
        .mosi  (io_in[12]),
        .miso  (miso),
        .busy  (busy)
    );

    assign io_out      = {23'b0, busy, miso, 13'b0};
    assign io_oeb      = ~38'h00_0000_6000;
    assign wbs_ack_o   = 1'b0;
    assign wbs_dat_o   = 32'b0;
    assign la_data_out = 128'b0;
    assign user_irq    = 3'b0;
endmodule
`default_nettype wire
