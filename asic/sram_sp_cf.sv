// sram_sp (rtl/sram_sp.sv) built from ChipFoundry's SRAM macro for SKY130,
// CF_SRAM_1024x32 (32 bits by 1,024 words, one port): the same module name,
// parameters and ports, so that it takes the behavioural memory's place file
// for file, as asic/sram_sp_sky130.sv does with the PDK's OpenRAM macros.
// ChipFoundry's shuttle does not take those (its precheck fails a layout
// with one), so the chip in the shuttle's frame is built from this file.
//
// The macro is not in this repository and may not be: its files are
// ChipFoundry's, for chips made through ChipFoundry only. `make cf-sram`
// fetches them into build/ip with ChipFoundry's ipm.
//
// A memory of DW bits by DEPTH words is a grid of macros, COLS across the
// word and ROWS down the depth; a memory of at most 16 words is flip-flops
// (a layer table sized to a small network, the parameters of the MNIST CNN,
// a buffer the network does not use). asic/sram_plan.py --cf makes the same
// choice and gives the area.
//
// Differences from the behavioural memory, within what nn_accel does (none
// for a memory of flip-flops):
//   - A cycle that writes reads the word written, not the old one.
//   - Read data leaves the macro up to 5 ns after the rising edge (slow
//     corner); the macro's inputs want up to 1.3 ns of hold.
// Unlike the OpenRAM macros it reads at the rising edge and has an enable
// per bit, so lanes need not be whole bytes.
// The row is selected by the macro's enable, so one row is active a cycle.
// The test and power-switch pins are tied off as ChipFoundry's own wrapper
// ties them: no scan, no burn-in, word lines on, power switches not used
// (vpwrac and vpwrpc high; the supplies come in on vpwra and vpwrp).
//
// In synthesis each macro has a clock buffer of its own (u_ck), for the
// reason given in asic/sram_sp_sky130.sv.
//
// Simulation only: `mem` is the image a testbench or FILE preloads, copied
// into the macros' models at 1 time unit. A chip has no such thing. Compile
// the macro's model with -Dfunctional (no timing checks: an RTL simulation
// changes the inputs at the clock edge).
`timescale 1ns/1ps
/* verilator lint_off DECLFILENAME */
module sram_sp #(
    parameter int DW    = 64,
    parameter int AW    = 8,
    parameter int DEPTH = 1 << AW,
    parameter int NBE   = 1,
    parameter     FILE  = "",
    parameter bit SPLIT = 1'b0     // FPGA only: must be 0
) (
    input  logic           clk,
    input  logic           we,
    input  logic [NBE-1:0] be,
    input  logic [AW-1:0]  addr,
    input  logic [DW-1:0]  wdata,
    output logic [DW-1:0]  rdata
);
    localparam int LW   = DW / NBE;
    localparam int MW   = 32;                                      // macro word
    localparam int MAW  = 10;                                      // macro address
    localparam int MD   = 1 << MAW;
    localparam int COLS = (DW + MW - 1) / MW;
    localparam int ROWS = (DEPTH + MD - 1) / MD;
    localparam int RW   = ROWS > 1 ? $clog2(ROWS) : 1;

    generate if (DEPTH <= 16) begin : g_ff
        // as rtl/sram_sp.sv; `mem` is here, where a testbench looks for it
        logic [DW-1:0] mem [0:DEPTH-1];
`ifndef SYNTHESIS
        initial if (FILE != "") $readmemh(FILE, mem);
`endif
        always_ff @(posedge clk) begin
            for (int k = 0; k < NBE; k++)
                if (we && be[k]) mem[addr][k*LW +: LW] <= wdata[k*LW +: LW];
            rdata <= mem[addr];
        end
    end else begin : g_macro
        logic [MAW-1:0]     maddr;
        logic [RW-1:0]      row, row_q;
        logic [COLS*MW-1:0] din, ben;
        logic [COLS*MW-1:0] dout [0:ROWS-1];

        assign maddr = MAW'(addr);
        if (ROWS > 1) begin : g_row
            assign row = addr[MAW +: RW];
        end else begin : g_one
            assign row = '0;
        end
        assign din = (COLS*MW)'(wdata);
        // one enable per bit; bits past DW (the last column of a memory
        // whose width is not a multiple of 32) are never written
        for (genvar i = 0; i < COLS*MW; i++) begin : g_b
            if (i < DW) begin : g_on
                assign ben[i] = be[i / LW];
            end else begin : g_off
                assign ben[i] = 1'b0;
            end
        end

        // the row read in the last cycle drives rdata
        always_ff @(posedge clk) row_q <= row;
        assign rdata = DW'(dout[row_q]);

        for (genvar r = 0; r < ROWS; r++) begin : g_r
            logic en;
            assign en = row == RW'(r);
            for (genvar c = 0; c < COLS; c++) begin : g_c
`ifdef SYNTHESIS
                logic mclk;
                sky130_fd_sc_hd__clkbuf_16 u_ck (.A(clk), .X(mclk));
`define SRAM_SP_CK mclk
`else
`define SRAM_SP_CK clk
`endif
                /* verilator lint_off PINCONNECTEMPTY */
                CF_SRAM_1024x32 u (
                    .CLKin(`SRAM_SP_CK), .EN(en), .R_WB(!we), .AD(maddr),
                    .BEN(ben[c*MW +: MW]), .DI(din[c*MW +: MW]), .DO(dout[r][c*MW +: MW]),
                    .TM(1'b0), .SM(1'b0), .WLBI(1'b0), .WLOFF(1'b0),
                    .ScanInCC(1'b0), .ScanInDL(1'b0), .ScanInDR(1'b0), .ScanOutCC(),
                    .vpwrac(1'b1), .vpwrpc(1'b1));
                /* verilator lint_on PINCONNECTEMPTY */
            end
        end
    end endgenerate

`ifndef SYNTHESIS
    // The image a testbench or FILE preloads. For macros it is copied into
    // their models; a memory of flip-flops is its own image (g_ff.mem), and
    // this copy of the name only receives what a testbench loads into it.
    logic [DW-1:0] mem [0:DEPTH-1];
    initial begin
        if (SPLIT) $fatal(1, "sram_sp on macros: SPLIT is for FPGA block RAM");
        if (FILE != "") $readmemh(FILE, mem);
    end
    generate if (DEPTH <= 16) begin : g_ffload
        initial begin
            #1;
            for (int i = 0; i < DEPTH; i++)
                if (!$isunknown(mem[i])) g_ff.mem[i] = mem[i];
        end
    end else begin : g_load
        for (genvar r = 0; r < ROWS; r++) begin : g_r
            for (genvar c = 0; c < COLS; c++) begin : g_c
                initial begin
                    #1;
                    for (int i = 0; i < MD; i++)
                        if (r * MD + i < DEPTH)
                            g_macro.g_r[r].g_c[c].u.i_CF_SRAM_1024x32_macro.memory_mode_inst.memory[i] =
                                MW'((COLS*MW)'(mem[r * MD + i]) >> (c * MW));
                end
            end
        end
    end endgenerate
`endif
endmodule
/* verilator lint_on DECLFILENAME */
