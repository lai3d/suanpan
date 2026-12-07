// sram_sp (rtl/sram_sp.sv) built from the SRAM macros of the SKY130 PDK
// (OpenRAM, sky130_sram_macros): the same module name, parameters and ports,
// so that it takes the behavioural memory's place file for file.
//
// A memory of DW bits by DEPTH words is a grid of macros, COLS across the
// word and ROWS down the depth. The macro is chosen by the memory's shape:
//     DEPTH <= 16    no macro: flip-flops (a layer table sized to a small
//                    network, a buffer the network does not use)
//     DW <= 8        sky130_sram_1kbyte_1rw1r_8x1024_8     8 bits x 1,024
//     DEPTH <= 256   sky130_sram_1kbyte_1rw1r_32x256_8    32 bits x   256
//     otherwise      sky130_sram_2kbyte_1rw1r_32x512_8    32 bits x   512
// asic/sram_plan.py makes the same choice and gives the area.
//
// Differences from the behavioural memory, all three within what nn_accel
// does (none for a memory of flip-flops):
//   - Read data leaves the macro after the falling edge of the clock, not the
//     rising one: half a period less for the logic behind it, unless that is
//     only a register (nn_accel's MEM_REG).
//   - A cycle that writes reads nothing; rdata is unknown in the next cycle
//     (the behavioural memory returns the old word).
//   - Byte enables need lanes of whole bytes (NBE = 1, or DW / NBE a multiple
//     of 8): the macros' write mask is per byte.
// Only port 0 (read and write) of the macros is used; port 1 is switched off.
// The row is selected by chip select, so one row of macros is active a cycle.
//
// In synthesis each macro has a clock buffer of its own (u_ck, a cell of the
// standard-cell library): the layout tool's clock tree otherwise ends in two
// buffers for all the macros of a chip, each with millimetres of wire, and
// the clock reaches the macros with an edge of 1.5 ns (2.2 ns at the slow
// corner; the limit is 0.75). A simulation of this file has no such cell.
//
// Simulation only: `mem` is the image a testbench or FILE preloads (weights,
// parameters, activation tables, constant tensors), copied into the macros'
// models at 1 time unit. A chip has no such thing: what is not written
// through the port is not there. The macros' models have delays (3 units
// from the falling edge to the data) and no timescale of their own: compile
// this file before them, so that they take this one.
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
    localparam int KIND = DW <= 8 ? 0 : DEPTH <= 256 ? 1 : 2;
    localparam int MW   = KIND == 0 ? 8 : 32;                      // macro word
    localparam int MAW  = KIND == 0 ? 10 : KIND == 1 ? 8 : 9;      // macro address
    localparam int MD   = 1 << MAW;
    localparam int NM   = MW / 8;                                  // mask bits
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
        logic [COLS*MW-1:0] din;
        logic [COLS*MW-1:0] dout [0:ROWS-1];

        assign maddr = MAW'(addr);
        if (ROWS > 1) begin : g_row
            assign row = addr[MAW +: RW];
        end else begin : g_one
            assign row = '0;
        end
        assign din = (COLS*MW)'(wdata);

        // the row read in the last cycle drives rdata
        always_ff @(posedge clk) row_q <= row;
        assign rdata = DW'(dout[row_q]);

        for (genvar r = 0; r < ROWS; r++) begin : g_r
            logic csb;
            assign csb = !(row == RW'(r));
            for (genvar c = 0; c < COLS; c++) begin : g_c
                logic [NM-1:0] wmask;
`ifdef SYNTHESIS
                logic mclk;
                sky130_fd_sc_hd__clkbuf_16 u_ck (.A(clk), .X(mclk));
`define SRAM_SP_CK mclk
`else
`define SRAM_SP_CK clk
`endif
                for (genvar j = 0; j < NM; j++) begin : g_m
                    // bits past DW (the last column of a memory whose width
                    // is not a multiple of the macro's) are never written
                    if (c * MW + 8 * j < DW) begin : g_on
                        assign wmask[j] = be[(c * MW + 8 * j) / LW];
                    end else begin : g_off
                        assign wmask[j] = 1'b0;
                    end
                end
                if (KIND == 0) begin : g_k
                    sky130_sram_1kbyte_1rw1r_8x1024_8
`ifndef SYNTHESIS
                        #(.VERBOSE(0))
`endif
                    u (.clk0(`SRAM_SP_CK), .csb0(csb), .web0(!we), .wmask0(wmask),
                       .addr0(maddr), .din0(din[c*MW +: MW]), .dout0(dout[r][c*MW +: MW]),
                       .clk1(1'b0), .csb1(1'b1), .addr1('0), .dout1());
                end else if (KIND == 1) begin : g_k
                    sky130_sram_1kbyte_1rw1r_32x256_8
`ifndef SYNTHESIS
                        #(.VERBOSE(0))
`endif
                    u (.clk0(`SRAM_SP_CK), .csb0(csb), .web0(!we), .wmask0(wmask),
                       .addr0(maddr), .din0(din[c*MW +: MW]), .dout0(dout[r][c*MW +: MW]),
                       .clk1(1'b0), .csb1(1'b1), .addr1('0), .dout1());
                end else begin : g_k
                    sky130_sram_2kbyte_1rw1r_32x512_8
`ifndef SYNTHESIS
                        #(.VERBOSE(0))
`endif
                    u (.clk0(`SRAM_SP_CK), .csb0(csb), .web0(!we), .wmask0(wmask),
                       .addr0(maddr), .din0(din[c*MW +: MW]), .dout0(dout[r][c*MW +: MW]),
                       .clk1(1'b0), .csb1(1'b1), .addr1('0), .dout1());
                end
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
        if (NBE > 1 && LW % 8 != 0) $fatal(1, "sram_sp on macros: lanes of %0d bits", LW);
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
                            g_macro.g_r[r].g_c[c].g_k.u.mem[i] =
                                MW'((COLS*MW)'(mem[r * MD + i]) >> (c * MW));
                end
            end
        end
    end endgenerate
`endif
endmodule
/* verilator lint_on DECLFILENAME */
