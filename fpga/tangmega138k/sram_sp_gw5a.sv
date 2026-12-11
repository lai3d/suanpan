// sram_sp and sram_sdp for Gowin's own synthesis on the GW5AST (the Tang
// Mega 138K Pro build), compiled in place of rtl/sram_sp.sv, never with it.
// The one difference: a cycle that writes does not read. rtl/sram_sp.sv
// reads the old word in such a cycle, which Gowin's tool maps to the block
// RAM's read-before-write mode, and the GW5AST's single-port block RAM has
// none (place and route stops with PA2122). Here the output keeps its value
// instead (the block RAM's normal mode). nn_accel never uses a memory's
// output of a cycle in which it wrote that memory: the SRAM macros of the
// chip leave it unknown too. Simulations compile this file with -DSRAM_X,
// which makes that output X, so a design that did use it would fail.
// No SPLIT: the 138K has block RAM to spare.
module sram_sp #(
    parameter int DW    = 64,
    parameter int AW    = 8,
    parameter int DEPTH = 1 << AW,
    parameter int NBE   = 1,
    parameter     FILE  = "",
    parameter bit SPLIT = 1'b0
) (
    input  logic           clk,
    input  logic           we,
    input  logic [NBE-1:0] be,
    input  logic [AW-1:0]  addr,
    input  logic [DW-1:0]  wdata,
    output logic [DW-1:0]  rdata
);
    localparam int LW = DW / NBE;
    generate if (SPLIT) begin : g_split
        $error("sram_sp_gw5a has no SPLIT");
    end endgenerate
    logic [DW-1:0] mem [0:DEPTH-1];

    initial begin
        if (FILE != "") $readmemh(FILE, mem);
    end

    always_ff @(posedge clk) begin
        if (we) begin
            for (int k = 0; k < NBE; k++)
                if (be[k]) mem[addr][k*LW +: LW] <= wdata[k*LW +: LW];
`ifdef SRAM_X
            rdata <= 'x;
`endif
        end else begin
            rdata <= mem[addr];
        end
    end
endmodule

/* verilator lint_off DECLFILENAME */
// Simple dual-port synchronous-read memory, as in rtl/sram_sp.sv.
module sram_sdp #(
    parameter int DW    = 64,
    parameter int AW    = 8,
    parameter int DEPTH = 1 << AW
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [DW-1:0] wdata,
    input  logic [AW-1:0] raddr,
    output logic [DW-1:0] rdata
);
    logic [DW-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
/* verilator lint_on DECLFILENAME */
