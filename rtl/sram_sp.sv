// Single-port synchronous-read memory. Maps to SRAM macros on ASIC and to
// block RAM on FPGA. Optional $readmemh preload for ROM-style use.
// DEPTH may be less than 2^AW; addresses at or above it must not be written
// and read as don't-care. With NBE > 1 the word is NBE lanes, each written
// only when its bit of `be` is set (byte enables).
module sram_sp #(
    parameter int DW    = 64,
    parameter int AW    = 8,
    parameter int DEPTH = 1 << AW,
    parameter int NBE   = 1,
    parameter     FILE  = ""
) (
    input  logic           clk,
    input  logic           we,
    input  logic [NBE-1:0] be,
    input  logic [AW-1:0]  addr,
    input  logic [DW-1:0]  wdata,
    output logic [DW-1:0]  rdata
);
    localparam int LW = DW / NBE;
    logic [DW-1:0] mem [0:DEPTH-1];

    initial begin
        if (FILE != "") $readmemh(FILE, mem);
    end

    always_ff @(posedge clk) begin
        for (int k = 0; k < NBE; k++)
            if (we && be[k]) mem[addr][k*LW +: LW] <= wdata[k*LW +: LW];
        rdata <= mem[addr];
    end
endmodule

/* verilator lint_off DECLFILENAME */
// Simple dual-port synchronous-read memory: one write port and one read
// port, usable in the same cycle (block RAM in semi-dual-port mode). A read
// of the address being written returns don't-care.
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
