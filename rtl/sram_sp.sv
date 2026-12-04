// Single-port synchronous-read memory. Maps to SRAM macros on ASIC and to
// block RAM on FPGA. Optional $readmemh preload for ROM-style use.
// DEPTH may be less than 2^AW; addresses at or above it must not be written
// and read as don't-care. With NBE > 1 the word is NBE lanes, each written
// only when its bit of `be` is set (byte enables).
// SPLIT = 1 stores a word as two halves, the low one at `addr` and the high
// one DEPTH words further on, accessed in the same cycle through two ports: on an FPGA, a true dual-port block RAM
// of twice the depth and half the width. That halves the blocks a shallow,
// wide memory takes (Gowin: a 128-bit memory of up to 512 words in 4 blocks
// instead of 8) without the 36-bit mode. Same behaviour; FPGA builds only.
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
    // at module level, so that testbenches and synthesis scripts can name it
    // (one word, unused, with SPLIT)
    logic [DW-1:0] mem [0:(SPLIT ? 1 : DEPTH)-1];

    initial begin
        if (FILE != "" && !SPLIT) $readmemh(FILE, mem);
    end

    generate if (!SPLIT) begin : g_one
        always_ff @(posedge clk) begin
            for (int k = 0; k < NBE; k++)
                if (we && be[k]) mem[addr][k*LW +: LW] <= wdata[k*LW +: LW];
            rdata <= mem[addr];
        end
    end else begin : g_split
        // (fpga/tangnano20k/build.sh maps this memory, `hmem`, to 18-bit
        // ports: see there)
        localparam int HW = DW / 2, HB = NBE / 2;
        // A read in a cycle that writes returns don't-care (X in simulation,
        // so a design that relied on it would fail there). Without that, Yosys
        // cannot rule out one port reading what the other writes, and maps
        // the memory to flip-flops.
        (* no_rw_check *) logic [HW-1:0] hmem [0:2*DEPTH-1];
        logic [AW:0]   a0, a1;
        // not adjacent: Yosys would merge the two ports into one wide one
        assign a0 = (AW+1)'(addr);
        assign a1 = (AW+1)'(addr) + (AW+1)'(DEPTH);

        // the compiler writes FILE in half words too, as FILE.split
        initial begin
            if (FILE != "") $readmemh({FILE, ".split"}, hmem);
        end

        always_ff @(posedge clk) begin
            for (int k = 0; k < HB; k++)
                if (we && be[k]) hmem[a0][k*LW +: LW] <= wdata[k*LW +: LW];
            rdata[HW-1:0] <= we ? 'x : hmem[a0];
        end
        always_ff @(posedge clk) begin
            for (int k = 0; k < HB; k++)
                if (we && be[HB + k]) hmem[a1][k*LW +: LW] <= wdata[HW + k*LW +: LW];
            rdata[DW-1:HW] <= we ? 'x : hmem[a1];
        end
    end endgenerate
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
