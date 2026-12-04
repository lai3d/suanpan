// Behavioural simulation models for the Gowin GW2A hard blocks this design
// uses, for gate-level simulation only. Yosys ships these cells as black
// boxes, so without this file every block RAM output is X.
//
// These models follow the conventions of Yosys' own Gowin mapping files
// (dsp_map.v, brams_map.v). They show that the synthesized netlist is
// equivalent to the RTL under those conventions; they are not vendor models
// and do not prove what the silicon does.
//
// Multipliers: only the unregistered configuration is modelled (AREG = BREG =
// OUT_REG = PIPE_REG = 0). ASIGN / BSIGN select signed operands, ASEL / BSEL
// select the shift-chain inputs SIA / SIB.
module MULT9X9(A, SIA, B, SIB, ASIGN, BSIGN, ASEL, BSEL, CE, CLK, RESET, DOUT, SOA, SOB);
    input  [8:0] A, SIA, B, SIB;
    input  ASIGN, BSIGN, ASEL, BSEL, CE, CLK, RESET;
    output [17:0] DOUT;
    output [8:0] SOA, SOB;
    parameter AREG = 1'b0;
    parameter BREG = 1'b0;
    parameter OUT_REG = 1'b0;
    parameter PIPE_REG = 1'b0;
    parameter ASIGN_REG = 1'b0;
    parameter BSIGN_REG = 1'b0;
    parameter SOA_REG = 1'b0;
    parameter MULT_RESET_MODE = "SYNC";
    wire [8:0] a = ASEL ? SIA : A;
    wire [8:0] b = BSEL ? SIB : B;
    wire signed [17:0] ax = {{9{ASIGN & a[8]}}, a};
    wire signed [17:0] bx = {{9{BSIGN & b[8]}}, b};
    assign DOUT = ax * bx;
    assign SOA = a;
    assign SOB = b;
endmodule

module MULT18X18(A, SIA, B, SIB, ASIGN, BSIGN, ASEL, BSEL, CE, CLK, RESET, DOUT, SOA, SOB);
    input  [17:0] A, SIA, B, SIB;
    input  ASIGN, BSIGN, ASEL, BSEL, CE, CLK, RESET;
    output [35:0] DOUT;
    output [17:0] SOA, SOB;
    parameter AREG = 1'b0;
    parameter BREG = 1'b0;
    parameter OUT_REG = 1'b0;
    parameter PIPE_REG = 1'b0;
    parameter ASIGN_REG = 1'b0;
    parameter BSIGN_REG = 1'b0;
    parameter SOA_REG = 1'b0;
    parameter MULT_RESET_MODE = "SYNC";
    wire [17:0] a = ASEL ? SIA : A;
    wire [17:0] b = BSEL ? SIB : B;
    wire signed [35:0] ax = {{18{ASIGN & a[17]}}, a};
    wire signed [35:0] bx = {{18{BSIGN & b[17]}}, b};
    assign DOUT = ax * bx;
    assign SOA = a;
    assign SOB = b;
endmodule

// Single-port block RAM, 9/18/36-bit data. The 18,432 bits are addressed by
// AD[13:3] (9-bit words), AD[13:4] (18-bit) or AD[13:5] (36-bit); for the two
// wider modes the low address bits are per-byte write enables.
//   WRITE_MODE 0: output unchanged on write, 1: new data, 2: old data
// Only READ_MODE = 0 (no output pipeline register) is modelled.
module SPX9 (DO, DI, BLKSEL, AD, WRE, CLK, CE, OCE, RESET);
    parameter READ_MODE = 1'b0;
    parameter WRITE_MODE = 2'b00;
    parameter BIT_WIDTH = 36;
    parameter BLK_SEL = 3'b000;
    parameter RESET_MODE = "SYNC";
    parameter INIT_RAM_00 = 288'h0;
    parameter INIT_RAM_01 = 288'h0;
    parameter INIT_RAM_02 = 288'h0;
    parameter INIT_RAM_03 = 288'h0;
    parameter INIT_RAM_04 = 288'h0;
    parameter INIT_RAM_05 = 288'h0;
    parameter INIT_RAM_06 = 288'h0;
    parameter INIT_RAM_07 = 288'h0;
    parameter INIT_RAM_08 = 288'h0;
    parameter INIT_RAM_09 = 288'h0;
    parameter INIT_RAM_0A = 288'h0;
    parameter INIT_RAM_0B = 288'h0;
    parameter INIT_RAM_0C = 288'h0;
    parameter INIT_RAM_0D = 288'h0;
    parameter INIT_RAM_0E = 288'h0;
    parameter INIT_RAM_0F = 288'h0;
    parameter INIT_RAM_10 = 288'h0;
    parameter INIT_RAM_11 = 288'h0;
    parameter INIT_RAM_12 = 288'h0;
    parameter INIT_RAM_13 = 288'h0;
    parameter INIT_RAM_14 = 288'h0;
    parameter INIT_RAM_15 = 288'h0;
    parameter INIT_RAM_16 = 288'h0;
    parameter INIT_RAM_17 = 288'h0;
    parameter INIT_RAM_18 = 288'h0;
    parameter INIT_RAM_19 = 288'h0;
    parameter INIT_RAM_1A = 288'h0;
    parameter INIT_RAM_1B = 288'h0;
    parameter INIT_RAM_1C = 288'h0;
    parameter INIT_RAM_1D = 288'h0;
    parameter INIT_RAM_1E = 288'h0;
    parameter INIT_RAM_1F = 288'h0;
    parameter INIT_RAM_20 = 288'h0;
    parameter INIT_RAM_21 = 288'h0;
    parameter INIT_RAM_22 = 288'h0;
    parameter INIT_RAM_23 = 288'h0;
    parameter INIT_RAM_24 = 288'h0;
    parameter INIT_RAM_25 = 288'h0;
    parameter INIT_RAM_26 = 288'h0;
    parameter INIT_RAM_27 = 288'h0;
    parameter INIT_RAM_28 = 288'h0;
    parameter INIT_RAM_29 = 288'h0;
    parameter INIT_RAM_2A = 288'h0;
    parameter INIT_RAM_2B = 288'h0;
    parameter INIT_RAM_2C = 288'h0;
    parameter INIT_RAM_2D = 288'h0;
    parameter INIT_RAM_2E = 288'h0;
    parameter INIT_RAM_2F = 288'h0;
    parameter INIT_RAM_30 = 288'h0;
    parameter INIT_RAM_31 = 288'h0;
    parameter INIT_RAM_32 = 288'h0;
    parameter INIT_RAM_33 = 288'h0;
    parameter INIT_RAM_34 = 288'h0;
    parameter INIT_RAM_35 = 288'h0;
    parameter INIT_RAM_36 = 288'h0;
    parameter INIT_RAM_37 = 288'h0;
    parameter INIT_RAM_38 = 288'h0;
    parameter INIT_RAM_39 = 288'h0;
    parameter INIT_RAM_3A = 288'h0;
    parameter INIT_RAM_3B = 288'h0;
    parameter INIT_RAM_3C = 288'h0;
    parameter INIT_RAM_3D = 288'h0;
    parameter INIT_RAM_3E = 288'h0;
    parameter INIT_RAM_3F = 288'h0;
    output reg [35:0] DO;
    input  [35:0] DI;
    input  [2:0]  BLKSEL;
    input  [13:0] AD;
    input  WRE, CLK, CE, OCE, RESET;

    reg [18431:0] mem;
    integer k;
    initial begin
        DO = 36'd0;
        mem[0*288 +: 288] = INIT_RAM_00;
        mem[1*288 +: 288] = INIT_RAM_01;
        mem[2*288 +: 288] = INIT_RAM_02;
        mem[3*288 +: 288] = INIT_RAM_03;
        mem[4*288 +: 288] = INIT_RAM_04;
        mem[5*288 +: 288] = INIT_RAM_05;
        mem[6*288 +: 288] = INIT_RAM_06;
        mem[7*288 +: 288] = INIT_RAM_07;
        mem[8*288 +: 288] = INIT_RAM_08;
        mem[9*288 +: 288] = INIT_RAM_09;
        mem[10*288 +: 288] = INIT_RAM_0A;
        mem[11*288 +: 288] = INIT_RAM_0B;
        mem[12*288 +: 288] = INIT_RAM_0C;
        mem[13*288 +: 288] = INIT_RAM_0D;
        mem[14*288 +: 288] = INIT_RAM_0E;
        mem[15*288 +: 288] = INIT_RAM_0F;
        mem[16*288 +: 288] = INIT_RAM_10;
        mem[17*288 +: 288] = INIT_RAM_11;
        mem[18*288 +: 288] = INIT_RAM_12;
        mem[19*288 +: 288] = INIT_RAM_13;
        mem[20*288 +: 288] = INIT_RAM_14;
        mem[21*288 +: 288] = INIT_RAM_15;
        mem[22*288 +: 288] = INIT_RAM_16;
        mem[23*288 +: 288] = INIT_RAM_17;
        mem[24*288 +: 288] = INIT_RAM_18;
        mem[25*288 +: 288] = INIT_RAM_19;
        mem[26*288 +: 288] = INIT_RAM_1A;
        mem[27*288 +: 288] = INIT_RAM_1B;
        mem[28*288 +: 288] = INIT_RAM_1C;
        mem[29*288 +: 288] = INIT_RAM_1D;
        mem[30*288 +: 288] = INIT_RAM_1E;
        mem[31*288 +: 288] = INIT_RAM_1F;
        mem[32*288 +: 288] = INIT_RAM_20;
        mem[33*288 +: 288] = INIT_RAM_21;
        mem[34*288 +: 288] = INIT_RAM_22;
        mem[35*288 +: 288] = INIT_RAM_23;
        mem[36*288 +: 288] = INIT_RAM_24;
        mem[37*288 +: 288] = INIT_RAM_25;
        mem[38*288 +: 288] = INIT_RAM_26;
        mem[39*288 +: 288] = INIT_RAM_27;
        mem[40*288 +: 288] = INIT_RAM_28;
        mem[41*288 +: 288] = INIT_RAM_29;
        mem[42*288 +: 288] = INIT_RAM_2A;
        mem[43*288 +: 288] = INIT_RAM_2B;
        mem[44*288 +: 288] = INIT_RAM_2C;
        mem[45*288 +: 288] = INIT_RAM_2D;
        mem[46*288 +: 288] = INIT_RAM_2E;
        mem[47*288 +: 288] = INIT_RAM_2F;
        mem[48*288 +: 288] = INIT_RAM_30;
        mem[49*288 +: 288] = INIT_RAM_31;
        mem[50*288 +: 288] = INIT_RAM_32;
        mem[51*288 +: 288] = INIT_RAM_33;
        mem[52*288 +: 288] = INIT_RAM_34;
        mem[53*288 +: 288] = INIT_RAM_35;
        mem[54*288 +: 288] = INIT_RAM_36;
        mem[55*288 +: 288] = INIT_RAM_37;
        mem[56*288 +: 288] = INIT_RAM_38;
        mem[57*288 +: 288] = INIT_RAM_39;
        mem[58*288 +: 288] = INIT_RAM_3A;
        mem[59*288 +: 288] = INIT_RAM_3B;
        mem[60*288 +: 288] = INIT_RAM_3C;
        mem[61*288 +: 288] = INIT_RAM_3D;
        mem[62*288 +: 288] = INIT_RAM_3E;
        mem[63*288 +: 288] = INIT_RAM_3F;
        // undefined initial bits are zero in the bitstream
        for (k = 0; k < 18432; k = k + 1) if (mem[k] === 1'bx) mem[k] = 1'b0;
        if (READ_MODE != 0) $display("SPX9: READ_MODE=1 is not modelled");
    end

    localparam NBYTES = BIT_WIDTH / 9;
    wire [10:0] word = (BIT_WIDTH == 9) ? AD[13:3] : (BIT_WIDTH == 18) ? {1'b0, AD[13:4]} : {2'b00, AD[13:5]};
    wire [14:0] base = word * BIT_WIDTH;
    wire [3:0]  be   = (BIT_WIDTH == 9) ? 4'b0001 : (BIT_WIDTH == 18) ? {2'b00, AD[1:0]} : AD[3:0];

    reg [35:0] old, nxt;
    integer b;
    always @(posedge CLK) begin
        if (RESET && RESET_MODE == "SYNC") begin
            DO <= 36'd0;
        end else if (CE && BLKSEL == BLK_SEL) begin
            old = 36'd0;
            for (b = 0; b < BIT_WIDTH; b = b + 1) old[b] = mem[base + b];
            nxt = old;
            if (WRE) begin
                for (b = 0; b < NBYTES; b = b + 1)
                    if (be[b]) nxt[b*9 +: 9] = DI[b*9 +: 9];
                for (b = 0; b < BIT_WIDTH; b = b + 1) mem[base + b] = nxt[b];
                if (WRITE_MODE == 1)      DO <= nxt;
                else if (WRITE_MODE == 2) DO <= old;
            end else begin
                DO <= old;
            end
        end
    end
    always @(posedge RESET) if (RESET_MODE == "ASYNC") DO <= 36'd0;
endmodule

// True dual-port block RAM, ports of 9 or 18 bits (Yosys maps no wider),
// both on the same clock here. Port A acts before port B in a cycle. When
// both ports address the same word in a cycle and one of them writes, the
// word becomes X: what the silicon does then is not modelled. (The board
// gave wrong results for a buffer split over both ports at 9 bits, without
// such collisions; build.sh keeps split buffers at 18 bits. This model does
// not reproduce that failure.)
module DPX9B (DOA, DOB, DIA, DIB, BLKSELA, BLKSELB, ADA, ADB, WREA, WREB, CLKA, CLKB,
              CEA, CEB, OCEA, OCEB, RESETA, RESETB);
    parameter READ_MODE0 = 1'b0;
    parameter READ_MODE1 = 1'b0;
    parameter WRITE_MODE0 = 2'b00;
    parameter WRITE_MODE1 = 2'b00;
    parameter BIT_WIDTH_0 = 18;
    parameter BIT_WIDTH_1 = 18;
    parameter BLK_SEL_0 = 3'b000;
    parameter BLK_SEL_1 = 3'b000;
    parameter RESET_MODE = "SYNC";
    parameter INIT_RAM_00 = 288'h0;
    parameter INIT_RAM_01 = 288'h0;
    parameter INIT_RAM_02 = 288'h0;
    parameter INIT_RAM_03 = 288'h0;
    parameter INIT_RAM_04 = 288'h0;
    parameter INIT_RAM_05 = 288'h0;
    parameter INIT_RAM_06 = 288'h0;
    parameter INIT_RAM_07 = 288'h0;
    parameter INIT_RAM_08 = 288'h0;
    parameter INIT_RAM_09 = 288'h0;
    parameter INIT_RAM_0A = 288'h0;
    parameter INIT_RAM_0B = 288'h0;
    parameter INIT_RAM_0C = 288'h0;
    parameter INIT_RAM_0D = 288'h0;
    parameter INIT_RAM_0E = 288'h0;
    parameter INIT_RAM_0F = 288'h0;
    parameter INIT_RAM_10 = 288'h0;
    parameter INIT_RAM_11 = 288'h0;
    parameter INIT_RAM_12 = 288'h0;
    parameter INIT_RAM_13 = 288'h0;
    parameter INIT_RAM_14 = 288'h0;
    parameter INIT_RAM_15 = 288'h0;
    parameter INIT_RAM_16 = 288'h0;
    parameter INIT_RAM_17 = 288'h0;
    parameter INIT_RAM_18 = 288'h0;
    parameter INIT_RAM_19 = 288'h0;
    parameter INIT_RAM_1A = 288'h0;
    parameter INIT_RAM_1B = 288'h0;
    parameter INIT_RAM_1C = 288'h0;
    parameter INIT_RAM_1D = 288'h0;
    parameter INIT_RAM_1E = 288'h0;
    parameter INIT_RAM_1F = 288'h0;
    parameter INIT_RAM_20 = 288'h0;
    parameter INIT_RAM_21 = 288'h0;
    parameter INIT_RAM_22 = 288'h0;
    parameter INIT_RAM_23 = 288'h0;
    parameter INIT_RAM_24 = 288'h0;
    parameter INIT_RAM_25 = 288'h0;
    parameter INIT_RAM_26 = 288'h0;
    parameter INIT_RAM_27 = 288'h0;
    parameter INIT_RAM_28 = 288'h0;
    parameter INIT_RAM_29 = 288'h0;
    parameter INIT_RAM_2A = 288'h0;
    parameter INIT_RAM_2B = 288'h0;
    parameter INIT_RAM_2C = 288'h0;
    parameter INIT_RAM_2D = 288'h0;
    parameter INIT_RAM_2E = 288'h0;
    parameter INIT_RAM_2F = 288'h0;
    parameter INIT_RAM_30 = 288'h0;
    parameter INIT_RAM_31 = 288'h0;
    parameter INIT_RAM_32 = 288'h0;
    parameter INIT_RAM_33 = 288'h0;
    parameter INIT_RAM_34 = 288'h0;
    parameter INIT_RAM_35 = 288'h0;
    parameter INIT_RAM_36 = 288'h0;
    parameter INIT_RAM_37 = 288'h0;
    parameter INIT_RAM_38 = 288'h0;
    parameter INIT_RAM_39 = 288'h0;
    parameter INIT_RAM_3A = 288'h0;
    parameter INIT_RAM_3B = 288'h0;
    parameter INIT_RAM_3C = 288'h0;
    parameter INIT_RAM_3D = 288'h0;
    parameter INIT_RAM_3E = 288'h0;
    parameter INIT_RAM_3F = 288'h0;
    output reg [17:0] DOA, DOB;
    input  [17:0] DIA, DIB;
    input  [2:0]  BLKSELA, BLKSELB;
    input  [13:0] ADA, ADB;
    input  WREA, WREB, CLKA, CLKB, CEA, CEB, OCEA, OCEB, RESETA, RESETB;

    reg [18431:0] mem;
    integer k;
    initial begin
        DOA = 18'd0;
        DOB = 18'd0;
        mem[0*288 +: 288] = INIT_RAM_00;
        mem[1*288 +: 288] = INIT_RAM_01;
        mem[2*288 +: 288] = INIT_RAM_02;
        mem[3*288 +: 288] = INIT_RAM_03;
        mem[4*288 +: 288] = INIT_RAM_04;
        mem[5*288 +: 288] = INIT_RAM_05;
        mem[6*288 +: 288] = INIT_RAM_06;
        mem[7*288 +: 288] = INIT_RAM_07;
        mem[8*288 +: 288] = INIT_RAM_08;
        mem[9*288 +: 288] = INIT_RAM_09;
        mem[10*288 +: 288] = INIT_RAM_0A;
        mem[11*288 +: 288] = INIT_RAM_0B;
        mem[12*288 +: 288] = INIT_RAM_0C;
        mem[13*288 +: 288] = INIT_RAM_0D;
        mem[14*288 +: 288] = INIT_RAM_0E;
        mem[15*288 +: 288] = INIT_RAM_0F;
        mem[16*288 +: 288] = INIT_RAM_10;
        mem[17*288 +: 288] = INIT_RAM_11;
        mem[18*288 +: 288] = INIT_RAM_12;
        mem[19*288 +: 288] = INIT_RAM_13;
        mem[20*288 +: 288] = INIT_RAM_14;
        mem[21*288 +: 288] = INIT_RAM_15;
        mem[22*288 +: 288] = INIT_RAM_16;
        mem[23*288 +: 288] = INIT_RAM_17;
        mem[24*288 +: 288] = INIT_RAM_18;
        mem[25*288 +: 288] = INIT_RAM_19;
        mem[26*288 +: 288] = INIT_RAM_1A;
        mem[27*288 +: 288] = INIT_RAM_1B;
        mem[28*288 +: 288] = INIT_RAM_1C;
        mem[29*288 +: 288] = INIT_RAM_1D;
        mem[30*288 +: 288] = INIT_RAM_1E;
        mem[31*288 +: 288] = INIT_RAM_1F;
        mem[32*288 +: 288] = INIT_RAM_20;
        mem[33*288 +: 288] = INIT_RAM_21;
        mem[34*288 +: 288] = INIT_RAM_22;
        mem[35*288 +: 288] = INIT_RAM_23;
        mem[36*288 +: 288] = INIT_RAM_24;
        mem[37*288 +: 288] = INIT_RAM_25;
        mem[38*288 +: 288] = INIT_RAM_26;
        mem[39*288 +: 288] = INIT_RAM_27;
        mem[40*288 +: 288] = INIT_RAM_28;
        mem[41*288 +: 288] = INIT_RAM_29;
        mem[42*288 +: 288] = INIT_RAM_2A;
        mem[43*288 +: 288] = INIT_RAM_2B;
        mem[44*288 +: 288] = INIT_RAM_2C;
        mem[45*288 +: 288] = INIT_RAM_2D;
        mem[46*288 +: 288] = INIT_RAM_2E;
        mem[47*288 +: 288] = INIT_RAM_2F;
        mem[48*288 +: 288] = INIT_RAM_30;
        mem[49*288 +: 288] = INIT_RAM_31;
        mem[50*288 +: 288] = INIT_RAM_32;
        mem[51*288 +: 288] = INIT_RAM_33;
        mem[52*288 +: 288] = INIT_RAM_34;
        mem[53*288 +: 288] = INIT_RAM_35;
        mem[54*288 +: 288] = INIT_RAM_36;
        mem[55*288 +: 288] = INIT_RAM_37;
        mem[56*288 +: 288] = INIT_RAM_38;
        mem[57*288 +: 288] = INIT_RAM_39;
        mem[58*288 +: 288] = INIT_RAM_3A;
        mem[59*288 +: 288] = INIT_RAM_3B;
        mem[60*288 +: 288] = INIT_RAM_3C;
        mem[61*288 +: 288] = INIT_RAM_3D;
        mem[62*288 +: 288] = INIT_RAM_3E;
        mem[63*288 +: 288] = INIT_RAM_3F;
        // undefined initial bits are zero in the bitstream
        for (k = 0; k < 18432; k = k + 1) if (mem[k] === 1'bx) mem[k] = 1'b0;
        if (READ_MODE0 != 0 || READ_MODE1 != 0) $display("DPX9B: READ_MODE=1 is not modelled");
    end

    // one port's access: returns the word for DO, updates mem
    task automatic access(input integer width, input [1:0] wmode, input [13:0] ad,
                          input we, input [17:0] di, output [17:0] q);
        reg [17:0] old, nxt;
        integer b, base;
        reg [1:0] be;
        begin
            base = ((width == 9) ? ad[13:3] : ad[13:4]) * width;
            be   = (width == 9) ? 2'b01 : ad[1:0];
            old = 18'd0;
            for (b = 0; b < width; b = b + 1) old[b] = mem[base + b];
            nxt = old;
            q = old;
            if (we) begin
                for (b = 0; b < width / 9; b = b + 1)
                    if (be[b]) nxt[b*9 +: 9] = di[b*9 +: 9];
                for (b = 0; b < width; b = b + 1) mem[base + b] = nxt[b];
                if (wmode == 1) q = nxt;
                else if (wmode == 0) q = 18'hx;   // no_change: DO keeps its value
            end
        end
    endtask

    reg [17:0] qa, qb;
    // a collision: both ports on one word, at least one of them writing
    wire [10:0] wa = (BIT_WIDTH_0 == 9) ? ADA[13:3] : {1'b0, ADA[13:4]};
    wire [10:0] wb = (BIT_WIDTH_1 == 9) ? ADB[13:3] : {1'b0, ADB[13:4]};
    wire coll = CEA && CEB && BLKSELA == BLK_SEL_0 && BLKSELB == BLK_SEL_1
                && (WREA || WREB) && wa * BIT_WIDTH_0 == wb * BIT_WIDTH_1;
    reg        coll_q = 1'b0;
    reg [10:0] wa_q;
    always @(posedge CLKA) begin coll_q <= coll; wa_q <= wa; end
    always @(negedge CLKA)
        if (coll_q) for (k = 0; k < BIT_WIDTH_0; k = k + 1) mem[wa_q * BIT_WIDTH_0 + k] = 1'bx;
    always @(posedge CLKA)
        if (RESETA && RESET_MODE == "SYNC") DOA <= 18'd0;
        else if (CEA && BLKSELA == BLK_SEL_0) begin
            access(BIT_WIDTH_0, WRITE_MODE0, ADA, WREA, DIA, qa);
            if (!(WREA && WRITE_MODE0 == 0)) DOA <= qa;
        end
    always @(posedge CLKB)
        if (RESETB && RESET_MODE == "SYNC") DOB <= 18'd0;
        else if (CEB && BLKSELB == BLK_SEL_1) begin
            access(BIT_WIDTH_1, WRITE_MODE1, ADB, WREB, DIB, qb);
            if (!(WREB && WRITE_MODE1 == 0)) DOB <= qb;
        end
    always @(posedge RESETA) if (RESET_MODE == "ASYNC") DOA <= 18'd0;
    always @(posedge RESETB) if (RESET_MODE == "ASYNC") DOB <= 18'd0;
endmodule

// Bidirectional pad. Yosys' cells_sim.v has `assign I = IO`, so its O is
// never driven and every read of an inout pin (the SDRAM data bus) is z.
module IOBUF (O, IO, I, OEN);
  input  I, OEN;
  output O;
  inout  IO;
  assign IO = OEN ? 1'bz : I;
  assign O  = IO;
endmodule

// PLL: CLKOUT = CLKIN * (FBDIV_SEL + 1) / (IDIV_SEL + 1), edge-aligned with
// CLKIN every IDIV_SEL + 1 input cycles; LOCK rises after 16 input cycles.
// Only the static dividers and CLKOUT are modelled. Yosys' cells_sim.v
// declares rPLL as a black box.
`timescale 1ns/1ps
module rPLL (CLKOUT, CLKOUTP, CLKOUTD, CLKOUTD3, LOCK, CLKIN, CLKFB, FBDSEL, IDSEL,
             ODSEL, DUTYDA, PSDA, FDLY, RESET, RESET_P);
  input CLKIN, CLKFB, RESET, RESET_P;
  input [5:0] FBDSEL, IDSEL, ODSEL;
  input [3:0] PSDA, FDLY, DUTYDA;
  output reg CLKOUT = 1'b0;
  output reg LOCK = 1'b0;
  output CLKOUTP, CLKOUTD, CLKOUTD3;
  assign CLKOUTP = CLKOUT;
  assign CLKOUTD = 1'b0;
  assign CLKOUTD3 = 1'b0;
  parameter FCLKIN = "100.0";
  parameter DYN_IDIV_SEL = "false";
  parameter IDIV_SEL = 0;
  parameter DYN_FBDIV_SEL = "false";
  parameter FBDIV_SEL = 0;
  parameter DYN_ODIV_SEL = "false";
  parameter ODIV_SEL = 8;
  parameter PSDA_SEL = "0000";
  parameter DYN_DA_EN = "false";
  parameter DUTYDA_SEL = "1000";
  parameter CLKOUT_FT_DIR = 1'b1;
  parameter CLKOUTP_FT_DIR = 1'b1;
  parameter CLKOUT_DLY_STEP = 0;
  parameter CLKOUTP_DLY_STEP = 0;
  parameter CLKFB_SEL = "internal";
  parameter CLKOUT_BYPASS = "false";
  parameter CLKOUTP_BYPASS = "false";
  parameter CLKOUTD_BYPASS = "false";
  parameter DYN_SDIV_SEL = 2;
  parameter CLKOUTD_SRC = "CLKOUT";
  parameter CLKOUTD3_SRC = "CLKOUT";
  parameter DEVICE = "GW1N-1";

  realtime t_last, t_in, t_out;
  integer  k;
  initial begin
    @(posedge CLKIN) t_last = $realtime;
    @(posedge CLKIN) t_in = $realtime - t_last;
    t_out = t_in * (IDIV_SEL + 1) / (FBDIV_SEL + 1);
    repeat (14) @(posedge CLKIN);
    LOCK = 1'b1;
    forever begin
      for (k = 0; k <= FBDIV_SEL; k = k + 1) begin
        CLKOUT = 1'b1; #(t_out / 2);
        CLKOUT = 1'b0; #(t_out / 2);
      end
    end
  end
endmodule
