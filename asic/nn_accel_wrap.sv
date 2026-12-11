// nn_accel put back together from the logic block that goes through physical
// design (nn_accel_logic, written by asic/prep.sh, or its netlist after place
// and route) and the memories it was separated from. Same name, ports and
// memory instance names as rtl/nn_accel.sv, so that tb/tb_nn_accel.sv runs
// on it unchanged: `make asic-sim`. The logic block has no parameters; it is
// built for the defaults of nn_accel, which are the testbench's too.
module nn_accel #(
    parameter int P          = 8,
    parameter int W_AW       = 14,
    parameter int A_AW       = 11,
    parameter int B_AW       = 12,
    parameter int MAX_LAYERS = 64,
    parameter int ACT_TABLES = 8,
    parameter bit MEM_REG    = 1'b0, // the testbench names it; must be 0
    parameter bit WR_REG     = 1'b0  // likewise
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                cfg_we,
    input  logic [$clog2(MAX_LAYERS)-1:0] cfg_addr,
    input  logic [319:0]        cfg_data,
    input  logic                in_we,
    input  logic [A_AW-1:0]     in_addr,
    input  logic [P*8-1:0]      in_data,
    output logic                wl_wait,
    output logic [$clog2(MAX_LAYERS):0] wl_layer,
    output logic [19:0]         wl_base,
    input  logic                wl_ready,
    input  logic [W_AW-1:0]     wl_off,
    input  logic [19:0]         wl_have,
    output logic [19:0]         wl_free,
    input  logic                w_we,
    input  logic [W_AW-1:0]     w_waddr,
    input  logic [P*8-1:0]      w_wdata,
    input  logic [2:0]          ld_sel,
    input  logic                start,
    input  logic [11:0]         tok_pos,
    input  logic [$clog2(MAX_LAYERS):0] num_layers,
    output logic                busy,
    output logic                done,
    output logic [11:0]         class_idx,
    output logic                logit_valid,
    output logic [11:0]         logit_idx,
    output logic signed [31:0]  logit_data
);
    localparam int LW    = $clog2(MAX_LAYERS);
    localparam int AT_AW = $clog2(ACT_TABLES * 256);

    logic [LW-1:0]    cfg_a;
    logic [319:0]     cfg_q;
    logic [W_AW-1:0]  w_a;
    logic [P*8-1:0]   w_q;
    logic [B_AW-1:0]  b_a;
    logic [53:0]      b_q;
    logic [AT_AW-1:0] act_a;
    logic [7:0]       act_q;
    logic [A_AW-1:0]  ba_a, bb_a, bc_a, bd_a;
    logic [P-1:0]     ba_be, bb_be, bc_be, bd_be;
    logic             ba_we, bb_we, bc_we, bd_we;
    logic [P*8-1:0]   ba_d, bb_d, bc_d, bd_d, ba_q, bb_q, bc_q, bd_q;

    nn_accel_logic u_logic (
        .clk, .rst_n, .cfg_we, .cfg_addr, .cfg_data, .in_we, .in_addr, .in_data,
        .wl_wait, .wl_layer, .wl_base, .wl_ready, .wl_off, .wl_have, .wl_free,
        .w_we, .w_waddr, .w_wdata, .ld_sel,
        .start, .tok_pos, .num_layers, .busy, .done, .class_idx,
        .logit_valid, .logit_idx, .logit_data,
        .u_cfg__addr(cfg_a), .u_cfg__rdata(cfg_q),
        .u_wmem__addr(w_a), .u_wmem__rdata(w_q),
        .u_bmem__addr(b_a), .u_bmem__rdata(b_q),
        .u_act__addr(act_a), .u_act__rdata(act_q),
        .u_bufa__addr(ba_a), .u_bufa__be(ba_be), .u_bufa__we(ba_we), .u_bufa__wdata(ba_d), .u_bufa__rdata(ba_q),
        .u_bufb__addr(bb_a), .u_bufb__be(bb_be), .u_bufb__we(bb_we), .u_bufb__wdata(bb_d), .u_bufb__rdata(bb_q),
        .u_bufc__addr(bc_a), .u_bufc__be(bc_be), .u_bufc__we(bc_we), .u_bufc__wdata(bc_d), .u_bufc__rdata(bc_q),
        .u_bufd__addr(bd_a), .u_bufd__be(bd_be), .u_bufd__we(bd_we), .u_bufd__wdata(bd_d), .u_bufd__rdata(bd_q)
    );

    // the write side of the layer table, and the constants of the three
    // memories the logic only reads, are what asic/prep.sh removed
    sram_sp #(.DW(320), .AW(LW), .DEPTH(MAX_LAYERS)) u_cfg (
        .clk, .we(cfg_we), .be(1'b1), .addr(cfg_a), .wdata(cfg_data), .rdata(cfg_q));
    generate if (1) begin : g_wm
        sram_sp #(.DW(P*8), .AW(W_AW)) u_wmem (
            .clk, .we(1'b0), .be(1'b1), .addr(w_a), .wdata('0), .rdata(w_q));
    end endgenerate
    sram_sp #(.DW(54), .AW(B_AW)) u_bmem (
        .clk, .we(1'b0), .be(1'b1), .addr(b_a), .wdata('0), .rdata(b_q));
    generate if (1) begin : g_act
        sram_sp #(.DW(8), .AW(AT_AW)) u_act (
            .clk, .we(1'b0), .be(1'b1), .addr(act_a), .wdata('0), .rdata(act_q));
    end endgenerate
    sram_sp #(.DW(P*8), .AW(A_AW), .NBE(P)) u_bufa (
        .clk, .we(ba_we), .be(ba_be), .addr(ba_a), .wdata(ba_d), .rdata(ba_q));
    sram_sp #(.DW(P*8), .AW(A_AW), .NBE(P)) u_bufb (
        .clk, .we(bb_we), .be(bb_be), .addr(bb_a), .wdata(bb_d), .rdata(bb_q));
    sram_sp #(.DW(P*8), .AW(A_AW), .NBE(P)) u_bufc (
        .clk, .we(bc_we), .be(bc_be), .addr(bc_a), .wdata(bc_d), .rdata(bc_q));
    sram_sp #(.DW(P*8), .AW(A_AW), .NBE(P)) u_bufd (
        .clk, .we(bd_we), .be(bd_be), .addr(bd_a), .wdata(bd_d), .rdata(bd_q));

    initial if (MEM_REG) $fatal(1, "nn_accel_wrap: the logic block is built without MEM_REG");
    initial if (WR_REG) $fatal(1, "nn_accel_wrap: the logic block is built without WR_REG");
endmodule
