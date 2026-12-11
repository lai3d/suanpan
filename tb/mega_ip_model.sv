// Stand-ins for the two vendor pieces of fpga/tangmega138k/top.sv, so that
// the top level itself can be simulated: Gowin's DDR3 Memory Interface IP
// (its port list as top.sv connects it; inside, tb/ddr3_model.sv on a user
// clock of a quarter of the memory clock) and the PLL (mega_clkgen: 100 and
// 400 MHz, lock after LOCK_NS). The memory's pins stay undriven: nothing
// about the PHY is modelled. The IP model holds pll_stop low for a while
// after reset and sets clk_bad if the memory clock runs meanwhile, or if its
// reference clock is not 100 MHz.
`timescale 1ns/1ps
module mega_clkgen #(
    parameter int LOCK_NS = 500
) (
    input  logic clk_in,
    input  logic rst,
    input  logic en_mem,
    output logic clk100,
    output logic clk_mem,
    output logic lock
);
    logic c100 = 0, c400 = 0;
    always #5    c100 = ~c100;
    always #1.25 c400 = ~c400;
    initial lock = 0;
    always @(posedge rst or posedge clk_in) begin
        if (rst) lock <= 0;
        else if ($realtime > LOCK_NS) lock <= 1;
    end
    assign clk100  = c100 & lock;
    assign clk_mem = c400 & lock & en_mem;
endmodule

module DDR3_Memory_Interface_Top #(
    parameter int INIT = 3000
) (
    input  logic         memory_clk,
    output logic         pll_stop,
    input  logic         clk,
    input  logic         rst_n,
    output logic         cmd_ready,
    input  logic [2:0]   cmd,
    input  logic         cmd_en,
    input  logic [28:0]  addr,
    output logic         wr_data_rdy,
    input  logic [255:0] wr_data,
    input  logic         wr_data_en,
    input  logic         wr_data_end,
    input  logic [31:0]  wr_data_mask,
    output logic [255:0] rd_data,
    output logic         rd_data_valid,
    output logic         rd_data_end,
    input  logic         sr_req,
    input  logic         ref_req,
    output logic         sr_ack,
    output logic         ref_ack,
    output logic         init_calib_complete,
    output logic         clk_out,
    input  logic         pll_lock,
    input  logic         burst,
    output logic         ddr_rst,
    output logic [14:0]  O_ddr_addr,
    output logic [2:0]   O_ddr_ba,
    output logic         O_ddr_cs_n,
    output logic         O_ddr_ras_n,
    output logic         O_ddr_cas_n,
    output logic         O_ddr_we_n,
    output logic         O_ddr_clk,
    output logic         O_ddr_clk_n,
    output logic         O_ddr_cke,
    output logic         O_ddr_odt,
    output logic         O_ddr_reset_n,
    output logic [3:0]   O_ddr_dqm,
    inout  wire  [31:0]  IO_ddr_dq,
    inout  wire  [3:0]   IO_ddr_dqs,
    inout  wire  [3:0]   IO_ddr_dqs_n
);
    // the memory clock's enable: off for 16 reference clocks after lock
    logic [4:0] en_cnt = '0;
    always @(posedge clk or negedge rst_n)
        if (!rst_n || !pll_lock) en_cnt <= '0;
        else if (!en_cnt[4])     en_cnt <= en_cnt + 1'b1;
    assign pll_stop = en_cnt[4];

    // what top.sv must get right about the clocks: no memory clock while it
    // is switched off, and a 100 MHz reference
    bit      clk_bad = 0;
    realtime t_ref = 0;
    always @(posedge memory_clk) if (!pll_stop) clk_bad = 1;
    always @(posedge clk) begin
        if (t_ref != 0 && ($realtime - t_ref < 9.9 || $realtime - t_ref > 10.1)) clk_bad = 1;
        t_ref = $realtime;
    end

    logic [1:0] div = '0;
    always @(posedge memory_clk) div <= div + 1'b1;
    assign clk_out = div[1];

    int     errors;
    longint reads, writes;
    ddr3_model #(.INIT(INIT)) u_model (
        .clk(clk_out), .rst_n(rst_n & pll_lock), .init_calib_complete, .cmd_ready, .cmd, .cmd_en,
        .addr, .wr_data_rdy, .wr_data, .wr_data_en, .wr_data_end, .wr_data_mask,
        .rd_data, .rd_data_valid, .rd_data_end, .burst, .errors, .reads, .writes);

    assign sr_ack = 1'b0;
    assign ref_ack = 1'b0;
    assign ddr_rst = ~rst_n;
    assign O_ddr_addr = '0;      assign O_ddr_ba = '0;
    assign O_ddr_cs_n = 1'b1;    assign O_ddr_ras_n = 1'b1;
    assign O_ddr_cas_n = 1'b1;   assign O_ddr_we_n = 1'b1;
    assign O_ddr_clk = memory_clk; assign O_ddr_clk_n = ~memory_clk;
    assign O_ddr_cke = 1'b0;     assign O_ddr_odt = 1'b0;
    assign O_ddr_reset_n = rst_n; assign O_ddr_dqm = '0;
    // sr_req, ref_req: unused
endmodule
