// fpga/tangnano20k/hdmi_phy.sv for simulation: a 25.2 MHz pixel clock from
// nowhere and its reset; no serializers, the pins stay at 0 (a testbench
// reads the TMDS words inside the design instead).
`timescale 1ns/1ps
module hdmi_phy (
    input  logic       clk_27m,
    input  logic       rst_n,
    output logic       pclk,
    output logic       prst_n,
    output logic       locked,
    input  logic [9:0] tmds_b,
    input  logic [9:0] tmds_g,
    input  logic [9:0] tmds_r,
    output logic       tmds_clk_p,
    output logic       tmds_clk_n,
    output logic [2:0] tmds_d_p,
    output logic [2:0] tmds_d_n
);
    initial pclk = 0;
    always #19.8413 pclk = ~pclk;
    assign locked = 1'b1;
    logic [1:0] prst_s = '0;
    assign prst_n = prst_s[1];
    always_ff @(posedge pclk or negedge rst_n)
        if (!rst_n) prst_s <= '0;
        else        prst_s <= {prst_s[0], 1'b1};
    assign tmds_clk_p = 1'b0;
    assign tmds_clk_n = 1'b0;
    assign tmds_d_p   = '0;
    assign tmds_d_n   = '0;
endmodule
