// The Tang Nano 20K's HDMI output: the clocks and pins for three TMDS words
// a pixel (hdmi_video in fpga/hdmi.sv makes them).
//
// The rPLL makes 126 MHz from the 27 MHz crystal (x 14 / 3), the bit clock
// of the three TMDS pairs; CLKDIV divides it by five for the pixel clock,
// 25.2 MHz, and an OSER10 per pair sends a 10-bit word per pixel clock, bit
// 0 first. The clock pair is a fourth serializer sending 5 ones and 5
// zeros, so that it leaves the chip as the data does. The pins are true
// LVDS outputs (TLVDS_OBUF; gowin_pack refuses ELVDS_OBUF on them).
module hdmi_phy (
    input  logic       clk_27m,
    input  logic       rst_n,          // the design's reset, any clock
    output logic       pclk,
    output logic       prst_n,         // rst_n released in pclk
    output logic       locked,
    input  logic [9:0] tmds_b,
    input  logic [9:0] tmds_g,
    input  logic [9:0] tmds_r,
    output logic       tmds_clk_p,
    output logic       tmds_clk_n,
    output logic [2:0] tmds_d_p,
    output logic [2:0] tmds_d_n
);
    logic clk_ser;
    clkgen #(.PLL(1'b1), .IDIV(2), .FBDIV(13), .ODIV(8)) u_pll (
        .clk_in(clk_27m), .clk(clk_ser), .locked);
    CLKDIV #(.DIV_MODE("5"), .GSREN("false")) u_div (
        .HCLKIN(clk_ser), .RESETN(locked), .CALIB(1'b0), .CLKOUT(pclk));

    logic [1:0] prst_s = '0;
    logic       arst_n;
    assign arst_n = rst_n & locked;
    assign prst_n = prst_s[1];
    always_ff @(posedge pclk or negedge arst_n)
        if (!arst_n) prst_s <= '0;
        else         prst_s <= {prst_s[0], 1'b1};

    logic [3:0][9:0] word;
    assign word = {10'b0000011111, tmds_r, tmds_g, tmds_b};

    logic [3:0] ser;
    generate for (genvar i = 0; i < 4; i++) begin : g_ser
        OSER10 #(.GSREN("false"), .LSREN("true")) u_ser (
            .D0(word[i][0]), .D1(word[i][1]), .D2(word[i][2]), .D3(word[i][3]),
            .D4(word[i][4]), .D5(word[i][5]), .D6(word[i][6]), .D7(word[i][7]),
            .D8(word[i][8]), .D9(word[i][9]),
            .FCLK(clk_ser), .PCLK(pclk), .RESET(~prst_n), .Q(ser[i]));
    end endgenerate
    TLVDS_OBUF u_ob0 (.I(ser[0]), .O(tmds_d_p[0]), .OB(tmds_d_n[0]));
    TLVDS_OBUF u_ob1 (.I(ser[1]), .O(tmds_d_p[1]), .OB(tmds_d_n[1]));
    TLVDS_OBUF u_ob2 (.I(ser[2]), .O(tmds_d_p[2]), .OB(tmds_d_n[2]));
    TLVDS_OBUF u_obc (.I(ser[3]), .O(tmds_clk_p),  .OB(tmds_clk_n));
endmodule
