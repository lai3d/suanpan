// HDMI bring-up for the Tang Nano 20K: hdmi_core.sv (a test pattern or a
// frame buffer written through the UART; see there for the protocol and
// fpga/hdmi.sv for the picture) with the board's clocks and outputs
// (hdmi_phy.sv). The UART and the frame buffer's write side run on the
// crystal (3 Mbaud = 9 clocks a bit).
//
// LEDs (active low): led[0] the PLL has locked, led[1] changes every 32
// frames (about a second there and back: the pixel clock runs), led[2] the
// frame buffer is shown, led[3] its bytes are grey levels.
module hdmi_test #(
    parameter int CLK_HZ       = 27_000_000,
    parameter int CLKS_PER_BIT = CLK_HZ / 3_000_000
) (
    input  logic       clk_27m,
    input  logic       btn,
    input  logic       uart_rx,
    output logic       uart_tx,
    output logic [5:0] led,
    output logic       tmds_clk_p,
    output logic       tmds_clk_n,
    output logic [2:0] tmds_d_p,
    output logic [2:0] tmds_d_n
);
    // reset: a count on the crystal
    logic [15:0] por = '0;
    logic        rst_n;
    assign rst_n = por[15];
    always_ff @(posedge clk_27m)
        if (!rst_n) por <= por + 1'b1;

    logic       pclk, prst_n, pll_locked, frame_tick;
    logic [1:0] mode;
    logic [9:0] tmds_b, tmds_g, tmds_r;
    hdmi_core #(.CLKS_PER_BIT(CLKS_PER_BIT), .RX_TIMEOUT(CLK_HZ / 2),
                .DEBOUNCE(CLK_HZ / 100)) u_core (
        .clk(clk_27m), .rst_n, .pclk, .prst_n, .uart_rx, .uart_tx, .btn,
        .mode, .frame_tick, .tmds_b, .tmds_g, .tmds_r);
    hdmi_phy u_phy (
        .clk_27m, .rst_n, .pclk, .prst_n, .locked(pll_locked),
        .tmds_b, .tmds_g, .tmds_r, .tmds_clk_p, .tmds_clk_n, .tmds_d_p, .tmds_d_n);

    logic [4:0] fcnt = '0;
    logic       tick_q = 1'b0;
    always_ff @(posedge pclk) begin
        tick_q <= frame_tick;
        if (tick_q != frame_tick) fcnt <= fcnt + 1'b1;
    end
    assign led = ~{2'b00, mode[1], mode[0], fcnt[4], pll_locked};
endmodule
