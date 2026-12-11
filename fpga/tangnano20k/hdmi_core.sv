// The HDMI bring-up design without its clock and I/O primitives (those are
// in hdmi_phy.sv), so that it simulates as it is: the picture of hdmi_video
// (fpga/hdmi.sv: 640x480 at 60 Hz, a test pattern or a 160x120 frame buffer
// shown four times enlarged) and a UART to write the frame buffer.
//
// Two clocks: `clk` (the UART, the frame buffer's write side) and `pclk`
// (the pixel clock, 25.2 MHz for 60 Hz). They need no relation.
//
// UART (8N1), one command at a time:
//   'P'               -> 'K'     ping
//   'M' + 1 byte      -> 'K'     bit 0: show the frame buffer (1) or the
//                                test pattern (0, the state after reset);
//                                bit 1: a byte of the frame buffer is a
//                                grey level (1) or a colour (0)
//   'F' + 19,200 bytes -> 'K'    the frame, rows from the top, a byte per
//                                pixel
// A command that stalls for RX_TIMEOUT cycles is dropped. A press of the
// button switches between pattern and frame buffer as 'M' bit 0 does.
module hdmi_core #(
    parameter int CLKS_PER_BIT = 9,
    parameter int RX_TIMEOUT   = 13_500_000,
    parameter int DEBOUNCE     = 270_000          // clk cycles the button must hold
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       pclk,
    input  logic       prst_n,
    input  logic       uart_rx,
    output logic       uart_tx,
    input  logic       btn,
    output logic [1:0] mode,           // as 'M' set it
    output logic       frame_tick,     // toggles once a frame (pclk)
    output logic [9:0] tmds_b,         // to send bit 0 first
    output logic [9:0] tmds_g,
    output logic [9:0] tmds_r
);
    localparam int FB_N = 160 * 120;

    // ---------------------------------------------------------------- UART
    logic [7:0] rx_data;
    logic       rx_valid, tx_valid, tx_ready;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk, .rst_n, .rx(uart_rx), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk, .rst_n, .data(8'h4B), .valid(tx_valid), .ready(tx_ready), .tx(uart_tx));

    logic        fb_we;
    logic [14:0] fb_wa, fb_n;         // fb_n: bytes of the frame received
    logic [7:0]  fb_wd;

    // the button: two flops, then a level that has held for DEBOUNCE cycles
    logic [1:0]  btn_s;
    logic        btn_lvl;
    logic [$clog2(DEBOUNCE+1)-1:0] btn_cnt;
    logic        btn_press;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            btn_s <= '0; btn_lvl <= 1'b0; btn_cnt <= '0; btn_press <= 1'b0;
        end else begin
            btn_s     <= {btn_s[0], btn};
            btn_press <= 1'b0;
            if (btn_s[1] == btn_lvl) btn_cnt <= '0;
            else if (btn_cnt == DEBOUNCE[$bits(btn_cnt)-1:0]) begin
                btn_lvl   <= btn_s[1];
                btn_cnt   <= '0;
                btn_press <= btn_s[1];
            end else btn_cnt <= btn_cnt + 1'b1;
        end
    end

    typedef enum logic [1:0] {S_IDLE, S_MODE, S_FRAME} state_t;
    state_t state;
    logic [$clog2(RX_TIMEOUT+1)-1:0] idle_cnt;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; mode <= '0; tx_valid <= 1'b0;
            fb_we <= 1'b0; fb_wa <= '0; fb_wd <= '0; fb_n <= '0; idle_cnt <= '0;
        end else begin
            if (tx_valid && tx_ready) tx_valid <= 1'b0;
            fb_we <= 1'b0;
            if (btn_press) mode[0] <= ~mode[0];
            if (state == S_IDLE || rx_valid) idle_cnt <= '0;
            else if (idle_cnt == RX_TIMEOUT[$bits(idle_cnt)-1:0]) state <= S_IDLE;
            else idle_cnt <= idle_cnt + 1'b1;
            if (rx_valid) begin
                case (state)
                    S_IDLE:
                        if (rx_data == "P") tx_valid <= 1'b1;
                        else if (rx_data == "M") state <= S_MODE;
                        else if (rx_data == "F") begin
                            state <= S_FRAME;
                            fb_n  <= '0;
                        end
                    S_MODE: begin
                        mode     <= rx_data[1:0];
                        tx_valid <= 1'b1;
                        state    <= S_IDLE;
                    end
                    S_FRAME: begin
                        fb_we <= 1'b1;
                        fb_wd <= rx_data;
                        fb_wa <= fb_n;
                        fb_n  <= fb_n + 1'b1;
                        if (fb_n == 15'(FB_N - 1)) begin
                            tx_valid <= 1'b1;
                            state    <= S_IDLE;
                        end
                    end
                    default: state <= S_IDLE;
                endcase
            end
        end
    end

    hdmi_video u_video (
        .wclk(clk), .fb_we, .fb_wa, .fb_wd, .mode,
        .pclk, .prst_n, .frame_tick, .tmds_b, .tmds_g, .tmds_r);
endmodule
