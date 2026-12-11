// DVI video over an HDMI connector (DVI signalling only: no data islands,
// so no audio and no InfoFrames; monitors accept it on their HDMI inputs):
// the TMDS encoder for one channel, and hdmi_video, a picture.
//
// tmds_enc: // One 8-bit value in, one 10-bit word out a clock later, to be sent bit 0
// first. With `de` low the word is the control code for `c` instead (the
// blue channel carries {vsync, hsync} there, the others 0).
module tmds_enc (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] d,
    input  logic       de,
    input  logic [1:0] c,
    output logic [9:0] q
);
    function automatic logic [3:0] ones8(input logic [7:0] v);
        ones8 = '0;
        for (int i = 0; i < 8; i++) ones8 = ones8 + {3'b0, v[i]};
    endfunction

    // Stage 1: at most four transitions in the eight bits.
    function automatic logic [8:0] stage1(input logic [7:0] v);
        logic [3:0] n1;
        logic       use_xnor;
        n1        = ones8(v);
        use_xnor  = (n1 > 4'd4) || (n1 == 4'd4 && !v[0]);
        stage1[0] = v[0];
        for (int i = 1; i < 8; i++)
            stage1[i] = use_xnor ? ~(stage1[i-1] ^ v[i]) : (stage1[i-1] ^ v[i]);
        stage1[8] = ~use_xnor;
    endfunction
    logic [8:0] qm;
    assign qm = stage1(d);

    // Stage 2: invert the word when that brings the running count of ones
    // minus zeros (cnt) back towards zero.
    logic signed [4:0] bal;       // ones minus zeros in qm[7:0]: -8..8, even
    logic signed [4:0] cnt;
    assign bal = $signed({ones8(qm[7:0]), 1'b0}) - 5'sd8;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q   <= 10'b1101010100;
            cnt <= '0;
        end else if (!de) begin
            case (c)
                2'b00: q <= 10'b1101010100;
                2'b01: q <= 10'b0010101011;
                2'b10: q <= 10'b0101010100;
                2'b11: q <= 10'b1010101011;
            endcase
            cnt <= '0;
        end else if (cnt == 5'sd0 || bal == 5'sd0) begin
            q   <= {~qm[8], qm[8], qm[8] ? qm[7:0] : ~qm[7:0]};
            cnt <= qm[8] ? cnt + bal : cnt - bal;
        end else if ((cnt > 5'sd0) == (bal > 5'sd0)) begin
            q   <= {1'b1, qm[8], ~qm[7:0]};
            cnt <= cnt + (qm[8] ? 5'sd2 : 5'sd0) - bal;
        end else begin
            q   <= {1'b0, qm[8], qm[7:0]};
            cnt <= cnt - (qm[8] ? 5'sd0 : 5'sd2) + bal;
        end
    end
endmodule

// 640x480 at 60 Hz (a 25.2 MHz pixel clock): a test pattern, or a frame
// buffer of 160x120 bytes shown four times enlarged. The buffer is written
// on a clock of its own, `wclk`, which needs no relation to `pclk`; `mode`
// is on that clock too:
//   mode[0]  show the frame buffer (1) or the test pattern (0)
//   mode[1]  a byte of the buffer is a grey level (1), or a colour, red in
//            bits 7:5, green 4:2, blue 1:0 (0)
// Out come the three TMDS words of every pixel clock, to send bit 0 first.
//
// The test pattern: a white line one pixel wide around the whole picture
// (all four must be visible on the monitor), eight colour bars (white,
// yellow, cyan, green, magenta, red, blue, black) down to line 359, below
// them a grey ramp repeating every 256 pixels, and on the ramp a white
// square 16 pixels wide that moves one pixel to the right per frame.
module hdmi_video (
    input  logic        wclk,
    input  logic        fb_we,
    input  logic [14:0] fb_wa,         // row * 160 + column
    input  logic [7:0]  fb_wd,
    input  logic [1:0]  mode,
    input  logic        pclk,
    input  logic        prst_n,
    output logic        frame_tick,    // toggles once a frame
    output logic [9:0]  tmds_b,
    output logic [9:0]  tmds_g,
    output logic [9:0]  tmds_r
);
    localparam int FB_N = 160 * 120;
    // 800 x 525 in all, both syncs active low
    localparam int H_ACT = 640, H_FP = 16, H_SYNC = 96, H_TOT = 800;
    localparam int V_ACT = 480, V_FP = 10, V_SYNC = 2,  V_TOT = 525;

    logic [7:0] fb [0:FB_N-1];
    always_ff @(posedge wclk)
        if (fb_we) fb[fb_wa] <= fb_wd;

    logic [1:0] mode_s, mode_p;        // two flops into the pixel clock
    always_ff @(posedge pclk or negedge prst_n)
        if (!prst_n) {mode_p, mode_s} <= '0;
        else         {mode_p, mode_s} <= {mode_s, mode};

    logic [9:0] hc, vc;
    logic [9:0] sq_x;                  // left edge of the moving square
    always_ff @(posedge pclk or negedge prst_n) begin
        if (!prst_n) begin
            hc <= '0; vc <= '0; sq_x <= '0; frame_tick <= 1'b0;
        end else if (hc == 10'(H_TOT - 1)) begin
            hc <= '0;
            if (vc == 10'(V_TOT - 1)) begin
                vc         <= '0;
                frame_tick <= ~frame_tick;
                sq_x       <= sq_x == 10'(H_ACT - 17) ? 10'd0 : sq_x + 1'b1;
            end else vc <= vc + 1'b1;
        end else hc <= hc + 1'b1;
    end

    // the test pattern at (x, y)
    function automatic logic [23:0] pattern(input logic [9:0] x, input logic [9:0] y,
                                            input logic [9:0] sq);
        logic [2:0] bar;
        bar = 3'd0;
        for (int i = 1; i < 8; i++)
            if (x >= 10'(i * 80)) bar = 3'(i);
        if (x == 10'd0 || x == 10'(H_ACT - 1) || y == 10'd0 || y == 10'(V_ACT - 1))
            pattern = 24'hFFFFFF;
        else if (y < 10'd360)
            pattern = {{8{~bar[1]}}, {8{~bar[2]}}, {8{~bar[0]}}};
        else if (y >= 10'd400 && y < 10'd416 && x >= sq && x < sq + 10'd16)
            pattern = 24'hFFFFFF;
        else
            pattern = {3{x[7:0]}};
    endfunction
    logic [23:0] pat;                  // {r, g, b}
    assign pat = pattern(hc, vc, sq_x);

    // One clock from (hc, vc) to the pixel: the frame buffer's read register.
    logic [14:0] fb_ra;
    logic [7:0]  fb_q;
    assign fb_ra = 15'(vc[8:2]) * 15'd160 + 15'(hc[9:2]);
    always_ff @(posedge pclk) fb_q <= fb[fb_ra];

    logic        de, hs, vs;
    logic [23:0] pat_q;
    always_ff @(posedge pclk or negedge prst_n) begin
        if (!prst_n) begin
            de <= 1'b0; hs <= 1'b1; vs <= 1'b1; pat_q <= '0;
        end else begin
            de    <= hc < 10'(H_ACT) && vc < 10'(V_ACT);
            hs    <= !(hc >= 10'(H_ACT + H_FP) && hc < 10'(H_ACT + H_FP + H_SYNC));
            vs    <= !(vc >= 10'(V_ACT + V_FP) && vc < 10'(V_ACT + V_FP + V_SYNC));
            pat_q <= pat;
        end
    end

    logic [23:0] rgb;
    always_comb begin
        if (!mode_p[0])     rgb = pat_q;
        else if (mode_p[1]) rgb = {3{fb_q}};
        else                rgb = {fb_q[7:5], fb_q[7:5], fb_q[7:6],
                                   fb_q[4:2], fb_q[4:2], fb_q[4:3],
                                   {4{fb_q[1:0]}}};
    end

    tmds_enc u_b (.clk(pclk), .rst_n(prst_n), .d(rgb[7:0]),   .de, .c({vs, hs}), .q(tmds_b));
    tmds_enc u_g (.clk(pclk), .rst_n(prst_n), .d(rgb[15:8]),  .de, .c(2'b00),    .q(tmds_g));
    tmds_enc u_r (.clk(pclk), .rst_n(prst_n), .d(rgb[23:16]), .de, .c(2'b00),    .q(tmds_r));
endmodule
