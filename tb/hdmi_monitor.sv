// A monitor's view of hdmi_video (fpga/hdmi.sv): the three TMDS words are
// decoded every pixel clock, by a decoder written from the DVI
// specification and not from the encoder, and compared with 640x480 timing
// (800 x 525 in all, sync positions and polarity) and, while `check_pix`,
// with the picture: the test pattern from a description of its own, or the
// frame buffer as the testbench says it is (`fbm`, `exp_mode`). Also
// checked: the control codes of the three channels agree, each byte is in
// the coding the specification picks, and the running disparity of each
// channel (`max_disp`, for the testbench to judge).
// `sq_x` is the design's position of the moving square when the monitor
// locks; from then on the monitor counts for itself (`sq`).
`timescale 1ns/1ps
module hdmi_monitor (
    input logic       pclk,
    input logic       prst_n,
    input logic [9:0] tmds_b,
    input logic [9:0] tmds_g,
    input logic [9:0] tmds_r,
    input logic [9:0] sq_x
);
    localparam int FB_N = 160 * 120;
    int errors = 0;
    task automatic fail(input string msg);
        errors++;
        if (errors <= 20) $display("FAIL at %0t: %s", $time, msg);
    endtask

    // {control, c[1:0], d[7:0]}
    function automatic logic [10:0] dec(input logic [9:0] q);
        logic [7:0] m, d;
        case (q)
            10'b1101010100: return {1'b1, 2'b00, 8'h00};
            10'b0010101011: return {1'b1, 2'b01, 8'h00};
            10'b0101010100: return {1'b1, 2'b10, 8'h00};
            10'b1010101011: return {1'b1, 2'b11, 8'h00};
            default: begin
                m    = q[9] ? ~q[7:0] : q[7:0];
                d[0] = m[0];
                for (int i = 1; i < 8; i++)
                    d[i] = q[8] ? m[i] ^ m[i-1] : ~(m[i] ^ m[i-1]);
                return {1'b0, 2'b00, d};
            end
        endcase
    endfunction

    // The specification's choice between the two codings of a byte: XNOR
    // (bit 8 = 0) for more than four ones, or four and bit 0 = 0. Either
    // decodes, so the decoded picture does not show which was sent.
    function automatic bit coding_ok(input logic [9:0] q, input logic [7:0] d);
        int n = 0;
        for (int i = 0; i < 8; i++) n += int'(d[i]);
        return q[8] == !(n > 4 || (n == 4 && !d[0]));
    endfunction

    function automatic int balance(input logic [9:0] q);
        balance = 0;
        for (int i = 0; i < 10; i++) balance += q[i] ? 1 : -1;
    endfunction

    logic [23:0] bars [8] = '{24'hFFFFFF, 24'hFFFF00, 24'h00FFFF, 24'h00FF00,
                              24'hFF00FF, 24'hFF0000, 24'h0000FF, 24'h000000};
    function automatic logic [23:0] pattern(input int x, input int y, input int sq);
        if (x == 0 || x == 639 || y == 0 || y == 479) return 24'hFFFFFF;
        if (y < 360) return bars[x / 80];
        if (y >= 400 && y < 416 && x >= sq && x < sq + 16) return 24'hFFFFFF;
        return {3{8'(x % 256)}};
    endfunction

    bit   locked = 0, seen_vs = 0, check_pix = 0;
    int   exp_mode = 0;                // 0 pattern, 1 colour bytes, 2 grey bytes
    logic [7:0] fbm [FB_N];            // what the frame buffer should hold
    function automatic logic [23:0] fbpix(input int x, input int y);
        logic [7:0] p;
        p = fbm[(y / 4) * 160 + x / 4];
        if (exp_mode == 2) return {3{p}};
        // each field scaled to 0..255, rounded to nearest
        return {8'((int'(p[7:5]) * 255 + 3) / 7), 8'((int'(p[4:2]) * 255 + 3) / 7),
                8'(int'(p[1:0]) * 85)};
    endfunction

    int   tx = 0, ty = 0, sq = 0, frames = 0, pix_checked = 0, max_disp = 0;
    int   disp [3];
    logic [10:0] db, dg, dr;
    logic [23:0] want, have;
    always @(negedge pclk) if (prst_n) begin
        db = dec(tmds_b); dg = dec(tmds_g); dr = dec(tmds_r);
        if (db[10] != dg[10] || db[10] != dr[10]) fail("channels disagree on blanking");
        if (dg[10] && dg[9:8] != 2'b00 || dr[10] && dr[9:8] != 2'b00)
            fail("control bits on green or red");
        if (db[10]) begin
            disp[0] = 0; disp[1] = 0; disp[2] = 0;
        end else begin
            if (!coding_ok(tmds_b, db[7:0]) || !coding_ok(tmds_g, dg[7:0]) ||
                !coding_ok(tmds_r, dr[7:0])) fail("a byte in the coding with more transitions");
            disp[0] += balance(tmds_b); disp[1] += balance(tmds_g); disp[2] += balance(tmds_r);
            for (int i = 0; i < 3; i++) begin
                if (disp[i] > max_disp)  max_disp = disp[i];
                if (-disp[i] > max_disp) max_disp = -disp[i];
            end
        end
        if (!locked) begin
            if (db[10] && !db[9]) seen_vs = 1;
            if (seen_vs && !db[10]) begin
                locked = 1; tx = 0; ty = 0; sq = int'(sq_x);
            end
        end
        if (locked) begin
            if (!db[10] != (tx < 640 && ty < 480))
                fail($sformatf("data enable wrong at (%0d, %0d)", tx, ty));
            else if (db[10]) begin
                if (db[8] != !(tx >= 656 && tx < 752))
                    fail($sformatf("hsync wrong at (%0d, %0d)", tx, ty));
                if (db[9] != !(ty >= 490 && ty < 492))
                    fail($sformatf("vsync wrong at (%0d, %0d)", tx, ty));
            end else if (check_pix) begin
                want = exp_mode != 0 ? fbpix(tx, ty) : pattern(tx, ty, sq);
                have = {dr[7:0], dg[7:0], db[7:0]};
                pix_checked++;
                if (have !== want)
                    fail($sformatf("pixel (%0d, %0d) is %06x, expected %06x", tx, ty, have, want));
            end
            if (tx == 799) begin
                tx = 0;
                if (ty == 524) begin
                    ty = 0; frames++;
                    sq = sq == 623 ? 0 : sq + 1;
                end else ty++;
            end else tx++;
        end
    end

    // whole frames from the next frame start on, pixels compared
    task automatic watch(input int m, input int n);
        int f0;
        check_pix = 0;
        f0 = frames;
        wait (frames == f0 + 1);       // a mode change has settled by then
        exp_mode = m; check_pix = 1;
        wait (frames == f0 + 1 + n);
        check_pix = 0;
    endtask
endmodule
