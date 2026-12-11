// fpga/tangnano20k/hdmi_core.sv under tb/hdmi_monitor.sv, which decodes its
// TMDS words and compares timing and pixels: the test pattern, then frames
// sent through the UART, shown as colours and as grey levels. Also checked:
// 'P', 'M', 'F', the button, and a frame that stalls.
`timescale 1ns/1ps
module tb_hdmi;
    localparam int CPB = 9, FB_N = 160 * 120, TMO = 3000, DEB = 50;

    logic clk = 0, pclk = 0;
    always #18.5185 clk  = ~clk;       // 27 MHz
    always #19.8413 pclk = ~pclk;      // 25.2 MHz, no relation to clk

    logic rst_n = 0, prst_n = 0, uart_rx = 1, btn = 0;
    wire  uart_tx, frame_tick;
    wire [1:0] mode;
    wire [9:0] tmds_b, tmds_g, tmds_r;
    hdmi_core #(.CLKS_PER_BIT(CPB), .RX_TIMEOUT(TMO), .DEBOUNCE(DEB)) dut (
        .clk, .rst_n, .pclk, .prst_n, .uart_rx, .uart_tx, .btn, .mode, .frame_tick,
        .tmds_b, .tmds_g, .tmds_r);

    hdmi_monitor mon (.pclk, .prst_n, .tmds_b, .tmds_g, .tmds_r, .sq_x(dut.u_video.sq_x));
    task automatic fail(input string msg);
        mon.fail(msg);
    endtask

    // ---------------------------------------------------------------- host
    logic [7:0] got [$];
    logic [7:0] rb;
    always begin
        @(negedge uart_tx);
        repeat (CPB + CPB / 2) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            rb[i] = uart_tx;
            repeat (CPB) @(posedge clk);
        end
        if (uart_tx === 1'b1) got.push_back(rb);
    end

    task automatic send(input logic [7:0] b);
        uart_rx = 0;
        repeat (CPB) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            uart_rx = b[i];
            repeat (CPB) @(posedge clk);
        end
        uart_rx = 1;
        repeat (CPB) @(posedge clk);
    endtask

    task automatic expect_k(input string what);
        int n = 0;
        while (got.size() == 0 && n < 400 * CPB) begin
            @(posedge clk); n++;
        end
        if (got.size() != 1 || got[0] !== "K")
            fail({what, ": no 'K'"});
        got.delete();
    endtask

    task automatic expect_nothing(input string what);
        repeat (400 * CPB) @(posedge clk);
        if (got.size() != 0) fail({what, ": an answer nobody asked for"});
        got.delete();
    endtask

    initial begin
        for (int i = 0; i < FB_N; i++) mon.fbm[i] = 8'($urandom);
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (3) @(posedge pclk);
        prst_n = 1;

        mon.watch(0, 2);
        if (!mon.locked) fail("no picture");

        send("P"); expect_k("ping");
        // a frame, then show it
        send("F");
        for (int i = 0; i < FB_N; i++) send(mon.fbm[i]);
        expect_k("frame");
        if (mode !== 2'b00) fail("mode changed by a frame");
        send("M"); send(8'h01); expect_k("mode 1");
        if (mode !== 2'b01) fail("mode is not 1");
        mon.watch(1, 2);

        // the button: a bounce does nothing, a press changes the mode
        btn = 1; repeat (DEB / 2) @(posedge clk); btn = 0;
        repeat (DEB * 3) @(posedge clk);
        if (mode !== 2'b01) fail("a bounce changed the mode");
        btn = 1; repeat (DEB * 3) @(posedge clk);
        if (mode !== 2'b00) fail("the button did not change the mode");
        btn = 0; repeat (DEB * 3) @(posedge clk);
        if (mode !== 2'b00) fail("releasing the button changed the mode");

        // the square at the right-hand end of its way
        wait (mon.ty == 10);
        @(posedge pclk); #1;
        dut.u_video.sq_x = 10'd622; mon.sq = 622;
        mon.watch(0, 3);

        // a frame that stalls is dropped; its bytes are in the buffer
        send("F");
        for (int i = 0; i < 10; i++) begin
            mon.fbm[i] = 8'(i * 23 + 5);
            send(mon.fbm[i]);
        end
        repeat (TMO + 10) @(posedge clk);
        expect_nothing("stalled frame");
        send("P"); expect_k("ping after a stalled frame");
        send("M"); send(8'h01); expect_k("mode 1 again");
        // a second frame, written over the first
        for (int i = 0; i < FB_N; i++) mon.fbm[i] = 8'($urandom);
        send("F");
        for (int i = 0; i < FB_N; i++) send(mon.fbm[i]);
        expect_k("second frame");
        mon.watch(1, 1);
        // the same bytes as grey levels; the button leaves that bit alone
        send("M"); send(8'h03); expect_k("mode 3");
        mon.watch(2, 1);
        btn = 1; repeat (DEB * 3) @(posedge clk);
        btn = 0; repeat (DEB * 3) @(posedge clk);
        if (mode !== 2'b10) fail("the button changed the grey bit");
        send("M"); send(8'h02); expect_k("mode 2");
        mon.watch(0, 1);
        send("M"); send(8'h00); expect_k("mode 0");
        mon.watch(0, 1);

        $display("frames watched: %0d, pixels compared: %0d, largest running disparity: %0d",
                 mon.frames, mon.pix_checked, mon.max_disp);
        if (mon.pix_checked != 11 * 640 * 480) fail("not the number of pixels expected");
        if (mon.max_disp > 12) fail("running disparity too large");
        if (mon.errors == 0) $display("RESULT: PASS");
        else             $display("RESULT: FAIL (%0d errors)", mon.errors);
        $finish;
    end

    initial begin
        #2s;
        $display("RESULT: FAIL (no end)");
        $finish;
    end
endmodule
