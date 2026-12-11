// Testbench for the Tang Mega 138K Pro design without its PLL and DDR3 IP:
// fpga/tangmega138k/core.sv with tb/ddr3_model.sv on the IP's user side. It
// plays the host on the UART.
//
//   before calibration  'S' answers 0, 'W' is ignored, a ping still works
//   weights             'W' and weights.hex -> 'K'
//   a stalled upload    is dropped, the link recovers; the weights are then
//                       sent again (the DDR3 holds half of them, shifted)
//   images (N of them)  class and every logit match the golden model; each
//                       is preceded by 'T' and its tok_pos (tokpos.hex)
//   cycle count         'C' is the busy LED's count; 'L' is less
//   clock               'H'
//   a stalled image     is dropped and the link recovers
//   the DDR3 model      has counted no protocol slip
//
// MEGA_TOP (define): the design under test is the board's top level,
// fpga/tangmega138k/top.sv, with tb/mega_ip_model.sv standing in for the PLL
// and the DDR3 IP (and a mega_cfg.vh on the include path with this file's
// clocks per bit and timeout); the LEDs are then the board's, active low,
// showing lock and calibration until a result, and the run ends with a press
// of the reset button.
//
// Compile with the network's directory on the include path. W_RING (define)
// is the weight ring in words (0: the wrapper's default), MREG=0 builds the
// accelerator without registered memory outputs.
//
//   +N=<count>   images to send (default 3)
//   +DDR3_SEED=, +DDR3_STALL=, +DDR3_LAT=   see tb/ddr3_model.sv
`timescale 1ns/1ps
module tb_mega_core;
    `include "net_params.vh"
    localparam int IN_WORDS = NET_IN_WORDS;
    localparam int N_OUT    = NET_N_OUT;
    localparam int WB       = NET_LANES;
    localparam int MAX_N    = 1024;
    localparam int CLK_HZ   = 100_000_000;
    localparam int CPB      = 8;
    localparam int TIMEOUT  = 4000;
`ifndef W_RING
`define W_RING 0
`endif
`ifndef W_ORG
`define W_ORG 0
`endif
`ifdef NO_MREG
    localparam bit MR = 1'b0;
`else
    localparam bit MR = 1'b1;
`endif

    logic rst_n = 1, uart_rx = 1;
    logic uart_tx;
    logic [5:0] led;       // as core.sv drives them: active high
    logic       d_calib;
    int         d_errors;
    longint     d_reads, d_writes;

`ifdef MEGA_TOP
    // the board's top level, with tb/mega_ip_model.sv for the PLL and the IP;
    // clk is its user clock, which times the UART and the busy LED
    logic clk50 = 0;
    always #10 clk50 = ~clk50;
    wire        clk = dut.clk_x1;
    wire [5:0]  led_n;
    wire [31:0] ddr_dq;
    wire [3:0]  ddr_dqs, ddr_dqs_n;
    top dut (.clk(clk50), .rst_n, .uart_rx, .uart_tx, .led(led_n),
             .ddr_addr(), .ddr_bank(), .ddr_cs(), .ddr_ras(), .ddr_cas(), .ddr_we(),
             .ddr_ck(), .ddr_ck_n(), .ddr_cke(), .ddr_odt(), .ddr_reset_n(), .ddr_dm(),
             .ddr_dq, .ddr_dqs, .ddr_dqs_n);
    // before a result the LEDs show the PLL's lock and the calibration
    logic status_ok = 1;
    always @(posedge clk) begin
        if (rst_n && !led_n[5] === 1'b0
            && (~led_n[1:0] !== {d_calib, dut.pll_lock} || ~led_n[3:2] !== 2'b00)) status_ok <= 0;
    end
    assign led      = led_n[5] === 1'b0 ? ~led_n : {1'b0, ~led_n[4], 4'd0};
    assign d_calib  = dut.init_calib_complete;
    assign d_errors = dut.u_ddr3.u_model.errors;
    assign d_reads  = dut.u_ddr3.u_model.reads;
    assign d_writes = dut.u_ddr3.u_model.writes;
`else
    logic clk = 0;
    always #5 clk = ~clk;
    logic         d_cmd_ready, d_cmd_en, d_wr_rdy, d_wr_en, d_wr_end;
    logic         d_rd_valid, d_rd_end;
    logic [2:0]   d_cmd;
    logic [28:0]  d_addr;
    logic [255:0] d_wr_data, d_rd_data;
    logic [31:0]  d_mask;

    mega_core #(.CLK_HZ(CLK_HZ), .CLKS_PER_BIT(CPB), .RX_TIMEOUT(TIMEOUT),
                .W_RING(`W_RING), .W_ORG(`W_ORG), .MEM_REG(MR)) dut (
        .clk, .rst_n, .uart_rx, .uart_tx, .led,
        .init_calib_complete(d_calib), .cmd_ready(d_cmd_ready), .cmd(d_cmd), .cmd_en(d_cmd_en),
        .addr(d_addr), .wr_data_rdy(d_wr_rdy), .wr_data(d_wr_data), .wr_data_en(d_wr_en),
        .wr_data_end(d_wr_end), .wr_data_mask(d_mask), .rd_data(d_rd_data),
        .rd_data_valid(d_rd_valid));
    // calibration takes long enough for the checks before it
    ddr3_model #(.INIT(3000)) u_ddr3 (
        .clk, .rst_n, .init_calib_complete(d_calib), .cmd_ready(d_cmd_ready), .cmd(d_cmd),
        .cmd_en(d_cmd_en), .addr(d_addr), .wr_data_rdy(d_wr_rdy), .wr_data(d_wr_data),
        .wr_data_en(d_wr_en), .wr_data_end(d_wr_end), .wr_data_mask(d_mask),
        .rd_data(d_rd_data), .rd_data_valid(d_rd_valid), .rd_data_end(d_rd_end),
        .burst(1'b0), .errors(d_errors), .reads(d_reads), .writes(d_writes));
`endif

    logic [8*WB-1:0] weights [0:NET_W_WORDS-1];
    logic [8*WB-1:0] images [0:MAX_N*IN_WORDS-1];
    logic [11:0] g_class  [0:MAX_N-1];
    logic [31:0] g_logits [0:MAX_N*N_OUT-1];
    logic [11:0] tokpos   [0:MAX_N-1];
    int n, errors = 0;

    // cycles with the busy LED lit, since the last clear
    int  busy_seen = 0;
    bit  busy_clear = 0;
    always @(posedge clk)
        if (busy_clear)          busy_seen <= 0;
        else if (led[4] === 1'b1) busy_seen <= busy_seen + 1;

    // ------------------------------------------------------------ host UART
    task automatic send_byte(input logic [7:0] b);
        uart_rx = 0;                      repeat (CPB) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            uart_rx = b[i];               repeat (CPB) @(posedge clk);
        end
        uart_rx = 1;                      repeat (CPB) @(posedge clk);
    endtask

    // waits up to `limit` clocks for a start bit; ok = 0 on timeout
    task automatic recv_byte(output logic [7:0] b, output logic ok, input int limit);
        int guard = 0;
        ok = 0; b = 8'hxx;
        while (uart_tx !== 1'b0 && guard < limit) begin @(posedge clk); guard++; end
        if (uart_tx === 1'b0) begin
            repeat (CPB + CPB / 2) @(posedge clk);        // middle of bit 0
            for (int i = 0; i < 8; i++) begin
                b[i] = uart_tx;           repeat (CPB) @(posedge clk);
            end
            ok = (uart_tx === 1'b1);                      // stop bit
        end
    endtask

    // one byte out, one byte back
    task automatic ask(input logic [7:0] c, input logic [7:0] want, input string what);
        logic [7:0] b; logic ok;
        fork
            send_byte(c);
            recv_byte(b, ok, 40 * CPB + 2000);
        join
        if (!ok || b !== want) begin
            $display("FAIL (%0s): '%0s' answered %0h ok=%0d, expected %0h", what, c, b, ok, want);
            errors++;
        end else $display("%0s: '%0s' -> %0h", what, c, b);
    endtask

    task automatic set_tokpos(input int idx);
        logic [7:0] b; logic ok;
        fork
            begin
                send_byte("T");
                send_byte(tokpos[idx][7:0]);
                send_byte({4'd0, tokpos[idx][11:8]});
            end
            recv_byte(b, ok, 80 * CPB + 2000);
        join
        if (!ok || b !== "K") begin
            $display("FAIL: 'T' %0d answered %0h ok=%0d", tokpos[idx], b, ok); errors++;
        end
    endtask

    task automatic classify(input int idx);
        logic [7:0] b, cls; logic ok;
        logic [31:0] lg;
        int bad = 0;
        set_tokpos(idx);
        send_byte("I");
        for (int w = 0; w < IN_WORDS; w++)
            for (int k = 0; k < WB; k++) send_byte(images[idx*IN_WORDS + w][k*8 +: 8]);
        recv_byte(cls, ok, 20000000);
        if (!ok) begin $display("FAIL: image %0d: no reply", idx); errors++; return; end
        for (int o = 0; o < N_OUT; o++) begin
            for (int k = 0; k < 4; k++) begin
                recv_byte(b, ok, 40 * CPB + 2000);
                if (!ok) bad++;
                lg[k*8 +: 8] = b;
            end
            if (lg !== g_logits[idx*N_OUT + o]) bad++;
        end
        if (cls !== g_class[idx][7:0] || bad != 0 || led[3:0] !== g_class[idx][3:0]
            || led[5] !== 1'b1) begin
            $display("FAIL: image %0d: class %0d (golden %0d), %0d bad logit bytes/values, LEDs %b",
                     idx, cls, g_class[idx], bad, led);
            errors++;
        end else $display("image %0d (tok_pos %0d): class %0d, %0d logits match",
                          idx, tokpos[idx], cls, N_OUT);
    endtask

    task automatic clear_busy();
        busy_clear = 1; @(posedge clk); #1 busy_clear = 0;
    endtask

    task automatic query(input logic [7:0] c, output logic [31:0] v, output int bad);
        logic [7:0] b; logic ok;
        bad = 0;
        fork
            send_byte(c);
            for (int k = 0; k < 4; k++) begin
                recv_byte(b, ok, 40 * CPB + 2000);
                if (!ok) bad++;
                v[k*8 +: 8] = b;
            end
        join
    endtask

    task automatic check_cycles(input string what);
        logic [31:0] c, l;
        int bad, bad_l;
        query("C", c, bad);
        query("L", l, bad_l);
        if (bad != 0 || c !== busy_seen || busy_seen == 0) begin
            $display("FAIL (%0s): cycle count %0d, busy LED lit %0d cycles", what, c, busy_seen);
            errors++;
        end else if (bad_l != 0 || l >= c || l == 0) begin
            $display("FAIL (%0s): %0d of %0d cycles waiting for a layer", what, l, c);
            errors++;
        end else $display("%0s: cycle count %0d matches the busy LED, %0d of them waiting for a layer",
                          what, c, l);
    endtask

    // words: how many of the weights to send before going silent
    task automatic upload_weights(input int words);
        logic [7:0] b; logic ok;
        send_byte("W");
        for (int w = 0; w < words; w++)
            for (int k = 0; k < WB; k++) send_byte(weights[w][k*8 +: 8]);
        recv_byte(b, ok, words == NET_W_WORDS ? 40 * CPB + 2000 : TIMEOUT + 2000);
        if (words == NET_W_WORDS) begin
            if (!ok || b !== "K") begin
                $display("FAIL: weight upload answered %0h ok=%0d", b, ok); errors++;
            end else $display("weights: %0d words uploaded to DDR3", NET_W_WORDS);
        end else if (ok) begin
            $display("FAIL: a stalled upload answered %0h", b); errors++;
        end
    endtask

    initial begin
        logic [31:0] c;
        int bad;
        if (!$value$plusargs("N=%d", n)) n = 3;
        $readmemh({NET_DIR, "/images.hex"}, images);
        $readmemh({NET_DIR, "/golden_class.hex"}, g_class);
        $readmemh({NET_DIR, "/golden_logits.hex"}, g_logits);
        $readmemh({NET_DIR, "/tokpos.hex"}, tokpos);
        $readmemh({NET_DIR, "/weights.hex"}, weights);

        // a reset with an edge: the top level has no clock while it is held
        #20 rst_n = 0;
        #53 rst_n = 1;
        repeat (200) @(posedge clk);

        // before the DDR3 is calibrated: 'W' is not a command yet, so its
        // byte is dropped and the next one is read as a command
        ask("S", 8'd0, "before calibration");
        send_byte("W");
        ask("P", "K", "after an ignored 'W'");
        while (!d_calib) @(posedge clk);
        repeat (10) @(posedge clk);
        ask("S", 8'd1, "after calibration");

        upload_weights(NET_W_WORDS);
        clear_busy();
        classify(0);
        check_cycles("image 0");

        // an upload that stops half way, then the whole of it again
        upload_weights(NET_W_WORDS / 2 + 1);
        ask("P", "K", "after a stalled upload");
        upload_weights(NET_W_WORDS);

        query("H", c, bad);
        if (bad != 0 || c !== CLK_HZ) begin
            $display("FAIL: clock query answered %0d, expected %0d", c, CLK_HZ); errors++;
        end else $display("clock query: %0d Hz", c);

        for (int i = 0; i < n; i++) begin
            clear_busy();
            classify(i);
            check_cycles($sformatf("image %0d", i));
        end

        // a command that stalls must be dropped, and the link must recover
        // (fewer bytes than an image has: some networks' inputs are one word)
        send_byte("I");
        repeat (IN_WORDS * WB > 10 ? 10 : IN_WORDS * WB - 1) send_byte(8'h5a);
        repeat (TIMEOUT + 100) @(posedge clk);
        ask("P", "K", "after a stalled image");
        // (a decoder's caches now hold the tokens of the run above: its next
        // token would not be image 0's, so only its link is checked)

        if (d_errors != 0) begin
            $display("FAIL: %0d DDR3 protocol errors", d_errors); errors++;
        end
`ifdef MEGA_TOP
        if (dut.u_ddr3.clk_bad) begin
            $display("FAIL: the IP's reference clock is not 100 MHz, or its memory clock ran while switched off"); errors++;
        end
        if (!status_ok) begin
            $display("FAIL: the LEDs did not show lock and calibration before a result"); errors++;
        end
        // the button resets the design: no result shown, and a new upload runs
        rst_n = 0; #200 rst_n = 1;
        repeat (200) @(posedge clk);
        if (led_n[5] !== 1'b1) begin $display("FAIL: a result is shown after reset"); errors++; end
        while (!d_calib) @(posedge clk);
        repeat (10) @(posedge clk);
        upload_weights(NET_W_WORDS);
        classify(0);
`endif
        $display("DDR3: %0d beats written, %0d read", d_writes, d_reads);

        if (errors == 0) $display("RESULT: PASS");
        else             $display("RESULT: FAIL");
        $finish;
    end
endmodule
