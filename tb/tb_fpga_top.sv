// Testbench for the Tang Nano 20K wrapper. It plays the host: it watches the
// LEDs and talks to the UART.
//
//   power-on        LEDs show the golden class of the demo image
//   ping            'P' -> 'K'
//   images over UART (N of them): class and every logit match the golden model;
//                   each is preceded by 'T' and its tok_pos (tokpos.hex), so
//                   a decoder with a KV cache runs its tokens in order. With
//                   SDRAM they start at image 0, otherwise at image 1 (image
//                   0 is the demo image, already run at power-on)
//   cycle count     'C' returns the busy cycles of the latest run, counted
//                   here from the busy LED; 'L' those of them spent waiting for
//                   weights from SDRAM (0 without SDRAM)
//   clock           'H' returns the clock frequency
//   stalled image   a truncated command is dropped and the link recovers
//   button          re-runs the demo image
//
// Compile with the network's directory on the include path (-Ibuild/cnn):
// net_params.vh says how big the images are and where the vectors live.
//
//   +N=<count>   images to send over UART (default 3; 1 in GATE mode)
//   +CPB=<n>     clocks per UART bit; must match the design under test
//
// CLK_MHZ (define, default 54) is the design's clock. In RTL simulation the
// testbench drives it straight into the crystal input with the PLL off; in
// GATE mode it drives 27 MHz and the netlist's PLL makes CLK_MHZ, which must
// then match the build (build.sh FREQ). Either way `clk` below runs at
// CLK_MHZ and times the UART and the busy LED.
//
// GATE: the synthesized netlist has no parameters, so it runs with the real
// power-on delay, baud rate and timeout. The stalled-image test is skipped
// there because the real timeout is millions of cycles.
//
// FLASH (compile with -DFLASH; the design must be built with FLASH = 1): the
// configuration flash, modelled by tb/spi_flash_model.sv, holds a header,
// the weights and FLASH_N images. The wrapper plays them at power-up ('W'
// and the weights with SDRAM, then image 0) and on each button press (the
// next image, wrapping); the testbench checks each reply on the UART and
// the LEDs, then that the UART still works. Without FLASH the flash reads
// as erased and the wrapper must ignore it.
//
// HDMI (compile with -DHDMI, and tb/hdmi_phy_model.sv for the board's clock
// and pins): tb/hdmi_monitor.sv decodes the picture from the start and
// checks its timing all through the run; at the end a frame is sent with
// 'F' and shown as grey levels and as colours with 'M', every pixel
// compared, and a frame that stalls is dropped. RTL only.
//
// SDRAM (compile with -DSDRAM; the design must be built with SDRAM = 1): the
// weights live in SDRAM, modelled by tb/sdram_model.sv. The testbench sends
// them with 'W' first and expects 'K'. There is no demo image, so the
// power-on and button checks are skipped.
`timescale 1ns/1ps
module tb_fpga_top;
    `include "net_params.vh"
    localparam int IN_WORDS = NET_IN_WORDS;
    localparam int N_OUT    = NET_N_OUT;
    localparam int WB       = NET_LANES;  // bytes in a memory word
    localparam int MAX_N    = 1024;

`ifndef CLK_MHZ
`define CLK_MHZ 54
`endif
    localparam int CLK_HZ = `CLK_MHZ * 1_000_000;
    logic clk = 0, btn = 0, uart_rx = 1;
    logic uart_tx;
    logic [5:0] led;
    always #(18.5 * 27 / `CLK_MHZ) clk = ~clk;
`ifdef GATE
    logic clk_in = 0;
    always #18.5 clk_in = ~clk_in;    // the crystal; the PLL makes clk
`else
    wire  clk_in = clk;
`endif

    wire        s_clk, s_cke, s_cs_n, s_cas_n, s_ras_n, s_we_n;
    wire [3:0]  s_dqm;
    wire [10:0] s_addr;
    wire [1:0]  s_ba;
    wire [31:0] s_dq;
`ifdef FLASH
    localparam bit USE_FLASH = 1'b1;
`else
    localparam bit USE_FLASH = 1'b0;
`endif
    localparam int FLASH_BASE = 24'h400000;
    localparam int FLASH_N    = 3;
    wire f_cs_n, f_sck, f_mosi, f_miso;
`ifdef SDRAM
    localparam bit USE_SDRAM = 1'b1;
`else
    localparam bit USE_SDRAM = 1'b0;
`endif

`ifndef W_RING
`define W_RING 0
`endif
    localparam int W_RING = `W_RING;      // weight ring words (SDRAM; 0: the default)
`ifdef GATE
    localparam int CPB_DEFAULT = CLK_HZ / 3_000_000;
    top dut (
`else
    localparam int CPB_DEFAULT = 8;
    localparam int TIMEOUT     = 4000;
    top #(.CLK_HZ(CLK_HZ), .POR_BITS(4), .CLKS_PER_BIT(CPB_DEFAULT), .RX_TIMEOUT(TIMEOUT),
          .SDRAM(USE_SDRAM), .SDRAM_INIT(200), .FLASH(1'b1), .W_RING(W_RING)) dut (
`endif
        .clk_27m(clk_in), .btn(btn), .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led),
        .O_sdram_clk(s_clk), .O_sdram_cke(s_cke), .O_sdram_cs_n(s_cs_n),
        .O_sdram_cas_n(s_cas_n), .O_sdram_ras_n(s_ras_n), .O_sdram_wen_n(s_we_n),
        .O_sdram_dqm(s_dqm), .O_sdram_addr(s_addr), .O_sdram_ba(s_ba),
        .IO_sdram_dq(s_dq),
`ifdef HDMI
        .tmds_clk_p(), .tmds_clk_n(), .tmds_d_p(), .tmds_d_n(),
`endif
        .flash_cs_n(f_cs_n), .flash_sck(f_sck), .flash_mosi(f_mosi), .flash_miso(f_miso));
`ifdef HDMI
    hdmi_monitor mon (.pclk(dut.pclk), .prst_n(dut.prst_n), .tmds_b(dut.tmds_b),
                      .tmds_g(dut.tmds_g), .tmds_r(dut.tmds_r), .sq_x(dut.u_video.sq_x));
`endif

    spi_flash_model #(.AW(23)) u_flash (.cs_n(f_cs_n), .sck(f_sck), .mosi(f_mosi), .miso(f_miso));

    // 2^16 words: twice the weight words of any network this board runs
    sdram_model #(.MEM_AW(16)) u_mem (
        .clk(s_clk), .cke(s_cke), .cs_n(s_cs_n), .ras_n(s_ras_n), .cas_n(s_cas_n),
        .we_n(s_we_n), .addr(s_addr), .ba(s_ba), .dqm(s_dqm), .dq(s_dq));
    logic [8*WB-1:0] weights [0:NET_W_WORDS-1];

    logic [8*WB-1:0] images [0:MAX_N*IN_WORDS-1];
    logic [11:0] g_class  [0:MAX_N-1];
    logic [31:0] g_logits [0:MAX_N*N_OUT-1];
    logic [11:0] tokpos   [0:MAX_N-1];
    int cpb, n, errors = 0;

    // cycles with the busy LED (led[4], active low) lit, since the last clear
    int  busy_seen = 0;
    bit  busy_clear = 0;
    always @(posedge clk)
        if (busy_clear)         busy_seen <= 0;
        else if (led[4] === 1'b0) busy_seen <= busy_seen + 1;

    // ------------------------------------------------------------ host UART
    task automatic send_byte(input logic [7:0] b);
        uart_rx = 0;                      repeat (cpb) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            uart_rx = b[i];               repeat (cpb) @(posedge clk);
        end
        uart_rx = 1;                      repeat (cpb) @(posedge clk);
    endtask

    // waits up to `limit` clocks for a start bit; ok = 0 on timeout
    task automatic recv_byte(output logic [7:0] b, output logic ok, input int limit);
        int guard = 0;
        ok = 0; b = 8'hxx;
        while (uart_tx !== 1'b0 && guard < limit) begin @(posedge clk); guard++; end
        if (uart_tx === 1'b0) begin
            repeat (cpb + cpb / 2) @(posedge clk);        // middle of bit 0
            for (int i = 0; i < 8; i++) begin
                b[i] = uart_tx;           repeat (cpb) @(posedge clk);
            end
            ok = (uart_tx === 1'b1);                      // stop bit
        end
    endtask

    task automatic ping(input string what);
        logic [7:0] b; logic ok;
        fork
            send_byte("P");
            recv_byte(b, ok, 40 * cpb + 2000);
        join
        if (!ok || b !== "K") begin
            $display("FAIL (%0s): ping answered %0h ok=%0d", what, b, ok); errors++;
        end else $display("%0s: ping ok", what);
    endtask

    // a command answered with 'K'
    task automatic expect_k(input string what);
        logic [7:0] b;
        logic       ok;
        recv_byte(b, ok, 400 * cpb);
        if (!ok || b !== "K") begin
            $display("FAIL (%s): no 'K' (%02x)", what, b); errors++;
        end
    endtask

    task automatic set_tokpos(input int idx);
        logic [7:0] b; logic ok;
        fork
            begin
                send_byte("T");
                send_byte(tokpos[idx][7:0]);
                send_byte({4'd0, tokpos[idx][11:8]});
            end
            recv_byte(b, ok, 80 * cpb + 2000);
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
        check_reply(idx, "over UART");
    endtask

    // the class byte and the logits of image idx, and the LEDs
    task automatic check_reply(input int idx, input string how);
        logic [7:0] b, cls; logic ok;
        logic [31:0] lg;
        int bad = 0;
        recv_byte(cls, ok, 6000000);
        if (!ok) begin $display("FAIL: image %0d %0s: no reply", idx, how); errors++; return; end
        for (int o = 0; o < N_OUT; o++) begin
            for (int k = 0; k < 4; k++) begin
                recv_byte(b, ok, 40 * cpb + 2000);
                if (!ok) bad++;
                lg[k*8 +: 8] = b;
            end
            if (lg !== g_logits[idx*N_OUT + o]) bad++;
        end
        if (cls !== g_class[idx][7:0] || bad != 0 || ~led[3:0] !== g_class[idx][3:0]) begin
            $display("FAIL: image %0d: class %0d (golden %0d), %0d bad logit bytes/values, LEDs %0d",
                     idx, cls, g_class[idx], bad, ~led[3:0]);
            errors++;
        end else $display("image %0d %0s (tok_pos %0d): class %0d, %0d logits match",
                          idx, how, tokpos[idx], cls, N_OUT);
    endtask

    task automatic clear_busy();
        busy_clear = 1; @(posedge clk); #1 busy_clear = 0;
    endtask

    task automatic query(input logic [7:0] cmd, output logic [31:0] c, output int bad);
        logic [7:0] b; logic ok;
        bad = 0;
        fork
            send_byte(cmd);
            for (int k = 0; k < 4; k++) begin
                recv_byte(b, ok, 40 * cpb + 2000);
                if (!ok) bad++;
                c[k*8 +: 8] = b;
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
        end else if (bad_l != 0 || l >= c || (USE_SDRAM ? l == 0 : l != 0)) begin
            $display("FAIL (%0s): %0d of %0d cycles waiting for weights", what, l, c);
            errors++;
        end else $display("%0s: cycle count %0d matches the busy LED, %0d of them waiting for weights",
                          what, c, l);
    endtask

    task automatic check_clock();
        logic [7:0] b; logic ok;
        logic [31:0] c;
        int bad = 0;
        fork
            send_byte("H");
            for (int k = 0; k < 4; k++) begin
                recv_byte(b, ok, 40 * cpb + 2000);
                if (!ok) bad++;
                c[k*8 +: 8] = b;
            end
        join
        if (bad != 0 || c !== CLK_HZ) begin
            $display("FAIL: clock query answered %0d, expected %0d", c, CLK_HZ); errors++;
        end else $display("clock query: %0d Hz", c);
    endtask

    task automatic upload_weights();
        logic [7:0] b; logic ok;
        send_byte("W");
        for (int w = 0; w < NET_W_WORDS; w++)
            for (int k = 0; k < WB; k++) send_byte(weights[w][k*8 +: 8]);
        recv_byte(b, ok, 40 * cpb + 2000);
        if (!ok || b !== "K") begin
            $display("FAIL: weight upload answered %0h ok=%0d", b, ok); errors++;
        end else $display("weights: %0d words uploaded to SDRAM", NET_W_WORDS);
    endtask

    task automatic wait_result(input string what);
        int guard = 0;
        while (led[5] !== 1'b0 && guard < 2000000) begin @(posedge clk); guard++; end
        if (led[5] !== 1'b0) begin
            $display("FAIL (%0s): no result after %0d cycles", what, guard);
            errors++;
        end else if (~led[3:0] !== g_class[0][3:0]) begin
            $display("FAIL (%0s): LEDs show %0d, golden %0d", what, ~led[3:0], g_class[0]);
            errors++;
        end else begin
            $display("%0s: LEDs show %0d after %0d cycles (golden %0d)",
                     what, ~led[3:0], guard, g_class[0]);
        end
    endtask

    initial begin
        if (!$value$plusargs("CPB=%d", cpb)) cpb = CPB_DEFAULT;
`ifdef GATE
        if (!$value$plusargs("N=%d", n)) n = 1;
`else
        if (!$value$plusargs("N=%d", n)) n = 3;
`endif
        $readmemh({NET_DIR, "/images.hex"}, images);
        $readmemh({NET_DIR, "/golden_class.hex"}, g_class);
        $readmemh({NET_DIR, "/golden_logits.hex"}, g_logits);
        $readmemh({NET_DIR, "/tokpos.hex"}, tokpos);
        $readmemh({NET_DIR, "/weights.hex"}, weights);

        // the flash image: header, weights, images 0..FLASH_N-1
        if (USE_FLASH) begin
            int a;
            a = FLASH_BASE;
            for (int k = 0; k < 4; k++) begin u_flash.mem[a] = 8'("SPNF" >> (8*(3-k))); a++; end
            for (int k = 0; k < 4; k++) begin u_flash.mem[a] = 8'(NET_W_WORDS >> (8*k)); a++; end
            for (int k = 0; k < 2; k++) begin u_flash.mem[a] = 8'(IN_WORDS >> (8*k)); a++; end
            for (int k = 0; k < 2; k++) begin u_flash.mem[a] = 8'(FLASH_N >> (8*k)); a++; end
            for (int k = 0; k < 4; k++) begin u_flash.mem[a] = 8'(WB >> (8*k)); a++; end
            for (int w = 0; w < NET_W_WORDS; w++)
                for (int k = 0; k < WB; k++) begin u_flash.mem[a] = weights[w][k*8 +: 8]; a++; end
            for (int w = 0; w < FLASH_N * IN_WORDS; w++)
                for (int k = 0; k < WB; k++) begin u_flash.mem[a] = images[w][k*8 +: 8]; a++; end
        end

        if (USE_FLASH) begin
            logic [7:0] b; logic ok;
            // the power-on run from ROM (not with SDRAM), then the flash
            if (!USE_SDRAM) wait_result("power-on");
            if (USE_SDRAM) begin
                recv_byte(b, ok, 20000000);
                if (!ok || b !== "K") begin
                    $display("FAIL: weights from flash answered %0h ok=%0d", b, ok); errors++;
                end else $display("weights: %0d words played from flash into SDRAM", NET_W_WORDS);
            end
            clear_busy();
            check_reply(0, "from flash at power-up");
            check_cycles("image 0 from flash");
            // presses (any change away from the idle level) step through
            // the images and wrap; releases do nothing
            for (int p = 1; p <= FLASH_N; p++) begin
                btn = 1;
                clear_busy();
                check_reply(p % FLASH_N, $sformatf("from flash after press %0d", p));
                check_cycles($sformatf("press %0d", p));
                btn = 0;
                repeat (600000) @(posedge clk);   // the release passes the debouncer
                if (led[5] !== 1'b0 || uart_tx !== 1'b1) begin
                    $display("FAIL: release %0d started something", p); errors++;
                end
            end
            // 'N' over the UART does what a press does
            fork
                send_byte("N");
                check_reply(1, "from flash after 'N'");
            join
            ping("after the flash images");
            check_clock();
            clear_busy();
            classify(1);
            check_cycles("image 1 over UART after flash");
        end else if (USE_SDRAM) begin
            // reset, then the SDRAM's power-up wait ('W' is ignored until then)
`ifdef GATE
            repeat (120000) @(posedge clk);
`else
            repeat (1000) @(posedge clk);
`endif
            ping("after power-on");
            upload_weights();
        end else begin
            wait_result("power-on");
            ping("after power-on");
        end
        if (!USE_FLASH) check_clock();

        // images 1..n (image 0 is the one already in ROM), or 0..n-1 with
        // SDRAM, where there is no demo run
        for (int i = USE_SDRAM ? 0 : 1; i < (USE_SDRAM ? n : n + 1) && !USE_FLASH; i++) begin
            clear_busy();
            classify(i);
            check_cycles($sformatf("image %0d", i));
        end

`ifndef GATE
        // a command that stalls must be dropped, and the link must recover
        send_byte("I");
        repeat (10) send_byte(8'h5a);
        repeat (TIMEOUT + 100) @(posedge clk);
        ping("after stalled image");
        if (n > 0) classify(1);
`endif

        // button: long enough to pass the debouncer, expect the ROM image again
        if (!USE_SDRAM && !USE_FLASH) begin
            clear_busy();
            btn = 1;
            while (led[5] === 1'b0) @(posedge clk);
            wait_result("after button press");
            check_cycles("after button press");
        end
`ifdef HDMI
`ifndef GATE
        // the monitor: the test pattern first, as after reset
        mon.watch(0, 1);
        if (!mon.locked) begin
            $display("FAIL: no picture"); errors++;
        end
        for (int i = 0; i < mon.FB_N; i++) mon.fbm[i] = 8'($urandom);
        send_byte("F");
        for (int i = 0; i < mon.FB_N; i++) send_byte(mon.fbm[i]);
        expect_k("frame");
        send_byte("M"); send_byte(8'h03); expect_k("mode 3");
        mon.watch(2, 1);
        send_byte("M"); send_byte(8'h01); expect_k("mode 1");
        mon.watch(1, 1);
        // a frame that stalls is dropped, its bytes are in the buffer, and
        // an inference neither disturbs the picture nor is disturbed
        send_byte("F");
        for (int i = 0; i < 10; i++) begin
            mon.fbm[i] = 8'(i * 23 + 5);
            send_byte(mon.fbm[i]);
        end
        repeat (TIMEOUT + 100) @(posedge clk);
        ping("after a stalled frame");
        send_byte("M"); send_byte(8'h02); send_byte("M");
        repeat (TIMEOUT + 100) @(posedge clk);     // 'K', then a mode that stalls
        check_clock();        // four bytes: a 'K' would mean the mode took the command
        mon.check_pix = 0; mon.exp_mode = 0;
        if (n > 0 && !USE_FLASH) classify(USE_SDRAM ? 0 : 1);
        mon.watch(0, 1);
        send_byte("M"); send_byte(8'h01); expect_k("mode 1 again");
        mon.watch(1, 1);
        $display("HDMI: %0d frames watched, %0d pixels compared", mon.frames, mon.pix_checked);
        if (mon.pix_checked != 5 * 640 * 480) begin
            $display("FAIL: not the number of pixels expected"); errors++;
        end
        if (mon.errors != 0) begin
            $display("FAIL: %0d errors in the picture", mon.errors); errors++;
        end
`endif
`endif
        if (u_mem.errors != 0) begin
            $display("FAIL: %0d SDRAM protocol errors", u_mem.errors); errors++;
        end
        if (USE_SDRAM)
            $display("SDRAM: %0d writes, %0d reads, %0d refreshes",
                     u_mem.writes, u_mem.reads, u_mem.refreshes);

        if (errors == 0) $display("RESULT: PASS");
        else             $display("RESULT: FAIL");
        $finish;
    end
endmodule
