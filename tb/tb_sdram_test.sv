// Testbench for fpga/tangnano20k/sdram_test.sv with the SDRAM model: the
// pattern test passes at the nominal read latency (in half cycles: 4 at
// 27 MHz, 5 at 54 MHz), fails a whole cycle earlier or later (so the test can
// tell), and the model sees no protocol error.
`timescale 1ns/1ps
module tb_sdram_test;
    localparam int CPB = 8;
`ifndef CLK_MHZ
`define CLK_MHZ 54
`endif
    logic clk = 0, uart_rx = 1;
    logic uart_tx;
    logic [5:0] led;
    always #(18.5 * 27 / `CLK_MHZ) clk = ~clk;   // the design's clock, PLL off

    wire        s_clk, s_cke, s_cs_n, s_cas_n, s_ras_n, s_we_n;
    wire [3:0]  s_dqm;
    wire [10:0] s_addr;
    wire [1:0]  s_ba;
    wire [31:0] s_dq;

    sdram_test #(.CLK_HZ(`CLK_MHZ * 1_000_000), .CLKS_PER_BIT(CPB), .INIT_WAIT(200)) dut (
        .clk_27m(clk), .uart_rx, .uart_tx, .led,
        .O_sdram_clk(s_clk), .O_sdram_cke(s_cke), .O_sdram_cs_n(s_cs_n),
        .O_sdram_cas_n(s_cas_n), .O_sdram_ras_n(s_ras_n), .O_sdram_wen_n(s_we_n),
        .O_sdram_dqm(s_dqm), .O_sdram_addr(s_addr), .O_sdram_ba(s_ba), .IO_sdram_dq(s_dq));

    sdram_model #(.MEM_AW(21)) u_mem (
        .clk(s_clk), .cke(s_cke), .cs_n(s_cs_n), .ras_n(s_ras_n), .cas_n(s_cas_n),
        .we_n(s_we_n), .addr(s_addr), .ba(s_ba), .dqm(s_dqm), .dq(s_dq));

    int fails = 0;
    localparam int LAT = `CLK_MHZ > 40 ? 5 : 4;

    task automatic send_byte(input logic [7:0] b);
        uart_rx = 0;                      repeat (CPB) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            uart_rx = b[i];               repeat (CPB) @(posedge clk);
        end
        uart_rx = 1;                      repeat (CPB) @(posedge clk);
    endtask

    task automatic recv_byte(output logic [7:0] b);
        while (uart_tx !== 1'b0) @(posedge clk);
        repeat (CPB + CPB / 2) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            b[i] = uart_tx;               repeat (CPB) @(posedge clk);
        end
    endtask

    task automatic run(input logic [7:0] seed, input logic [7:0] lat, input logic [7:0] n,
                       input bit expect_pass);
        logic [7:0]  b;
        logic [31:0] w [0:3];
        send_byte("T"); send_byte(seed); send_byte(lat); send_byte(n);
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 4; k++) begin recv_byte(b); w[i][k*8 +: 8] = b; end
        $display("lat %0d, 2^%0d words: %0d errors (first at %h: got %h, expected %h)",
                 lat, n, w[0], w[1], w[2], w[3]);
        if ((w[0] == 0) != expect_pass) begin
            $display("FAIL: expected %0s", expect_pass ? "no errors" : "errors");
            fails++;
        end
    endtask

    initial begin
        wait (led[1] === 1'b0);           // SDRAM initialized
        run(8'h11, LAT, 12, 1);
        run(8'h22, LAT - 2, 8, 0);
        run(8'h33, LAT + 2, 8, 0);
        run(8'h44, LAT, 12, 1);           // new seed: a stale pattern cannot pass
        if (u_mem.errors != 0) begin
            $display("FAIL: %0d SDRAM protocol errors", u_mem.errors); fails++;
        end
        $display("clock %0d MHz; model: %0d writes, %0d reads, %0d refreshes",
                 `CLK_MHZ, u_mem.writes, u_mem.reads, u_mem.refreshes);
        if (fails == 0) $display("RESULT: PASS");
        else            $display("RESULT: FAIL");
        $finish;
    end
endmodule
