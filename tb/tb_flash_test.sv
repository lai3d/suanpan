// Testbench for fpga/tangnano20k/flash_test.sv with the SPI flash model:
// the JEDEC ID comes back, and reads at several addresses and lengths
// (longer than the FIFO, so the reader is stopped and restarted) return the
// model's bytes.
`timescale 1ns/1ps
module tb_flash_test;
`ifndef CLK_MHZ
`define CLK_MHZ 54
`endif
    localparam int CPB = 8;
    logic clk = 0, uart_rx = 1;
    logic uart_tx;
    logic [5:0] led;
    wire  cs_n, sck, mosi, miso;
    always #(18.5 * 27 / `CLK_MHZ) clk = ~clk;

    flash_test #(.CLK_HZ(`CLK_MHZ * 1_000_000), .CLKS_PER_BIT(CPB)) dut (
        .clk_27m(clk), .uart_rx, .uart_tx, .led,
        .flash_cs_n(cs_n), .flash_sck(sck), .flash_mosi(mosi), .flash_miso(miso));
    spi_flash_model #(.AW(16)) u_mem (.cs_n, .sck, .mosi, .miso);

    int fails = 0;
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

    task automatic read(input int a, input int n);
        logic [7:0] b; int bad = 0;
        fork
            begin
                send_byte("R"); send_byte(a[23:16]); send_byte(a[15:8]); send_byte(a[7:0]);
                send_byte(n[15:8]); send_byte(n[7:0]);
            end
            for (int i = 0; i < n; i++) begin
                recv_byte(b);
                if (b !== u_mem.mem[(a + i) & 16'hffff]) bad++;
            end
        join
        $display("read %0d bytes at %h: %0d wrong", n, a, bad);
        if (bad) fails++;
    endtask

    initial begin
        logic [7:0] b; logic [23:0] id;
        for (int i = 0; i < 65536; i++) u_mem.mem[i] = 8'(i * 7 + (i >> 8) * 13 + 1);
        wait (led[0] === 1'b0);
        fork
            send_byte("J");
            for (int k = 0; k < 3; k++) begin recv_byte(b); id = {id[15:0], b}; end
        join
        $display("JEDEC ID %h", id);
        if (id !== u_mem.JEDEC) fails++;
        read(0, 5);
        read(24'h1234, 100);
        read(24'hfff0, 40);           // wraps in the model
        if (u_mem.errors) fails++;
        if (fails == 0) $display("RESULT: PASS");
        else            $display("RESULT: FAIL");
        $finish;
    end
endmodule
