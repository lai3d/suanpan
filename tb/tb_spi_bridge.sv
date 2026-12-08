// chip_top with its SPI pins in the hands of a program: tools/spi_host.py
// starts this simulation and talks to it through two named pipes, so the
// host program that will drive a chip is the one that is tested here. The
// simulation does what it is told and checks nothing; the program does.
// The network's net_params.vh must be on the include path.
//   +CMD=<fifo>     requests, one a line:
//                     x <n> <n bytes in hex>   one command: cs_n low, the
//                                              bytes, cs_n high; answers the
//                                              n bytes read
//                     b                        answers the busy pin
//                     c                        answers the clk cycles busy
//                                              was high since the last c
//                     w <n>                    n clk periods pass
//                     r                        a reset
//                     q                        the end
//   +RSP=<fifo>     the answers, one a line
//   +SPI_HALF=<n>   half an SPI clock period in clk periods (default 4)
`timescale 1ns/1ps
module tb_spi_bridge;
`include "net_params.vh"
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic sclk = 0, cs_n = 1, mosi = 0;
    logic miso, busy;

    chip_top #(.P(NET_LANES)) dut (.clk, .rst_n, .sclk, .cs_n, .mosi, .miso, .busy);

    longint busy_cycles = 0;
    always @(posedge clk) if (busy === 1'b1) busy_cycles <= busy_cycles + 1;

    int          cmd, rsp, half, n, got;
    time         hp;
    logic [63:0] op;
    logic [7:0]  b, r;
    string       cmd_name, rsp_name;

    task automatic reset;
        rst_n = 0;
        repeat (4) @(posedge clk);
        rst_n <= 1;
        repeat (4) @(posedge clk);
        #3;                         // the host's edges are not the chip's
    endtask

    initial begin
        if (!$value$plusargs("CMD=%s", cmd_name) || !$value$plusargs("RSP=%s", rsp_name)) begin
            $display("tb_spi_bridge: +CMD and +RSP are needed (tools/spi_host.py gives them)");
            $finish;
        end
        if (!$value$plusargs("SPI_HALF=%d", half)) half = 4;
        hp = half * 10ns;
        if ($test$plusargs("VCD")) begin
            $dumpfile("build/tb_spi_bridge.vcd");
            $dumpvars(0, tb_spi_bridge);
        end
        cmd = $fopen(cmd_name, "r");
        rsp = $fopen(rsp_name, "w");
        if (cmd == 0 || rsp == 0) begin
            $display("tb_spi_bridge: cannot open the pipes");
            $finish;
        end
        reset();
        forever begin
            got = $fscanf(cmd, "%s", op);
            if (got != 1) $finish;          // the program has gone
            case (op[7:0])
                "x": begin
                    got = $fscanf(cmd, "%d", n);
                    cs_n = 0;
                    #hp;
                    for (int i = 0; i < n; i++) begin
                        got = $fscanf(cmd, "%h", b);
                        for (int k = 7; k >= 0; k--) begin
                            mosi = b[k];
                            #hp sclk = 1;
                            r[k] = miso;
                            #hp sclk = 0;
                        end
                        $fwrite(rsp, "%02h", r);
                    end
                    #hp cs_n = 1;
                    #(4 * hp);
                    $fwrite(rsp, "\n");
                end
                "b": $fwrite(rsp, "%0d\n", busy === 1'b1);
                "c": begin
                    $fwrite(rsp, "%0d\n", busy_cycles);
                    busy_cycles = 0;
                end
                "w": begin
                    got = $fscanf(cmd, "%d", n);
                    #(n * 10ns);
                    $fwrite(rsp, "\n");
                end
                "r": begin
                    reset();
                    $fwrite(rsp, "\n");
                end
                default: $finish;
            endcase
            $fflush(rsp);
        end
    end
endmodule
