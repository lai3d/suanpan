// fpga/tangnano20k/chip_board.sv with its UART in the hands of a program:
// tools/spi_host.py starts this simulation as its serial port (two named
// pipes), so the host program, its UART framing, the bridge and chip_top are
// tested together, as on the board. The simulation checks nothing.
// The network's net_params.vh must be on the include path. RTL only: Icarus
// stops with an internal error on the synthesized netlist of this design.
//   +CMD=<fifo>   requests, one a line:
//                   t <n> <n bytes in hex>   the bytes into uart_rx; answers
//                                            an empty line when they are in
//                   r <n>                    answers the next n bytes from
//                                            uart_tx, or as many as came
//                                            before RX_MS ms without one
//                   q                        the end
//   +RSP=<fifo>   the answers
//   +RX_MS=<n>    how long r waits for a byte, in ms (default 20)
`timescale 1ns/1ps
module tb_chip_board;
`ifndef CLK_MHZ
`define CLK_MHZ 54
`endif
    localparam int CLK_HZ = `CLK_MHZ * 1_000_000;
    localparam int CPB    = CLK_HZ / 3_000_000;

    logic clk = 0;
    always #(18.5 * 27 / `CLK_MHZ) clk = ~clk;
    wire  clk_in = clk;               // the PLL is off: the clock goes straight in

    logic       uart_rx = 1;
    wire        uart_tx;
    wire  [5:0] led;
    chip_board #(.CLK_HZ(CLK_HZ), .POR_BITS(4), .CLKS_PER_BIT(CPB), .RX_TIMEOUT(40000)) dut (
        .clk_27m(clk_in), .uart_rx, .uart_tx, .led);

    // what the board sends, as it comes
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

    int          cmd, rsp, n, k, rx_ms;
    logic [63:0] op;
    logic [7:0]  b;
    string       cmd_name, rsp_name;
    time         last;

    initial begin
        if (!$value$plusargs("CMD=%s", cmd_name) || !$value$plusargs("RSP=%s", rsp_name)) begin
            $display("tb_chip_board: +CMD and +RSP are needed (tools/spi_host.py gives them)");
            $finish;
        end
        if (!$value$plusargs("RX_MS=%d", rx_ms)) rx_ms = 20;
        if ($test$plusargs("VCD")) begin
            $dumpfile("build/tb_chip_board.vcd");
            $dumpvars(0, tb_chip_board);
        end
        cmd = $fopen(cmd_name, "r");
        rsp = $fopen(rsp_name, "w");
        if (cmd == 0 || rsp == 0) begin
            $display("tb_chip_board: cannot open the pipes");
            $finish;
        end
        repeat (100) @(posedge clk);
        forever begin
            k = $fscanf(cmd, "%s", op);
            if (k != 1) $finish;            // the program has gone
            case (op[7:0])
                "t": begin
                    k = $fscanf(cmd, "%d", n);
                    for (int i = 0; i < n; i++) begin
                        k = $fscanf(cmd, "%h", b);
                        send(b);
                    end
                    $fwrite(rsp, "\n");
                end
                "r": begin
                    k = $fscanf(cmd, "%d", n);
                    last = $time;
                    for (int i = 0; i < n; i++) begin
                        while (got.size() == 0 && $time - last < rx_ms * 1ms) @(posedge clk);
                        if (got.size() == 0) break;
                        $fwrite(rsp, "%02h", got.pop_front());
                        last = $time;
                    end
                    $fwrite(rsp, "\n");
                end
                default: $finish;
            endcase
            $fflush(rsp);
        end
    end
endmodule
