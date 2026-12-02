// SDRAM bring-up test for the Tang Nano 20K: writes a pseudo-random pattern
// to the embedded SDRAM, reads it back and reports the mismatches.
//
// UART (8N1, same rate as the main design):
//   'P'                             -> 'K'
//   'T' seed lat n                  -> errors, first bad address, data read,
//                                      data expected (4 x uint32, little-endian)
//       seed  pattern seed, so that a stale pattern from an earlier run
//             cannot pass
//       lat   read sampling latency for fpga/sdram.sv, in half cycles
//             (nominal RD_LAT: 4 at 27 MHz, 5 at 54 MHz)
//       n     test the first 2^n words (n <= 21: the whole device)
//
// LEDs (active low): led[0] test running, led[1] SDRAM initialized,
// led[2] last test passed, led[3] last test failed.
module sdram_test #(
    parameter int CLK_HZ       = 27_000_000,
    parameter bit PLL          = 1'b0,      // see clkgen.sv
    parameter int PLL_IDIV     = 0,
    parameter int PLL_FBDIV    = 1,
    parameter int PLL_ODIV     = 16,
    parameter int CLKS_PER_BIT = CLK_HZ / 3_000_000,
    parameter int INIT_WAIT    = CLK_HZ / 2500,
    parameter int RD_LAT       = CLK_HZ > 40_000_000 ? 5 : 4
) (
    input  logic        clk_27m,
    input  logic        uart_rx,
    output logic        uart_tx,
    output logic [5:0]  led,

    output logic        O_sdram_clk,
    output logic        O_sdram_cke,
    output logic        O_sdram_cs_n,
    output logic        O_sdram_cas_n,
    output logic        O_sdram_ras_n,
    output logic        O_sdram_wen_n,
    output logic [3:0]  O_sdram_dqm,
    output logic [10:0] O_sdram_addr,
    output logic [1:0]  O_sdram_ba,
    inout  wire  [31:0] IO_sdram_dq
);
    logic clk, pll_locked;
    clkgen #(.PLL(PLL), .IDIV(PLL_IDIV), .FBDIV(PLL_FBDIV), .ODIV(PLL_ODIV)) u_clk (
        .clk_in(clk_27m), .clk, .locked(pll_locked));

    logic [15:0] por = '0;
    logic        rst_n;
    assign rst_n = por[15];
    always_ff @(posedge clk)
        if (!pll_locked) por <= '0;
        else if (!rst_n) por <= por + 1'b1;

    logic [7:0] rx_data, tx_data;
    logic       rx_valid, tx_valid, tx_ready;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk, .rst_n, .rx(uart_rx), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk, .rst_n, .data(tx_data), .valid(tx_valid), .ready(tx_ready), .tx(uart_tx));

    logic        req_valid, req_ready, req_we, rd_valid, init_done;
    logic [20:0] req_addr;
    logic [31:0] req_wdata, rd_data;
    logic [3:0]  lat;

    sdram #(.INIT_WAIT(INIT_WAIT), .REFRESH_INT(CLK_HZ / 1_000_000 * 14)) u_sdram (
        .clk, .rst_n, .rd_lat(lat),
        .req_valid, .req_ready, .req_we, .req_addr, .req_wdata,
        .rd_valid, .rd_data, .init_done,
        .sdram_clk(O_sdram_clk), .sdram_cke(O_sdram_cke), .sdram_cs_n(O_sdram_cs_n),
        .sdram_ras_n(O_sdram_ras_n), .sdram_cas_n(O_sdram_cas_n), .sdram_we_n(O_sdram_wen_n),
        .sdram_addr(O_sdram_addr), .sdram_ba(O_sdram_ba), .sdram_dqm(O_sdram_dqm),
        .sdram_dq(IO_sdram_dq));

    // pattern: xorshift32 of the address mixed with the seed
    function automatic logic [31:0] pattern(input logic [20:0] a, input logic [7:0] s);
        logic [31:0] x;
        x = {s, 3'b101, a} ^ 32'h9e37_79b9;
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        pattern = x;
    endfunction

    typedef enum logic [2:0] {T_IDLE, T_ARGS, T_WRITE, T_READ, T_REPLY, T_PONG} state_t;
    state_t      state;
    logic [1:0]  argn;
    logic [7:0]  seed;
    logic [4:0]  nlog;
    logic [21:0] issue, got;      // requests issued, read replies checked
    logic [21:0] total;
    logic [31:0] errors, bad_addr, bad_got, bad_exp;
    logic [3:0]  rcnt;
    logic        passed, failed;

    assign total     = 22'd1 << nlog;
    assign req_valid = (state == T_WRITE || state == T_READ) && issue != total && init_done;
    assign req_we    = (state == T_WRITE);
    assign req_addr  = issue[20:0];
    assign req_wdata = pattern(issue[20:0], seed);

    logic [31:0] rword;
    always_comb begin
        case (rcnt[3:2])
            2'd0:    rword = errors;
            2'd1:    rword = bad_addr;
            2'd2:    rword = bad_got;
            default: rword = bad_exp;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= T_IDLE; argn <= '0; seed <= '0; nlog <= '0; lat <= 4'(RD_LAT);
            issue <= '0; got <= '0; errors <= '0;
            bad_addr <= '0; bad_got <= '0; bad_exp <= '0;
            rcnt <= '0; tx_valid <= 1'b0; tx_data <= '0;
            passed <= 1'b0; failed <= 1'b0;
        end else begin
            tx_valid <= 1'b0;
            case (state)
                T_IDLE: if (rx_valid) begin
                    if (rx_data == "P") state <= T_PONG;
                    else if (rx_data == "T") begin argn <= '0; state <= T_ARGS; end
                end
                T_PONG: if (tx_ready && !tx_valid) begin
                    tx_data <= "K"; tx_valid <= 1'b1; state <= T_IDLE;
                end
                T_ARGS: if (rx_valid) begin
                    argn <= argn + 2'd1;
                    case (argn)
                        2'd0: seed <= rx_data;
                        2'd1: lat  <= rx_data[3:0];
                        default: begin
                            nlog   <= (rx_data > 8'd21) ? 5'd21 : rx_data[4:0];
                            issue  <= '0; got <= '0; errors <= '0;
                            bad_addr <= '0; bad_got <= '0; bad_exp <= '0;
                            passed <= 1'b0; failed <= 1'b0;
                            state  <= T_WRITE;
                        end
                    endcase
                end
                T_WRITE: begin
                    if (req_valid && req_ready) issue <= issue + 1'b1;
                    if (issue == total) begin issue <= '0; state <= T_READ; end
                end
                T_READ: begin
                    if (req_valid && req_ready) issue <= issue + 1'b1;
                    if (rd_valid) begin
                        got <= got + 1'b1;
                        if (rd_data !== pattern(got[20:0], seed)) begin
                            if (errors == '0) begin
                                bad_addr <= 32'(got);
                                bad_got  <= rd_data;
                                bad_exp  <= pattern(got[20:0], seed);
                            end
                            errors <= errors + 1'b1;
                        end
                    end
                    if (got == total) begin
                        rcnt   <= '0;
                        passed <= (errors == '0);
                        failed <= (errors != '0);
                        state  <= T_REPLY;
                    end
                end
                T_REPLY: if (tx_ready && !tx_valid) begin
                    case (rcnt[1:0])
                        2'd0:    tx_data <= rword[7:0];
                        2'd1:    tx_data <= rword[15:8];
                        2'd2:    tx_data <= rword[23:16];
                        default: tx_data <= rword[31:24];
                    endcase
                    tx_valid <= 1'b1;
                    rcnt     <= rcnt + 4'd1;
                    if (rcnt == 4'd15) state <= T_IDLE;
                end
                default: state <= T_IDLE;
            endcase
        end
    end

    assign led = ~{2'b00, failed, passed, init_done,
                   (state == T_WRITE || state == T_READ)};
endmodule
