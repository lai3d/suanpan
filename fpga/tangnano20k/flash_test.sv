// SPI flash bring-up for the Tang Nano 20K: reads the configuration flash
// (pins 59-62, usable once the bitstream is packed with --mspi_as_gpio)
// and returns what it reads over the UART. Read-only.
//
// UART (8N1, same rate as the main design):
//   'P'                  -> 'K'
//   'J'                  -> 3 bytes: JEDEC manufacturer and device ID (9Fh)
//   'R' a2 a1 a0 n1 n0   -> n bytes read from address {a2,a1,a0} (03h),
//                           n = {n1, n0}, 1..65535
module flash_test #(
    parameter int CLK_HZ       = 27_000_000,
    parameter bit PLL          = 1'b0,      // see clkgen.sv
    parameter int PLL_IDIV     = 0,
    parameter int PLL_FBDIV    = 1,
    parameter int PLL_ODIV     = 16,
    parameter int CLKS_PER_BIT = CLK_HZ / 3_000_000
) (
    input  logic       clk_27m,
    input  logic       uart_rx,
    output logic       uart_tx,
    output logic [5:0] led,
    output logic       flash_cs_n,
    output logic       flash_sck,
    output logic       flash_mosi,
    input  logic       flash_miso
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

    logic        f_start, f_with_addr, f_stop, f_valid, f_busy;
    logic [7:0]  f_cmd, f_data;
    logic [23:0] f_addr;
    spi_flash #(.HALF(2)) u_flash (
        .clk, .rst_n, .start(f_start), .cmd(f_cmd), .with_addr(f_with_addr),
        .addr(f_addr), .stop(f_stop), .data(f_data), .valid(f_valid), .busy(f_busy),
        .spi_cs_n(flash_cs_n), .spi_sck(flash_sck), .spi_mosi(flash_mosi),
        .spi_miso(flash_miso));

    // Bytes read from the flash wait in a small FIFO for the UART, and the
    // SPI clock is far faster than the UART, so the flash is paused by
    // ending the read when the FIFO fills and restarting it where it left off.
    typedef enum logic [2:0] {T_IDLE, T_ARGS, T_READ, T_PONG} state_t;
    state_t      state;
    logic [2:0]  argn;
    logic [15:0] left;            // bytes still to send to the host
    logic [15:0] want;            // bytes still to request from the flash
    logic [7:0]  fifo [0:15];
    logic [4:0]  wp, rp;
    logic [4:0]  level;
    assign level = wp - rp;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= T_IDLE; argn <= '0; left <= '0; want <= '0;
            wp <= '0; rp <= '0; tx_valid <= 1'b0; tx_data <= '0;
            f_start <= 1'b0; f_stop <= 1'b0; f_cmd <= '0; f_with_addr <= 1'b0; f_addr <= '0;
        end else begin
            tx_valid <= 1'b0;
            f_start  <= 1'b0;
            f_stop   <= 1'b0;
            if (f_valid && want != '0) begin
                fifo[wp[3:0]] <= f_data;
                wp     <= wp + 1'b1;
                want   <= want - 1'b1;
                f_addr <= f_addr + 1'b1;
            end
            case (state)
                T_IDLE: if (rx_valid) begin
                    if (rx_data == "P") state <= T_PONG;
                    else if (rx_data == "J") begin
                        f_cmd <= 8'h9F; f_with_addr <= 1'b0; f_addr <= '0;
                        left <= 16'd3; want <= 16'd3;
                        wp <= '0; rp <= '0;
                        state <= T_READ;
                    end else if (rx_data == "R") begin
                        argn  <= '0;
                        state <= T_ARGS;
                    end
                end
                T_PONG: if (tx_ready && !tx_valid) begin
                    tx_data <= "K"; tx_valid <= 1'b1; state <= T_IDLE;
                end
                T_ARGS: if (rx_valid) begin
                    argn <= argn + 3'd1;
                    case (argn)
                        3'd0: f_addr[23:16] <= rx_data;
                        3'd1: f_addr[15:8]  <= rx_data;
                        3'd2: f_addr[7:0]   <= rx_data;
                        3'd3: left[15:8]    <= rx_data;
                        default: begin
                            left  <= {left[15:8], rx_data};
                            want  <= {left[15:8], rx_data};
                            f_cmd <= 8'h03; f_with_addr <= 1'b1;
                            wp <= '0; rp <= '0;
                            state <= T_READ;
                        end
                    endcase
                end
                T_READ: begin
                    // (re)start the flash when there is room and bytes are wanted
                    if (!f_busy && !f_start && want != '0 && level < 5'd8)
                        f_start <= 1'b1;
                    // stop it when the FIFO is nearly full or nothing is wanted
                    if (f_busy && (level >= 5'd12 || want == '0)) f_stop <= 1'b1;
                    if (tx_ready && !tx_valid && level != '0) begin
                        tx_data  <= fifo[rp[3:0]];
                        tx_valid <= 1'b1;
                        rp       <= rp + 1'b1;
                        left     <= left - 1'b1;
                        if (left == 16'd1) state <= T_IDLE;
                    end
                end
                default: state <= T_IDLE;
            endcase
        end
    end

    assign led = ~{4'b0000, state == T_READ, rst_n};
endmodule
