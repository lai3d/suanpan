// The chip's top level (asic/chip_top.sv) on the Tang Nano 20K, with a UART
// to SPI bridge (fpga/uart_spi.sv) in front of its SPI pins, so that
// tools/spi_host.py reaches it through the board's USB serial port and
// drives the same four commands a chip would get. chip_top is the RTL that
// is laid out, unchanged; its memories are block RAM here. Built for one
// compiled network (net_params.vh on the include path), like top.sv.
//   led[0]  busy
//   led[1]  cs_n low (an SPI command in progress)
// (active low; the others are off)
module chip_board #(
    parameter int CLK_HZ    = 27_000_000,
    parameter bit PLL       = 1'b0,
    parameter int PLL_IDIV  = 0,
    parameter int PLL_FBDIV = 1,
    parameter int PLL_ODIV  = 16,
    parameter int POR_BITS  = 16,       // power-on reset length (2^POR_BITS cycles)
    parameter int CLKS_PER_BIT = CLK_HZ / 3_000_000,
    parameter int SPI_HALF     = 4,
    parameter int RX_TIMEOUT   = CLK_HZ / 8         // 125 ms
) (
    input  logic       clk_27m,
    input  logic       uart_rx,
    output logic       uart_tx,
    output logic [5:0] led
);
`include "net_params.vh"
    logic clk, pll_locked;
    clkgen #(.PLL(PLL), .IDIV(PLL_IDIV), .FBDIV(PLL_FBDIV), .ODIV(PLL_ODIV)) u_clk (
        .clk_in(clk_27m), .clk, .locked(pll_locked));

    // held in reset until the PLL has locked
    logic [POR_BITS:0] por = '0;
    logic              rst_n;
    assign rst_n = por[POR_BITS];
    always_ff @(posedge clk) begin
        if (!pll_locked) por <= '0;
        else if (!rst_n) por <= por + 1'b1;
    end

    logic sclk, cs_n, mosi, miso, busy, chip_rst_n;
    uart_spi #(.CLKS_PER_BIT(CLKS_PER_BIT), .HALF(SPI_HALF), .TIMEOUT(RX_TIMEOUT)) u_bridge (
        .clk, .rst_n, .rx(uart_rx), .tx(uart_tx),
        .sclk, .cs_n, .mosi, .miso, .busy_pin(busy), .chip_rst_n);

    chip_top #(.P(NET_LANES)) u_chip (
        .clk, .rst_n(chip_rst_n), .sclk, .cs_n, .mosi, .miso, .busy);

    assign led = {4'b1111, cs_n, !busy};
endmodule
