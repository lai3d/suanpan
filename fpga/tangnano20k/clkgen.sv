// System clock for the Tang Nano 20K: the 27 MHz crystal directly (PLL = 0)
// or multiplied by the GW2A's rPLL. Output frequency
//   27 MHz * (FBDIV + 1) / (IDIV + 1),
// with the VCO (output * ODIV) inside 500..1250 MHz. `gowin_pll -d
// "GW2AR-18 C8/I7" -i 27 -o <MHz>` from the OSS CAD Suite computes the
// dividers. `locked` is low until the PLL has locked; hold the design in
// reset until then.
module clkgen #(
    parameter bit PLL   = 1'b0,
    parameter int IDIV  = 0,
    parameter int FBDIV = 1,
    parameter int ODIV  = 16
) (
    input  logic clk_in,
    output logic clk,
    output logic locked
);
    generate if (PLL) begin : g_pll
        rPLL #(
            .FCLKIN("27.0"), .DEVICE("GW2A-18C"),
            .IDIV_SEL(IDIV), .FBDIV_SEL(FBDIV), .ODIV_SEL(ODIV)
        ) u_pll (
            .CLKIN(clk_in), .CLKOUT(clk), .LOCK(locked),
            .CLKOUTP(), .CLKOUTD(), .CLKOUTD3(), .RESET(1'b0), .RESET_P(1'b0),
            .CLKFB(1'b0), .FBDSEL(6'b0), .IDSEL(6'b0), .ODSEL(6'b0),
            .PSDA(4'b0), .DUTYDA(4'b0), .FDLY(4'b0));
    end else begin : g_direct
        assign clk    = clk_in;
        assign locked = 1'b1;
    end endgenerate
endmodule
