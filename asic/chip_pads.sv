// The chip with its pads: chip_top inside a ring of the SKY130 PDK's I/O
// cells (sky130_fd_io, in Efabless' sky130_ef_io wrappers, the ones Caravel
// uses). Seven signal pads and fourteen supply pads:
//   west   sclk  cs_n  mosi  miso                    vccd  vssd
//   south  clk   rst_n               vddio  vssio    vccd  vssd
//   east   busy                      vdda   vssa     vccd  vssd
//   north                            vddio  vssio    vccd  vssd
// vccd/vssd is the core's 1.8 V, on every side. vddio/vssio is the pads'
// supply, which sets the level of the seven signals (1.8 to 5 V). vdda/vssa
// feeds the pads' analog switches, which are off; it is there because the
// ring has a bus for it that must not float.
//
// A signal pad is sky130_ef_io__gpiov2_pad_wrapped, set for good by its
// pins: an input (DM = 001, output driver off) or a push-pull output
// (DM = 110, input buffer off). Constants in the core's supply come from a
// tie cell per pad. The pins that live in the pads' supply (ENABLE_H,
// HLD_H_N, ENABLE_INP_H, ENABLE_VDDA_H, ENABLE_VSWITCH_H) are tied by the
// pad's own TIE_HI_ESD and TIE_LO_ESD: the pads are on whenever vddio is.
// There is no power-on reset; rst_n is a pad.
//
// This file is both the simulation's source (with PADS_POWER, on the PDK's
// models, which want every supply connected) and, through the preprocessor,
// the netlist's (asic/pads_prep.sh: there the flow connects the supplies by
// pin name, asic/pad_cfg.tcl, and chip_top's cells take the place of
// u_core). So it is structural, and a net of the core has the name of
// chip_top's port.
`ifdef PADS_POWER
 `define RING , .AMUXBUS_A(amuxbus_a), .AMUXBUS_B(amuxbus_b), \
        .VDDIO(vddio), .VDDIO_Q(vddio_q), .VSWITCH(vddio), .VSSIO(vssio), .VSSIO_Q(vssio_q), \
        .VDDA(vdda), .VSSA(vssa), .VCCD(vccd1), .VCCHIB(vccd1), .VSSD(vssd1)
 `define TIE_PWR , .VPWR(vccd1), .VGND(vssd1), .VPB(vccd1), .VNB(vssd1)
`else
 `define RING
 `define TIE_PWR
`endif

// name: the pad's instance; its tie cell is name_tie
`define PAD_COMMON(name, padnet) \
    wire name``_one, name``_zero, name``_hi, name``_lo; \
    sky130_fd_sc_hd__conb_1 name``_tie (.HI(name``_one), .LO(name``_zero) `TIE_PWR); \
    sky130_ef_io__gpiov2_pad_wrapped name (.PAD(padnet), \
        .TIE_HI_ESD(name``_hi), .TIE_LO_ESD(name``_lo), \
        .ENABLE_H(name``_hi), .HLD_H_N(name``_hi), .ENABLE_INP_H(name``_lo), \
        .ENABLE_VDDA_H(name``_lo), .ENABLE_VSWITCH_H(name``_lo), .ENABLE_VDDIO(name``_one), \
        .IB_MODE_SEL(name``_zero), .VTRIP_SEL(name``_zero), .SLOW(name``_zero), .HLD_OVR(name``_zero), \
        .ANALOG_EN(name``_zero), .ANALOG_SEL(name``_zero), .ANALOG_POL(name``_zero),
`define PAD_IN(name, padnet, corenet) `PAD_COMMON(name, padnet) \
        .DM({name``_zero, name``_zero, name``_one}), .OE_N(name``_one), .OUT(name``_zero), \
        .INP_DIS(name``_zero), .IN(corenet) `RING);
`define PAD_OUT(name, padnet, corenet) `PAD_COMMON(name, padnet) \
        .DM({name``_one, name``_one, name``_zero}), .OE_N(name``_zero), .OUT(corenet), \
        .INP_DIS(name``_one) `RING);

module chip_pads (
    inout wire clk_pad, rst_n_pad, sclk_pad, cs_n_pad, mosi_pad, miso_pad, busy_pad,
    inout wire vccd_w, vccd_s, vccd_e, vccd_n,
    inout wire vssd_w, vssd_s, vssd_e, vssd_n,
    inout wire vddio_s, vddio_n, vssio_s, vssio_n,
    inout wire vdda_e, vssa_e
);
    wire clk, rst_n, sclk, cs_n, mosi, miso, busy;
`ifdef PADS_POWER
    wire vccd1, vssd1, vddio, vssio, vddio_q, vssio_q, vdda, vssa, amuxbus_a, amuxbus_b;
`endif

    chip_top u_core (.clk(clk), .rst_n(rst_n), .sclk(sclk), .cs_n(cs_n), .mosi(mosi), .miso(miso), .busy(busy));

    `PAD_IN (io_clk,   clk_pad,   clk)
    `PAD_IN (io_rst_n, rst_n_pad, rst_n)
    `PAD_IN (io_sclk,  sclk_pad,  sclk)
    `PAD_IN (io_cs_n,  cs_n_pad,  cs_n)
    `PAD_IN (io_mosi,  mosi_pad,  mosi)
    `PAD_OUT(io_miso,  miso_pad,  miso)
    `PAD_OUT(io_busy,  busy_pad,  busy)

    sky130_ef_io__vccd_lvc_clamped_pad  pwr_vccd_w  (.VCCD_PAD(vccd_w) `RING);
    sky130_ef_io__vccd_lvc_clamped_pad  pwr_vccd_s  (.VCCD_PAD(vccd_s) `RING);
    sky130_ef_io__vccd_lvc_clamped_pad  pwr_vccd_e  (.VCCD_PAD(vccd_e) `RING);
    sky130_ef_io__vccd_lvc_clamped_pad  pwr_vccd_n  (.VCCD_PAD(vccd_n) `RING);
    sky130_ef_io__vssd_lvc_clamped_pad  pwr_vssd_w  (.VSSD_PAD(vssd_w) `RING);
    sky130_ef_io__vssd_lvc_clamped_pad  pwr_vssd_s  (.VSSD_PAD(vssd_s) `RING);
    sky130_ef_io__vssd_lvc_clamped_pad  pwr_vssd_e  (.VSSD_PAD(vssd_e) `RING);
    sky130_ef_io__vssd_lvc_clamped_pad  pwr_vssd_n  (.VSSD_PAD(vssd_n) `RING);
    sky130_ef_io__vddio_hvc_clamped_pad pwr_vddio_s (.VDDIO_PAD(vddio_s) `RING);
    sky130_ef_io__vddio_hvc_clamped_pad pwr_vddio_n (.VDDIO_PAD(vddio_n) `RING);
    sky130_ef_io__vssio_hvc_clamped_pad pwr_vssio_s (.VSSIO_PAD(vssio_s) `RING);
    sky130_ef_io__vssio_hvc_clamped_pad pwr_vssio_n (.VSSIO_PAD(vssio_n) `RING);
    sky130_ef_io__vdda_hvc_clamped_pad  pwr_vdda_e  (.VDDA_PAD(vdda_e) `RING);
    sky130_ef_io__vssa_hvc_clamped_pad  pwr_vssa_e  (.VSSA_PAD(vssa_e) `RING);

    // The ring also has four fillers that join two pairs of its buses,
    // VCCHIB to vccd and VSWITCH to vddio (conn_w, conn_s, conn_e, conn_n).
    // Like every filler they are cells without a signal, and
    // asic/pad_cfg.tcl makes them; here the nets are joined by name (RING).
endmodule
