// A model of sky130_ef_io__connect_vcchib_vccd_and_vswitch_vddio_slice_20um,
// for which the PDK has none: a filler of the pad ring that joins VCCHIB to
// VCCD and VSWITCH to VDDIO in metal. In a netlist of chip_pads each pair is
// already one net (asic/pad_cfg.tcl), so the model is empty. For
// `make chip-pads-gatesim`.
// It is the first file on that command line, and its timescale is there for
// the memories' models after it, which have none (their 3-unit delay is 3 s
// without one, and the run goes on for hours and ends with unknown logits).
`timescale 1ns/1ps
module sky130_ef_io__connect_vcchib_vccd_and_vswitch_vddio_slice_20um (
    inout AMUXBUS_A, AMUXBUS_B,
    inout VSSA, VDDA, VSWITCH, VDDIO_Q, VCCHIB, VDDIO, VCCD, VSSIO, VSSD, VSSIO_Q
);
endmodule
