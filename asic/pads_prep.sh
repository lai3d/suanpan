#!/bin/sh
# Puts the pad ring of asic/chip_pads.sv around the netlist of chip_top that
# asic/chip_prep.sh wrote, and collects what the flow needs of the PDK's I/O
# library (sky130_fd_io, in ~/.ciel after the flow's first run).
#   usage: asic/pads_prep.sh      (from the repo root, after asic/chip_prep.sh)
#   output, in build/chip:
#     chip_pads_syn.v        one flat module chip_pads: chip_top's cells in
#                            the place of the instance u_core (a hierarchy
#                            would give every cell a name with a dot or slash)
#     pads/pads_bb.v         black boxes of the pad cells, without supplies
#     pads/sky130_ef_io.lef  the pads' LEF, less four obstructions (below)
#     pads/pads.gds          the pad cells used, in one file
#     pads/maglef/*.mag      their abstract views for Magic's DRC
# (asic/chip.sh copies the configuration, the two Tcl files, the supply
# pads' Liberty stub and the constraints there.)
set -e
OUT=build/chip
IMAGE=${IMAGE:-ghcr.io/librelane/librelane:3.0.17}
PDK=${PDK:-$(ls -d "$HOME"/.ciel/ciel/sky130/versions/*/sky130A 2>/dev/null | head -1)}
IO=$PDK/libs.ref/sky130_fd_io
test -f "$IO/lef/sky130_ef_io.lef" || { echo "no SKY130 I/O library in ~/.ciel: run make chip once, or set PDK"; exit 1; }
mkdir -p $OUT/pads/maglef

# ---- the netlist. chip_pads.sv goes through the preprocessor without
# PADS_POWER, so its cells have no supply pins (the flow connects those by
# pin name); chip_top's body, without its header and port directions (every
# port is declared a wire as well, and those lines stay), replaces u_core.
iverilog -E -g2012 -o $OUT/chip_pads.pp asic/chip_pads.sv
awk '
    /^module chip_top *\(/ { on = 1; hdr = 1 }
    on && hdr { if ($0 ~ /\);/) hdr = 0; next }
    on && /^endmodule/ { on = 0 }
    on && /^ *(input|output) / { next }
    on { print }
' $OUT/chip_top_syn.v > $OUT/chip_pads.body
test -s $OUT/chip_pads.body
awk -v body=$OUT/chip_pads.body '
    /^`/ || /^\/\// { next }
    /^ *$/ { next }
    /^ *wire clk, rst_n, sclk, cs_n, mosi, miso, busy;/ { next }
    /^ *chip_top u_core / { while ((getline line < body) > 0) print line; n++; next }
    { print }
    END { if (n != 1) exit 1 }
' $OUT/chip_pads.pp > $OUT/chip_pads_syn.v
rm $OUT/chip_pads.pp $OUT/chip_pads.body
! grep -q -E "chip_top|^ *assign|signed" $OUT/chip_pads_syn.v
test "$(grep -c '^ *sky130_ef_io__gpiov2_pad_wrapped ' $OUT/chip_pads_syn.v)" = 7
test "$(grep -c '^ *sky130_ef_io__v[a-z]*_[hl]vc_clamped_pad ' $OUT/chip_pads_syn.v)" = 14

# ---- black boxes (LibreLane reads these for the pads' ports, and the
# Liberty files for the same in synthesis: asic/pads_supply.lib has the
# supply pads, for which the PDK has none)
{
    for c in vccd_lvc:VCCD vssd_lvc:VSSD vddio_hvc:VDDIO vssio_hvc:VSSIO vdda_hvc:VDDA vssa_hvc:VSSA; do
        echo "(* blackbox *) module sky130_ef_io__${c%%:*}_clamped_pad (inout ${c##*:}_PAD); endmodule"
    done
    cat <<END
(* blackbox *) module sky130_ef_io__gpiov2_pad_wrapped (
    inout PAD, output IN, output IN_H, output TIE_HI_ESD, output TIE_LO_ESD,
    input OUT, input OE_N, input [2:0] DM, input INP_DIS, input IB_MODE_SEL, input VTRIP_SEL, input SLOW,
    input HLD_OVR, input HLD_H_N, input ENABLE_H, input ENABLE_INP_H, input ENABLE_VDDA_H, input ENABLE_VSWITCH_H,
    input ENABLE_VDDIO, input ANALOG_EN, input ANALOG_SEL, input ANALOG_POL,
    inout PAD_A_NOESD_H, inout PAD_A_ESD_0_H, inout PAD_A_ESD_1_H
);
endmodule
END
} > $OUT/pads/pads_bb.v

CELLS="gpiov2_pad_wrapped vccd_lvc_clamped_pad vssd_lvc_clamped_pad vddio_hvc_clamped_pad vssio_hvc_clamped_pad
    vdda_hvc_clamped_pad vssa_hvc_clamped_pad corner_pad com_bus_slice_20um com_bus_slice_10um com_bus_slice_5um
    com_bus_slice_1um connect_vcchib_vccd_and_vswitch_vddio_slice_20um"

# ---- LEF. The vccd and vssd pads have metal 3 and 4 that reaches 11 um
# past their right edge, onto the same buses of the cell next to them
# (VSSA, VSSD), and their LEF has it as an obstruction there: Magic's
# extraction then reports an illegal overlap with the neighbour's pins, 56
# for eight pads. Obstructions on those two layers that lie wholly beyond a
# cell's width are left out. The metal itself is in the GDS as before.
awk '
    $1 == "MACRO" { w = 0; obs = 0 }
    $1 == "SIZE" { w = $2 }
    $1 == "OBS" { obs = 1 }
    $1 == "LAYER" { layer = $2 }
    obs && $1 == "RECT" && (layer == "met3" || layer == "met4") && $2 >= w { next }
    { print }
' "$IO/lef/sky130_ef_io.lef" > $OUT/pads/sky130_ef_io.lef

# ---- abstract views for Magic's DRC, which checks the pads as black boxes
# (inside them it finds 447,000 errors, the high-voltage devices against the
# core's rules; KLayout checks the whole layout). The four hvc pads' views
# have an n-well across their core edge, which Magic then reports as a well
# without a tap (nwell.4): it is left out.
for c in $CELLS; do
    awk '/^<< nwell >>/ { skip = 1; next } /^<</ { skip = 0 } !skip' "$IO/maglef/sky130_ef_io__$c.mag" > $OUT/pads/maglef/sky130_ef_io__$c.mag
done

# ---- GDS: the PDK has the library in four files, the base cells apart from
# the wrappers, and Magic stops at a base cell no pad here uses.
if [ ! -f $OUT/pads/pads.gds ]; then
    cp asic/pads_gds.py $OUT/pads/
    G=/root/.ciel/ciel/sky130/versions/$(basename "$(dirname "$PDK")")/sky130A/libs.ref/sky130_fd_io/gds
    docker run --rm -v "$PWD/$OUT":/work -v "$HOME/.ciel":/root/.ciel -w /work $IMAGE klayout -b -r pads/pads_gds.py \
        -rd out=pads/pads.gds \
        -rd in=$G/sky130_fd_io.gds,$G/sky130_ef_io.gds,$G/sky130_ef_io__gpiov2_pad_wrapped.gds,$G/sky130_ef_io__connect_vcchib_vccd_and_vswitch_vddio_slice_20um.gds \
        -rd cells=$(for c in $CELLS; do printf 'sky130_ef_io__%s,' $c; done | sed 's/,$//')
    rm $OUT/pads/pads_gds.py
fi
test -s $OUT/pads/pads.gds

echo "$OUT/chip_pads_syn.v: 7 signal pads, 14 supply pads"
