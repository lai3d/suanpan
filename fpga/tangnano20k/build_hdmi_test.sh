#!/bin/sh
# Build the HDMI bring-up design (fpga/tangnano20k/hdmi_test.sv).
#   usage: [OUT=build/hdmi_test] fpga/tangnano20k/build_hdmi_test.sh
set -e
OUT=${OUT:-build/hdmi_test}
mkdir -p $OUT
yosys -q -l $OUT/synth.log -p "
    read_verilog -sv fpga/uart.sv fpga/hdmi.sv fpga/tangnano20k/clkgen.sv \
        fpga/tangnano20k/hdmi_phy.sv fpga/tangnano20k/hdmi_core.sv fpga/tangnano20k/hdmi_test.sv
    synth_gowin -top hdmi_test -json $OUT/top.json
"
# --freq is for clocks nextpnr cannot derive; the log lists each clock
nextpnr-himbaechel --json $OUT/top.json --write $OUT/top_pnr.json \
    --device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C \
    --vopt cst=fpga/tangnano20k/tangnano20k.cst --freq 27 > $OUT/pnr.log 2>&1 \
    || { grep -E "^ERROR" $OUT/pnr.log | sort | uniq -c; exit 1; }
rm -f $OUT/top.fs
gowin_pack -d GW2A-18C -o $OUT/top.fs $OUT/top_pnr.json > $OUT/pack.log 2>&1 \
    || { tail -3 $OUT/pack.log; exit 1; }
grep -E "Max frequency" $OUT/pnr.log | tail -4 | sed 's/^Info: //'
echo "bitstream: $OUT/top.fs"
