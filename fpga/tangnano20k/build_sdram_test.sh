#!/bin/sh
# Build the SDRAM bring-up test (fpga/tangnano20k/sdram_test.sv).
#   usage: [BAUD=3000000] [OUT=build/sdram_test] fpga/tangnano20k/build_sdram_test.sh
# The SDRAM ports need no constraints: nextpnr places ports named O_sdram_* /
# IO_sdram_* on the GW2AR-18's internal SDRAM pads by name.
set -e
OUT=${OUT:-build/sdram_test}
BAUD=${BAUD:-3000000}
mkdir -p $OUT
yosys -q -l $OUT/synth.log -p "
    read_verilog -sv fpga/uart.sv fpga/sdram.sv fpga/tangnano20k/sdram_test.sv
    chparam -set CLKS_PER_BIT $((27000000 / BAUD)) sdram_test
    synth_gowin -top sdram_test -json $OUT/top.json
"
nextpnr-himbaechel --json $OUT/top.json --write $OUT/top_pnr.json \
    --device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C \
    --vopt cst=fpga/tangnano20k/tangnano20k.cst --freq 27 > $OUT/pnr.log 2>&1 \
    || { grep -E "^ERROR" $OUT/pnr.log | sort | uniq -c; exit 1; }
gowin_pack -d GW2A-18C -o $OUT/top.fs $OUT/top_pnr.json 2>/dev/null
grep -E "Max frequency" $OUT/pnr.log | tail -1 | sed 's/^Info: //'
echo "bitstream: $OUT/top.fs"
