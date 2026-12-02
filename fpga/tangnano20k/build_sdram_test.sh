#!/bin/sh
# Build the SDRAM bring-up test (fpga/tangnano20k/sdram_test.sv).
#   usage: [FREQ=54] [BAUD=3000000] [OUT=build/sdram_test] fpga/tangnano20k/build_sdram_test.sh
# The SDRAM ports need no constraints: nextpnr places ports named O_sdram_* /
# IO_sdram_* on the GW2AR-18's internal SDRAM pads by name.
set -e
OUT=${OUT:-build/sdram_test}
BAUD=${BAUD:-3000000}
# System clock: FREQ=54 (default) multiplies the 27 MHz crystal by 2 with the
# PLL; FREQ=27 uses the crystal directly. Dividers from
# `gowin_pll -d "GW2AR-18 C8/I7" -i 27 -o <MHz>`.
FREQ=${FREQ:-54}
case "$FREQ" in
    27) CLK_HZ=27000000; PLL="-set PLL 0" ;;
    54) CLK_HZ=54000000; PLL="-set PLL 1 -set PLL_IDIV 0 -set PLL_FBDIV 1 -set PLL_ODIV 16" ;;
    *)  echo "FREQ must be 27 or 54" >&2; exit 1 ;;
esac
CLKS_PER_BIT=$((CLK_HZ / BAUD))
if [ $((CLKS_PER_BIT * BAUD)) -ne $CLK_HZ ]; then
    echo "BAUD=$BAUD does not divide $CLK_HZ Hz" >&2; exit 1
fi
mkdir -p $OUT
yosys -q -l $OUT/synth.log -p "
    read_verilog -sv fpga/uart.sv fpga/sdram.sv fpga/tangnano20k/clkgen.sv fpga/tangnano20k/sdram_test.sv
    chparam -set CLK_HZ $CLK_HZ $PLL -set CLKS_PER_BIT $CLKS_PER_BIT -set INIT_WAIT $((CLK_HZ / 2500)) sdram_test
    synth_gowin -top sdram_test -json $OUT/top.json
"
nextpnr-himbaechel --json $OUT/top.json --write $OUT/top_pnr.json \
    --device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C \
    --vopt cst=fpga/tangnano20k/tangnano20k.cst --freq $FREQ > $OUT/pnr.log 2>&1 \
    || { grep -E "^ERROR" $OUT/pnr.log | sort | uniq -c; exit 1; }
gowin_pack -d GW2A-18C -o $OUT/top.fs $OUT/top_pnr.json 2>/dev/null
grep -E "Max frequency" $OUT/pnr.log | tail -1 | sed 's/^Info: //'
echo "bitstream: $OUT/top.fs"
