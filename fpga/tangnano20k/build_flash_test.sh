#!/bin/sh
# Build the SPI flash bring-up test (fpga/tangnano20k/flash_test.sv).
#   usage: [FREQ=54] [BAUD=3000000] [OUT=build/flash_test] fpga/tangnano20k/build_flash_test.sh
set -e
OUT=${OUT:-build/flash_test}
BAUD=${BAUD:-3000000}
FREQ=${FREQ:-54}
case "$FREQ" in
    27) CLK_HZ=27000000; PLL="-set PLL 0" ;;
    54) CLK_HZ=54000000; PLL="-set PLL 1 -set PLL_IDIV 0 -set PLL_FBDIV 1 -set PLL_ODIV 16" ;;
    *)  echo "FREQ must be 27 or 54" >&2; exit 1 ;;
esac
mkdir -p $OUT
yosys -q -l $OUT/synth.log -p "
    read_verilog -sv fpga/uart.sv fpga/spi_flash.sv fpga/tangnano20k/clkgen.sv fpga/tangnano20k/flash_test.sv
    chparam -set CLK_HZ $CLK_HZ $PLL -set CLKS_PER_BIT $((CLK_HZ / BAUD)) flash_test
    synth_gowin -top flash_test -json $OUT/top.json
"
nextpnr-himbaechel --json $OUT/top.json --write $OUT/top_pnr.json \
    --device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C \
    --vopt cst=fpga/tangnano20k/tangnano20k.cst --freq $FREQ > $OUT/pnr.log 2>&1 \
    || { grep -E "^ERROR" $OUT/pnr.log | sort | uniq -c; exit 1; }
gowin_pack -d GW2A-18C --mspi_as_gpio -o $OUT/top.fs $OUT/top_pnr.json 2>/dev/null
grep -E "Max frequency" $OUT/pnr.log | tail -1 | sed 's/^Info: //'
echo "bitstream: $OUT/top.fs"
