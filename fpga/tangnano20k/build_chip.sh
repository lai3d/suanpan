#!/bin/sh
# Build chip_board.sv (the chip's top level, asic/chip_top.sv, behind a UART
# to SPI bridge) for the Tang Nano 20K with the open-source Gowin flow.
#   usage: [NET=build/cnn] [FREQ=27] [BAUD=3000000] [OUT=build/fpga-chip] fpga/tangnano20k/build_chip.sh
#          (run from the repo root)
# As build.sh, without SDRAM and flash: every memory is block RAM and is
# loaded by the host (tools/spi_host.py --port <device> run).
set -e
NET=${NET:-build/cnn}
OUT=${OUT:-build/fpga-chip}
BAUD=${BAUD:-3000000}
FREQ=${FREQ:-27}
SPI_HALF=${SPI_HALF:-4}
case "$FREQ" in
    27) CLK_HZ=27000000; PLL="-set PLL 0" ;;
    54) CLK_HZ=54000000; PLL="-set PLL 1 -set PLL_IDIV 0 -set PLL_FBDIV 1 -set PLL_ODIV 16" ;;
    *)  echo "FREQ must be 27 or 54" >&2; exit 1 ;;
esac
CLKS_PER_BIT=$((CLK_HZ / BAUD))
if [ $((CLKS_PER_BIT * BAUD)) -ne $CLK_HZ ]; then
    echo "BAUD=$BAUD does not divide $CLK_HZ Hz" >&2; exit 1
fi
# the bridge sends an SPI byte for every UART byte as it comes
if [ $((16 * SPI_HALF)) -ge $((10 * CLKS_PER_BIT)) ]; then
    echo "an SPI byte (16 x SPI_HALF clocks) must be shorter than a UART byte" >&2; exit 1
fi
DEVICE=GW2AR-LV18QN88C8/I7
FAMILY=GW2A-18C
mkdir -p $OUT
# a build that fails must not leave the last network's bitstream to be loaded
rm -f $OUT/chip_board.fs

# 18-bit block RAM only, as in build.sh
sed 's/widths 1 2 4 9 18 36 per_port;/widths 1 2 4 9 18 per_port;/' \
    "$(yosys-config --datdir)/gowin/brams.txt" > $OUT/brams_no36.txt

yosys -q -l $OUT/synth.log -p "
    read_verilog -sv -I$NET rtl/sram_sp.sv rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv asic/chip_top.sv fpga/uart.sv fpga/uart_spi.sv fpga/tangnano20k/clkgen.sv fpga/tangnano20k/chip_board.sv
    chparam -set CLK_HZ $CLK_HZ $PLL -set CLKS_PER_BIT $CLKS_PER_BIT -set SPI_HALF $SPI_HALF -set RX_TIMEOUT $((CLK_HZ / 8)) chip_board
    synth_gowin -top chip_board -run :map_ram
    memory_libmap -lib +/gowin/lutrams.txt -lib $OUT/brams_no36.txt
    techmap -map +/gowin/lutrams_map.v -map +/gowin/brams_map.v
    synth_gowin -top chip_board -run map_ffram: -json $OUT/chip_board.json
    write_verilog -noattr $OUT/chip_board_synth.v
"

nextpnr-himbaechel --json $OUT/chip_board.json --write $OUT/chip_board_pnr.json \
    --device $DEVICE --vopt family=$FAMILY \
    --vopt cst=fpga/tangnano20k/chip_board.cst --freq $FREQ > $OUT/pnr.log 2>&1 \
    || { grep -E "^ERROR" $OUT/pnr.log | sort | uniq -c; exit 1; }

gowin_pack -d $FAMILY -o $OUT/chip_board.fs $OUT/chip_board_pnr.json 2>/dev/null

grep -E "Max frequency" $OUT/pnr.log | tail -1 | sed 's/^Info: //'
grep -E "(LUT4|DFF|BSRAM|MULT9X9|MULT18X18|RAM16SDP4|ALU):" $OUT/pnr.log | sed 's/^Info: *//'
echo "network: $NET"
echo "clock: $FREQ MHz, SPI clock: clock / $((2 * SPI_HALF))"
echo "UART: $BAUD baud ($CLKS_PER_BIT clocks per bit)"
echo "bitstream: $OUT/chip_board.fs"
