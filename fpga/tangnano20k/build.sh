#!/bin/sh
# Build the Tang Nano 20K demo with the open-source Gowin flow.
#   usage: [NET=build/cnn] [FREQ=54] [BAUD=3000000] [SDRAM=0] [HDMI=0] [OUT=build/fpga] fpga/tangnano20k/build.sh
#          (run from the repo root)
# SDRAM=1 keeps the weights in the board's SDRAM (see top.sv); the host must
# then send them after loading the bitstream (tools/host.py weights).
# NET is the compiled network's directory; its net_params.vh sizes the
# memories and names the images.
# Needs yosys, nextpnr-himbaechel and gowin_pack on PATH (OSS CAD Suite),
# and a compiled network (`make model`, or tools/compile.py).
set -e
NET=${NET:-build/cnn}
OUT=${OUT:-build/fpga}
BAUD=${BAUD:-3000000}
SDRAM=${SDRAM:-0}
# FLASH=1 (default) adds the standalone mode: weights and images played from
# the configuration flash at power-up and on button presses (see top.sv,
# tools/flash_image.py). The flash pins become user IO (--mspi_as_gpio).
FLASH=${FLASH:-1}
# HDMI=1 adds a frame buffer on the HDMI connector, written by the host ('F',
# 'M' in top.sv; fpga/hdmi.sv): 10 block RAMs and the second PLL.
HDMI=${HDMI:-0}
if [ "$HDMI" = 1 ]; then
    HDMI_SRC="fpga/hdmi.sv fpga/tangnano20k/hdmi_phy.sv"; HDMI_DEF="-DHDMI"
else
    HDMI_SRC=""; HDMI_DEF=""
fi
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
DEVICE=GW2AR-LV18QN88C8/I7
FAMILY=GW2A-18C
mkdir -p $OUT

# With the weights in SDRAM, block RAM holds three activation buffers and the
# largest layer's weights; a small parameter ROM becomes logic to make room (the
# residual CIFAR-10 network needs 44 of 46 blocks that way). A large one stays in
# block RAM: the vision transformer's 2,802 words would cost 6,900 LUTs.
P_WORDS=$(sed -n 's/.*NET_P_WORDS *= *\([0-9]*\);.*/\1/p' $NET/net_params.vh)
PARAM_ROM=""
if [ "$SDRAM" = 1 ] && [ "$P_WORDS" -le 512 ]; then
    PARAM_ROM='setattr -set ram_style "logic" top/u_accel.u_bmem.mem'
fi

# Block RAMs are limited to 18-bit data. Yosys would otherwise use the 36-bit
# single-port mode for small wide memories, and nextpnr reports hold violations
# on the extra address pins (ADB*) of every such block, for every placement.
# The stock memory library is copied with width 36 removed, and the memory
# mapping step of synth_gowin is run by hand with that copy.
sed 's/widths 1 2 4 9 18 36 per_port;/widths 1 2 4 9 18 per_port;/' \
    "$(yosys-config --datdir)/gowin/brams.txt" > $OUT/brams_no36.txt

yosys -q -l $OUT/synth.log -p "
    read_verilog -sv $HDMI_DEF -I$NET rtl/sram_sp.sv rtl/dot_unit.sv rtl/nn_accel.sv fpga/uart.sv fpga/sdram.sv fpga/spi_flash.sv fpga/tangnano20k/clkgen.sv $HDMI_SRC fpga/tangnano20k/top.sv
    chparam -set CLK_HZ $CLK_HZ $PLL -set CLKS_PER_BIT $CLKS_PER_BIT -set RX_TIMEOUT $((CLK_HZ / 8)) -set SDRAM_INIT $((CLK_HZ / 2500)) -set SDRAM $SDRAM -set FLASH $FLASH top
    synth_gowin -top top -run :map_ram
    $PARAM_ROM
    memory_libmap -lib +/gowin/lutrams.txt -lib $OUT/brams_no36.txt
    techmap -map +/gowin/lutrams_map.v -map +/gowin/brams_map.v
    synth_gowin -top top -run map_ffram: -json $OUT/top.json
    write_verilog -noattr $OUT/top_synth.v
"

# Buffers split into half words (sram_sp's SPLIT, 16-lane networks) write
# through both ports of a dual-port block RAM. With 9-bit ports that gave
# wrong results on the board (a 1,024-word buffer, correct in simulation; the
# weight ring, which writes through one port only, is fine at 9 bits), with
# 18-bit ports it is correct. top.sv splits a buffer only where that saves
# blocks, and Yosys then always picks 18 bits; stop if it ever does not.
if awk '/DPX9B #\(/ {f = 1; w = ""} f && /BIT_WIDTH_0\(32.d9\)/ {w = 1} f && /^ *\) / {if (w && $2 ~ /g_split/) bad = 1; f = 0} END {exit !bad}' $OUT/top_synth.v; then
    echo "a split buffer was mapped to 9-bit dual-port block RAM (see build.sh)" >&2; exit 1
fi

# no stale bitstream after a failed place and route
rm -f $OUT/top.fs
nextpnr-himbaechel --json $OUT/top.json --write $OUT/top_pnr.json \
    --device $DEVICE --vopt family=$FAMILY \
    --vopt cst=fpga/tangnano20k/tangnano20k.cst --freq $FREQ > $OUT/pnr.log 2>&1 \
    || { grep -E "^ERROR" $OUT/pnr.log | sort | uniq -c; exit 1; }

gowin_pack -d $FAMILY --mspi_as_gpio -o $OUT/top.fs $OUT/top_pnr.json > $OUT/pack.log 2>&1 \
    || { tail -3 $OUT/pack.log; exit 1; }

grep -E "Max frequency" $OUT/pnr.log | tail -1 | sed 's/^Info: //'
grep -E "(LUT4|DFF|BSRAM|MULT9X9|MULT18X18|RAM16SDP4|ALU):" $OUT/pnr.log | sed 's/^Info: *//'
echo "network: $NET"
echo "clock: $FREQ MHz"
echo "UART: $BAUD baud ($CLKS_PER_BIT clocks per bit)"
echo "weights: $([ "$SDRAM" = 1 ] && echo "SDRAM, one layer on chip" || echo "block RAM")"
echo "standalone (flash) mode: $([ "$FLASH" = 1 ] && echo on || echo off)"
echo "HDMI frame buffer: $([ "$HDMI" = 1 ] && echo on || echo off)"
echo "bitstream: $OUT/top.fs"
