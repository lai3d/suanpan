#!/bin/sh
# Prepares nn_accel for physical design without its memories: the logic of
# nn_accel as one flat module, nn_accel_logic, in which every memory
# (sram_sp) is replaced by ports at the place it was connected
# (<instance>__addr, __we, __be, __wdata, __rdata). On a chip the memories
# are SRAM macros placed next to this block; here they are left out, so the
# result says what the logic alone takes.
#   usage: asic/prep.sh [period_ps]   (run from the repo root; LANES=16 for P = 16)
#   output: build/asic[-p16]/nn_accel_logic.v       the logic, not yet mapped
#           build/asic[-p16]/nn_accel_logic_syn.v   mapped to SKY130 cells the
#               way syn/synth.sh does it (Kogge-Stone adders, the delay
#               script for ABC), for the period given (default 10000)
set -e
LANES=${LANES:-8}
OUT=build/asic$([ "$LANES" = 8 ] || echo "-p$LANES")
RTL=rtl
mkdir -p $OUT
if [ "$LANES" != 8 ]; then
    mkdir -p $OUT/rtl
    cp rtl/sram_sp.sv rtl/dot_unit.sv $OUT/rtl/
    sed "s/parameter int P          = 8,/parameter int P          = $LANES,/" rtl/nn_accel.sv > $OUT/rtl/nn_accel.sv
    grep -q "parameter int P          = $LANES," $OUT/rtl/nn_accel.sv
    RTL=$OUT/rtl
fi

# The two memories inside generate blocks lose the block's name: a port named
# g_wm.u_wmem__addr survives every tool except the comparison of layout and
# netlist, which does not match the escaped name.
# `blackbox` after `hierarchy`, not `read_verilog -lib`: each memory keeps the
# widths of its own instance (with -lib, every one gets sram_sp's defaults).
# Ports that carry nothing are removed: the memories' clock (it is clk), and
# the write side of the three memories this module only reads (the layer
# table is written by cfg_we / cfg_data from outside; weights, parameters and
# activation tables are preloaded).
yosys -q -l $OUT/prep.log -p "
    read_verilog -sv $RTL/sram_sp.sv $RTL/dot_unit.sv $RTL/nn_accel.sv
    hierarchy -check -top nn_accel
    blackbox *sram_sp*
    proc; flatten; opt_clean
    select -module nn_accel
    rename g_wm.u_wmem u_wmem
    rename g_act.u_act u_act
    select -clear
    expose -evert -sep __ t:*sram_sp*
    delete -output w:*__clk w:u_cfg__wdata w:u_cfg__be w:u_cfg__we
    delete -output w:u_bmem__wdata w:u_bmem__be w:u_bmem__we
    delete -output w:u_wmem__wdata w:u_wmem__be w:u_wmem__we
    delete -output w:u_act__wdata w:u_act__be w:u_act__we
    opt_clean -purge
    rename nn_accel nn_accel_logic
    check -assert
    write_verilog -noattr $OUT/nn_accel_logic.v
    tee -o $OUT/prep_ports.txt select -list i:* o:*
"
# no memory may be left inside, and none turned into flip-flops
! grep -q sram_sp $OUT/nn_accel_logic.v
echo "$OUT/nn_accel_logic.v: $(grep -c . $OUT/prep_ports.txt) ports"

# The same synthesis as syn/synth.sh (see there for why), plus what a layout
# needs: constants from tie cells instead of 1'b0 / 1'b1, and a buffer
# wherever one net has two names (an output that repeats another output or
# an input), which Verilog would write as an assign.
PERIOD=${1:-10000}
LIB=build/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
LIB_URL=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
mkdir -p build/pdk
[ -f $LIB ] || curl -sSfL -o $LIB $LIB_URL
yosys -q -l $OUT/syn_$PERIOD.log -p "
    read_verilog $OUT/nn_accel_logic.v
    hierarchy -check -top nn_accel_logic
    synth -top nn_accel_logic -flatten -run :fine
    techmap -map +/techmap.v -map +/choices/kogge-stone.v
    synth -top nn_accel_logic -noabc -run fine:
    dfflibmap -liberty $LIB
    abc -liberty $LIB -constr syn/abc.constr -script $PWD/syn/abc.script -D $PERIOD -dont_use sky130_fd_sc_hd__lpflow*
    setundef -zero
    hilomap -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
    opt_clean -purge
    splitnets
    insbuf -buf sky130_fd_sc_hd__buf_2 A X
    tee -o $OUT/syn_stat_$PERIOD.txt stat -liberty $LIB
    write_verilog -noattr $OUT/nn_accel_logic_syn.v
"
# logit_data is a signed port. Read back, a signed port of a netlist gets a
# second name for every bit (an assign again); in a netlist of cells the
# keyword means nothing, so it goes.
sed -i.bak -e 's/^\(  *output\) signed /\1 /' -e 's/^\(  *wire\) signed /\1 /' $OUT/nn_accel_logic_syn.v && rm $OUT/nn_accel_logic_syn.v.bak
! grep -q -E "signed|^ *assign" $OUT/nn_accel_logic_syn.v
grep -E "ABC: WireLoad" $OUT/syn_$PERIOD.log | tail -1 | sed 's/^ABC: *//'
grep -E "Chip area|sequential" $OUT/syn_stat_$PERIOD.txt
