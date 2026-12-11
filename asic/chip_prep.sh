#!/bin/sh
# Prepares chip_top (asic/chip_top.sv: an SPI slave around nn_chip, which is
# nn_accel sized to one compiled network, its memories SRAM macros of the
# PDK) for physical design: one flat netlist of SKY130 cells and macro
# instances.
#   usage: asic/chip_prep.sh [period_ps]      (run from the repo root)
#   NET=build/<network>   the network the memories are sized for (default build/cnn)
#   SRAM=cf               ChipFoundry's CF_SRAM_1024x32 (asic/sram_sp_cf.sv)
#                         instead of the PDK's OpenRAM macros
#   output, in build/chip:
#     chip_top_syn.v     the netlist, mapped the way syn/synth.sh maps
#     macros.txt         its macro instances: <instance> <macro>
#     macros/<macro>.v   a black box for each macro (ports only)
set -e
NET=${NET:-build/cnn}
PERIOD=${1:-10000}
OUT=build/chip
PY=${PY:-.venv/bin/python}
mkdir -p $OUT/macros

# black boxes: the macros' port lists, without the power pins (the flow
# connects those)
bb() {  # name data_bits address_bits mask_bits
    cat > $OUT/macros/$1.v <<END
(* blackbox *)
module $1 (
    input clk0, input csb0, input web0, input [$(($4 - 1)):0] wmask0,
    input [$(($3 - 1)):0] addr0, input [$(($2 - 1)):0] din0, output [$(($2 - 1)):0] dout0,
    input clk1, input csb1, input [$(($3 - 1)):0] addr1, output [$(($2 - 1)):0] dout1
);
endmodule
END
}
rm -f $OUT/macros/*.v
if [ "$SRAM" = cf ]; then
    SRAM_SP=asic/sram_sp_cf.sv
    MACRO_RE='CF_SRAM_[0-9x]+'
    cat > $OUT/macros/CF_SRAM_1024x32.v <<END
(* blackbox *)
module CF_SRAM_1024x32 (
    input CLKin, input EN, input R_WB, input [9:0] AD, input [31:0] BEN, input [31:0] DI,
    output [31:0] DO, input TM, input SM, input WLBI, input WLOFF,
    input ScanInCC, input ScanInDL, input ScanInDR, output ScanOutCC,
    input vpwrac, input vpwrpc
);
endmodule
END
else
    SRAM_SP=asic/sram_sp_sky130.sv
    MACRO_RE='sky130_sram_[a-z0-9_]+'
    bb sky130_sram_1kbyte_1rw1r_8x1024_8 8 10 1
    bb sky130_sram_1kbyte_1rw1r_32x256_8 32 8 4
    bb sky130_sram_2kbyte_1rw1r_32x512_8 32 9 4
fi
# and the cell asic/sram_sp_sky130.sv puts on each macro's clock
echo '(* blackbox *) module sky130_fd_sc_hd__clkbuf_16 (input A, output X); endmodule' > $OUT/ckbuf.v

# Elaborate and flatten; the macros then have names like
# u_chip.u_acc.g_wm.u_wmem.g_macro.g_r[1].g_c[0].g_k.u, which become u_wmem_r1_c0:
# a name without dots or brackets is one no tool has to escape. Their clock
# buffers (...g_c[0].u_ck) become ck_wmem_r1_c0.
yosys -q -l $OUT/elab.log -p "
    read_verilog -sv -I$NET $OUT/macros/*.v $OUT/ckbuf.v $SRAM_SP rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv asic/chip_top.sv
    hierarchy -check -top chip_top
    proc; flatten; opt_clean
    tee -o $OUT/macros_raw.txt select -list t:sky130_sram* t:CF_SRAM* t:sky130_fd_sc_hd__clkbuf_16
    write_rtlil $OUT/chip_top.il
"
sed -e 's|^chip_top/||' $OUT/macros_raw.txt | while read -r inst; do
    new=$(echo "$inst" | sed -e 's/^u_chip\.u_acc\.//' -e 's/^g_[a-z]*\.//' -e 's/\.g_macro\.g_r\[/_r/' -e 's/\]\.g_c\[/_c/' -e 's/\]\.[a-z0-9_.]*g_k\.u$//' -e 's/\]\.u$//' -e 's/^u_\(.*\)\]\.u_ck$/ck_\1/')
    echo "rename $inst $new"
done > $OUT/rename.ys
! grep -q '[].[]' <<END
$(awk '{print $3}' $OUT/rename.ys)
END
echo "$OUT: $(grep -c ' u_[a-z0-9_]*$' $OUT/rename.ys) macros"

# The same synthesis as syn/synth.sh and asic/prep.sh (see there).
LIB=build/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
LIB_URL=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
mkdir -p build/pdk
[ -f $LIB ] || curl -sSfL -o $LIB $LIB_URL
yosys -q -l $OUT/syn_$PERIOD.log -p "
    read_verilog $OUT/macros/*.v $OUT/ckbuf.v
    read_rtlil $OUT/chip_top.il
    select -module chip_top
    script $OUT/rename.ys
    select -clear
    hierarchy -check -top chip_top
    synth -top chip_top -flatten -run :fine
    techmap -map +/techmap.v -map +/choices/kogge-stone.v
    synth -top chip_top -noabc -run fine:
    dfflibmap -liberty $LIB
    abc -liberty $LIB -constr syn/abc.constr -script $PWD/syn/abc.script -D $PERIOD -dont_use sky130_fd_sc_hd__lpflow*
    setundef -zero
    hilomap -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
    opt_clean -purge
    splitnets
    insbuf -buf sky130_fd_sc_hd__buf_2 A X
    write_verilog -noattr $OUT/chip_top_map.v
"
# Cells nothing reads go: with the macros' second port unused and some of
# their data bits unconnected, mapping leaves buffers whose input has no
# driver. The cells' directions come from the library, which the pass above
# must not see (it would take the cells for modules to keep).
yosys -q -l $OUT/clean_$PERIOD.log -p "
    read_liberty -lib $LIB
    read_verilog $OUT/macros/*.v
    read_verilog $OUT/chip_top_map.v
    hierarchy -check -top chip_top
    opt_clean -purge
    check -assert
    tee -o $OUT/syn_stat_$PERIOD.txt stat -liberty $LIB
    write_verilog -noattr $OUT/chip_top_syn.v
"
rm $OUT/chip_top_map.v
sed -i.bak -e 's/^\(  *output\) signed /\1 /' -e 's/^\(  *wire\) signed /\1 /' $OUT/chip_top_syn.v && rm $OUT/chip_top_syn.v.bak
! grep -q -E "signed|^ *assign" $OUT/chip_top_syn.v
# <instance> <macro>, from the netlist itself
grep -E "^ *$MACRO_RE " $OUT/chip_top_syn.v | awk '{print $2, $1}' | sort > $OUT/macros.txt
test "$(grep -c . $OUT/macros.txt)" = "$(grep -c ' u_[a-z0-9_]*$' $OUT/rename.ys)"
test "$(grep -c -E '^ *sky130_fd_sc_hd__clkbuf_16 +ck_' $OUT/chip_top_syn.v)" = "$(grep -c . $OUT/macros.txt)"
grep -E "Chip area|sequential" $OUT/syn_stat_$PERIOD.txt
cat $OUT/macros.txt
