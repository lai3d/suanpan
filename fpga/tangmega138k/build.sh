#!/bin/sh
# Build the Tang Mega 138K Pro design with Gowin's own tools (Gowin EDA; the
# open flow has no DDR3 PHY for this part), here or on another machine.
#   usage: [NET=build/charlm4-p32] [BAUD=2000000] [W_RING=0] [W_ORG=0] [MREG=1]
#          [OUT=build/mega] [MEGA_HOST=user@host [MEGA_PORT=22]] [GOWIN=~/gowin/V1.9.12.04]
#          [GW_OPTS="place_option=4"]   (set_option lines; "" for the tool's defaults)
#          fpga/tangmega138k/build.sh          (run from the repo root)
# NET is the compiled network's directory (any lanes). W_RING is the weight
# ring in words: 0 the largest layer rounded up to 1,024, else at least what
# tools/min_ring.py prints. With MEGA_HOST the sources go to
# ~/suanpan-mega/<name of OUT> on that machine by rsync, the tools run there
# over ssh, and the bitstream and reports come back; GOWIN is the install
# directory on the machine that runs them. The tools need a licence
# (IDE/bin/gwlicense.ini). The DDR3 IP is generated during the build and is
# not kept in this repository.
# The placement option is 4 by default: the 32-lane language model meets the
# 100 MHz user clock with it (100.01 MHz) and misses with the tool's default,
# 3 (96.9 MHz); the tool has no seed, and a small change to the design moves
# the result by several MHz either way, so read the line this script prints.
set -e
NET=${NET:-build/cnn}
OUT=${OUT:-build/mega}
BAUD=${BAUD:-2000000}
W_RING=${W_RING:-0}
W_ORG=${W_ORG:-0}
MREG=${MREG:-1}
GOWIN=${GOWIN:-'$HOME/gowin/V1.9.12.04'}
CLK_HZ=100000000
CPB=$((CLK_HZ / BAUD))
if [ $((CPB * BAUD)) -ne $CLK_HZ ]; then
    echo "BAUD=$BAUD does not divide $CLK_HZ Hz" >&2; exit 1
fi
[ -f $NET/net_params.vh ] || { echo "no compiled network in $NET" >&2; exit 1; }

# everything the build reads, in one directory that can be copied
S=$OUT/stage
rm -rf $S
mkdir -p $S/src $S/net
cp fpga/tangmega138k/sram_sp_gw5a.sv rtl/dot_unit.sv rtl/nn_accel.sv fpga/uart.sv fpga/ddr3_fetch.sv \
   fpga/tangmega138k/clkgen.sv fpga/tangmega138k/core.sv fpga/tangmega138k/top.sv \
   fpga/tangmega138k/tangmega138k.cst fpga/tangmega138k/tangmega138k.sdc $S/src/
cp $NET/*.hex $S/net/
[ -n "$(ls $NET/*.hex.split 2>/dev/null)" ] && cp $NET/*.hex.split $S/net/
# the images' paths become absolute ones on the machine that builds (go.sh
# writes src/net_params.vh: the tool finds an included file beside the source)
sed "s|\"$NET/|\"@ROOT@/net/|; s|\"$NET\"|\"@ROOT@/net\"|" $NET/net_params.vh > $S/net/net_params.vh.in
cat > $S/src/mega_cfg.vh <<CFG
localparam int MEGA_CPB = $CPB;
localparam int MEGA_RX_TIMEOUT = $((CLK_HZ / 8));
localparam int MEGA_W_RING = $W_RING;
localparam int MEGA_W_ORG = $W_ORG;
localparam bit MEGA_MREG = 1'b$MREG;
CFG
: > $S/opts.tcl
for o in ${GW_OPTS-place_option=4}; do echo "set_option -${o%%=*} ${o#*=}" >> $S/opts.tcl; done
cat > $S/run.tcl <<'TCL'
set root [pwd]
create_project -name mega -dir . -pn GW5AST-LV138FPG676AC1/I0 -device_version C -force
# the board's DDR3: 32 data bits of 16-bit parts, 15 row bits, 400 MHz, 1:4
create_ipc -name ddr3 -module_name DDR3_Memory_Interface_Top -file_name ddr3_memory_interface -force
set_property -dict {CONFIG.Dq_Width {32} CONFIG.Dram_Width {16} CONFIG.Row_Address {15} CONFIG.CLK_Ratio {1:4} CONFIG.Memory_Clock {400} CONFIG.CAS_Latency {6} CONFIG.tCKE_Period {10000} CONFIG.tRCD_Period {15000} CONFIG.tRFC_Period {260000} CONFIG.tRP_Period {15000} CONFIG.tRRD_Period {10000}} [get_ips DDR3_Memory_Interface_Top]
generate_target [get_ips DDR3_Memory_Interface_Top]
foreach f {sram_sp_gw5a.sv dot_unit.sv nn_accel.sv uart.sv ddr3_fetch.sv clkgen.sv core.sv top.sv tangmega138k.cst tangmega138k.sdc} {
    add_file $root/src/$f
}
set_option -top_module top
set_option -verilog_std sysv2017
# the UART's receive pin (N16) is one of the configuration (CPU) pins
set_option -use_cpu_as_gpio 1
set_option -output_base_name mega
# further options, from GW_OPTS
source $root/opts.tcl
run all
TCL
cat > $S/go.sh <<'GO'
#!/bin/sh
# run in the stage directory: go.sh <Gowin EDA directory>
set -e
sed "s|@ROOT@|$PWD|g" net/net_params.vh.in > src/net_params.vh
rm -rf mega
LD_PRELOAD=/lib/x86_64-linux-gnu/libfreetype.so.6 QT_QPA_PLATFORM=offscreen \
    "$1/IDE/bin/gw_sh" run.tcl > run.log 2>&1 || { tail -40 run.log; exit 1; }
[ -f mega/impl/pnr/mega.fs ] || { grep -E "ERROR|Error" run.log | head -40; tail -5 run.log; exit 1; }
GO
chmod +x $S/go.sh

if [ -n "$MEGA_HOST" ]; then
    R="suanpan-mega/$(basename $OUT)"
    SSH="ssh -p ${MEGA_PORT:-22} -o BatchMode=yes"
    $SSH $MEGA_HOST "mkdir -p $R"
    rsync -a --delete -e "$SSH" --exclude mega --exclude run.log --exclude src/net_params.vh $S/ $MEGA_HOST:$R/
    $SSH $MEGA_HOST "cd $R && ./go.sh $GOWIN" || FAIL=1
    rsync -a -e "$SSH" --include 'run.log' --include 'mega/' --include 'mega/impl/' \
        --include 'mega/impl/pnr/' --include 'mega/impl/gwsynthesis/' \
        --include 'mega/impl/pnr/mega.fs' --include 'mega/impl/pnr/mega.rpt.txt' \
        --include 'mega/impl/pnr/mega.tr' --include 'mega/impl/pnr/mega.log' \
        --include 'mega/impl/gwsynthesis/mega.log' --include 'mega/impl/gwsynthesis/mega_syn.rpt.html' \
        --exclude '*' $MEGA_HOST:$R/ $S/
    [ -z "$FAIL" ] || exit 1
else
    (cd $S && ./go.sh "$(eval echo $GOWIN)")
fi
cp $S/mega/impl/pnr/mega.fs $OUT/top.fs
cp $S/mega/impl/pnr/mega.rpt.txt $OUT/pnr.rpt.txt
[ -f $S/mega/impl/pnr/mega.tr ] && cp $S/mega/impl/pnr/mega.tr $OUT/timing.tr

echo "network: $NET"
echo "UART: $BAUD baud ($CPB clocks per bit)"
echo "weight ring: $W_RING (0: the largest layer rounded up to 1,024 words)"
echo "bitstream: $OUT/top.fs"
# the user clock (everything of ours runs on it) and the endpoints that miss
if [ -f $OUT/timing.tr ]; then
    grep -A8 "Max Frequency Summary" $OUT/timing.tr | awk '$2 == "clk_x1" {print "user clock: " $4 " (needs " $3 ")"}' | tail -1
    grep -E "Numbers of (Setup|Hold) Violated Endpoints" $OUT/timing.tr | tail -2 | sed 's/[<>]//g'
fi
