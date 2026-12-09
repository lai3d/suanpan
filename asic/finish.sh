#!/bin/sh
# A seal ring and fill for a finished layout of chip_pads, and the checks of
# the result. LibreLane's Chip flow has steps for these that do nothing for
# SKY130; the PDK has the generators (libs.tech/magic), which are run here
# in the flow's container, the fill's after asic/finish_fill2.py, whose
# fill follows the gaps between the wires of the core. The fill is then
# taken away from the nets with little slack (asic/finish_trim.py), and at
# the end the flow's extraction and timing steps run again on the layout
# with the die's fill in it (asic/finish_rc.py, asic/finish_rc_def.py).
#   usage: asic/finish.sh [run directory]     (from the repo root)
#          default build/chip/runs/pads; the result is build/chip/finish
#          (the run has to be in <somewhere>/runs/, with what the flow was
#          given beside runs/, as asic/chip.sh leaves it)
#   SLACK=<ns> nets under this slack at the slowest corner get no fill
#              beside them (default 1.5)
#   JOBS=<n>   fill tiles made at once (default 4; each Magic takes about 1 GB)
# -> build/chip/finish/chip_die.gds: the run's chip_pads, unchanged, at
#    (6, 6), its two fills, and the ring round them
#    build/chip/finish/timing: the timing with the fill (sta/summary.rpt)
#    and its parasitics (rcx/)
# Exits non-zero if a check finds anything; asic/finish_report.py prints
# what.
set -e
IMAGE=${IMAGE:-ghcr.io/librelane/librelane:3.0.17}
RUN=${1:-build/chip/runs/pads}
TOP=chip_pads
OUT=build/chip/finish
JOBS=${JOBS:-4}
SLACK=${SLACK:-1.5}
BASE=$(dirname $(dirname $RUN))
R=/work/runs/$(basename $RUN)
# the last of each: a run continued from a step has the earlier ones too
RCX=$(cd $RUN && ls -d *-openroad-rcx | sort -n | tail -1)
STA=$(cd $RUN && ls -d *-openroad-stapostpnr | sort -n | tail -1)
[ -f $RUN/$RCX/config.json ] && [ -f $RUN/$STA/config.json ] || { echo "no extraction and timing steps in $RUN"; exit 1; }
# the two steps check that everything the flow was given is still there
for f in pads/sky130_ef_io.lef pads/pads.gds pads/pads_bb.v pads_supply.lib chip_pads.sdc; do
    [ -f $BASE/$f ] || { echo "no $BASE/$f: asic/pads_prep.sh makes pads/, asic/chip.sh copies the rest"; exit 1; }
done
GDS=$RUN/final/gds/$TOP.gds
[ -f $GDS ] || { echo "no $GDS: make chip-pads first"; exit 1; }
# the PDK the run used, as the container sees it, and the die's size
PDK_ROOT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['PDK_ROOT'])" $RUN/resolved.json)
SIZE=$(python3 -c "
import csv, sys
m = dict(r[:2] for r in csv.reader(open(sys.argv[1])) if len(r) > 1)
x0, y0, x1, y1 = map(float, m['design__die__bbox'].split())
assert x0 == 0 and y0 == 0
print(x1, y1, m['design__core__bbox'].replace(' ', ','))" $RUN/final/metrics.csv)
CORE=${SIZE##* }
SIZE=${SIZE% *}
rm -rf $OUT
mkdir -p $OUT/fill $OUT/chip $OUT/timing
cp $GDS $OUT/chip/
MAGDIR=$PDK_ROOT/sky130A/libs.tech/magic
D="docker run --rm -v $PWD/$OUT:/work -v $PWD/asic:/asic:ro -v $HOME/.ciel:/root/.ciel -e PDK_ROOT=$PDK_ROOT -e PDK=sky130A -w /work $IMAGE"
# for the timing: the flow's directory where the run's files say it is
T="docker run --rm -v $PWD/$BASE:/work -v $PWD/$OUT/timing:/timing -v $PWD/asic:/asic:ro -v $HOME/.ciel:/root/.ciel -w /work $IMAGE"

echo "seal ring for $SIZE um"
$D python3 $MAGDIR/seal_ring_generator/sky130_gen_sealring.py $SIZE seal -force > $OUT/seal.log 2>&1
[ -s $OUT/seal/advSeal_6um_gen.gds ] || { tail $OUT/seal.log; exit 1; }

# fill that follows the gaps between the wires, in the core; the generator
# then works on the chip with that fill in it and keeps away from it
echo "fill among the wires of the core ($CORE)"
$D klayout -b -r /asic/finish_fill2.py -rd input=chip/$TOP.gds -rd top=$TOP -rd core=$CORE \
    -rd out=fill2.gds -rd both=fill/$TOP.gds -rd threads=$JOBS > $OUT/fill2.log 2>&1 || { tail $OUT/fill2.log; exit 1; }
cat $OUT/fill2.log
echo "the generator's fill (about ten minutes)"
$D sh -c "cd fill && sh /asic/finish_fill.sh $TOP $JOBS"

# no fill beside the nets with little slack
echo "fill taken away from the nets under $SLACK ns of slack"
$T sh -c "RUN=$R OUT=/timing/slack.txt openroad -exit -no_splash /asic/finish_slack.tcl" > $OUT/timing/slack.log 2>&1 ||
    { tail $OUT/timing/slack.log; exit 1; }
grep "^SLACK" $OUT/timing/slack.log
$T sh -c "IN=$R/final/odb/$TOP.odb NETS=/timing/slack.txt MAX=$SLACK OUT=/timing/wires.txt \
    openroad -python -exit -no_splash /asic/finish_wires.py" > $OUT/timing/wires.log 2>&1 ||
    { tail $OUT/timing/wires.log; exit 1; }
tail -1 $OUT/timing/wires.log
$D klayout -b -r /asic/finish_trim.py -rd wires=timing/wires.txt \
    -rd files=fill/${TOP}_fill_pattern.gds.gz:fill/pattern.gds,fill2.gds:fill/fill2.gds > $OUT/timing/trim.log 2>&1 ||
    { tail $OUT/timing/trim.log; exit 1; }
cat $OUT/timing/trim.log

$D klayout -b -r /asic/finish_gds.py -rd chip=chip/$TOP.gds -rd top=$TOP \
    -rd fill=fill/pattern.gds -rd fill2=fill/fill2.gds -rd seal=seal/advSeal_6um_gen.gds \
    -rd out=chip_die.gds -rd die=chip_die
rm -rf $OUT/fill $OUT/chip $OUT/fill2.gds

echo "the PDK's rule deck (about twelve minutes)"
$D klayout -b -zz -r $PDK_ROOT/sky130A/libs.tech/klayout/drc/sky130A_mr.drc \
    -rd input=/work/chip_die.gds -rd topcell=chip_die -rd report=/work/drc.lyrdb \
    -rd feol=1 -rd beol=1 -rd floating_metal=0 -rd offgrid=1 -rd seal=1 -rd threads=$JOBS > $OUT/drc.log 2>&1
echo "the fill against the layout"
$D klayout -b -zz -r /asic/finish_fill.drc -rd input=/work/chip_die.gds -rd top=chip_die \
    -rd report=/work/fill.lyrdb -rd threads=$JOBS > $OUT/fill.log 2>&1
echo "density (about ten minutes)"
$D python3 $MAGDIR/check_density.py chip_die.gds > $OUT/density.log 2>&1

# The flow's extraction and timing steps once more, on the layout with the
# die's fill in it as grounded metal. The steps are run from the run's own
# record of them, with the layout and then the parasitics exchanged.
echo "extraction and timing with the fill (about fifteen minutes)"
$D klayout -b -r /asic/finish_rc.py -rd input=chip_die.gds -rd chip=$TOP -rd out=timing > $OUT/timing/rc.log 2>&1 ||
    { tail $OUT/timing/rc.log; exit 1; }
python3 asic/finish_report.py --states $RUN/$RCX/state_in.json $RUN/$STA/state_in.json $OUT/timing $TOP
$T sh -c "IN=$(cat $OUT/timing/odb.txt) DIR=/timing OUT=/timing/fill.def \
    openroad -python -exit -no_splash /asic/finish_rc_def.py" >> $OUT/timing/rc.log 2>&1 || { tail $OUT/timing/rc.log; exit 1; }
tail -1 $OUT/timing/rc.log
for step in "OpenROAD.RCX $RCX rcx" "OpenROAD.STAPostPNR $STA sta"; do
    set -- $step
    $T python3 -m librelane.steps run --id $1 -c $R/$2/config.json -i /timing/$3_in.json -o /timing/$3 \
        --hide-progress-bar --log-level VERBOSE > $OUT/timing/$3.log 2>&1 || { tail -30 $OUT/timing/$3.log; exit 1; }
done
rm -f $OUT/timing/fill.def $OUT/timing/fill_*.bin $OUT/timing/odb.txt
python3 asic/finish_report.py $OUT $RUN/$STA
