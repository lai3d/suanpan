#!/bin/sh
# A seal ring and fill for a finished layout of chip_pads, and the checks of
# the result. LibreLane's Chip flow has steps for these that do nothing for
# SKY130; the PDK has the generators (libs.tech/magic), which are run here
# in the flow's container, the fill's after asic/finish_fill2.py, whose
# fill follows the gaps between the wires of the core.
#   usage: asic/finish.sh [run directory]     (from the repo root)
#          default build/chip/runs/pads; the result is build/chip/finish
#   JOBS=<n>   fill tiles made at once (default 4; each Magic takes about 1 GB)
# -> build/chip/finish/chip_die.gds: the run's chip_pads, unchanged, at
#    (6, 6), its two fills, and the ring round them
# Exits non-zero if a check finds anything; asic/finish_report.py prints
# what.
set -e
IMAGE=${IMAGE:-ghcr.io/librelane/librelane:3.0.17}
RUN=${1:-build/chip/runs/pads}
TOP=chip_pads
OUT=build/chip/finish
JOBS=${JOBS:-4}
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
mkdir -p $OUT/fill $OUT/chip
cp $GDS $OUT/chip/
MAGDIR=$PDK_ROOT/sky130A/libs.tech/magic
D="docker run --rm -v $PWD/$OUT:/work -v $PWD/asic:/asic:ro -v $HOME/.ciel:/root/.ciel -e PDK_ROOT=$PDK_ROOT -e PDK=sky130A -w /work $IMAGE"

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

$D klayout -b -r /asic/finish_gds.py -rd chip=chip/$TOP.gds -rd top=$TOP \
    -rd fill=fill/${TOP}_fill_pattern.gds.gz -rd fill2=fill2.gds -rd seal=seal/advSeal_6um_gen.gds \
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
python3 asic/finish_report.py $OUT
