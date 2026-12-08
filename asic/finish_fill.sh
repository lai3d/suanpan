#!/bin/sh
# Metal and diffusion fill for a finished layout, with the PDK's generator
# (libs.tech/magic/generate_fill.py). Runs inside the flow's container, in
# the directory of the layout:   finish_fill.sh <top cell> [jobs]
# -> <top>_fill_pattern.gds.gz
#
# The generator's own parallel mode starts one Magic for each 700 um tile at
# once and does not look at how they end: with 8 GB three of twenty were
# killed for memory, their tiles were written empty, and it said "Done!".
# So its scripts are only written by it (-test) and run here, a few tiles at
# a time, and a tile without fill stops this script.
set -e
TOP=$1
JOBS=${2:-4}
MAGDIR=$PDK_ROOT/$PDK/libs.tech/magic
TECH=$MAGDIR/$PDK-GDS.tech
export MAGTYPE=mag
python3 $MAGDIR/generate_fill.py $TOP.gds -dist -test -keep > /dev/null
rm -f ${TOP}_fill_pattern*
# the layout cut into tiles, each flattened into a .mag file
magic -dnull -noconsole -T $TECH generate_fill.tcl < /dev/null > fill_tiles.log 2>&1
N=$(ls ${TOP}_fill_pattern_*_*.mag | wc -l)
# (the container has no sed or awk)
{ read SW; read SH; read XT; read YT; } < fill_gen_info.txt
[ "$N" -eq $((XT * YT)) ] || { echo "fill: $N tiles, not $XT x $YT"; exit 1; }
# the fill of each tile (the x after the name keeps Magic from loading the
# file as well as passing it to the script)
ls ${TOP}_fill_pattern_*_*.mag | xargs -P $JOBS -I{} sh -c \
    'magic -dnull -noconsole -T '$TECH' generate_fill_dist.tcl {}x < /dev/null > {}.log 2>&1 || echo "{}: Magic ended with $?" >> fill_failed.txt'
if [ -s fill_failed.txt ]; then cat fill_failed.txt; exit 1; fi
for f in ${TOP}_fill_pattern_*_*.mag; do
    g=${f%.mag}.gds
    # an empty GDS file is 150 bytes
    [ -f $g ] && [ $(wc -c < $g) -gt 1000 ] || { echo "fill: no fill in $g"; exit 1; }
done
rm -f ${TOP}_fill_pattern_*_*.mag ${TOP}_fill_pattern_*_*.mag.log
# the tiles put together
magic -dnull -noconsole -T $TECH generate_fill_final.tcl < /dev/null > fill_final.log 2>&1
[ -s ${TOP}_fill_pattern.gds.gz ] || { echo "fill: no ${TOP}_fill_pattern.gds.gz"; exit 1; }
rm -f ${TOP}_fill_pattern_*_*.gds generate_fill*.tcl fill_gen_info.txt
echo "fill: $N tiles -> ${TOP}_fill_pattern.gds.gz"
