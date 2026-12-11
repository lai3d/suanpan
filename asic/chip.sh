#!/bin/sh
# Physical design of chip_top (the SPI slave around nn_accel sized to one
# network, with its SRAM macros) on SKY130 with LibreLane, in Docker.
#   usage: asic/chip.sh [extra librelane arguments]      (from the repo root)
#   NET=build/<network>   default build/cnn
#   CONFIG=<file>         the floorplan for that network (default asic/chip_cnn.yaml)
#   PERIOD=<ps>           clock period (default 12500)
#   TAG=<name>            run directory build/chip/runs/<name> (default: run)
#   FROM=<step>           continue that run from a step (Magic.WriteLEF ...),
#                         with the netlist as it is
#   PADS=1                chip_pads instead: chip_top in its ring of pads
#                         (asic/pads_prep.sh, asic/chip_cnn_pads.yaml), in
#                         build/chip/runs/pads
#   CARAVEL=1             user_project_wrapper instead: chip_top in the
#                         shuttle's frame (asic/caravel_wrap.py,
#                         asic/chip_cnn_caravel.yaml), in build/chip/runs/caravel,
#                         with ChipFoundry's SRAM macro (SRAM=cf; `make cf-sram`
#                         fetches it into build/ip)
#   SRAM=cf               that macro in place of the PDK's (asic/chip_prep.sh)
set -e
IMAGE=${IMAGE:-ghcr.io/librelane/librelane:3.0.17}
TAG=${TAG:-${PADS:+pads}}
TAG=${TAG:-${CARAVEL:+caravel}}
TAG=${TAG:-run}
OUT=build/chip
PERIOD=${PERIOD:-12500}
SRAM=${SRAM:-${CARAVEL:+cf}}
CF_SRAM=${CF_SRAM:-build/ip/CF_SRAM_1024x32}
if [ "$SRAM" = cf ]; then
    [ -f $CF_SRAM/lef/CF_SRAM_1024x32.lef ] || { echo "no $CF_SRAM: run make cf-sram"; exit 1; }
    mkdir -p $OUT/ip/CF_SRAM_1024x32
    for d in gds lef lib; do
        rm -rf $OUT/ip/CF_SRAM_1024x32/$d
        cp -R $CF_SRAM/$d $OUT/ip/CF_SRAM_1024x32/$d
    done
fi
if [ -n "$FROM" ]; then
    HOW="--from $FROM"
else
    HOW=--overwrite
    [ -n "$SKIP_PREP" ] || SRAM=$SRAM NET=${NET:-build/cnn} asic/chip_prep.sh $PERIOD
    [ -z "$PADS" ] || asic/pads_prep.sh
    [ -z "$CARAVEL" ] || ${PY:-.venv/bin/python} asic/caravel_wrap.py $OUT/chip_top_syn.v $OUT/user_project_wrapper_syn.v
fi
rm -f $OUT/config.yaml
if [ -n "$PADS" ]; then
    cp ${CONFIG:-asic/chip_cnn_pads.yaml} $OUT/config.yaml
    (cd $OUT && rm -f pad_cfg.tcl pdn_cfg.tcl pads_supply.lib chip_pads.sdc)
    cp asic/pad_cfg.tcl asic/pdn_cfg.tcl asic/pads_supply.lib asic/chip_pads.sdc $OUT/
elif [ -n "$CARAVEL" ]; then
    cp ${CONFIG:-asic/chip_cnn_caravel.yaml} $OUT/config.yaml
    (cd $OUT && rm -f chip_caravel.sdc user_project_wrapper.def pdn_caravel.tcl)
    cp asic/chip_caravel.sdc asic/user_project_wrapper.def asic/pdn_caravel.tcl $OUT/
else
    cp ${CONFIG:-asic/chip_cnn.yaml} $OUT/config.yaml
    cp asic/chip_top.sdc $OUT/chip_top.sdc
fi
mkdir -p "$HOME/.ciel"
# Docker Desktop has shown the container a file that was just overwritten at
# its old length: a longer config.yaml lost its last settings, without a
# word. So what the container reads is compared with what is here.
SUM="cat config.yaml *.sdc *.tcl 2>/dev/null | cksum"
[ "$(cd $OUT && eval "$SUM")" = "$(docker run --rm -v "$PWD/$OUT":/work -w /work $IMAGE sh -c "$SUM")" ] ||
    { echo "the container does not see $OUT as it is: restart Docker Desktop"; exit 1; }
docker run --rm -v "$PWD/$OUT":/work -v "$HOME/.ciel":/root/.ciel -w /work \
    $IMAGE librelane --run-tag $TAG $HOW \
    -c CLOCK_PERIOD=$(echo "scale=3; $PERIOD / 1000" | bc) "$@" config.yaml
NL=$OUT/runs/$TAG/final/nl/chip_pads.nl.v
if [ -n "$PADS" ] && [ -f $NL ]; then
    python3 asic/pads_check.py $NL
fi
# Magic's two checks do not stop a run with ChipFoundry's macro (the yaml
# says why): what they found has to be inside the macros.
if [ "$SRAM" = cf ] && [ -d $OUT/runs/$TAG/final/def ] && ls $OUT/runs/$TAG/*-magic-drc >/dev/null 2>&1; then
    python3 asic/macro_drc.py $OUT/runs/$TAG
fi
