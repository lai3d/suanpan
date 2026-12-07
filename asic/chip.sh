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
set -e
IMAGE=${IMAGE:-ghcr.io/librelane/librelane:3.0.17}
TAG=${TAG:-run}
OUT=build/chip
PERIOD=${PERIOD:-12500}
if [ -n "$FROM" ]; then
    HOW="--from $FROM"
else
    HOW=--overwrite
    [ -n "$SKIP_PREP" ] || NET=${NET:-build/cnn} asic/chip_prep.sh $PERIOD
fi
cp ${CONFIG:-asic/chip_cnn.yaml} $OUT/config.yaml
cp asic/chip_top.sdc $OUT/chip_top.sdc
mkdir -p "$HOME/.ciel"
docker run --rm -v "$PWD/$OUT":/work -v "$HOME/.ciel":/root/.ciel -w /work \
    $IMAGE librelane --run-tag $TAG $HOW \
    -c CLOCK_PERIOD=$(echo "scale=3; $PERIOD / 1000" | bc) "$@" config.yaml
