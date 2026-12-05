#!/bin/sh
# Physical design of nn_accel's logic on SKY130 with LibreLane, in Docker.
#   usage: asic/run.sh [extra librelane arguments]      (from the repo root)
#   PERIOD=<ps>  clock period, for synthesis and for the flow (default 10000)
#   TAG=<name>   run directory build/asic/runs/<name>   (default: run)
#   LANES=16     the 16-lane datapath, in build/asic-p16
#   CONFIG=<f>   another configuration file (default asic/config.yaml)
# The image holds every tool (Yosys, OpenROAD, Magic, KLayout, Netgen); the
# PDK is downloaded once into ~/.ciel (about 1.3 GB).
set -e
IMAGE=${IMAGE:-ghcr.io/librelane/librelane:3.0.17}
LANES=${LANES:-8}
TAG=${TAG:-run}
OUT=build/asic$([ "$LANES" = 8 ] || echo "-p$LANES")
PERIOD=${PERIOD:-10000}
LANES=$LANES asic/prep.sh $PERIOD
cp ${CONFIG:-asic/config.yaml} $OUT/config.yaml
mkdir -p "$HOME/.ciel"
docker run --rm -v "$PWD/$OUT":/work -v "$HOME/.ciel":/root/.ciel -w /work \
    $IMAGE librelane --run-tag $TAG --overwrite \
    -c CLOCK_PERIOD=$(echo "scale=3; $PERIOD / 1000" | bc) "$@" config.yaml
