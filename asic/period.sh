#!/bin/bash
# The clock period a finished run allows, with the paths out of the SRAM
# macros (half a period) counted as such: asic/period.tcl in LibreLane's
# image, on the run's final layout and parasitics. About a minute.
#   asic/period.sh [run directory, default build/chip/runs/run]
set -e
cd "$(dirname "$0")/.."
RUN=${1:-build/chip/runs/run}
IMAGE=${IMAGE:-ghcr.io/librelane/librelane:3.0.17}
docker run --rm -v "$PWD/$RUN/final":/final:ro -v "$PWD/asic":/asic:ro \
    -v "$HOME/.ciel":/root/.ciel:ro $IMAGE openroad -exit -no_splash /asic/period.tcl \
    | tee "$RUN/period.log" | grep -A40 "^PERIOD"
