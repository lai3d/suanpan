#!/bin/sh
# ChipFoundry's precheck (cf-precheck, what `cf precheck` runs) on the layout
# `make chip-caravel` left: the checks a design has to pass before the
# shuttle takes it. It runs here, in ChipFoundry's Docker image; nothing is
# sent anywhere and no account is needed.
#   usage: asic/precheck.sh [run] [cf-precheck arguments]     (from the repo root)
#   run: a run directory (default build/chip/runs/caravel)
#   e.g. asic/precheck.sh build/chip/runs/caravel lvs      one check only
# The project the precheck wants is put together in build/chip/precheck, in
# the layout of ChipFoundry's caravel_user_project:
#   gds/user_project_wrapper.gds        the run's layout
#   verilog/gl/user_project_wrapper.v   its netlist, with the supplies
#   verilog/rtl/user_defines.v          asic/user_defines.v, the pads' modes
#   lvs/user_project_wrapper/lvs_config.json   as ChipFoundry's SRAM example
#                                       has it: the macro is a box
# The image is for x86; on an Apple machine it is emulated (the rule decks
# take ten minutes there, LVS longer). The results are in
# build/chip/precheck/precheck_results/<time>/.
set -e
RUN=${1:-build/chip/runs/caravel}
[ $# -gt 0 ] && shift
IMAGE=${PRECHECK_IMAGE:-chipfoundry/mpw_precheck:latest}
PDK_ROOT=${PDK_ROOT:-$(ls -d "$HOME"/.ciel/ciel/sky130/versions/* | head -1)}
P=$PWD/build/chip/precheck
F=$RUN/final
[ -f $F/gds/user_project_wrapper.gds ] || { echo "no layout in $RUN: run make chip-caravel"; exit 1; }
rm -rf $P/gds $P/verilog $P/lvs
mkdir -p $P/gds $P/verilog/gl $P/verilog/rtl $P/lvs/user_project_wrapper
cp $F/gds/user_project_wrapper.gds $P/gds/
cp $F/pnl/user_project_wrapper.pnl.v $P/verilog/gl/user_project_wrapper.v
cp asic/user_defines.v $P/verilog/rtl/
cat > $P/lvs/user_project_wrapper/lvs_config.json <<END
{
    "TOP_SOURCE": "user_project_wrapper",
    "TOP_LAYOUT": "\$TOP_SOURCE",
    "EXTRACT_FLATGLOB": [""],
    "EXTRACT_ABSTRACT": ["*__fill_*", "*__fakediode_*", "*__tapvpwrvgnd_*", "*CF_SRAM_1024x32"],
    "LVS_FLATTEN": [""],
    "LVS_NOFLATTEN": [""],
    "LVS_IGNORE": [""],
    "LVS_SPICE_FILES": [
        "\$PDK_ROOT/\$PDK/libs.ref/sky130_fd_sc_hd/spice/sky130_ef_sc_hd__decap*.spice",
        "\$PDK_ROOT/\$PDK/libs.ref/sky130_fd_sc_hd/spice/sky130_fd_sc_hd.spice"
    ],
    "LVS_VERILOG_FILES": ["\$UPRJ_ROOT/verilog/gl/\$TOP_SOURCE.v"],
    "LAYOUT_FILE": "\$UPRJ_ROOT/gds/\$TOP_LAYOUT.gds"
}
END
docker run --rm --init --platform linux/amd64 -v "$P":"$P" -v "$PDK_ROOT":"$PDK_ROOT" \
    -e PDK_ROOT="$PDK_ROOT" -e PDK_PATH="$PDK_ROOT/sky130A" -e PDKPATH="$PDK_ROOT/sky130A" \
    $IMAGE bash -c "pip3 install --upgrade -q --root-user-action=ignore cf-precheck 2>/dev/null; exec cf-precheck -i $P -p $PDK_ROOT/sky130A -c /opt/caravel $*"
