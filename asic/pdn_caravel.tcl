# The power grid of user_project_wrapper with ChipFoundry's SRAM macros
# (PDN_CFG in asic/chip_cnn_caravel.yaml): LibreLane's own, and on each
# macro a set of metal 3 stripes of its own.
#
# The macro's supply pins are metal 2, stripes that run across it, and it
# has nothing above metal 3; the frame's grid is metal 4 (vertical) and
# metal 5. LibreLane's script joins a macro's pins to the grid's two layers
# only, which suits a macro with pins on metal 4. So the macros are placed
# turned a quarter (their metal 2 stripes then run up the macro), metal 3
# stripes cross them, and the frame's metal 4 stripes, which pass over the
# macro, cross those: ChipFoundry's own example (caravel_user_sram) does
# the same inside a block of its own.
#
# The stripes are 40 um apart, vccd1 from 10 um above the macro's lower
# edge and vssd1 20 um above each: the macro has one piece of metal 3, a
# line across its middle (193.8 to 194.1 um up), and the nearest stripes
# are 2 um below it and 16 um above.
source $::env(SCRIPTS_DIR)/openroad/common/pdn_cfg.tcl
add_pdn_stripe -grid macro -layer met3 -width 1.76 -pitch 40 -offset 10 -spacing 18.24 \
    -starts_with POWER
add_pdn_connect -grid macro -layers "met2 met3"
add_pdn_connect -grid macro -layers "met3 $::env(PDN_VERTICAL_LAYER)"
