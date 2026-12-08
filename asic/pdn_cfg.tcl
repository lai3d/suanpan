# The power grid of chip_pads (PDN_CFG in the configuration): LibreLane's
# own, with the core ring joined to the supply pads through their metal 3
# pins only. Those are the pins a vccd or vssd pad has on its core edge, 24
# um wide. Without the layer named, the ring is joined to every pin of its
# nets on its own layers, which are the ends of the ring's buses in every
# pad and filler, and vssd, whose bus lies behind three others, gets nothing.
# A pin is only joined to a layer the grid may connect its own layer to,
# hence the two connections at the end: a pad on the west or east meets the
# ring's vertical side (metal 4), one on the south or north its horizontal
# side (metal 5).
rename add_pdn_ring add_pdn_ring_as_given
proc add_pdn_ring {args} {
    add_pdn_ring_as_given {*}$args -connect_to_pad_layers met3
}
source $::env(SCRIPTS_DIR)/openroad/common/pdn_cfg.tcl
add_pdn_connect -grid stdcell_grid -layers "met3 $::env(PDN_VERTICAL_LAYER)"
add_pdn_connect -grid stdcell_grid -layers "met3 $::env(PDN_HORIZONTAL_LAYER)"

# A stripe of the grid that crosses such a metal 3 strap of its own net is
# joined to it, and then lengthened to cover the strap from end to end,
# which takes it into the pad, over the ring's buses (the pads are black
# boxes to LVS, which sees nothing of it; Magic's extraction reports
# "illegal overlap", obsm4 and metal4). So a vccd or vssd pad is placed with
# a stripe of its net between its two pins, where there is no strap
# (asic/chip_cnn_pads.yaml), and nothing of the grid may end up outside the ring:
rename pdngen pdngen_as_given
proc pdngen {args} {
    pdngen_as_given {*}$args
    set block [ord::get_db_block]
    set layers [list $::env(PDN_VERTICAL_LAYER) $::env(PDN_HORIZONTAL_LAYER)]
    set ring [list]
    set boxes [list]
    foreach name "$::env(VDD_NETS) $::env(GND_NETS)" {
        foreach swire [[$block findNet $name] getSWires] {
            foreach box [$swire getWires] {
                if { [$box isVia] || [lsearch $layers [[$box getTechLayer] getName]] < 0 } {
                    continue
                }
                set r [list [$box xMin] [$box yMin] [$box xMax] [$box yMax]]
                if { [$box getWireShapeType] != "RING" } {
                    lappend boxes [concat $r $name [[$box getTechLayer] getName]]
                } elseif { $ring == "" } {
                    set ring $r
                } else {
                    lassign $ring x0 y0 x1 y1
                    lassign $r a0 b0 a1 b1
                    set ring [list [expr {min($x0, $a0)}] [expr {min($y0, $b0)}] [expr {max($x1, $a1)}] [expr {max($y1, $b1)}]]
                }
            }
        }
    }
    # the rings of all the nets together: a stripe ends at the outermost
    lassign $ring x0 y0 x1 y1
    set u [expr {double([$block getDefUnits])}]
    set bad 0
    foreach box $boxes {
        lassign $box a0 b0 a1 b1 name layer
        if { $a0 < $x0 || $b0 < $y0 || $a1 > $x1 || $b1 > $y1 } {
            puts stderr "\[ERROR\] $name: a $layer stripe leaves the core ring, ([expr {$a0 / $u}] [expr {$b0 / $u}]) to ([expr {$a1 / $u}] [expr {$b1 / $u}]): a supply pad's strap lies under it"
            incr bad
        }
    }
    if { $bad } {
        error "$bad stripes of the power grid reach into the pads"
    }
}
