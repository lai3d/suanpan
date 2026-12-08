# The pad ring of chip_pads for LibreLane's OpenROAD.PadRing step (PAD_CFG
# in the configuration): the ring's supply nets, the pads of PAD_SOUTH,
# PAD_EAST, PAD_NORTH and PAD_WEST, corners, fillers, and a terminal on
# every bond pad. An entry of those lists is "<instance> <position>", the
# position being the pad's lower or left edge along its side, in um from the
# die's corner. LibreLane's own (common/pad_cfg.tcl) spreads the pads evenly,
# for PDKs whose pads lie the other way up; the SKY130 cells have their core
# edge at y = 0, so the rows are turned round here (R180), and the positions
# are given because a vccd or vssd pad must sit centred on a stripe of the
# power grid of its own net (see asic/pdn_cfg.tcl).
set block [ord::get_db_block]

# The ring's nets. vccd1 and vssd1 are the core's (VDD_NETS, GND_NETS); the
# others exist only in the ring and are connected by pin name. VCCHIB is on
# vccd1 and VSWITCH on vddio: the "connect" fillers (conn_*) join those buses.
foreach {net type} {vddio POWER vddio_q POWER vdda POWER vssio GROUND vssio_q GROUND vssa GROUND} {
    if { [$block findNet $net] == "NULL" } {
        set n [odb::dbNet_create $block $net]
        $n setSpecial
        $n setSigType $type
    }
}
proc ring_connections {} {
    foreach {net pins type} {
        vccd1   {^(VCCD|VCCHIB)$}   -power
        vddio   {^(VDDIO|VSWITCH)$} -power
        vddio_q {^VDDIO_Q$}         -power
        vdda    {^VDDA$}            -power
        vssd1   {^VSSD$}            -ground
        vssio   {^VSSIO$}           -ground
        vssio_q {^VSSIO_Q$}         -ground
        vssa    {^VSSA$}            -ground
    } {
        add_global_connection -net $net -inst_pattern {.*} -pin_pattern $pins $type
    }
}
# The fillers that join them are not in the netlist (a cell without a port):
# every conn_* named in a side's list is made here.
set conn [[ord::get_db] findMaster sky130_ef_io__connect_vcchib_vccd_and_vswitch_vddio_slice_20um]
foreach side {PAD_SOUTH PAD_EAST PAD_NORTH PAD_WEST} {
    foreach entry $::env($side) {
        set name [lindex $entry 0]
        if { [string match conn_* $name] && [$block findInst $name] == "NULL" } {
            odb::dbInst_create $block $conn $name
        }
    }
}
source $::env(SCRIPTS_DIR)/openroad/common/set_global_connections.tcl
ring_connections
set_global_connections

set die_w [expr {[lindex $::env(DIE_AREA) 2] - [lindex $::env(DIE_AREA) 0]}]
set die_h [expr {[lindex $::env(DIE_AREA) 3] - [lindex $::env(DIE_AREA) 1]}]
set units [$block getDefUnits]
set corner [pad::find_site $::env(PAD_CORNER_SITE_NAME)]
set corner_w [expr {double([$corner getWidth]) / $units}]
set corner_h [expr {double([$corner getHeight]) / $units}]

make_io_sites \
    -horizontal_site $::env(PAD_SITE_NAME) \
    -vertical_site $::env(PAD_SITE_NAME) \
    -corner_site $::env(PAD_CORNER_SITE_NAME) \
    -offset $::env(PAD_EDGE_SPACING) \
    -rotation_horizontal R180 -rotation_vertical R180 -rotation_corner R180

foreach {side row len first} [list \
    PAD_SOUTH IO_SOUTH $die_w $corner_w  PAD_NORTH IO_NORTH $die_w $corner_w \
    PAD_WEST  IO_WEST  $die_h $corner_h  PAD_EAST  IO_EAST  $die_h $corner_h] {
    set from [expr {$first + $::env(PAD_EDGE_SPACING)}]
    foreach entry $::env($side) {
        lassign $entry name pos
        set inst [$block findInst $name]
        if { $inst == "NULL" || ![string is double -strict $pos] } {
            puts stderr "\[ERROR\] $side: '$entry' is not an instance and a position"
            exit 1
        }
        set master [$inst getMaster]
        set to [expr {$pos + double([$master getWidth]) / $units}]
        if { $pos < $from || $to > $len - $first - $::env(PAD_EDGE_SPACING) } {
            puts stderr "\[ERROR\] $side: $name at $pos overlaps the pad before it or a corner"
            exit 1
        }
        place_pad -row $row -location $pos $name -master [$master getName]
        set from $to
    }
}

place_corners $::env(PAD_CORNER)
foreach row {IO_NORTH IO_SOUTH IO_WEST IO_EAST} {
    place_io_fill -row $row {*}$::env(PAD_FILLERS)
}
# corners and fillers have the ring's pins too
ring_connections
global_connect
connect_by_abutment
# What is left for connect_by_abutment are the two analog buses (AMUXBUS_A,
# AMUXBUS_B), which nothing here uses: it makes each a signal net round the
# whole ring. The placer's congestion estimate spreads every signal net over
# its bounding box, here the die, which puts every tile under a pad (no
# routing capacity, so already at 100%) over 100%: 22,000 more congested
# tiles, and five more passes of cell inflation than the same core takes
# without pads. They are typed as supplies, which that estimate leaves out,
# and which they are closer to: bars of metal that are never routed.
foreach net [$block getNets] {
    if { [string match *AMUXBUS* [$net getName]] } {
        $net setSigType GROUND
    }
}

foreach side {PAD_SOUTH PAD_EAST PAD_NORTH PAD_WEST} {
    foreach entry $::env($side) {
        set name [lindex $entry 0]
        set master [[[$block findInst $name] getMaster] getName]
        foreach master_pin $::env(PAD_PLACE_IO_TERMINALS) {
            lassign [split $master_pin /] m pin
            if { $m == $master } {
                place_io_terminals $name/$pin
            }
        }
    }
}
remove_io_rows
