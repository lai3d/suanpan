# The slack of every net of a finished chip_pads at its slowest corner (slow
# cells, the widest wires' parasitics), without fill: one line "net slack"
# for asic/finish_wires.py, which takes those under a limit. Loaded as the
# flow's own timing step loads that corner; the worst slack printed here is
# the flow's for it.
#   openroad -exit asic/finish_slack.tcl     RUN=<run directory> OUT=<file>
set pdk [lindex [lsort [glob /root/.ciel/ciel/sky130/versions/*/sky130A]] end]
set run $::env(RUN)
read_liberty $pdk/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__ss_100C_1v60.lib
foreach m [glob $pdk/libs.ref/sky130_sram_macros/lib/*_TT_1p8V_25C.lib] { read_liberty $m }
read_liberty $pdk/libs.ref/sky130_fd_io/lib/sky130_ef_io__gpiov2_pad_wrapped_ss_ss_100C_1v60_3v00.lib
read_liberty /asic/pads_supply.lib
read_db $run/final/odb/chip_pads.odb
read_sdc $run/final/sdc/chip_pads.sdc
set_propagated_clock [all_clocks]
read_spef $run/final/spef/max/chip_pads.max.spef
puts [format "SLACK worst setup %.4f ns, hold %.4f ns (slow cells, widest wires, no fill)" \
    [sta::time_sta_ui [sta::worst_slack_cmd max]] [sta::time_sta_ui [sta::worst_slack_cmd min]]]
set f [open $::env(OUT) w]
foreach net [get_nets *] {
    foreach p [get_pins -quiet -of_objects $net -filter "direction==output"] {
        set s [get_property $p slack_max]
        if {$s ne "" && $s < 1e20} { puts $f "[get_property $net name] $s" }
        break
    }
}
close $f
