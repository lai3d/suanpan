# The clock period a finished layout allows, by kind of path (asic/period.sh).
# A path that starts at a flip-flop has the whole period; one that starts at
# an SRAM macro's data output starts at the falling edge and has half of it,
# so a slack s there costs 2 s of period. LibreLane's metrics give one worst
# slack for both, which says nothing about the period when the worst path is
# a half-period one. Paths from and to the ports are left out (their external
# delays are made up). The three corners use the same wire parasitics (nom);
# the macros have a typical-corner model only.
set pdk [lindex [lsort [glob /root/.ciel/ciel/sky130/versions/*/sky130A]] end]
set design [file rootname [file tail [glob /final/odb/*.odb]]]
define_corners tt ss ff
foreach {c lib} {tt tt_025C_1v80 ss ss_100C_1v60 ff ff_n40C_1v95} {
    read_liberty -corner $c $pdk/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__$lib.lib
    foreach m [glob -nocomplain $pdk/libs.ref/sky130_sram_macros/lib/*_TT_1p8V_25C.lib] {
        read_liberty -corner $c $m
    }
}
# chip_pads: the pads' models too (the clock comes in through one)
if { $design eq "chip_pads" } {
    foreach {c lib} {tt tt_tt_025C_1v80_3v30 ss ss_ss_100C_1v60_3v00 ff ff_ff_n40C_1v95_5v50} {
        read_liberty -corner $c $pdk/libs.ref/sky130_fd_io/lib/sky130_ef_io__gpiov2_pad_wrapped_$lib.lib
        read_liberty -corner $c /asic/pads_supply.lib
    }
}
read_db /final/odb/$design.odb
read_sdc /final/sdc/$design.sdc
foreach c {tt ss ff} { read_spef -corner $c /final/spef/nom/$design.nom.spef }

set clk [get_clocks clk]
set T [get_property $clk period]
set ins {}
foreach p [all_inputs] { if {[lsearch {clk clk_pad} [get_property $p name]] < 0} { lappend ins $p } }
set_false_path -from $ins
set_false_path -to [all_outputs]

proc worst {c opt} {
    global clk
    set p [lindex [find_timing_paths -corner $c -path_delay max $opt $clk -group_path_count 1] 0]
    if {$p eq ""} { return "" }
    return [sta::time_sta_ui [$p slack]]
}
puts "PERIOD clock $T ns"
foreach c {tt ss ff} {
    set r [worst $c -rise_from]
    set f [worst $c -fall_from]
    set pr [expr {$T - $r}]
    if {$f eq ""} {
        puts [format "PERIOD %s  from flip-flops: slack %+.2f -> %.2f ns;  no path from a falling edge" $c $r $pr]
        continue
    }
    set pf [expr {$T - 2 * $f}]
    set best [expr {$pr > $pf ? $pr : $pf}]
    puts [format "PERIOD %s  from flip-flops: slack %+.2f -> %.2f ns;  from memories (half period): slack %+.2f -> %.2f ns;  period %.2f ns (%.0f MHz)" \
        $c $r $pr $f $pf $best [expr {1000.0 / $best}]]
}
puts "PERIOD worst paths, typical corner:"
report_checks -corner tt -path_delay max -rise_from $clk -format short
report_checks -corner tt -path_delay max -fall_from $clk -format short
