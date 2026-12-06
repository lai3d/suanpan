#!/usr/bin/env python3
"""Summary of a LibreLane run of nn_accel_logic.
    usage: asic/report.py [run directory]   (default build/asic/runs/run)
Timing is given for paths between flip-flops only. The block's ports are
where its memories were cut off, and the flow gives each port a made-up
external delay (a fifth of the period), so the paths through them say
nothing about a chip in which the memories sit next to the logic.
For a run with SRAM macros (make chip) the slack is over paths of two kinds,
and the period comes from asic/period.sh, whose result is printed if there."""
import json
import sys

run = sys.argv[1] if len(sys.argv) > 1 else "build/asic/runs/run"
m = json.load(open(run + "/final/metrics.json"))
period = json.load(open(run + "/resolved.json"))["CLOCK_PERIOD"]

x0, y0, x1, y1 = (float(v) for v in str(m["design__die__bbox"]).split())
print(f"clock period          : {period} ns")
print(f"die                   : {x1 - x0:.0f} x {y1 - y0:.0f} um = {m['design__die__area'] / 1e6:.3f} mm2")
kinds = {k.split("class:")[1]: v for k, v in m.items() if k.startswith("design__instance__count__class:")}
print(f"cells                 : {m['design__instance__count__stdcell'] - kinds.get('tap_cell', 0):,} "
      f"(without well taps and fill), {m['design__instance__area__stdcell'] / 1e6:.3f} mm2, "
      f"{100 * m['design__instance__utilization__stdcell']:.0f}% of the core")
print("  of them             : " + ", ".join(
    f"{kinds.get(k, 0):,} {n}" for k, n in [
        ("sequential_cell", "flip-flops"), ("timing_repair_buffer", "timing-repair buffers"),
        ("clock_buffer", "clock buffers"), ("antenna_cell", "antenna diodes")]))
print(f"wire                  : {m['route__wirelength'] / 1e6:.2f} m")
print("register to register, worst slack (ns) and the period it implies:")
for c, name in [("nom_tt_025C_1v80", "typical 25C 1.80V"), ("nom_ss_100C_1v60", "slow   100C 1.60V"),
                ("nom_ff_n40C_1v95", "fast   -40C 1.95V")]:
    s = m[f"timing__setup_r2r__ws__corner:{c}"]
    h = m[f"timing__hold_r2r__ws__corner:{c}"]
    print(f"  {name}: setup {s:+.2f} -> {period - s:.2f} ns ({1000 / (period - s):.0f} MHz), hold {h:+.2f}")
print(f"worst over all corners: setup {m['timing__setup_r2r__ws']:+.2f}, hold {m['timing__hold_r2r__ws']:+.2f}, "
      f"{m['timing__setup_r2r_vio__count']} setup and {m['timing__hold_r2r_vio__count']} hold violations")
# With SRAM macros, "period - slack" is not the period: a path out of a macro
# starts at the falling edge. asic/period.sh sorts the paths by kind.
if m.get("design__instance__count__macros", 0):
    try:
        lines = [l.rstrip() for l in open(run + "/period.log") if l.startswith("PERIOD ")][:4]
        print("period by kind of path (asic/period.sh):")
        for l in lines[1:]:
            print("  " + l[len("PERIOD "):])
    except FileNotFoundError:
        print("  (with SRAM macros the worst path may have half a period: run asic/period.sh)")
print(f"power (typical, default activity): {1000 * m['power__total']:.1f} mW")
print("checks                : " + ", ".join(f"{n} {m.get(k, 'n/a')}" for k, n in [
    ("route__drc_errors", "routing DRC"), ("magic__drc_error__count", "Magic DRC"),
    ("klayout__drc_error__count", "KLayout DRC"), ("design__lvs_error__count", "LVS"),
    ("antenna__violating__nets", "antenna nets"), ("design__xor_difference__count", "XOR")]))
print(f"slew / capacitance    : {m['design__max_slew_violation__count']} / {m['design__max_cap_violation__count']} "
      f"violations (worst corner)")
