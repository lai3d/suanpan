#!/usr/bin/env python3
"""What the checks of asic/finish.sh found:
    asic/finish_report.py [build/chip/finish [the run's timing step directory]]

Four results: the PDK's rule deck on the finished die, the fill against the
layout (asic/finish_fill.drc), the PDK's density check, which gives each
layer's density over the whole die and in every 700 um window, stepped by
70 um, and the flow's timing step on the layout with the fill in it as
grounded metal (timing/sta), beside the run's own, which is without fill.
Exits non-zero if any of them found something: for the timing, a setup or
hold violation at any corner.

    asic/finish_report.py --states <rcx state_in> <sta state_in> <dir> <top>
writes the two steps' inputs for the run with fill instead (asic/finish.sh)."""
import collections
import json
import re
import sys
from pathlib import Path

# the limits of the PDK's check_density.py. Its own error lines are what is
# counted: it prints three digits of a window's density and compares more.
LIMITS = {"FOM": (0.33, 0.57), "POLY": (None, None), "LI": (0.35, 0.60), "MET1": (0.35, 0.60),
          "MET2": (0.35, 0.60), "MET3": (0.35, 0.60), "MET4": (0.35, 0.60), "MET5": (0.45, 0.76)}


def items(path):
    """Violations in a KLayout report, by rule."""
    text = path.read_text()
    return collections.Counter(re.findall(r"<item>.*?<category>'?([^<']*)'?</category>", text, re.S))


def density(path):
    """(whole-die density, window densities, errors) by layer from
    check_density.py's output; errors are [windows too low, too high, whole die]."""
    whole, windows, layer, in_whole = {}, collections.defaultdict(dict), None, False
    errors = collections.defaultdict(lambda: [0, 0, 0])
    for line in path.read_text().splitlines():
        if line.startswith("Whole-chip"):
            in_whole = True
        m = re.match(r"(\w+) Density:\s*([\d.]+)?$", line)
        if m:
            layer = m.group(1)
            if in_whole and m.group(2):
                whole[layer] = float(m.group(2))
        m = re.match(r"Tile \((\d+), (\d+)\):\s+([\d.]+)", line)
        if m and not in_whole:
            windows[layer][(int(m.group(1)), int(m.group(2)))] = float(m.group(3))
        m = re.match(r"\*\*\*Error:\s+(\w+) Density ([<>])", line)
        if m:
            errors[m.group(1)][2 if in_whole else m.group(2) == ">"] += 1
    return whole, windows, errors


def states(rcx, sta, out, top):
    """The extraction step's input with the DEF that has the fill, the timing
    step's with the parasitics that come of it; the database the DEF is to be
    made from goes to odb.txt."""
    s = json.load(open(rcx))
    Path(out, "odb.txt").write_text(s["odb"] + "\n")
    s["def"] = "/timing/fill.def"
    Path(out, "rcx_in.json").write_text(json.dumps(s, indent=1))
    s = json.load(open(sta))
    assert sorted(s["spef"]) == ["max_*", "min_*", "nom_*"], s["spef"]
    s["spef"] = {k: f"/timing/rcx/{k[:3]}/{top}.{k[:3]}.spef" for k in s["spef"]}
    Path(out, "sta_in.json").write_text(json.dumps(s, indent=1))


def timing(path):
    """The rows of a timing step's summary.rpt by corner: hold slack, hold
    violations, setup slack, setup violations, max cap, max slew."""
    rows = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("│"):
            c = [x.strip() for x in line.strip("│").split("│")]
            rows[c[0]] = (float(c[1]), int(c[4]), float(c[6]), int(c[9]), int(c[11]), int(c[12]))
    return rows


def report_timing(out, run):
    """Prints both tables side by side; returns the violations with fill."""
    file = out / "timing" / "sta" / "summary.rpt"
    if not file.exists():
        print("timing with the fill: no result (timing/sta/summary.rpt)")
        return 1
    fill = timing(file)
    base = timing(run / "summary.rpt") if run else {}
    if len(fill) != 10 or (base and fill.keys() != base.keys()):
        print("timing with the fill: not the nine corners and their sum in", file)
        return 1
    print("timing with the fill as grounded metal (without it), ns:")
    bad = 0
    for corner, (hold, nhold, setup, nsetup, cap, slew) in fill.items():
        b = base.get(corner)
        was = (lambda i, f: f" ({b[i]:{f}})") if b else (lambda i, f: "")
        print(f"    {corner:17s} setup {setup:+.3f}{was(2, '+.3f')}  hold {hold:+.3f}{was(0, '+.3f')}"
              f"  over max cap {cap}{was(4, 'd')}, max slew {slew}{was(5, 'd')}"
              + (f"  VIOLATIONS: {nsetup} setup, {nhold} hold" if nsetup or nhold else ""))
        if corner != "Overall":
            bad += nsetup + nhold + (setup < 0) + (hold < 0)
    return bad


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--states":
        states(*sys.argv[2:6])
        return 0
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/chip/finish")
    run = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    bad = 0
    for name, file in (("the PDK's rule deck", "drc.lyrdb"), ("fill against the layout", "fill.lyrdb")):
        found = items(out / file)
        n = sum(found.values())
        bad += n
        print(f"{name:24s}: {n} violations")
        for rule, k in found.most_common(12):
            print(f"    {k:8d}  {rule}")
    whole, windows, errors = density(out / "density.log")
    if not whole or not windows:
        print("density: no result in density.log")
        return 1
    print("density, whole die and 700 um windows (of %d):" % len(next(iter(windows.values()))))
    for layer, (lo, hi) in LIMITS.items():
        w = windows[layer].values()
        low, high, out_whole = errors[layer]
        ok = not out_whole
        bad += low + high + (not ok)
        lim = "no limit" if lo is None else f"{lo:.2f} to {hi:.2f}"
        print(f"    {layer:5s} {whole[layer]:.3f}{'' if ok else ' OUT'}  windows {min(w):.3f} to {max(w):.3f}"
              f"  ({lim}): {low} too low, {high} too high")
    bad += report_timing(out, run)
    print("RESULT: PASS" if not bad else "RESULT: FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
