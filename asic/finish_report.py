#!/usr/bin/env python3
"""What the checks of asic/finish.sh found: asic/finish_report.py [build/chip/finish]

Three results: the PDK's rule deck on the finished die, the fill against the
layout (asic/finish_fill.drc), and the PDK's density check, which gives each
layer's density over the whole die and in every 700 um window, stepped by
70 um. Exits non-zero if any of them found something."""
import collections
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


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/chip/finish")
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
    print("RESULT: PASS" if not bad else "RESULT: FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
