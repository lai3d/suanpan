#!/usr/bin/env python3
"""Check that what Magic reports in a layout with ChipFoundry's SRAM macros is
inside the macros.

Magic's design-rule check and its extraction's "illegal overlap" check do not
understand CF_SRAM_1024x32 (asic/chip_cnn_caravel.yaml says why), so the flow
does not stop at them. This reads both reports of a run and the macros'
places from its final DEF, and fails if an error is not wholly inside a
macro: the logic and its wiring are still checked by Magic.

  usage: asic/macro_drc.py build/chip/runs/caravel
"""
import glob
import re
import sys

MACRO = "CF_SRAM_1024x32"
W, H = 387.870, 306.775          # the macro, unturned (its LEF)


def boxes(run):
    t = open(glob.glob(f"{run}/final/def/*.def")[0]).read()
    dbu = int(re.search(r"UNITS DISTANCE MICRONS (\d+)", t).group(1))
    out = []
    for m in re.finditer(rf"- \S+ {MACRO} .*?\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \) (\S+)", t):
        x, y = int(m.group(1)) / dbu, int(m.group(2)) / dbu
        w, h = (H, W) if m.group(3) in ("W", "E", "FW", "FE") else (W, H)
        out.append((x, y, x + w, y + h))
    return out


def inside(b, macros, eps=0.001):
    return any(x0 - eps <= b[0] and y0 - eps <= b[1] and b[2] <= x1 + eps and b[3] <= y1 + eps
               for x0, y0, x1, y1 in macros)


def main():
    run = sys.argv[1]
    macros = boxes(run)
    if not macros:
        sys.exit(f"no {MACRO} in {run}")
    bad = []

    # Magic's DRC report: a rule between two lines of dashes, then its boxes (um)
    rpt = glob.glob(f"{run}/*-magic-drc/reports/drc.magic.rpt")
    drc = 0
    if rpt:
        parts = open(rpt[0]).read().split("-" * 40)
        for i in range(1, len(parts) - 1, 2):
            for line in parts[i + 1].strip().split("\n"):
                q = [float(v[:-2]) for v in line.split() if v.endswith("um")]
                if len(q) == 4:
                    drc += 1
                    if not inside(q, macros):
                        bad.append((parts[i].strip(), q))

    # the extraction's feedback: boxes in Magic's internal units, whose size
    # (um) the step writes next to it
    fb = glob.glob(f"{run}/*-magic-spiceextraction/feedback.txt")
    ovl = 0
    if fb:
        scale = float(open(fb[0].replace("feedback.txt", "cif_scale.txt")).read().split()[0])
        for m in re.finditer(r'box (-?\d+) (-?\d+) (-?\d+) (-?\d+)\s*\n\s*feedback add "([^"]*)"', open(fb[0]).read()):
            q = [int(v) * scale for v in m.groups()[:4]]
            ovl += 1
            if not inside(q, macros):
                bad.append((m.group(5), q))

    print(f"Magic: {drc} design-rule errors and {ovl} illegal overlaps, "
          f"{len(bad)} of them outside the {len(macros)} macros")
    for rule, q in bad[:20]:
        print(f"  {rule}: ({q[0]:.3f}, {q[1]:.3f}) to ({q[2]:.3f}, {q[3]:.3f})")
    sys.exit(1 if bad or not (rpt and fb) else 0)


if __name__ == "__main__":
    main()
