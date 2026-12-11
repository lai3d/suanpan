#!/usr/bin/env python3
"""The SRAM macros nn_accel's memories take on SKY130, and their area.

    python asic/sram_plan.py                    # nn_accel's default sizes
    python asic/sram_plan.py --net build/cnn    # sized to one compiled network
    python asic/sram_plan.py --lanes 16

Each memory is a grid of one macro of the PDK's sky130_sram_macros, chosen
the way asic/sram_sp_sky130.sv chooses it (keep the two in step). Sizes are
the macros' outlines in their LEF files; --lef reads them from a PDK instead
of the table below. The area is the macros alone: no space between them, no
routing, no logic. A memory of at most 16 words is flip-flops and is not
counted.

--cf plans for ChipFoundry's CF_SRAM_1024x32 instead, the way
asic/sram_sp_cf.sv does: one macro for every memory (flip-flops up to
16 words, as with the PDK's).

With --net the memories have the network's depths (net_params.vh, as on the
FPGA), the weights are the whole network in SRAM unless --ring, which keeps
only the ring of a build with the weights outside (W_EXT), and a memory the
network does not use is left out.
"""
import argparse
import re
from pathlib import Path

# name: (bits, words, width um, height um)
MACROS = {
    "sky130_sram_1kbyte_1rw1r_8x1024_8": (8, 1024, 455.30, 446.46),
    "sky130_sram_1kbyte_1rw1r_32x256_8": (32, 256, 479.78, 397.50),
    "sky130_sram_2kbyte_1rw1r_32x512_8": (32, 512, 683.10, 416.54),
}
CF_MACROS = {"CF_SRAM_1024x32": (32, 1024, 387.870, 306.775)}
LOGIC_MM2 = 0.870     # nn_accel_logic placed and routed (README), 8 lanes


def choose(dw, depth):
    """The macro for a memory of dw bits by depth words: asic/sram_sp_sky130.sv's KIND."""
    if dw <= 8:
        return "sky130_sram_1kbyte_1rw1r_8x1024_8"
    if depth <= 256:
        return "sky130_sram_1kbyte_1rw1r_32x256_8"
    return "sky130_sram_2kbyte_1rw1r_32x512_8"


FF_DEPTH = 16         # up to this many words: flip-flops, no macro


def plan(dw, depth, macros=MACROS):
    cf = macros is CF_MACROS
    if depth <= FF_DEPTH:
        return None, 0, 0, 0.0
    name = "CF_SRAM_1024x32" if cf else choose(dw, depth)
    mw, md, w, h = macros[name]
    cols, rows = -(-dw // mw), -(-depth // md)
    return name, cols, rows, cols * rows * w * h / 1e6


def read_lef(d):
    out = {}
    for name in MACROS:
        m = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", (Path(d) / f"{name}.lef").read_text())
        out[name] = MACROS[name][:2] + (float(m.group(1)), float(m.group(2)))
    return out


def memories(lanes, net=None, ring=False):
    """(name, bits, words) of every memory."""
    w = 8 * lanes
    if net is None:
        return [("layer table", 320, 64), ("weights", w, 1 << 14), ("parameters", 54, 1 << 12),
                ("activation tables", 8, 8 * 256)] + [(f"buffer {c}", w, 1 << 11) for c in "ABCD"]
    text = (Path(net) / "net_params.vh").read_text()
    p = {k: int(v) for k, v in re.findall(r"localparam int NET_(\w+)\s*=\s*(\d+);", text)}
    if p.get("LANES", 8) != lanes:
        raise SystemExit(f"{net} was compiled for {p.get("LANES", 8)} lanes (--lanes)")
    mems = [("layer table", 320, p["LAYERS"]),
            ("weight ring" if ring else "weights", w, p["WC_WORDS"] if ring else p["W_WORDS"]),
            ("parameters", 54, p["P_WORDS"]), ("activation tables", 8, 256 * p.get("ACT_TABLES", 0))]
    mems += [(f"buffer {c}", w, p[f"{c}_WORDS"]) for c in "ABCD"]
    return [m for m in mems if m[2] > 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--net", help="a compiled network's directory")
    ap.add_argument("--ring", action="store_true", help="with --net: weights outside, only the ring in SRAM")
    ap.add_argument("--lef", help="directory with the macros' LEF files")
    ap.add_argument("--cf", action="store_true", help="ChipFoundry's CF_SRAM_1024x32 (asic/sram_sp_cf.sv)")
    a = ap.parse_args()
    macros = CF_MACROS if a.cf else read_lef(a.lef) if a.lef else MACROS

    total, bits, count = 0.0, 0, 0
    print(f"{'memory':18} {'bits x words':>13} {'KB':>7}  {'macro':8} {'grid':>7} {'macros':>6} {'mm2':>7}")
    for name, dw, depth in memories(a.lanes, a.net, a.ring):
        macro, cols, rows, area = plan(dw, depth, macros)
        if macro is None:
            print(f"{name:18} {f'{dw} x {depth}':>13} {dw * depth / 8192:7.1f}  flip-flops")
            continue
        mw, md = macros[macro][:2]
        print(f"{name:18} {f'{dw} x {depth}':>13} {dw * depth / 8192:7.1f}  {f'{mw}x{md}':8} "
              f"{f'{cols} x {rows}':>7} {cols * rows:6d} {area:7.2f}")
        total, bits, count = total + area, bits + dw * depth, count + cols * rows
    print(f"{'total in macros':18} {'':>13} {bits / 8192:7.1f}  {'':8} {'':>7} {count:6d} {total:7.2f}")
    print(f"macros {total:.2f} mm2 ({total * 1e6 / bits:.0f} um2 a bit used), "
          f"{total / LOGIC_MM2:.0f} times the logic's {LOGIC_MM2} mm2 (8 lanes)")


if __name__ == "__main__":
    main()
