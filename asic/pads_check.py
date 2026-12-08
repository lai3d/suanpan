#!/usr/bin/env python3
"""Checks a routed netlist of chip_pads (LibreLane's final/nl) for what LVS
cannot see: that nothing but a pad is on the nets that are not in the core's
supply. Those are the seven bond pad nets (<name>_pad) and the two nets each
signal pad ties its own enable pins with (io_<name>_hi, io_<name>_lo, from
TIE_HI_ESD and TIE_LO_ESD, in the pads' 3.3 V supply). A buffer or a diode
there is a 1.8 V cell on a 3.3 V net, and LVS passes it, because the flow put
it in the netlist as well as in the layout. RSZ_DONT_TOUCH_RX in
asic/chip_cnn_pads.yaml is what keeps the flow off them.
  usage: asic/pads_check.py build/chip/runs/pads/final/nl/chip_pads.nl.v
"""
import collections
import re
import sys

PAD_NET = re.compile(r"^(io_[a-z_]+_(hi|lo)|[a-z_]+_pad)$")
PAD_CELL = re.compile(r"^sky130_ef_io__(gpiov2_pad_wrapped|\w+_clamped_pad)$")


def main():
    text = open(sys.argv[1]).read()
    pins = collections.defaultdict(list)
    for cell, inst, body in re.findall(r"\n\s*(\w+)\s+(\S+)\s+\((.*?)\);", text, re.S):
        for pin, net in re.findall(r"\.(\w+)\(\s*([^()\s]*)\s*\)", body):
            if PAD_NET.match(net):
                pins[net].append((cell, inst, pin))
    bad = 0
    for net, on in sorted(pins.items()):
        for cell, inst, pin in on:
            if not PAD_CELL.match(cell):
                print(f"{net}: {cell} {inst}/{pin} is not a pad")
                bad += 1
    hi = sum(1 for n in pins if n.endswith("_hi"))
    lo = sum(1 for n in pins if n.endswith("_lo"))
    pad = sum(1 for n in pins if n.endswith("_pad"))
    print(f"{pad} bond pad nets, {hi} + {lo} tie nets: {bad} pins that are not a pad's")
    if (pad, hi, lo) != (7, 7, 7):
        print("expected 7 of each")
        bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
