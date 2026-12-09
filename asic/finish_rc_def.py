# A DEF of the routed chip with the die's fill in it as wires of the ground
# net, for the flow's extraction step (OpenROAD's Python):
#   openroad -python -exit asic/finish_rc_def.py
#       IN=<odb> DIR=<directory of asic/finish_rc.py> OUT=<def>
# OpenRCX takes no notice of fill given as fill (a DEF's FILLS: the
# capacitances come out the same to the last digit); the wires of a supply
# net it does count. Fill is in fact connected to nothing. A net's
# capacitance beside floating metal lies between that without the metal and
# that with the metal grounded, so this is the upper end, and the flow's own
# numbers are the lower.
import array
import os
import sys

import odb

db = odb.dbDatabase.create()
odb.read_db(db, os.environ["IN"])
block = db.getChip().getBlock()
tech = db.getTech()
assert tech.getDbUnitsPerMicron() == 1000
# the core's ground: the ground net with the most wires
ground = [(sum(len(w.getWires()) for w in n.getSWires()), n.getName()) for n in block.getNets()
          if n.isSpecial() and n.getSigType() == "GROUND"]
count, name = max(ground)
if not count:
    sys.exit("no ground net with wires")
die = block.getDieArea()
swire = odb.dbSWire_create(block.findNet(name), "ROUTED")
total = 0
for layer in ("li1", "met1", "met2", "met3", "met4", "met5"):
    a = array.array("i")
    a.frombytes(open("%s/fill_%s.bin" % (os.environ["DIR"], layer), "rb").read())
    tl = tech.findLayer(layer)
    # a die read at the wrong offset would put fill outside the chip
    if len(a) and not (min(a[0::4]) >= die.xMin() and min(a[1::4]) >= die.yMin()
                       and max(a[2::4]) <= die.xMax() and max(a[3::4]) <= die.yMax()):
        sys.exit(layer + " fill outside the chip's area")
    for i in range(0, len(a), 4):
        odb.dbSBox_create(swire, tl, a[i], a[i + 1], a[i + 2], a[i + 3], "NONE")
    total += len(a) // 4
print("%d rectangles of fill as wires of %s" % (total, name))
odb.write_def(block, os.environ["OUT"])
