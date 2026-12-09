# The routed wires of the nets with little slack, as rectangles (OpenROAD's
# Python): one line "layer x0 y0 x1 y1" in database units for
# asic/finish_trim.py.
#   openroad -python -exit asic/finish_wires.py
#       IN=<odb> NETS=<file of asic/finish_slack.tcl> MAX=<slack, ns> OUT=<file>
# Exits non-zero if a net is not found, or if the wires made here are not as
# long as the database says they are.
import os
import sys

import odb

db = odb.dbDatabase.create()
odb.read_db(db, os.environ["IN"])
block = db.getChip().getBlock()
limit = float(os.environ["MAX"])
D = odb.dbWireDecoder
out = open(os.environ["OUT"], "w")
nets = length = expected = 0
for line in open(os.environ["NETS"]):
    name, slack = line.split()
    if float(slack) >= limit:
        continue
    # the timer writes a[3], the database a\[3\]
    net = block.findNet(name) or block.findNet(name.replace("[", "\\[").replace("]", "\\]"))
    if net is None:
        sys.exit("no net " + name)
    wire = net.getWire()
    if wire is None:
        continue
    nets += 1
    expected += wire.getLength()
    dec = D()
    dec.begin(wire)
    layer = prev = None
    while True:
        op = dec.next()
        if op == D.END_DECODE:
            break
        if op in (D.PATH, D.JUNCTION, D.SHORT, D.VWIRE):
            layer, prev = dec.getLayer(), None
        elif op in (D.VIA, D.TECH_VIA):
            layer = dec.getLayer()
        elif op in (D.POINT, D.POINT_EXT):
            p = dec.getPoint()
            if prev is not None and (p[0] != prev[0] or p[1] != prev[1]):
                # the layer's own width: the few wider wires (a rule of the
                # router's) get a little less room than the others
                h = layer.getWidth() // 2
                out.write("%s %d %d %d %d\n" % (layer.getName(), min(p[0], prev[0]) - h, min(p[1], prev[1]) - h,
                                                max(p[0], prev[0]) + h, max(p[1], prev[1]) + h))
                length += abs(p[0] - prev[0]) + abs(p[1] - prev[1])
            prev = p
out.close()
u = db.getTech().getDbUnitsPerMicron() * 1000.0
print("%d nets under %.2f ns of slack, %.1f mm of wire" % (nets, limit, length / u))
if abs(length - expected) > 0.01 * expected:
    sys.exit("wires of %.1f mm, the database has %.1f mm" % (length / u, expected / u))
