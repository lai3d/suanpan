# Takes the fill away from the nets with little slack (KLayout):
#   klayout -b -r asic/finish_trim.py -rd wires=<file of asic/finish_wires.py>
#       -rd files=<in gds>:<out gds>[,<in>:<out>...] [-rd same=1.0] [-rd next=0.5]
# Fill beside a wire is capacitance on it. With all of the fill, counted as
# grounded metal, the slowest corner's setup slack went from +0.61 ns to
# -0.11 ns. So every piece of metal fill within <same> um of such a net's
# wire on the wire's layer, or within <next> um of it on the layer above or
# below, is removed, whole: what is left keeps the fill's rules as it did.
# With the 455 nets under 1.5 ns that is 3.4% of asic/finish_fill2.py's
# metal 2, and the slack is +0.40 ns; with the 3,273 under 2 ns it was
# +0.50 ns, and metal 2's density fell under its limit in 88 windows.
# The metal fill of each file ends up flat in its top cell; other layers and
# the cells stay as they are.
import pya

NAMES = ["li1", "met1", "met2", "met3", "met4", "met5"]
GDS = {67 + i: i for i in range(6)}       # the layers' fill is datatype 99
same = float(globals().get("same") or 1.0)
nxt = float(globals().get("next") or 0.5)

wire = [pya.Region() for _ in NAMES]
for line in open(wires):
    name, x0, y0, x1, y1 = line.split()
    wire[NAMES.index(name)].insert(pya.Box(int(x0), int(y0), int(x1), int(y1)))

for pair in files.split(","):
    src, dst = pair.split(":")
    ly = pya.Layout()
    ly.read(src)
    top = ly.top_cell()
    # the wires are in the database's units, 1 nm; so must the file be
    assert abs(ly.dbu - 0.001) < 1e-9, ly.dbu
    for li in ly.layer_indexes():
        info = ly.get_info(li)
        if info.datatype != 99 or info.layer not in GDS:
            continue
        i = GDS[info.layer]
        halo = wire[i].sized(int(same * 1000))
        for j in (i - 1, i + 1):
            if 0 <= j < len(NAMES):
                halo += wire[j].sized(int(nxt * 1000))
        fill = pya.Region(top.begin_shapes_rec(li))
        kept = fill.not_interacting(halo)
        print("%s %s: %d of %d pieces removed, %.1f%% of the area" % (
            top.name, NAMES[i], fill.count() - kept.count(), fill.count(),
            100.0 * (fill.area() - kept.area()) / max(fill.area(), 1)), flush=True)
        ly.clear_layer(li)
        top.shapes(li).insert(kept)
    ly.write(dst)
