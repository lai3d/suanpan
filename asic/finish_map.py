# Where a layer's density comes from: maps of the finished die in 70 um
# tiles (KLayout).
#   klayout -b -r asic/finish_map.py -rd input=build/chip/finish/chip_die.gds
#       [-rd top=chip_die] [-rd layers=fom,met2] [-rd csv=<file>]
# For each layer three maps side by side, a character a tile: what is drawn
# and what is fill, in tenths of the tile's area (# is all of it), and the
# 700 um windows outside the PDK checker's limits (- too low, + too high,
# at the window's lower left tile). The PDK's check says which layer fails
# and by how much; this says where, and whether drawn shapes or fill are
# missing. The tiles start at the corner of the seal ring (its marker,
# 81/1); the checker's start 35 um further out, so the counts differ a
# little at the edges.
import pya

L = {"fom": (65, (20, 44), 0.33, 0.57), "poly": (66, (20,), None, None), "li": (67, (20,), 0.35, 0.60),
     "met1": (68, (20,), 0.35, 0.60), "met2": (69, (20,), 0.35, 0.60), "met3": (70, (20,), 0.35, 0.60),
     "met4": (71, (20,), 0.35, 0.60), "met5": (72, (20,), 0.45, 0.76)}
ly = pya.Layout()
ly.read(input)
topc = ly.cell(globals().get("top") or "chip_die")
names = (globals().get("layers") or ",".join(L)).split(",")
step = int(round(70 / ly.dbu))
have = {(ly.get_info(i).layer, ly.get_info(i).datatype): i for i in ly.layer_indexes()}
bb = pya.Region(topc.begin_shapes_rec(have[(81, 1)])).bbox() if (81, 1) in have else topc.bbox()
nx = -(-bb.width() // step)
ny = -(-bb.height() // step)


def digit(v):
    return "#" if v >= 0.995 else str(int(v * 10))


rows = []
for name in names:
    n, dts, lo, hi = L[name]
    dr, fl = {}, {}
    for y in range(ny):
        for x in range(nx):
            box = pya.Box(bb.left + x * step, bb.bottom + y * step, bb.left + (x + 1) * step, bb.bottom + (y + 1) * step)
            clip = pya.Region(box)
            d = pya.Region()
            for dt in dts:
                if (n, dt) in have:
                    d += pya.Region(topc.begin_shapes_rec_overlapping(have[(n, dt)], box))
            f = pya.Region(topc.begin_shapes_rec_overlapping(have[(n, 99)], box)) if (n, 99) in have else pya.Region()
            dr[(x, y)] = (d.merged() & clip).area() / box.area()
            fl[(x, y)] = (f.merged() & clip).area() / box.area()
            rows.append("%s,%d,%d,%.4f,%.4f" % (name, x, y, dr[(x, y)], fl[(x, y)]))
    win = {}
    for y in range(ny - 9):
        for x in range(nx - 9):
            win[(x, y)] = sum(dr[(x + i, y + j)] + fl[(x + i, y + j)] for i in range(10) for j in range(10)) / 100
    low = sum(lo is not None and v < lo for v in win.values())
    high = sum(hi is not None and v > hi for v in win.values())
    print("%s: %d windows, %.3f to %.3f, %d too low, %d too high" % (
        name, len(win), min(win.values()), max(win.values()), low, high))
    print("   " + "drawn".ljust(nx + 3) + "fill".ljust(nx + 3) + "windows")
    for y in reversed(range(ny)):
        print("%2d %s   %s   %s" % (
            y, "".join(digit(dr[(x, y)]) for x in range(nx)), "".join(digit(fl[(x, y)]) for x in range(nx)),
            "".join((" " if (x, y) not in win else "-" if lo is not None and win[(x, y)] < lo
                     else "+" if hi is not None and win[(x, y)] > hi else ".") for x in range(nx))), flush=True)
if globals().get("csv"):
    open(csv, "w").write("layer,x,y,drawn,fill\n" + "\n".join(rows) + "\n")
