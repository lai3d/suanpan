# The finished die: the chip's layout, its fill and the seal ring in one GDS.
#   klayout -b -r asic/finish_gds.py -rd chip=<gds> -rd top=<cell> -rd fill=<gds>
#           -rd fill2=<gds> -rd seal=<gds> -rd out=<gds> -rd die=<cell>
# fill is the generator's (<top>_fill_pattern), fill2 that of
# asic/finish_fill2.py (<top>_fill2).
# The seal ring's generator makes a ring for a chip whose corner is 6 um in
# from the ring's, so the chip and its fill are placed at (6, 6) and the
# ring at the origin. The chip's cell is not changed: it is the one the
# flow checked.
import pya

EDGE = 6.0

layout = pya.Layout()
layout.read(chip)
chip_cell = layout.cell(top)
if chip_cell is None:
    raise SystemExit("no cell " + top + " in " + chip)
before = set(c.name for c in layout.each_cell())
box = chip_cell.dbbox()
if abs(box.left) > 1e-6 or abs(box.bottom) > 1e-6:
    raise SystemExit("the chip's corner is not the origin: " + str(box))

layout.read(fill)
fill_cell = layout.cell(top + "_fill_pattern")
layout.read(fill2)
fill2_cell = layout.cell(top + "_fill2")
layout.read(seal)
seal_cell = layout.cell("advSeal_6um_gen")
if fill_cell is None or fill2_cell is None or seal_cell is None:
    raise SystemExit("the fill or the seal ring has no cell of the expected name")
# a cell of the fill or the ring with a name of the chip's would have been
# merged into it
added = set(c.name for c in layout.each_cell()) - before
if len(added) != fill_cell.called_cells().__len__() + seal_cell.called_cells().__len__() + 3:
    raise SystemExit("the fill or the seal ring shares a cell name with the chip")

# the ring is made for the chip's size: its seal marker (81/1) opens on it
marker = pya.Region(seal_cell.begin_shapes_rec(layout.layer(81, 1)))
ring = marker.bbox()
inner = (pya.Region(ring) - marker).bbox()
dbu = layout.dbu
want = pya.Box(round(EDGE / dbu), round(EDGE / dbu),
               round((EDGE + box.width()) / dbu), round((EDGE + box.height()) / dbu))
if inner != want:
    raise SystemExit("the seal ring opens on " + str(inner) + ", the chip needs " + str(want))
for cell in (fill_cell, fill2_cell):
    fbox = cell.dbbox()
    if not box.contains(fbox.p1) or not box.contains(fbox.p2):
        raise SystemExit("the fill leaves the chip: " + str(fbox))

die_cell = layout.create_cell(die)
at = pya.DTrans(pya.DVector(EDGE, EDGE))
die_cell.insert(pya.DCellInstArray(chip_cell.cell_index(), at))
die_cell.insert(pya.DCellInstArray(fill_cell.cell_index(), at))
die_cell.insert(pya.DCellInstArray(fill2_cell.cell_index(), at))
die_cell.insert(pya.DCellInstArray(seal_cell.cell_index(), pya.DTrans()))
tops = [c.name for c in layout.top_cells()]
if tops != [die]:
    raise SystemExit("top cells: " + ", ".join(tops))
layout.write(out)
print("%s: %s, %.3f x %.3f um inside the ring's outer edge (%.3f mm2), chip %.3f x %.3f" % (
    out, die, ring.width() * dbu, ring.height() * dbu,
    ring.width() * dbu * ring.height() * dbu / 1e6, box.width(), box.height()))
