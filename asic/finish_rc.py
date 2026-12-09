# The metal fill of a finished die as rectangles, for the extraction with
# fill (KLayout):
#   klayout -b -r asic/finish_rc.py -rd input=<die gds> -rd chip=<the chip's cell>
#       -rd out=<directory>
# -> <out>/fill_<layer>.bin for li1 and met1 to met5: 32-bit x0 y0 x1 y1, in
# the chip's own coordinates (the die has it at an offset), in nm.
import array

import pya

NAMES = {67: "li1", 68: "met1", 69: "met2", 70: "met3", 71: "met4", 72: "met5"}
ly = pya.Layout()
ly.read(input)
assert abs(ly.dbu - 0.001) < 1e-9, ly.dbu
top = ly.top_cell()
at = [i.trans for i in top.each_inst() if i.cell.name == chip]
assert len(at) == 1 and not at[0].is_mirror() and at[0].angle == 0, "one instance of " + chip
back = pya.Trans(-at[0].disp)
for li in ly.layer_indexes():
    info = ly.get_info(li)
    if info.datatype != 99 or info.layer not in NAMES:
        continue
    r = pya.Region(top.begin_shapes_rec(li)).transformed(back)
    r.merge()
    a = array.array("i")
    for p in r.decompose_trapezoids_to_region().each():
        assert p.is_box()
        b = p.bbox()
        a.extend((b.left, b.bottom, b.right, b.top))
    open("%s/fill_%s.bin" % (out, NAMES[info.layer]), "wb").write(a.tobytes())
    print("%s: %d rectangles of fill, %.3f mm2" % (NAMES[info.layer], len(a) // 4, r.area() / 1e12), flush=True)
