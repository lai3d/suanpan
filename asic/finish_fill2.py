# Fill that follows the gaps in the layout (KLayout), made before the PDK's
# generator runs:
#   klayout -b -r asic/finish_fill2.py -rd input=<chip gds> -rd top=<cell>
#       -rd core=<x0,y0,x1,y1 um> -rd out=<gds of the fill alone>
#       [-rd both=<gds of the chip with the fill in it, for the generator>]
#       [-rd threads=4] [-rd layers=fom,met2,met3,met5]
# The generator's patterns are squares on fixed grids, each kept a distance
# from what is drawn. Among routed wires a square fits only where the grid
# happens to fall in a gap: metal 2 among the cells got 10% of fill beside
# 10% of wire, and the density check wants 35%. This pass keeps the
# generator's distances and takes all of what is free at them, wherever it
# lies, cut into pieces; among the same wires that is 34%. The pieces go to
# the layer's fill datatype (99) in a cell of their own, <top>_fill2, only
# inside the core. The generator, run afterwards on <both>, keeps away from
# them as from any fill and fills the rest of the die as before.
#
# Each tile of TILE x TILE cuts is filled to at most the layer's target,
# drawn shapes included: of three widths of cut it takes the narrowest that
# stays under it (open ground would otherwise be 80% metal).
import pya


# What a layer's fill keeps away from, as the generator's finest pattern
# for it does (sky130A-GDS.tech, style wafflefill): (GDS layer, datatypes or
# None for all but fill, distance in um).
def metal(n, kd, kf):
    # drawing, pin, resistor and the fill blockage (98); fill; the pads
    return [(n, (20, 16, 13, 98), kd), (n, (99,), kf), (76, (20,), kd)]


# layer: GDS layer, w the smallest width of a piece, s the layer's spacing
# rule, the cuts' pitch and their three widths, the smallest area of a
# piece, the target density, what it keeps away from, the datatypes that
# count as drawn for the target, and bands: (layer, datatype, out, in) keeps
# the fill from crossing that layer's edge (um, um2).
LAYERS = {
    # diffusion: 0.5 from diffusion and poly, 0.4 from diffusion fill, 0.3
    # from poly fill, not under an implant, not across the edge of an
    # n-well (0.34 outside, 0.18 inside) or of the thick oxide
    "fom": (65, 0.50, 0.27, 1.90, (0.40, 0.60, 0.90), 0.25, 0.50,
            [(65, None, 0.50), (66, None, 0.50), (65, (99,), 0.40), (66, (99,), 0.30),
             (93, (44,), 0.0), (94, (20,), 0.0)],
            (20, 44), [(64, 20, 0.34, 0.18), (75, 20, 0.18, 0.18)]),
    "met1": (68, 0.30, 0.14, 2.20, (0.20, 0.65, 1.00), 0.09, 0.55, metal(68, 0.30, 0.20), (20,), []),
    "met2": (69, 0.30, 0.14, 2.20, (0.20, 0.65, 1.00), 0.09, 0.55, metal(69, 0.30, 0.20), (20,), []),
    "met3": (70, 0.50, 0.30, 2.30, (0.30, 0.70, 1.05), 0.25, 0.55, metal(70, 0.40, 0.30), (20,), []),
    "met4": (71, 0.50, 0.30, 2.30, (0.30, 0.70, 1.05), 0.25, 0.55, metal(71, 0.40, 0.30), (20,), []),
    "met5": (72, 1.60, 1.60, 9.60, (1.60, 2.20, 3.40), 4.00, 0.62, metal(72, 3.00, 1.60), (20,), []),
}
TILE = 6

ly = pya.Layout()
ly.read(input)
topc = ly.cell(top)
if topc is None:
    raise SystemExit("no cell " + top + " in " + input)
dbu = ly.dbu
u = lambda v: int(round(v / dbu))
x0, y0, x1, y1 = (u(float(v)) for v in core.split(","))
names = (globals().get("layers") or "fom,met2,met3,met5").split(",")
nthreads = int(globals().get("threads") or 4)
have = {(ly.get_info(i).layer, ly.get_info(i).datatype): i for i in ly.layer_indexes()}
new = ly.create_cell(top + "_fill2")
keepalive = []      # the processor does not keep its region inputs alive

for name in names:
    n, w, s, pitch, gaps, amin, target, away, counted, bands = LAYERS[name]
    # Pieces come out of an opening (shrink, then grow) of the free area. An
    # opening can leave two parts that touch at a corner only, so everything
    # is done d too generous and the result shrunk by d at the end: such
    # parts are then 2 d in x and in y apart, which is the spacing rule
    # along the diagonal, and all other distances are as given above.
    d = -(-u(s * 0.36) // u(0.005)) * u(0.005)
    p = u(pitch)
    assert u(gaps[0]) - 2 * d > 0
    # cuts every pitch in both directions, and tiles that end on cuts, so
    # that no piece crosses a tile's edge (a tile is worked on with a border
    # and its result clipped to it)
    nx = -(-(x1 - x0) // p)
    ny = -(-(y1 - y0) // p)
    area = pya.Region(pya.Box(x0, y0, x1, y1))
    keepalive.append(area)
    tp = pya.TilingProcessor()
    tp.dbu = dbu
    tp.threads = nthreads
    tp.frame = pya.DBox(x0 * dbu, y0 * dbu, (x0 + nx * p) * dbu, (y0 + ny * p) * dbu)
    tp.tile_origin(x0 * dbu, y0 * dbu)
    tp.tile_size(TILE * p * dbu, TILE * p * dbu)
    far = max([k for _, _, k in away] + [b[2] for b in bands])
    border = (2 * u(far) + u(w) + 4 * d) * dbu
    tp.tile_border(border, border)
    for k, g in enumerate(gaps):
        c = u(g) - 2 * d            # the cut's width before the last shrink
        cut = pya.Region()
        for i in range(nx + 1):
            cut.insert(pya.Box(x0 + i * p - c // 2, y0, x0 + i * p - c // 2 + c, y0 + ny * p))
        for j in range(ny + 1):
            cut.insert(pya.Box(x0, y0 + j * p - c // 2, x0 + nx * p, y0 + j * p - c // 2 + c))
        keepalive.append(cut)
        tp.input("cut%d" % k, cut)
    inputs = {}

    def source(key):
        if key not in inputs:
            inputs[key] = "i%d" % len(inputs)
            tp.input(inputs[key], ly, topc.cell_index(), have[key])
        return inputs[key]

    # Everything is kept manhattan: where a shape has a slanted edge (the
    # memories have some), the edge's box, enlarged, is kept free as well,
    # so that no piece gets a slanted side or the corner of one.
    def slanted(key, k):
        e = source(key)
        return "(%s.edges.with_angle(1, 89, false) + %s.edges.with_angle(91, 179, false)).extents(%d)" % (
            e, e, 2 * abs(k) + 4 * d)

    keep = []
    for layer, dts, k in away:
        for key in sorted(have):
            if key[0] == layer and (key[1] in dts if dts else key[1] != 99):
                keep.append("%s.sized(%d)" % (source(key), u(k) - d))
                keep.append(slanted(key, u(k) - d))
    for layer, dt, outside, inside in bands:
        if (layer, dt) in have:
            e = source((layer, dt))
            keep.append("(%s.sized(%d) - %s.sized(%d))" % (e, u(outside) - d, e, -(u(inside) - d)))
            keep.append(slanted((layer, dt), u(outside) - d))
    drawn = " + ".join(source((n, dt)) for dt in counted if (n, dt) in have)
    tp.input("area", area)
    out_layer = ly.layer(n, 99)
    tp.output("o", ly, new.cell_index(), out_layer)
    # The shrink can also part a piece in two that are nearer than the
    # spacing rule, or leave two parts joined by a neck (some hundreds of
    # either in 1.9 million pieces): every piece in a spacing violation
    # among the pieces, or narrower than w anywhere, is dropped.
    piece = ("var %%s0 = (free - cut%%d).sized(%d).sized(%d) & _tile; "
             "var %%s = %%s0.not_interacting(%%s0.space_check(%d).polygons + %%s0.width_check(%d).polygons)"
             ".with_area(%d, nil, false); ") % (
        -(u(w) // 2 + d), u(w) // 2, u(s), u(w), int(round(amin / dbu / dbu)))
    tp.queue("var free = area - (" + " + ".join(keep) + "); "
             "var room = _tile.area * %f - ((%s) & _tile).area; " % (target, drawn) +
             "".join(piece % (v, k, v, v, v, v) for k, v in enumerate("abc")) +
             "_output(o, a.area <= room ? a : (b.area <= room ? b : (c.area <= room ? c : Region.new)), false)")
    tp.execute(name + " fill")
    r = pya.Region(new.begin_shapes_rec(out_layer))
    print("%s: %d pieces, %.4f mm2, %.1f%% of the core" % (
        name, r.count(), r.area() * dbu * dbu / 1e6, 100.0 * r.area() / area.area()), flush=True)

opt = pya.SaveLayoutOptions()
opt.select_cell(new.cell_index())
ly.write(out, opt)
if globals().get("both"):
    topc.insert(pya.DCellInstArray(new.cell_index(), pya.DTrans()))
    ly.write(both)
