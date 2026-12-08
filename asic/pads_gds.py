# The pad cells the chip uses, with everything below them, in one GDS file:
#   klayout -b -r asic/pads_gds.py -rd out=<file> -rd cells=<a,b,...> -rd in=<gds,gds,...>
# The PDK has the I/O library in four files, the base cells (sky130_fd_io)
# apart from Efabless' wrappers, and Magic stops at a cell of the base
# library that no pad here uses (sky130_fd_io__overlay_vddio_lvc: "Boundary
# is not closed").
import pya

layout = pya.Layout()
for path in globals()["in"].split(","):
    layout.read(path)
keep = set()
for name in cells.split(","):
    cell = layout.cell(name)
    if cell is None:
        raise SystemExit("no cell " + name)
    keep.add(cell.cell_index())
    keep.update(cell.called_cells())
for cell in list(layout.each_cell()):
    if cell.cell_index() not in keep:
        layout.delete_cell(cell.cell_index())
layout.write(out)
print(out + ": " + str(layout.cells()) + " cells, top: " + ", ".join(sorted(c.name for c in layout.top_cells())))
