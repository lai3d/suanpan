#!/usr/bin/env python3
"""Puts Caravel's wrapper around chip_top's netlist: one flat module
user_project_wrapper of SKY130 cells and macros, for the layout.

    usage: caravel_wrap.py <chip_top_syn.v> <user_project_wrapper_syn.v>

The connections are those of asic/user_project_wrapper.sv (which is the
simulation's wrapper; tb_chip_top checks both): chip_top's seven signals on
pads 8 to 14, a buffer between each and its pin (a port and a net inside may
not be one net under two names, see asic/chip_prep.sh on `assign`), every
other output tied by a cell of its own, the analog pins open, and a diode on
every input but the clock's (wires from outside the layout end there, and
all but five of them on nothing else). chip_top's
cells are in the module itself, not in an instance, as in asic/pads_prep.sh.
"""
import re
import sys

PADS = 38
SIGNALS = {"clk": 8, "rst_n": 9, "sclk": 10, "cs_n": 11, "mosi": 12, "miso": 13, "busy": 14}
OUTPUTS = ("miso", "busy")
HEADER = """module user_project_wrapper (
    input wb_clk_i, input wb_rst_i, input wbs_stb_i, input wbs_cyc_i, input wbs_we_i,
    input [3:0] wbs_sel_i, input [31:0] wbs_dat_i, input [31:0] wbs_adr_i,
    output wbs_ack_o, output [31:0] wbs_dat_o,
    input [127:0] la_data_in, output [127:0] la_data_out, input [127:0] la_oenb,
    input [37:0] io_in, output [37:0] io_out, output [37:0] io_oeb,
    inout [28:0] analog_io,
    input user_clock2, output [2:0] user_irq
);
"""
PORTS = ("wb_clk_i wb_rst_i wbs_stb_i wbs_cyc_i wbs_we_i wbs_sel_i wbs_dat_i wbs_adr_i wbs_ack_o wbs_dat_o "
         "la_data_in la_data_out la_oenb io_in io_out io_oeb analog_io user_clock2 user_irq").split()


def body(path):
    """chip_top's module body: its wires and cells, without the header and
    the port directions (each port is declared a wire as well)."""
    out, on, hdr = [], False, False
    for line in open(path):
        if re.match(r"module chip_top *\(", line):
            on = hdr = True
        if on and hdr:
            if ");" in line:
                hdr = False
            continue
        if on and line.startswith("endmodule"):
            on = False
        if on and not re.match(r" *(input|output) ", line):
            out.append(line)
    text = "".join(out)
    for s in SIGNALS:
        if not re.search(r"^ *wire %s;" % s, text, re.M):
            sys.exit("chip_top's netlist has no wire %s" % s)
    for p in PORTS:
        if re.search(r"[^\w\\.$]%s[^\w$]" % p, text):
            sys.exit("chip_top's netlist has a name of the wrapper's: %s" % p)
    return text


def main():
    src, dst = sys.argv[1:]
    v = [HEADER, body(src)]
    for s, n in SIGNALS.items():
        if s in OUTPUTS:
            v.append("  sky130_fd_sc_hd__buf_2 pin_%s (.A(%s), .X(io_out[%d]));\n" % (s, s, n))
        else:
            cell = "clkbuf_4" if s == "clk" else "buf_2"
            v.append("  sky130_fd_sc_hd__%s pin_%s (.A(io_in[%d]), .X(%s));\n" % (cell, s, n, s))
    ties = []      # (instance, pin, net)
    for i in range(PADS):
        out = i in (SIGNALS[s] for s in OUTPUTS)
        if not out:
            ties.append(("tie_io_out_%d" % i, "LO", "io_out[%d]" % i))
        ties.append(("tie_io_oeb_%d" % i, "LO" if out else "HI", "io_oeb[%d]" % i))
    ties.append(("tie_wbs_ack_o", "LO", "wbs_ack_o"))
    ties += [("tie_wbs_dat_o_%d" % i, "LO", "wbs_dat_o[%d]" % i) for i in range(32)]
    ties += [("tie_la_data_out_%d" % i, "LO", "la_data_out[%d]" % i) for i in range(128)]
    ties += [("tie_user_irq_%d" % i, "LO", "user_irq[%d]" % i) for i in range(3)]
    inputs = [("wb_clk_i", 0), ("wb_rst_i", 0), ("wbs_stb_i", 0), ("wbs_cyc_i", 0), ("wbs_we_i", 0), ("wbs_sel_i", 4),
              ("wbs_dat_i", 32), ("wbs_adr_i", 32), ("la_data_in", 128), ("la_oenb", 128), ("io_in", PADS), ("user_clock2", 0)]
    diodes = 0
    for name, width in inputs:
        for i in range(max(width, 1)):
            net = "%s[%d]" % (name, i) if width else name
            if net == "io_in[%d]" % SIGNALS["clk"]:
                continue        # with a diode beside its buffer, clock tree synthesis ends in a segmentation fault
            v.append("  sky130_fd_sc_hd__diode_2 ant_%s (.DIODE(%s));\n" % (net.replace("[", "_").replace("]", ""), net))
            diodes += 1
    for inst, pin, net in ties:
        v.append("  sky130_fd_sc_hd__conb_1 %s (.%s(%s));\n" % (inst, pin, net))
    v.append("endmodule\n")
    text = "".join(v)
    if re.search(r"^ *assign|signed|chip_top", text, re.M):
        sys.exit("the netlist has an assign, a signed port or an instance of chip_top")
    open(dst, "w").write(text)
    print("%s: %d pins of chip_top on pads %d to %d, %d outputs tied, %d inputs with a diode" % (dst, len(SIGNALS), 8, 14, len(ties), diodes))


if __name__ == "__main__":
    main()
