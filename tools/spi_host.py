"""Host side of the chip's SPI interface (asic/chip_top.sv).

    python tools/spi_host.py --sim build/chip/tb_spi.vvp --mem build/cnn run [--n 10]
    python tools/spi_host.py --mem build/cnn frames      # no chip: what would be sent

`run` loads a compiled network into the chip (weights, layer table,
parameters, activation tables, constant tensors), then for every test input
writes it, starts a run, waits for it, and compares the class and every
logit with the golden model, the check the simulation testbench makes.

The chip has four commands; a command is the bytes sent while cs_n is low
(SPI mode 0, most significant bit first, words little-endian):
    01 WRITE  sel, address (2 bytes), words
              sel 0 weights (a word is P bytes), 1 parameters (7),
              2 activation tables (1), 4..7 buffers A..D (P; the input is
              buffer A from 0), 8 layer table (40)
    02 RUN    tok_pos (2 bytes), number of layers
    03 STATUS -> status (bit 0 busy, bit 1 a run has finished), class
              (2 bytes), busy cycles of the last run (4 bytes)
    04 LOGITS address (2 bytes) -> 4 bytes a logit
P is the network's MAC lanes (meta.hex's fifth word). The host needs the
four SPI wires only: it waits for a run by asking for the status, not by
the busy pin.

There is no chip. The one transport is `--sim`: the simulation
tb/tb_spi_bridge.sv (`make chip-host-sim` builds and runs it), where
chip_top's pins are driven by the bytes this program sends through a pair of
named pipes. A transport for real hardware is a class with `xfer`, like
`SimChip` below.
"""
import argparse
import os
import re
import select
import subprocess
import sys
import tempfile
from pathlib import Path

C_WRITE, C_RUN, C_STATUS, C_LOGITS = 1, 2, 3, 4
SEL_W, SEL_P, SEL_ACT, SEL_BUF, SEL_CFG = 0, 1, 2, 4, 8
CFG_BYTES, PARAM_BYTES = 40, 7
ST_BUSY, ST_DONE = 1, 2


class HostError(Exception):
    pass


def read_image(path, limit=None):
    """A memory image as {address: word}: one hex word a line, `@address`
    moves on (constant tensors), a word with x is one the file does not
    have."""
    out, addr = {}, 0
    with open(path) as f:
        for line in f:
            line = line.split("//")[0].strip()
            if not line:
                continue
            if line[0] == "@":
                addr = int(line[1:], 16)
                continue
            if "x" not in line.lower():
                out[addr] = int(line, 16)
            addr += 1
            if limit and addr >= limit:
                break
    return out


def read_hex(path, limit=None):
    img = read_image(path, limit)
    return [img[i] for i in range(len(img))]


def net_params(mem):
    """The integers of the network's net_params.vh."""
    text = (mem / "net_params.vh").read_text()
    return {k: int(v) for k, v in re.findall(r"localparam int (\w+)\s*=\s*(\d+);", text)}


def runs(image):
    """The image's words as (first address, [words]) for each run of
    consecutive addresses."""
    out = []
    for addr in sorted(image):
        if out and out[-1][0] + len(out[-1][1]) == addr:
            out[-1][1].append(image[addr])
        else:
            out.append((addr, [image[addr]]))
    return out


class Recorder:
    """A transport without a chip: keeps what is sent, answers zeros."""

    def __init__(self):
        self.sent = []

    def xfer(self, tx):
        self.sent.append(bytes(tx))
        return bytes(len(tx))

    def close(self):
        pass


class SimChip:
    """tb/tb_spi_bridge.sv under vvp, through two named pipes."""

    def __init__(self, vvp, spi_half=4, vcd=False):
        self.dir = tempfile.mkdtemp(prefix="suanpan-spi-")
        cmd, rsp = os.path.join(self.dir, "cmd"), os.path.join(self.dir, "rsp")
        os.mkfifo(cmd)
        os.mkfifo(rsp)
        args = ["vvp", "-n", str(vvp), f"+CMD={cmd}", f"+RSP={rsp}", f"+SPI_HALF={spi_half}"]
        self.proc = subprocess.Popen(args + (["+VCD"] if vcd else []), stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
        # read-write, so that neither open waits for a simulation that has died
        self.w = os.open(cmd, os.O_RDWR | os.O_NONBLOCK)
        self.r = os.open(rsp, os.O_RDWR)
        self.buf = b""

    def _gone(self):
        if self.proc.poll() is not None:
            raise HostError("the simulation ended:\n" + self.proc.stdout.read())

    def _ask(self, line):
        data = line.encode() + b"\n"
        while data:                 # a pipe holds less than a long command
            try:
                data = data[os.write(self.w, data):]
            except BlockingIOError:
                if not select.select([], [self.w], [], 1.0)[1]:
                    self._gone()
        while b"\n" not in self.buf:
            if select.select([self.r], [], [], 1.0)[0]:
                self.buf += os.read(self.r, 1 << 16)
            else:
                self._gone()
        answer, _, self.buf = self.buf.partition(b"\n")
        return answer.decode()

    def xfer(self, tx):
        answer = bytes.fromhex(self._ask(f"x {len(tx)} " + bytes(tx).hex(" ")))
        if len(answer) != len(tx):
            raise HostError(f"{len(answer)} bytes back for {len(tx)} sent")
        return answer

    def busy_pin(self):
        return self._ask("b") == "1"

    def busy_cycles(self):
        return int(self._ask("c"))

    def wait(self, clocks):
        self._ask(f"w {clocks}")

    def reset(self):
        self._ask("r")

    def close(self):
        if self.proc.poll() is None:
            os.write(self.w, b"q\n")
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        os.close(self.w)
        os.close(self.r)
        for name in ("cmd", "rsp"):
            os.unlink(os.path.join(self.dir, name))
        os.rmdir(self.dir)


class Chip:
    """The four commands, and a network loaded and run with them."""

    def __init__(self, port, lanes=8, chunk=4096, polls=20000):
        self.port, self.lanes, self.chunk, self.polls = port, lanes, chunk, polls
        self.bytes_sent = 0
        self.words_sent = 0

    def _xfer(self, tx):
        self.bytes_sent += len(tx)
        return self.port.xfer(tx)

    def write(self, sel, addr, words, word_bytes):
        """Words into a memory from an address on, in commands of at most
        `chunk` bytes of data."""
        per = max(1, self.chunk // word_bytes)
        for i in range(0, len(words), per):
            part = words[i:i + per]
            a = addr + i
            if a + len(part) > 1 << 16:
                raise HostError(f"address {a + len(part) - 1} does not fit 16 bits")
            data = b"".join(w.to_bytes(word_bytes, "little") for w in part)
            self._xfer(bytes([C_WRITE, sel, a & 255, a >> 8]) + data)
            self.words_sent += len(part)

    def write_image(self, sel, image, word_bytes):
        for addr, words in runs(image):
            self.write(sel, addr, words, word_bytes)

    def start(self, n_layers, tok_pos=0):
        self._xfer(bytes([C_RUN, tok_pos & 255, tok_pos >> 8, n_layers]))

    def status(self):
        """(status, class, busy cycles of the last run)."""
        r = self._xfer(bytes([C_STATUS]) + bytes(7))
        return r[1], int.from_bytes(r[2:4], "little") & 0xfff, int.from_bytes(r[4:8], "little")

    def logits(self, n, addr=0):
        r = self._xfer(bytes([C_LOGITS, addr & 255, addr >> 8]) + bytes(4 * n))
        return [int.from_bytes(r[3 + 4 * i:7 + 4 * i], "little", signed=True) for i in range(n)]

    def wait_done(self):
        """Ask for the status until the run has finished, `polls` times at
        most (a chip loaded with the wrong words may never finish)."""
        for _ in range(self.polls):
            st, cls, cycles = self.status()
            if not st & ST_BUSY:
                if not st & ST_DONE:
                    raise HostError(f"status {st:02x}: not busy, and no run has finished")
                return st, cls, cycles
        raise HostError(f"the run did not end in {self.polls} status commands")

    def load(self, mem):
        """A compiled network into the chip's memories. The layer table goes
        between the weights and the parameters, as in tb_chip_top."""
        meta = read_hex(mem / "meta.hex")
        p = net_params(mem)
        self.write_image(SEL_W, read_image(mem / "weights.hex", p["NET_W_WORDS"]), self.lanes)
        self.write(SEL_CFG, 0, read_hex(mem / "cfg.hex", meta[1]), CFG_BYTES)
        self.write(SEL_P, 0, read_hex(mem / "params.hex", p["NET_P_WORDS"]), PARAM_BYTES)
        if p.get("NET_ACT_TABLES", 0):
            self.write(SEL_ACT, 0, read_hex(mem / "act.hex", p["NET_ACT_TABLES"] * 256), 1)
        for i, name in enumerate("abcd"):
            if len(meta) > 3 and meta[3] >> i & 1:
                self.write_image(SEL_BUF + i, read_image(mem / f"buf{name}.hex"), self.lanes)

    def infer(self, words, n_layers, n_out, tok_pos=0):
        """One input through the network: (class, logits, busy cycles)."""
        self.write(SEL_BUF, 0, words, self.lanes)
        self.start(n_layers, tok_pos)
        st, cls, cycles = self.wait_done()
        return cls, self.logits(n_out), cycles


def lanes_of(mem):
    meta = read_hex(mem / "meta.hex")
    return meta[4] if len(meta) > 4 else 8


def cmd_run(args, port):
    mem = args.mem
    in_words, n_layers, n_out = read_hex(mem / "meta.hex")[:3]
    chip = Chip(port, lanes_of(mem), args.chunk, args.polls)
    chip.load(mem)
    loaded = chip.bytes_sent
    images = read_hex(mem / "images.hex", args.n * in_words)
    n = min(args.n, len(images) // in_words)
    g_class = read_hex(mem / "golden_class.hex", n)
    g_logits = read_hex(mem / "golden_logits.hex", n * n_out)
    g_logits = [v - (1 << 32) if v >> 31 else v for v in g_logits]
    pos = read_hex(mem / "tokpos.hex", n) if (mem / "tokpos.hex").exists() else [0] * n
    errors, total = 0, 0
    sim = hasattr(port, "busy_cycles")
    if sim:
        port.busy_cycles()
    for i in range(n):
        cls, logits, cycles = chip.infer(images[i * in_words:(i + 1) * in_words],
                                         n_layers, n_out, pos[i])
        total += cycles
        if cls != g_class[i]:
            errors += 1
            print(f"MISMATCH input {i} class: chip {cls}  golden {g_class[i]}")
        for k, (a, b) in enumerate(zip(logits, g_logits[i * n_out:(i + 1) * n_out])):
            if a != b:
                errors += 1
                if errors < 10:
                    print(f"MISMATCH input {i} logit {k}: chip {a}  golden {b}")
        if sim:
            seen = port.busy_cycles()
            if seen != cycles:
                errors += 1
                print(f"MISMATCH input {i} cycles: status {cycles}  busy pin {seen}")
    print(f"network           : {mem} ({n_layers} layers, {chip.lanes} lanes)")
    print(f"inputs run        : {n}")
    print(f"logits checked    : {n * n_out}")
    print(f"mismatches        : {errors}")
    if n:
        print(f"cycles / inference: {total // n} (compute only)")
    print(f"sent over SPI     : {loaded} bytes to load the network, "
          f"{(chip.bytes_sent - loaded) // max(n, 1)} an input")
    print("RESULT: PASS" if not errors and n else "RESULT: FAIL")
    return 0 if not errors and n else 1


def cmd_frames(args, port):
    mem = args.mem
    in_words, n_layers, n_out = read_hex(mem / "meta.hex")[:3]
    chip = Chip(port, lanes_of(mem), args.chunk)
    chip.load(mem)
    names = {C_WRITE: "WRITE", C_RUN: "RUN", C_STATUS: "STATUS", C_LOGITS: "LOGITS"}
    load = len(port.sent)
    chip.write(SEL_BUF, 0, read_hex(mem / "images.hex", in_words), chip.lanes)
    chip.start(n_layers)
    chip.status()
    chip.logits(n_out)
    for i, tx in enumerate(port.sent):
        if i == load:
            print("-- one input")
        head = tx[:12].hex(" ") + (" ..." if len(tx) > 12 else "")
        what = names[tx[0]] + (f" sel {tx[1]} at {tx[2] | tx[3] << 8}" if tx[0] == C_WRITE else "")
        print(f"{len(tx):6d} bytes  {what:24s} {head}")
    print(f"{chip.bytes_sent} bytes in {len(port.sent)} commands")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["run", "frames"])
    ap.add_argument("--mem", type=Path, default=Path("build/cnn"), help="the compiled network")
    ap.add_argument("--n", type=int, default=10, help="inputs to run")
    ap.add_argument("--sim", type=Path, help="tb_spi_bridge compiled by iverilog (a .vvp)")
    ap.add_argument("--spi-half", type=int, default=4,
                    help="simulation: half an SPI clock period in clk periods")
    ap.add_argument("--chunk", type=int, default=4096, help="most data bytes in one WRITE")
    ap.add_argument("--polls", type=int, default=20000,
                    help="most STATUS commands to wait for a run (8 bytes each)")
    ap.add_argument("--vcd", action="store_true", help="simulation: dump build/tb_spi_bridge.vcd")
    args = ap.parse_args()
    if args.command == "frames":
        return cmd_frames(args, Recorder())
    if not args.sim:
        ap.error("run needs a transport: --sim <vvp> is the only one there is")
    port = SimChip(args.sim, args.spi_half, args.vcd)
    try:
        return cmd_run(args, port)
    except HostError as e:
        print(f"error: {e}")
        print("RESULT: FAIL")
        return 1
    finally:
        port.close()


if __name__ == "__main__":
    sys.exit(main())
