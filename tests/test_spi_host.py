"""Tests of tools/spi_host.py that need no chip and no simulation: what it
reads from a memory image and the bytes it sends. `make chip-host-sim` is
the test against chip_top; these reach what no compiled network does (a
constant tensor that does not start at address 0, a tok_pos of 256 or
more, an address past 16 bits)."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import spi_host as sh


def image(text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.hex"
        p.write_text(text)
        return sh.read_image(p)


def test_image_addresses():
    img = image("@10\n01\n02\n// a comment\n@20\n03\nxx\n05\n")
    assert img == {0x10: 1, 0x11: 2, 0x20: 3, 0x22: 5}
    assert sh.runs(img) == [(0x10, [1, 2]), (0x20, [3]), (0x22, [5])]
    assert image("0a\n0b\n") == {0: 10, 1: 11}


def test_image_limit():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.hex"
        p.write_text("01\n02\n03\n04\n")
        assert sh.read_hex(p, 3) == [1, 2, 3]
        assert sh.read_hex(p) == [1, 2, 3, 4]


def test_write_chunks():
    port = sh.Recorder()
    chip = sh.Chip(port, lanes=8, chunk=16)
    chip.write(sh.SEL_W, 0x1fe, [0x0807060504030201, 2, 3, 4, 5], 8)
    assert port.sent == [
        bytes([1, 0, 0xfe, 0x01, 1, 2, 3, 4, 5, 6, 7, 8, 2, 0, 0, 0, 0, 0, 0, 0]),
        bytes([1, 0, 0x00, 0x02, 3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]),
        bytes([1, 0, 0x02, 0x02, 5, 0, 0, 0, 0, 0, 0, 0]),
    ]
    assert chip.words_sent == 5 and chip.bytes_sent == 52
    # a word longer than a chunk still goes out whole
    port.sent.clear()
    chip.write(sh.SEL_CFG, 3, [1 << 319, 7], sh.CFG_BYTES)
    assert [len(t) for t in port.sent] == [44, 44]
    assert port.sent[0][:4] == bytes([1, 8, 3, 0]) and port.sent[0][-1] == 0x80
    assert port.sent[1][:5] == bytes([1, 8, 4, 0, 7])


def test_write_image_runs():
    port = sh.Recorder()
    chip = sh.Chip(port, lanes=8)
    chip.write_image(sh.SEL_BUF + 2, {0x300: 1, 0x301: 2, 0x10: 9}, 8)
    assert [t[:4] for t in port.sent] == [bytes([1, 6, 0x10, 0]), bytes([1, 6, 0, 3])]
    assert len(port.sent[1]) == 4 + 16


def test_address_range():
    chip = sh.Chip(sh.Recorder(), lanes=8)
    chip.write(sh.SEL_W, 0xffff, [1], 8)
    try:
        chip.write(sh.SEL_W, 0xffff, [1, 2], 8)
    except sh.HostError:
        return
    assert False, "a write past address 65535 must be refused"


def test_run_and_answers():
    port = sh.Recorder()
    chip = sh.Chip(port)
    chip.start(33, tok_pos=0x2a5)
    assert port.sent == [bytes([2, 0xa5, 0x02, 33])]

    class Answers(sh.Recorder):
        def xfer(self, tx, nread=0):
            self.sent.append((bytes(tx), nread))
            if tx[0] == sh.C_STATUS:
                return bytes([2, 0x34, 0xf2, 0x78, 0x56, 0x34, 0x12])
            return bytes([0xfe, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x40])

    chip = sh.Chip(Answers())
    assert chip.status() == (2, 0x234, 0x12345678)
    assert chip.port.sent[-1] == (bytes([3]), 7)
    assert chip.logits(2, addr=0x105) == [-2, 1 << 30]
    assert chip.port.sent[-1] == (bytes([4, 0x05, 0x01]), 8)


def test_wait_gives_up():
    class Busy(sh.Recorder):
        def xfer(self, tx, nread=0):
            self.sent.append(bytes(tx))
            return bytes([1]) + bytes(6)

    chip = sh.Chip(Busy(), polls=5)
    try:
        chip.wait_done()
    except sh.HostError:
        assert len(chip.port.sent) == 5
        return
    assert False, "a run that never ends must be given up"


class Wire:
    """A serial port that keeps what is written and answers from a list."""

    def __init__(self, answers=b""):
        self.out, self.answers = b"", answers

    def write(self, data):
        self.out += bytes(data)

    def read(self, n):
        got, self.answers = self.answers[:n], self.answers[n:]
        return got


def test_bridge_frames():
    """The UART bridge's frames (fpga/uart_spi.sv), lengths past a byte."""
    wire = Wire(bytes([0x11, 0x22, 0x33]))
    port = sh.UartBridge(wire)
    assert port.xfer(bytes([4, 5, 1]), 3) == bytes([0x11, 0x22, 0x33])
    assert wire.out == b"X" + bytes([3, 0, 3, 0, 4, 5, 1])
    wire.out = b""
    assert port.xfer(bytes(300)) == b""
    assert wire.out == b"X" + bytes([0x2c, 0x01, 0, 0]) + bytes(300)
    wire.out, wire.answers = b"", bytes(0x1234)
    assert len(port.xfer(bytes([3]), 0x1234)) == 0x1234
    assert wire.out == b"X" + bytes([1, 0, 0x34, 0x12, 3])
    # an answer that stops short is an error, not a short result
    wire.answers = bytes(2)
    try:
        port.xfer(bytes([3]), 7)
    except sh.HostError:
        pass
    else:
        assert False, "a short answer must be refused"
    wire.out, wire.answers = b"", b"K" + bytes([1]) + b"K"
    assert port.ping() and port.busy_pin()
    port.reset()
    assert wire.out == b"PBR"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok   {t.__name__}")
    print(f"{len(tests)} tests passed")
