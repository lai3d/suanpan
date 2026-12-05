"""The smallest weight ring a compiled network runs in when its weights are
streamed (nn_accel's W_STREAM, the DDR3 fetcher).

    python tools/min_ring.py build/charlm      # prints a word count

A layer with one output pixel reads its weights once, in order, so the ring
only has to hold the words of a kernel (nn_accel steps from kernel to kernel
with one wrap of the ring); a layer with several output pixels rereads all
of its weights for every pixel, so all of them must be in the ring at once.
The fetcher also needs room for one DDR3 beat (256 bits): while nn_accel
waits for a word, the ring may hold nothing else, and the fetcher reads a
whole beat at a time. The smallest ring is not a fast one: it holds less
than the DDR3's read latency's worth of words, so nn_accel mostly waits.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
import nnc  # noqa: E402


def min_ring(net):
    net = Path(net)
    cfg = [int(line, 16) for line in (net / "cfg.hex").read_text().split()]
    seg = [int(line, 16) & 0xFFFFF for line in (net / "wseg.hex").read_text().split()]
    meta = (net / "meta.hex").read_text().split()
    lanes = int(meta[4], 16) if len(meta) > 4 else 8
    need = max(1, 256 // (8 * lanes))
    for c, n in zip(cfg, seg):
        if n == 0:
            continue
        pixels = nnc.cfg_field(c, "out_w") * nnc.cfg_field(c, "out_h")
        kernel = nnc.cfg_field(c, "w_cstride")
        if nnc.cfg_field(c, "w4"):
            kernel = (kernel + 1) // 2      # it counts half words
        need = max(need, n if pixels > 1 else kernel)
    return need


if __name__ == "__main__":
    print(min_ring(sys.argv[1]))
