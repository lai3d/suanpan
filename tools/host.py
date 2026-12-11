"""Host side of the Tang Nano 20K UART interface.

    python tools/host.py --port /dev/tty.usbserial-XXXX ping
    python tools/host.py --port /dev/tty.usbserial-XXXX run [--n 100]
    python tools/host.py --port /dev/tty.usbserial-XXXX cycles
    python tools/host.py --port /dev/tty.usbserial-XXXX --mem build/resnet weights
    python tools/host.py frames [--n 3]         # no board: show what would be sent
    python tools/host.py --mem build/cnn --n 10 flashimg   # -> <mem>/flash.bin
    python tools/host.py --port /dev/tty.usbserial-XXXX --n 10 listen
    python tools/host.py --port /dev/tty.usbserial-XXXX --n 10 play
    python tools/host.py --port /dev/tty.usbserial-XXXX --mem build/charlm \
        --prompt "ROMEO:" --n 300 generate
    python tools/host.py --port /dev/tty.usbserial-XXXX --mem build/dit \
        --digits 0123456789 diffuse

`run` sends MNIST test images to the board and compares the returned class
and logits with the golden model exported by `make model`, the same check the
simulation testbench makes. It ends by reading the accelerator's cycle count
for the last image. Each input is preceded by 'T' and its tok_pos
(tokpos.hex), which only a decoder with a KV cache uses.

`generate` runs a character-level language model (`make charlm`, a
bitstream built with SDRAM=1) on the board: it feeds the prompt one
character per inference, then feeds back each predicted character (greedy),
and prints the text. When the context is full it starts again at position
0 with the last half of the context. It ends with the cycle count of the
last character and the share of it spent waiting for weights from SDRAM.

`diffuse` draws digits with a diffusion transformer (`make dit`, SDRAM=1):
the host runs the DDIM sampler of model/diffusion.py and the board the
model, once per digit and denoising step, and writes <mem>/board.png. With
the compiler's digits and seed it also checks every logit. With `--hdmi`
(a bitstream built with HDMI=1) it also sends the digits to the monitor
after every step: a 160x120 frame of grey levels, five digits to a row.

Protocol (see fpga/tangnano20k/top.sv):
    'P'                      -> 'K'
    'F' + 19,200 bytes       -> 'K'    (HDMI builds) a frame for the monitor
    'M' + mode               -> 'K'    (HDMI builds) bit 0 frame buffer or
                                       test pattern, bit 1 grey or colour
    'I' + input words (LE)   -> class (1 byte) + n_out int32 logits (LE)
    'C'                      -> uint32 (LE): busy clock cycles of the latest run
    'H'                      -> uint32 (LE): the board's clock, in Hz
    'L'                      -> uint32 (LE): of the busy cycles, those spent
                                       waiting for weights from SDRAM
    'T' + uint16 (LE)        -> 'K'   tok_pos for the following inputs
    'W' + weight words (LE)  -> 'K'   (bitstreams built with SDRAM=1: the
                                       weights go to SDRAM, once per power-up)
    'S'                      -> one byte (Tang Mega 138K Pro only, see
                                       fpga/tangmega138k/core.sv): bit 0, the
                                       DDR3 is calibrated; 'W' is ignored
                                       until then, and answers 'E' if a word
                                       was lost on the way to the DDR3
    'N'                      -> as 'I' (standalone mode only: plays the next
                                       image from the flash, like a press of S1)

n_out is the network's output count, read from meta.hex. A word is as many
bytes as the network has MAC lanes (8 or 16, or 32 on the Tang Mega 138K
Pro, whose UART runs at 2 Mbaud: --baud 2000000; meta.hex's fifth word).

Standalone mode (bitstreams built with FLASH=1, the default): `flashimg`
writes the network's weights and its first n test images into flash.bin, in
the layout top.sv reads; `make fpga-flash-data` writes that to the board's
flash at 4 MB. At power-up the board plays the weights (SDRAM=1) and image 0;
each press of S1 plays the next image. The replies still go out on the UART:
`listen` checks them against the golden model as they arrive. `play` steps
through the flash with 'N' (n = the images in the flash) and checks each
reply, starting after image 0, which the board played at power-up.
"""
import argparse
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def read_hex(path, limit=None):
    out = []
    with open(path) as f:
        for line in f:
            out.append(int(line, 16))
            if limit and len(out) >= limit:
                break
    return out


def word_bytes(mem):
    """Bytes in a memory word: the MAC lanes the network was compiled for
    (meta.hex's fifth word; networks compiled before it existed have 8)."""
    meta = read_hex(mem / "meta.hex")
    return meta[4] if len(meta) > 4 else 8


def pack_words(words, wb):
    return b"".join(w.to_bytes(wb, "little") for w in words)


def tok_frame(pos):
    return b"T" + struct.pack("<H", pos)


def load_vectors(mem, n, tokpos=False):
    """Images as UART frames plus the golden class and logits for each.
    tokpos: each frame starts with 'T' and the image's tok_pos (the board
    answers 'K' before the class)."""
    in_words, _, n_out = read_hex(mem / "meta.hex")[:3]
    wb = word_bytes(mem)
    words = read_hex(mem / "images.hex", n * in_words)
    # the board sends the low byte of the argmax (a network may have up to 4,096 outputs)
    classes = [c & 255 for c in read_hex(mem / "golden_class.hex", n)]
    logits = read_hex(mem / "golden_logits.hex", n * n_out)
    pos = read_hex(mem / "tokpos.hex", n) if (mem / "tokpos.hex").exists() else [0] * n
    frames = [(tok_frame(pos[i]) if tokpos else b"") + b"I"
              + pack_words(words[i * in_words:(i + 1) * in_words], wb)
              for i in range(n)]
    signed = [v - (1 << 32) if v >> 31 else v for v in logits]
    return frames, classes, [signed[i * n_out:(i + 1) * n_out] for i in range(n)]


def open_port(args):
    import serial                      # pyserial; only needed with a board
    return serial.Serial(args.port, args.baud, timeout=args.timeout)


def read_word(port, cmd):
    port.write(cmd)
    reply = port.read(4)
    return struct.unpack("<I", reply)[0] if len(reply) == 4 else None


def read_cycles(port):
    """(busy cycles of the latest run, clock in Hz, cycles of it spent
    waiting for weights) from the board."""
    return read_word(port, b"C"), read_word(port, b"H"), read_word(port, b"L")


def print_cycles(reply, what="inference"):
    cycles, hz, load = reply
    if cycles is None:
        print("cycles            : no reply")
    elif hz is None:
        print(f"cycles            : {cycles} per {what} (clock unknown)")
    else:
        print(f"cycles            : {cycles} per {what} "
              f"({cycles / hz * 1000:.3f} ms at {hz / 1e6:g} MHz)")
    if cycles and load:
        print(f"  waiting for weights: {load} ({load / cycles * 100:.1f}%), "
              f"computing {cycles - load}")


def cmd_cycles(args):
    with open_port(args) as port:
        port.reset_input_buffer()
        reply = read_cycles(port)
    print_cycles(reply)
    return 0 if reply[0] is not None else 1


def cmd_status(args):
    """The Tang Mega 138K Pro's 'S': is its DDR3 calibrated?"""
    with open_port(args) as port:
        port.reset_input_buffer()
        port.write(b"S")
        reply = port.read(1)
    if len(reply) != 1 or reply[0] > 1:
        print(f"status: FAILED (got {reply!r})")
        return 1
    print("status: DDR3", "calibrated" if reply[0] else "not calibrated")
    return 0 if reply[0] else 1


def cmd_weights(args):
    words = read_hex(args.mem / "weights.hex")
    data = b"W" + pack_words(words, word_bytes(args.mem))
    with open_port(args) as port:
        port.reset_input_buffer()
        start = time.time()
        port.write(data)
        reply = port.read(1)
    ok = reply == b"K"
    print(f"weights: {len(words)} words ({len(data) - 1} bytes) in {time.time() - start:.2f} s:",
          "ok" if ok else f"FAILED (got {reply!r})")
    return 0 if ok else 1


def cmd_ping(args):
    with open_port(args) as port:
        port.reset_input_buffer()
        port.write(b"P")
        reply = port.read(1)
    print("ping:", "ok" if reply == b"K" else f"FAILED (got {reply!r})")
    return 0 if reply == b"K" else 1


def cmd_run(args):
    frames, classes, logits = load_vectors(args.mem, args.n, tokpos=True)
    labels = read_hex(args.mem / "labels.hex", args.n)
    n_out = len(logits[0])
    reply_len = 2 + 4 * n_out                  # 'K' for 'T', then the class
    bad = correct = 0
    start = time.time()
    with open_port(args) as port:
        port.reset_input_buffer()
        for i, frame in enumerate(frames):
            port.write(frame)
            reply = port.read(reply_len)
            if len(reply) != reply_len:
                print(f"image {i}: timeout, got {len(reply)} of {reply_len} bytes")
                bad += 1
                time.sleep(0.3)        # longer than the board's receive timeout
                port.reset_input_buffer()
                continue
            got = list(struct.unpack(f"<{n_out}i", reply[2:]))
            if reply[:1] != b"K" or reply[1] != classes[i] or got != logits[i]:
                bad += 1
                if bad <= 10:
                    print(f"image {i}: MISMATCH class {reply[1]} (golden {classes[i]})")
            correct += reply[1] == labels[i]
        took = time.time() - start
        cycles = read_cycles(port)
    print(f"images sent       : {len(frames)}")
    print(f"mismatches        : {bad}")
    print(f"accuracy vs label : {correct} / {len(frames)}")
    print(f"time              : {took:.1f} s ({took / len(frames) * 1000:.1f} ms per image)")
    print_cycles(cycles)
    print("RESULT:", "PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


FLASH_MAGIC = b"SPNF"


def flash_image(mem, n):
    in_words = read_hex(mem / "meta.hex")[0]
    weights = read_hex(mem / "weights.hex")
    images = read_hex(mem / "images.hex", n * in_words)
    if len(images) != n * in_words:
        raise SystemExit(f"{mem}/images.hex holds fewer than {n} images")
    wb = word_bytes(mem)
    head = FLASH_MAGIC + struct.pack("<IHHI", len(weights), in_words, n, wb)
    return head + pack_words(weights + images, wb)


def cmd_flashimg(args):
    data = flash_image(args.mem, args.n)
    out = args.mem / "flash.bin"
    out.write_bytes(data)
    print(f"{out}: {len(data)} bytes, {args.n} images")
    return 0


def cmd_listen(args):
    """Checks the replies of images played from flash: image 0 at power-up,
    then one per button press, wrapping after n."""
    _, classes, logits = load_vectors(args.mem, args.n)
    n_out = len(logits[0])
    reply_len = 1 + 4 * n_out
    bad = 0
    with open_port(args) as port:
        port.timeout = None if args.timeout <= 0 else args.timeout   # 0: wait forever
        idx = 0
        while True:
            first = port.read(1)
            if not first:
                break
            if first == b"K":          # 'W' acknowledged: weights are in SDRAM
                print("weights loaded from flash")
                continue
            reply = first + port.read(reply_len - 1)
            if len(reply) != reply_len:
                print(f"short reply: {reply.hex()}"); bad += 1; break
            got = list(struct.unpack(f"<{n_out}i", reply[1:]))
            ok = reply[0] == classes[idx] and got == logits[idx]
            bad += not ok
            print(f"image {idx}: class {reply[0]}, {'logits match' if ok else 'MISMATCH'}")
            idx = (idx + 1) % args.n
    print("RESULT:", "PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


def cmd_play(args):
    _, classes, logits = load_vectors(args.mem, args.n)
    n_out = len(logits[0])
    reply_len = 1 + 4 * n_out
    bad = 0
    with open_port(args) as port:
        port.reset_input_buffer()
        for k in range(1, args.n + 1):
            idx = k % args.n
            port.write(b"N")
            reply = port.read(reply_len)
            if len(reply) != reply_len:
                print(f"'N' {k}: got {len(reply)} of {reply_len} bytes"); bad += 1; break
            got = list(struct.unpack(f"<{n_out}i", reply[1:]))
            ok = reply[0] == classes[idx] and got == logits[idx]
            bad += not ok
            print(f"image {idx} from flash: class {reply[0]}, {'logits match' if ok else 'MISMATCH'}")
        cycles = read_cycles(port)
    print_cycles(cycles)
    print("RESULT:", "PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


def lm_input(vocab, ch, pos, in_words, wb):
    """The input words of character ch at position pos: one-hot of the
    character, then of the position (examples/train_char_lm.py)."""
    x = bytearray(wb * in_words)
    x[vocab.index(ch)] = x[len(vocab) + pos] = 127
    return b"I" + bytes(x)


def cmd_generate(args):
    import json
    meta = json.loads((args.mem / "vocab.json").read_text())
    vocab, ctx = meta["vocab"], meta["context"]
    in_words, _, n_out = read_hex(args.mem / "meta.hex")[:3]
    wb = word_bytes(args.mem)
    if n_out != len(vocab) or not args.prompt or set(args.prompt) - set(vocab):
        raise SystemExit("the prompt must be characters of the model's vocabulary")
    text = args.prompt
    reply_len = 2 + 4 * n_out
    fed = []                                   # characters in the KV cache, in order
    start = time.time()
    with open_port(args) as port:
        port.reset_input_buffer()
        i = 0                                  # next character of text to feed
        steps = 0
        print(text, end="", flush=True)
        while len(text) < len(args.prompt) + args.n:
            if len(fed) == ctx:                # context full: keep its last half
                fed = []
                i = len(text) - ctx // 2
            port.write(tok_frame(len(fed)) + lm_input(vocab, text[i], len(fed), in_words, wb))
            reply = port.read(reply_len)
            if len(reply) != reply_len or reply[:1] != b"K":
                print(f"\nno reply at character {len(text)} ({len(reply)} bytes)")
                return 1
            fed.append(text[i])
            steps += 1
            i += 1
            if i == len(text):                 # past the prompt: predict the next one
                text += vocab[reply[1]]
                print(vocab[reply[1]], end="", flush=True)
        took = time.time() - start
        cycles = read_cycles(port)
    print(f"\n\ncharacters        : {args.n} generated, {steps} inferences")
    print(f"time              : {took:.2f} s ({took / steps * 1000:.2f} ms per inference, "
          "mostly the UART)")
    print_cycles(cycles, "character")
    return 0


FB_W, FB_H = 160, 120          # the monitor's frame buffer (HDMI builds)


def send_frame(port, frame):
    """'F': a frame for the monitor, FB_W x FB_H bytes, rows from the top."""
    assert len(frame) == FB_W * FB_H
    port.write(b"F" + frame)
    if port.read(1) != b"K":
        raise SystemExit("no answer to a frame: is the bitstream built with HDMI=1?")


def video_mode(port, mode):
    """'M': bit 0 shows the frame buffer (0: the test pattern), bit 1 takes
    its bytes as grey levels (0: red 7:5, green 4:2, blue 1:0)."""
    port.write(b"M" + bytes([mode]))
    if port.read(1) != b"K":
        raise SystemExit("no answer to the video mode: is the bitstream built with HDMI=1?")


def cmd_diffuse(args):
    """Draw digits with a diffusion model (`make dit`, tools/compile.py
    --diffusion): the host runs the DDIM sampler of model/diffusion.py, the
    board the model, one 'I' per digit and step. With the digits and seed the
    compiler drew, every reply is also compared with the golden logits."""
    import json
    sys.path.insert(0, str(ROOT / "model"))
    import numpy as np
    import diffusion as df
    meta = json.loads((args.mem / "diffusion.json").read_text())
    in_words, _, n_out = read_hex(args.mem / "meta.hex")[:3]
    wb = word_bytes(args.mem)
    digits = [int(d) for d in args.digits] if args.digits else meta["digits"]
    seed = meta["seed"] if args.seed is None else args.seed
    golden = None
    if digits == meta["digits"] and seed == meta["seed"]:
        n = len(digits) * meta["steps"]
        g = read_hex(args.mem / "golden_logits.hex", (meta["first"] + n) * n_out)
        golden = np.array(g[meta["first"] * n_out:], np.int64).astype(np.uint32).view(np.int32)
        golden = golden.reshape(n, n_out)
    reply_len = 1 + 4 * n_out
    done = bad = 0
    with open_port(args) as port:
        port.reset_input_buffer()

        def v_fn(inputs):
            nonlocal done, bad
            out = []
            for x in inputs:                   # (64, CH) integers 0..127
                x = np.pad(x, ((0, 0), (0, (-x.shape[1]) % wb)))
                frame = b"I" + x.astype(np.uint8).tobytes()
                if len(frame) != 1 + in_words * wb:
                    raise SystemExit(f"{args.mem} does not take this model's input")
                port.write(frame)
                reply = port.read(reply_len)
                if len(reply) != reply_len:
                    raise SystemExit(f"no reply at inference {done} ({len(reply)} bytes)")
                got = np.frombuffer(reply[1:], "<i4")
                if golden is not None and not (got == golden[done]).all():
                    bad += 1
                done += 1
                out.append(got * meta["out_scale"])
            return np.array(out)

        def show(_, xs):
            # the digits so far on the monitor: grey levels, five to a row
            px = df.to_pixels(xs)[:15]
            fb = np.zeros((FB_H, FB_W), np.uint8)
            y0 = (FB_H - df.SIZE * -(-len(px) // 5)) // 2
            for k, im in enumerate(px):
                r, c = divmod(k, 5)
                fb[y0 + r * df.SIZE:y0 + (r + 1) * df.SIZE, c * df.SIZE:(c + 1) * df.SIZE] = im
            send_frame(port, fb.tobytes())

        if args.hdmi:
            video_mode(port, 3)
        start = time.time()
        x, _ = df.sample(v_fn, digits, seed=seed, steps=meta["steps"],
                         on_step=show if args.hdmi else None)
        took = time.time() - start
        cycles = read_cycles(port)
    for i in range(0, len(x), 5):
        rows = zip(*(df.ascii_art(im).split("\n") for im in x[i:i + 5]))
        print("\n".join("  ".join(r) for r in rows) + "\n")
    out = args.mem / "board.png"
    df.write_png(out, df.grid(df.to_pixels(x), len(x)), 3)
    print(f"digits            : {''.join(map(str, digits))}, seed {seed} -> {out}")
    print(f"inferences        : {done} ({meta['steps']} steps of {len(digits)} digits)")
    if golden is not None:
        print(f"mismatches        : {bad} (with the golden model's logits)")
    print(f"time              : {took:.2f} s ({took / done * 1000:.1f} ms per inference, "
          "with the UART)")
    print_cycles(cycles, "step")
    return 1 if bad else 0


def cmd_frames(args):
    frames, classes, logits = load_vectors(args.mem, args.n, tokpos=True)
    for i, frame in enumerate(frames):
        print(f"image {i}: {len(frame)} bytes, starts {frame[:12].hex()}, "
              f"expect class {classes[i]}, logit[0] {logits[i][0]}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["ping", "status", "run", "cycles", "weights", "frames", "flashimg",
                                        "listen", "play", "generate", "diffuse"])
    ap.add_argument("--port", help="serial device of the board's USB bridge")
    ap.add_argument("--baud", type=int, default=3_000_000)
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=100, help="number of test images")
    ap.add_argument("--mem", type=Path, default=ROOT / "build" / "cnn")
    ap.add_argument("--prompt", default="ROMEO:", help="generate: the text to continue")
    ap.add_argument("--digits", help="diffuse: the digits to draw (default: the compiler's)")
    ap.add_argument("--seed", type=int, help="diffuse: the starting noise (default: the compiler's)")
    ap.add_argument("--hdmi", action="store_true",
                    help="diffuse: show the digits on the monitor after every step (HDMI=1 builds)")
    args = ap.parse_args()
    if args.command not in ("frames", "flashimg") and not args.port:
        ap.error("--port is required to talk to a board")
    return {"ping": cmd_ping, "status": cmd_status, "run": cmd_run, "cycles": cmd_cycles,
            "weights": cmd_weights, "frames": cmd_frames, "flashimg": cmd_flashimg,
            "listen": cmd_listen, "play": cmd_play, "generate": cmd_generate,
            "diffuse": cmd_diffuse}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
