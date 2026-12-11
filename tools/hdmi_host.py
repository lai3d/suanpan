#!/usr/bin/env python3
"""Host side of the HDMI bring-up design (fpga/tangnano20k/hdmi_core.sv).

    python tools/hdmi_host.py --port /dev/tty.usbserial-XXXX ping
    python tools/hdmi_host.py --port /dev/tty.usbserial-XXXX pattern
    python tools/hdmi_host.py --port /dev/tty.usbserial-XXXX demo
    python tools/hdmi_host.py --port /dev/tty.usbserial-XXXX show picture.ppm

`pattern` shows the test pattern, `demo` a picture made here (so that a
frame can be sent with no file at hand), `show` a binary PPM or PGM file
(P6 / P5, 8 bits) scaled to the frame buffer's 160x120 by taking the
nearest pixel. A frame is one byte a pixel: red 7:5, green 4:2, blue 1:0.
`frames` prints the bytes of the demo frame's first row without a board.
"""
import argparse
import sys

import numpy as np

FB_W, FB_H = 160, 120


def rgb332(img):
    """(H, W, 3) uint8 -> the frame's bytes."""
    img = np.asarray(img, dtype=np.uint8)
    assert img.shape == (FB_H, FB_W, 3), img.shape
    b = (img[..., 0] & 0xE0) | ((img[..., 1] >> 3) & 0x1C) | (img[..., 2] >> 6)
    return b.astype(np.uint8).tobytes()


def fit(img):
    """Any (h, w, 3) picture to the frame buffer's size, nearest pixel."""
    h, w = img.shape[:2]
    ys = (np.arange(FB_H) * h) // FB_H
    xs = (np.arange(FB_W) * w) // FB_W
    return img[ys][:, xs]


def read_pnm(path):
    data = open(path, "rb").read()
    fields, pos = [], 0
    while len(fields) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[pos:end])
        pos = end
    magic, w, h, maxv = fields[0], int(fields[1]), int(fields[2]), int(fields[3])
    if magic not in (b"P5", b"P6") or maxv != 255:
        sys.exit(f"{path}: need a binary PGM or PPM with 8 bits a sample")
    ch = 3 if magic == b"P6" else 1
    px = np.frombuffer(data, np.uint8, w * h * ch, pos + 1).reshape(h, w, ch)
    return np.repeat(px, 3, axis=2) if ch == 1 else px


def demo_picture():
    """Rings of colour round the centre, a white frame, a black corner mark
    at the top left: any flip or shift of the picture shows."""
    y, x = np.mgrid[0:FB_H, 0:FB_W]
    r = np.hypot(x - FB_W / 2, y - FB_H / 2)
    img = np.stack([(np.sin(r / 6.0) * 127 + 128),
                    (np.sin(r / 6.0 + 2.1) * 127 + 128),
                    (np.sin(r / 6.0 + 4.2) * 127 + 128)], axis=2).astype(np.uint8)
    img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = 255
    img[1:9, 1:9] = 0
    return img


def open_port(args):
    if not args.port:
        sys.exit("--port is required")
    import serial                      # pyserial; only needed with a board
    return serial.Serial(args.port, args.baud, timeout=args.timeout)


def expect_k(ser, what):
    r = ser.read(1)
    if r != b"K":
        sys.exit(f"{what}: expected 'K', got {r!r}")


def set_mode(ser, m):
    ser.write(b"M" + bytes([m]))
    expect_k(ser, "mode")


def send_frame(ser, img):
    ser.write(b"F" + rgb332(img))
    expect_k(ser, "frame")
    set_mode(ser, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", help="serial device of the board's USB bridge")
    ap.add_argument("--baud", type=int, default=3_000_000)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("command", choices=["ping", "pattern", "demo", "show", "frames"])
    ap.add_argument("file", nargs="?")
    args = ap.parse_args()

    if args.command == "frames":
        f = rgb332(demo_picture())
        print(len(f), f[:FB_W].hex())
        return
    ser = open_port(args)
    ser.reset_input_buffer()
    if args.command == "ping":
        ser.write(b"P")
        expect_k(ser, "ping")
        print("ping: ok")
    elif args.command == "pattern":
        set_mode(ser, 0)
        print("showing the test pattern")
    elif args.command == "demo":
        send_frame(ser, demo_picture())
        print("showing the demo picture")
    else:
        if not args.file:
            sys.exit("show needs a file")
        send_frame(ser, fit(read_pnm(args.file)))
        print(f"showing {args.file}")


if __name__ == "__main__":
    main()
