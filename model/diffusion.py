"""Diffusion sampling for the MNIST diffusion transformer
(examples/train_mnist_dit.py), shared by the training script, the compiler
(tools/compile.py --diffusion) and the board (tools/host.py diffuse).

Images are 32x32 (MNIST padded by 2), values in [-1, 1], background -1. The
model sees 64 tokens, one per 4x4 patch, each of CH = 42 inputs in [0, 1],
in 127ths as the accelerator's input is:
    16  the patch of the noisy image x_t, as (x + 3) / 6, clipped
    16  sinusoidal features of the time step t, as (f + 1) / 2
    10  a one-hot of the digit to draw
and predicts v = sqrt(a) eps - sqrt(1 - a) x0 for each patch (64 x 16
values; a = alpha_bar(t)), from which both the clean image and the noise
follow without dividing by a small number, as predicting eps would at the
noisiest steps (x0 = (x - sqrt(1 - a) eps) / sqrt(a), sqrt(a) = 0.006 at
t = 999: a tiny model's error there became speckle). The sampler is DDIM
(deterministic) over STEPS of the T = 1000 training steps, with the DDPM
linear schedule. Everything here is numpy in float64, so the compiler's
golden model and the board, given the same logits, take the same path.
"""
import struct
import zlib

import numpy as np

T = 1000
SIZE, PATCH = 32, 4
GRID = SIZE // PATCH                 # 8 x 8 tokens
TOK, PIX = GRID * GRID, PATCH * PATCH
TFEAT, NCLS = 16, 10
CH = PIX + TFEAT + NCLS
RANGE = 3.0                          # x_t enters the model as (x + RANGE) / (2 RANGE)
STEPS = 20


def alpha_bar():
    return np.cumprod(1 - np.linspace(1e-4, 0.02, T))


def time_features(t):
    """(N,) time steps -> (N, TFEAT) in [-1, 1]."""
    half = TFEAT // 2
    freq = np.exp(-np.log(10000.0) * np.arange(half) / half)
    a = np.asarray(t, np.float64)[:, None] * freq
    return np.concatenate([np.sin(a), np.cos(a)], 1)


def patches(x):
    """(N, 32, 32) -> (N, 64, 16), tokens row by row, pixels row by row."""
    n = len(x)
    return x.reshape(n, GRID, PATCH, GRID, PATCH).transpose(0, 1, 3, 2, 4).reshape(n, TOK, PIX)


def unpatch(p):
    n = len(p)
    return p.reshape(n, GRID, GRID, PATCH, PATCH).transpose(0, 1, 3, 2, 4).reshape(n, SIZE, SIZE)


def model_input(x, t, c):
    """The model's input for images x (N, 32, 32) at time steps t (N,) and
    digits c (N,): (N, 64, CH) integers 0..127 (the value times 127)."""
    n = len(x)
    u = np.clip((patches(x) + RANGE) / (2 * RANGE), 0, 1)
    tf = np.broadcast_to(((time_features(t) + 1) / 2)[:, None], (n, TOK, TFEAT))
    oh = np.zeros((n, TOK, NCLS))
    oh[np.arange(n), :, np.asarray(c)] = 1
    return np.round(np.concatenate([u, tf, oh], 2) * 127).astype(np.int64)


def schedule(steps=STEPS):
    """The time steps DDIM visits, from T - 1 down to 0."""
    return np.round(np.linspace(T - 1, 0, steps)).astype(np.int64)


def target(x0, eps, t):
    """What the model learns to predict: v, as images (N, 32, 32)."""
    a = alpha_bar()[np.asarray(t)][:, None, None]
    return np.sqrt(a) * eps - np.sqrt(1 - a) * x0


def ddim_step(x, v, t, t_prev):
    """One deterministic DDIM step from t to t_prev (-1: the end) given the
    predicted v (N, 32, 32). The clean image is clipped to [-1, 1]."""
    ab = alpha_bar()
    a = ab[t]
    x0 = np.clip(np.sqrt(a) * x - np.sqrt(1 - a) * v, -1, 1)
    if t_prev < 0:
        return x0
    eps = (x - np.sqrt(a) * x0) / np.sqrt(1 - a)
    b = ab[t_prev]
    return np.sqrt(b) * x0 + np.sqrt(1 - b) * eps


def sample(v_fn, c, seed=0, steps=STEPS, on_step=None):
    """Draw one image per digit in c. v_fn(inputs) maps the model's integer
    input (N, 64, CH) to its prediction (N, 64, 16). Returns the images
    (N, 32, 32) in [-1, 1] and the inputs of every step, in order.
    on_step(i, x), if given, is called with the images after step i."""
    c = np.asarray(c)
    x = np.random.default_rng(seed).standard_normal((len(c), SIZE, SIZE))
    ts = schedule(steps)
    inputs = []
    for i, t in enumerate(ts):
        inp = model_input(x, np.full(len(c), t), c)
        inputs.append(inp)
        v = unpatch(np.asarray(v_fn(inp), np.float64))
        x = ddim_step(x, v, t, ts[i + 1] if i + 1 < len(ts) else -1)
        if on_step is not None:
            on_step(i, x)
    return x, inputs


def to_pixels(x):
    """[-1, 1] -> 0..255."""
    return np.round((np.clip(x, -1, 1) + 1) * 127.5).astype(np.uint8)


def write_png(path, img, scale=1):
    """A grayscale image (H, W) uint8 as a PNG, each pixel scale x scale."""
    img = np.kron(np.asarray(img, np.uint8), np.ones((scale, scale), np.uint8))
    h, w = img.shape
    raw = b"".join(b"\0" + img[r].tobytes() for r in range(h))

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    open(path, "wb").write(png)


def grid(images, cols):
    """(N, H, W) -> one image, cols across, a 2-pixel gap."""
    n, h, w = images.shape
    rows = -(-n // cols)
    out = np.zeros((rows * (h + 2) - 2, cols * (w + 2) - 2), images.dtype)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        out[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = im
    return out


def ascii_art(img):
    """A 32x32 image in [-1, 1] as 16 lines of 32 characters (two rows each)."""
    shades = " .:-=+*#%@"
    v = (np.clip(img, -1, 1) + 1) / 2
    v = (v[0::2] + v[1::2]) / 2
    return "\n".join("".join(shades[min(9, int(p * 10))] for p in row) for row in v)
