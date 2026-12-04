"""Train a small diffusion transformer (DiT) that draws MNIST digits, with
PyTorch, and export it for the accelerator.

    uv run --python 3.13 --with torch --with onnx examples/train_mnist_dit.py
    make dit             # tools/compile.py --diffusion, see the Makefile
    make sim-full MEM=build/dit N_FULL=40

32x32 images (MNIST padded by 2), 4x4 patches: 64 tokens. Each token's input
is its patch of the noisy image, sinusoidal features of the time step and a
one-hot of the digit to draw (model/diffusion.py), so the conditioning is
added to every token by the embedding, a matrix product, rather than by
DiT's adaLN, which would need an elementwise product of two activations.
Three pre-norm blocks of two-head attention (not causal) and a SiLU MLP,
LayerNorm, D = 64; the last layer predicts v (see model/diffusion.py) for
each patch. The
sampler is DDIM, 20 steps, run by the host around the accelerator.

Written so that the export is a graph onnx_io understands, as in
train_char_lm.py: SiLU as x * sigmoid(x), separate Q, K and V, heads sliced
out and concatenated, scores scaled after the product.

Writes, in examples/:
    mnist_dit.onnx       the model, batch 1
    mnist_dit_calib.npz  x: 256 inputs at random time steps, uint8 (2 x the
                         integer the accelerator gets)
    mnist_dit_test.npz   x: 32 such inputs, c: their digits
    mnist_dit_ref.npz    PyTorch's outputs for mnist_dit_test.npz
and build/mnist_dit_float.png: 100 digits drawn by the float model (each
column one digit), which a small CNN trained here on MNIST then reads: the
share it reads as the digit asked for is printed, a rough measure of
quality.

    --steps 0   export the untrained model (to check the import quickly)
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
import diffusion as df  # noqa: E402
from datasets import load_mnist  # noqa: E402

D, HEADS, DEPTH, MLP = 64, 2, 3, 128
BATCH = 128


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.proj = (nn.Linear(D, D) for _ in range(4))
        self.dh = D // HEADS
        self.scale = self.dh ** -0.5

    def forward(self, x):                                  # (N, T, D)
        q, k, v = self.q(x), self.k(x), self.v(x)
        heads = []
        for h in range(HEADS):
            sl = slice(h * self.dh, (h + 1) * self.dh)
            a = torch.softmax(q[..., sl] @ k[..., sl].transpose(1, 2) * self.scale, -1)
            heads.append(a @ v[..., sl])
        return self.proj(torch.cat(heads, -1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = Attention()
        self.up, self.down = nn.Linear(D, MLP), nn.Linear(MLP, D)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        h = self.up(self.ln2(x))
        return x + self.down(h * torch.sigmoid(h))


class DiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(df.CH, D)
        self.pos = nn.Parameter(torch.randn(1, df.TOK, D) * 0.02)
        self.blocks = nn.Sequential(*(Block() for _ in range(DEPTH)))
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, df.PIX)

    def forward(self, x):                                  # (N, 64, CH) in [0, 1]
        return self.head(self.ln(self.blocks(self.embed(x) + self.pos)))


def judge(x, y, xte, yte, dev):
    """Train a small CNN on MNIST (x, y as from images()) for one epoch and
    return it and its test accuracy, to read drawn digits with."""
    torch.manual_seed(1)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                        nn.Flatten(), nn.Linear(64 * 8 * 8, 10)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for i in range(0, len(x), 128):
        xb = torch.tensor(x[i:i + 128, None], dtype=torch.float32, device=dev)
        loss = nn.functional.cross_entropy(net(xb), torch.tensor(y[i:i + 128], device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
    net = net.cpu().eval()
    return net, (read(net, xte) == yte).mean() * 100


def read(net, x):
    with torch.no_grad():
        return net(torch.tensor(x[:, None], dtype=torch.float32)).argmax(1).numpy()


def images(raw):
    """MNIST uint8 (N, 1, 28, 28) -> (N, 32, 32) in [-1, 1]."""
    x = np.pad(raw[:, 0], ((0, 0), (2, 2), (2, 2))).astype(np.float64)
    return x / 127.5 - 1


def noisy(x0, rng):
    """A training batch: time steps, noisy images, v to predict (as patches)."""
    n = len(x0)
    t = rng.integers(0, df.T, n)
    eps = rng.standard_normal(x0.shape)
    ab = df.alpha_bar()[t][:, None, None]
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
    return t, xt, df.patches(df.target(x0, eps, t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    d = load_mnist()
    xtr, ytr = images(d["train_x"]), d["train_y"]
    model = DiT().to(dev)
    print(f"{sum(p.numel() for p in model.parameters())} parameters, on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / max(1, args.steps))))
    t0, avg = time.time(), None
    for step in range(args.steps):
        i = rng.integers(0, len(xtr), BATCH)
        t, xt, v = noisy(xtr[i], rng)
        inp = torch.tensor(df.model_input(xt, t, ytr[i]) / 127.0, dtype=torch.float32, device=dev)
        loss = ((model(inp) - torch.tensor(v, dtype=torch.float32, device=dev)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        avg = loss.item() if avg is None else 0.99 * avg + 0.01 * loss.item()
        if step % 1000 == 0 or step == args.steps - 1:
            print(f"step {step:5d}  loss {avg:.4f}  ({time.time() - t0:.0f} s)", flush=True)

    model = model.cpu().eval()

    def v_fn(inp):
        with torch.no_grad():
            return model(torch.tensor(inp / 127.0, dtype=torch.float32)).numpy()

    asked = np.repeat(np.arange(10), 10)
    x, _ = df.sample(v_fn, asked, seed=1)
    net, acc = judge(xtr, ytr, images(d["test_x"]), d["test_y"], dev)
    print(f"drawn digits read as the one asked for: {(read(net, x) == asked).mean() * 100:.0f}% "
          f"of 100 (the reader: {acc:.2f}% on the MNIST test set)")
    (ROOT / "build").mkdir(exist_ok=True)
    df.write_png(ROOT / "build" / "mnist_dit_float.png",
                 df.grid(df.to_pixels(x).reshape(10, 10, 32, 32).transpose(1, 0, 2, 3)
                         .reshape(100, 32, 32), 10), 3)

    out = ROOT / "examples"
    torch.onnx.export(model, torch.zeros(1, df.TOK, df.CH), str(out / "mnist_dit.onnx"),
                      input_names=["x"], output_names=["v"], opset_version=17, dynamo=False)

    def inputs(n, seed):
        g = np.random.default_rng(seed)
        i = g.integers(0, len(xtr), n)
        t, xt, _ = noisy(xtr[i], g)
        return df.model_input(xt, t, ytr[i]), ytr[i]

    xc, _ = inputs(256, 2)
    np.savez_compressed(out / "mnist_dit_calib.npz", x=(2 * xc).astype(np.uint8))
    xt, ct = inputs(32, 3)
    np.savez_compressed(out / "mnist_dit_test.npz", x=(2 * xt).astype(np.uint8), c=ct)
    np.savez_compressed(out / "mnist_dit_ref.npz", v=v_fn(xt))
    print(f"wrote {out / 'mnist_dit.onnx'}, the .npz files and build/mnist_dit_float.png")


if __name__ == "__main__":
    main()
