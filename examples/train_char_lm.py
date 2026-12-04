"""Train a small character-level language model on Tiny Shakespeare with
PyTorch and export it for the accelerator.

    uv run --python 3.13 --with torch --with onnx examples/train_char_lm.py
    make charlm          # tools/compile.py with --generate, see the Makefile
    make sim-full MEM=build/charlm N_FULL=640

A decoder-only transformer: three pre-norm blocks of causal two-head
attention and a SiLU MLP, RMSNorm, D = 64, a context of 64 characters,
112,641 parameters (13,896 weight words, within the 16,384 of the weight
memory). 6,000 steps take under a minute and a half on a laptop.

The input of each token is a one-hot of its character (65) followed by a
one-hot of its position (64), so the token and position embeddings are one
matrix product, which the accelerator does as a 1x1 convolution; the host
only has to set two bytes per token. Written so that the export is a graph
onnx_io understands: RMSNorm as x / sqrt(mean(x * x) + eps) * g, SiLU as
x * sigmoid(x), the causal mask as an added constant (-inf above the
diagonal), separate Q, K and V, heads sliced out and concatenated.

Writes, in examples/:
    char_lm.onnx         the model, batch 1, 64 tokens (a whole context)
    char_lm_calib.npz    x: 128 windows of the training text, one-hot, uint8
    char_lm_test.npz     x: 8 windows of the validation text, y: the next
                         character of every position, vocab: the characters
    char_lm_ref.npz      PyTorch's logits for char_lm_test.npz, which
                         tests/test_compiler.py compares with the import

    --steps 0   export the untrained model (to check the import quickly)
    --w4        train with 4-bit weights (quantization-aware: every linear
                layer but the head computes with its weights rounded to
                -8..7 times a scale per output channel, the gradient passing
                straight through) and write char_lm_w4.onnx and
                char_lm_w4_ref.npz instead (the calibration and test windows
                are the same); compile with tools/compile.py --w4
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
from datasets import load_tinyshakespeare  # noqa: E402

T, D, HEADS, DEPTH, MLP = 64, 64, 2, 3, 128
BATCH = 64


def fake_w4(w):
    """w rounded to the 4-bit grid tools/compile.py --w4 uses: -8..7 times
    max|w| / 7 per output channel."""
    s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 7
    return torch.clamp(torch.round(w / s), -8, 7) * s


class W4Linear(nn.Linear):
    """nn.Linear computing with 4-bit weights; the gradient reaches the float
    weights unchanged (straight-through)."""
    def forward(self, x):
        w = self.weight + (fake_w4(self.weight) - self.weight).detach()
        return nn.functional.linear(x, w, self.bias)


LINEAR = nn.Linear      # what the hidden layers are made of (W4Linear with --w4)


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.Parameter(torch.ones(D))

    def forward(self, x):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5) * self.g


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.proj = (LINEAR(D, D) for _ in range(4))
        self.dh = D // HEADS
        self.scale = self.dh ** -0.5
        self.register_buffer("mask", torch.full((T, T), float("-inf")).triu(1))

    def forward(self, x):                                  # (N, T, D)
        q, k, v = self.q(x), self.k(x), self.v(x)
        heads = []
        for h in range(HEADS):
            sl = slice(h * self.dh, (h + 1) * self.dh)
            s = q[..., sl] @ k[..., sl].transpose(1, 2) * self.scale + self.mask
            heads.append(torch.softmax(s, -1) @ v[..., sl])
        return self.proj(torch.cat(heads, -1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.attn, self.n2 = RMSNorm(), Attention(), RMSNorm()
        self.up, self.down = LINEAR(D, MLP), LINEAR(MLP, D)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        h = self.up(self.n2(x))
        return x + self.down(h * torch.sigmoid(h))


class CharLM(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = LINEAR(vocab + T, D)
        self.blocks = nn.Sequential(*(Block() for _ in range(DEPTH)))
        self.norm = RMSNorm()
        self.head = nn.Linear(D, vocab)

    def forward(self, x):                                  # (N, T, vocab + T) one-hot
        return self.head(self.norm(self.blocks(self.emb(x))))


def one_hot(ids, vocab):
    """(N, T) character ids -> (N, T, vocab + T): character, then position."""
    n, t = ids.shape
    x = np.zeros((n, t, vocab + T), np.float32)
    x[np.arange(n)[:, None], np.arange(t), ids] = 1
    x[:, np.arange(t), vocab + np.arange(t)] = 1
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--w4", action="store_true", help="4-bit weights, see the docstring")
    args = ap.parse_args()
    global LINEAR
    if args.w4:
        LINEAR = W4Linear
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    text = load_tinyshakespeare()
    vocab = "".join(sorted(set(text)))
    ids = np.array([vocab.index(ch) for ch in text], np.int64)
    split = int(len(ids) * 0.9)
    train, val = ids[:split], ids[split:]
    V = len(vocab)

    def windows(data, n, gen):
        start = gen.integers(0, len(data) - T - 1, n)
        idx = start[:, None] + np.arange(T + 1)
        return data[idx[:, :-1]], data[idx[:, 1:]]

    model = CharLM(V)
    print(f"{sum(p.numel() for p in model.parameters())} parameters, vocabulary {V}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / max(1, args.steps))))
    loss_fn = nn.CrossEntropyLoss()
    xv, yv = windows(val, 512, np.random.default_rng(1))
    xv, yv = torch.tensor(one_hot(xv, V)), torch.tensor(yv)
    t0 = time.time()
    for step in range(args.steps):
        model.train()
        xb, yb = windows(train, BATCH, rng)
        loss = loss_fn(model(torch.tensor(one_hot(xb, V))).reshape(-1, V),
                       torch.tensor(yb).reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                lv = model(xv)
                vl = loss_fn(lv.reshape(-1, V), yv.reshape(-1)).item()
                acc = (lv.argmax(-1) == yv).float().mean().item() * 100
            print(f"step {step:5d}  train {loss.item():.3f}  val {vl:.3f}  "
                  f"next-char accuracy {acc:.1f}%  ({time.time() - t0:.0f} s)", flush=True)

    model.eval()
    if args.w4:
        # export the rounded weights as plain linear layers
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, W4Linear):
                    m.weight.copy_(fake_w4(m.weight))
                    m.__class__ = nn.Linear
    out = ROOT / "examples"
    name = "char_lm_w4" if args.w4 else "char_lm"
    torch.onnx.export(model, torch.zeros(1, T, V + T), str(out / f"{name}.onnx"),
                      input_names=["x"], output_names=["logits"], opset_version=17,
                      dynamo=False)
    xc, _ = windows(train, 128, np.random.default_rng(2))
    xt, yt = windows(val, 8, np.random.default_rng(3))
    if not args.w4:
        np.savez_compressed(out / "char_lm_calib.npz",
                            x=(one_hot(xc, V) * 255).astype(np.uint8))
        np.savez_compressed(out / "char_lm_test.npz", x=(one_hot(xt, V) * 255).astype(np.uint8),
                            y=yt, vocab=np.array(list(vocab)))
    with torch.no_grad():
        ref = model(torch.tensor(one_hot(xt, V))).numpy()
    np.savez_compressed(out / f"{name}_ref.npz", logits=ref)
    print(f"wrote {out / name}.onnx and the .npz files")


if __name__ == "__main__":
    main()
