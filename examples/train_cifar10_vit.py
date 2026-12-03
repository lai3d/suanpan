"""Train a tiny vision transformer on CIFAR-10 with PyTorch and export it.

    uv run --python 3.13 --with torch --with onnx examples/train_cifar10_vit.py
    python tools/compile.py examples/cifar10_vit.onnx --out build/vit --data cifar10
    make sim-full MEM=build/vit N_FULL=200

4x4 patches (64 tokens of 48 channels) with a learned position embedding,
four pre-norm blocks of two-head attention and a ReLU MLP, a final LayerNorm,
then every token reduced to 8 channels and one classifier over all of them
(the accelerator has no average pooling). Written so that the export is a
graph onnx_io understands: separate Q, K and V projections, heads sliced out
of them and concatenated, scores scaled after the product.

Inputs are scaled to [0, 1] as (pixel >> 1) / 127. There is no mean / std
normalisation.

    --epochs 0   export the untrained model (to check the import quickly)

Also writes examples/cifar10_vit_ref.npz: PyTorch's logits for the images in
examples/cifar10_test.npz, which tests/test_compiler.py compares with the
imported float model, and the trained weights to build/cifar10_vit.pt.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "examples"))
from datasets import load_cifar10  # noqa: E402
from train_cifar10 import augment  # noqa: E402

D, HEADS, DEPTH, MLP, PATCH, REDUCE = 48, 2, 4, 96, 4, 8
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
        self.fc1, self.fc2 = nn.Linear(D, MLP), nn.Linear(MLP, D)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(torch.relu(self.fc1(self.ln2(x))))


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        n = (32 // PATCH) ** 2
        self.embed = nn.Conv2d(3, D, PATCH, PATCH)
        self.pos = nn.Parameter(torch.randn(1, n, D) * 0.02)
        self.blocks = nn.Sequential(*(Block() for _ in range(DEPTH)))
        self.ln = nn.LayerNorm(D)
        self.reduce = nn.Linear(D, REDUCE)
        self.head = nn.Linear(n * REDUCE, 10)

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        x = self.ln(self.blocks(x))
        return self.head(self.reduce(x).flatten(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "examples" / "cifar10_vit.onnx")
    ap.add_argument("--load", type=Path, help="export these weights instead of training")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = ViT().to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters())}")
    if args.load:
        model.load_state_dict(torch.load(args.load))
    elif args.epochs:
        d = load_cifar10()
        def images(a):
            return torch.tensor((a >> 1).astype(np.float32) / 127.0)
        xtr, ytr = images(d["train_x"]), torch.tensor(d["train_y"])
        xte, yte = images(d["test_x"]).to(dev), torch.tensor(d["test_y"]).to(dev)
        steps = args.epochs * (len(xtr) // BATCH + 1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps,
                                                    pct_start=0.1)
        start = time.time()
        for epoch in range(args.epochs):
            model.train()
            perm = torch.randperm(len(xtr))
            for i in range(0, len(xtr), BATCH):
                idx = perm[i:i + BATCH]
                xb, yb = augment(xtr[idx]).to(dev), ytr[idx].to(dev)
                opt.zero_grad()
                nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.1).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
                model.eval()
                with torch.no_grad():
                    acc = sum((model(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum().item()
                              for i in range(0, len(xte), 1000)) / len(xte) * 100
                print(f"epoch {epoch + 1:3d}  test accuracy {acc:.2f}%  "
                      f"({time.time() - start:.0f} s, {dev})", flush=True)

    model = model.to("cpu").eval()
    if args.epochs and not args.load:
        (ROOT / "build").mkdir(exist_ok=True)
        torch.save(model.state_dict(), ROOT / "build" / "cifar10_vit.pt")
    t = np.load(ROOT / "examples" / "cifar10_test.npz")
    with torch.no_grad():
        ref = model(torch.tensor((t["x"] >> 1).astype(np.float32) / 127.0)).numpy()
    np.savez_compressed(args.out.with_name(args.out.stem + "_ref.npz"), logits=ref)
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), str(args.out), input_names=["input"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
