"""Compile an ONNX model for the suanpan accelerator.

    python tools/compile.py model.onnx --out build/mynet --data mnist
    python tools/compile.py model.onnx --out build/mynet --calib calib.npz --test test.npz

The model must take images scaled to [0, 1]. Calibration data sets the
quantization scales; test data becomes the vectors the RTL testbench checks.
Both are .npz files with `x` (N, C, H, W) or (N, H, W), either float in
[0, 1] or uint8, and optionally labels `y`. For a model that takes tokens
(N, T, C), `x` is (N, T, C).

A causal model (a decoder) is calibrated on whole sequences and compiled to
run one token per inference, with its K and V as caches: every test
sequence becomes T inputs at tok_pos 0..T-1, `y` (N, T) gives the next token
at every position, and the per-token logits must equal those of the whole
sequence at once (checked). With `--generate PROMPT` (the test .npz must
hold the model's `vocab`, inputs one-hot of the token then of its
position), the golden model also continues the prompt greedily to the end
of the context, feeding each predicted token back in, and those inputs
are appended to the test vectors: the RTL, checked logit by logit, writes
the same text. `--data mnist` or `--data cifar10`
uses that dataset's training set for calibration and its test set for the
vectors.

Output: the memory images and golden vectors in --out, ready for
    make sim MEM=<out>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

import datasets     # noqa: E402
import diffusion    # noqa: E402
import nnc          # noqa: E402
import onnx_io      # noqa: E402


def to_int_nhwc(x, tokens=False):
    """Images as the hardware sees them: (N, H, W, C) integers 0..127.
    tokens: x is (N, T, C), a row of T pixels."""
    x = np.asarray(x)
    if tokens:
        if x.ndim != 3:
            raise nnc.CompileError(f"data has shape {x.shape}; expected (N, tokens, channels)")
        x = x.transpose(0, 2, 1)[:, :, None]          # as (N, C, 1, T)
    elif x.ndim == 3:
        x = x[:, None]
    if x.ndim != 4:
        raise nnc.CompileError(f"data has shape {x.shape}; expected (N, C, H, W)")
    if x.dtype == np.uint8:
        x = x >> 1
    else:
        if x.min() < -1e-6 or x.max() > 1 + 1e-6:
            raise nnc.CompileError("float data must be scaled to [0, 1]; "
                                   f"found [{x.min():.3g}, {x.max():.3g}]")
        x = np.round(x * 127)
    return np.ascontiguousarray(x.transpose(0, 2, 3, 1)).astype(np.int64)


def load_npz(path, tokens=False):
    d = np.load(path)
    return to_int_nhwc(d["x"], tokens), (d["y"].astype(np.int64) if "y" in d else None)


def load_data(args, tokens=False):
    if args.data:
        d = datasets.LOADERS[args.data]()
        return (to_int_nhwc(d["train_x"][:args.n_calib]), to_int_nhwc(d["test_x"][:args.n_test]),
                d["test_y"][:args.n_test])
    if not (args.calib and args.test):
        raise nnc.CompileError("give --data <dataset>, or both --calib and --test")
    calib, _ = load_npz(args.calib, tokens)
    test, labels = load_npz(args.test, tokens)
    return calib[:args.n_calib], test[:args.n_test], None if labels is None else labels[:args.n_test]


def describe(g):
    if g["kind"] == "pool":
        what = f"pool {g['kh']}x{g['kw']}/{g['s']}"
    elif g["kind"] == "fc":
        what = f"fc {g['oc']}"
    elif g["kind"] == "matmul":
        what = (f"matmul x tensor {g['b']}" + (f" into {g['into']}" if g["into"] else ""))
    elif g["kind"] == "layernorm":
        what = "rmsnorm" if g.get("rms") else "layernorm"
    elif g["kind"] == "softmax":
        what = "softmax, causal" if g.get("causal") else "softmax"
    elif g["kind"] == "transpose":
        what = g["kind"]
    else:
        what = f"conv {g['kh']}x{g['kw']}/{g['s']} pad {g['p']} x{g['oc']}"
        if g.get("act"):
            what += f" {g['act']}"
        if g.get("cache"):
            what += f", {g['cache'].upper()} cache"
    if g.get("w4"):
        what += ", w4"
    extra = (f"  + tensor {g['add']}" if g["add"] is not None
             else "  + per-pixel bias" if g.get("pos") else "")
    shape = "x".join(str(d) for d in g["out_shape"])
    return f"  {what:<28} -> {shape}{extra}"


def generate(geo, qparams, vocab, prompt, t, c):
    """Greedy continuation of `prompt` by the golden model, to t tokens.
    Returns the inputs (n, 1, 1, c) and the token ids (n + 1: the last
    one predicted but not fed back)."""
    unknown = sorted(set(prompt) - set(vocab))
    if unknown or not prompt or len(prompt) > t:
        raise nnc.CompileError(f"the prompt must be 1..{t} characters of the vocabulary"
                               + (f"; not in it: {unknown}" if unknown else ""))
    if len(vocab) + t != c:
        raise nnc.CompileError(f"inputs have {c} channels, not {len(vocab)} characters + "
                               f"{t} positions")
    ids = [vocab.index(ch) for ch in prompt]
    state, xs = {}, []
    for p in range(t):
        x = np.zeros((1, 1, 1, c), np.int64)
        x[..., ids[p]] = x[..., len(vocab) + p] = 127
        _, pred = nnc.golden(geo, qparams, x, tokpos=[p], state=state)
        xs.append(x)
        if p + 1 >= len(ids):
            ids.append(int(pred[0]))
    return np.concatenate(xs), np.array(ids)


def w4_layers(args, specs):
    """--w4: every hidden conv / fc layer (the last keeps 8-bit weights)."""
    if not args.w4:
        return ()
    return [li for li, s in enumerate(specs[:-1]) if s[0] in ("conv", "fc")]


def compile_decoder(args, imp):
    """A causal model: calibrate on whole sequences, run one token at a time."""
    h, t, c = imp["input_shape"]
    calib, test, labels = load_data(args, tokens=True)
    if calib.shape[1:] != (h, t, c) or test.shape[1:] != (h, t, c):
        raise nnc.CompileError(f"model input is {t} tokens of {c} channels but the data is "
                               f"{calib.shape[1:]} / {test.shape[1:]}")
    keys = ("specs", "links", "linear", "pos")
    spec = {k: imp[k] for k in keys}
    extra = dict(causal=imp["causal"], cache=imp["cache"], act=imp["act"],
                 w4=w4_layers(args, imp["specs"]))
    geo_p = nnc.geometry(imp["input_shape"], *spec.values(), **extra)
    v = geo_p[-1]["oc"]
    float_logits = nnc.float_forward(geo_p, imp["fparams"], test / 127.0).reshape(len(test), t, v)
    qparams = nnc.quantize(geo_p, imp["fparams"], calib)
    whole, _ = nnc.golden(geo_p, qparams, test)
    geo = nnc.geometry((1, 1, c), *spec.values(), **extra)
    tokens = test.transpose(0, 2, 1, 3).reshape(-1, 1, 1, c)
    tokpos = np.tile(np.arange(t), len(test))
    labels = None if labels is None else labels.reshape(-1)
    texts = []
    for prompt in args.generate or ():
        vocab = list(np.load(args.test)["vocab"])
        gen, ids = generate(geo, qparams, vocab, prompt, t, c)
        texts.append((prompt, "".join(vocab[i] for i in ids)))
        tokens = np.concatenate([tokens, gen])
        tokpos = np.concatenate([tokpos, np.arange(len(gen))])
        if labels is not None:
            labels = np.concatenate([labels, ids[1:len(gen) + 1]])
    info = nnc.export(args.out, geo, qparams, tokens, labels, tokpos=tokpos)
    if not (info["logits"][:whole.size // v].reshape(-1) == whole.reshape(-1)).all():
        raise nnc.CompileError("decoding token by token does not give the logits of the "
                               "whole sequence")
    vocab = np.load(args.test).get("vocab")
    if vocab is not None:                      # for tools/host.py generate
        (args.out / "vocab.json").write_text(json.dumps(
            dict(vocab="".join(vocab), context=t, channels=c)))

    qname = "W4A8" if args.w4 else "INT8"
    print(f"model          : {args.model}")
    print(f"input          : {t} tokens of {c} channels; decoder, one token per inference")
    for g in geo:
        print(describe(g))
    n = float_logits.size // v                  # the test sequences' positions
    fp = float_logits.argmax(-1).reshape(-1)
    agree = (fp == info["pred"][:n]).mean() * 100
    if labels is not None:
        y = labels[:n]
        print(f"float next-token accuracy: {(fp == y).mean() * 100:.2f}%")
        print(f"{qname}  next-token accuracy: {(info['pred'][:n] == y).mean() * 100:.2f}%")
    print(f"{qname} vs float  : same token at {agree:.2f}% of {n} positions")
    for prompt, text in texts:
        print(f"generated      : {text!r}  (prompt {prompt!r}, greedy)")
    print(f"weight words   : {info['weight_words']}  ({info['weight_words'] * 8} bytes)")
    print(f"parameter words: {info['param_words']}")
    print(f"largest buffer : {info['act_words']} words")
    print(f"cycles         : {info['mac_cycles']} per token (estimate)")
    gen = f" + {len(texts)} generated" if texts else ""
    print(f"wrote {len(tokens)} test tokens ({len(test)} sequences{gen}) -> {args.out}")


def diffusion_vectors(args, geo, qparams, geo0, fparams, test, rewritten):
    """A diffusion model (model/diffusion.py): draw the digits 0..N-1 (mod
    10) with the golden model as the denoiser and append the input of every
    step to the test vectors, so the RTL is shown to take the same path.
    Writes diffusion.json (for tools/host.py diffuse) and drawn.png (INT8 on
    the top row, the float model below)."""
    if rewritten or test.shape[1:] != (1, diffusion.TOK, diffusion.CH):
        raise nnc.CompileError("--diffusion needs a model of the form of "
                               "examples/train_mnist_dit.py, its input not rewritten")
    s = qparams[-1]["out_scale"]
    digits = np.arange(args.diffusion) % 10

    def golden_v(inp):
        return nnc.golden(geo, qparams, inp[:, None])[0] * s

    def float_v(inp):
        return nnc.float_forward(geo0, fparams, inp[:, None] / 127.0)

    x, steps = diffusion.sample(golden_v, digits, seed=args.seed)
    xf, _ = diffusion.sample(float_v, digits, seed=args.seed)
    vec = np.concatenate([st[:, None] for st in steps])          # step by step
    args.out.mkdir(parents=True, exist_ok=True)
    diffusion.write_png(args.out / "drawn.png", diffusion.grid(
        diffusion.to_pixels(np.concatenate([x, xf])), len(digits)), 3)
    (args.out / "diffusion.json").write_text(json.dumps(dict(
        out_scale=s, digits=digits.tolist(), seed=args.seed, steps=diffusion.STEPS,
        first=len(test))))
    art = "\n".join("  ".join(r) for r in zip(*(diffusion.ascii_art(im).split("\n")
                                                for im in x[:5])))
    return (np.concatenate([test, vec]), None,
            dict(n=len(digits), diff=float(np.abs(x - xf).mean()), art=art))


def compile_onnx(args):
    imp = onnx_io.from_onnx(args.model, full=True)
    if imp["cache"]:
        return compile_decoder(args, imp)
    input_shape, specs, fparams, links, linear, pos = (
        imp[k] for k in ("input_shape", "specs", "fparams", "links", "linear", "pos"))
    act = imp["act"]
    raw_shape = input_shape
    calib, test, labels = load_data(args, tokens=imp["tokens"])
    if calib.shape[1:] != raw_shape or test.shape[1:] != raw_shape:
        raise nnc.CompileError(f"model input is {raw_shape} (H, W, C) but the data is "
                               f"{calib.shape[1:]} / {test.shape[1:]}")
    notes = []

    # float reference on the model exactly as imported
    geo0 = nnc.geometry(input_shape, specs, links, linear, pos, act=act)
    private = nnc.input_is_private(geo0)      # may the input layout be changed?
    float_pred = nnc.float_forward(geo0, fparams, test / 127.0).argmax(1)

    # rewrites: same function, cheaper layout
    n_ch = [s[3] for s in specs if s[0] == "conv"]
    specs, fparams = nnc.pad_conv_channels(input_shape, specs, fparams, links)
    if [s[3] for s in specs if s[0] == "conv"] != n_ch:
        notes.append("convolution channels rounded up to a multiple of 8 with zero filters")
    flatten = False
    if private:
        input_shape, flatten = nnc.rewrite_fc_input(input_shape, specs)
    if flatten:
        calib, test = (a.reshape(len(a), 1, 1, -1) for a in (calib, test))
        notes.append("input flattened for the leading fully-connected layer")
    s2d = None
    if private:
        input_shape, specs, fparams, s2d = nnc.rewrite_s2d(input_shape, specs, fparams)
    if s2d:
        calib, test = nnc.s2d_input(calib, s2d), nnc.s2d_input(test, s2d)
        notes.append("first convolution rewritten onto a space-to-depth input")

    geo = nnc.geometry(input_shape, specs, links, linear, pos, act=act,
                       w4=w4_layers(args, specs))
    if not args.no_overlap and nnc.apply_overlap(geo):
        notes.append(f"first convolution reads overlap-packed input, "
                     f"{geo[0]['ovl']} pixels per word")
    qparams = nnc.quantize(geo, fparams, calib)
    drawn = None
    if args.diffusion:
        test, labels, drawn = diffusion_vectors(args, geo, qparams, geo0, fparams, test,
                                                input_shape != raw_shape or notes)
    info = nnc.export(args.out, geo, qparams, test, labels)

    print(f"model          : {args.model}")
    print(f"input          : {raw_shape[0]}x{raw_shape[1]}x{raw_shape[2]} (H x W x C)")
    for g in geo:
        print(describe(g))
    for note in notes:
        print(f"rewrite        : {note}")
    agree = (float_pred == info["pred"][:len(float_pred)]).mean() * 100
    if labels is not None:
        print(f"float accuracy : {(float_pred == labels).mean() * 100:.2f}%")
        print(f"INT8  accuracy : {(info['pred'] == labels).mean() * 100:.2f}%")
    if drawn is None:                          # (a diffusion model has no classes)
        print(f"INT8 vs float  : same class on {agree:.2f}% of {len(float_pred)} test images")
    print(f"weight words   : {info['weight_words']}  ({info['weight_words'] * 8} bytes)")
    print(f"parameter words: {info['param_words']}")
    print(f"largest map    : {info['act_words']} words")
    print(f"MAC cycles     : {info['mac_cycles']} per inference")
    if drawn is not None:
        print(f"diffusion      : {drawn['n']} digits drawn in {diffusion.STEPS} DDIM steps each, "
              f"INT8 vs float {drawn['diff']:.3f} mean absolute pixel difference "
              f"(of 2); {args.out / 'drawn.png'}")
        print(drawn["art"])
    print(f"wrote {len(test)} test vectors -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", type=Path, help="ONNX model")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--data", choices=sorted(datasets.LOADERS), help="built-in dataset")
    ap.add_argument("--calib", type=Path, help=".npz with calibration images")
    ap.add_argument("--test", type=Path, help=".npz with test images")
    ap.add_argument("--no-overlap", action="store_true",
                    help="keep one word per input pixel in the first convolution")
    ap.add_argument("--generate", action="append", metavar="PROMPT",
                    help="decoder: also continue PROMPT greedily (repeatable)")
    ap.add_argument("--diffusion", type=int, metavar="N",
                    help="diffusion model: also draw the digits 0..N-1 with the golden "
                         "model and append every denoising step's input")
    ap.add_argument("--seed", type=int, default=0, help="--diffusion: the noise to start from")
    ap.add_argument("--lanes", type=int, choices=(8, 16, 32), default=8,
                    help="MAC lanes, bytes per memory word (the hardware's P)")
    ap.add_argument("--w4", action="store_true",
                    help="4-bit weights in every hidden conv / fc layer (for a model "
                         "trained with them)")
    ap.add_argument("--n-calib", type=int, default=10000)
    ap.add_argument("--n-test", type=int, default=10000)
    args = ap.parse_args()
    nnc.P = args.lanes
    try:
        compile_onnx(args)
    except nnc.CompileError as e:
        sys.exit(f"compile error: {e}")


if __name__ == "__main__":
    main()
