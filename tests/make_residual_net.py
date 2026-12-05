"""Build a small residual network with random weights and random inputs, as
an RTL regression for the shortcut path and the third activation buffer.

    python tests/make_residual_net.py          # writes build/restest/
    make sim MEM=build/restest N=200
    python tests/make_residual_net.py --signed # writes build/signtest/
    python tests/make_residual_net.py --attn   # writes build/attntest/
    python tests/make_residual_net.py --smax   # writes build/smtest/
    python tests/make_residual_net.py --ln     # writes build/lntest/
    python tests/make_residual_net.py --vit    # writes build/vittest/
    python tests/make_residual_net.py --lm     # writes build/lmtest/, build/lmptest/
    python tests/make_residual_net.py --norm   # writes build/normtest/
    python tests/make_residual_net.py --w4     # writes build/w4test/

--lanes 16 or 32 (with any of them) compiles for that many MAC lanes, into
build/<name>-p16/ or -p32/.

--signed builds layers without ReLU instead (tests/test_compiler.py,
signed_graph): signed activations, a signed shortcut and max pooling over
signed values. --attn builds two-head attention without softmax
(tests/test_compiler.py, attention_net): products of two activations, a
transpose, and heads written into one tensor. --smax builds softmax corner
cases (softmax_net), --ln layernorm corner cases (layernorm_net), --vit a
two-block vision transformer with a position embedding, 33 layers (vit_net).
--lm builds a decoder attention block with a KV cache (decoder_net): build/lmtest
decodes sequences of 16 tokens one token per inference, tok_pos 0..15 and
again, build/lmptest prefills sequences of 24 tokens 6 at a time, at tok_pos
0, 6, 12 and 18 (chunks that cross a word of the V^T cache).
The caches persist from one inference to the next. --norm builds RMSNorm
and activation tables (SiLU, GELU, sigmoid, tanh; norm_act_net). --w4 builds
4-bit weights mixed with 8-bit (w4_net).

It is not trained: the point is that the RTL matches the golden model on a
network where a tensor must be kept while two layers run and then added in.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import test_compiler as tc  # noqa: E402


def lanes():
    """--lanes N: MAC lanes to compile for (default 8)."""
    args = sys.argv[1:]
    return int(args[args.index("--lanes") + 1]) if "--lanes" in args else 8


def out_dir(name):
    """build/<name>, with a suffix -p<N> when compiled for other than 8
    lanes, so that both builds can coexist."""
    return ROOT / "build" / (name + ("" if lanes() == 8 else f"-p{lanes()}"))


def attn():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    out = out_dir("attntest")
    shape, specs, fparams, links, linear = tc.attention_net()
    geo = nnc.geometry(shape, specs, links, linear)
    rng = np.random.default_rng(7)
    q = nnc.quantize(geo, fparams, rng.integers(0, 128, (300,) + shape))
    info = nnc.export(out, geo, q, rng.integers(0, 128, (200,) + shape))
    print(f"wrote {out}: {info['mac_cycles']} MAC cycles per inference")


def smax():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    out = out_dir("smtest")
    shape, specs, fparams, linear = tc.softmax_net()
    geo = nnc.geometry(shape, specs, linear=linear)
    q = nnc.quantize(geo, fparams, tc.softmax_images(300, 9))
    info = nnc.export(out, geo, q, tc.softmax_images(200))
    print(f"wrote {out}: {info['mac_cycles']} cycles per inference (estimate)")


def ln():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    out = out_dir("lntest")
    shape, specs, fparams, linear = tc.layernorm_net()
    geo = nnc.geometry(shape, specs, linear=linear)
    q = nnc.quantize(geo, fparams, tc.layernorm_images(300, 9))
    info = nnc.export(out, geo, q, tc.layernorm_images(200))
    print(f"wrote {out}: {info['mac_cycles']} cycles per inference (estimate)")


def vit():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    out = out_dir("vittest")
    m = nnc.P // 8                  # channels scale with the word
    t = max(1, nnc.P // 16)         # and tokens beyond 16 lanes (softmax rows, transposes)
    shape, specs, fparams, links, linear, pos = tc.vit_net(shape=(4, 4 * t, 8 * m), d=16 * m,
                                                           mlp=32 * m)
    geo = nnc.geometry(shape, specs, links, linear, pos)
    rng = np.random.default_rng(12)
    q = nnc.quantize(geo, fparams, rng.integers(0, 128, (300,) + shape))
    info = nnc.export(out, geo, q, rng.integers(0, 128, (200,) + shape))
    print(f"wrote {out}: {info['mac_cycles']} cycles per inference (estimate)")


def lm():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    rng = np.random.default_rng(21)
    m = nnc.P // 8                  # channels, and the V^T cache's tokens per word
    t = max(1, nnc.P // 16)         # the V^T cache's tokens: a multiple of P
    for name, t_in, tmax, n_seq, classes in (("lmtest", 1, 16 * t, 13, 10),
                                             ("lmptest", 6, 24 * m, 8, 2)):
        out = out_dir(name)
        geo_p, geo, q, _ = tc.decoder_build(tmax, t_in, classes)
        seqs = rng.integers(0, 128, (n_seq, tmax, 8 * m))
        x = seqs.reshape(-1, 1, t_in, 8 * m)
        tokpos = np.tile(np.arange(0, tmax, t_in), n_seq)
        info = nnc.export(out, geo, q, x, tokpos=tokpos)
        # the same logits as a prefill of each whole sequence
        pre, _ = nnc.golden(geo_p, q, seqs[:, None])
        assert (info["logits"].reshape(-1) == pre.reshape(-1)).all()
        print(f"wrote {out}: {len(x)} inferences, {info['mac_cycles']} cycles per "
              "inference (estimate)")


def norm():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    out = out_dir("normtest")
    geo, q, _ = tc.norm_act_build()
    info = nnc.export(out, geo, q, tc.norm_act_images(200))
    print(f"wrote {out}: {info['mac_cycles']} cycles per inference (estimate)")


def w4():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    out = out_dir("w4test")
    geo, q = tc.w4_build()
    info = nnc.export(out, geo, q, tc.w4_images(200))
    print(f"wrote {out}: {info['mac_cycles']} cycles per inference (estimate)")


def main():
    sys.path.insert(0, str(ROOT / "model"))
    import nnc
    nnc.P = lanes()
    if "--w4" in sys.argv[1:]:
        return w4()
    if "--norm" in sys.argv[1:]:
        return norm()
    if "--lm" in sys.argv[1:]:
        return lm()
    if "--attn" in sys.argv[1:]:
        return attn()
    if "--vit" in sys.argv[1:]:
        return vit()
    if "--ln" in sys.argv[1:]:
        return ln()
    if "--smax" in sys.argv[1:]:
        return smax()
    signed = "--signed" in sys.argv[1:]
    out = out_dir(("signtest" if signed else "restest"))
    out.mkdir(parents=True, exist_ok=True)
    nodes, weights = tc.signed_graph() if signed else tc.residual_graph()
    shutil.copy(tc.save(nodes, weights, (8, 6, 6)), out / "model.onnx")
    rng = np.random.default_rng(7)
    np.savez(out / "calib.npz", x=rng.integers(0, 256, (300, 8, 6, 6), dtype=np.uint8))
    np.savez(out / "test.npz", x=rng.integers(0, 256, (200, 8, 6, 6), dtype=np.uint8))
    subprocess.run([sys.executable, str(ROOT / "tools" / "compile.py"), str(out / "model.onnx"),
                    "--out", str(out), "--calib", str(out / "calib.npz"),
                    "--test", str(out / "test.npz"), "--lanes", str(lanes())], check=True)


if __name__ == "__main__":
    main()
