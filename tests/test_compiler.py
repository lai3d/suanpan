"""Tests for the compiler that need no RTL simulation.

    python tests/test_compiler.py

Run `make model ARCH=<arch>` for cnn, mlp and stress first: the round-trip
test compares against their exported files.
"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

import nnc          # noqa: E402
import onnx_io      # noqa: E402

rng = np.random.default_rng(1)
TMP = Path(tempfile.mkdtemp())


def rand(*shape):
    return rng.normal(0, 0.5, shape).astype(np.float32)


def save(nodes, inits, in_shape, name="m.onnx", opset=13):
    graph = helper.make_graph(
        nodes, "t",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", *in_shape])],
        [helper.make_tensor_value_info(nodes[-1].output[0], TensorProto.FLOAT, None)],
        [numpy_helper.from_array(a, n) for n, a in inits.items()])
    path = TMP / name
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)]), str(path))
    return path


def conv_ref(x, w, b, stride=1, pad=0):
    """Direct NCHW convolution, written independently of nnc.im2col."""
    n, _, h, wd = x.shape
    oc, _, kh, kw = w.shape
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    oh, ow = (h + 2 * pad - kh) // stride + 1, (wd + 2 * pad - kw) // stride + 1
    y = np.zeros((n, oc, oh, ow), np.float64)
    for i in range(oh):
        for j in range(ow):
            patch = x[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
            y[:, :, i, j] = np.tensordot(patch, w, ([1, 2, 3], [1, 2, 3])) + b
    return y


def run_imported(path, x_nchw):
    shape, specs, fparams, links, linear, _ = onnx_io.from_onnx(path)
    geo = nnc.geometry(shape, specs, links, linear)
    return nnc.float_forward(geo, fparams, x_nchw.transpose(0, 2, 3, 1))


def expect_error(fragment, fn):
    try:
        fn()
    except nnc.CompileError as e:
        assert fragment in str(e), f"wrong message: {e}"
        return
    raise AssertionError(f"expected a CompileError mentioning {fragment!r}")


# --------------------------------------------------------------------- tests
def test_import_matches_reference():
    """Conv (padded, strided) + BatchNorm + ReLU + MaxPool + Flatten + Gemm,
    checked against an independent numpy implementation."""
    w1, b1 = rand(8, 3, 3, 3), rand(8)
    gamma, beta, mean = rand(8) + 1.5, rand(8), rand(8)
    var = np.abs(rand(8)) + 0.5
    w2, b2 = rand(5, 8 * 3 * 3), rand(5)
    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c"], kernel_shape=[3, 3],
                         strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c", "g", "be", "mu", "va"], ["bn"], epsilon=1e-3),
        helper.make_node("Relu", ["bn"], ["r"]),
        helper.make_node("MaxPool", ["r"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "w2", "b2"], ["y"], transB=1),
    ]
    path = save(nodes, dict(w1=w1, b1=b1, g=gamma, be=beta, mu=mean, va=var, w2=w2, b2=b2),
                (3, 12, 12))
    x = rng.random((4, 3, 12, 12)).astype(np.float32)
    y = conv_ref(x, w1, b1, 2, 1)
    y = (y - mean[None, :, None, None]) / np.sqrt(var + 1e-3)[None, :, None, None]
    y = np.maximum(y * gamma[None, :, None, None] + beta[None, :, None, None], 0)
    y = y.reshape(4, 8, 3, 2, 3, 2).max((3, 5))
    ref = y.reshape(4, -1) @ w2.T + b2
    assert np.allclose(run_imported(path, x), ref, atol=1e-4)


def test_gemm_orientations():
    """transB=1 (PyTorch), transB=0, and MatMul + Add give the same layer."""
    w, b = rand(4, 6), rand(4)
    x = rng.random((3, 6, 1, 1)).astype(np.float32)
    ref = x.reshape(3, 6) @ w.T + b
    flat = helper.make_node("Flatten", ["input"], ["f"], axis=1)
    variants = [
        ([flat, helper.make_node("Gemm", ["f", "w", "b"], ["y"], transB=1)], dict(w=w, b=b)),
        ([flat, helper.make_node("Gemm", ["f", "w", "b"], ["y"])], dict(w=w.T.copy(), b=b)),
        ([flat, helper.make_node("MatMul", ["f", "w"], ["m"]),
          helper.make_node("Add", ["m", "b"], ["y"])], dict(w=w.T.copy(), b=b)),
    ]
    for nodes, inits in variants:
        assert np.allclose(run_imported(save(nodes, inits, (6, 1, 1)), x), ref, atol=1e-5)


def test_rewrites_preserve_function():
    """Channel padding and the space-to-depth rewrite must not change outputs."""
    shape = (12, 12, 1)
    specs = [("conv", 4, 2, 6), ("pool", 2, 1), ("conv", 3, 1, 8, 1), ("fc", 7), ("fc", 3)]
    geo = nnc.geometry(shape, specs)
    fparams = [None if g["kind"] == "pool" else (rand(g["oc"], g["kh"] * g["kw"] * g["c"]), rand(g["oc"]))
               for g in geo]
    x = rng.random((5, 12, 12, 1)).astype(np.float32)
    ref = nnc.float_forward(geo, fparams, x)

    specs2, fparams2 = nnc.pad_conv_channels(shape, specs, fparams)
    assert specs2[0][3] == 8 and specs2[2][3] == 8
    assert np.allclose(nnc.float_forward(nnc.geometry(shape, specs2), fparams2, x), ref, atol=1e-4)

    shape3, specs3, fparams3, s2d = nnc.rewrite_s2d(shape, specs2, fparams2)
    assert s2d == 2 and shape3 == (6, 6, 4) and specs3[0][1] == (2, 2)
    out = nnc.float_forward(nnc.geometry(shape3, specs3), fparams3, nnc.s2d_input(x))
    assert np.allclose(out, ref, atol=1e-4)

    # and the inverse weight mapping really is the inverse
    w = rand(8, 16)
    assert np.array_equal(nnc.s2d_weights(nnc.s2d_weights_inv(w, 4, 4, 1), 4, 4, 1), w)


def hardware_walk(geo, weights, cfg, stored):
    """Layer 0 as the accelerator executes it, from the exported images only:
    walk each window with the descriptor's pointer steps and sum word-by-word
    dot products. Independent of nnc.im2col and of the RTL."""
    f, pos = {}, 0
    for name, width in nnc.CFG_FIELDS:
        f[name] = (cfg[0] >> pos) & ((1 << width) - 1)
        pos += width
    def lanes(word):                      # the P signed bytes of a word
        b = np.array([(int(word) >> (8 * k)) & 0xFF for k in range(nnc.P)], np.int64)
        return np.where(b > 127, b - 256, b)
    wl = np.array([lanes(w) for w in weights])
    mem = np.array([lanes(w) for w in stored])
    out = np.zeros((f["out_h"], f["out_w"], f["out_ch"]), np.int64)
    row_base = f["org"]
    for oy in range(f["out_h"]):
        pix_base = row_base
        for ox in range(f["out_w"]):
            w_ptr = f["w_base"]
            for oc in range(f["out_ch"]):
                a_ptr, acc = pix_base, 0
                for kr in range(f["kh"]):
                    for kx in range(f["kw"]):
                        for kcw in range(f["rd_words"]):
                            acc += int(wl[w_ptr] @ mem[a_ptr])
                            w_ptr += 1
                            last_w = kcw == f["rd_words"] - 1
                            if last_w and kx == f["kw"] - 1:
                                a_ptr += f["row_step"]
                            elif last_w:
                                a_ptr += f["pix_step"]
                            else:
                                a_ptr += 1
                out[oy, ox, oc] = acc
            pix_base += f["step_x"]
        row_base += f["step_y"]
    return out


def test_overlap_packing_is_exact():
    """Overlap packing changes only where bytes live. Executing the exported
    layer table the way the hardware does must give the reference sums."""
    for shape, spec in [((9, 9, 3), ("conv", 3, 1, 8, 1)),     # CIFAR-like, 2 pixels / word
                        ((10, 10, 1), ("conv", 5, 1, 8, 2)),    # LeNet-like, 8 pixels / word
                        ((9, 9, 1), ("conv", 3, 2, 8, 1)),      # stride 2 with padding
                        ((8, 8, 4), ("conv", 2, 1, 8)),         # after space-to-depth
                        ((8, 8, 2), ("conv", 5, 1, 8, 2))]:     # 4 pixels / word, 2 words / row
        specs = [spec, ("fc", 3)]
        geo = nnc.geometry(shape, specs)
        assert nnc.apply_overlap(geo), (shape, spec)
        g = geo[0]
        fan = g["kh"] * g["kw"] * g["c"]
        fparams = [(rand(8, fan), rand(8)), (rand(3, g["oh"] * g["ow"] * 8), rand(3))]
        a = rng.integers(0, 128, (40, *shape))
        q = nnc.quantize(geo, fparams, a)
        weights, _, cfg = nnc.compile_program(geo, q)
        stored = nnc.pack_words(nnc.pad_c(nnc.overlap_pack(a[:1], g)).reshape(1, -1))
        ref = nnc.im2col(a[:1].astype(np.int64), g)[0] @ q[0]["w"].T        # no bias
        got = hardware_walk(geo, weights, cfg, stored)
        assert np.array_equal(got, ref), (shape, spec)
        # and it really is shorter than one word per pixel
        f_kw = cfg[0] & 0xF
        assert f_kw < g["kw"]

    # not applied when it cannot help: 8 channels fill a word, 1x1 has no row
    for shape, spec in [((8, 8, 8), ("conv", 3, 1, 8)), ((8, 8, 1), ("conv", 1, 1, 8))]:
        assert not nnc.apply_overlap(nnc.geometry(shape, [spec, ("fc", 3)]))


def residual_graph(swap=False, shortcut_relu=True):
    """conv1 -> relu -> conv2 -> relu -> conv3 -> BN -> (+ relu1) -> relu -> fc"""
    r = {k: rand(8, 8, 3, 3) for k in ("w1", "w2", "w3")}
    r.update({k: rand(8) for k in ("b1", "b2", "b3", "be", "mu")})
    r["g"], r["va"] = rand(8) + 1.5, np.abs(rand(8)) + 0.5
    r["fw"], r["fb"] = rand(4, 8 * 6 * 6), rand(4)
    conv = lambda i, src, dst: helper.make_node(
        "Conv", [src, f"w{i}", f"b{i}"], [dst], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    short = "r1" if shortcut_relu else "c1"
    nodes = [conv(1, "input", "c1"), helper.make_node("Relu", ["c1"], ["r1"]),
             conv(2, "r1", "c2"), helper.make_node("Relu", ["c2"], ["r2"]),
             conv(3, "r2", "c3"),
             helper.make_node("BatchNormalization", ["c3", "g", "be", "mu", "va"], ["bn"]),
             helper.make_node("Add", [short, "bn"] if swap else ["bn", short], ["s"]),
             helper.make_node("Relu", ["s"], ["r3"]),
             helper.make_node("Flatten", ["r3"], ["f"], axis=1),
             helper.make_node("Gemm", ["f", "fw", "fb"], ["y"], transB=1)]
    return nodes, r


def test_residual_import_matches_reference():
    """A residual block, with the Add operands in either order, against an
    independent numpy implementation."""
    for swap in (False, True):
        nodes, r = residual_graph(swap)
        path = save(nodes, r, (8, 6, 6))
        shape, specs, fparams, links, linear, _ = onnx_io.from_onnx(path)
        assert links == [(0, None), (1, None), (2, 1), (3, None)], links
        assert linear == []
        x = rng.random((3, 8, 6, 6)).astype(np.float32)
        r1 = np.maximum(conv_ref(x, r["w1"], r["b1"], 1, 1), 0)
        r2 = np.maximum(conv_ref(r1, r["w2"], r["b2"], 1, 1), 0)
        c3 = conv_ref(r2, r["w3"], r["b3"], 1, 1)
        bn = (c3 - r["mu"][None, :, None, None]) / np.sqrt(r["va"] + 1e-5)[None, :, None, None]
        bn = bn * r["g"][None, :, None, None] + r["be"][None, :, None, None]
        ref = np.maximum(bn + r1, 0).reshape(3, -1) @ r["fw"].T + r["fb"]
        assert np.allclose(run_imported(path, x), ref, atol=1e-3)


def test_residual_quantized_and_buffers():
    nodes, r = residual_graph()
    shape, specs, fparams, links, _, _ = onnx_io.from_onnx(save(nodes, r, (8, 6, 6)))
    geo = nnc.geometry(shape, specs, links)
    # tensor 1 (the shortcut) must survive layers 1 and 2: three buffers in use
    assert nnc.allocate_buffers(geo) == [0, 1, 0, 2, None]
    a = rng.integers(0, 128, (300, 6, 6, 8))
    q = nnc.quantize(geo, fparams, a)
    assert q[2]["K"] > 0 and (q[2]["S"] >= nnc.SKIP_SHIFT).all()
    weights, params, cfg = nnc.compile_program(geo, q)
    fields = {}
    pos = 0
    for name, width in nnc.CFG_FIELDS:
        fields[name] = [(c >> pos) & ((1 << width) - 1) for c in cfg]
        pos += width
    assert fields["src_buf"] == [0, 1, 0, 2] and fields["skip_en"] == [0, 0, 1, 0]
    assert fields["dst_buf"][:3] == [1, 0, 2] and fields["skip_buf"][2] == 1
    assert fields["skip_mult"][2] == q[2]["K"]
    logits = nnc.float_forward(geo, fparams, a / 127.0)
    top = np.sort(logits, 1)
    clear = (top[:, -1] - top[:, -2]) > 0.25 * logits.std()
    _, pred = nnc.golden(geo, q, a)
    assert (pred == logits.argmax(1))[clear].mean() > 0.97

    # a plain chain still alternates between two buffers
    chain = nnc.geometry((6, 6, 8), [("conv", 3, 1, 8, 1)] * 4 + [("fc", 3)])
    assert nnc.allocate_buffers(chain) == [0, 1, 0, 1, 0, None]


def test_residual_errors():
    # the shortcut is conv1's output before its ReLU, while conv2 reads it
    # after: one stored tensor cannot be both
    nodes, r = residual_graph(shortcut_relu=False)
    expect_error("also used before its ReLU",
                 lambda: onnx_io.from_onnx(save(nodes, r, (8, 6, 6))))
    # two nested shortcuts: four feature maps alive at once now fit, with no
    # layer touching one buffer twice
    specs = [("conv", 3, 1, 8, 1)] * 5 + [("fc", 3)]
    links = [(0, None), (1, None), (2, None), (3, 2), (4, 1), (5, None)]
    geo = nnc.geometry((6, 6, 8), specs, links)
    buf = nnc.allocate_buffers(geo)
    for li, g in enumerate(geo[:-1]):
        used = [buf[t] for t in (g["src"], g["add"]) if t is not None] + [buf[li + 1]]
        assert len(set(used)) == len(used)
    # a matmul of a tensor by itself would read one buffer twice per cycle
    geo = nnc.geometry((2, 4, 8), [("conv", 1, 1, 8), ("matmul", dict(b=1)), ("fc", 3)],
                       linear=[0])
    expect_error("two roles", lambda: nnc.allocate_buffers(geo))
    # shortcut of the wrong shape
    expect_error("shape", lambda: nnc.geometry(
        (6, 6, 8), [("conv", 3, 1, 8, 1), ("conv", 3, 2, 8, 1), ("fc", 3)],
        [(0, None), (1, 1), (2, None)]))
    # the input layout may not be changed if a shortcut also reads the input
    geo = nnc.geometry((6, 6, 8), [("conv", 3, 1, 8, 1), ("conv", 3, 1, 8, 1), ("fc", 3)],
                       [(0, None), (1, 0), (2, None)])
    assert not nnc.input_is_private(geo)


def signed_graph():
    """Layers without ReLU: conv1 (linear) -> relu(conv2) -> conv3 + conv1
    (linear, a signed shortcut) -> MaxPool of signed values -> fc. The
    shortcut is the later operand of Add, so the importer must pick conv3 to
    absorb it by position, not by which side is bare."""
    r = {k: rand(8, 8, 3, 3) for k in ("w1", "w2", "w3")}
    r.update({k: rand(8) for k in ("b1", "b2", "b3")})
    r["fw"], r["fb"] = rand(4, 8 * 3 * 3), rand(4)
    conv = lambda i, src, dst: helper.make_node(
        "Conv", [src, f"w{i}", f"b{i}"], [dst], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    nodes = [conv(1, "input", "c1"),
             conv(2, "c1", "c2"), helper.make_node("Relu", ["c2"], ["r2"]),
             conv(3, "r2", "c3"),
             helper.make_node("Add", ["c1", "c3"], ["s"]),
             helper.make_node("MaxPool", ["s"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
             helper.make_node("Flatten", ["p"], ["f"], axis=1),
             helper.make_node("Gemm", ["f", "fw", "fb"], ["y"], transB=1)]
    return nodes, r


def test_linear_layers():
    """Imported against numpy, then quantized: the integer model must use
    negative activations and still track the float model."""
    nodes, r = signed_graph()
    path = save(nodes, r, (8, 6, 6))
    shape, specs, fparams, links, linear, _ = onnx_io.from_onnx(path)
    assert links == [(0, None), (1, None), (2, 1), (3, None), (4, None)], links
    assert linear == [0, 2], linear
    x = rng.random((3, 8, 6, 6)).astype(np.float32)
    c1 = conv_ref(x, r["w1"], r["b1"], 1, 1)
    r2 = np.maximum(conv_ref(c1, r["w2"], r["b2"], 1, 1), 0)
    s = conv_ref(r2, r["w3"], r["b3"], 1, 1) + c1
    p = s[:, :, :6, :6].reshape(3, 8, 3, 2, 3, 2).max((3, 5))
    ref = p.reshape(3, -1) @ r["fw"].T + r["fb"]
    assert np.allclose(run_imported(path, x), ref, atol=1e-3)

    geo = nnc.geometry(shape, specs, links, linear)
    assert [g["relu"] for g in geo] == [False, True, False, False, False]
    a = rng.integers(0, 128, (400, 6, 6, 8))
    q = nnc.quantize(geo, fparams, a)
    t = [a]
    for li, (g, qq) in enumerate(zip(geo, q)):
        skip = None if g["add"] is None else t[g["add"]]
        t.append(nnc.int_layer(t[g["src"]], g, qq, li == len(geo) - 1, skip))
    for i in (1, 3, 4):                     # the signed tensors use their range
        assert t[i].min() < -60 and t[i].max() > 60 and t[i].min() >= -128, (i, t[i].min())
    weights, params, cfg = nnc.compile_program(geo, q)
    assert [nnc.cfg_field(c, "lin") for c in cfg] == [1, 0, 1, 0, 0]
    logits = nnc.float_forward(geo, fparams, a / 127.0)
    top = np.sort(logits, 1)
    clear = (top[:, -1] - top[:, -2]) > 0.25 * logits.std()
    _, pred = nnc.golden(geo, q, a)
    assert (pred == logits.argmax(1))[clear].mean() > 0.97

    # the ONNX writer (chains only) emits no ReLU for them, and reading it
    # back agrees
    out = TMP / "lin.onnx"
    chain = [("conv", 3, 1, 8, 1), ("pool", 2, 2), ("conv", 1, 1, 8), ("fc", 3)]
    fp = [(rand(8, 72), rand(8)), None, (rand(8, 8), rand(8)), (rand(3, 72), rand(3))]
    for lin in ([0], [2], [0, 2]):
        onnx_io.to_onnx(out, (6, 6, 8), chain, fp, linear=lin)
        assert onnx_io.from_onnx(out)[4] == lin


def attention_net(seed=3):
    """Tokens of a 4x4 image, D = 16, two heads of 8: embedding, Q, K, V
    (linear 1x1 convolutions), V transposed, then per head
    A = softmax(Q.K^T / sqrt(8)) and A.V written into its half of one tensor O,
    an output
    projection with the residual, a layer that adds head 1's scores S1 (so a
    shortcut is read from a nonzero address), and a classifier."""
    r = np.random.default_rng(seed)
    m = nnc.P // 8                    # channels scale with the word (one head a word)
    t = max(1, nnc.P // 16)           # and tokens beyond 16 lanes (softmax rows)
    h8, d, ntok = 8 * m, 16 * m, 16 * t
    specs = [("conv", 1, 1, d)] * 4 + [("transpose",)]
    a = 1 / np.sqrt(h8)
    specs += [("matmul", dict(b=3, n=h8, alpha=a)),                  # S0 = Q0.K0^T
              ("softmax",),                                          # A0
              ("matmul", dict(b=5, b_npix=h8, ctot=d)),              # O[:, :8]  = A0.V0
              ("matmul", dict(b=3, n=h8, a_off=h8, b_off=h8, alpha=a)),  # S1 = Q1.K1^T
              ("softmax",),                                          # A1
              ("matmul", dict(b=5, b_pix0=h8, b_npix=h8, c0=h8, into=8)),  # O[:, 8:] = A1.V1
              ("conv", 1, 1, d), ("conv", 1, 1, ntok), ("fc", 10)]  # + S1: ntok tokens
    links = [(0, None), (1, None), (1, None), (1, None), (4, None),
             (2, None), (6, None), (7, None), (2, None), (9, None), (10, None),
             (11, 1), (12, 9), (13, None)]
    fparams = []
    for spec in specs:
        if spec[0] == "conv":
            oc = spec[3]
            fparams.append((r.normal(0, 0.4, (oc, d if fparams else h8)), r.normal(0, 0.1, oc)))
        elif spec[0] == "fc":
            fparams.append((r.normal(0, 0.1, (10, ntok * ntok)), r.normal(0, 0.1, 10)))
        else:
            fparams.append(None)
    return (4, 4 * t, h8), specs, fparams, links, [0, 1, 2, 3]


def attention_ref(x, fparams):
    """The same network written directly in numpy."""
    n = len(x)
    lin = lambda t, li: t @ fparams[li][0].T + fparams[li][1]
    X = lin(x.reshape(n, 16, 8), 0)
    Q, K, V = lin(X, 1), lin(X, 2), lin(X, 3)
    def softmax(z):
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    S = [Q[..., h:h + 8] @ K[..., h:h + 8].transpose(0, 2, 1) / np.sqrt(8) for h in (0, 8)]
    O = np.concatenate([softmax(S[i]) @ V[..., h:h + 8] for i, h in enumerate((0, 8))], 2)
    Y = np.maximum(lin(O, 11) + X, 0)
    Y = np.maximum(lin(Y, 12) + S[1], 0)
    return lin(Y.reshape(n, -1), 13)


def vit_net(seed=11, shape=(4, 4, 8), d=16, heads=2, depth=2, mlp=32, classes=10):
    """A small vision transformer on random weights, one token per pixel:
    an embedding with a position embedding (a per-pixel bias), `depth`
    pre-norm blocks (LayerNorm, Q, K, V, per head softmax(Q.K^T / sqrt(dh)).V
    written into one tensor, a projection with the residual, LayerNorm, a ReLU
    MLP with the residual), a final LayerNorm and a classifier over every
    token. Returns (shape, specs, fparams, links, linear, pos)."""
    r = np.random.default_rng(seed)
    h, w, c = shape
    ntok, dh = h * w, d // heads
    specs, fparams, links, linear = [], [], [], []

    def layer(spec, fp, src, add=None, lin=False):
        specs.append(spec)
        fparams.append(fp)
        links.append((src, add))
        if lin:
            linear.append(len(specs) - 1)
        return len(specs)                      # the tensor it writes

    def conv(src, cin, cout, add=None, lin=True, scale=0.4):
        return layer(("conv", 1, 1, cout), (r.normal(0, scale / np.sqrt(cin / 8), (cout, cin)),
                                            r.normal(0, 0.1, cout)), src, add, lin)

    def ln(src, cc):
        return layer(("layernorm",), (r.normal(1, 0.2, cc), r.normal(0, 0.2, cc)), src)

    x = conv(0, c, d)
    fparams[0] = fparams[0] + (r.normal(0, 0.5, (h, w, d)),)
    for _ in range(depth):
        n1 = ln(x, d)
        q, k, v = conv(n1, d, d), conv(n1, d, d), conv(n1, d, d)
        vt = layer(("transpose",), None, v)
        o = None
        for hd in range(heads):
            s = layer(("matmul", dict(b=k, n=dh, a_off=hd * dh, b_off=hd * dh,
                                      alpha=1 / np.sqrt(dh))), None, q)
            a = layer(("softmax",), None, s)
            m = dict(b=vt, b_pix0=hd * dh, b_npix=dh, c0=hd * dh, ctot=d)
            if o is not None:
                m["into"] = o
            t = layer(("matmul", m), None, a)
            o = t if o is None else o
        x = conv(t, d, d, add=x)               # the last head's tensor is the whole of O
        n2 = ln(x, d)
        hid = conv(n2, d, mlp, lin=False)
        x = conv(hid, mlp, d, add=x)
    nf = ln(x, d)
    layer(("fc", classes), (r.normal(0, 0.1, (classes, ntok * d)), r.normal(0, 0.1, classes)), nf)
    return shape, specs, fparams, links, linear, [0]


def vit_ref(x, fparams, heads=2, depth=2):
    """vit_net written directly in numpy, in float."""
    n, h, w, c = x.shape
    it = iter(fparams)
    def lin(t):
        wt, b = next(it)[:2]
        return t @ wt.T + b
    def lnorm(t):
        g, b = next(it)
        return (t - t.mean(-1, keepdims=True)) / np.sqrt(t.var(-1, keepdims=True) + 1e-5) * g + b
    def softmax(z):
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    X = lin(x.reshape(n, h * w, c)) + fparams[0][2].reshape(h * w, -1)
    d = X.shape[-1]
    dh = d // heads
    for _ in range(depth):
        N = lnorm(X)
        Q, K, V = lin(N), lin(N), lin(N)
        next(it)                                         # transpose
        O = []
        for hd in range(heads):
            sl = slice(hd * dh, (hd + 1) * dh)
            S = Q[..., sl] @ K[..., sl].transpose(0, 2, 1) / np.sqrt(dh)
            next(it); next(it); next(it)                 # matmul, softmax, matmul
            O.append(softmax(S) @ V[..., sl])
        X = lin(np.concatenate(O, 2)) + X
        N = lnorm(X)
        X = lin(np.maximum(lin(N), 0)) + X
    return lin(lnorm(X).reshape(n, -1))


class OnnxWriter:
    """Builds an ONNX graph node by node, for the importer tests."""
    def __init__(self):
        self.nodes, self.inits, self.k = [], {}, 0

    def const(self, a, dtype=np.float32):
        self.k += 1
        name = f"k{self.k}"
        self.inits[name] = np.asarray(a, dtype)
        return name

    def op(self, op, *ins, **attrs):
        self.k += 1
        out = f"v{self.k}"
        self.nodes.append(helper.make_node(op, list(ins), [out], **attrs))
        return out

    def linear(self, x, w, b):                   # nn.Linear as PyTorch exports it
        return self.op("Add", self.const(b), self.op("MatMul", x, self.const(w.T)))

    def tokens(self, x, d):          # (N, C, H, W) -> (N, H*W, C), as x.flatten(2).transpose(1, 2)
        r = self.op("Reshape", x, self.const([0, d, -1], np.int64))
        return self.op("Transpose", r, perm=[0, 2, 1])

    def channels(self, x, a, b):
        return self.op("Slice", x, *(self.const([v], np.int64) for v in (a, b, -1, 1)))

    def save(self, shape, name="t.onnx"):
        h, w, c = shape
        return save(self.nodes, self.inits, (c, h, w), name, opset=17)


def vit_onnx(fparams, shape=(4, 4, 8), heads=2, depth=2):
    """vit_net as PyTorch exports such a model (see
    examples/train_cifar10_vit.py): the importer's other input."""
    o = OnnxWriter()
    it = iter(fparams)
    h, w, c = shape
    wt, b, pe = next(it)
    d = len(b)
    dh = d // heads
    x = o.op("Conv", "input", o.const(wt.reshape(d, c, 1, 1)), o.const(b), kernel_shape=[1, 1])
    x = o.op("Add", o.tokens(x, d), o.const(pe.reshape(1, h * w, d)))

    def ln(x):
        g, b = next(it)
        return o.op("LayerNormalization", x, o.const(g), o.const(b), axis=-1, epsilon=1e-5)

    def lin(x):
        return o.linear(x, *next(it)[:2])
    for _ in range(depth):
        n1 = ln(x)
        q, k, v = lin(n1), lin(n1), lin(n1)
        next(it)                                           # transpose
        outs = []
        for hd in range(heads):
            next(it), next(it), next(it)                   # matmul, softmax, matmul
            kt = o.op("Transpose", o.channels(k, hd * dh, (hd + 1) * dh), perm=[0, 2, 1])
            s = o.op("MatMul", o.channels(q, hd * dh, (hd + 1) * dh), kt)
            a = o.op("Softmax", o.op("Div", s, o.const(np.sqrt(dh))), axis=-1)
            outs.append(o.op("MatMul", a, o.channels(v, hd * dh, (hd + 1) * dh)))
        x = o.op("Add", x, lin(o.op("Concat", *outs, axis=-1)))
        x = o.op("Add", x, lin(o.op("Relu", lin(ln(x)))))
    f = o.op("Flatten", ln(x), axis=1)
    wc, bc = next(it)
    o.op("Gemm", f, o.const(wc), o.const(bc), transB=1)
    return o.save(shape, "vit.onnx")


def hardware_run(cfg, weights, params, image, n_layers, consts=None, tpos=0, bufs=None,
                 act=None):
    """The whole layer table executed the way the accelerator does, from the
    exported images only: four buffers, the window walk, the w operand from
    the weight memory or a buffer, the identity for `eye`, requantization,
    the shortcut, softmax, layernorm, and outputs written dst_pstride apart.
    Independent of nnc's tensor-level model (except for the exp table).
    `consts` is nnc.const_images: buffer contents preloaded before the run.
    `tpos` is tok_pos: a causal softmax leaves out channels c > row + tpos, a
    `kv` layer writes its pixel p at row tpos + p, a `kvt` layer byte (p, j)
    to byte tpos + p of pixel j. `bufs`, if given, are the buffers as the
    previous run left them (the KV caches persist); they are updated. `act`
    is the activation tables' bytes (nnc.act_table_bytes).
    Returns the logits."""
    A = 1 << nnc.LIMITS["A_AW"]
    def lanes(word):
        b = np.array([(int(word) >> (8 * k)) & 0xFF for k in range(nnc.P)], np.int64)
        return np.where(b > 127, b - 256, b)
    if bufs is None:
        bufs = [np.zeros((A, nnc.P), np.int64) for _ in range(nnc.N_BUF)]
        for k, parts in enumerate(consts or []):
            for base, words in parts:
                bufs[k][base:base + len(words)] = [lanes(w) for w in words]
    bufs[0][:len(image)] = [lanes(w) for w in image]
    wmem = np.array([lanes(w) for w in weights])
    # 4-bit weights: half word 2j + h is word j's low (h = 0) or high nibbles
    u = wmem & 0xFF
    wmem4 = (np.stack([u & 15, u >> 4], 1).reshape(-1, nnc.P) ^ 8) - 8
    for c in cfg[:n_layers]:
        f = {name: nnc.cfg_field(c, name) for name, _ in nnc.CFG_FIELDS}
        src, dst = bufs[f["src_buf"]], bufs[f["dst_buf"]]
        wop = bufs[f["wsrc_buf"]] if f["wsrc_en"] else wmem4 if f["w4"] else wmem
        if f["w4"]:
            f["w_base"] *= 2
        out_bytes, dp_pix, words_out = [], f["dst_base"], []
        org = f["org"] - (1 << 14) if f["org"] >= 1 << 13 else f["org"]
        if f["smax"]:
            for r in range(f["out_w"] * f["out_h"]):
                row = src[[(org + r * f["step_x"] + i) % A for i in range(f["rd_words"])]]
                x = row.reshape(-1)
                live = [not f["causal"] or c <= r + tpos for c in range(len(x))]
                m = max(int(v) for v, ok in zip(x, live) if ok)
                d = [m - int(v) for v in x]
                t = [(v * f["skip_mult"]) >> f["sm_shift"] for v in d]
                e = [0 if v >> 5 >= 16 or not ok else int(nnc.EXP2[v & 31]) >> (v >> 5)
                     for v, ok in zip(t, live)]
                rr = (127 << 31) // sum(e)
                y = np.array([(v * rr + (1 << 30)) >> 31 for v in e]).reshape(-1, nnc.P)
                for i, word in enumerate(y):
                    dst[(f["dst_base"] + r * f["dst_pstride"] + i) % A] = word
            continue
        if f["ln"]:
            for r in range(f["out_w"] * f["out_h"]):
                row = src[[(org + r * f["step_x"] + i) % A for i in range(f["rd_words"])]]
                x = [int(v) for v in row.reshape(-1)]
                c = len(x)
                s1, s2 = 0 if f["rms"] else sum(x), sum(v * v for v in x)
                d = c * s2 - s1 * s1
                rr, sh = 0, 22
                if d:
                    qq = math.isqrt(d << 16)
                    n = 24 - qq.bit_length()
                    rr, sh = ((1 << 38) - 1) // (qq << n), 22 - n
                y = []
                for ch, v in enumerate(x):
                    z = ((c * v - s1) * rr + (1 << (sh - 1))) >> sh
                    pw = int(params[f["b_base"] + ch])
                    bias = (pw & 0xFFFFFFFF) - ((pw & 0x80000000) << 1)
                    m = (pw >> 32) & 0xFFFF                  # G + 2^15
                    t = (z + (1 << 13)) * m - ((z + (1 << 13)) << 15) + bias
                    y.append(min(127, max(-128 if f["lin"] else 0,
                                          t >> ((pw >> 48) & 0x3F))))
                for i, word in enumerate(np.array(y).reshape(-1, nnc.P)):
                    dst[(f["dst_base"] + r * f["dst_pstride"] + i) % A] = word
            continue
        for oy in range(f["out_h"]):
            for ox in range(f["out_w"]):
                pix_base = org + oy * f["step_y"] + ox * f["step_x"]
                ix0, iy0 = ox * f["stride"] - f["pad"], oy * f["stride"] - f["pad"]
                for oc in range(f["out_ch"]):
                    a_ptr = pix_base + (oc if f["pool"] else 0)
                    w_ptr = f["w_base"] + oc * f["w_cstride"]
                    acc, best = 0, None
                    for kr in range(f["kh"]):
                        for kx in range(f["kw"]):
                            for kcw in range(f["rd_words"]):
                                ix, iy = ix0 + kx, iy0 + kr
                                if f["eye"]:
                                    x = np.zeros(nnc.P, np.int64)
                                    if kcw == ox // nnc.P:
                                        x[ox % nnc.P] = 1
                                elif 0 <= ix < f["in_w"] and 0 <= iy < f["in_h"]:
                                    x = src[a_ptr % A]
                                else:
                                    x = np.zeros(nnc.P, np.int64)
                                if f["pool"]:
                                    best = x if best is None else np.maximum(best, x)
                                else:
                                    acc += int(wop[w_ptr % len(wop)] @ x)
                                    w_ptr += 1
                                last_w = kcw == f["rd_words"] - 1
                                a_ptr += (f["row_step"] if kx == f["kw"] - 1 else f["pix_step"]) \
                                    if last_w else 1
                    if f["pool"]:
                        words_out.append(best)
                        continue
                    pw = int(params[f["b_base"] + oc])
                    bias = (pw & 0xFFFFFFFF) - ((pw & 0x80000000) << 1)
                    M, S = (pw >> 32) & 0xFFFF, (pw >> 48) & 0x3F
                    acc += bias
                    if f["last"]:
                        out_bytes.append(acc)
                        continue
                    v = acc * M
                    if f["skip_en"]:
                        h = len(out_bytes)
                        v += (int(bufs[f["skip_buf"]][(f["skip_base"] + h // nnc.P) % A][h % nnc.P])
                              * f["skip_mult"]) << (S - nnc.SKIP_SHIFT)
                    y = min(127, max(-128 if f["lin"] else 0, (v + (1 << (S - 1))) >> S))
                    if f["act"]:
                        y = int(act[f["act_sel"] * 256 + (y & 255)])
                        y -= 256 if y > 127 else 0
                    out_bytes.append(y)
        if f["last"]:
            return out_bytes
        if f["kvt"]:
            for i, y in enumerate(out_bytes):
                p, j = divmod(i, f["out_ch"])
                dst[(f["dst_base"] + j * f["dst_pstride"] + (tpos + p) // nnc.P) % A][(tpos + p) % nnc.P] = y
            continue
        if f["kv"]:
            f["dst_base"] += tpos * f["dst_pstride"]
        if not f["pool"]:
            ob = np.array(out_bytes + [0] * (-len(out_bytes) % nnc.P)).reshape(-1, nnc.P)
            words_out = list(ob)
        per_pix = f["out_ch"] if f["pool"] else -(-f["out_ch"] // nnc.P)
        for i, word in enumerate(words_out):
            dst[(f["dst_base"] + (i // per_pix) * f["dst_pstride"] + i % per_pix) % A] = word


def test_vit_net():
    """A per-pixel bias and a layer table of more than 32 layers."""
    shape, specs, fparams, links, linear, pos = vit_net()
    geo = nnc.geometry(shape, specs, links, linear, pos)
    assert len(geo) > 32 and geo[0]["pos"] and not any(g.get("pos") for g in geo[1:])
    x = rng.integers(0, 128, (100,) + shape)
    fl = nnc.float_forward(geo, fparams, x / 127.0)
    assert np.allclose(fl, vit_ref(x / 127.0, fparams))
    q = nnc.quantize(geo, fparams, rng.integers(0, 128, (300,) + shape))
    gl, pred = nnc.golden(geo, q, x)
    top = np.sort(fl, 1)
    clear = (top[:, -1] - top[:, -2]) > 0.25 * fl.std()
    assert (pred == fl.argmax(1))[clear].mean() > 0.85
    # the bias is a constant tensor, kept apart from everything else
    loc = nnc.allocate(geo)
    words = nnc.stored_words(geo)
    cb, ca = loc[len(geo) + 1]
    assert (cb, ca) != (0, 0) and loc[1][0] != cb and loc[0][0] != cb
    for t, p in enumerate(loc[:-1]):
        if p is not None and p[0] == cb and t != len(geo) + 1:
            assert p[1] + words[t] <= ca or ca + words[-1] <= p[1], t
    weights, params, cfg = nnc.compile_program(geo, q)
    consts = nnc.const_images(geo, q)
    for i in range(4):
        image = nnc.pack_words(x[i].reshape(-1, 8))
        assert hardware_run(cfg, weights, params, image, len(cfg), consts) == list(gl[i])
    # without its bias the network gives other logits
    assert hardware_run(cfg, weights, params, nnc.pack_words(x[0].reshape(-1, 8)),
                        len(cfg)) != list(gl[0])
    expect_error("per-pixel bias", lambda: nnc.geometry(shape, specs, links, linear, [1]))
    expect_error("per-pixel bias", lambda: nnc.geometry(
        shape, specs, links, linear, [len(specs) - 1]))
    big = [("conv", 1, 1, 8)] * 64 + [("fc", 3)]
    req = nnc.requirements(nnc.geometry((1, 1, 8), big), [0], [0] * 8)
    expect_error("layer table holds 64", lambda: nnc.check_limits(req))


def test_vit_import():
    """A transformer exported the way PyTorch does it imports as the same
    network: a position embedding, LayerNorm, heads sliced out of Q, K and V,
    scaled scores, softmax, heads joined, residuals."""
    shape, specs, fparams, links, linear, pos = vit_net()
    ishape, ispecs, ifp, ilinks, ilinear, ipos = onnx_io.from_onnx(vit_onnx(fparams))
    assert ishape == shape and ipos == [0] and len(ispecs) == len(specs)
    assert sorted(s[0] for s in ispecs) == sorted(s[0] for s in specs)
    x = rng.integers(0, 128, (20,) + shape) / 127.0
    geo = nnc.geometry(ishape, ispecs, ilinks, ilinear, ipos)
    assert np.allclose(nnc.float_forward(geo, ifp, x), vit_ref(x, fparams), atol=1e-5)

    # the CIFAR-10 example against PyTorch's own logits
    ex = ROOT / "examples" / "cifar10_vit.onnx"
    if ex.exists():
        t = np.load(ROOT / "examples" / "cifar10_test.npz")
        ref = np.load(ROOT / "examples" / "cifar10_vit_ref.npz")["logits"]
        s, sp, fp, lk, ln_, ps = onnx_io.from_onnx(ex)
        got = nnc.float_forward(nnc.geometry(s, sp, lk, ln_, ps), fp,
                                (t["x"] >> 1).transpose(0, 2, 3, 1) / 127.0)
        assert np.allclose(got, ref, atol=1e-3 * np.abs(ref).max()), np.abs(got - ref).max()


def test_vit_import_errors():
    def net(build, shape=(2, 2, 8)):
        o = OnnxWriter()
        x = o.op("Conv", "input", o.const(rand(16, 8, 1, 1)), o.const(rand(16)), kernel_shape=[1, 1])
        y = build(o, x, o.tokens(x, 16))
        o.op("Gemm", o.op("Flatten", y, axis=1), o.const(rand(3, 64)), o.const(rand(3)), transB=1)
        return lambda: onnx_io.from_onnx(o.save(shape))

    def ln(o, t):
        return o.op("LayerNormalization", t, o.const(np.ones(16)), o.const(np.zeros(16)), axis=-1)
    # the same network imports when nothing is wrong
    net(lambda o, x, t: ln(o, t))()
    expect_error("whole tensor of tokens",
                 net(lambda o, x, t: o.op("LayerNormalization", x, o.const(np.ones(16)),
                                          o.const(np.zeros(16)), axis=-1)))
    expect_error("step 1", net(lambda o, x, t: o.op(
        "Slice", t, *(o.const([v], np.int64) for v in (0, 16, -1, 2)))))
    expect_error("outputs of matmuls", net(lambda o, x, t: o.op(
        "Concat", o.channels(ln(o, t), 0, 8), o.channels(ln(o, t), 8, 16), axis=-1)))
    expect_error("constant scalar", net(lambda o, x, t: o.op(
        "Mul", o.op("MatMul", ln(o, t), o.op("Transpose", ln(o, t), perm=[0, 2, 1])),
        o.const(np.ones((1, 4, 4))))))
    expect_error("directly after a product", net(lambda o, x, t: o.op(
        "Mul", t, o.const(2.0))))
    expect_error("directly after a product", net(lambda o, x, t: o.op(   # not a gain
        "Mul", o.channels(ln(o, t), 0, 8), o.const(2.0))))
    net(lambda o, x, t: o.op("Add", o.op("Mul", ln(o, t), o.const(2.0)),   # a norm's gain
                             o.const(np.ones(16))))()
    expect_error("sums 16 channels against 4 tokens", net(lambda o, x, t: o.op(
        "MatMul", ln(o, t), ln(o, t))))
    expect_error("a ReLU is supported only", net(lambda o, x, t: o.op("Relu", ln(o, t))))


def test_attention():
    shape, specs, fparams, links, linear = attention_net()
    geo = nnc.geometry(shape, specs, links, linear)
    loc = nnc.allocate(geo)
    assert loc[9][1] > 0 and loc[5][1] > 0     # a shortcut and a w operand off address 0
    assert [g["out_shape"] for g in geo[4:11]] == [(1, 16, 16)] + [(4, 4, 16)] * 6
    x = rng.integers(0, 128, (200, 4, 4, 8))
    assert np.allclose(nnc.float_forward(geo, fparams, x / 127.0), attention_ref(x / 127.0, fparams))
    q = nnc.quantize(geo, fparams, rng.integers(0, 128, (300, 4, 4, 8)))
    logits = nnc.float_forward(geo, fparams, x / 127.0)
    top = np.sort(logits, 1)
    clear = (top[:, -1] - top[:, -2]) > 0.25 * logits.std()
    gl, pred = nnc.golden(geo, q, x)
    assert (pred == logits.argmax(1))[clear].mean() > 0.9
    # every buffer role of a layer is a different buffer
    loc = nnc.allocate(geo)
    for li, g in enumerate(geo[:-1]):
        used = [loc[t][0] for t in (g["src"], g["add"], g.get("b")) if t is not None]
        used += [loc[li + 1][0]]
        assert len(set(used)) == len(used), li
    # the layer table, run as the hardware runs it, gives the golden logits
    weights, params, cfg = nnc.compile_program(geo, q)
    for i in range(5):
        image = nnc.pack_words(x[i].reshape(-1, 8))
        assert hardware_run(cfg, weights, params, image, len(cfg)) == list(gl[i])
    # misuse is explained
    expect_error("only partly written", lambda: nnc.geometry(
        shape, specs[:8] + [("conv", 1, 1, 16), ("fc", 10)],
        links[:8] + [(8, None), (9, None)], linear))
    expect_error("multiple of 8", lambda: nnc.geometry(
        shape, specs[:5] + [("matmul", dict(b=3, n=4)), ("fc", 10)],
        links[:6] + [(6, None)], linear))
    # tensor 8 is written into twice; the first write overwrites it
    expect_error("read later", lambda: nnc.geometry(
        shape, specs[:11] + [specs[10], ("fc", 10)], links[:11] + [(10, None), (12, None)],
        linear))
    expect_error("multiple of 8", lambda: nnc.geometry(
        (4, 4, 4), [("softmax",), ("fc", 10)]))
    # a matmul cannot be the classifier
    expect_error("last layer", lambda: nnc.geometry(shape, specs[:6], links[:6], linear))


def decoder_net(t_in=1, tmax=16, classes=10, seed=5):
    """One attention block of a decoder over T = t_in tokens of 8 channels
    (rows of a 1 x T image), D = 16, two heads of 8, with a KV cache of tmax
    tokens: embedding, Q, K (into the K cache), V (into the V^T cache), per
    head causal softmax(Q.K^T / sqrt(8)).V written into one tensor O, an
    output projection with the residual, and per-token logits (a 1x1
    convolution). With t_in = tmax and tok_pos = 0 it is the prefill of the
    whole sequence; with t_in = 1 it decodes one token at tok_pos."""
    r = np.random.default_rng(seed)
    m = nnc.P // 8                    # channels scale with the word (one head a word)
    h8, d = 8 * m, 16 * m
    a = 1 / np.sqrt(h8)
    specs = [("conv", 1, 1, d)] * 4 + [
        ("matmul", dict(b=3, n=h8, alpha=a)),                       # S0 = Q0.K0^T
        ("softmax",),                                               # A0
        ("matmul", dict(b=4, b_npix=h8, ctot=d)),                   # O[:, :8] = A0.V0
        ("matmul", dict(b=3, n=h8, a_off=h8, b_off=h8, alpha=a)),   # S1 = Q1.K1^T
        ("softmax",),                                               # A1
        ("matmul", dict(b=4, b_pix0=h8, b_npix=h8, c0=h8, into=7)),  # O[:, 8:] = A1.V1
        ("conv", 1, 1, d), ("conv", 1, 1, classes)]
    links = [(0, None), (1, None), (1, None), (1, None), (2, None), (5, None), (6, None),
             (2, None), (8, None), (9, None), (10, 1), (11, None)]
    fparams = []
    for spec in specs:
        if spec[0] == "conv":
            oc = spec[3]
            fparams.append((r.normal(0, 0.4, (oc, d if fparams else h8)), r.normal(0, 0.1, oc)))
        else:
            fparams.append(None)
    cache = {2: ("k", tmax), 3: ("vt", tmax)}
    return (1, t_in, h8), specs, fparams, links, [0, 1, 2, 3], [5, 8], cache


def decoder_build(tmax=16, t_in=1, classes=10, seed=5):
    """The decoder quantized on prefills of whole sequences, and its
    geometry for t_in tokens at a time (the layers' parameters do not
    depend on the number of tokens)."""
    geo_p, fparams = decoder_geo(tmax, tmax, classes, seed)
    q = nnc.quantize(geo_p, fparams, rng.integers(0, 128, (300,) + geo_p[0]["input_shape"]))
    return geo_p, decoder_geo(t_in, tmax, classes, seed)[0], q, fparams


def decoder_geo(t_in, tmax, classes=10, seed=5):
    shape, specs, fparams, links, linear, causal, cache = decoder_net(t_in, tmax, classes, seed)
    return nnc.geometry(shape, specs, links, linear, causal=causal, cache=cache), fparams


def test_kv_cache():
    """Decoding token by token with the KV cache gives exactly the prefill's
    per-token logits, and the hardware walk matches the golden model for
    decode and for prefills of 4 tokens at tok_pos 0, 4, 8, 12."""
    tmax = 16
    geo_p, geo, q, fparams = decoder_build(tmax)
    seqs = rng.integers(0, 128, (3, 1, tmax, 8))
    pre, _ = nnc.golden(geo_p, q, seqs)
    pre = pre.reshape(3, tmax, -1)
    # the causal mask: the prefill's token t does not see later tokens
    later = seqs.copy()
    later[:, :, 9:] = rng.integers(0, 128, (3, 1, tmax - 9, 8))
    assert (nnc.golden(geo_p, q, later)[0].reshape(3, tmax, -1)[:, :9] == pre[:, :9]).all()
    # and the float model agrees with an explicit attention
    flt = nnc.float_forward(geo_p, fparams, seqs[:1] / 127).reshape(tmax, -1)
    assert np.allclose(flt, decoder_ref(seqs[0, 0] / 127, fparams), atol=1e-6)
    # decode: one token at a time, the caches carried over (a new sequence
    # starts at tok_pos 0 and does not clear them)
    toks = seqs.transpose(0, 2, 1, 3).reshape(-1, 1, 1, 8)
    tokpos = np.tile(np.arange(tmax), 3)
    dec, _ = nnc.golden(geo, q, toks, tokpos)
    assert (dec.reshape(3, tmax, -1) == pre).all()
    weights, params, cfg = nnc.compile_program(geo, q)
    A = 1 << nnc.LIMITS["A_AW"]
    bufs = [np.zeros((A, 8), np.int64) for _ in range(nnc.N_BUF)]   # the caches start as 0
    for i in range(20):
        image = nnc.pack_words(nnc.pad_c(toks[i]).reshape(-1, 8))
        out = hardware_run(cfg, weights, params, image, len(cfg), None, tokpos[i], bufs)
        assert out == list(dec[i]), i
    # prefill in chunks of 4 tokens
    geo4, q4 = decoder_geo(4, tmax)[0], q
    chunks = seqs[:1].reshape(1, 1, 4, 4, 8).transpose(2, 0, 1, 3, 4).reshape(4, 1, 4, 8)
    out4, _ = nnc.golden(geo4, q4, chunks, [0, 4, 8, 12])
    assert (out4.reshape(-1) == pre[0].reshape(-1)).all()
    weights, params, cfg = nnc.compile_program(geo4, q4)
    bufs = [np.zeros((A, 8), np.int64) for _ in range(nnc.N_BUF)]
    for i in range(4):
        image = nnc.pack_words(nnc.pad_c(chunks[i]).reshape(-1, 8))
        out = hardware_run(cfg, weights, params, image, len(cfg), None, 4 * i, bufs)
        assert out == list(out4[i]), i
    # descriptor fields
    kinds = [(nnc.cfg_field(c, "kv"), nnc.cfg_field(c, "kvt"), nnc.cfg_field(c, "causal"))
             for c in cfg]
    assert kinds[2] == (1, 0, 0) and kinds[3] == (0, 1, 0)
    assert kinds[5] == kinds[8] == (0, 0, 1)
    assert sum(map(sum, kinds)) == 4


def decoder_ref(x, fparams):
    """decoder_net in plain numpy, for one sequence x (T, 8), causal."""
    lin = lambda z, i: z @ fparams[i][0].T + fparams[i][1]
    e = lin(x, 0)
    qm, k, v = lin(e, 1), lin(e, 2), lin(e, 3)
    t = len(x)
    o = np.zeros((t, 16))
    for h in range(2):
        sl = slice(8 * h, 8 * h + 8)
        s = qm[:, sl] @ k[:, sl].T / np.sqrt(8)
        s = np.where(np.triu(np.ones((t, t), bool), 1), -np.inf, s)
        p = np.exp(s - s.max(1, keepdims=True))
        o[:, sl] = (p / p.sum(1, keepdims=True)) @ v[:, sl]
    return lin(np.maximum(lin(o, 10) + e, 0), 11)


def test_kv_cache_errors():
    shape, specs, fparams, links, linear, causal, cache = decoder_net()
    expect_error("KV cache", lambda: nnc.geometry(shape, specs, links, linear,
                                                  cache={10: ("k", 16)}))
    expect_error("KV cache", lambda: nnc.geometry(shape, specs, links, linear,
                                                  cache={2: ("v", 16)}))
    expect_error("multiple", lambda: nnc.geometry(shape, specs, links, linear,
                                                  cache={3: ("vt", 12)}))
    expect_error("causal", lambda: nnc.geometry(shape, specs, links, linear, causal=[4]))
    expect_error("1 x T", lambda: nnc.geometry((1, 20, 8), specs, links, linear,
                                               cache=cache))
    geo_p, geo, q, _ = decoder_build(16)
    expect_error("do not fit", lambda: nnc.golden(geo, q, rng.integers(0, 128, (1, 1, 1, 8)),
                                                  [16]))


LM_V, LM_T, LM_D = 8, 8, 16


def lm_params(seed=12, mlp=32):
    """A one-block character LM: embedding of (one-hot token, one-hot
    position), RMSNorm, two-head causal attention, RMSNorm, SiLU MLP, RMSNorm,
    logits. Each linear layer is (w (out, in), b); each norm a gain."""
    r = np.random.default_rng(seed)
    lin = lambda o, i: (r.normal(0, 1 / np.sqrt(i), (o, i)), r.normal(0, 0.1, o))
    gain = lambda: r.uniform(0.5, 1.5, LM_D)
    d = LM_D
    return dict(emb=lin(d, LM_V + LM_T), n1=gain(), q=lin(d, d), k=lin(d, d), v=lin(d, d),
                proj=lin(d, d), n2=gain(), up=lin(mlp, d), down=lin(d, mlp), nf=gain(),
                head=lin(LM_V, d))


def lm_ref(x, p):
    """lm_params's model in plain numpy, x (N, T, V + T)."""
    lin = lambda z, k: z @ p[k][0].T + p[k][1]
    rms = lambda z, g: z / np.sqrt((z * z).mean(-1, keepdims=True)) * g
    e = lin(x, "emb")
    h = rms(e, p["n1"])
    q, k, v = lin(h, "q"), lin(h, "k"), lin(h, "v")
    t = x.shape[1]
    o = np.zeros(e.shape)
    for hd in range(2):
        sl = slice(8 * hd, 8 * hd + 8)
        s = q[..., sl] @ k[..., sl].transpose(0, 2, 1) / np.sqrt(8)
        s = np.where(np.triu(np.ones((t, t), bool), 1), -np.inf, s)
        a = np.exp(s - s.max(-1, keepdims=True))
        o[..., sl] = (a / a.sum(-1, keepdims=True)) @ v[..., sl]
    e = e + lin(o, "proj")
    u = lin(rms(e, p["n2"]), "up")
    e = e + lin(u / (1 + np.exp(-u)), "down")
    return lin(rms(e, p["nf"]), "head")


def lm_onnx(p, mask=None, silu_of=None, rms_of=None, k_shortcut=False, mean_axis=-1):
    """lm_params's model as examples/train_char_lm.py exports it; the
    keyword arguments break it in the ways test_lm_import_errors needs."""
    o = OnnxWriter()
    lin = lambda z, k: o.linear(z, *p[k])

    def rms(z, g, of=None):
        sq = o.op("Mul", z, z)
        ms = o.op("ReduceMean", sq, axes=[mean_axis], keepdims=1)
        r = o.op("Sqrt", o.op("Add", ms, o.const(1e-5)))
        return o.op("Mul", o.op("Div", of or z, r), o.const(g))
    e = lin("input", "emb")
    h = rms(e, p["n1"])
    q, k, v = lin(h, "q"), lin(h, "k"), lin(h, "v")
    m = np.where(np.triu(np.ones((LM_T, LM_T), bool), 1), -np.inf, 0) if mask is None else mask
    heads = []
    for hd in range(2):
        s = o.op("MatMul", o.channels(q, 8 * hd, 8 * hd + 8),
                 o.op("Transpose", o.channels(k, 8 * hd, 8 * hd + 8), perm=[0, 2, 1]))
        s = o.op("Add", o.op("Mul", s, o.const(1 / np.sqrt(8))), o.const(m))
        heads.append(o.op("MatMul", o.op("Softmax", s, axis=-1),
                          o.channels(v, 8 * hd, 8 * hd + 8)))
    e = o.op("Add", e if not k_shortcut else k, lin(o.op("Concat", *heads, axis=-1), "proj"))
    n2 = rms(e, p["n2"], rms_of and h)
    u = lin(n2, "up")
    gate = lin(n2, "up") if silu_of else u            # silu_of: a gated unit u * sigmoid(g)
    e = o.op("Add", e, lin(o.op("Mul", u, o.op("Sigmoid", gate)), "down"))
    lin(rms(e, p["nf"]), "head")
    nodes = o.nodes
    g = helper.make_graph(
        nodes, "lm", [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                                    ["N", LM_T, LM_V + LM_T])],
        [helper.make_tensor_value_info(nodes[-1].output[0], TensorProto.FLOAT, None)],
        [numpy_helper.from_array(a, n) for n, a in o.inits.items()])
    path = TMP / "lm.onnx"
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    return path


def lm_inputs(ids):
    """(N, T) token ids -> (N, 1, T, V + T) inputs as the hardware sees them."""
    n, t = ids.shape
    x = np.zeros((n, 1, t, LM_V + LM_T), np.int64)
    x[np.arange(n)[:, None], 0, np.arange(t), ids] = 127
    x[:, 0, np.arange(t), LM_V + np.arange(t)] = 127
    return x


def test_lm_import():
    """A decoder exported the way PyTorch does it imports with RMSNorm, SiLU,
    causal softmax and K / V caches; decoding it one token at a time gives the
    whole sequence's logits bit for bit, and greedy generation (compile.py
    --generate) feeds back what the golden model predicts."""
    p = lm_params()
    imp = onnx_io.from_onnx(lm_onnx(p), full=True)
    assert imp["tokens"] and imp["input_shape"] == (1, LM_T, LM_V + LM_T)
    kinds = [s[0] for s in imp["specs"]]
    assert kinds.count("rmsnorm") == 3 and "transpose" not in kinds
    assert sorted(c[0] for c in imp["cache"].values()) == ["k", "vt"]
    assert list(imp["act"].values()) == ["silu"] and len(imp["causal"]) == 2
    expect_error("full=True", lambda: onnx_io.from_onnx(lm_onnx(p)))
    spec = [imp[k] for k in ("specs", "links", "linear", "pos")]
    extra = {k: imp[k] for k in ("causal", "cache", "act")}
    geo_p = nnc.geometry(imp["input_shape"], *spec, **extra)
    x = lm_inputs(rng.integers(0, LM_V, (40, LM_T)))
    got = nnc.float_forward(geo_p, imp["fparams"], x / 127).reshape(40, LM_T, -1)
    assert np.allclose(got, lm_ref(x[:, 0] / 127, p), atol=1e-3), np.abs(
        got - lm_ref(x[:, 0] / 127, p)).max()
    q = nnc.quantize(geo_p, imp["fparams"], x)
    whole, _ = nnc.golden(geo_p, q, x[:5])
    geo = nnc.geometry((1, 1, LM_V + LM_T), *spec, **extra)
    toks = x[:5].transpose(0, 2, 1, 3).reshape(-1, 1, 1, LM_V + LM_T)
    dec, _ = nnc.golden(geo, q, toks, np.tile(np.arange(LM_T), 5))
    assert (dec == whole.reshape(dec.shape)).all()
    # the descriptors of a decode step: hardware_run agrees with golden
    weights, params, cfg = nnc.compile_program(geo, q)
    A = 1 << nnc.LIMITS["A_AW"]
    bufs = [np.zeros((A, 8), np.int64) for _ in range(nnc.N_BUF)]
    act = nnc.act_table_bytes(geo, q)
    for i in range(2 * LM_T):
        image = nnc.pack_words(nnc.pad_c(toks[i]).reshape(-1, 8))
        out = hardware_run(cfg, weights, params, image, len(cfg), None, i % LM_T, bufs, act)
        assert out == list(dec[i]), i
    # greedy generation
    sys.path.insert(0, str(ROOT / "tools"))
    import compile as cc
    vocab = list("abcdefgh")
    inputs, ids = cc.generate(geo, q, vocab, "ab", LM_T, LM_V + LM_T)
    assert len(inputs) == LM_T and len(ids) == LM_T + 1 and list(ids[:2]) == [0, 1]
    assert (inputs.reshape(1, 1, LM_T, -1) == lm_inputs(ids[None, :LM_T])).all()
    pred = nnc.golden(geo_p, q, inputs.reshape(1, 1, LM_T, -1))[0].reshape(LM_T, -1).argmax(1)
    assert list(pred[1:]) == list(ids[2:])
    expect_error("not in it", lambda: cc.generate(geo, q, vocab, "xy", LM_T, LM_V + LM_T))

    # the Tiny Shakespeare examples against PyTorch's own logits; the one
    # trained with 4-bit weights has every hidden layer's on the 4-bit grid
    for name in ("char_lm", "char_lm_w4"):
        ex = ROOT / "examples" / f"{name}.onnx"
        if not ex.exists():
            continue
        t = np.load(ROOT / "examples" / "char_lm_test.npz")
        ref = np.load(ROOT / "examples" / f"{name}_ref.npz")["logits"]
        imp = onnx_io.from_onnx(ex, full=True)
        geo = nnc.geometry(imp["input_shape"], *(imp[k] for k in ("specs", "links", "linear",
                                                                  "pos")),
                           **{k: imp[k] for k in ("causal", "cache", "act")})
        x = (t["x"] >> 1)[:, None] / 127.0
        got = nnc.float_forward(geo, imp["fparams"], x).reshape(ref.shape)
        assert np.allclose(got, ref, atol=1e-3 * np.abs(ref).max()), np.abs(got - ref).max()
        if name.endswith("w4"):
            for s, fp in zip(imp["specs"][:-1], imp["fparams"]):
                if s[0] == "conv":
                    w = fp[0].reshape(len(fp[0]), -1)
                    u = w / (np.abs(w).max(1, keepdims=True) / 7)
                    assert np.abs(u - np.round(u)).max() < 1e-3


def test_diffusion():
    """The sampler of the MNIST diffusion transformer (model/diffusion.py):
    patches round-trip, the model's input is in 127ths with the noisy image,
    time features and the digit in place, a perfect v takes DDIM to the clean
    image in one step and keeps the path on the forward process, and the
    committed example imports as PyTorch computes it."""
    import diffusion as df
    x = rng.uniform(-1, 1, (3, 32, 32))
    assert np.array_equal(df.unpatch(df.patches(x)), x)
    assert np.array_equal(df.patches(x)[1, 9], x[1, 4:8, 4:8].reshape(-1))
    inp = df.model_input(x, np.array([0, 500, 999]), [3, 0, 9])
    assert inp.shape == (3, df.TOK, df.CH) and inp.min() >= 0 and inp.max() <= 127
    assert np.array_equal(inp[:, :, df.PIX + df.TFEAT:].argmax(2), np.array([[3], [0], [9]]) * np.ones((1, 64)))
    assert np.abs(inp[:, :, :df.PIX] / 127 * 2 * df.RANGE - df.RANGE - df.patches(x)).max() <= df.RANGE / 127
    ab = df.alpha_bar()
    eps = rng.standard_normal(x.shape)
    for t, t_prev in [(999, -1), (500, -1), (20, -1), (999, 946), (300, 247)]:
        xt = np.sqrt(ab[t]) * x + np.sqrt(1 - ab[t]) * eps
        got = df.ddim_step(xt, df.target(x, eps, np.full(3, t)), t, t_prev)
        want = x if t_prev < 0 else np.sqrt(ab[t_prev]) * x + np.sqrt(1 - ab[t_prev]) * eps
        assert np.allclose(got, want), (t, t_prev)
    ts = df.schedule()
    assert ts[0] == df.T - 1 and ts[-1] == 0 and len(ts) == df.STEPS and (np.diff(ts) < 0).all()

    ex = ROOT / "examples" / "mnist_dit.onnx"
    if ex.exists():
        t = np.load(ROOT / "examples" / "mnist_dit_test.npz")
        ref = np.load(ROOT / "examples" / "mnist_dit_ref.npz")["v"]
        imp = onnx_io.from_onnx(ex, full=True)
        assert not imp["causal"] and imp["input_shape"] == (1, df.TOK, df.CH)
        geo = nnc.geometry(imp["input_shape"], *(imp[k] for k in ("specs", "links", "linear", "pos")),
                           act=imp["act"])
        got = nnc.float_forward(geo, imp["fparams"], (t["x"] >> 1)[:, None] / 127.0).reshape(ref.shape)
        assert np.allclose(got, ref, atol=1e-3 * np.abs(ref).max()), np.abs(got - ref).max()


def test_lm_import_errors():
    p = lm_params()
    imp = lambda **kw: lambda: onnx_io.from_onnx(lm_onnx(p, **kw), full=True)
    imp()()
    bad = np.where(np.triu(np.ones((LM_T, LM_T), bool), 0), -np.inf, 0)
    expect_error("only a causal mask", imp(mask=bad))
    expect_error("x * sigmoid(y) is only supported with y = x", imp(silu_of=True))
    expect_error("root mean square of x itself", imp(rms_of=True))
    expect_error("other than through causal attention", imp(k_shortcut=True))
    expect_error("mean of squares over the channels", imp(mean_axis=1))


def norm_act_net(seed=9):
    """RMSNorm and activation tables: RMSNorm over 16 channels, two 1x1
    convolutions with SiLU and GELU, a projection back with the residual,
    a second RMSNorm (over 64 channels) with a learned beta, a layer with
    a sigmoid table and a shortcut, three 1x1 convolutions over pixels of
    one word, the last with a SiLU table and a shortcut (its outputs complete
    on consecutive cycles, so the table and the shortcut word are read back
    to back), a tanh fc layer, and a classifier."""
    r = np.random.default_rng(seed)
    c = 16 * max(1, nnc.P // 16)      # the first RMSNorm's row: a multiple of P
    w = nnc.P                         # one word of channels
    specs = [("rmsnorm",), ("conv", 1, 1, 32), ("conv", 1, 1, 32), ("conv", 1, 1, c),
             ("conv", 1, 1, 64), ("rmsnorm",), ("conv", 1, 1, 64), ("conv", 1, 1, w),
             ("conv", 1, 1, w), ("conv", 1, 1, w), ("fc", 24), ("fc", 10)]
    links = [(0, None), (1, None), (1, None), (2, 0), (4, None), (5, None), (6, 5),
             (7, None), (8, None), (9, 8), (10, None), (11, None)]
    act = {1: "silu", 2: "gelu", 6: "sigmoid", 9: "silu", 10: "tanh"}
    fparams = [(r.normal(1, 0.3, c), np.zeros(c)),
               (r.normal(0, 0.4, (32, c)), r.normal(0, 0.2, 32)),
               (r.normal(0, 0.4, (32, c)), r.normal(0, 0.2, 32)),
               (r.normal(0, 0.2, (c, 32)), r.normal(0, 0.1, c)),
               (r.normal(0, 0.3, (64, c)), r.normal(0, 0.1, 64)),
               (r.normal(1, 0.3, 64), r.normal(0, 0.2, 64)),
               (r.normal(0, 0.2, (64, 64)), r.normal(0, 0.1, 64)),
               (r.normal(0, 0.2, (w, 64)), r.normal(0, 0.1, w)),
               (r.normal(0, 0.4, (w, w)), r.normal(0, 0.1, w)),
               (r.normal(0, 0.4, (w, w)), r.normal(0, 0.1, w)),
               (r.normal(0, 0.15, (24, 8 * w)), r.normal(0, 0.1, 24)),
               (r.normal(0, 0.3, (10, 24)), r.normal(0, 0.1, 10))]
    return (2, 4, c), specs, fparams, links, [3, 4], act


def norm_act_images(n, seed=8):
    """Random pixels, with constant, all-zero and single-spike rows mixed in
    (RMSNorm: D = 0, and the largest normalized value, sqrt(C) * 256)."""
    r = np.random.default_rng(seed)
    x = r.integers(0, 128, (n, 2, 4, 16 * max(1, nnc.P // 16)))
    x[::3, 0, 0] = r.integers(0, 128, (len(x[::3]), 1))
    x[1::3, 0, 1] = 0
    x[2::3, 1, 2] = 0
    x[2::3, 1, 2, 5] = 127
    return x


def norm_act_build():
    shape, specs, fparams, links, linear, act = norm_act_net()
    geo = nnc.geometry(shape, specs, links, linear, act=act)
    return geo, nnc.quantize(geo, fparams, norm_act_images(300, 9)), fparams


def w4_net(seed=11):
    """4-bit weights mixed with 8-bit: a padded 3x3 convolution over a
    one-word pixel (kernels of 9 half words, so every other output channel
    starts in the middle of a word, and the walk restarts at its origin for
    every pixel), an 8-bit strided convolution, a 4-bit 1x1 one, a 4-bit fc layer over 27 words (odd again), and an 8-bit
    classifier."""
    r = np.random.default_rng(seed)
    k = nnc.P // 8
    specs = [("conv", 3, 1, 16 * k, 1), ("conv", 3, 2, 24 * k, 1),
             ("conv", 1, 1, 24 * k, 0), ("fc", 40), ("fc", 10)]
    fparams = [(r.normal(0, 0.3, (16 * k, 9 * 4 * k)), r.normal(0, 0.1, 16 * k)),
               (r.normal(0, 0.1, (24 * k, 9 * 16 * k)), r.normal(0, 0.1, 24 * k)),
               (r.normal(0, 0.2, (24 * k, 24 * k)), r.normal(0, 0.1, 24 * k)),
               (r.normal(0, 0.05, (40, 3 * 3 * 24 * k)), r.normal(0, 0.1, 40)),
               (r.normal(0, 0.2, (10, 40)), r.normal(0, 0.1, 10))]
    return (6, 6, 4 * k), specs, fparams, None, [0, 2, 3]


def w4_images(n, seed=12):
    return np.random.default_rng(seed).integers(0, 128, (n,) + w4_net()[0])


def w4_build():
    shape, specs, fparams, links, w4 = w4_net()
    geo = nnc.geometry(shape, specs, links, w4=w4)
    return geo, nnc.quantize(geo, fparams, w4_images(300, 13))


def test_w4():
    """4-bit layers: weights in -8..7 on a per-channel grid, two to a byte,
    and the layer table executed from the packed images gives the golden
    model's logits."""
    geo, q = w4_build()
    assert [bool(g.get("w4")) for g in geo] == [True, False, True, True, False]
    for g, qq in zip(geo, q):
        lim = 8 if g.get("w4") else 128
        assert qq["w"].min() >= -lim and qq["w"].max() < lim
        if g is not geo[-1]:                     # the last layer has one scale
            assert (np.abs(qq["w"]).max(1) == lim - 1).all()
    # an 8-bit build of the same network for the weight layout
    shape, specs, fparams, links, _ = w4_net()
    geo8 = nnc.geometry(shape, specs, links)
    w8, _, _ = nnc.compile_program(geo8, q)
    weights, params, cfg = nnc.compile_program(geo, q)
    n8 = [len(pad_words) for pad_words in np.split(
        w8, np.cumsum([nnc.cfg_field(c, "w_cstride") * g["oc"] for c, g in zip(cfg, geo)])[:-1])]
    n4 = [(n + 1) // 2 if g.get("w4") else n for n, g in zip(n8, geo)]
    assert len(weights) == sum(n4)
    assert [nnc.cfg_field(c, "w_base") for c in cfg] == list(np.cumsum([0] + n4[:-1]))
    assert nnc.cfg_field(cfg[0], "w_cstride") == 9 and nnc.cfg_field(cfg[3], "w_cstride") % 2
    x = w4_images(20)
    gl, _ = nnc.golden(geo, q, x)
    for i in range(len(x)):
        image = nnc.pack_words(nnc.pad_c(x[i]).reshape(-1, nnc.P))
        assert hardware_run(cfg, weights, params, image, len(cfg)) == list(gl[i])
    # golden of the 4-bit network equals the 8-bit layout's: same arithmetic
    gl8, _ = nnc.golden(geo8, q, x)
    assert (gl8 == gl).all()
    expect_error("4-bit", lambda: nnc.geometry(shape, specs, links, w4=[4]))


def test_rmsnorm_and_activation_tables():
    geo, q, fparams = norm_act_build()
    assert [g.get("rms", False) for g in geo] == [True] + [False] * 4 + [True] + [False] * 6
    assert nnc.act_layers(geo) == [1, 2, 6, 9, 10] and not any(g["relu"] for g in geo[:3])
    x = norm_act_images(60)
    gl, _ = nnc.golden(geo, q, x)
    weights, params, cfg = nnc.compile_program(geo, q)
    tables = nnc.act_table_bytes(geo, q)
    assert len(tables) == 5 * 256
    for i in range(len(x)):
        image = nnc.pack_words(x[i].reshape(-1, 8))
        assert hardware_run(cfg, weights, params, image, len(cfg), act=tables) == list(gl[i])
    assert [nnc.cfg_field(c, "act_sel") for c in cfg if nnc.cfg_field(c, "act")] == [0, 1, 2, 3, 4]
    assert [nnc.cfg_field(c, "rms") for c in cfg] == [1, 0, 0, 0, 0, 1] + [0] * 6
    # RMSNorm in integers tracks the float one; the all-zero row gives beta
    z = nnc.layernorm_z(x, rms=True) / 256
    ref = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-9)
    assert np.abs(z - ref).max() < 0.01
    assert (z[1::3, 0, 1] == 0).all()
    # the quantized network tracks the float one
    f = nnc.float_forward(geo, fparams, x / 127)
    assert np.corrcoef(f.reshape(-1), gl.reshape(-1))[0, 1] > 0.98
    # the tables are the activation at the right scales: silu(-x) small
    silu = q[1]["act"]
    assert silu[127] == 127 and abs(silu[128]) <= 2 and silu[0] == 0
    expect_error("activation table", lambda: nnc.geometry((2, 4, 16), [("pool", 2, 2), ("fc", 3)],
                                                          act={0: "silu"}))
    expect_error("unknown activation", lambda: nnc.geometry((2, 4, 16), [("conv", 1, 1, 8),
                                                            ("fc", 3)], act={0: "swish"}))
    expect_error("tables", lambda: nnc.geometry((2, 4, 16), [("conv", 1, 1, 8)] * 9 + [("fc", 3)],
                                                act={i: "silu" for i in range(9)}))


def softmax_net(seed=4):
    """Softmax corner cases: over the input itself (rows of 8 words, and
    constant rows in the test images, whose sum is a power of two), over
    scores with a wide range (e underflows to 0), and over rows of one word."""
    r = np.random.default_rng(seed)
    m = nnc.P // 8                    # channels scale with the word
    specs = [("softmax",), ("conv", 1, 1, 16 * m), ("softmax",), ("conv", 1, 1, 8 * m),
             ("softmax",), ("fc", 10)]
    fparams = [None, (r.normal(0, 20, (16 * m, 64 * m)), r.normal(0, 1, 16 * m)), None,
               (r.normal(0, 10, (8 * m, 16 * m)), r.normal(0, 1, 8 * m)), None,
               (r.normal(0, 0.3, (10, 64 * m)), r.normal(0, 0.1, 10))]
    return (2, 4, 64 * m), specs, fparams, [1, 3]


def softmax_images(n, seed=8):
    """Random images, a quarter of them with constant rows."""
    r = np.random.default_rng(seed)
    x = r.integers(0, 128, (n, 2, 4, 64 * (nnc.P // 8)))
    x[::4, :, ::2, :] = r.integers(0, 128, (len(x[::4]), 2, 2, 1))
    return x


def test_softmax_net():
    shape, specs, fparams, linear = softmax_net()
    geo = nnc.geometry(shape, specs, linear=linear)
    q = nnc.quantize(geo, fparams, softmax_images(300, 9))
    x = softmax_images(40)
    gl, _ = nnc.golden(geo, q, x)
    t = [x]
    for li, g in enumerate(geo[:3]):
        t.append(nnc.int_layer(t[-1], g, q[li], False))
    d = t[2].max(-1, keepdims=True) - t[2]
    assert ((d * q[2]["smk"]) >> q[2]["smks"] >> 5 >= 16).any()     # e underflows
    assert (t[1][::4, :, ::2].std(-1) == 0).all()                    # constant rows
    weights, params, cfg = nnc.compile_program(geo, q)
    for i in range(4):
        image = nnc.pack_words(x[i].reshape(-1, 8))
        assert hardware_run(cfg, weights, params, image, len(cfg)) == list(gl[i])


def test_softmax_table_matches_rtl():
    """The exp table is written twice, in nnc.EXP2 and as a case statement in
    the RTL; a one-unit slip in one entry rarely shows in simulation."""
    import re
    rtl = (ROOT / "rtl" / "nn_accel.sv").read_text()
    table = dict((int(f), int(v)) for f, v in re.findall(r"5'd(\d+): sm_exp = 16'd(\d+);", rtl))
    assert [table.get(f) for f in range(32)] == list(nnc.EXP2)


def test_softmax_matches_float():
    """The integer softmax tracks the real one: rows of random scores."""
    geo = nnc.geometry((4, 4, 16), [("conv", 1, 1, 16), ("softmax",), ("fc", 3)],
                       linear=[0])
    r = np.random.default_rng(5)
    fp = [(r.normal(0, 1, (16, 16)), r.normal(0, 0.5, 16)), None,
          (r.normal(0, 0.1, (3, 256)), np.zeros(3))]
    x = r.integers(0, 128, (200, 4, 4, 16))
    q = nnc.quantize(geo, fp, x)
    t0 = nnc.int_layer(x, geo[0], q[0], False)
    y = nnc.int_layer(t0, geo[1], q[1], False)
    # the scale the quantizer gave the scores, recovered from K
    s_in = q[1]["smk"] / (1 << q[1]["smks"]) / 32 / np.log2(np.e)
    ref = np.exp((t0 - t0.max(-1, keepdims=True)) * s_in)
    ref = ref / ref.sum(-1, keepdims=True)
    assert y.min() >= 0 and y.max() <= 127
    assert np.abs(y / 127.0 - ref).max() < 0.02
    assert np.abs(y.sum(-1) - 127).max() <= 8          # rows sum to about one


def layernorm_net(seed=6):
    """Layernorm corner cases: over the input (rows of 33 words, with
    constant rows, and rows where one value differs by 1: the smallest nonzero
    variance, and a normalized value of sqrt(263), beyond 13 bits once scaled
    by 256), over 104 channels of a layer whose outputs saturate, and over
    rows of one word; outputs that saturate too. Its channel counts were
    chosen to fit a parameter memory of 512 words."""
    r = np.random.default_rng(seed)
    m, c0 = nnc.P // 8, ln_width()    # channels scale with the word
    mid, w = 104 * m, 8 * m
    specs = [("layernorm",), ("conv", 1, 1, mid), ("layernorm",), ("conv", 1, 1, w),
             ("layernorm",), ("fc", 10)]
    fparams = [(r.normal(1, 0.5, c0), r.normal(0, 0.5, c0)),
               (r.normal(0, 1, (mid, c0)), r.normal(0, 1, mid)),
               (r.normal(0, 2, mid), r.normal(0, 1, mid)),
               (r.normal(0, 0.3, (w, mid)), r.normal(0, 0.1, w)),
               (r.normal(1, 1, w), r.normal(0, 0.5, w)),
               (r.normal(0, 0.3, (10, 8 * w)), r.normal(0, 0.1, 10))]
    return (2, 4, c0), specs, fparams, [1, 3]


def ln_width():
    """layernorm_net's input row: 33 words of 8 channels, or for wider words
    an odd number of them within LN_MAX_C (31 words of 16 channels)."""
    return 264 if nnc.P == 8 else (nnc.LN_MAX_C // nnc.P - 1) * nnc.P


def layernorm_images(n, seed=8):
    """Random images; in a quarter of them two rows are constant and one row
    is constant except for a single value one higher."""
    r = np.random.default_rng(seed)
    x = r.integers(0, 128, (n, 2, 4, ln_width()))
    x[::4, :, ::2, :] = r.integers(0, 127, (len(x[::4]), 2, 2, 1))
    x[::4, 0, 1, :] = x[::4, 0, 0, :1]
    x[::4, 0, 1, 5] += 1
    return x


def test_layernorm_net():
    shape, specs, fparams, linear = layernorm_net()
    geo = nnc.geometry(shape, specs, linear=linear)
    q = nnc.quantize(geo, fparams, layernorm_images(300, 9))
    x = layernorm_images(40)
    gl, _ = nnc.golden(geo, q, x)
    t = [x]
    for li, g in enumerate(geo[:-1]):
        t.append(nnc.int_layer(t[-1], g, q[li], False))
    assert (t[1][::4, :, 0] == q[0]["B"] >> q[0]["S"]).all()   # constant rows: y = beta
    assert (np.abs(nnc.layernorm_z(x[::4, 0, 1])).max(-1) > 4095).all()   # z beyond 13 bits
    assert (t[2] == 127).any() and (t[2] == -128).any()           # saturating input
    assert (t[3] == 127).any() and (t[3] == -128).any()           # saturating output
    weights, params, cfg = nnc.compile_program(geo, q)
    for i in range(4):
        image = nnc.pack_words(x[i].reshape(-1, 8))
        assert hardware_run(cfg, weights, params, image, len(cfg)) == list(gl[i])
    expect_error("at most", lambda: nnc.geometry((1, 1, 520), [("layernorm",), ("fc", 3)]))
    expect_error("multiple of 8", lambda: nnc.geometry((1, 1, 12), [("layernorm",), ("fc", 3)]))


def test_layernorm_matches_float():
    """The integer layernorm tracks the real one."""
    geo = nnc.geometry((4, 4, 16), [("conv", 1, 1, 16), ("layernorm",), ("fc", 3)],
                       linear=[0])
    r = np.random.default_rng(5)
    gamma, beta = r.normal(1, 0.3, 16), r.normal(0, 0.3, 16)
    fp = [(r.normal(0, 1, (16, 16)), r.normal(0, 0.5, 16)), (gamma, beta),
          (r.normal(0, 0.1, (3, 256)), np.zeros(3))]
    x = r.integers(0, 128, (200, 4, 4, 16))
    q = nnc.quantize(geo, fp, x)
    t0 = nnc.int_layer(x, geo[0], q[0], False)
    y = nnc.int_layer(t0, geo[1], q[1], False)
    z = (t0 - t0.mean(-1, keepdims=True)) / np.sqrt(t0.var(-1, keepdims=True))
    s_out = gamma[0] / (256 * q[1]["G"][0] / 2.0 ** q[1]["S"][0])
    ok = np.abs(y) < 127                                 # not clamped
    assert ok.mean() > 0.99
    assert np.abs((z * gamma + beta) / s_out - y)[ok].max() < 1


def test_s2d_not_applied_when_unsafe():
    for specs in ([("conv", 3, 2, 8), ("fc", 3)],          # odd kernel
                  [("conv", 4, 1, 8), ("fc", 3)],          # stride 1
                  [("conv", 4, 2, 8, 1), ("fc", 3)]):      # padded
        fp = [(rand(8, specs[0][1] ** 2), rand(8)), None]
        assert nnc.rewrite_s2d((12, 12, 1), specs, fp)[3] is None
    fp = [(rand(8, 16 * 4), rand(8)), None]                # 4 channels -> 16 > 8
    assert nnc.rewrite_s2d((12, 12, 4), [("conv", 4, 2, 8), ("fc", 3)], fp)[3] is None


def test_quantized_tracks_float():
    """The integer model must pick the float model's class wherever the float
    model is not nearly tied. (A random network on noise has many near-ties,
    so overall agreement is not a meaningful threshold.)"""
    shape, specs = (8, 8, 1), [("conv", 3, 1, 8, 1), ("pool", 2, 2), ("fc", 4)]
    geo = nnc.geometry(shape, specs)
    fparams = [(rand(8, 9), rand(8)), None, (rand(4, 4 * 4 * 8), rand(4))]
    a = rng.integers(0, 128, (400, 8, 8, 1))
    q = nnc.quantize(geo, fparams, a)
    _, pred = nnc.golden(geo, q, a)
    logits = nnc.float_forward(geo, fparams, a / 127.0)
    top = np.sort(logits, 1)
    clear = (top[:, -1] - top[:, -2]) > 0.25 * logits.std()
    agree = (pred == logits.argmax(1))
    assert clear.mean() > 0.5, clear.mean()
    assert agree[clear].mean() > 0.99, agree[clear].mean()
    assert agree.mean() > 0.9, agree.mean()


def test_errors_are_explained():
    w, b = rand(8, 1, 3, 3), rand(8)
    fw, fb = rand(3, 8 * 6 * 6), rand(3)
    conv = helper.make_node("Conv", ["input", "w", "b"], ["c"], kernel_shape=[3, 3])
    relu = helper.make_node("Relu", ["c"], ["r"])
    flat = lambda src: helper.make_node("Flatten", [src], ["f"], axis=1)
    gemm = helper.make_node("Gemm", ["f", "fw", "fb"], ["y"], transB=1)
    inits = dict(w=w, b=b, fw=fw, fb=fb)

    avg = helper.make_node("AveragePool", ["r"], ["p"], kernel_shape=[2, 2])
    expect_error("unsupported operator AveragePool",
                 lambda: onnx_io.from_onnx(save([conv, relu, avg, flat("p"), gemm], inits, (1, 8, 8))))
    # a raw output read by the next layer and then put through ReLU
    expect_error("also used before its ReLU", lambda: onnx_io.from_onnx(save(
        [conv, helper.make_node("Flatten", ["c"], ["f"], axis=1), gemm,
         helper.make_node("Relu", ["c"], ["r"])], inits, (1, 8, 8))))
    dil = helper.make_node("Conv", ["input", "w", "b"], ["c"], kernel_shape=[3, 3], dilations=[2, 2])
    expect_error("dilation", lambda: onnx_io.from_onnx(save([dil, relu, flat("r"), gemm], inits, (1, 8, 8))))
    lop = helper.make_node("Conv", ["input", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 0, 1, 0])
    expect_error("padding must be the same",
                 lambda: onnx_io.from_onnx(save([lop, relu, flat("r"), gemm], inits, (1, 8, 8))))

    # too big for the hardware: the message must name what does not fit
    big = nnc.geometry((64, 64, 8), [("conv", 3, 1, 8, 1), ("fc", 10)])
    req = dict(layers=2, weight_words=10, param_words=18, act_words=64 * 64, in_words=4096, n_out=10)
    expect_error("A_AW=12", lambda: nnc.check_limits(req))
    assert big[0]["oh"] == 64
    expect_error("65 layers", lambda: nnc.check_limits(dict(req, act_words=10, layers=65)))


def test_roundtrip_is_byte_identical():
    """train.py's float model -> ONNX -> compile.py must reproduce train.py's
    own export exactly, for every architecture."""
    files = ["weights", "params", "cfg", "meta", "images", "labels",
             "golden_class", "golden_logits", "demo_image", "wseg"]
    for arch in ("cnn", "mlp", "stress"):
        src = ROOT / "build" / arch
        assert (src / "model.onnx").exists(), f"run `make model ARCH={arch}` first"
        out = TMP / arch
        # stress is exported without overlap packing (see ARCHS in train.py)
        extra = ["--no-overlap"] if arch == "stress" else []
        subprocess.run([sys.executable, str(ROOT / "tools" / "compile.py"), str(src / "model.onnx"),
                        "--out", str(out), "--data", "mnist", *extra], check=True, capture_output=True)
        for f in files:
            assert (out / f"{f}.hex").read_bytes() == (src / f"{f}.hex").read_bytes(), \
                f"{arch}/{f}.hex differs after the ONNX round trip"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok   {t.__name__}")
    print(f"{len(tests)} tests passed")
