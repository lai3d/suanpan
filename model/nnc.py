"""suanpan network compiler: turns a float network into the accelerator's
memory images.

    float layers -> rewrites -> INT8 quantization -> layer table + memories
                                      |
                                      +-> integer golden model (bit-exact
                                          reference for the RTL)

A network is described by
    input shape   (H, W, C)
    specs         one tuple per layer:
                    ("conv", k, stride, out_ch[, pad])   k is int or (kh, kw)
                    ("pool", k, stride)                  max pooling
                    ("fc", out)
                    ("matmul", {...})   product of two activations, below
                    ("transpose",)      (H, W, C) -> (1, C, H*W)
                    ("softmax",)        over the channels of each pixel
                    ("layernorm",)      over the channels of each pixel
                    ("rmsnorm",)        the same without the mean: x / rms(x)
    fparams       per layer (W, b) or None for pooling, matmul and transpose,
                  with W shaped (out_ch, kh*kw*C) in (ky, kx, c) order;
                  (gamma, beta) for layernorm
    links         optional, per layer (src, add). Tensor 0 is the network
                  input and tensor i+1 is the output of layer i. `src` is the
                  tensor the layer reads (default: the previous one), `add` a
                  tensor of the output's shape that is added before the ReLU
                  (a residual shortcut), or None.
    linear        optional, the hidden layers that have no ReLU. Their outputs
                  are signed.
    pos           optional, the hidden conv / fc layers with a per-pixel bias
                  (a position embedding): their fparams are (W, b, B) with B
                  shaped like the output (OH, OW, out_ch), added before the
                  ReLU. B is stored as an int8 constant tensor and added the
                  way a shortcut is, so such a layer has no other shortcut.
    act           optional, {layer: "silu" | "gelu" | "sigmoid" | "tanh"}: hidden
                  conv / fc layers followed by that activation instead of a
                  ReLU. The hardware clamps the linear result to int8 and
                  looks it up in a 256-entry table that the compiler fills.
    causal        optional, the softmax layers that are causal: in row r (the
                  r-th output pixel), channel c is left out if c > r + tok_pos
    cache         optional, {layer: ("k" | "vt", tmax)}: hidden 1x1
                  convolutions over a 1 x T input whose output is a KV cache,
                  a tensor that keeps its contents from one inference to the
                  next. Pixel p of the layer's result is token tok_pos + p.
                  "k": the tensor is 1 x tmax pixels of out_ch channels, the
                  token's result is its pixel tok_pos + p. "vt": the tensor is
                  1 x out_ch pixels of tmax channels, transposed: the token's
                  result is channel tok_pos + p of every pixel. tok_pos is
                  given per inference (0 by default); the caches start as 0.
    w4            optional, hidden conv / fc layers whose weights are 4-bit
                  (-8..7, one scale per output channel), stored two to a
                  byte; the arithmetic is the 8-bit one. Meant for networks
                  trained with 4-bit weights (quantization-aware).

Hidden conv / fc layers are followed by ReLU unless they are linear; the last
layer is not.

A matmul multiplies the layer's input a (its `src`, H x W pixels) by another
tensor b (`b`), both stored activations:
    out[y, x, c0 + j] = alpha * sum_r a[y, x, a_off + r] * b[b_pix0 + j, b_off + r]
for r < n and j < b_npix, with b's pixels counted row-major. The output has
ctot channels (default b_npix); with `into` set, the other channels are those
of tensor `into`, which is overwritten in place (the heads of multi-head
attention writing one concatenated tensor). Q.K^T is a matmul of Q by K;
A.V is a matmul of A by V transposed. Matmul and transpose layers are linear
and cannot be the last layer. The keys of the dict: b, n, a_off, b_off,
b_pix0, b_npix, alpha, c0, ctot, into; channel counts and offsets are
multiples of 8.

Hardware arithmetic (must match rtl/nn_accel.sv exactly):
    acc  = sum(w_int8 * x_int8) + bias_int32
    hidden: y = clamp((acc * M + 2^(S-1)) >> S, 0, 127), M and S per channel
            (a linear layer clamps to -128..127 instead)
    matmul: the same with w = the other activation tensor, bias 0
    transpose: a matmul of the identity by the tensor, M = 2^14, S = 14
    softmax: per pixel, m = max x, t = ((m - x) * K) >> KS,
            e = EXP2[t % 32] >> (t // 32) (0 once t // 32 >= 16),
            y = (e * floor(127 * 2^31 / sum e) + 2^30) >> 31, 0..127 (scale 1/127)
    layernorm: per pixel of C channels, S1 = sum x, S2 = sum x^2,
            D = C * S2 - S1^2, q = isqrt(D * 2^16) (about 256 * sqrt(D)),
            q shifted left s places so that bit 23 is its top bit,
            R = floor((2^38 - 1) / (q << s)), sh = 22 - s (R = 0 if D = 0),
            z = ((C * x - S1) * R + 2^(sh-1)) >> sh   (the normalized x, times 256),
            (rmsnorm: S1 taken as 0, so D = C * S2 and z = C * x * R ...)
            y = clamp((z * G + B) >> S, -128, 127), G (signed), B and S per channel,
            where B includes the rounding 2^(S-1); the parameter word holds
            M = G + 2^15 and bias = B - 2^13 * G (the hardware multiplies
            unsigned, z + 2^13 by M)
    hidden with a shortcut x (int8 from another layer):
            y = clamp((acc * M + ((x * K) << (S - 14)) + 2^(S-1)) >> S, 0, 127)
    hidden with a per-pixel bias: the same, x being the int8 constant tensor
    hidden with an activation table T: y = T[clamp(..., -128, 127)]
    Stored activations are signed int8; after a ReLU they are 0..127.
    last  : logits = acc (raw int32), class = argmax
    pool  : y = max over the window, per channel

Memory layout: activations are stored HWC with the channel count padded to a
multiple of P=8, so one pixel is a whole number of 64-bit words. There are
N_BUF activation buffers; `allocate` places each tensor in one at some
address, so that no layer touches one buffer twice. Constant tensors (per-pixel
biases) are placed too, for the whole run, and preloaded like the weights
(buf<a..d>.hex).
"""
import math
from pathlib import Path

import numpy as np

P = 8  # MAC lanes == bytes per memory word

# Capacity of the hardware as configured by default (see rtl/nn_accel.sv).
LIMITS = dict(W_AW=14, A_AW=11, B_AW=12, MAX_LAYERS=64, MAX_OUT=4096)
N_BUF = 4          # activation buffers
SKIP_SHIFT = 14    # the shortcut multiplier K is a fraction of 2^14
# softmax: 2^15 * 2^(-f/32), the hardware's table (rtl/nn_accel.sv, sm_exp)
EXP2 = np.array([round(32768 * 2 ** (-f / 32)) for f in range(32)], np.int64)
SM_SHIFT = 31      # softmax: R = floor(127 * 2^31 / sum)
LN_MAX_C = 512     # layernorm: channels per row, so that D fits 32 bits
MAX_ACT = 8        # activation tables (rtl/nn_accel.sv, ACT_TABLES)
ACTS = {
    "silu": lambda v: v / (1 + np.exp(-v)),
    "gelu": lambda v: 0.5 * v * (1 + np.tanh(0.7978845608 * (v + 0.044715 * v ** 3))),
    "sigmoid": lambda v: 1 / (1 + np.exp(-v)),
    "tanh": np.tanh,
}


class CompileError(Exception):
    """The network cannot be mapped onto the accelerator."""


# ------------------------------------------------------------------ geometry
def geometry(input_shape, specs, links=None, linear=(), pos=(), causal=(), cache=None,
             act=None, w4=()):
    """Resolve every layer to kernel, stride, padding and in/out shapes, and
    to the tensors it reads (see the module docstring for `links`, `linear`,
    `pos`, `causal`, `cache`, `act` and `w4`)."""
    linear, pos, causal, cache = set(linear), set(pos), set(causal), dict(cache or {})
    w4 = set(w4)
    for li in w4:
        if not 0 <= li < len(specs) - 1 or specs[li][0] not in ("conv", "fc"):
            raise CompileError(f"layer {li}: only a hidden conv / fc layer can have "
                               "4-bit weights")
    act = dict(act or {})
    for li, f in act.items():
        if not 0 <= li < len(specs) - 1 or specs[li][0] not in ("conv", "fc"):
            raise CompileError(f"layer {li}: only a hidden conv / fc layer can have an "
                               "activation table")
        if f not in ACTS:
            raise CompileError(f"layer {li}: unknown activation {f!r}; one of "
                               f"{', '.join(sorted(ACTS))}")
    if len(act) > MAX_ACT:
        raise CompileError(f"{len(act)} layers with an activation table; the hardware "
                           f"has {MAX_ACT} tables")
    for li in causal:
        if not 0 <= li < len(specs) or specs[li][0] != "softmax":
            raise CompileError(f"layer {li}: only a softmax can be causal")
    for li, (kind, tmax) in cache.items():
        spec = specs[li] if 0 <= li < len(specs) - 1 else ("",)
        if (spec[0] != "conv" or spec[1] not in (1, (1, 1)) or spec[2] != 1
                or (len(spec) > 4 and spec[4]) or li in pos
                or (links and links[li][1] is not None)):
            raise CompileError(f"layer {li}: only a hidden 1x1 convolution without a "
                               "shortcut can write a KV cache")
        if kind not in ("k", "vt") or not 0 < tmax <= 255 or (kind == "vt" and tmax % P):
            raise CompileError(f"layer {li}: KV cache {kind!r} of {tmax} tokens; "
                               f"\"k\" or \"vt\", at most 255 tokens, \"vt\" a multiple of {P}")
    for li in linear:
        if not 0 <= li < len(specs) - 1 or specs[li][0] == "pool":
            raise CompileError(f"layer {li}: only a hidden conv / fc layer can be linear")
    for li in pos:
        if (not 0 <= li < len(specs) - 1 or specs[li][0] not in ("conv", "fc")
                or (links and links[li][1] is not None)):
            raise CompileError(f"layer {li}: only a hidden conv / fc layer without a "
                               "shortcut can have a per-pixel bias")
    shapes = [tuple(input_shape)]
    cover = [None]           # per tensor: channels written, if not all of them
    out = []
    for li, spec in enumerate(specs):
        src, add = links[li] if links else (li, None)
        if not 0 <= src <= li:
            raise CompileError(f"layer {li}: reads tensor {src}, which does not exist yet")
        h, w, c = shapes[src]
        kind = spec[0]
        rms = kind == "rmsnorm"
        if rms:
            kind = "layernorm"
        if kind in ("softmax", "layernorm"):
            if li == len(specs) - 1 or add is not None:
                raise CompileError(f"layer {li}: a {kind} cannot be the last layer "
                                   "or have a shortcut")
            if c % P:
                raise CompileError(f"layer {li}: {kind} over {c} channels; the hardware "
                                   f"needs a multiple of {P}")
            if kind == "layernorm" and c > LN_MAX_C:
                raise CompileError(f"layer {li}: layernorm over {c} channels; at most "
                                   f"{LN_MAX_C}")
            if cover[src] is not None:
                raise CompileError(f"layer {li}: tensor {src} is only partly written")
            out.append(dict(kind=kind, kh=1, kw=1, s=1, p=0, oc=c, h=h, w=w, c=c,
                            oh=h, ow=w, src=src, add=None, relu=False,
                            causal=li in causal, rms=rms))
            shapes.append((h, w, c))
            cover.append(None)
            continue
        if kind in ("matmul", "transpose"):
            if li == len(specs) - 1:
                raise CompileError(f"layer {li}: the last layer cannot be a {kind}")
            if add is not None:
                raise CompileError(f"layer {li}: a {kind} cannot have a shortcut")
            g = (matmul_geometry(li, spec[1], src, shapes) if kind == "matmul"
                 else transpose_geometry(li, src, shapes[src]))
            for t in operands(g):
                if t != g.get("into") and cover[t] is not None:
                    raise CompileError(f"layer {li}: tensor {t} is only partly written")
            cov = None
            if kind == "matmul" and (g["c0"], g["oc"]) != (0, g["ctot"]):
                cov = set(range(g["c0"], g["c0"] + g["oc"]))
                if g["into"] is not None:
                    old = cover[g["into"]] or set(range(g["ctot"]))
                    if old & cov:
                        raise CompileError(f"layer {li}: channels {g['c0']}.. of tensor "
                                           f"{g['into']} are already written")
                    cov |= old
                if len(cov) == g["ctot"]:
                    cov = None
            out.append(g)
            shapes.append((g["oh"], g["ow"], g["ctot"] if kind == "matmul" else g["oc"]))
            cover.append(cov)
            continue
        if cover[src] is not None:
            raise CompileError(f"layer {li}: tensor {src} is only partly written")
        if kind == "fc":
            kh, kw, s, p, oc = h, w, 1, 0, spec[1]
        else:
            k = spec[1]
            kh, kw = k if isinstance(k, tuple) else (k, k)
            if kind == "pool":
                s, p, oc = spec[2], 0, c
            else:
                s, oc, p = spec[2], spec[3], (spec[4] if len(spec) > 4 else 0)
        oh, ow = (h + 2 * p - kh) // s + 1, (w + 2 * p - kw) // s + 1
        if oh < 1 or ow < 1:
            raise CompileError(f"layer {li}: {kh}x{kw} window does not fit "
                               f"a {h}x{w} input")
        if add is not None:
            if kind == "pool":
                raise CompileError(f"layer {li}: a shortcut cannot be added to a pooling layer")
            if not 0 <= add <= li or shapes[add] != (oh, ow, oc):
                raise CompileError(f"layer {li}: shortcut tensor {add} does not have the "
                                   f"output's shape {oh}x{ow}x{oc}")
        out.append(dict(kind=kind, kh=kh, kw=kw, s=s, p=p, oc=oc,
                        h=h, w=w, c=c, oh=oh, ow=ow, src=src, add=add, pos=li in pos,
                        relu=(kind != "pool" and li < len(specs) - 1 and li not in linear
                              and li not in act)))
        if li in act:
            out[-1]["act"] = act[li]
        if li in w4:
            out[-1]["w4"] = True
        if li in cache:
            kc, tmax = cache[li]
            if oh != 1 or ow > tmax or oc % P:
                raise CompileError(f"layer {li}: a KV cache layer needs a 1 x T input, "
                                   f"T <= {tmax}, and a multiple of {P} channels")
            out[-1].update(cache=kc, tmax=tmax)
            shapes.append((1, tmax, oc) if kc == "k" else (1, oc, tmax))
            cover.append(None)
            continue
        shapes.append((oh, ow, oc))
        cover.append(None)
    for li, g in enumerate(out):
        g["out_shape"] = shapes[li + 1]
        t = g.get("into")
        if t is not None and any(t in operands(h) for h in out[li + 1:]):
            raise CompileError(f"layer {li}: writes into tensor {t}, which is read later")
    out[0]["input_shape"] = shapes[0]
    if out[-1]["kind"] == "pool":
        raise CompileError("the last layer must produce logits, not a pooled map")
    if out[-1]["add"] is not None:
        raise CompileError("the last layer cannot have a shortcut")
    return out


def matmul_geometry(li, m, src, shapes):
    h, w, c = shapes[src]
    m = dict(m)
    b = m.pop("b")
    if not 0 <= b <= li:
        raise CompileError(f"layer {li}: reads tensor {b}, which does not exist yet")
    hb, wb, cb = shapes[b]
    g = dict(kind="matmul", kh=1, kw=1, s=1, p=0, h=h, w=w, c=c, oh=h, ow=w,
             src=src, add=None, relu=False, b=b, n=m.pop("n", c), a_off=m.pop("a_off", 0),
             b_off=m.pop("b_off", 0), b_pix0=m.pop("b_pix0", 0),
             alpha=float(m.pop("alpha", 1.0)), c0=m.pop("c0", 0), into=m.pop("into", None))
    g["oc"] = m.pop("b_npix", hb * wb - g["b_pix0"])
    g["ctot"] = m.pop("ctot", g["c0"] + g["oc"])
    if m:
        raise CompileError(f"layer {li}: unknown matmul fields {sorted(m)}")
    for name in ("n", "a_off", "b_off", "oc", "c0", "ctot"):
        if g[name] % P:
            raise CompileError(f"layer {li}: matmul {name} = {g[name]} is not a multiple of {P}")
    if g["n"] < P or g["a_off"] + g["n"] > c or g["b_off"] + g["n"] > cb:
        raise CompileError(f"layer {li}: matmul sums over channels outside its operands")
    if g["oc"] < P or g["b_pix0"] + g["oc"] > hb * wb or g["c0"] + g["oc"] > g["ctot"]:
        raise CompileError(f"layer {li}: matmul output channels out of range")
    if g["into"] is not None:
        if not 0 <= g["into"] <= li or shapes[g["into"]] != (h, w, g["ctot"]):
            raise CompileError(f"layer {li}: tensor {g['into']} to write into does not "
                               f"have the output's shape {h}x{w}x{g['ctot']}")
    return g


def transpose_geometry(li, src, shape):
    """(H, W, C) -> (1, C, H*W). The hardware runs it as a matmul of the
    identity (C pixels of C channels, generated, not stored) by the tensor,
    so its window is that of a 1 x C image of C channels."""
    h, w, c = shape
    if (h * w) % P or c > 255:
        raise CompileError(f"layer {li}: transpose needs a multiple of {P} pixels "
                           "and at most 255 channels")
    return dict(kind="transpose", kh=1, kw=1, s=1, p=0, oc=h * w, h=1, w=c, c=c,
                oh=1, ow=c, src=src, add=None, relu=False)


def operands(g):
    """The tensors a layer reads, or (`into`) writes in place."""
    return [t for t in (g["src"], g["add"], g.get("b"), g.get("into")) if t is not None]


def input_is_private(geo):
    """True if only layer 0 reads the network input, so its storage layout
    can be changed freely."""
    return operands(geo[0]) == [0] and all(0 not in operands(g) for g in geo[1:])


def im2col(x, g):
    """(N,H,W,C) -> (N,OH,OW,kh*kw*C), patch order (ky, kx, c), zero padded."""
    if g["p"]:
        x = np.pad(x, ((0, 0), (g["p"], g["p"]), (g["p"], g["p"]), (0, 0)))
    n, _, _, c = x.shape
    cols = np.empty((n, g["oh"], g["ow"], g["kh"], g["kw"], c), x.dtype)
    for ky in range(g["kh"]):
        for kx in range(g["kw"]):
            cols[:, :, :, ky, kx, :] = x[:, ky:ky + g["s"] * g["oh"]:g["s"],
                                         kx:kx + g["s"] * g["ow"]:g["s"], :]
    return cols.reshape(n, g["oh"], g["ow"], -1)


def pool_windows(a, g):
    """(N,H,W,C) -> (N,OH,OW,kh*kw,C): the values each pooled output sees."""
    n = len(a)
    return im2col(a, g).reshape(n, g["oh"], g["ow"], g["kh"] * g["kw"], g["c"])


def float_forward(geo, fparams, a):
    """Float reference: (N,H,W,C) inputs scaled to [0, 1] -> logits."""
    t = [a]
    for li, (g, fp) in enumerate(zip(geo, fparams)):
        x = t[g["src"]]
        if g["kind"] == "pool":
            t.append(pool_windows(x, g).max(3))
            continue
        if g["kind"] == "matmul":
            into = None if g["into"] is None else t[g["into"]]
            t.append(place(g["alpha"] * matmul_op(x, t[g["b"]], g), g, into))
            continue
        if g["kind"] == "transpose":
            t.append(transpose_op(x))
            continue
        if g["kind"] == "softmax":
            if g.get("causal"):
                x = np.where(causal_mask(x.shape, 0), -np.inf, x)
            e = np.exp(x - x.max(-1, keepdims=True))
            t.append(e / e.sum(-1, keepdims=True))
            continue
        if g["kind"] == "layernorm":
            if g.get("rms"):
                z = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
            else:
                z = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
            t.append(z * fp[0] + fp[1])
            continue
        z = im2col(x, g) @ fp[0].T + fp[1]
        if g["add"] is not None:
            z = z + t[g["add"]]
        if g.get("pos"):
            z = z + fp[2]
        z = np.maximum(z, 0) if g["relu"] else z
        if g.get("act"):
            z = ACTS[g["act"]](z)
        t.append(cache_write(z, g, None, 0) if g.get("cache") else z)
    return t[-1].reshape(len(a), -1)


def matmul_op(a, b, g):
    """sum_r a[.., a_off + r] * b[b_pix0 + j, b_off + r], without alpha."""
    a = a[..., g["a_off"]:g["a_off"] + g["n"]]
    b = b.reshape(len(b), -1, b.shape[-1])[:, g["b_pix0"]:g["b_pix0"] + g["oc"],
                                           g["b_off"]:g["b_off"] + g["n"]]
    return np.einsum("nyxr,njr->nyxj", a, b)


def place(z, g, into):
    """A matmul's outputs as channels c0.. of its (ctot-channel) tensor."""
    out = np.zeros(z.shape[:3] + (g["ctot"],), z.dtype) if into is None else into.copy()
    out[..., g["c0"]:g["c0"] + g["oc"]] = z
    return out


def causal_mask(shape, tpos):
    """(N,H,W,C) -> (H,W,C) bool: channel c of pixel r (row-major) is left
    out of a causal softmax if c > r + tpos."""
    _, h, w, c = shape
    r = np.arange(h * w).reshape(h, w, 1)
    return np.arange(c) > r + tpos


def cache_write(y, g, old, tpos):
    """A KV cache layer's result y (N,1,T,C) written into its cache tensor
    (`old`, or zeros) at token tpos."""
    n, _, t, c = y.shape
    if tpos + t > g["tmax"]:
        raise CompileError(f"tokens {tpos}..{tpos + t - 1} do not fit a KV cache "
                           f"of {g['tmax']}")
    if g["cache"] == "k":
        out = np.zeros((n, 1, g["tmax"], c), y.dtype) if old is None else old.copy()
        out[:, 0, tpos:tpos + t] = y[:, 0]
    else:
        out = np.zeros((n, 1, c, g["tmax"]), y.dtype) if old is None else old.copy()
        out[:, 0, :, tpos:tpos + t] = y[:, 0].transpose(0, 2, 1)
    return out


def softmax_int(x, q, tpos=None):
    """The hardware's softmax over the last axis of int8 x; causal if tpos
    is not None (masked channels: -128 for the maximum, e = 0)."""
    mask = None if tpos is None else causal_mask(x.shape, tpos)
    if mask is not None:
        x = np.where(mask, -128, x)
    d = x.max(-1, keepdims=True) - x
    t = (d * q["smk"]) >> q["smks"]
    n = t >> 5
    e = np.where(n >= 16, 0, EXP2[t & 31] >> np.minimum(n, 15))
    if mask is not None:
        e = np.where(mask, 0, e)
    r = (127 << SM_SHIFT) // e.sum(-1, keepdims=True)
    return (e * r + (1 << (SM_SHIFT - 1))) >> SM_SHIFT


def layernorm_z(x, rms=False):
    """The hardware's normalized x over the last axis of int8 x, times 256
    (before gamma and beta). RMSNorm: the same with the sum S1 taken as 0."""
    c = x.shape[-1]
    s1 = 0 * x[..., :1] if rms else x.sum(-1, keepdims=True)
    d = c * (x * x).sum(-1, keepdims=True) - s1 * s1
    def scale(dv):                       # (R, sh) of one row
        dv = int(dv)
        if dv == 0:
            return 0, 22
        q = math.isqrt(dv << 16)
        s = 24 - q.bit_length()
        return ((1 << 38) - 1) // (q << s), 22 - s
    rs = np.vectorize(scale, otypes=[np.int64, np.int64])(d)
    r, sh = rs
    return ((c * x - s1) * r + np.left_shift(1, sh - 1)) >> sh


def layernorm_int(x, q, rms=False):
    """The hardware's layernorm (or RMSNorm) over the last axis of int8 x."""
    return np.clip((layernorm_z(x, rms) * q["G"] + q["B"]) >> q["S"], -128, 127)


def transpose_op(x):
    n, h, w, c = x.shape
    return x.reshape(n, h * w, c).transpose(0, 2, 1).reshape(n, 1, c, h * w)


# ------------------------------------------------------------------ rewrites
def s2d_input(x, b=2):
    """Space-to-depth: (N,H,W,C) -> (N,H/b,W/b,b*b*C), channel (dy*b+dx)*C+c.
    A pure rearrangement of the input."""
    n, h, w, c = x.shape
    x = x.reshape(n, h // b, b, w // b, b, c).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(n, h // b, w // b, b * b * c)


def s2d_weights(w, kh, kw, c, b=2):
    """Kernel (oc, kh*kw*c) on the image -> (oc, kh/b*kw/b*b*b*c) on its
    space-to-depth form. Same numbers, reordered."""
    oc = len(w)
    w = w.reshape(oc, kh // b, b, kw // b, b, c).transpose(0, 1, 3, 2, 4, 5)
    return w.reshape(oc, -1)


def s2d_weights_inv(w, kh, kw, c, b=2):
    """Inverse of s2d_weights; kh, kw, c describe the kernel on the image."""
    oc = len(w)
    w = w.reshape(oc, kh // b, kw // b, b, b, c).transpose(0, 1, 3, 2, 4, 5)
    return w.reshape(oc, -1)


def rewrite_s2d(input_shape, specs, fparams):
    """If the first layer is an even-sized stride-2 convolution on a narrow
    input, store the input space-to-depth and halve the kernel. The arithmetic
    is identical, but a kxk window becomes (k/2)x(k/2) memory words instead of
    kxk. Returns (input_shape, specs, fparams, s2d) with s2d = 2 or None."""
    h, w, c = input_shape
    spec = specs[0]
    if spec[0] != "conv":
        return input_shape, specs, fparams, None
    k = spec[1]
    kh, kw = k if isinstance(k, tuple) else (k, k)
    pad = spec[4] if len(spec) > 4 else 0
    if not (spec[2] == 2 and pad == 0 and kh % 2 == 0 and kw % 2 == 0
            and h % 2 == 0 and w % 2 == 0 and 4 * c <= P):
        return input_shape, specs, fparams, None
    new_spec = ("conv", (kh // 2, kw // 2), 1, spec[3])
    new_w = s2d_weights(fparams[0][0], kh, kw, c)
    return ((h // 2, w // 2, 4 * c), [new_spec] + list(specs[1:]),
            [(new_w, fparams[0][1]) + tuple(fparams[0][2:])] + list(fparams[1:]), 2)


def rewrite_fc_input(input_shape, specs):
    """A network that starts with a fully-connected layer reads its input as
    one long pixel, so it is packed 8 values to a word instead of one."""
    if specs[0][0] != "fc":
        return input_shape, False
    h, w, c = input_shape
    return (1, 1, h * w * c), (h, w) != (1, 1)


def apply_overlap(geo):
    """Overlap packing for a first convolution with few input channels.

    Normally a pixel is one memory word however few channels it has, so a
    3-channel image wastes 5 of the 8 lanes. Here every input word holds its
    own pixel *and the next n-1 pixels of the row* (n = 8 // channels), so a
    kernel row of kw pixels is read as ceil(kw / n) words, n pixels apart,
    instead of kw words. The input is stored with its zero padding included,
    which removes the need to mask partially valid words.

    Only the memory layout changes: the same products are summed, so results
    are bit-identical. Marks geo[0] and returns True if it applies."""
    g = geo[0]
    n = P // g["c"]
    if g["kind"] != "conv" or n < 2 or -(-g["kw"] // n) >= g["kw"]:
        return False
    if not input_is_private(geo):
        return False
    if g["w"] + 2 * g["p"] > 255 or g["h"] + 2 * g["p"] > 255:
        return False
    g["ovl"] = n
    return True


def overlap_pack(a, g):
    """(N,H,W,C) -> (N,H',W',n*C): word x of a row holds pixels x .. x+n-1 of
    the zero-padded image (zeros past the right edge)."""
    n, p = g["ovl"], g["p"]
    a = np.pad(a, ((0, 0), (p, p), (p, p + n - 1), (0, 0)))
    w = a.shape[2] - (n - 1)
    return np.concatenate([a[:, :, j:j + w, :] for j in range(n)], 3)


def pad_conv_channels(input_shape, specs, fparams, links=None):
    """The hardware writes convolution outputs a whole word at a time, so
    their channel count is rounded up to a multiple of 8 with all-zero
    filters. The extra channels are always 0 and every consumer's weights for
    them are 0, so results do not change."""
    specs, fparams = list(specs), list(fparams)
    chans, extra = [input_shape[2]], [0]     # per tensor: channels, zero channels added
    for li, spec in enumerate(specs):
        src = links[li][0] if links else li
        c, ex = chans[src], extra[src]
        if spec[0] in ("softmax", "layernorm"):
            if ex:
                raise CompileError(f"layer {li}: {spec[0]} over a tensor whose channel "
                                   "count is not a multiple of 8")
            chans.append(c)
            extra.append(0)
            continue
        if spec[0] in ("matmul", "transpose"):
            b = spec[1]["b"] if spec[0] == "matmul" else src
            if ex or extra[b]:
                raise CompileError(f"layer {li}: a {spec[0]} operand has a channel count "
                                   "that is not a multiple of 8")
            if spec[0] == "matmul":
                m = spec[1]
                chans.append(m.get("ctot", m.get("c0", 0) + m.get("b_npix", 0)))
            else:
                chans.append(0)     # not read by a convolution in practice
            extra.append(0)
            continue
        if spec[0] == "pool":
            chans.append(c)
            extra.append(ex)
            continue
        w, b = fparams[li][:2]
        extra_p = tuple(fparams[li][2:])     # a per-pixel bias, if any
        if ex:                     # widen this layer's input to match
            oc = len(w)
            w = w.reshape(oc, -1, c - ex)
            w = np.concatenate([w, np.zeros((oc, w.shape[1], ex), w.dtype)], 2)
            w = w.reshape(oc, -1)
        oc = spec[1] if spec[0] == "fc" else spec[3]
        last = li == len(specs) - 1
        pad = 0
        if spec[0] == "conv" and not last and oc % P:
            pad = (-oc) % P
            w = np.concatenate([w, np.zeros((pad, w.shape[1]), w.dtype)])
            b = np.concatenate([b, np.zeros(pad, b.dtype)])
            extra_p = tuple(np.pad(e, [(0, 0)] * (e.ndim - 1) + [(0, pad)]) for e in extra_p)
            spec = spec[:3] + (oc + pad,) + spec[4:]
        specs[li], fparams[li] = spec, (w, b) + extra_p
        chans.append(oc + pad)
        extra.append(pad)
    return specs, fparams


# -------------------------------------------------------------- quantization
def int_layer(a, g, q, last, skip=None, b=None, into=None, tpos=0, old=None):
    """One layer of the integer reference model. `skip` is the shortcut
    tensor (int8) for a layer that has one; `b` and `into` are a matmul's
    other operand and the tensor it writes into; `tpos` the position of the
    first token and `old` a KV cache layer's tensor before it writes."""
    if g["kind"] == "pool":
        return pool_windows(a, g).max(3)
    if g["kind"] == "softmax":
        return softmax_int(a, q, tpos if g.get("causal") else None)
    if g["kind"] == "layernorm":
        return layernorm_int(a, q, g.get("rms", False))
    if g["kind"] == "matmul":
        acc = matmul_op(a, b, g) + q["b"]
    elif g["kind"] == "transpose":
        acc = transpose_op(a) + q["b"]
    else:
        acc = im2col(a, g) @ q["w"].T + q["b"]
    if np.abs(acc).max() >= 2**31:
        raise CompileError("accumulator overflows 32 bits")
    if last:
        return acc
    v = acc * q["M"]
    if skip is not None:
        v = v + np.left_shift(skip * q["K"], q["S"] - SKIP_SHIFT)
    y = np.clip((v + np.left_shift(1, q["S"] - 1)) >> q["S"], 0 if g["relu"] else -128, 127)
    if g.get("act"):
        y = q["act"][y & 255]
    if g.get("cache"):
        return cache_write(y, g, old, tpos)
    return place(y, g, into) if g["kind"] == "matmul" else y


def requant_factor(f, s_min=1):
    """Scalar f ~= M / 2^S with M in [2^14, 2^15] where possible, M < 2^16,
    and s_min <= S <= 40."""
    s = s_min
    while f * (1 << s) < (1 << 14) and s < 40:
        s += 1
    m = int(round(f * (1 << s)))
    if not 0 <= m < (1 << 16):
        raise CompileError(f"requantization factor {f:.3g} is too large for the hardware")
    return m, s


def quantize(geo, fparams, calib_a):
    """Post-training quantization, calibrated layer by layer on integer
    activations so the scales match what the hardware will actually see.
    `calib_a` is (N,H,W,C) int, 0..127. Hidden layers get one weight scale per
    output channel. The last layer keeps a single scale, because its raw sums
    are compared with each other. A layer with a shortcut also gets K, which
    brings the shortcut tensor to the layer's output scale."""
    t = [calib_a.astype(np.int64)]       # integer tensors
    scale = [1 / 127.0]                  # real value of one unit, per tensor
    qparams = []
    for li, (g, fp) in enumerate(zip(geo, fparams)):
        last = li == len(geo) - 1
        x, s_in = t[g["src"]], scale[g["src"]]
        if g["kind"] == "pool":
            qparams.append(None)
            t.append(int_layer(x, g, None, False))
            scale.append(s_in)
            continue
        if g["kind"] == "softmax":
            # (m - x) * s_in * log2(e) powers of two, in 32nds: K / 2^KS
            f = s_in * np.log2(np.e) * 32
            ks = 0
            while ks < 15 and f * (1 << (ks + 1)) < (1 << 16):
                ks += 1
            k = int(round(f * (1 << ks)))
            if not 0 < k < (1 << 16):
                raise CompileError(f"layer {li}: softmax input scale {s_in:.3g} is out of range")
            q = dict(smk=k, smks=ks, K=0)
            t.append(int_layer(x, g, q, False))
            scale.append(1 / 127.0)
            qparams.append(q)
            continue
        if g["kind"] == "layernorm":
            # the input scale cancels; z / 256 is the normalized value
            gamma, beta = fp
            real = layernorm_z(x, g.get("rms", False)) / 256.0 * gamma + beta
            s_out = np.percentile(np.abs(real), 99.9) / 127
            if s_out <= 0:
                raise CompileError(f"layer {li}: every activation is zero on the "
                                   "calibration data")
            c = g["c"]
            q = dict(G=np.zeros(c, np.int64), B=np.zeros(c, np.int64),
                     S=np.ones(c, np.int64), K=0)
            for ch in range(c):
                for sh in range(40, 0, -1):
                    gq = int(round(gamma[ch] / (256 * s_out) * (1 << sh)))
                    bq = int(round(beta[ch] / s_out * (1 << sh))) + (1 << (sh - 1))
                    if abs(gq) < (1 << 15) and abs(bq - (gq << 13)) < (1 << 31):
                        break
                else:
                    raise CompileError(f"layer {li}: layernorm gamma / beta of channel "
                                       f"{ch} are out of range")
                q["G"][ch], q["B"][ch], q["S"][ch] = gq, bq, sh
            t.append(layernorm_int(x, q))
            scale.append(s_out)
            qparams.append(q)
            continue
        if g["kind"] in ("matmul", "transpose"):
            oc = g["oc"]
            q = dict(w=None, b=np.zeros(oc, np.int64), M=np.full(oc, 1 << SKIP_SHIFT),
                     S=np.full(oc, SKIP_SHIFT), K=0)
            s_out = s_in                    # a transpose is exact
            b = into = None
            if g["kind"] == "matmul":
                b = t[g["b"]]
                into = None if g["into"] is None else t[g["into"]]
                f = g["alpha"] * s_in * scale[g["b"]]
                if into is not None:        # the heads share one scale
                    s_out = scale[g["into"]]
                else:
                    s_out = np.percentile(np.abs(matmul_op(x, b, g) * f), 99.9) / 127
                    if s_out <= 0:
                        raise CompileError(f"layer {li}: every activation is zero on the "
                                           "calibration data")
                m, sh = requant_factor(f / s_out)
                q["M"][:], q["S"][:] = m, sh
            t.append(int_layer(x, g, q, False, None, b, into))
            scale.append(s_out)
            qparams.append(q)
            continue
        w, b = fp[:2]
        oc = g["oc"]
        wmax = 7 if g.get("w4") else 127         # 4-bit weights: -8..7
        if last:
            s_w = np.full(oc, np.abs(w).max() / wmax)
        else:
            s_w = np.maximum(np.abs(w).max(1), 1e-12) / wmax
        q = dict(w=np.clip(np.round(w / s_w[:, None]), -wmax - 1, wmax).astype(np.int64),
                 b=np.round(b / (s_w * s_in)).astype(np.int64),
                 M=np.zeros(oc, np.int64), S=np.ones(oc, np.int64), K=0)
        if last:
            q["out_scale"] = float(s_w[0] * s_in)     # real value of one unit of a logit
            qparams.append(q)
            break
        skip = None if g["add"] is None else t[g["add"]]
        s_skip = None if skip is None else scale[g["add"]]
        if g.get("pos"):
            # the per-pixel bias, an int8 constant tensor with its own scale
            s_skip = max(np.abs(fp[2]).max(), 1e-12) / 127
            q["pos"] = np.round(fp[2] / s_skip).astype(np.int64)
            skip = q["pos"][None]
        real = (im2col(x, g) @ q["w"].T + q["b"]) * (s_w * s_in)
        if skip is not None:
            real = real + skip * s_skip
        s_out = np.percentile(np.maximum(real, 0) if g["relu"] else np.abs(real), 99.9) / 127
        if s_out <= 0:
            raise CompileError(f"layer {li}: every activation is zero on the "
                               "calibration data")
        s_pre = s_out
        if g.get("act"):
            # the table: the int8 linear result at scale s_pre -> the
            # activation at the output scale
            f = ACTS[g["act"]]
            s_out = np.percentile(np.abs(f(real)), 99.9) / 127
            if s_out <= 0:
                raise CompileError(f"layer {li}: every activation is zero on the "
                                   "calibration data")
            v = np.arange(256)
            v = np.where(v > 127, v - 256, v)            # indexed by the byte
            q["act"] = np.clip(np.round(f(v * s_pre) / s_out), -128, 127).astype(np.int64)
        for c in range(oc):
            q["M"][c], q["S"][c] = requant_factor(s_w[c] * s_in / s_pre,
                                                  SKIP_SHIFT if skip is not None else 1)
        if skip is not None:
            q["K"] = int(round(s_skip / s_pre * (1 << SKIP_SHIFT)))
            if not 0 < q["K"] < (1 << 16):
                raise CompileError(f"layer {li}: shortcut scale ratio is out of range")
        t.append(int_layer(x, g, q, False, skip))
        scale.append(s_out)
        qparams.append(q)
    return qparams


def golden(geo, qparams, a, tokpos=None, state=None):
    """Integer-only reference; mirrors the RTL datapath bit for bit.
    `tokpos` gives each input's tok_pos (default 0). A network with a KV
    cache runs its inputs one after another, like the hardware, each seeing
    the caches as the one before left them; `state` ({layer: tensor}) holds
    them, zeros if not given, and is updated in place."""
    if any(g.get("cache") for g in geo) or tokpos is not None:
        state = {} if state is None else state
        tokpos = np.zeros(len(a), np.int64) if tokpos is None else np.asarray(tokpos)
        logits = np.concatenate([_golden_run(geo, qparams, a[i:i + 1], int(tokpos[i]), state)
                                 for i in range(len(a))]) if len(a) else np.zeros((0, 1))
    else:
        logits = _golden_run(geo, qparams, a, 0, {})
    return logits, logits.argmax(1)


def _golden_run(geo, qparams, a, tpos, state):
    t = [a.astype(np.int64)]
    for li, (g, q) in enumerate(zip(geo, qparams)):
        skip = None if g["add"] is None else t[g["add"]]
        if g.get("pos"):
            skip = q["pos"][None]
        b = None if g.get("b") is None else t[g["b"]]
        into = None if g.get("into") is None else t[g["into"]]
        t.append(int_layer(t[g["src"]], g, q, li == len(geo) - 1, skip, b, into,
                           tpos, state.get(li)))
        if g.get("cache"):
            state[li] = t[-1]
    return t[-1].reshape(len(a), -1)


# -------------------------------------------------------------------- export
def pad_c(a):
    """Zero-pad the last (channel) axis to a multiple of P."""
    pad = (-a.shape[-1]) % P
    return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad)])


def pack_words(a):
    """int array (rows, n) with n % P == 0 -> flat array of P-byte words
    (uint64 for P = 8, Python ints in an object array when wider)."""
    a = (a.astype(np.int64) & 0xFF).reshape(-1, P).astype(np.uint64)
    if P <= 8:
        shifts = np.arange(P, dtype=np.uint64) * np.uint64(8)
        return (a << shifts).sum(-1, dtype=np.uint64)
    out = np.zeros(len(a), object)
    for k in range(P):
        out += a[:, k].astype(object) << (8 * k)
    return out


def pack_nibbles(words):
    """P-byte words of int8 values in -8..7 -> half as many words (rounded
    up), lane k of word j = word 2j's lane k in the low nibble and word
    2j + 1's in the high nibble."""
    words = [int(v) for v in words] + [0] * (len(words) % 2)
    out = []
    for lo, hi in zip(words[0::2], words[1::2]):
        v = 0
        for k in range(P):
            v |= ((((lo >> 8 * k) & 0xF) | (((hi >> 8 * k) & 0xF) << 4)) << 8 * k)
        out.append(v)
    return np.array(out, np.uint64 if P <= 8 else object)


def write_hex(path, values, digits):
    with open(path, "w") as f:
        for v in values:
            f.write(f"{int(v) & ((1 << (4 * digits)) - 1):0{digits}x}\n")


# Layer descriptor, LSB first. Keep in sync with rtl/nn_accel.sv.
CFG_FIELDS = [("kw", 4), ("kh", 4), ("rd_words", 12), ("pix_step", 12),
              ("row_step", 12), ("step_x", 12), ("step_y", 12), ("causal", 1),
              ("org", 12), ("kv", 1), ("kvt", 1), ("rms", 1), ("act", 1),
              ("act_sel", 3),
              ("in_w", 8), ("in_h", 8), ("pad", 4), ("stride", 4),
              ("out_w", 8), ("out_h", 8), ("out_ch", 12), ("w_base", 20),
              ("b_base", 12), ("pool", 1), ("last", 1),
              ("src_buf", 2), ("dst_buf", 2), ("skip_buf", 2), ("skip_en", 1),
              ("skip_mult", 16), ("lin", 1), ("wsrc_en", 1), ("wsrc_buf", 2),
              ("w_cstride", 12), ("eye", 1), ("dst_base", 12), ("dst_pstride", 12),
              ("skip_base", 12), ("smax", 1), ("sm_shift", 4),
              ("ln", 1), ("w4", 1)]
CFG_BITS = 320
OPTIONAL_FIELDS = {"causal", "kv", "kvt", "rms", "act", "act_sel", "w4"}  # 0 unless given
ORG_MASK = (1 << 12) - 1   # org and step_y: addresses, modulo 2^12 (A_AW <= 12)


def cfg_word(layer, **fields):
    word, pos = 0, 0
    for name, width in CFG_FIELDS:
        value = fields.pop(name, 0) if name in OPTIONAL_FIELDS else fields.pop(name)
        if not 0 <= value < (1 << width):
            raise CompileError(f"layer {layer}: {name} = {value} does not fit "
                               f"in {width} bits")
        word |= value << pos
        pos += width
    assert not fields and pos <= CFG_BITS
    return word


def cfg_field(word, name):
    """One field of a layer descriptor built by cfg_word."""
    pos = 0
    for n, width in CFG_FIELDS:
        if n == name:
            return (word >> pos) & ((1 << width) - 1)
        pos += width
    raise KeyError(name)


def weight_segments(cfg, n_weights):
    """(first word, word count) of each layer's weights. A layer's weights
    run up to the next w_base in the weight memory; pooling layers have none,
    nor do layers whose w operand is an activation (their w_base is an
    address in a buffer). A design that holds one layer's weights at a time
    (the FPGA wrapper with the weights in SDRAM) loads these before the layer
    runs."""
    segs = []
    for i, c in enumerate(cfg):
        base = cfg_field(c, "w_base")
        if cfg_field(c, "wsrc_en"):
            segs.append((base, 0))
            continue
        nxt = next((cfg_field(d, "w_base") for d in cfg[i + 1:]
                    if not cfg_field(d, "wsrc_en")), n_weights)
        segs.append((base, nxt - base))
    return segs


def compile_program(geo, qparams):
    """Turn the network into the accelerator's memory images.

    The read pointer visits `rd_words` words of each window pixel, then moves
    `pix_step` to the next pixel, or `row_step` to the next kernel row. A
    convolution reads every word of a pixel; pooling reads one word per pixel
    and is repeated for each word of the output pixel. `org` is the address of
    the first window's first word, which is negative (two's complement) when
    the layer is padded; out-of-image words are zeroed by the hardware.
    A matmul is a 1x1 convolution whose kernels are pixels of another stored
    tensor (`wsrc_en`); a transpose is one whose input is the identity
    (`eye`)."""
    weights, params, cfg = [], [], []
    n_w = n_p = 0
    loc = allocate(geo)
    words = tensor_words(geo)
    consts = const_layers(geo)

    def cw_of(t):                              # words per pixel of tensor t
        if t == 0 and geo[0].get("ovl"):
            return 1
        h, w, _ = geo[0]["input_shape"] if t == 0 else geo[t - 1]["out_shape"]
        return words[t] // (h * w)

    for li, (g, q) in enumerate(zip(geo, qparams)):
        last = li == len(geo) - 1
        cw = -(-g["c"] // P)                   # words per input pixel
        has_skip = g["add"] is not None or g.get("pos", False)
        sbuf, sbase = loc[g["src"]]
        dbuf, dbase = (0, 0) if last else loc[li + 1]
        skloc = (loc[consts.index(li) + len(geo) + 1] if g.get("pos")
                 else loc[g["add"]] if has_skip else (0, 0))
        common = dict(step_x=g["s"] * cw, step_y=(g["s"] * g["w"] * cw) & ORG_MASK,
                      out_w=g["ow"], out_h=g["oh"], w_base=n_w, b_base=n_p,
                      last=int(last), src_buf=sbuf, dst_buf=dbuf,
                      skip_buf=skloc[0], skip_base=skloc[1],
                      skip_en=int(has_skip), skip_mult=q["K"] if has_skip else 0,
                      lin=int(g["kind"] != "pool" and not last and not g["relu"]),
                      wsrc_en=0, wsrc_buf=0, w_cstride=0, eye=0, smax=0, sm_shift=0, ln=0,
                      dst_base=dbase, dst_pstride=0 if last else cw_of(li + 1))
        if g["kind"] == "pool":
            cfg.append(cfg_word(
                li, kw=g["kw"], kh=g["kh"], rd_words=1, pix_step=cw,
                row_step=(g["w"] - g["kw"] + 1) * cw, org=sbase,
                in_w=g["w"], in_h=g["h"], pad=0, stride=g["s"],
                out_ch=cw, pool=1, **common))
            continue
        if g["kind"] == "softmax":
            # rows are contiguous: row r starts at org + r * step_x
            common.update(smax=1, sm_shift=q["smks"], skip_mult=q["smk"],
                          causal=int(g.get("causal", False)))
            cfg.append(cfg_word(li, kw=1, kh=1, rd_words=cw, pix_step=1, row_step=1,
                                org=sbase, in_w=g["w"], in_h=g["h"], pad=0, stride=1,
                                out_ch=g["c"], pool=0, **common))
            continue
        if g["kind"] == "layernorm":
            # like softmax; G, B and S per channel in the parameter words
            common.update(ln=1, rms=int(g.get("rms", False)))
            cfg.append(cfg_word(li, kw=1, kh=1, rd_words=cw, pix_step=1, row_step=1,
                                org=sbase, in_w=g["w"], in_h=g["h"], pad=0, stride=1,
                                out_ch=g["c"], pool=0, **common))
            params.append(((q["B"] - (q["G"] << 13)) & 0xFFFFFFFF)
                          | ((q["G"] + (1 << 15)) << 32) | (q["S"] << 48))
            n_p += g["c"]
            continue
        if g["kind"] in ("matmul", "transpose"):
            if g["kind"] == "matmul":
                bt = g["b"]
                window = dict(rd_words=g["n"] // P, org=sbase + g["a_off"] // P,
                              in_w=g["w"], in_h=g["h"])
                common.update(dst_base=dbase + g["c0"] // P,
                              w_base=loc[bt][1] + g["b_pix0"] * cw_of(bt) + g["b_off"] // P)
            else:
                bt = g["src"]
                window = dict(rd_words=cw, org=0, in_w=g["w"], in_h=1)
                common.update(eye=1, w_base=loc[bt][1])
            common.update(wsrc_en=1, wsrc_buf=loc[bt][0], w_cstride=cw_of(bt))
            cfg.append(cfg_word(li, kw=1, kh=1, pix_step=1, row_step=1, pad=0, stride=1,
                                out_ch=g["oc"], pool=0, **window, **common))
            params.append((q["b"] & 0xFFFFFFFF) | (q["M"] << 32) | (q["S"] << 48))
            n_p += g["oc"]
            continue
        w = q["w"].reshape(g["oc"], g["kh"], g["kw"], g["c"])
        if g["kind"] == "conv" and g["oc"] % P and not last:
            # the next layer reads whole words per pixel
            raise CompileError(f"layer {li}: convolution has {g['oc']} output "
                               f"channels; the hardware needs a multiple of {P} "
                               "(pad_conv_channels does this)")
        if g.get("ovl"):
            # overlap-packed input: one word per position, n pixels in it;
            # a kernel row is kwp words read n positions apart
            n = g["ovl"]
            wp, hp = g["w"] + 2 * g["p"], g["h"] + 2 * g["p"]
            kwp = -(-g["kw"] // n)
            window = dict(kw=kwp, kh=g["kh"], rd_words=1, pix_step=n,
                          row_step=wp - (kwp - 1) * n, org=sbase,
                          in_w=wp, in_h=hp, pad=0, stride=g["s"])
            common.update(step_x=g["s"], step_y=g["s"] * wp)
            w = np.pad(w, ((0, 0), (0, 0), (0, kwp * n - g["kw"]), (0, 0)))
            w = w.reshape(g["oc"], g["kh"], kwp, n * g["c"])
        elif g["kind"] == "fc":
            # one "pixel" that is the whole input
            window = dict(kw=1, kh=1, rd_words=g["h"] * g["w"] * cw, pix_step=1,
                          row_step=1, org=sbase, in_w=1, in_h=1, pad=0, stride=1)
        else:
            window = dict(kw=g["kw"], kh=g["kh"], rd_words=cw, pix_step=1,
                          row_step=(g["w"] - g["kw"]) * cw + 1,
                          org=(sbase - (g["p"] * g["w"] + g["p"]) * cw) & ORG_MASK,
                          in_w=g["w"], in_h=g["h"], pad=g["p"], stride=g["s"])
        w_words = pack_words(pad_c(w).reshape(g["oc"], -1))
        common.update(w_cstride=len(w_words) // g["oc"])
        if g.get("w4"):
            # two weights a byte: word j holds words 2j (low nibbles) and
            # 2j + 1 (high nibbles) of the 8-bit layout; the hardware's
            # pointer counts half words, so w_cstride is unchanged
            w_words = pack_nibbles(w_words)
            common.update(w4=1)
        if g.get("cache"):
            common.update(kv=int(g["cache"] == "k"), kvt=int(g["cache"] == "vt"))
        if g.get("act"):
            common.update(act=1, act_sel=act_layers(geo).index(li))
        cfg.append(cfg_word(li, out_ch=g["oc"], pool=0, **window, **common))
        weights.append(w_words)
        # per-output parameter word: bias, multiplier M, shift S
        params.append((q["b"] & 0xFFFFFFFF) | (q["M"] << 32) | (q["S"] << 48))
        n_w += len(w_words)
        n_p += g["oc"]
    weights = np.concatenate(weights) if weights else np.zeros(0, np.uint64)
    return weights, np.concatenate(params), cfg


def tensor_words(geo):
    """Memory words of every tensor: the input, then each layer's output."""
    h, w, c = geo[0]["input_shape"]
    words = [h * w * -(-c // P)]
    if geo[0].get("ovl"):      # stored with its padding, one word per position
        words[0] = (geo[0]["h"] + 2 * geo[0]["p"]) * (geo[0]["w"] + 2 * geo[0]["p"])
    return words + [g["out_shape"][0] * g["out_shape"][1] * -(-g["out_shape"][2] // P)
                    for g in geo]


def const_layers(geo):
    """The layers with a per-pixel bias, in order: constant tensor j is the
    one of layer const_layers(geo)[j], tensor number len(geo) + 1 + j."""
    return [li for li, g in enumerate(geo) if g.get("pos")]


def act_layers(geo):
    """The layers with an activation table, in order: table j is layer
    act_layers(geo)[j]'s."""
    return [li for li, g in enumerate(geo) if g.get("act")]


def act_table_bytes(geo, qparams):
    """The activation tables, 256 bytes each, as the hardware stores them."""
    return np.concatenate([qparams[li]["act"] & 255 for li in act_layers(geo)]
                          or [np.zeros(0, np.int64)])


def cache_tensors(geo):
    """The KV cache tensors (outputs of the cache layers), in order."""
    return [li + 1 for li, g in enumerate(geo) if g.get("cache")]


def stored_words(geo):
    """tensor_words, then the words of each constant tensor."""
    return tensor_words(geo) + [geo[li]["oh"] * geo[li]["ow"] * -(-geo[li]["oc"] // P)
                                for li in const_layers(geo)]


def allocate(geo):
    """Place every stored tensor in one of the N_BUF activation buffers, at
    some address. The input is in buffer 0 at address 0. Constraints: tensors
    alive at the same time do not overlap, and the tensors one layer reads
    and writes (source, shortcut, matmul operand, output) are in different
    buffers, because each buffer is one single-port memory. A matmul with
    `into` writes into that tensor's storage. Among the places that fit, the
    one with the lowest end address wins, then the lowest buffer, so a plain
    chain alternates between buffers 0 and 1. Constant tensors are placed
    first, after the input, and kept for the whole run (they are preloaded
    once, not written per inference). Returns (buffer, address) per tensor,
    None for the logits, then per constant tensor."""
    n = len(geo)
    words = stored_words(geo)
    consts = const_layers(geo)
    root = list(range(len(words)))
    for li, g in enumerate(geo):
        if g.get("into") is not None:
            root[li + 1] = root[g["into"]]
    life = {}                                  # root -> (first, last) layer

    def touch(t, li):
        r = root[t]
        lo, hi = life.get(r, (li, li))
        life[r] = (min(lo, li), max(hi, li))
    touch(0, -1)
    for j in range(len(consts)):
        life[n + 1 + j] = (-1, n)
    for t in cache_tensors(geo):            # kept from one inference to the next
        life[t] = (-1, n)
    conflict = {}
    for li, g in enumerate(geo):
        reads = [t for t in (g["src"], g["add"], g.get("b")) if t is not None]
        if g.get("pos"):
            reads.append(n + 1 + consts.index(li))
        for t in operands(g):
            touch(t, li)
        ops = [root[t] for t in reads]
        if li < n - 1:
            touch(li + 1, li)
            ops.append(root[li + 1])
        if len(set(ops)) < len(ops):
            raise CompileError(f"layer {li}: uses one stored tensor in two roles at once; "
                               "each buffer has one port")
        for r in ops:
            conflict.setdefault(r, set()).update(o for o in ops if o != r)
    place = {0: (0, 0)}
    caches = cache_tensors(geo)
    for t in (list(range(n + 1, len(words))) + caches
              + [t for t in range(1, n) if t not in caches]):
        if root[t] != t:
            continue
        lo, hi = life[t]
        forbidden = {place[o][0] for o in conflict.get(t, ()) if o in place}
        best = None
        for b in range(N_BUF):
            if b in forbidden:
                continue
            used = sorted((place[o][1], place[o][1] + words[o]) for o in place
                          if place[o][0] == b and life[o][0] <= hi and lo <= life[o][1])
            base = 0
            for s0, e0 in used:
                if base + words[t] <= s0:
                    break
                base = max(base, e0)
            if best is None or (base + words[t], b) < (best[1] + words[t], best[0]):
                best = (b, base)
        if best is None:
            what = (f"layer {consts[t - n - 1]}: no activation buffer is free for its "
                    "per-pixel bias" if t > n else
                    f"layer {t - 1}: no activation buffer is free for its output")
            raise CompileError(what)
        place[t] = best
    return ([place[root[t]] for t in range(n)] + [None]
            + [place[t] for t in range(n + 1, len(words))])


def allocate_buffers(geo):
    """The buffer of each tensor (see `allocate`)."""
    return [None if p is None else p[0] for p in allocate(geo)]


def requirements(geo, weights, params):
    """What the network needs from the hardware."""
    words = stored_words(geo)
    loc = allocate(geo)
    sizes = [1] * N_BUF
    for t, p in enumerate(loc):
        if p is not None:
            sizes[p[0]] = max(sizes[p[0]], p[1] + words[t])
    return dict(layers=len(geo), weight_words=max(1, len(weights)), param_words=len(params),
                act_words=max(sizes), bufa_words=sizes[0], bufb_words=sizes[1],
                bufc_words=sizes[2], bufd_words=sizes[3], in_words=words[0],
                n_out=geo[-1]["oh"] * geo[-1]["ow"] * geo[-1]["oc"])


def check_limits(req, limits=LIMITS):
    """Raise CompileError, naming every limit the network exceeds."""
    problems = []
    if req["layers"] > limits["MAX_LAYERS"]:
        problems.append(f"{req['layers']} layers, the layer table holds {limits['MAX_LAYERS']}")
    for what, key, aw in [("weight words", "weight_words", "W_AW"),
                          ("activation words in one buffer", "act_words", "A_AW"),
                          ("parameter words", "param_words", "B_AW")]:
        if req[key] > (1 << limits[aw]):
            need = int(np.ceil(np.log2(req[key])))
            problems.append(f"{req[key]} {what}, {aw}={limits[aw]} holds "
                            f"{1 << limits[aw]} (needs {aw}={need})")
    if limits["A_AW"] > 12:
        problems.append(f"A_AW={limits['A_AW']}, the layer descriptor's addresses have 12 bits")
    if req["n_out"] > limits["MAX_OUT"]:
        problems.append(f"{req['n_out']} outputs, the testbench handles {limits['MAX_OUT']}")
    if problems:
        raise CompileError("network does not fit the accelerator as configured:\n  "
                           + "\n  ".join(problems))


def write_net_params(out, req):
    """Verilog header describing the network, for a design built around it
    (fpga/tangnano20k/top.sv). Paths are relative to the repo root when the
    output directory is inside it."""
    out = Path(out)
    try:
        rel = out.resolve().relative_to(Path(__file__).resolve().parent.parent)
    except ValueError:
        rel = out.resolve()

    def aw(n):
        return max(1, int(np.ceil(np.log2(n))))
    lines = [
        "// Generated by the suanpan compiler. Do not edit.",
        f"localparam int NET_LAYERS   = {req['layers']};",
        f"localparam int NET_LANES    = {P};",
        f"localparam int NET_IN_WORDS = {req['in_words']};",
        f"localparam int NET_N_OUT    = {req['n_out']};",
        f"localparam int NET_W_WORDS  = {req['weight_words']};",
        f"localparam int NET_P_WORDS  = {req['param_words']};",
        f"localparam int NET_A_WORDS  = {req['bufa_words']};",
        f"localparam int NET_B_WORDS  = {req['bufb_words']};",
        f"localparam int NET_C_WORDS  = {req['bufc_words']};",
        f"localparam int NET_D_WORDS  = {req['bufd_words']};",
        f"localparam int NET_W_AW     = {aw(req['weight_words'])};",
        f"localparam int NET_P_AW     = {aw(req['param_words'])};",
        f"localparam int NET_A_AW     = {aw(req['act_words'])};",
        # the largest one layer's weights: the weight cache when the weights
        # live off chip
        f"localparam int NET_WC_WORDS = {req['wseg_max']};",
        f"localparam int NET_WC_AW    = {aw(req['wseg_max'])};",
        f'localparam     NET_DIR      = "{rel.as_posix()}";',
    ] + [f'localparam     NET_{n.upper()}_FILE = "{(rel / (n + ".hex")).as_posix()}";'
         for n in ("weights", "params", "cfg", "demo_image", "wseg", "act")
    ] + [f"localparam int NET_ACT_TABLES = {req.get('act_tables', 0)};"] + [f'localparam     NET_BUF{k.upper()}_FILE = '
         + (f'"{(rel / f"buf{k}.hex").as_posix()}";' if req.get("const_mask", 0) >> i & 1
            else '"";')
         for i, k in enumerate("abcd")]
    (out / "net_params.vh").write_text("\n".join(lines) + "\n")


def cycles(geo):
    """Clock cycles of multiply-accumulate / pooling per inference: one per
    memory word read."""
    total = 0
    for g in geo:
        cw = -(-g["c"] // P)
        outs = g["oh"] * g["ow"]
        if g["kind"] == "pool":
            total += outs * cw * g["kh"] * g["kw"]
        elif g["kind"] == "matmul":
            total += outs * g["oc"] * g["n"] // P
        elif g["kind"] == "softmax":
            # max: a word a cycle; sum and output: a byte a cycle; divider
            total += outs * (cw + 2 * g["c"] + 54)
        elif g["kind"] == "layernorm":
            # statistics and output: a byte a cycle; square root, divider
            total += outs * (2 * g["c"] + 110)
        elif g.get("ovl"):
            total += outs * g["oc"] * g["kh"] * -(-g["kw"] // g["ovl"])
        else:
            total += outs * g["oc"] * g["kh"] * g["kw"] * cw
    return total


def const_images(geo, qparams):
    """The constant tensors, and the KV caches (zeros), as preloaded buffer
    contents: per buffer, a list of (address, words)."""
    loc = allocate(geo)
    words = tensor_words(geo)
    images = [[] for _ in range(N_BUF)]
    for j, li in enumerate(const_layers(geo)):
        buf, base = loc[len(geo) + 1 + j]
        words_j = pack_words(pad_c(qparams[li]["pos"]).reshape(-1, P))
        images[buf].append((base, words_j))
    for t in cache_tensors(geo):
        buf, base = loc[t]
        images[buf].append((base, np.zeros(words[t], np.uint64)))
    return images


def export(out, geo, qparams, test_a, labels=None, limits=LIMITS, tokpos=None):
    """Write every file the RTL testbench and the FPGA build read.
    `test_a` is (N,H,W,C) int 0..127, already in the network's input layout
    (overlap packing, if geo[0] is marked for it, is applied here). `tokpos`
    is each input's tok_pos, for a network with a KV cache or causal
    softmax; the inputs run in order."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    logits, pred = golden(geo, qparams, test_a, tokpos)
    weights, params, cfg = compile_program(geo, qparams)
    req = requirements(geo, weights, params)
    check_limits(req, limits)
    n = len(test_a)
    stored = overlap_pack(test_a, geo[0]) if geo[0].get("ovl") else test_a
    images = pad_c(stored).reshape(n, -1)
    assert images.shape[1] // P == req["in_words"]
    write_hex(out / "weights.hex", weights, 2 * P)
    write_hex(out / "params.hex", params, 14)
    write_hex(out / "cfg.hex", cfg, CFG_BITS // 4)
    # constant tensors, preloaded into the buffers: one file per buffer that
    # holds any, its bit set in the last meta word
    cmask = 0
    for k, parts in enumerate(const_images(geo, qparams)):
        path = out / f"buf{'abcd'[k]}.hex"
        # the same in half words for a buffer the FPGA build stores that way
        # (sram_sp's SPLIT): the low halves, then from its depth on the high
        # ones
        split = out / f"buf{'abcd'[k]}.hex.split"
        depth = req[f"buf{'abcd'[k]}_words"]
        if not parts:
            path.unlink(missing_ok=True)
            split.unlink(missing_ok=True)
            continue
        cmask |= 1 << k
        lines, halves = [], []
        for base, words in parts:
            lines.append(f"@{base:x}")
            lines += [f"{int(w):0{2 * P}x}" for w in words]
            halves.append(f"@{base:x}")
            halves += [f"{int(w) & ((1 << 4 * P) - 1):0{P}x}" for w in words]
            halves.append(f"@{depth + base:x}")
            halves += [f"{int(w) >> 4 * P:0{P}x}" for w in words]
        path.write_text("\n".join(lines) + "\n")
        split.write_text("\n".join(halves) + "\n")
    write_hex(out / "meta.hex", [req["in_words"], len(cfg), logits.shape[1], cmask, P], 8)
    write_hex(out / "images.hex", pack_words(images), 2 * P)
    write_hex(out / "labels.hex", labels if labels is not None else pred, 2)
    # the activation tables (one of zeros if there are none, for the testbench)
    tables = act_table_bytes(geo, qparams)
    write_hex(out / "act.hex", tables if len(tables) else np.zeros(256, np.int64), 2)
    write_hex(out / "tokpos.hex", np.zeros(len(test_a), np.int64) if tokpos is None
              else np.asarray(tokpos), 3)
    write_hex(out / "golden_class.hex", pred, 3)
    write_hex(out / "golden_logits.hex", logits.reshape(-1), 8)
    # test image 0 as input words, for the FPGA demo ROM
    write_hex(out / "demo_image.hex", pack_words(images[:1]), 2 * P)
    # per-layer weight segments, {first word [39:20], word count [19:0]}
    segs = weight_segments(cfg, len(weights))
    write_hex(out / "wseg.hex", [(b << 20) | c for b, c in segs], 10)
    req = dict(req, wseg_max=max(1, max(c for _, c in segs)), const_mask=cmask,
               act_tables=len(act_layers(geo)))
    write_net_params(out, req)
    return dict(req, logits=logits, pred=pred, mac_cycles=cycles(geo))
