"""ONNX front end and back end for the suanpan compiler.

from_onnx reads a model exported by PyTorch, TensorFlow, etc. into the
compiler's own description (see nnc.py). to_onnx writes one back out, which
is how the compiler is tested against itself.

Supported graph: a chain, optionally with residual connections, of
    Conv            2-D, group 1, no dilation, same padding on every side
    BatchNormalization   directly after a Conv; folded into it
    Relu            after a hidden Conv / Gemm (before or after a MaxPool); a
                    hidden layer without one is linear and its output signed
    MaxPool         no padding, floor rounding
    Add             a residual connection: Conv -> [BatchNormalization] -> Add
                    [-> Relu], where the other input of Add is an earlier
                    stored tensor (an identity shortcut)
    Flatten / Reshape    before the first Gemm
    Gemm, or MatMul followed by Add
    Dropout, Identity, and a final Softmax / LogSoftmax are ignored
and, for transformers, tokens (N, H*W, C), one per pixel of a convolution's
output, as x.flatten(2).transpose(1, 2) gives them (Reshape, Transpose):
    Add             of a constant (1, H*W, C) right after the convolution: a
                    position embedding (a per-pixel bias)
    MatMul + Add    with constant weights: a 1x1 convolution (nn.Linear)
    LayerNormalization   over the channels (epsilon is ignored)
    Slice           of channels, constant bounds, step 1 (one head of Q, K, V)
    MatMul          of two token tensors: Q.K^T (K's slice transposed) or A.V
                    (V is transposed by a layer of its own, once)
    Mul / Div       of such a product by a constant scalar (the 1/sqrt(d) scale)
    Softmax         over the channels (the last axis)
    Concat          of products along the channels (the heads), each read
                    nowhere else: they are written into one tensor
    Flatten         of tokens before the classifier, in (token, channel) order
    RMSNorm         written x / sqrt(mean(x * x, -1) + eps) [* g] (Mul, ReduceMean,
                    Add, Sqrt, Div); epsilon is ignored, like LayerNorm's
    Mul / Add       of a constant per channel after a norm: its gain / offset
    Sigmoid, Tanh   after a Conv / Gemm / MatMul: an activation table
    Mul             x * Sigmoid(x) after one: SiLU, also a table
    Add             of a constant causal mask (0 on and below the diagonal,
                    -inf above) to scores: a causal softmax. The model is then
                    a decoder (see from_onnx)
A model may also take tokens directly: input (N, T, C) is T tokens of C
channels.
Shape arithmetic on constants (Shape, Gather, Concat, Unsqueeze, ...) is
evaluated at import time. The model must take images scaled to [0, 1] with no
other normalisation, and its last layer must produce the logits.
"""
import numpy as np

from nnc import CompileError, geometry


def to_onnx(path, input_shape, specs, fparams, linear=()):
    """Write the float network as ONNX. Input is NCHW, one node per layer."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    geo = geometry(input_shape, specs, linear=linear)
    h, w, c = input_shape
    nodes, inits = [], []
    cur, flat = "input", False

    def const(name, array):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(array, np.float32), name))
        return name

    for li, (g, fp) in enumerate(zip(geo, fparams)):
        last = li == len(geo) - 1
        out = f"t{li}"
        if g["kind"] == "pool":
            nodes.append(helper.make_node("MaxPool", [cur], [out],
                                          kernel_shape=[g["kh"], g["kw"]],
                                          strides=[g["s"], g["s"]]))
            cur = out
            continue
        if g["kind"] == "conv":
            wt = fp[0].reshape(g["oc"], g["kh"], g["kw"], g["c"]).transpose(0, 3, 1, 2)
            nodes.append(helper.make_node(
                "Conv", [cur, const(f"w{li}", wt), const(f"b{li}", fp[1])], [out],
                kernel_shape=[g["kh"], g["kw"]], strides=[g["s"], g["s"]],
                pads=[g["p"]] * 4))
        else:
            if not flat:
                nodes.append(helper.make_node("Flatten", [cur], [f"f{li}"], axis=1))
                cur, flat = f"f{li}", True
            # ONNX flattens (c, h, w); the compiler's order is (h, w, c)
            wt = fp[0].reshape(g["oc"], g["h"], g["w"], g["c"]).transpose(0, 3, 1, 2)
            nodes.append(helper.make_node(
                "Gemm", [cur, const(f"w{li}", wt.reshape(g["oc"], -1)),
                         const(f"b{li}", fp[1])], [out], transB=1))
        cur = out
        if g["relu"]:
            nodes.append(helper.make_node("Relu", [cur], [f"r{li}"]))
            cur = f"r{li}"

    n_out = geo[-1]["oh"] * geo[-1]["ow"] * geo[-1]["oc"]
    graph = helper.make_graph(
        nodes, "suanpan",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", c, h, w])],
        [helper.make_tensor_value_info(cur, TensorProto.FLOAT, ["N", n_out])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


# operators on constants (shape arithmetic), evaluated at import time
def _fold(op, ins, at):
    if op == "Identity":
        return ins[0]
    if op == "Cast":
        return ins[0]
    if op == "Concat":
        return np.concatenate([np.atleast_1d(i) for i in ins], at.get("axis", 0))
    if op == "Gather":
        return np.take(ins[0], ins[1].astype(np.int64), axis=at.get("axis", 0))
    if op == "Unsqueeze":
        axes = at["axes"] if "axes" in at else ins[1]
        out = ins[0]
        for a in sorted(int(a) % (out.ndim + len(axes)) for a in axes):
            out = np.expand_dims(out, a)
        return out
    if op == "Squeeze":
        axes = at.get("axes", ins[1] if len(ins) > 1 else None)
        return np.squeeze(ins[0], None if axes is None else tuple(int(a) for a in axes))
    if op == "Slice":
        data, starts, ends = ins[0], ins[1], ins[2]
        axes = ins[3] if len(ins) > 3 else range(len(starts))
        steps = ins[4] if len(ins) > 4 else [1] * len(starts)
        sl = [slice(None)] * data.ndim
        for s, e, a, st in zip(starts, ends, axes, steps):
            sl[int(a)] = slice(int(s), int(e), int(st))
        return data[tuple(sl)]
    if op in ("Mul", "Div", "Add", "Sub"):
        f = {"Mul": np.multiply, "Div": np.divide, "Add": np.add, "Sub": np.subtract}[op]
        return f(ins[0], ins[1])
    return None


def from_onnx(path, full=False):
    """Read an ONNX model.
    Returns (input_shape (H, W, C), specs, fparams, links, linear, pos); see
    nnc.py. With full=True, a dict of those, of `causal`, `cache` and `act`
    (geometry's arguments) and of `tokens` (the input is (N, tokens, C)).
    A model that needs causal, cache or act is refused without it.

    A model whose attention is causal (an added constant of -inf above the
    diagonal before the softmax) is a decoder: its K and V projections
    become KV caches of as many tokens as the model takes, V's transposed,
    so that the same layers can run one token at a time."""
    import onnx
    from onnx import helper, numpy_helper

    graph = onnx.load(str(path)).graph
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}

    inputs = [i for i in graph.input if i.name not in consts]
    if len(inputs) != 1:
        raise CompileError(f"expected one model input, found {len(inputs)}")
    dims = [d.dim_value for d in inputs[0].type.tensor_type.shape.dim][1:]
    if len(dims) == 3:
        c, h, w = dims
    elif len(dims) == 2:                      # (N, tokens, channels)
        (w, c), h = dims, 1
    elif len(dims) == 1:
        c, h, w = dims[0], 1, 1
    else:
        raise CompileError(f"unsupported input shape {dims}; expected (N, C, H, W)")
    if min(c, h, w) < 1:
        raise CompileError("the input shape must be fixed apart from the batch size")
    input_shape = (h, w, c)

    # Every ONNX value maps to a compiler tensor (tid: 0 is the input, i+1 the
    # output of layer i) plus what is still owed before it is that tensor:
    #   pending  layer whose ReLU has not been seen yet (None: none owed)
    #   raw      set while the value is the bare output of layer `raw`, which
    #            is when BatchNormalization, a bias, a scale or Add can be
    #            folded in
    #   nonneg   the value is known to be >= 0 (a ReLU of it changes nothing)
    # and how ONNX sees the tensor (H, W, C) = shape[1], shape[2], shape[0]:
    #   lay      "img"  (N, C, H, W)
    #            "ct"   (N, C, H*W)      an image with its pixels flattened
    #            "tok"  (N, H*W, C)      tokens, one per pixel
    #            "tokT" (N, C, H*W)      tokens transposed (a matmul operand)
    #            "flat" (N, C*H*W)       in order "chw" (from img) or "hwc"
    #   off, n   channels off .. off+n of the tensor (a slice of tokens)
    lay0 = "tok" if len(dims) == 2 else "flat" if (h, w) == (1, 1) else "img"
    vals = {inputs[0].name: dict(tid=0, pending=None, raw=None, nonneg=True,
                                 shape=(c, h, w), lay=lay0, order="chw", off=0, n=c)}
    specs, fparams, relu, links, pos = [], [], [], [], []
    causal, act = [], {}                  # causal softmax layers; layer -> activation
    raw_used = set()      # layers whose output was read before any ReLU: linear
    consumed = set()      # tensors some layer has read
    transposed = {}       # tensor -> the transpose layer's tensor
    ended = False                         # a final Softmax has been seen

    def need(cond, node, msg):
        if not cond:
            raise CompileError(f"{node.op_type} '{node.name or node.output[0]}': {msg}")

    def weight(node, i):
        need(len(node.input) > i and node.input[i] in consts, node,
             "weights must be constants stored in the model")
        return np.asarray(consts[node.input[i]], np.float32)

    def value(node, i=0, pat=None):
        """The value of input i. Partial patterns (RMSNorm's statistics, a
        sigmoid that SiLU may complete) are only accepted where `pat` names
        them; a lone sigmoid becomes its layer's activation."""
        need(node.input[i] in vals, node, f"input '{node.input[i]}' is not produced "
             "by a supported operator")
        v = vals[node.input[i]]
        if v.get("pat") and v["pat"] != pat:
            if v["pat"] in ("sigmoid", "tanh"):
                return activate(node, v, v["pat"])
            need(False, node, "RMSNorm must be written x / sqrt(mean(x * x) + eps) "
                 "(times a gain)")
        return v

    def activate(node, v, f):
        """Layer v["li"] followed by activation f (an activation table)."""
        li = v["li"]
        need(li not in act and not relu[li], node, f"layer {li} already has an activation")
        unread(node, li, "its activation")
        act[li] = f
        return dict(v["base"], raw=None, pending=None, nonneg=f == "sigmoid")

    def onnx_shape(v):
        c, h, w = v["shape"]
        return {"img": [1, c, h, w], "ct": [1, c, h * w], "tok": [1, h * w, v["n"]],
                "tokT": [1, v["n"], h * w], "flat": [1, c * h * w]}[v["lay"]]

    def take(node, v):
        """v is read as it is: a layer still owing its ReLU becomes linear."""
        li = v["pending"]
        if li is not None:
            need(not relu[li], node, f"the output of layer {li} is also used before its ReLU")
            raw_used.add(li)
        consumed.add(v["tid"])

    def whole(node, v, lay):
        need(v["lay"] == lay and (v["off"], v["n"]) == (0, v["shape"][0]), node,
             "expects a whole tensor of tokens (N, tokens, channels)" if lay == "tok"
             else f"input layout {v['lay']} is not supported here")

    def unread(node, li, what):
        need(li not in raw_used and li + 1 not in consumed, node,
             f"the output of layer {li} is also used before {what}")

    def layer(spec, fp, v, shape, weighted, lay=None, nonneg=False):
        specs.append(spec)
        fparams.append(fp)
        relu.append(False)
        links.append([v["tid"], None])
        li = len(specs) - 1
        lay = lay or ("flat" if spec[0] == "fc" else "img")
        return dict(tid=li + 1, shape=shape, lay=lay, order="chw", off=0, n=shape[0],
                    pending=li if weighted else (v["pending"] if spec[0] == "pool" else None),
                    raw=li if spec[0] != "pool" else None,
                    nonneg=nonneg or (spec[0] == "pool" and v["nonneg"]))

    def scalar(node):
        i = [i for i in (0, 1) if node.input[i] in consts]
        need(len(i) == 1 and np.asarray(consts[node.input[i[0]]]).size == 1, node,
             "only multiplying by a constant scalar is supported")
        return float(np.asarray(consts[node.input[i[0]]]).reshape(())), 1 - i[0]

    for node in graph.node:
        op = node.op_type
        at = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        out = node.output[0]
        if op == "Constant":
            consts[out] = numpy_helper.to_array(node.attribute[0].t)
            continue
        if op == "Shape" and node.input[0] in vals:
            consts[out] = np.array(onnx_shape(vals[node.input[0]]), np.int64)
            continue
        if node.input and all(i in consts or not i for i in node.input):
            folded = _fold(op, [consts[i] for i in node.input if i], at)
            if folded is not None:
                consts[out] = np.asarray(folded)
                continue
        need(not ended, node, "nothing may follow the final Softmax")
        if op in ("Dropout", "Identity"):
            vals[out] = value(node)
        elif op == "Conv":
            v = value(node)
            whole(node, v, "img")
            take(node, v)
            c, h, w = v["shape"]
            wt = weight(node, 1)
            need(wt.ndim == 4, node, "only 2-D convolution is supported")
            oc, wc, kh, kw = wt.shape
            need(at.get("group", 1) == 1 and wc == c, node,
                 "grouped / depthwise convolution is not supported")
            need(all(d == 1 for d in at.get("dilations", [1, 1])), node,
                 "dilation is not supported")
            need(at.get("auto_pad", b"NOTSET") in (b"NOTSET", "NOTSET", b"VALID", "VALID"),
                 node, "auto_pad must be NOTSET or VALID; export explicit pads")
            st = at.get("strides", [1, 1])
            pads = at.get("pads", [0, 0, 0, 0])
            need(st[0] == st[1], node, "stride must be the same in both directions")
            need(len(set(pads)) == 1, node, "padding must be the same on all four sides")
            b = weight(node, 2) if len(node.input) > 2 else np.zeros(oc, np.float32)
            shape = (oc, (h + 2 * pads[0] - kh) // st[0] + 1, (w + 2 * pads[0] - kw) // st[0] + 1)
            vals[out] = layer(("conv", (kh, kw), st[0], oc, pads[0]),
                              (wt.transpose(0, 2, 3, 1).reshape(oc, -1), b), v, shape, True)
        elif op == "BatchNormalization":
            v = value(node)
            li = v["raw"]
            need(li is not None and specs[li][0] == "conv" and links[li][1] is None
                 and v["lay"] == "img", node, "must directly follow a convolution")
            unread(node, li, "this BatchNormalization")
            gamma, beta, mean, var = (weight(node, i) for i in range(1, 5))
            k = gamma / np.sqrt(var + at.get("epsilon", 1e-5))
            wt, b = fparams[li][:2]
            fparams[li] = (wt * k[:, None], (b - mean) * k + beta) + fparams[li][2:]
            vals[out] = v
        elif op == "Relu":
            v = value(node)
            whole(node, v, v["lay"])
            if v["pending"] is not None:
                unread(node, v["pending"], "its ReLU")
                relu[v["pending"]] = True
            else:
                need(v["nonneg"], node, "a ReLU is supported only after a convolution or "
                     "fully-connected layer (or a MaxPool of one)")
            vals[out] = dict(v, pending=None, raw=None, nonneg=True)
        elif op == "MaxPool":
            v = value(node)
            whole(node, v, "img")
            c, h, w = v["shape"]
            ks = at["kernel_shape"]
            st = at.get("strides", [1, 1])
            need(len(ks) == 2 and st[0] == st[1], node, "only square-stride 2-D pooling")
            need(not any(at.get("pads", [0])), node, "padded pooling is not supported")
            need(not at.get("ceil_mode", 0), node, "ceil_mode is not supported")
            need(all(d == 1 for d in at.get("dilations", [1, 1])), node,
                 "dilation is not supported")
            # max pooling commutes with ReLU, so an owed ReLU passes through
            shape = (c, (h - ks[0]) // st[0] + 1, (w - ks[1]) // st[0] + 1)
            vals[out] = layer(("pool", (ks[0], ks[1]), st[0]), None, v, shape, False)
        elif op in ("Flatten", "Reshape"):
            v = value(node)
            c, h, w = v["shape"]
            if op == "Flatten":
                need(at.get("axis", 1) == 1, node, "axis must be 1")
                target = [1, c * h * w]
            else:
                need(node.input[1] in consts, node, "the target shape must be constant")
                target = [int(d) for d in consts[node.input[1]]]
                cur = onnx_shape(v)
                target = [cur[i] if d == 0 and i < len(cur) else d for i, d in enumerate(target)]
                if -1 in target:
                    rest = int(np.prod([d for d in target if d != -1]))
                    target[target.index(-1)] = c * h * w // rest
                target[0] = 1
            if target == onnx_shape(v):
                vals[out] = v
            elif len(target) == 2:
                need(v["lay"] in ("img", "tok", "flat") and (v["off"], v["n"]) == (0, c), node,
                     "only a whole image or token tensor can be flattened")
                vals[out] = dict(v, lay="flat", order="hwc" if v["lay"] == "tok" else v["order"])
            elif v["lay"] == "img" and target == [1, c, h * w]:
                vals[out] = dict(v, lay="ct")
            else:
                need(False, node, f"reshape of {onnx_shape(v)} to {target} is not supported")
        elif op == "Transpose":
            v = value(node)
            perm = list(at.get("perm", []))
            need(perm == [0, 2, 1] and v["lay"] in ("ct", "tok"), node,
                 "only swapping the last two axes of (N, channels, pixels) or of "
                 "(N, tokens, channels) is supported")
            vals[out] = dict(v, lay="tok" if v["lay"] == "ct" else "tokT")
        elif op == "Slice":
            v = value(node)
            need(v["lay"] == "tok" and all(i in consts for i in node.input[1:] if i), node,
                 "only slicing the channels of tokens by constants is supported")
            starts, ends = consts[node.input[1]], consts[node.input[2]]
            axes = consts[node.input[3]] if len(node.input) > 3 and node.input[3] else [0]
            steps = consts[node.input[4]] if len(node.input) > 4 and node.input[4] else [1]
            need(len(starts) == 1 and int(axes[0]) in (2, -1) and int(steps[0]) == 1, node,
                 "only slicing the channels of tokens (last axis, step 1) is supported")
            s, e = int(starts[0]), int(ends[0])
            s, e = (s % v["n"] if s < 0 else min(s, v["n"]),
                    e % v["n"] if e < 0 else min(e, v["n"]))
            need(e > s, node, "empty slice")
            vals[out] = dict(v, off=v["off"] + s, n=e - s)
        elif op == "Concat":
            parts = [value(node, i) for i in range(len(node.input))]
            need(at.get("axis") in (2, -1) and all(p["lay"] == "tok" for p in parts), node,
                 "only joining tokens along the channels is supported")
            lis = [p["raw"] for p in parts]
            need(all(li is not None and specs[li][0] == "matmul" and p["tid"] not in consumed
                     and (p["off"], p["n"]) == (0, p["shape"][0])
                     and "into" not in specs[li][1] for li, p in zip(lis, parts)), node,
                 "only the outputs of matmuls (attention heads), not read elsewhere, can be "
                 "joined")
            need(len(set(lis)) == len(lis), node, "the same tensor is joined twice")
            need(len({p["shape"][1:] for p in parts}) == 1, node, "token counts differ")
            total = sum(p["n"] for p in parts)
            base = min(lis)
            c0 = 0
            for li, p in zip(lis, parts):
                specs[li][1].update(c0=c0, ctot=total)
                if li != base:
                    specs[li][1]["into"] = base + 1
                c0 += p["n"]
            last = max(lis)
            vals[out] = dict(parts[0], tid=last + 1, raw=None, shape=(total,) + parts[0]["shape"][1:],
                             n=total, nonneg=all(p["nonneg"] for p in parts))
        elif op == "Mul" and node.input[0] == node.input[1] and node.input[0] in vals:
            v = value(node)                       # x * x: RMSNorm's squares
            whole(node, v, "tok")
            vals[out] = dict(pat="sq", x=v)
        elif op == "ReduceMean":
            v = value(node, 0, "sq")
            axes = at.get("axes", consts.get(node.input[1]) if len(node.input) > 1 else None)
            need(v.get("pat") == "sq" and axes is not None and list(np.ravel(axes)) in ([-1], [2])
                 and at.get("keepdims", 1) == 1, node,
                 "only the mean of squares over the channels (RMSNorm) is supported")
            vals[out] = dict(v, pat="ms")
        elif op == "Add" and node.input[0] in vals and vals[node.input[0]].get("pat") == "ms":
            need(node.input[1] in consts and np.asarray(consts[node.input[1]]).size == 1, node,
                 "RMSNorm: only a constant epsilon can be added to the mean of squares")
            vals[out] = vals[node.input[0]]
        elif op == "Sqrt":
            v = value(node, 0, "ms")
            need(v.get("pat") == "ms", node, "only RMSNorm's square root is supported")
            vals[out] = dict(v, pat="rms")
        elif op == "Div" and node.input[1] in vals and vals[node.input[1]].get("pat") == "rms":
            r = value(node, 1, "rms")
            v = value(node)
            need(v is r["x"], node, "RMSNorm divides x by the root mean square of x itself")
            take(node, v)
            c = v["shape"][0]
            vals[out] = layer(("rmsnorm",), (np.ones(c, np.float32), np.zeros(c, np.float32)),
                              v, v["shape"], False, lay="tok")
        elif op in ("Sigmoid", "Tanh"):
            v = value(node)
            li = v["raw"]
            need(li is not None and specs[li][0] in ("conv", "fc") and v["n"] == v["shape"][0],
                 node, "an activation is only supported straight after a convolution or "
                 "fully-connected layer")
            vals[out] = dict(pat=op.lower(), li=li, base=v)
        elif (op == "Mul" and all(i in vals for i in node.input[:2])
              and any(vals[i].get("pat") == "sigmoid" for i in node.input[:2])):
            j = 0 if vals[node.input[0]].get("pat") == "sigmoid" else 1
            sg, v = vals[node.input[j]], value(node, 1 - j)
            need(v["raw"] == sg["li"] and v["tid"] == sg["base"]["tid"], node,
                 "x * sigmoid(y) is only supported with y = x (SiLU)")
            vals[out] = activate(node, sg, "silu")
        elif op == "Mul" and any(i in consts for i in node.input[:2]) and any(
                i in vals and vals[i]["raw"] is not None and vals[i]["n"] == vals[i]["shape"][0]
                and specs[vals[i]["raw"]][0] in ("layernorm", "rmsnorm") for i in node.input[:2]):
            j = 0 if node.input[0] in consts else 1
            v = value(node, 1 - j)                # a norm's gain
            li = v["raw"]
            g = weight(node, j)
            c = v["shape"][0]
            need(v["tid"] not in consumed and g.size in (1, c), node,
                 "a norm's gain must be a constant per channel, applied straight after it")
            g = np.broadcast_to(g.reshape(-1), (c,))
            fparams[li] = (fparams[li][0] * g, fparams[li][1] * g)
            vals[out] = v
        elif op in ("Mul", "Div"):
            k, i = scalar(node)
            need(op == "Mul" or i == 0, node, "only dividing by a constant is supported")
            v = value(node, i)
            li = v["raw"]
            need(li is not None and specs[li][0] == "matmul" and v["tid"] not in consumed,
                 node, "scaling is only supported directly after a product of two tensors")
            specs[li][1]["alpha"] = specs[li][1].get("alpha", 1.0) * (k if op == "Mul" else 1 / k)
            vals[out] = v
        elif op in ("Gemm", "MatMul") and all(i in vals for i in node.input[:2]):
            a, b = value(node, 0), value(node, 1)
            need(op == "MatMul" and a["lay"] == "tok" and b["lay"] in ("tok", "tokT"), node,
                 "a product of two activations must be of token tensors")
            _, ha, wa = a["shape"]
            cb, hb, wb = b["shape"]
            take(node, a)
            take(node, b)
            if b["lay"] == "tokT":                  # Q.K^T: sum over channels of both
                need(a["n"] == b["n"], node, f"sums {a['n']} channels of one operand "
                     f"against {b['n']} of the other")
                m = dict(b=b["tid"], n=a["n"], a_off=a["off"], b_off=b["off"])
                oc = hb * wb
            else:                                    # A.V: V transposed first
                need(a["n"] == hb * wb, node, f"sums {a['n']} channels against "
                     f"{hb * wb} tokens")
                if b["tid"] not in transposed:
                    src = dict(b, off=0, n=cb)
                    layer(("transpose",), None, src, (hb * wb, 1, cb), False)
                    transposed[b["tid"]] = len(specs)
                m = dict(b=transposed[b["tid"]], n=a["n"], a_off=a["off"],
                         b_pix0=b["off"], b_npix=b["n"])
                oc = b["n"]
            vals[out] = layer(("matmul", m), None, a, (oc, ha, wa), False, lay="tok")
        elif op in ("Gemm", "MatMul"):
            v = value(node)
            c, h, w = v["shape"]
            wt = weight(node, 1)
            need(wt.ndim == 2, node, "weight must be a matrix")
            if op == "MatMul":
                wt = wt.T
                b = np.zeros(len(wt), np.float32)
            else:
                need(at.get("alpha", 1.0) == 1.0 and at.get("beta", 1.0) == 1.0
                     and not at.get("transA", 0), node, "alpha, beta and transA must be default")
                if at.get("transB", 0) == 0:
                    wt = wt.T                 # Gemm computes x @ B: B is (in, out)
                b = weight(node, 2) if len(node.input) > 2 else np.zeros(len(wt), np.float32)
            oc = len(wt)
            if v["lay"] == "tok" and op == "MatMul":       # per token: a 1x1 convolution
                whole(node, v, "tok")
                take(node, v)
                need(wt.shape[1] == c, node, f"expects {wt.shape[1]} channels but the "
                     f"tokens have {c}")
                vals[out] = layer(("conv", (1, 1), 1, oc, 0), (wt, b), v, (oc, h, w), True,
                                  lay="tok")
                continue
            need(v["lay"] == "flat", node, "the tensor must be flattened first")
            take(node, v)
            need(wt.shape[1] == c * h * w, node,
                 f"expects {wt.shape[1]} inputs but the tensor has {c * h * w}")
            if v["order"] == "chw":
                # ONNX flattens (c, h, w); the compiler's order is (h, w, c)
                wt = wt.reshape(oc, c, h, w).transpose(0, 2, 3, 1).reshape(oc, -1)
            vals[out] = layer(("fc", oc), (wt, b), v, (oc, 1, 1), True)
        elif op == "Add":
            const = [i for i in (0, 1) if node.input[i] in consts]
            if const and node.input[1 - const[0]] in vals:
                v = vals[node.input[1 - const[0]]]
                li = v.get("raw")
                if li is not None and specs[li][0] == "matmul" and v["lay"] == "tok":
                    # a causal mask: 0 on and below the diagonal, -inf above
                    m = weight(node, const[0])
                    t = v["shape"][2]
                    need(m.size == t * t and v["shape"][0] == t and v["tid"] not in consumed,
                         node, "only a causal mask (tokens x tokens) can be added to "
                         "attention scores")
                    m = m.reshape(t, t)
                    up = np.triu(np.ones((t, t), bool), 1)
                    need((m[~up] == 0).all() and (m[up] <= -1e4).all(), node,
                         "only a causal mask (0 on and below the diagonal, -inf above) can be "
                         "added to attention scores")
                    vals[out] = dict(v, causal=True)
                    continue
                if (li is not None and specs[li][0] in ("layernorm", "rmsnorm")
                        and v["n"] == v["shape"][0]):
                    b = weight(node, const[0])      # a norm's offset
                    c = v["shape"][0]
                    need(v["tid"] not in consumed and b.size in (1, c), node,
                         "a norm's offset must be a constant per channel")
                    fparams[li] = (fparams[li][0], fparams[li][1] + np.broadcast_to(
                        b.reshape(-1), (c,)))
                    vals[out] = v
                    continue
            if const:                     # a bias, or a position embedding
                v = value(node, 1 - const[0])
                li = v["raw"]
                b = weight(node, const[0])
                c, h, w = v["shape"]
                need(li is not None and specs[li][0] in ("conv", "fc") and links[li][1] is None
                     and v["tid"] not in consumed and v["n"] == c, node,
                     "adding a constant is only supported straight after a convolution or "
                     "fully-connected layer, before any shortcut")
                tok = v["lay"] == "tok"
                if b.size == c and b.shape[-1:] == (c,) and (tok or v["lay"] == "flat"
                                                               or b.ndim == 1):
                    fparams[li] = (fparams[li][0], fparams[li][1] + b.reshape(-1)) + fparams[li][2:]
                elif tok and b.size == c * h * w and b.shape[-2:] == (h * w, c):
                    need(li < len(specs) and v["pending"] == li, node,
                         "a per-token constant must follow the layer directly")
                    old = fparams[li][2] if len(fparams[li]) > 2 else 0
                    fparams[li] = fparams[li][:2] + (old + b.reshape(h, w, c),)
                    if li not in pos:
                        pos.append(li)
                else:
                    need(False, node, f"cannot add a constant of shape {list(b.shape)} to "
                         f"{onnx_shape(v)}")
                vals[out] = v
                continue
            a, b = value(node, 0), value(node, 1)
            # one side is the bare output of a conv / fc layer and absorbs the
            # add; the other is the shortcut and must already be a stored tensor.
            # If both are bare outputs, the later layer absorbs it.
            def bare(v):
                li = v["raw"]
                return None if li is None or specs[li][0] not in ("conv", "fc") else li
            if bare(a) is None or (bare(b) is not None and bare(b) > bare(a)):
                a, b = b, a
            li = bare(a)
            need(li is not None and links[li][1] is None and li not in pos, node,
                 "one input must come straight from a convolution or fully-connected "
                 "layer (after its BatchNormalization, before its ReLU)")
            unread(node, li, "this Add")
            need(a["lay"] == b["lay"] and (b["off"], b["n"]) == (0, b["shape"][0]), node,
                 "the two inputs are laid out differently")
            take(node, b)
            need(a["shape"] == b["shape"], node,
                 f"shapes differ: {a['shape']} and {b['shape']}")
            links[li][1] = b["tid"]
            vals[out] = dict(a, raw=None)             # still owes its ReLU
        elif op == "LayerNormalization":
            v = value(node)
            whole(node, v, "tok")
            need(at.get("axis", -1) in (-1, 2), node, "only over the last axis (channels)")
            take(node, v)
            c = v["shape"][0]
            gamma = weight(node, 1)
            beta = weight(node, 2) if len(node.input) > 2 and node.input[2] else np.zeros(c, np.float32)
            vals[out] = layer(("layernorm",), (gamma.reshape(c), beta.reshape(c)), v, v["shape"],
                              False, lay="tok")
        elif op in ("Softmax", "LogSoftmax"):
            v = value(node)
            if v["lay"] == "tok" and op == "Softmax" and at.get("axis", -1) in (-1, 2):
                whole(node, v, "tok")
                take(node, v)
                if v.get("causal"):
                    causal.append(len(specs))
                vals[out] = layer(("softmax",), None, v, v["shape"], False, lay="tok",
                                  nonneg=True)
            else:
                vals[out] = v                         # argmax is unchanged
                ended = True
        else:
            raise CompileError(
                f"unsupported operator {op} ('{node.name or node.output[0]}'); supported: "
                "Conv, BatchNormalization, Relu, MaxPool, Add, Flatten, Reshape, Gemm, "
                "MatMul, Transpose, Slice, Concat, Mul, Div, Softmax, LayerNormalization, "
                "Sigmoid, Tanh, Sqrt and ReduceMean (RMSNorm)")

    weighted = [i for i, sp in enumerate(specs) if sp[0] in ("conv", "fc")]
    if not weighted:
        raise CompileError("the model has no convolution or fully-connected layer")
    if relu[weighted[-1]]:
        raise CompileError("the last layer must output raw logits, without ReLU")
    final = vals.get(graph.output[0].name)
    if weighted[-1] != len(specs) - 1 or final is None or final["tid"] != len(specs):
        raise CompileError("the model must end with a convolution or fully-connected layer")
    if pos and pos[-1] == len(specs) - 1:
        raise CompileError("the last layer cannot add a per-token constant")
    cache = {}
    if causal:
        specs, fparams, links, relu, pos, causal, act, cache = _decoder(
            input_shape, specs, fparams, links, relu, pos, causal, act)
    weighted = [i for i, sp in enumerate(specs) if sp[0] in ("conv", "fc")]
    linear = [i for i in weighted[:-1] if not relu[i] and i not in act]
    links = [tuple(l) for l in links]
    if full:
        return dict(input_shape=input_shape, specs=specs, fparams=fparams, links=links,
                    linear=linear, pos=sorted(pos), causal=causal, cache=cache, act=act,
                    tokens=lay0 == "tok")
    if causal or act:
        raise CompileError("the model has causal attention or activations other than "
                           "ReLU; read it with from_onnx(path, full=True)")
    return input_shape, specs, fparams, links, linear, sorted(pos)


def _decoder(input_shape, specs, fparams, links, relu, pos, causal, act):
    """A causal model as a decoder: the K projection of every attention
    becomes a "k" cache, the V projection a "vt" cache that replaces V's
    transpose, of as many tokens as the model takes."""
    t = input_shape[0] * input_shape[1]
    if input_shape[0] != 1:
        raise CompileError("a decoder's input must be a row of tokens")
    users = {}
    for li, sp in enumerate(specs):
        for tid in [links[li][0], links[li][1]] + (
                [sp[1]["b"], sp[1].get("into")] if sp[0] == "matmul" else []):
            if tid is not None:
                users.setdefault(tid, set()).add(li)
    cache, drop = {}, {}
    for sm in causal:
        score = links[sm][0] - 1
        av = [li for li in users.get(sm + 1, ()) if specs[li][0] == "matmul"]
        if specs[score][0] != "matmul" or len(av) != 1 or links[av[0]][0] != sm + 1:
            raise CompileError(f"layer {sm}: a causal softmax must read Q.K^T and be read by "
                               "one product with V")
        k = specs[score][1]["b"] - 1
        tr = specs[av[0]][1]["b"] - 1
        if specs[tr][0] != "transpose":
            raise CompileError(f"layer {av[0]}: A.V must read V through its transpose")
        v = links[tr][0] - 1
        for li, kind in ((k, "k"), (v, "vt")):
            sp = specs[li] if li >= 0 else ("input",)
            if (sp[0] != "conv" or links[li][1] is not None or li in pos or li in act
                    or relu[li]):
                raise CompileError(f"layer {li}: K and V must be projections of the tokens "
                                   "(a linear layer without shortcut) to be cached")
            cache[li] = (kind, t)
        drop[tr] = v + 1
    # K may only be read as the other operand of causal scores, V only by
    # its transpose (which the cache replaces)
    for li, (kind, _) in cache.items():
        for u in users.get(li + 1, ()):
            if kind == "k":
                ok = (specs[u][0] == "matmul" and specs[u][1]["b"] == li + 1
                      and links[u][0] != li + 1 and any(links[sm][0] == u + 1 for sm in causal))
            else:
                ok = u in drop
            if not ok:
                raise CompileError(f"layer {u}: reads the K or V projection (layer {li}) "
                                   "other than through causal attention")
    for tr in sorted(drop, reverse=True):
        to = drop[tr]

        def remap(tid, tr=tr, to=to):
            if tid is None:
                return None
            return to if tid == tr + 1 else tid - 1 if tid > tr + 1 else tid
        for li, sp in enumerate(specs):
            links[li] = [remap(links[li][0]), remap(links[li][1])]
            if sp[0] == "matmul":
                m = dict(sp[1], b=remap(sp[1]["b"]))
                if m.get("into") is not None:
                    m["into"] = remap(m["into"])
                specs[li] = ("matmul", m)
        for lst in (specs, fparams, links, relu):
            del lst[tr]

        def shift(li, tr=tr):
            return li - 1 if li > tr else li
        pos = [shift(li) for li in pos]
        causal = [shift(li) for li in causal]
        act = {shift(li): f for li, f in act.items()}
        cache = {shift(li): c for li, c in cache.items()}
    return specs, fparams, links, relu, pos, causal, act, cache
