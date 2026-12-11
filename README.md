# suanpan (算盘)

[中文版](README.zh-CN.md)

[![CI](https://github.com/lai3d/suanpan/actions/workflows/ci.yml/badge.svg)](https://github.com/lai3d/suanpan/actions/workflows/ci.yml)

An AI chip designed from scratch, one stage at a time. The name is the Chinese
abacus: like its beads, the core of the chip multiplies and accumulates.

The plan has three stages: RTL and simulation, FPGA, then ASIC tapeout. What
each one means, costs and proves is in [docs/three-stages.md](docs/three-stages.md)
([中文版](docs/three-stages.zh-CN.md)); the work item by item is in
[docs/roadmap.md](docs/roadmap.md).

**Stage 1 (done): RTL + simulation.** A from-scratch hardware accelerator
for INT8 inference with convolution, max pooling, fully-connected layers and
residual connections, verified bit-exactly in
simulation against an integer golden model on MNIST.

![A trained network is compiled into a layer table and memory images, which run in RTL simulation, on two FPGA boards, on a SKY130 chip and on a GPU](docs/img/overview.svg)

One compiled network runs everywhere: the compiler turns a trained network
into a layer table and memory images and keeps an integer golden model of it,
and every logit of every target is compared with that model. The first four
targets run the same RTL, `rtl/nn_accel.sv`; the GPU executor follows the same
layer descriptors in a shader. The dashed one has no hardware yet.

## Status

Two networks run on the same hardware; only the memory images differ.

| | CNN (default) | MLP |
|---|---|---|
| Layers | conv 4×4/2 ×8 → conv 3×3/2 ×16 → fc 10 | fc 64 → fc 10 |
| Accuracy, float / INT8 | 98.61% / 98.60% | 97.52% / 97.49% |
| Weights | 7.0 KB | 50.8 KB |
| RTL vs golden model, 10,000 images | 0 mismatches | 0 mismatches |
| Clock cycles per inference | 8,651 | 6,379 |

Accuracy is on the 10,000-image MNIST test set, post-training quantization.
"0 mismatches" means all 100,000 logits and 10,000 predicted classes match.
A third network, `stress`, exists only to exercise hardware corner cases
(padded convolutions, max pooling, one-word windows, a single-channel input,
odd layer widths) and is checked the same way.

An output value costs exactly as many cycles as its window has memory words.
Everything after address generation is a feed-forward pipeline, so the front
end issues consecutive outputs back to back. Of the CNN's 8,651 cycles,
8,608 are multiply-accumulate.

Two layout tricks keep the first layer cheap. Both only move bytes around; the
arithmetic, and so every result, is unchanged.

- **Space-to-depth.** The CNN's input is stored with each 2×2 block of pixels
  as one 4-channel pixel, so the 28×28 image is a 14×14×4 tensor. A 2×2
  convolution on it is the same as a 4×4 stride-2 convolution on the image.
- **Overlap packing.** A pixel normally takes one 8-byte word however few
  channels it has, which leaves most multiplier lanes idle on a 1- or
  3-channel image. Instead, each input word holds its own pixel and the next
  few pixels of the row, so a kernel row is read in fewer, wider steps. A 3×3
  window over RGB takes 6 words instead of 9; a 5×5 window over a grey image
  takes 5 instead of 25.

## Bring your own model

`tools/compile.py` turns an ONNX model, as exported by PyTorch or another
framework, into the accelerator's memory images and a set of golden vectors
for the testbench.

```bash
python tools/compile.py examples/lenet5.onnx --out build/lenet5 --data mnist
make sim-full MEM=build/lenet5
```

`examples/lenet5.onnx` is the classic LeNet-5, trained in PyTorch by
`examples/train_lenet5.py` with no knowledge of this hardware:

| LeNet-5 from PyTorch | |
|---|---|
| Layers | conv 5×5 pad 2 ×6 → pool → conv 5×5 ×16 → pool → fc 120 → fc 84 → fc 10 |
| Accuracy, float / INT8 | 98.92% / 98.89% |
| INT8 picks the float model's class | 99.93% of test images |
| RTL vs golden model, 10,000 images | 0 mismatches |
| Weights | 62.5 KB |
| Clock cycles per inference | 79,807 |

`examples/cifar10.onnx` is a small CNN for CIFAR-10, also trained in PyTorch
(`examples/train_cifar10.py`): colour images, batch normalization, three
padded convolutions.

| CIFAR-10 CNN from PyTorch | |
|---|---|
| Layers | (conv 3×3 pad 1 → BN → ReLU → pool) × 3 with 16 / 32 / 64 channels → fc 10 |
| Accuracy, float / INT8 | 81.13% / 80.54% |
| INT8 picks the float model's class | 96.64% of test images |
| RTL vs golden model, 10,000 images | 0 mismatches |
| Weights | 34.0 KB |
| Clock cycles per inference | 398,166 |

```bash
python tools/compile.py examples/cifar10.onnx --out build/cifar10 --data cifar10
make sim-full MEM=build/cifar10 N_FULL=1000
```

Quantization costs 0.6 points here, against 0.03 for LeNet-5 on MNIST.

`examples/cifar10_resnet.onnx` adds residual connections
(`examples/train_cifar10_resnet.py`): three residual blocks at 16, 32 and 64
channels with a strided convolution between them.

| Residual CIFAR-10 network from PyTorch | |
|---|---|
| Layers | 9 convolutions (3 of them with a shortcut added), 1 pooling, 1 fully connected |
| Accuracy, float / INT8 | 88.06% / 87.72% |
| INT8 picks the float model's class | 97.50% of test images |
| RTL vs golden model, 10,000 images | 0 mismatches |
| Weights | 130.8 KB |
| Clock cycles per inference | 2,164,644 |

It is 7 points more accurate than the plain CNN above, for 5.4 times the
cycles and 3.8 times the weights.

`examples/cifar10_vit.onnx` is a small vision transformer
(`examples/train_cifar10_vit.py`): 4×4 patches make 64 tokens of 48
channels, with a learned position embedding; four pre-norm blocks of
two-head attention and a ReLU MLP of 96; then a final LayerNorm, each token
reduced to 8 channels, and one classifier over all of them (the accelerator
has no average pooling). It has 86,882 parameters and trains in 8 minutes on
a laptop GPU (100 epochs).

| Vision transformer from PyTorch | |
|---|---|
| Layers | 64: patch embedding (conv 4×4/4) + position embedding; 4 × (LayerNorm, Q, K, V, V transposed, 2 × (Q·Kᵀ, softmax, ·V), projection + residual, LayerNorm, MLP + residual); LayerNorm, fc 8 per token, fc 10 |
| Accuracy, float / INT8 | 81.07% / 80.56% |
| INT8 picks the float model's class | 96.06% of test images |
| RTL vs golden model, 10,000 images | 0 mismatches |
| Weights | 80.4 KB |
| Clock cycles per inference | 1,113,596 on average (LayerNorm varies a little with the data) |

```bash
python tools/compile.py examples/cifar10_vit.onnx --out build/vit --data cifar10
make sim-full MEM=build/vit N_FULL=200
```

At this size the transformer is no better than the plain CNN (81.1% / 80.5%)
and costs 2.8 times its cycles; the residual network is 7 points ahead of
both. Quantization costs it 0.5 points: LayerNorm, softmax and the residual
stream run in INT8 like everything else.

`examples/char_lm.onnx` is a character-level language model
(`examples/train_char_lm.py`) trained on Tiny Shakespeare. Its context is 64
characters; each token is a one-hot of its character (65) and of its
position (64), so the token and position embeddings are one 1x1
convolution. Three pre-norm blocks of two-head causal attention and a SiLU
MLP of 128, RMSNorm throughout, D = 64: 112,641 parameters, 6,000 steps in
under a minute and a half on a laptop. The compiler finds the causal mask
and compiles a decoder: the K and V projections become KV caches of 64
tokens, and the network runs one character per inference.

| Character-level language model from PyTorch | |
|---|---|
| Layers | 45: embedding; 3 × (RMSNorm, Q, K → K cache, V → Vᵀ cache, 2 × (Q·Kᵀ, causal softmax, ·V), projection + residual, RMSNorm, fc 128 with SiLU, fc 64 + residual); RMSNorm, fc 65 |
| Next-character accuracy, float / INT8 | 55.27% / 55.47% (8 passages of the validation text, 512 positions) |
| INT8 predicts the float model's character | 94.53% of positions |
| RTL vs golden model, 640 tokens | 0 mismatches, 128 of them generated |
| Weights | 108.6 KB |
| Clock cycles per character | 20,457 on average |

Greedy decoding, which the RTL reproduces logit for logit:

```
ROMEO:
What she should be so man a stand of the sea
That the word
```

```bash
make charlm      # compiles it, with greedy continuations of "ROMEO:" and "JULIET:"
make sim-full MEM=build/charlm N_FULL=640
```

**4-bit weights.** Decoding reads every weight once per token, so a language
model's speed is set by how many bytes its weights take. A layer can have
4-bit weights (`w4`): -8..7 times one scale per output channel, stored two
to a byte. The arithmetic is the 8-bit one; only the weight memory's
contents and the order the hardware reads them in change (below, under
Architecture). Rounding a trained model's weights to 4 bits costs too much:
on 4,096 positions of the validation text, the language model's next-character
accuracy falls from 53.7% to 47.2%; with one scale per group of 16 weights
and the clipping searched, to 51.6%. Training with the rounding in the
forward pass (quantization-aware, `train_char_lm.py --w4`) keeps one scale
per output channel, which the hardware has already, and loses 1.4 points
there. Every hidden layer then has 4-bit weights; the last keeps 8, because
its single scale is shared by all outputs.

| Character-level language model | 8-bit weights | 4-bit weights |
|---|---|---|
| Model | `examples/char_lm.onnx` | `examples/char_lm_w4.onnx` (`train_char_lm.py --w4`) |
| Next-character accuracy, float / quantized (512 positions) | 55.27% / 55.47% | 52.93% / 52.34% |
| Weights | 108.6 KB | 56.3 KB |
| RTL vs golden model, 640 tokens | 0 mismatches | 0 mismatches |
| Clock cycles per character, weights on chip | 20,457 | 20,457 |
| On the board, weights in SDRAM, 8 lanes | 26,502 (22.8% waiting for weights) | 20,644 (0.9%) |
| On the board, weights in SDRAM, 16 lanes | 26,153 (54.2%) | 12,187 (1.7%) |

```bash
make charlm4     # compiles examples/char_lm_w4.onnx with --w4
make sim-full MEM=build/charlm4 N_FULL=640
```

`examples/mnist_dit.onnx` is a small diffusion transformer
(`examples/train_mnist_dit.py`) that draws MNIST digits, 32×32 (padded by
2), from noise. The image is cut into 4×4 patches, 64 tokens. Each token's
input is its 16 pixels of the noisy image, 16 sinusoidal features of the
time step and a one-hot of the digit to draw, so the conditioning reaches
every token through the embedding, a matrix product. DiT's adaLN, which
scales the activations by a learned function of the time step, would need an
elementwise product of two activations, which the hardware does not have.
Three pre-norm blocks of two-head attention (not causal) and a SiLU MLP of
128, LayerNorm, D = 64: 108,432 parameters, 100,000 steps in 19 minutes on
a laptop's GPU. The last layer predicts v = √ᾱ·ε − √(1−ᾱ)·x₀ for every
pixel, 1,024 raw outputs. The first version predicted the noise ε instead;
at the noisiest step that recovers the image by dividing by √ᾱ = 0.006, and
the model's small errors came out as speckle. The host runs the sampler,
DDIM with 20 steps (`model/diffusion.py`), around the accelerator, which runs
the model once per step. `compile.py --diffusion N` draws the digits 0 to
N−1 with the golden model and appends the input of every step to the test
vectors, so the RTL is shown to take the same path.

| Diffusion transformer from PyTorch | |
|---|---|
| Layers | 48: embedding + position; 3 × (LayerNorm, Q, K, V, Vᵀ, 2 × (Q·Kᵀ, softmax, ·V), projection + residual, LayerNorm, fc 128 with SiLU, fc 64 + residual); LayerNorm, fc 16 per token |
| Drawn digits read as the digit asked for, float / INT8 | 95% / 96% of 100 (10 of each, read by a small CNN that scores 97.14% on the MNIST test set) |
| INT8 vs float, the same 100 digits | 0.035 mean absolute pixel difference (the range is 2) |
| RTL vs golden model, 208 inferences | 0 mismatches of 212,992 outputs (8 inputs at random time steps, then 20 steps of each digit 0 to 9) |
| Weights | 100.0 KB |
| Clock cycles per denoising step | 1,300,683 |

```bash
make dit         # compiles it, drawing each digit once with the golden model
make sim-full MEM=build/dit N_FULL=208
```

What the compiler does:

- **Imports** Conv, BatchNormalization (folded into the convolution), Relu,
  MaxPool, Flatten, Gemm / MatMul + Add, and Add as a residual connection
  (folded into the convolution it follows); for transformers, tokens
  (`x.flatten(2).transpose(1, 2)`), a position embedding added to them,
  `nn.Linear` on tokens, LayerNormalization, heads sliced out of Q, K and V,
  Q·Kᵀ and its scale, Softmax, A·V and the heads joined with Concat; for
  decoders, RMSNorm written out (x / sqrt(mean(x²) + ε) · g), SiLU as
  x · sigmoid(x), sigmoid, tanh, and a causal mask added to the scores,
  which turns the K and V projections into KV caches (see
  `model/onnx_io.py` for the exact forms).
- **Rewrites** the network without changing what it computes: convolution
  channel counts are rounded up to a multiple of 8 with all-zero filters
  (LeNet's 6 becomes 8); a leading fully-connected layer gets a densely packed
  input; an even-sized stride-2 first convolution is moved onto a
  space-to-depth input; a first convolution over few channels reads an
  overlap-packed input.
- **Allocates** the four activation buffers: every tensor gets a buffer and
  an address in it, is kept until its last reader has run, and never shares a
  buffer with another operand of a layer that touches it.
- **Quantizes** to INT8 after training, using calibration images.
- **Checks** the result against the hardware's capacity and refuses, with a
  message naming the limit, when the network does not fit.
- **Writes** the memory images plus the outputs of a bit-exact integer model,
  which is what the RTL is compared against.

Requirements on the model: one input; a chain of layers, optionally with
residual connections whose shortcut is an earlier stored tensor, or a
transformer over the pixels of a convolution's output; images
scaled to [0, 1] with no other normalization; a hidden convolution or
fully-connected layer may be followed by ReLU or not (without it the layer is
linear and its output signed, -128..127); raw logits at the end. Anything else is rejected with
an explanation rather than compiled approximately.

The compiler is tested against itself: the networks trained by
`model/train.py` are exported to ONNX and compiled back, and all nine output
files must be byte-identical (`make test-compiler`).

## Synthesis estimate (SKY130, pre-layout)

Yosys + ABC onto the open `sky130_fd_sc_hd` library, typical corner (1.8 V,
25 °C), no wire load. Memories are black-boxed and counted separately.

| Metric | Value |
|---|---|
| Standard cells | 49,787 combinational + 3,219 flip-flops |
| Logic area | 336,498 µm² (0.336 mm²), 24% of it sequential |
| Longest combinational path | 2.7 ns → roughly 375 MHz |
| Time per inference at that clock | MNIST CNN ≈ 23 µs, LeNet-5 ≈ 0.21 ms, CIFAR-10 CNN ≈ 1.1 ms, residual network ≈ 5.7 ms, vision transformer ≈ 3.0 ms, character LM ≈ 55 µs per character |
| Memory as configured | 1,830 kbit: weights 1,049 kbit (2,097,152 weights at 4 bits), 4 × 131 kbit activations, 221 kbit parameters, 20 kbit layer table, 16 kbit activation tables |
| Memory the MNIST CNN alone needs | 107 kbit: weights 66 kbit, 2 × 16 kbit activations, 7 kbit parameters, 1 kbit layer table |

These are logic-synthesis estimates, not sign-off numbers: no placement,
routing or clock tree is in them (with those the path is 6.2 ns, see
[Physical design](#physical-design-stage-3-a-first-step)), there is no SRAM
macro yet (SRAM access time may well set the real clock), and power is not
estimated. Memory, not logic, will
dominate chip area by a wide margin.

The longest path is one of the 9×17 multipliers in the requantization
pipeline.

### 16 and 32 MAC lanes

The datapath's width is a parameter, `P` in `nn_accel` (default 8): P
multipliers, P-byte memory words, channels padded to a multiple of P. With
`LANES=16` or `LANES=32`, the compiler (`--lanes` for `tools/compile.py` and
`model/train.py`), the testbench and synthesis are built for that many lanes,
and each network goes to `build/<network>-p16` or `-p32`. The RTL needed one
fix for each: the first level of softmax's row maximum compared 8 bytes of
the word, and after the fix for 16, 16 bytes. The tree is now written for
any P up to 32, with at most two levels between registers (three in a row
set the clock at 32 lanes). In simulation every network that compiles for
16 or 32 lanes matches the golden model bit for bit:

| Network | Cycles per inference, 8 lanes | 16 lanes | 32 lanes | 16 vs 8 | 32 vs 8 |
|---|---|---|---|---|---|
| MLP | 6,379 | 3,203 | 1,647 | 1.99× | 3.87× |
| CIFAR-10 CNN | 398,166 | 199,126 | 210,710 | 2.00× | 1.89× |
| Residual CIFAR-10 network | 2,164,644 | 1,082,404 | 1,094,244 | 2.00× | 1.98× |
| Character LM, per character | 20,457 | 11,981 | 7,743 | 1.71× | 2.64× |
| MNIST CNN | 8,651 | 10,995 | 21,587 | 0.79× | 0.40× |
| LeNet-5 | 79,807 | 107,429 | 209,783 | 0.74× | 0.38× |
| Vision transformer | 1,113,600 | does not compile (heads of 24 channels) | does not compile | | |
| Diffusion transformer, per denoising step | 1,300,683 | 742,091 | 464,843 | 1.75× | 2.80× |

The lanes split a window's input channels; the outputs are still computed
one at a time. So 16 lanes halve every layer whose windows are several words
long, and nothing else; 32 lanes halve them again, and pad more. The CIFAR-10
networks gain nothing from 32: their first layers have 16 channels, padded
to 32, so the large early layers compute twice the outputs at half the
cycles each. The MNIST CNN and LeNet-5 get slower: their first
layer has 4 and 1 input channels (overlap packing already fills the word),
and its 8 and 6 output channels are padded to 16, which doubles the outputs
of the layer that takes most of their cycles. The language model gains less
than 2× because attention over the 64-token caches and the norms work a byte
at a time. Attention heads and the rows of softmax and LayerNorm must be a
multiple of P channels (the regression networks are scaled by P/8, so that
they test the same word boundaries, and at 32 lanes their token counts and
the first RMSNorm's row by P/16, so that rows of softmax and transposes stay
multiples of P); the trained vision transformer, with heads of 24, does not
compile for 16 or 32 lanes.

Synthesized for 16 lanes: 53,264 combinational cells + 3,853 flip-flops,
376,960 µm² of logic (+12%), longest path 3.2 ns (roughly 313 MHz). ABC
names one of the 8×8 multipliers as the end of that path, which does not
depend on P; what really sets it is not known yet. The memories hold the same
bytes in words twice as wide. The Tang Nano 20K runs 16-lane networks too,
bit-exact on their full test sets (see 16 MAC lanes on the board, under FPGA);
there the 2× pays off for the CIFAR-10 CNN only.

Synthesized for 32 lanes: 68,796 combinational cells + 5,182 flip-flops,
498,409 µm² of logic (48% more than 8 lanes), longest path 4.25 ns (roughly
235 MHz). The path starts at the products and runs through the adder tree,
which sums 32 of them in one stage, a level more than at 16. The 32-lane
build is meant for the Tang Mega 138K's DDR3. At 100 MHz it reads at most
3.2 GB/s of 8-bit weights, the DDR3's whole bandwidth, so weights may come
to set the speed. The DDR3 fetcher passes at 32 lanes too: there a 256-bit
beat is exactly one word. The Tang Nano 20K does not take 32 lanes, and the
GPU executor, which reads P from `meta.hex`, has not been run at 32.

### History

Every row was re-synthesized with the current flow, so the columns are
comparable.

| Version | Path | Logic area | MLP cycles | CNN cycles |
|---|---|---|---|---|
| 1. Single-cycle requantization, adder chain in the dot product | 5.2 ns | 101,378 µm² | 6,929 | n/a |
| 2. 3-stage MAC pipeline, multi-cycle requantization | 3.1 ns | 87,594 µm² | 7,389 | n/a |
| 3. Convolution (window addressing, wider layer table) | 3.0 ns | 102,592 µm² | 7,389 | 47,072 |
| 4. Post unit overlaps the next output | 3.0 ns | 108,403 µm² | 6,460 | 20,051 |
| 5. Feed-forward post pipeline, back-to-back outputs | 2.6 ns | 142,011 µm² | 6,377 | 11,352 |
| 6. Padding, max pooling, per-channel requantization | 2.6 ns | 141,917 µm² | 6,379 | 11,355 |
| 7. Larger memories (2,048-word buffers, 256 parameter words) | 2.6 ns | 142,457 µm² | 6,379 | 11,355 |
| 8. Overlap-packed input (compiler only, same hardware) | 2.6 ns | 142,457 µm² | 6,379 | 8,651 |
| 9. Residual connections (third buffer, shortcut add, 16 layers) | 2.6 ns | 157,263 µm² | 6,379 | 8,651 |
| 10. Layers without ReLU (signed activations) | 2.7 ns | 158,536 µm² | 6,379 | 8,651 |
| 11. Products of two activations, transpose, four buffers with addresses | 2.7 ns | 168,169 µm² | 6,379 | 8,651 |
| 12. Softmax | 2.7 ns | 231,289 µm² | 6,379 | 8,651 |
| 13. LayerNorm | 2.7 ns | 323,813 µm² | 6,379 | 8,651 |
| 14. Per-pixel bias, 64 layers | 2.7 ns | 324,267 µm² | 6,379 | 8,651 |
| 15. 4,096 parameter words | 2.7 ns | 324,216 µm² | 6,379 | 8,651 |
| 16. Causal softmax, KV cache writes | 2.7 ns | 334,776 µm² | 6,379 | 8,651 |
| 17. RMSNorm, activation tables | 2.7 ns | 335,133 µm² | 6,379 | 8,651 |
| 18. Datapath width a parameter (shown: 8 lanes) | 2.7 ns | 335,099 µm² | 6,379 | 8,651 |
| 19. Up to 4,096 outputs | 2.7 ns | 335,402 µm² | 6,379 | 8,651 |
| 20. Current: 4-bit weights, 320-bit layer descriptor | 2.7 ns | 336,498 µm² | 6,379 | 8,651 |

What each step changed in the RTL:

- **2**: the dot product registers its 8 products and sums them in a balanced
  tree; `acc × M` uses one 9×17 multiplier over four cycles instead of a 32×17
  multiplier, with round / shift / clamp in their own cycles; layer parameters
  are latched once per layer; the adders are shared explicitly.
- **3**: no new datapath, only address counters and a wider layer table
  (4 × 144 bits of registers).
- **4**: the controller is split into a front end (addresses) and a post unit
  (requantize + write back) that run concurrently; the bias becomes the
  accumulator's initial value instead of a separate add.
- **5**: the post unit becomes a pipeline that accepts a new sum every cycle
  (four 9×17 multipliers instead of one reused four times), which removes the
  minimum spacing between outputs and the set-up cycle before each one; memory
  outputs are registered before the multipliers. The CNN's drop from 20,051
  cycles also needs the space-to-depth input, which is a model change: with
  the old network this hardware takes 18,112.

- **6**: out-of-image words are zeroed as they are read (padding); a lane-wise
  maximum path writes pooled words directly; bias, multiplier and shift come
  from one parameter word per output channel and travel with the output. The
  layer table moves from registers to a small memory and grows to 8 entries,
  which is why the logic area does not rise.

- **8**: no RTL change. The compiler packs several input pixels into each word
  and uses the pointer steps the hardware already had. LeNet-5 drops from
  205,247 to 79,807 cycles and the CIFAR-10 CNN from 447,318 to 398,166.

- **9**: a third activation buffer, with each layer naming the buffers it
  reads and writes instead of alternating; a shortcut path in the post
  pipeline (one more multiplier and a shifter) that adds another layer's
  output before the clamp; a layer table of 16 entries. Logic grows by 10%.

- **10**: a layer can skip its ReLU (the `lin` bit of the descriptor): its
  output saturates to -128..127 instead of 0..127. Every stored activation is
  now read as signed, which changes nothing for a tensor after ReLU (0..127
  reads the same), so max pooling compares and the shortcut is multiplied as
  signed. This is the first step towards transformers, whose residual stream
  and Q, K, V are signed. Synthesized with the same Yosys, the previous
  version is 157,616 µm² and 2.61 ns, so the change costs about 900 µm².

- **11**: the second operand of the multipliers can be read from an
  activation buffer instead of the weight memory, kernels `w_cstride` words
  apart, so a layer multiplies two activations: Q·Kᵀ, and attention·V
  (one head at a time, by choosing the channels and the pixels each side
  reads). With `eye` the first operand is the identity matrix, generated
  instead of read, which writes the second operand transposed (Vᵀ, exactly).
  Outputs are written from `dst_base` with `dst_pstride` words per pixel, so
  each head writes its channels of one concatenated tensor, and the shortcut
  is read from `skip_base`. A fourth buffer; every buffer can hold several
  tensors. The layer table grows to 256 bits. Logic grows by 6%.

- **12**: a softmax unit. A layer with `smax` reads each pixel's channels
  three times: one word per cycle for the maximum, through a pipelined max
  tree, then one byte per cycle to sum e = 2^(−(m−x)·K/2^KS), from a 32-entry
  table and a shift, then once more to write e · R, where R = ⌊127·2³¹ / sum⌋
  comes from a restoring divider, one bit per cycle, between the two byte
  passes. Every step is one operation per pipeline stage, so the unit is not
  slower than the MAC. Logic grows by 38%, most of it the divider, the
  multipliers for (m−x)·K and e·R, and their pipeline registers; a smaller
  unit would share the MAC's multipliers, at the cost of more control.

- **13**: LayerNorm, on the softmax unit's two byte passes. The first sums x
  and x² over a pixel's channels; then D = C·ΣX² − (ΣX)² (C² times the
  variance) by shift and add, q = √(D·2¹⁶) one bit per cycle, q shifted up
  to bit 23, and R = ⌊(2³⁸−1)/q⌋ from the softmax divider. The second pass
  writes y = clamp((z·G + B) >> S), where z = (C·x − ΣX)·R, shifted, is the
  normalized value times 256, and G, B, S (γ, β and a shift) are a
  parameter word per channel. Every multiply in it is unsigned, with the
  offsets folded into per-row constants and into B. Logic grows by 40%.
  The first version was 10% slower than the MAC: it shared registers with
  the softmax datapath, whose fanout grew; giving it its own copy of R and
  its own squaring multiplier, and making D by shift and add, fixed that.

- **14**: no new datapath. The layer table grows to 64 entries (two more
  bits of layer counter), and the activation buffers can be preloaded like
  the weights. The compiler stores a per-pixel bias (a position embedding)
  as an int8 constant tensor in a buffer it keeps for the whole run, and the
  shortcut path adds it. Logic grows by 0.1%.

- **15**: no new datapath. The parameter memory grows from 512 to 4,096
  words (three more address bits; the descriptor's 12-bit `b_base` already
  reached that far), because the vision transformer needs 2,802: one per
  output channel of every layer, products and LayerNorms included. The
  logic is the same within mapper noise.

- **16**: decoding with a KV cache. A new input, `tok_pos`, is the position
  of the first token of the input. A causal softmax (`causal`) leaves out
  channels c > row + tok_pos: they become −128 on the way into the max tree
  and e = 0 in the byte pass, so they get 0. A layer with `kv` writes its
  output pixel p as row tok_pos + p of its tensor (dst_base + tok_pos ·
  dst_pstride, made by shift and add in up to 12 cycles); one with `kvt`
  writes it transposed, every output byte on its own to byte tok_pos + p of
  pixel j, through new byte enables on the activation buffers. That is how
  V goes straight into a Vᵀ cache, which A·V reads, without transposing the
  whole cache for every token. The descriptor had no free bits, so `org` and
  `step_y` lose their two top bits (addresses are 14 bits, more than
  `A_AW` = 11 needs). Logic grows by 3%.

- **17**: RMSNorm is one bit (`rms`) that keeps the LayerNorm unit's row
  sum at 0. Activation tables are a new memory of 8 × 256 bytes, outside
  the logic: the clamp is computed combinationally and addresses the table
  in the same cycle it is registered, so the looked-up byte is ready when
  the clamped one would be, and no network takes a cycle more. `org` and
  `step_y` shrink to 12 bits, like every other address field (they were
  wider than any address), to make room for the three fields. Logic grows
  by 0.1%.
- **18**: the width `P` becomes a build option (16 lanes, above). At 8
  lanes only softmax's row maximum changes form (pairwise maxima first),
  which is the same logic.
- **19**: up to 4,096 outputs instead of 256: the output index and the
  argmax widen from 8 to 12 bits, for the diffusion transformer's 1,024 raw
  outputs (below).
- **20**: 4-bit weights (`w4`, under Bring your own model). The weight
  pointer gains a bit and counts half words in a 4-bit layer; the memory
  address is the pointer shifted right, and a registered copy of its low bit
  selects the nibbles, sign-extended, in front of the same multipliers. The
  descriptor widens from 256 to 320 bits for the one new bit, leaving 63
  spare. Logic grows by 0.3%.

Step 5 trades area for speed: 31% more logic for a 13% shorter clock period
and, on the CNN, 43% fewer cycles.

A note on the flow. Yosys and ABC defaults are area-oriented and turn adders
into ripple-carry chains, which made the very first estimate read 12.2 ns and
later made results jump between revisions for no RTL reason. `syn/synth.sh`
maps adders to Kogge-Stone, skips Yosys' built-in generic ABC pass (`-noabc`)
and uses a delay-oriented ABC script (`syn/abc.script`).

## FPGA (stage 2, in progress)

`fpga/tangnano20k` is a self-contained demo for the Sipeed Tang Nano 20K
(Gowin GW2AR-18): on power-up it loads one test image from ROM into the
accelerator, runs the network, and shows the predicted class on the LEDs. A
button press runs it again. Over the board's USB serial port a host can also
send any image and get back the class and every logit, which allows the
same bit-exact comparison on hardware that the testbench makes in simulation.

The design is built around one compiled network. The compiler writes a small
header (`net_params.vh`) with that network's exact memory sizes, and the
memories are made that deep and no deeper, instead of the next power of two:

```bash
make fpga                       # the default MNIST CNN
make fpga NET=build/cifar10     # any compiled network
```

All three example networks fit the board with the open-source flow (Yosys,
nextpnr-himbaechel, gowin_pack):

| | MNIST CNN | LeNet-5 | CIFAR-10 CNN |
|---|---|---|---|
| Block RAM (of 46) | 16 | 44 | 42 |
| LUT4 (of 20,736) | 7,623 | 8,389 | 7,993 |
| Timing (54 MHz required) | 76 MHz | 78 MHz | 69 MHz |
| Routed netlist in gate-level simulation | pass | pass | pass |
| On the board: test images, mismatches with the golden model | 10,000, 0 | 10,000, 0 | 10,000, 0 |
| On the board: accuracy | 98.60% | 98.89% | 80.54% |
| Accelerator cycles per inference, read from the board | 8,651 | 79,807 | 398,166 |
| Inference time at 54 MHz | 0.16 ms | 1.48 ms | 7.37 ms |
| Round trip per image over the 3 Mbaud UART | 6.0 ms | 32.1 ms | 42.4 ms |

Every logit matches, so the accuracy on the board is the INT8 accuracy, and
the cycle counts the board reports are exactly the simulated ones. About
3,700 of the LUTs are the units added for transformers (products of two
activations, softmax, LayerNorm, the KV cache), there even in networks that
do not use them. The round
trip is mostly the UART: an MNIST image is 1,569 bytes, a CIFAR-10 image
9,249.

The design runs at 54 MHz: the GW2A's PLL doubles the board's 27 MHz
crystal (`fpga/tangnano20k/clkgen.sv`), and the reset is held until it
locks. `make fpga FREQ=27` builds for the crystal alone, which halves the
speed and nothing else (before the PLL was added, every network above
passed its full test set on the board at 27 MHz). The UART divider, the command timeout and the SDRAM
power-up wait and refresh interval follow the clock, and `'H'` reports it,
which `host.py` uses to turn cycles into milliseconds.

The residual network's weights (130.8 KB) need more block RAM than the
device has, so it runs with its weights in the 64 Mbit SDRAM inside the
GW2AR-18 (`make fpga NET=build/resnet SDRAM=1`). The accelerator then keeps
a ring of weights on chip, the largest layer (4,608 words) rounded up to
whole block RAMs (5,120 words), which the wrapper keeps filling from SDRAM
with the layers in order while they run (see text generation below for how
much that saves). The SDRAM is volatile, so
after loading the bitstream the host sends the weights once
(`tools/host.py weights`, 0.43 s at 3 Mbaud), or the board reads them from
its flash (standalone mode, below); there is no demo image in ROM in this
mode. On the board:

| Residual CIFAR-10 network, weights in SDRAM | |
|---|---|
| Block RAM (of 46) | 44 |
| LUT4 (of 20,736) | 10,071 |
| Timing (54 MHz required) | 73 MHz |
| Routed netlist in gate-level simulation | pass (`build/restest`; the full network was not simulated at gate level) |
| On the board: test images, mismatches with the golden model | 10,000, 0 |
| On the board: accuracy | 87.72% |
| Accelerator cycles per inference, read from the board | 2,177,986 (2,164,644 computing, 13,342 waiting for weights) |
| Inference time at 54 MHz | 40.3 ms |
| Round trip per image over the 3 Mbaud UART | 74.1 ms |

Waiting for weights costs 0.6% on top of the computation (1.6% when every
layer was copied in while the accelerator waited). The SDRAM
controller (`fpga/sdram.sv`) keeps a row open and streams one 32-bit word
per cycle within it, so a layer arrives at about 1.05 cycles per 32-bit
word, row changes and refreshes included. (The first version opened and
closed a row for every word, about 9 cycles each, and cost 14%.) The
cycle count in this mode includes the waiting, and depends slightly on where
SDRAM refreshes fall, so it is not exactly the simulated one. To fit the
cache, the per-channel parameters are built from logic instead of block RAM
when there are at most 512 of them, as here.

The vision transformer runs the same way (`make fpga NET=build/vit SDRAM=1`):
its 80.4 KB of weights also exceed the block RAM left beside its buffers.
Its 2,802 parameter words stay in block RAM (9 blocks); as logic they cost
6,900 LUTs and brought the clock down to 56 MHz.

| Vision transformer, weights in SDRAM | |
|---|---|
| Block RAM (of 46) | 33 |
| LUT4 (of 20,736) | 11,392 |
| Timing (54 MHz required) | 66 MHz |
| Routed netlist in gate-level simulation | not simulated (`make fpga-sim` passes on the RTL, weights in SDRAM) |
| On the board: test images, mismatches with the golden model | 10,000, 0 |
| On the board: accuracy | 80.56% |
| Accelerator cycles per inference, read from the board | 1,114,736 (about 1,113,600 computing, 1,184, 0.1%, waiting for weights; 1.9% before loading overlapped computing) |
| Inference time at 54 MHz | 20.6 ms |
| Round trip per image over the 3 Mbaud UART | 50.1 ms |

**Text generation.** The character-level language model runs the same way
(`make fpga NET=build/charlm SDRAM=1`), one character per inference. Before
each `I` the host sets the character's position with `T`; the KV caches stay
in the activation buffers from one inference to the next. `tools/host.py
generate` feeds the prompt, then each predicted character back in (greedy),
and when the 64-character context is full starts again at position 0 with
its last 32 characters. `tools/host.py run` sends the compiled test tokens:
8 passages of the validation text and the greedy continuations of two
prompts, 640 inferences.

| Character-level language model, weights in SDRAM | |
|---|---|
| Block RAM (of 46) | 42 |
| LUT4 (of 20,736) | 10,807 |
| Timing (54 MHz required) | 63 MHz |
| Routed netlist in gate-level simulation | not simulated (`make fpga-sim` passes on the RTL, weights in SDRAM) |
| On the board: tokens, mismatches with the golden model | 640 (128 of them generated), 0 |
| Accelerator cycles per character, read from the board | 26,502: 20,460 computing, 6,042 (22.8%) waiting for weights |
| Time per character at 54 MHz | 0.49 ms (about 2,040 characters per second) |
| Round trip per character over the 3 Mbaud UART | 6.0 ms |

Written by the board (`host.py generate --prompt "ROMEO:" --n 400`, the
first 400 characters):

```
ROMEO:
What she should be so man a stand of the sea
That the words of the sear of the courtession of the season of the courtess
That the state of the world of the season of the courtesy.

CLARENCE:
The shall be so many that we shall be so much our sound.

CLARENCE:
I will not the strange of the consent of the world.

KING RICHARD III:
What well, the shall be so many to the company.
```

This is the regime of LLM decoding: each weight is used once per token, so
every character reads all 111,168 bytes of weights from SDRAM, where the
vision transformer uses each weight on 64 tokens. Loading them all takes
about 29,100 cycles, 3.82 bytes per cycle, 95% of the 4 bytes the 32-bit
SDRAM delivers per cycle. Computing takes 20,460 cycles: 13,896 for the MACs
over the weights (one 8-weight word per cycle), the rest for attention over
the 64-token caches, the norms and softmax, and draining the pipeline
between 45 layers.

At first the wrapper copied each layer into the weight memory while the
accelerator waited, and a character took the sum of the two, 49,579 cycles.
Now the weight memory is a ring with a write port of its own (block RAM in
semi-dual-port mode), and the wrapper fetches the layers into it one after
another, cycling through the network, as far ahead as the ring has room
without overwriting the layer that is running; a layer starts as soon as its
last word is in. The accelerator addresses each layer from the ring offset
the wrapper hands over with it, wrapping at the end of the ring, which need
not be a power of two. The ring is the largest layer (1,088 words) rounded
up to whole block RAMs, 2,048 words, so it costs no block RAM. Fetching also
continues between characters, while the board waits for the host, so a
character starts with its first layers already in. A character now takes
26,502 cycles, 1.87 times fewer; the accelerator still waits 6,042 of them
for weights. The ring's size is what limits it: a 1,088-word ring
gave 35,800 cycles in simulation, and a 3,072-word one 24,400, which needs
4 more block RAMs than there are. Characters sent back to back with no pause in between could not
go below the time to load all the weights, about 29,100 cycles: at one
multiply per weight byte, the SDRAM feeds 4 MACs per cycle to an array that
does 8. The 6.0 ms round trip is the USB bridge's latency, the same as for
the MNIST CNN, not the board.

**4-bit weights on the board.** The model trained with 4-bit weights
(`make charlm4`, `make fpga NET=build/charlm4 SDRAM=1`) streams 57,664 bytes
per character instead of 111,168, and the SDRAM keeps up with the MACs
again. At 16 lanes, where the 8-bit model waited for weights more than half
the time, a character takes 2.15 times fewer cycles: 12,187 instead of
26,153. The ring holds the largest layer in half the words, which saves four
block RAMs at 8 lanes.

| Character LM, 4-bit weights in SDRAM | 8 lanes | 16 lanes |
|---|---|---|
| Block RAM (of 46) | 38 | 42 |
| LUT4 (of 20,736) | 11,233 | 13,451 |
| Timing (54 MHz required) | 68 MHz | 66 MHz |
| Routed netlist in gate-level simulation | not simulated (`make fpga-sim` passes on the RTL, weights in SDRAM) | not simulated |
| On the board: tokens, mismatches with the golden model | 640 (128 generated), 0 | 640, 0 |
| Accelerator cycles per character, read from the board | 20,644 (183, 0.9%, waiting for weights) | 12,187 (202, 1.7%) |
| The same with 8-bit weights | 26,502 (22.8%) | 26,153 (54.2%) |
| Time per character at 54 MHz | 0.38 ms | 0.23 ms (about 4,400 characters per second) |

**Image generation.** The diffusion transformer runs the same way
(`make fpga NET=build/dit SDRAM=1`). `tools/host.py diffuse --digits
0123456789` runs the DDIM sampler on the host and sends the model's input to
the board at each step; the board returns all 1,024 outputs. With the
digits and seed the compiler drew, it also checks every output against the
golden model. The wrapper's reply buffer used to be read combinationally, so
Yosys built it from LUT RAM; at 1,024 32-bit outputs that no longer fits.
It is now read one cycle later, from block RAM. The output index widened
from 8 to 12 bits (4,096 outputs).

| Diffusion transformer, weights in SDRAM | 8 lanes | 16 lanes |
|---|---|---|
| Block RAM (of 46) | 36 | 40 |
| LUT4 (of 20,736) | 10,521 | 12,597 |
| Timing (54 MHz required) | 72 MHz | 65 MHz |
| Routed netlist in gate-level simulation | not simulated (`make fpga-sim` passes on the RTL, weights in SDRAM) | not simulated |
| On the board: inferences, mismatches with the golden model | 200 (20 steps of the digits 0 to 9), 0 | 200, 0 |
| Accelerator cycles per denoising step, read from the board | 1,307,590 (6,476, 0.5%, waiting for weights) | 742,618 (96 waiting) |
| Time per step at 54 MHz | 24.2 ms | 13.8 ms |
| Time per digit (20 steps) at 54 MHz | 0.48 s | 0.28 s |
| Round trip per step over the 3 Mbaud UART | 85 ms | 74 ms |

Drawn by the board, 16 lanes (`host.py diffuse`, seed 0):

![The digits 0 to 9, drawn by the diffusion transformer on the Tang Nano 20K](docs/dit_board.png)

This is the opposite regime to the language model. The weights are the same
size (100 KB against 109 KB) and come from SDRAM the same way, but each one
is used on 64 tokens per step instead of one, so the accelerator computes
for 1.3 million cycles while the next layers stream in, and waits for
weights 0.5% of the time instead of 23%. With twice the lanes the time per
step almost halves, where the language model's hardly moved. Of the 85 ms
round trip, 24 ms are computing and 24 ms carry the 7 KB of input and
output at 3 Mbaud; the rest is the host and the USB bridge.

The SDRAM read data is sampled 2.5 cycles after the READ command at 54 MHz
(on the falling edge) and 2 cycles after it at 27 MHz. The board's clock and
data paths add several nanoseconds, which is a whole extra half cycle at
54 MHz: scanning every half-cycle sampling point on the board, only 2.5
cycles reads correctly at 54 MHz (2.0 reads nothing, 3.0 a quarter of the
words wrong), and 2.0 and 2.5 both work at 27 MHz.

`tb_nn_accel` checks the same mechanism without an FPGA: `make sim WEXT=1`
builds the accelerator with `W_EXT` set and has the testbench play the
loader, layer by layer, from `wseg.hex`, which the compiler now writes next
to the weights. `make sdram-test` builds a separate bitstream that writes and
reads back the whole SDRAM (8 MB in 0.08 s); it passes on the board.

**DDR3, for the next board (simulation only): the fetcher.** The Tang Mega 138K Pro's
DDR3 sits behind Gowin's DDR3 IP, whose user side moves one 256-bit beat per
100 MHz cycle (3.2 GB/s). `fpga/ddr3_fetch.sv` fills the same weight ring from
it: it reads beats in layer order and unpacks them, one ring word a cycle. A
weight word can start at any DDR3 word (`w_org`), so a segment may start
mid-beat. It issues a read only when its FIFO has room for the data, because
the IP cannot be told to wait. It also uploads weights by packing them into
beat writes. `tb/ddr3_model.sv` stands in for the IP. It was written from the
IP's port list and Sipeed's DDR3 test for the board, not from Gowin's
documentation. It models calibration, refresh, row changes, random stalls and
in-order read data, and counts any protocol slip as an error. Its timing is
a guess, so the board will have the last word. `make sim DDR3=1 W_RING=1`
runs a network through both with a ring the size of its largest layer. The testbench uploads
the weights twice, the second time one word further on, while reads may be
in flight. Every logit matched for the residual test network, the 4-bit test
network, the language model, and its 4-bit version at 16 lanes, under 40%
random stalls and read latencies from 1 to 2,000 cycles. 14 deliberate
mistakes in the fetcher were all caught.

**The Tang Mega 138K Pro design (built, not yet run).** `fpga/tangmega138k/`
puts that fetcher on the board: `top.sv` is the PLL (the board's 50 MHz to a
100 MHz reference and the 400 MHz memory clock), Gowin's DDR3 IP and
`core.sv`, which runs on the IP's 100 MHz user clock and holds the
accelerator with streamed weights, the fetcher and the Tang Nano's UART
protocol at 8, 16 or 32 lanes. The UART runs at 2 Mbaud, because 3 Mbaud
does not divide 100 MHz. A new command, `S`, says whether the DDR3 is
calibrated; weights sent before that are ignored. Until a result is shown,
two LEDs show the PLL's lock and the calibration. `make mega-sim
NET=build/<net>` runs the core with the DDR3 model, and `make mega-top-sim`
the top level with stand-ins for the PLL and the IP; every logit matches at
8, 16 and 32 lanes, with the smallest rings, 40% stalls and a read latency
of 2,000 cycles. Of 20 deliberate mistakes, 18 were caught. `make mega`
builds the bitstream with Gowin EDA (`MEGA_HOST=user@host` runs it on
another machine over ssh); the DDR3 IP is generated during the build and is
not in this repository. The 4-bit character LM at 32 lanes takes 12% of the
logic, 158 of 340 block RAMs and 29 of 298 DSP blocks. It meets
timing, just: the user clock reaches 100.01 MHz where the IP needs 100 MHz,
with no setup or hold violation at the tool's slow and fast corners (the
residual test network at 8 lanes: 100.03 MHz). It was 72.2 MHz at first,
held there by one path, the fetcher's decision to read, 19 levels of logic;
that decision now hangs on a registered count of the ring's free words, the
count of words in the ring that stops the address walk comes from a register
too, and the buffers' writes go through a register of their own (`WR_REG`).
After that the result is a matter of placement: the tool has no seed, a
small change to the design moves it between 82 and 100 MHz, and it is the
tool's placement option 4, not its default, that gets there (the default:
96.9 MHz), so there is no margin to speak of.
The board has not arrived, so calibration, the IP's handshake, the reset
button's polarity and the UART are all still to be confirmed there.

**Streaming a layer through a ring smaller than it.** A large model's layers
do not fit on any FPGA: one of Qwen2.5-0.5B's MLP matrices is 4.4 MB at
8 bits, and the 138K has about 750 KB of block RAM in all. With `W_STREAM`
the accelerator no longer waits for a whole layer. The fetcher hands a layer
over as soon as it is asked for and reports how many of its words are in
(`wl_have`); the walk stops for a cycle whenever the next weight word is not.
The accelerator reports how many words it is done with (`wl_free`), and the
fetcher writes the next words over them. A layer with one output pixel (a
fully connected layer, or any layer of a decoder producing one token) reads
its weights once, in order, so it may be longer than the ring. A layer with
several output pixels (a convolution, a prompt of several tokens) rereads
them for every pixel, so it must still fit. `make sim DDR3=1 W_RING=0` uses
the smallest ring that works (`tools/min_ring.py`): 17 words for the
character LM, whose largest layer is 1,088. Every logit matches there too.
So small a ring holds less than the DDR3's read latency's worth of words,
and the LM waits for weights a third of the time. At 64 words it does not
wait at all. Prefill of a model whose layers do not fit would need the loop
order changed, each weight word applied to every token before the next.
Of 15 deliberate mistakes in the streaming logic, 13 were caught. The
other two cannot change a result: one only delays prefetching after an
upload, the other gives up a cycle of margin between a read and the write
over that word, which the simulation's memory resolves in the read's favour
(the board's block RAM may not).

**Standalone operation.** The board runs without a computer. Every build
(`FLASH=1`, the default) can read the 8 MB SPI flash the FPGA boots from:
after configuration its pins (59-62) are user IO, which `gowin_pack
--mspi_as_gpio` arranges. `make fpga-flash-data` writes a header, the
network's weights and its first `FLASH_IMAGES` (10) test images to the flash
at 4 MB, clear of the bitstream at 0 (`tools/host.py flashimg` makes the
file). At power-up the wrapper reads the header and, if it describes the
network it was built for, plays the flash into its command receiver as if a
host had sent it: the weights with `W` (SDRAM builds), then image 0 with `I`.
Each press of S1 plays the next image, wrapping, and the LEDs show its
class; `N` over the UART does the same as a press, which is how the board is
tested without someone at the button (`tools/host.py play`). Replies still
go out on the UART, and UART commands keep working. Without a matching
header nothing changes. The SPI clock is 13.5 MHz, so the residual
network's 130.8 KB of weights take about 0.08 s to read (calculated).
On the board, with the bitstream written to flash too (`make fpga-flash`)
and the FPGA reconfigured from it: the MNIST CNN and the residual network
(weights to SDRAM from flash, no host upload) each stepped through their 10
flash images with `N`, every logit matching the golden model, and the MNIST
CNN also passed 200 images over the UART with the same bitstream. After
unplugging and replugging the board, the residual network ran image 0 by
itself (the first cycle query returned a full inference, 2,198,725 cycles,
before anything was sent), with its weights copied from flash into the
empty SDRAM; `N` then stepped through all 10 images, every logit matching.
One press of S1 advanced exactly one image (the LEDs showed its class, 8,
and a following `N` played the image after it), and the release did
nothing. `make flash-test` builds a small bitstream that returns the flash's
JEDEC ID and any range of it over the UART; it read back a 4 KB pattern
written with openFPGALoader.

Sizing matters: with power-of-two memories the CIFAR-10 network needs about
48 block RAMs and does not fit. Overlap packing costs some of that back: the
input is stored with its padding (34×34 instead of 32×32 words for CIFAR-10),
which pushes one buffer and the demo ROM past 1,024 words, so the two larger
networks now use most of the board (35 → 42 and 41 → 44 block RAMs).
`tools/compile.py --no-overlap` trades the cycles back for memory.

**HDMI output.** The board has an HDMI connector, and a build with
`HDMI=1` shows on a monitor what a network draws: 640x480 at 60 Hz in DVI
signalling (no audio, no InfoFrames), a test pattern or a 160x120 frame
buffer shown four times enlarged, one byte a pixel, a grey level or a
colour (red 3 bits, green 3, blue 2). The host writes the buffer through the
UART (`'F'` and 19,200 bytes, 64 ms at 3 Mbaud; `'M'` picks what is shown),
and `tools/host.py --hdmi diffuse` sends the ten digits after every
denoising step, so the monitor shows them forming out of noise. The
accelerator does not know the buffer exists: the sampler runs on the host,
as before, and so does the conversion to pixels. `fpga/hdmi.sv` holds the
picture (`hdmi_video`: timing, pattern, frame buffer, TMDS encoders) and
`fpga/tangnano20k/hdmi_phy.sv` the board's part: the second rPLL makes the
126 MHz bit clock from the 27 MHz crystal, `CLKDIV` the 25.2 MHz pixel
clock, and four `OSER10` serializers behind true-LVDS output buffers send
the three colour channels and the clock. The frame buffer is a dual-clock
block RAM, 10 of the board's 46: the diffusion transformer takes the other
36, so that build uses all of them (54% of the LUTs; 59.0 MHz for the 54 MHz
clock). `make hdmi-sim` runs a small design with only the picture and a UART
(`fpga/tangnano20k/hdmi_test.sv`, `tools/hdmi_host.py`; `make hdmi-test`
builds it: 1,129 LUTs) under a monitor of its own (`tb/hdmi_monitor.sv`),
which decodes the three 10-bit streams with a decoder written from the
specification and compares the timing (800 x 525 in all, both syncs) and
eleven frames of pixels, 3,379,200, with the pattern and with frames sent
through the UART; 42 of 42 deliberate mistakes fail it. `make fpga-sim
HDMI=1` puts the same monitor on the whole wrapper. On the board the
diffusion build drew the ten digits with every logit of the 200 inferences
equal to the golden model's, and all 20 frames were taken (18.3 s in all);
a monitor on the connector showed the digits 0 to 9, and a colour frame sent
with `tools/hdmi_host.py demo` as it was drawn (rings of colour, the white
frame on all four sides, the corner mark at the top left). The test pattern
was not looked at on a monitor.

**16 MAC lanes on the board.** The wrapper takes a network compiled for 8
or 16 lanes (`make fpga NET=build/cifar10-p16 SDRAM=1`): a word is
`NET_LANES` bytes in the UART frames, the flash image (whose header now
records the lanes; 0, as in images written before, means 8) and the demo
ROM, and 4 32-bit SDRAM words instead of 2. `host.py` reads the word size
from `meta.hex`. Block RAM is the limit, and it is the width more than the
bytes: a 128-bit word takes 8 blocks side by side (18 bits each, the 36-bit
mode being excluded), so even a buffer of a few hundred words costs 8. The
16-lane build therefore stores a buffer as two 64-bit halves in one
dual-port block RAM, the high halves `DEPTH` words after the low ones, both
accessed in the same cycle (`SPLIT` in `rtl/sram_sp.sv`), where that takes
fewer blocks: 4 instead of 8 below 512 words, 12 instead of 16 at 1,156.
Yosys then maps it to 18-bit ports. One build that split a 1,024-word buffer
(no saving; Yosys chose 9-bit ports) gave wrong logits on the board, every
image, while RTL and gate-level simulation matched; at 18 bits the same
buffer was correct, and `build.sh` now stops if a split buffer gets 9-bit
ports. What the silicon does differently is not known. On the board:

| 16 lanes | MNIST CNN | CIFAR-10 CNN, weights in SDRAM | LeNet-5, weights in SDRAM | Character LM, weights in SDRAM |
|---|---|---|---|---|
| Block RAM (of 46) | 23 | 35 | 39 | 42 |
| LUT4 (of 20,736) | 10,614 | 12,025 | 12,677 | 13,251 |
| Timing (54 MHz required) | 71 MHz | 67 MHz | 66 MHz | 68 MHz |
| Routed netlist in gate-level simulation | pass | not simulated (`make fpga-sim` passes) | not simulated | not simulated (`make fpga-sim` passes) |
| On the board: test vectors, mismatches with the golden model | 10,000, 0 | 10,000, 0 | 10,000, 0 | 640 tokens (128 generated), 0 |
| On the board: accuracy | 98.61% | 80.54% | 98.87% | |
| Cycles per inference, read from the board | 10,995 | 199,140 (14 waiting for weights) | 111,200 (3,771 waiting) | 26,143 (14,159 waiting) |
| The same at 8 lanes, on the board | 8,651 | 398,166 (weights on chip) | 79,807 (weights on chip) | 26,502 (6,042 waiting) |
| Inference time at 54 MHz | 0.20 ms | 3.69 ms | 2.06 ms | 0.48 ms per character |

Only the CIFAR-10 CNN is faster on the board: 3.69 ms instead of 7.37 ms. Its
weights no longer fit next to 16-byte-wide buffers, but the SDRAM keeps up
(14 cycles of waiting). The MNIST CNN and LeNet-5 are slower already in
simulation (their first layer's outputs are padded to 16), and LeNet-5 also
waits for its weights now. The language model computes 1.71 times faster,
but every character still streams all 111 KB of weights from SDRAM, so it
takes about as long as at 8 lanes: the SDRAM, not the MACs, sets its speed.
The residual network does not fit: its largest layer (2,304 words, 24
blocks) and three buffers need 51 blocks. The MNIST CNN at 16 lanes was
retrained with padded output channels, so its accuracy differs slightly.

What has and has not been checked:

- The board wrapper passes in RTL simulation (`make fpga-sim`). The testbench
  plays the host: it pings, sends images over the UART and checks the class
  and every logit, and checks that a stalled command is dropped.
- The placed-and-routed netlist passes in gate-level simulation
  (`make fpga-gatesim`), using behavioural models of the Gowin block RAM and
  multipliers written for this repo. Those models follow Yosys' own mapping
  conventions; they are not vendor models.
- The placed-and-routed netlist of all three networks also receives an image
  over the UART at the real baud rate, returns the golden logits, and reports
  the same cycle count as the RTL.
- **It runs on a physical Tang Nano 20K**, loaded into SRAM with
  `make fpga-load`. `tools/host.py run` sent the whole test set of each
  network in the table over the UART, and every class and every logit matched
  the golden model. So did all 200 test inputs of `build/restest`, the small
  random residual network, which covers the shortcut path and the third
  buffer on hardware (7,979 cycles on the board, as in simulation), and 100
  test inputs of `build/attntest`, two-head attention with softmax
  (products of two activations, a transpose, softmax, heads written into one
  tensor; 7,973 cycles on the board, as in simulation), and 100 of
  `build/lntest`, LayerNorm corner cases (about 37,100 cycles; the count
  varies a little with the data, because normalizing q takes one cycle per
  leading zero), and 100 of `build/vittest`, a two-block vision transformer
  on random weights with a position embedding, 33 layers (30,402 cycles).
  The trained vision transformer ran its whole test set with its weights in
  SDRAM (above), the character-level language model generated text
  with its KV caches in the buffers, every logit of 640 tokens matching,
  and the diffusion transformer drew digits, every output of 200 denoising
  steps matching, at 8 and at 16 lanes.
- The LEDs and the button work on the board. After power-up the LEDs show
  the demo image's class (led[0], the LED next to button S1, is the least
  significant bit); after an image of another class arrives over the UART,
  pressing S1 brings the demo result back. The button's polarity is still
  unknown, which does not matter because the wrapper re-runs on any change.
  The bitstream has been written to flash and runs from it (standalone
  operation, above).
- The board results in the tables above (accuracy, cycles, round trips)
  were measured before the flash logic was added; the datapath did not
  change. The LUT and timing figures are those of the current build.

UART protocol (8N1, 3,000,000 baud by default; `BAUD=<rate> make fpga` and
`host.py --baud` to change; 1M, 1.5M and 3M baud were tested on the board):

| Host sends | Board replies |
|---|---|
| `P` | `K` |
| `I` + 196 input words, 8 bytes each, little-endian | class (1 byte) + 10 logits, int32 little-endian |
| `C` | clock cycles the accelerator was busy in the latest run, uint32 little-endian |
| `H` | the clock frequency in Hz, uint32 little-endian |
| `L` | of the busy cycles of the latest run, those spent waiting for weights from SDRAM, uint32 little-endian |
| `T` + 2 bytes, little-endian | `K`; the `tok_pos` of the following runs (0 after reset and for the demo image), for a decoder with a KV cache |
| `W` + every weight word, 8 bytes each, little-endian (`SDRAM=1` builds only) | `K` |
| `N` (standalone mode, with data in the flash) | as for `I`: plays the next image from the flash, like S1 |

A command that stalls for 125 ms is dropped, so a lost byte cannot leave the
link out of step.

The build restricts block RAMs to 18-bit data. In the 36-bit single-port mode
nextpnr reports hold violations on every such block, for every placement;
whether those are real or a timing-model artifact is not established.

## Running a compiled network on a GPU

`gpu/` runs a compiled network on a GPU through Vulkan compute, from the same
memory images the testbench and the FPGA build read (`cfg.hex`, `weights.hex`,
`params.hex`, `act.hex`, `buf<a..d>.hex`, `images.hex`, `tokpos.hex`), and
checks every logit against `golden_logits.hex`. `gpu/layer.comp` executes one
layer descriptor per dispatch the way the RTL does (the same steps as
`hardware_run` in `tests/test_compiler.py`): the window walk from the
descriptor's address fields, 8- and 4-bit weights or a w operand from a
buffer, the identity of a transpose, requantization with the shortcut, the
activation tables, softmax, LayerNorm and RMSNorm, max pooling, and outputs
written `dst_pstride` apart into four buffers. Like the hardware it runs the
inputs in order and never clears the buffers, so a decoder's KV caches carry
over. It needs Linux with a Vulkan driver, `glslc`, `g++` and `libvulkan-dev`:

```bash
make gpu-run NET=build/charlm4      # GPU_N=<count> for the first inputs only
```

On 2026-12-05, on an AMD Radeon Pro 560 (a 2017 laptop GPU), every network
below gave every logit of the golden model, and so of the RTL: the MNIST CNN,
MLP and `stress` (10,000 images each), LeNet-5 (10,000), the CIFAR-10 CNN,
residual network and vision transformer (32 each), `restest`, `signtest`,
`attntest`, `smtest`, `lntest`, `vittest`, `normtest`, `w4test` (200 each),
`lmtest` (208 tokens), `lmptest`, both character-level language models (640
tokens each), the diffusion transformer (208 denoising steps, 212,992
logits), and at 16 lanes the MNIST CNN, `restest`, `vittest`, `w4test` and
the 4-bit language model. Five of them gave the same on the laptop's Intel HD
Graphics 630. To check that the comparison catches errors, 19 deliberate
mistakes were put into copies of the shader (rounding, the shortcut's shift,
the nibble order, a KV cache's position, the causal mask, softmax and
LayerNorm arithmetic, the identity, linear outputs, padding, ...); 16 failed
their network. Of the other three, one cannot change a result (a shift used
only when the multiplier is 0), and two are not reached by any network: max
pooling over padding, and the zero bytes after a layer's last channel.

| Network | GPU, per input | Board at 54 MHz, 8 lanes |
|---|---|---|
| MNIST CNN | 1.0 ms | 0.16 ms |
| LeNet-5 | 1.6 ms | 1.5 ms |
| Character LM, 4-bit weights | 4.9 ms per character | 0.38 ms |
| Diffusion transformer | 7.0 ms per step | 24 ms |
| Vision transformer | 7.1 ms | 21 ms |
| Residual CIFAR-10 network | 4.0 ms | 40 ms |

The executor is written for exactness, not speed: one thread per output
byte, the whole window in a loop, one dispatch per layer and a wait for every
input, about 0.7 ms per input plus 0.1 ms per layer on this GPU. Small
networks are faster on the board; the large ones are already 3 to 10 times
faster on the GPU, which makes it a quick second check of a compiled network
when the RTL simulation would take hours.

## Physical design (stage 3, a first step)

The logic of `nn_accel` has been placed and routed on SKY130
(`sky130_fd_sc_hd`) with [LibreLane](https://github.com/librelane/librelane),
the continuation of OpenLane 2: floorplan, placement, clock tree, routing,
and the checks of the layout. The memories are left out. `asic/prep.sh`
replaces each of the eight with ports where it was connected, so what is laid
out is the logic alone (`nn_accel_logic`, 53 ports of 1,687 bits), mapped to
cells the way `syn/synth.sh` maps it.

| | Clock target 10 ns | 5 ns |
|---|---|---|
| Die | 927 × 938 µm, 0.870 mm² | the same |
| Cells (without well taps and fill) | 59,429, 0.409 mm², 49% of the core | 59,953, 0.415 mm², 50% |
| of them | 3,219 flip-flops, 5,444 buffers added to repair timing, 556 clock buffers | 3,219, 5,992, 556 |
| Wire | 1.99 m | 2.00 m |
| Longest path between flip-flops, typical (25 °C, 1.80 V) | 6.44 ns (155 MHz) | 6.19 ns (162 MHz) |
| slow (100 °C, 1.60 V) | 12.41 ns (81 MHz) | 11.89 ns (84 MHz) |
| fast (−40 °C, 1.95 V) | 4.15 ns (241 MHz) | 3.98 ns (252 MHz) |
| Hold violations between flip-flops | 0 | 0 |
| Design-rule violations (Magic and KLayout) | 0 | 0 |
| Layout against netlist (LVS) | no difference | no difference |
| Antenna violations | 1 net | 0 |
| Run time (a laptop, in Docker) | 35 minutes | 41 minutes |

The longest path is the period minus the worst slack the flow reports.

- **Wires and real loads cost 2.3×.** Before layout the longest path was
  estimated at 2.7 ns; after it, 6.2 ns at the same corner. Asking for 5 ns
  instead of 10 gained 4%, so this is about what this netlist gives. In the
  10 ns run the path starts at softmax's reciprocal register (`sm_r`).
- **The slow corner misses even 10 ns** (305 paths between flip-flops), and
  there are about 8,300 slew violations at that corner: cells chosen without
  wire loads, driving long wires. LibreLane reports this as an error, so
  `make asic` exits non-zero although every step ran.
- **The routed netlist computes the same.** With the memories attached again
  (`asic/nn_accel_wrap.sv`), `tb_nn_accel` runs on it unchanged: the MNIST
  CNN, `stress`, `restest`, `attntest`, `smtest`, `lntest`, `normtest`,
  `lmtest`, `signtest` and `w4test` (3 to 16 inputs each) give the golden
  logits and the RTL's cycle counts. This is a simulation of function, with
  unit delays, not of timing.
- **Synthesis matters as before.** With LibreLane's own synthesis (its
  default script, ripple-carry adders) the same flow gives 36,222 cells on
  0.826 mm² and 7.28 ns typical, 13.81 ns slow.

What these numbers are not:

- **Not a chip.** There are no memories in the layout (see the next
  section for what they take), no pads, and no top level.
- **Not the timing of the ports.** They are where the memories were cut off,
  and the flow gives each a made-up external delay, so paths through them
  are not counted above.
- **Not a power estimate.** The flow prints one (107 mW at 10 ns, 216 mW at
  5 ns) from an assumed switching activity, not from a simulated workload.
- **Not in CI.** The image is 7.5 GB and a run takes over half an hour.

```bash
make asic-prep      # logic without memories -> build/asic/nn_accel_logic.v,
                    # and mapped to cells -> nn_accel_logic_syn.v (needs yosys)
make asic           # place, route and check in LibreLane's Docker image;
                    # PERIOD=<ps>, results in build/asic/runs/run
asic/report.py      # the summary above, from the run's metrics
make asic-sim       # the testbench on the separated logic + memories
make asic-gatesim   # the same on the mapped netlist; the routed one with
                    # ASIC_NL=build/asic/runs/run/final/nl/nn_accel_logic.nl.v
```

### The memories as SRAM macros

The SKY130 PDK comes with three SRAM macros, generated by OpenRAM
(`sky130_sram_macros`): 8 bits × 1,024 words, 32 × 256 and 32 × 512, each
with a write mask per byte. `asic/sram_sp_sky130.sv` is `sram_sp` built from
them: the same module name, parameters and ports as the behavioural memory,
a grid of macros across the word and down the depth, the row picked by chip
select. With it in place of `rtl/sram_sp.sv`, and the macros' own Verilog
models, `tb_nn_accel` runs unchanged (`make sram-sim`): the MNIST CNN, the
MLP, `stress`, LeNet-5, `restest`, `signtest`, `attntest`, `smtest`,
`lntest`, `vittest`, `lmtest`, `lmptest`, `normtest`, `w4test` and the
character-level language model (5 to 100 inputs each) give the golden
logits. Eight faults put into the wrapper on purpose (mask, row select, chip
select, address, write data, write enable, preload) all fail.

What the memories take, as nn_accel is configured by default
(`make sram-plan`; the macros' outlines alone, no space between them):

| Memory | Bits × words | Macro | Macros | mm² |
|---|---|---|---|---|
| Layer table | 320 × 64 | 32 × 256 | 10 | 1.91 |
| Weights | 64 × 16,384 | 32 × 512 | 64 | 18.21 |
| Parameters | 54 × 4,096 | 32 × 512 | 16 | 4.55 |
| Activation tables | 8 × 2,048 | 8 × 1,024 | 2 | 0.41 |
| Four buffers | 64 × 2,048 each | 32 × 512 | 32 | 9.11 |
| Total | 1,831 kbit | | 124 | 34.18 |

That is 39 times the 0.870 mm² of the logic, at 19 µm² a bit. The layer
table is the worst fit: 20 kbit spread over ten macros, because no macro is
wider than 32 bits. A memory of at most 16 words is built from flip-flops
instead (a layer table sized to a small network, a buffer a network does
not use). Sized to one network (`make sram-plan SRAM_NET=build/<network>`),
the MNIST CNN takes 10 macros and 2.28 mm², LeNet-5 42 and 11.76 mm², the
language model 97 and 26.58 mm², or 47 and 12.35 mm² with its weights
outside and only the ring in SRAM.

What this step shows about a chip:

- **The memories decide its size,** and which network a chip holds decides
  the memories. That choice has not been made.
- **Half a period goes to the memories.** A macro latches the address on the
  rising edge and gives the data after the falling one (0.4 to 0.5 ns after
  it in the macros' typical-corner timing model, the only corner the PDK has
  for two of the three), so the logic behind a memory has half the period
  less. The layout of the logic alone did not count those paths; the one
  below does, and has only a register there (`MEM_REG`).
- **A cycle that writes reads nothing.** The behavioural memory returns the
  old word; the macro's model returns unknown, and no network needed it.
- **Nothing is preloaded on a chip.** In simulation the weights, parameters,
  activation tables and constant tensors are copied into the macros' models
  before the run. Built with `LOAD = 1`, `nn_accel` takes them from outside
  instead: the write port of the weights (`w_we`, `w_waddr`, `w_wdata`) then
  writes the memory `ld_sel` names, the weights, the parameters, the
  activation tables or one of the four buffers, while idle; the layer table
  had its port already. `make sim LOAD=1` runs any network that way, with
  the testbench as the host and memories that start unknown (in CI for
  five networks). Of thirteen faults put into the loading logic, twelve
  fail a network; the thirteenth, leaving a buffer's byte enables as the
  datapath has them, changes nothing while idle, when they are all set.

Nothing here is in CI, since the macros' models come with the PDK.

```bash
make sram-sim MEM=build/<network> N=20   # the testbench on SRAM macros
make sram-plan                           # macros and area, default sizes
make sram-plan SRAM_NET=build/charlm     # sized to one network
python asic/sram_plan.py --net build/charlm --ring   # weights outside
```

### The logic and its memories in one layout

![The chip: seven signal pins, an SPI slave, the nn_accel logic, ten SRAM macros and the logit store](docs/img/chip_top.svg)

`asic/nn_chip.sv` is `nn_accel` with its memories sized to one compiled
network and written through ports, `asic/chip_top.sv` puts an SPI slave
around it, and `make chip` takes that through LibreLane with the macros
placed by hand (`asic/chip_cnn.yaml`). For the MNIST CNN, at a 12.5 ns clock
(80 MHz), which it meets at every corner:

| | |
|---|---|
| Die | 2,290 × 1,980 µm = 4.534 mm² |
| Signal pins | 7: clock, reset, SPI (clock, select, data in, data out), busy |
| SRAM macros | 10 (weights 4, parameters 2, two buffers 2 each), 2.28 mm², half the die |
| Cells | 73,772 without well taps and fill, 0.566 mm²: 5,688 flip-flops, 9,729 timing-repair buffers, 852 clock buffers, 4,532 antenna diodes |
| Wire | 3.02 m |
| Clock | 12.5 ns (80 MHz), met at all nine corners: the worst setup slack is 0.65 ns (slow corner), the worst hold slack 0.17 ns (fast corner) |
| Longest path, typical / slow / fast corner | 6.25 ns (160 MHz) / 11.07 ns (90 MHz) / 4.23 ns, each between flip-flops; the paths out of the memories would allow 3.91 / 6.16 / 3.21 ns |
| Checks | routing, Magic and KLayout design rules 0, layout versus netlist 0, XOR of the two stream-outs 0, antenna 0 |

The layer table (three entries), the two unused buffers and the ten logits
of the last run are flip-flops. Nothing in it is preloaded (`LOAD`), and
the testbench (`tb/tb_chip_top.sv`) is an SPI host with nothing but the
seven pins: it writes the network (917 words: weights, parameters, layer
table) into macros that start unknown, then each image (196 words), starts
a run, waits for busy to fall and reads the status and the logits back. The
routed netlist, with the macros' models, gives the golden logits that way
on two images, in the RTL's 8,659 cycles (`make chip-gatesim`).

What it shows:

- **Seven pins instead of 649.** The block laid out before had `nn_accel`'s
  ports as its pins, the layer table's 320-bit word among them. The SPI
  slave (mode 0, most significant bit first, its three inputs sampled by
  the chip's clock, so the SPI clock is at most an eighth of it) takes four
  commands: WRITE (a memory, an address, then words, each written when its
  last byte is in: weights, parameters, activation tables, the four
  buffers, the layer table; the input is a buffer like any other), RUN
  (`tok_pos`, the number of layers), STATUS (busy, finished, the class, the
  cycles the run took) and LOGITS (from an address on, four bytes each,
  out of a memory that keeps the last run's). It costs 786 flip-flops,
  320 of them the register a word is received in and 320 the ten logits.
  `make chip-top-sim CHIP_NET=build/<network>` runs any compiled network
  through it in RTL (in CI for six of the regression networks, one of them
  at 32 lanes too);
  of 36 faults put into it on purpose 33 fail, and the other three need a
  network with more than 256 outputs or a `tok_pos` of 256 or more.
- **The host program is tested on the simulated chip.** `tools/spi_host.py`
  is the other side of those four commands: it loads a compiled network,
  runs its test inputs and compares every logit with the golden model,
  waiting for a run by asking for the status, so it needs the four SPI
  wires and not the busy pin. With no chip to talk to, its one transport
  is the simulation: `make chip-host-sim` starts `chip_top` under Icarus
  with its SPI pins driven by the bytes the program sends through a pair
  of named pipes (`tb/tb_spi_bridge.sv`), so the program that would drive
  a chip is the one that passes (in CI for five of the regression
  networks). Of 23 faults put into the program 21 fail there; the other
  two (the high byte of `tok_pos`, a constant tensor that does not start
  at address 0) need a network nobody has compiled and fail
  `make test-spi-host`, which checks the bytes sent without any chip.
- **The same program runs the design on the board.** `make chip-board`
  builds `chip_top` for the Tang Nano 20K with every memory in block RAM
  and nothing preloaded, its seven pins internal nets behind a UART to SPI
  bridge (`fpga/uart_spi.sv`, 3 Mbaud on the board's USB serial port; one
  frame is one SPI command). `tools/spi_host.py --port <device> run`
  then loads the network and runs it through the four SPI commands: all
  10,000 MNIST test images give the golden model's 100,000 logits, in
  8,659 cycles each as in simulation, and four regression networks (a
  decoder with KV caches, a small vision transformer, LayerNorm, 4-bit
  weights) give theirs on 200 inputs each. The CNN takes 8,444 LUT4 (40%)
  and 12 block RAMs. The clock is 27 MHz: at 54 the CNN passes timing and
  the others pass or fail with the placement, because the tool times the
  bridge's reset through the chip's reset synchronizer into every
  flip-flop as one path, and the serial port sets the rate anyway (three
  minutes for the 10,000 images at either clock, 1,635 bytes and several
  round trips over USB each). Of 23
  faults put into the bridge 19 fail `make chip-board-sim`, the same
  design in RTL with the program's serial port on the simulation's UART
  pins (in CI for four regression networks); the other four move an edge
  inside the margin the chip leaves by sampling SPI with its own clock.
  This is the SPI protocol and its host on real hardware, not the chip:
  the logic is the FPGA's, the memories are block RAM, and the SPI wires
  never leave the device. Icarus stops with an internal error on the
  synthesized netlist, so this build has no gate-level simulation.
- **The wire, not the arithmetic, now sets the rate.** At the fastest SPI
  clock the MNIST CNN's 7,410 bytes load in 474,000 cycles, once; an image
  is 1,572 bytes, 100,600 cycles to send, for 8,659 cycles of work and
  another 2,750 to read the ten logits. That is the price of four wires,
  and it is what a wider or faster interface would buy back.
- **The floorplan depended on where the data came from.** A macro's write
  data, read data and most of its address are pins on its lower edge. With
  that edge of the weights' macros facing the die's edge, as it did when
  the data came from pins there, global routing ended with congestion:
  more than seventy nets a macro had to go round it through 60 µm
  channels.
  Flipped (`FS` in `asic/chip_cnn.yaml`), so that the pins face the cells,
  it routes.

- **The memories no longer set the clock.** A path out of a macro starts
  at the falling edge and has half a period, so a nanosecond there costs
  two of the clock. Without a register behind the memories this layout's
  clock was 8.28 ns at the typical corner, set by a path out of a parameter
  macro: the falling edge, 1.8 ns of clock tree to the macro, 0.63 ns to
  its data, and then logic. Built with `MEM_REG = 1`, `nn_accel` has a
  register behind every memory, so the half period only carries the data
  to it. A word then arrives two cycles after its address, and what meets
  it waits a cycle: the tags into the MAC pipeline, the softmax and
  layernorm passes, the layer table's read; the shortcut word and the
  layernorm's parameters are addressed a cycle sooner, and the post
  pipeline has a stage more for the activation table. The logits are the
  same and an image takes 8,659 cycles instead of 8,651
  (`make sim MREG=1` runs any network that way; in CI for the regression
  networks, at 8 and 32 lanes). The paths out of the memories now allow
  3.91 ns at the typical corner, and the longest path there, 6.25 ns, is
  between flip-flops, as it was for the logic alone (6.2 to 6.4 ns).
- **The longest path is not "the period minus the worst slack"** when the
  worst path has half a period: a slack s there allows 12.5 - 2 s.
  `asic/period.sh`
  sorts the paths by where they start and gives the figures above. An
  earlier version of this table had 9.14 ns for the layout without the
  register, from its worst slack of 0.86 ns; counted properly that was
  8.28 ns.
- **Timing is met at every corner, at 12.5 ns, not at 10.** The layout
  before this one was built for 10 ns and reached 13.67 ns at the slow
  corner: the flow repairs timing from wires estimated out of the
  placement, and there its estimate said 10 ns was met. Repairing once
  more after global routing, with that routing's wires, brought a 10 ns
  layout to 12.5 ns, and still the routed layout's slow corner was
  2.6 to 2.9 ns slower than the repair believed. So the repair is asked
  for that much slack and more (3.7 ns, `asic/chip_cnn.yaml`). It cannot
  do that for a 10 ns clock: by its own estimate it reaches about 8.3 ns,
  and asked for 7 it ran for an hour without ending. At 12 ns one run
  passed and the next missed by 0.15 ns on one path; 12.5 ns leaves 0.65.
- **The slow corner is only half slow.** The PDK has the macros' timing at
  the typical corner alone, so at the slow corner slow cells meet typical
  memories, and at the fast corner fast cells do. There are 11,722 slew
  and 206 capacitance violations at the slow corner (the flow's limit for
  an edge is 0.75 ns), which the flow reports and does not count as errors.
- **Each macro has a clock buffer of its own.** The clock tree the flow
  builds ends, for the ten macros, in two buffers with millimetres of wire
  each, and the edge that reached a macro took 1.5 ns (2.2 ns at the slow
  corner). Neither of its options for macros (cluster size, a buffer every
  500 µm) changed that tree. `asic/sram_sp_sky130.sv` now puts a
  `clkbuf_16` in front of each macro when synthesized, the tree ends at
  those, and the edge at a macro is 0.07 ns (0.11). The long wires are
  still there, in front of the buffers: 0.96 ns there (1.55).
- **Hold time into the macros is met.** The layout before had one path
  from a flip-flop into a weight macro 6 ps short at the fast corner, and
  four runs that differed only in repair settings had ended between -0.21
  and +0.03 ns there. With the macros' clock buffers and the repair after
  global routing (asked for 0.2 ns), there is no hold violation at any
  corner; the worst slack is 0.17 ns.
- **The inputs are not timed against the clock,** because they have no
  relation to it (`asic/chip_top.sdc`). The three SPI inputs each go
  through two flip-flops. The reset did not: it now resets at once,
  without a clock, and ends on a clock edge, two edges after the pin
  rises, for every flip-flop together. The testbench gives a reset of
  8 ns between two rising edges in the middle of a run and checks that
  busy falls before the next edge, that the status is then empty, and that
  the same image, sent and run again, gives its class; four faults put
  into the reset on purpose all fail it. The hold violations the flow used
  to list on input pins, from an outside delay that was made up, are gone
  with the made-up delay.
- **The checks pass with the macros as given.** Layout versus netlist takes
  each macro as a box with pins, so it checks the wiring to the macros, not
  what is inside them. Magic does not know some layers of the SRAM cells
  when it reads the macros' layouts (its stream-out came back with several
  top cells, which stopped KLayout), so the layout checked is KLayout's.
- **Mapping left 365 cells that nothing reads,** buffers whose input had no
  driver, where the macros' unused port and unconnected data bits were; a
  cleaning pass in `asic/chip_prep.sh` removes them.
- **Antenna repair needed more than the defaults, three times.** With three
  iterations and a 10% margin two nets were left over the limit after
  detailed routing (one at 3.3 times it); ten and 20% were enough for the
  block with 649 pins. With the SPI top level one net stayed at 1.88 times
  the limit through all ten iterations, each of which gave it one more
  diode. A diode at every input of the nets longer than 400 µm, placed
  before routing, left none over the limit, for 6,105 diodes instead of
  about 1,100. And the timing repair after global routing comes after the
  antenna repair there and adds buffers: one of its nets was over the
  limit (1.37 times) until the flow got a second antenna repair behind it
  (`asic/chip_cnn.yaml`).

What it is not: a chip. This layout has no pads (the next section's has);
the macros' timing is known at the
typical corner only; the SPI protocol and its host program have run on an
FPGA, with no wire between them, and there is no board for the chip; and the flow's power figure (59 mW at 12.5 ns; 134 mW at
10 ns for the block with 649 pins) comes from an assumed activity.

```bash
make chip-sim N=20       # nn_chip in RTL, through its ports, on the macros' models
make chip-top-sim N=10   # chip_top in RTL, everything through SPI (CHIP_MACROS=1: on the macros' models)
make chip-host-sim N=10  # the same, with tools/spi_host.py as the SPI host
make chip-board-sim N=10 # chip_top behind the board's UART to SPI bridge, in RTL
make chip-board          # the bitstream for the Tang Nano 20K (OSS CAD Suite)
make chip-board-load     # then: tools/spi_host.py --port <device> --mem build/cnn run
make chip-prep           # -> build/chip/chip_top_syn.v, cells and macro instances
make chip                # place, route, check: about an hour, 6 GB
asic/report.py build/chip/runs/run
asic/period.sh build/chip/runs/run   # the period, by kind of path
make chip-gatesim CHIP_NL=build/chip/runs/run/final/nl/chip_top.nl.v CHIP_N=2
```

### The same layout in a ring of pads

`asic/chip_pads.sv` puts `chip_top` inside a ring of the PDK's I/O cells
(`sky130_fd_io`, in the `sky130_ef_io` wrappers Caravel uses), and
`make chip-pads` lays that out (`asic/chip_cnn_pads.yaml`, LibreLane's
`Chip` flow). The core is the layout above, moved, with a supply ring round
it:

| | |
|---|---|
| Die | 2,831 × 2,524 µm = 7.145 mm² (the layout above was 4.534 mm²: the pads and the supply ring add 2.61 mm²) |
| Pads | 21: 7 signal, 14 supply (the core's 1.8 V and its ground on each of the four sides, the pads' supply and ground twice, the analog pair once), with 4 corners and 411 fillers between them |
| Cells | 74,724 without well taps and fill, 0.736 mm²: 5,688 flip-flops, 10,178 timing-repair buffers, 973 clock buffers, 4,840 antenna diodes |
| Wire | 3.12 m |
| Clock | 12.5 ns (80 MHz) at the clock's bond pad, met at all nine corners: the worst setup slack is 0.63 ns (slow corner), the worst hold slack 0.15 ns (fast corner) |
| Longest path, typical / slow / fast corner | 5.60 ns / 10.00 ns between flip-flops, 4.56 ns out of a memory |
| Supply | the worst drop in the core's grid is 0.93 mV at the flow's 66.9 mW |
| Checks | routing, Magic and KLayout design rules 0, layout versus netlist 0, XOR 0, antenna 0, illegal overlaps 0 |

The routed netlist gives the golden logits on two images through the pads'
own models (`make chip-pads-gatesim`), and so does the RTL
(`make chip-pads-sim`).

What it took, and what it shows:

- **A signal pad is configured by its pins, for good.** The PDK's general
  pad (`gpiov2`) has twenty of them. An input has its output driver off
  (`DM` = 001), an output is push-pull with its input buffer off (110).
  The pins in the core's supply get their constant from a tie cell per
  pad; the five that live in the pads' own 3.3 V supply are tied by the
  pad's own tie outputs, so the pads are on whenever their supply is, and
  there is no power-on reset. Of 19 faults put into the ring on purpose
  8 fail (a wrong mode, a driver left on or off, an enable tied the wrong
  way, two pads' signals swapped). One changes nothing: an input pad's
  output enable, which its mode overrides. The other ten are pins the
  PDK's functional model does not act on as the pads are set (the input
  buffer's kind and trip point, the slew rate, the hold override, the
  analog switch and its enables, the input that says the core's supply is
  there, and the pads' supply itself: the model works with it
  disconnected), so those are as the PDK's documentation and Caravel have
  them, and no simulation here says more.
- **The supply has to be brought in by hand.** The PDK's configuration for
  the flow names no pad library, so the sites, corners, fillers, timing
  models and layouts are all in `asic/chip_cnn_pads.yaml`. A ring of two
  10 µm conductors round the core takes the supply from eight pads to the
  grid. Each of those pads has two 24 µm pins in metal 3 at its inner
  edge, and the flow joins a pin to the ring only if it is told that
  metal 3 may connect to the ring's layers (`asic/pdn_cfg.tcl`); without
  that it joined nothing, or the wrong pins.
- **A grid stripe over a pad's pin became a short the netlist check cannot
  see.** Where a vertical stripe of the grid crossed a pad's strap of the
  same net, the flow lengthened the stripe to cover the strap: out of the
  ring and 40 µm into the pad, over the metal 4 that is there. Layout
  versus netlist takes a pad as a box and passed. Magic's extraction
  reported it, as 2,105 illegal overlaps. Each of the eight pads is now
  centred on a stripe of its own net, which then runs between the two
  pins, and the grid step fails if any stripe leaves the ring
  (`asic/pdn_cfg.tcl`; a pad moved by 30 µm is caught).
- **The pads' own views needed three repairs.** Magic stops at a cell of
  the PDK's I/O layout that no pad here uses, so the cells that are used
  are collected into one file (`asic/pads_gds.py`). The supply pads'
  abstract has metal 3 and 4 that overhangs the cell by 11 µm, onto the
  same buses of its neighbour, as an obstruction: 56 illegal overlaps,
  until the overhang is left out of the abstract (`asic/pads_prep.sh`).
  And Magic's design rules are for the core's 1.8 V devices: inside the
  pads it finds 447,258 errors, so it takes the pads as boxes, and KLayout
  checks the whole layout, pads included, with none.
- **Two unused nets changed the placement of 58,000 cells.** The ring has
  two analog buses that nothing here uses. As signal nets round the whole
  die they went into the placer's estimate of routing congestion, which
  spreads a net over its bounding box, and put every tile under a pad
  just over its capacity. The placer then inflated cells for 12 passes
  where the same core without pads takes 7; the wires were 13% longer,
  the slow corner missed the period by 0.35 ns and the fast corner had
  hold violations of 0.20 ns. Typed as supplies (`asic/pad_cfg.tcl`),
  which the estimate leaves out, the two nets are out of it and the
  placement is the one the core had: 7 passes, and the slacks in the
  table. Switching that estimate off instead gave shorter wires still
  (2.84 m) and one net that a later repair step rerouted over 853 µm
  between two cells 160 µm apart, which alone missed the period by
  0.69 ns.
- **Nothing but a pad may sit on a pad's nets,** and nothing checks that.
  The bond pad nets and each pad's two tie nets are in the pads' supply; a
  repair buffer or an antenna diode there is a 1.8 V cell on a 3.3 V net,
  in the netlist as well as in the layout, so layout versus netlist
  agrees with it. The flow is told to leave those 21 nets alone, and
  `asic/pads_check.py` reads the routed netlist to see that it did (a
  buffer or a diode added to a copy is reported).
- **The clock comes in at the middle of a side.** Its net runs from the
  pad to the roots of the clock trees in the middle of the core with
  nothing in between, and the pad itself takes 2.4 ns at the slow corner;
  both are common to every flip-flop. The outputs go out through a pad
  into an assumed 10 pF and may take a period more than the one they
  start in, which the SPI protocol gives them (`asic/chip_pads.sdc`).
- **A file the container read at its old length cost a run.** The flow
  runs in Docker on a directory of the host. Once it read a configuration
  file that had just been overwritten with a longer one at the old
  length, and the settings at its end, the supply ring among them, were
  gone without a message. `asic/chip.sh` now compares what the container
  sees with what is there before it starts.

**A seal ring and fill, the density check passed, and the timing met with the fill.** The flow's steps
for a seal ring, fill and density do nothing for this PDK, but the PDK has
generators for the first two and a checker for the third, and
`make chip-finish` runs them on the finished layout (`asic/finish.sh`, 50
minutes). The result, `chip_die.gds`, is the layout above unchanged inside
a ring, with fill on diffusion, poly, local interconnect and the five
metals: 2,843 × 2,536 µm = 7.210 mm². The PDK's rule deck finds nothing in
it, a check of the fill against the layout finds nothing, and every layer's
density is inside the checker's limits, over the whole die and in each of
957 windows of 700 µm:

| Layer | Whole die | Windows, least to most | Limits |
|---|---|---|---|
| Diffusion | 42.7% | 34.2% to 46.5% | 33% to 57% |
| Local interconnect | 48.1% | 42.1% to 54.6% | 35% to 60% |
| Metal 1 | 45.7% | 35.1% to 51.4% | 35% to 60% |
| Metal 2 | 48.0% | 37.4% to 53.6% | 35% to 60% |
| Metal 3 | 47.3% | 41.1% to 52.1% | 35% to 60% |
| Metal 4 | 51.8% | 39.4% to 59.5% | 35% to 60% |
| Metal 5 | 59.8% | 50.9% to 63.7% | 45% to 76% |

The flow's extraction and timing steps, run again on the layout with all of
that metal fill in it as grounded metal, still meet the 12.5 ns clock at
all nine corners: the worst setup slack is 0.55 ns (0.63 without fill) and
the worst hold slack 0.13 ns (0.15).

With the generators as they are, 494 of those 7,656 windows were outside
the limits. What it took:

- **Two tools reported success over a hole.** The fill generator's
  parallel mode starts one Magic for each 700 µm tile at once and does not
  look at how they end: three of the twenty were killed for memory, their
  tiles were written empty, and it printed "Done!". `asic/finish_fill.sh`
  runs its scripts a few tiles at a time and stops at a tile without fill.
  And the PDK's rule deck reads no fill layer but poly's: it finds no
  violation in a die whose fill was moved a micron into the wiring.
  `asic/finish_fill.drc` checks the fill against the layout (no fill shape
  on a drawn one or nearer than the layer's spacing, none narrower than
  the layer's width, slanted or off the grid, no transistor made of fill,
  no diffusion fill under an implant or across the edge of a well); it
  finds 2.66 million violations in that die.
- **The local interconnect was too dense because of the cells in the empty
  sites** (98 windows over 60%, up to 65%). Two thirds of the cells' area
  is not logic, and the flow filled it with one decap cell, 58% local
  interconnect. The PDK has a decap made for this, 41%; with it in every
  gap of twelve sites and the ordinary ones in the rest
  (`DECAP_CELLS` in `asic/chip_cnn_pads.yaml`) the worst window is 54.6%.
  Placement, routing and timing are unchanged, and the flow's checks and
  the netlist's simulation through the pads were run again.
- **The generator's fill is squares on fixed grids, and among routed wires
  a square fits only where the grid happens to fall in a gap.** Metal 2
  among the cells got 10% of fill beside 10% of wire (179 windows under
  35%), metal 3 failed in 63 windows, metal 5 in 80, and diffusion in 74
  over the largest memories, where a macro's own diffusion is 16%.
  `asic/finish_fill2.py` runs before the generator and fills those four
  layers inside the core with pieces that follow the gaps: everything that
  is free at the generator's own distances from drawn shapes, cut into
  pieces, to at most a target density in every tile of six cuts (13 µm
  on metal 2). That is 1.9
  million pieces: 34% of the core on metal 2, 40% on metal 3, 54% on
  metal 5, 15% on diffusion. The generator then keeps away from them as
  from any fill and fills the rest of the die. Diffusion has the least
  margin: 34.2% in the worst window, for 33%.
- **The check found what the fill pass got wrong.** Its first version left
  67 pairs of pieces nearer than the spacing rule, and pieces with a neck
  narrower than the layer's width (106 in a 500 µm square), both where
  gaps meet at a corner; the pass now drops such pieces. Six faults put into it (no
  distance from a well's edge, from an implant, from poly, from drawn
  metal, no spacing among the pieces, pieces too narrow) are each found.
- **With the fill, the slow corner missed the clock.** The flow's timing
  is of the layout before the fill, and fill is capacitance on every wire
  it lies beside. `make chip-finish` now ends with the flow's own
  extraction and timing steps on the layout with the die's 9.8 million
  rectangles of metal fill in it. OpenRCX takes no notice of fill given as
  fill (the capacitances come out the same to the last digit), so they
  are given as wires of the ground net. Fill is in fact connected to
  nothing, and a net's capacitance beside floating metal lies between that
  without the metal and that with it grounded: the flow's numbers are one
  end and these the other. On the layout as it then was, wire capacitance
  went up by 9.5%, 12% and 17.5% at the three extraction corners, and the
  worst setup slack, at the slow corner with the widest wires, from
  +0.61 ns to -0.11 ns, three paths short.
- **So the nets with little slack get no fill beside them.**
  `asic/finish_trim.py` removes every piece of metal fill within 1 µm of a
  wire of such a net on its own layer, or within 0.5 µm on the layer above
  or below; whole pieces, so what is left keeps the fill's rules. With the
  nets under 2 ns of slack (3,273 of them, 340 mm of wire, on that same
  earlier layout) the slack was +0.50 ns, and 104 density windows were
  under their limit again, 88 of them on metal 2. With those under 1.5 ns
  (453 nets, 76 mm, 3.3% of the gap-following fill on metal 2) both hold:
  +0.55 ns, and the densities of the table above. Hold slack is 0.13 ns.
  Between flip-flops the typical corner allows 5.78 ns with the fill
  (5.60 without) and the slow one 10.33 ns (10.00).
- **Edges slower than the cells were measured for.** The flow's limit for
  an edge is 0.75 ns, a target of its own; the cell library's is 1.5 ns,
  the last point of its tables, and a delay beyond it is extrapolated.
  The flow reports pins over its limit and does not stop for them. The
  repair after global routing reads all nine corners, but its wires are
  the global router's: asked to stay 10% under 0.75 ns it found 237
  nets, and the finished layout with its fill then had 16,261 pins over
  0.75 ns at the slow corner and 636 over 1.5 ns, on 433 of that
  corner's 2,000 worst setup paths (the one with the least slack had
  0.69 ns; the worst path of all was not among them). Asked for 40%
  (`GRT_DESIGN_REPAIR_MAX_SLEW_PCT`) it finds 4,995, the layout
  ends with 576 more repair buffers, and the numbers are 14,333 and 408, on 86 of the 2,000 paths,
  the least slack among them 0.85 ns; the worst setup slack went from
  0.40 to 0.55 ns with it. Four of the 408 are the two output pads with
  their 33 pF. Most of the rest are on long nets with antenna diodes and
  on the memories' data inputs, loads that come after that repair; the
  flow has no repair after detailed routing. At the typical corner 15
  pins are over 1.5 ns, at the fast one none.
- **What that timing does not say.** The capacitances are OpenRCX's, from
  its tables of patterns; with the fill, 421 nets came out with less
  capacitance than without, which grounded metal cannot do. Fill on
  diffusion and poly is not in it, the delay of a wire switching beside
  another is not in any of the flow's timing, and LVS is still that of the
  layout before the fill (the fill check is what says the fill touches
  nothing).
- **The limits are the PDK checker's, and the distances the PDK
  generator's.** A foundry's own rules for fill were not available, and
  the diffusion fill inside the memory macros' edges is the kind of thing
  they might forbid.

What it still is not: a design ready for a wafer. This
die matches no shuttle's frame (the next section has the chip in one), electrostatic discharge and latch-up have
not been reviewed beyond using the PDK's pads as they are, the pads' and
the macros' timing is the PDK's models (the macros' at the typical corner
only), and there is no package, no board and no test plan.

```bash
make chip-pads-sim N=2   # chip_pads in RTL on the pads' models
make chip-pads           # place, route, check: about an hour and a half, 7 GB
asic/report.py build/chip/runs/pads
asic/period.sh build/chip/runs/pads
make chip-pads-gatesim CHIP_N=2   # the routed netlist, through the pads
make chip-finish         # seal ring, fill, their checks, timing with the fill: 50 minutes
SPEF=build/chip/finish/timing/rcx asic/period.sh build/chip/runs/pads   # the period with the fill
```

### The same chip in a shuttle's frame

A shared run on SKY130 takes a project as the user area of Caravel, a die
with the pads, the supplies and a management processor already on it. The
project is one module, `user_project_wrapper`, 2,920 × 3,520 µm with 645
pins at fixed places on its edge, and it reaches the outside through 38
general-purpose pads. `make chip-caravel` lays `chip_top` out as that
module (`asic/chip_cnn_caravel.yaml`; the pins' places are
`asic/user_project_wrapper.def`, from ChipFoundry's
`caravel_user_project`, Apache-2.0). It needs no pads and no seal ring of
its own, so it starts from the layout without pads, not from the one above.

Its memories are not the ones above either. The shuttle no longer takes
the PDK's OpenRAM macros (its precheck fails any layout that has one), so
here the four memories are eight of ChipFoundry's own macro,
`CF_SRAM_1024x32` (32 bits by 1,024 words, 388 × 307 µm, 0.95 mm² in all
for the 10 kbyte in use: `asic/sram_sp_cf.sv`, a third `sram_sp`;
`make sram-plan SRAM=cf SRAM_NET=build/cnn`). That macro is ChipFoundry's,
licensed for chips made through it, and is not in this repository:
`make cf-sram` fetches it into `build/ip` with ChipFoundry's `ipm`.
It takes its inputs and gives its data at the rising edge, so paths
through it have the whole period, and a write is per bit, so the
wrapper spreads each byte enable over eight bits.

| | |
|---|---|
| Area | 2,920 × 3,520 µm = 10.278 mm², the frame's; the cells and memories are in 1.4 × 1.7 mm of it, towards the right-hand side where their pads are |
| Signals | seven pads: `io[8]` clk, `io[9]` rst_n, `io[10]` sclk, `io[11]` cs_n, `io[12]` mosi, `io[13]` miso, `io[14]` busy. The clock comes in through a pad, not from the management processor |
| The rest of the frame | not used: 238 outputs (the other pads', the Wishbone port's, the logic analyzer's, the interrupts') are each tied by a cell of their own, the 36 other pads are told not to drive, the 29 analog pins are open, and 367 inputs, all but the clock's, each have a diode |
| Cells | 74,353 without well taps and fill, 0.591 mm², among them 10,038 timing-repair buffers and 3,716 antenna diodes |
| Memories | eight `CF_SRAM_1024x32`, two columns of four turned a quarter so that their pins face the cells between them |
| Wire | 2.77 m |
| Worst slack over nine corners | setup 0.71 ns, hold 0.04 ns, at the 12.5 ns clock, which is defined at the clock's pin of the frame |
| Period the paths allow | 6.21 ns typical, 11.79 ns at the slowest corner |
| Supply | the frame's ring and grid of eight nets; the chip is on `vccd1` and `vssd1` alone, worst drop 2.1 mV. Each macro has metal 3 stripes of its own between its metal 2 supply pins and the grid's metal 4 (`asic/pdn_caravel.tcl`): 310 vias down and 20 up for `vccd1`, 286 and 18 for `vssd1` |
| Checks | routing and KLayout design rules, LVS, XOR and antenna: 0. Magic's design rules and overlap check: 0 outside the macros (it does not understand them: 6,866 and 91,484 inside, `asic/macro_drc.py`) |
| ChipFoundry's precheck | all 15 checks pass (`asic/precheck.sh`, run here in ChipFoundry's Docker image: no account, nothing uploaded) |

The routed netlist gives the golden logits on two images through the
frame's pins (`make chip-caravel-gatesim`), and so does the RTL
(`make chip-caravel-sim`, which is in CI); both also check on every clock
that each tied output is as tied. Seven wrappers with one pin wrong each
(two signals exchanged, a pad left driving, a tied output at 1 and the
like) all fail that testbench.

The netlist the layout starts from is not synthesized from
`asic/user_project_wrapper.sv`: `asic/caravel_wrap.py` writes it round
`chip_top`'s netlist, with a buffer at each of the seven pins, the tie
cells and the diodes, so that the cells and memories stand directly in the
frame and not in a block inside it.

The first layout with these macros had six of them, the 34 words of
parameters in flip-flops to save two. That added 8,600 cells, the slowest
path went through the multiplexer that reads them, the slow corner missed
by 0.27 ns, and the detailed router spent six hours on two shorts it
never removed. With the parameters in two macros of their own the same
flow ends clean in 65 minutes.

Three things about the frame cost a layout each:

- **A frame filled with rows of cells does not fit in memory.** The cells
  need a twentieth of the 10.3 mm². With rows everywhere the flow put
  651,000 decap and fill cells in the rest, 12.7 million contacts, and in
  a Docker VM of 8 GB both Magic's abstract of the layout and KLayout's
  design-rule check were killed. Now rows are made only where the chip is
  and in a band 75 µm wide along the edges for the cells at the pins
  (`FP_OBSTRUCTIONS`): 252,000 fill cells, and both steps run.
- **Obstructions that touch are one obstruction to clock tree synthesis**,
  as large as the box round them. Three that touched covered the core, and
  479 of the 608 buffers that drive the flip-flops were put at the edge of
  the frame, a millimetre from their flip-flops: -6.3 ns of setup slack.
  One of the three now ends 20 µm short of the other two.
- **The channels between the memories counted as full.** The global router
  keeps 30% of each layer unused by default, and the frame's power grid
  has stripes of eight nets on metal 4 where the layout above has two. 65
  nets were sent round a memory, 1.8 mm for pins 0.2 mm apart, and two of
  them put 31 paths over the clock at the slow corner (-12 ns). With
  nothing kept back (`GRT_ADJUSTMENT: 0`) none goes round, the wire is
  2.88 m instead of 3.35 m, and the detailed router still ends without a
  violation.

What this is not: a project handed in. The precheck was run on this
machine, not by ChipFoundry on a submitted project; the pads' directions
at power-up (`asic/user_defines.v`: 8 to 12 inputs to the project, 13 and
14 outputs) passed its check but were not simulated; the chip was
simulated at the wrapper's pins, not inside Caravel with its pads and its
processor, and with ChipFoundry's behavioural model of the macro without
its timing checks; and timing is to the wrapper's pins, with nothing for
the frame's pads and wires outside them. The hold margin is 0.04 ns, at
the fast corner, where the layout with the PDK's macros had 0.16. At the
slow corner 9,757 pins have an edge slower than the flow's 0.75 ns (25
over the capacitance limit), as in the layouts above, and no fill was
added: in the frame that is done for the whole die.

```bash
make chip-caravel-sim N=2   # chip_top in the wrapper, RTL
make cf-sram                # ChipFoundry's SRAM macro -> build/ip (needs its ipm: pip install cf-ipm)
make chip-caravel           # place, route, check: 70 minutes, fits in 8 GB
asic/report.py build/chip/runs/caravel
make chip-caravel-gatesim CHIP_N=2   # the routed netlist, through the frame's pins
asic/precheck.sh            # ChipFoundry's precheck, in its Docker image: 20 minutes
```

Handing it in, as of 2026-12-11: stopped before the upload, on purpose.
A draft project exists on ChipFoundry's platform (digital, Caravel, QFN64,
the seven signals on pads 8 to 14, no shuttle chosen), and a folder with
the layout and `user_defines.v` is linked to it with their `cf` tool. The
upload (`cf push`) is refused until a deposit is paid: the platform gives
an account a place for its files only then. Their terms (2025-11-13): one
project costs $14,950, which buys the fabrication, 100 QFN parts, 10 of
them on M.2 cards, and an evaluation board; $500 of it is a deposit that
is not returned, half the rest is due 60 days before a shuttle's deadline
and the other half 14 days before it. The one shuttle open now, CI2705,
plans its tapeout for 2027-05-19 and its delivery for 2027-11-03. Nothing
has been paid. The design is to be verified on the next FPGA board first.
[docs/tapeout.md](docs/tapeout.md) compares this with the other ways found
of getting the chip made.

## Architecture

![Inside nn_accel: memories, the front-end FSM, the MAC pipeline and the post pipeline](docs/img/nn_accel.svg)

Three paths are left out of the figure: max pooling bypasses the multipliers
and writes the lane-wise maximum of the operand registers back; a residual
layer reads one byte of its shortcut from another buffer and adds it before
the rounding; and a product of two activations (attention) takes its weight
operand from a buffer instead of the weight memory. The memory sizes are the
defaults. The figures come from `tools/diagrams.py`.

There are four activation buffers. Each layer reads one and writes another,
as the layer table says, and may read a shortcut from a third and its second
multiplier operand from a fourth; a buffer can hold several tensors at
different addresses. A plain chain alternates between A and B; the others
let a residual block keep its input while two layers run, and attention keep
Q, K, V, the scores and the heads' outputs.

### How layers are executed

There is no separate convolution engine. Feature maps are stored HWC with the
channel count padded to a multiple of 8, so one pixel is a whole number of
64-bit words. A window is `kh` rows of `kw` pixels; the read pointer visits
`rd_words` words of each pixel, then moves `pix_step` to the next pixel or
`row_step` to the next kernel row. The window origin advances by `step_x`
words per output column and `step_y` per output row, which is how stride is
expressed.

- **Convolution** reads every word of each window pixel and feeds the
  multiply-accumulate pipeline.
- **Fully connected** is the special case of one output pixel whose single
  "pixel" is the whole input.
- **Padding** is not stored. The window origin starts outside the image, and
  any word whose pixel lies outside the image is replaced by zero as it is
  read.
- **Max pooling** bypasses the multipliers. Channels are packed eight to a
  word, so the maximum is taken on whole words, eight lanes at a time, and the
  result is written back directly.
- **Requantization** uses a multiplier and shift per output channel, stored
  next to the bias. The last layer keeps one scale for all outputs, because
  its raw sums are compared with each other.

- **Residual connections** are folded into the convolution they follow: as
  that layer's sums are requantized, the matching byte of the shortcut tensor
  is read from another buffer, scaled to the output's scale, and added before
  the clamp.
- **Matrix products of two activations** (attention) are 1x1 convolutions
  whose kernels are pixels of another stored tensor: for Q·Kᵀ each output
  channel is a token of K. A head reads a slice of the channels on both
  sides. A **transpose** is the same with the identity as input, and is
  exact.
- **Softmax** runs over the channels of each pixel (a row of attention
  scores) in integers only: e is a power of two looked up in a 32-entry table
  and shifted, the row sum is divided once, and every output is e times that
  reciprocal, rounded, at scale 1/127. The compiler picks K and its shift from
  the input's scale; rows within about 0.02 of the real softmax.
- **LayerNorm** also runs over the channels of each pixel, in integers only:
  the input's scale cancels, so the compiler only picks the output scale and,
  per channel, γ and β as a multiplier, an offset and a shift. Outputs that
  are not clamped are within one unit of the real LayerNorm of the same
  input. A constant row gives β, as with a real LayerNorm.
- **A per-pixel bias** (a position embedding, `pos` in `nnc.geometry`) is a
  constant tensor shaped like the layer's output. The compiler quantizes it
  to int8 and places it in an activation buffer, where it stays for the
  whole run; it is preloaded with the weights (`buf<a..d>.hex`), not sent
  with every input, and added the way a shortcut is.
- **Causal attention with a KV cache** (`causal` and `cache` in
  `nnc.geometry`). A decoder runs one token per inference (or a chunk of
  tokens: a prefill), and the host gives the first token's position,
  `tok_pos`. The K and V projections are 1x1 convolutions whose outputs are
  cache tensors: K as tmax pixels (one per token), V transposed, as a pixel
  per channel with a byte per token. Both stay in their buffers from one
  inference to the next (preloaded with zeros), and each inference writes
  only its own tokens into them. Q·Kᵀ and A·V are ordinary matrix products
  over the whole cache; the causal softmax gives the tokens after tok_pos
  (not yet written) a weight of exactly 0. Decoding a sequence token by
  token gives the same logits, bit for bit, as running the whole sequence at
  once (`test_kv_cache`). `build/lmtest` (one token per inference, 208
  tokens) and `build/lmptest` (six at a time) check it in the RTL.
- **RMSNorm** (`("rmsnorm",)`) is LayerNorm without the mean, on the same
  unit: the row sum is taken as 0, so the row is divided by its root mean
  square. It keeps LayerNorm's per-channel γ and β.
- **Activation tables**: a hidden conv / fc layer can be followed by SiLU,
  GELU, sigmoid or tanh (`act` in `nnc.geometry`) instead of a ReLU. Its
  linear result is clamped to int8 as usual, then looked up in a 256-entry
  table of int8 that the compiler fills from the input and output scales.
  The table is read in the cycle the clamped byte is registered, so it costs
  no cycles. Up to 8 tables, preloaded like the weights (`act.hex`). A gated
  unit (SwiGLU's silu(a) · b) is not supported: it would need a product of
  two activations element by element.
- **4-bit weights**: a hidden conv / fc layer can have weights in -8..7
  (`w4` in `nnc.geometry`, `--w4` in `compile.py`), one scale per output
  channel, two to a byte: word j of the layer holds what would be words 2j
  (low nibbles) and 2j + 1 (high nibbles). The descriptor's `w4` bit makes
  the weight pointer count half words. The memory is addressed with the
  pointer shifted right by one, and its low bit, a cycle later when the word
  arrives, picks the nibbles, which are sign-extended to bytes for the
  same 8-bit multipliers. Kernels therefore start in the middle of a word
  when they are an odd number of words long; layers start on whole words.
  Group scales (one per 16 or 32 weights), which models trained without the
  rounding need, are not implemented.

Limits: pooling is max only; a network has at most 64 layers and 4,096
parameter words (one per output channel of each layer); the four
buffers hold 2,048 words each; a shortcut is a stored tensor, added before
the clamp; softmax and LayerNorm rows are a multiple of 8 channels long,
and a LayerNorm row is at most 512 channels; a KV cache holds at most 255
tokens (a Vᵀ cache a multiple of 8), and its layer reads a 1 × T row of
tokens; at most 8 layers have an activation table; the last layer has at
most 4,096 outputs; convolution
outputs are written a word at a time, so their channel count is a multiple of
8 (the compiler pads it).

### Files

- `rtl/dot_unit.sv` — 8-lane signed 8×8 dot product (the compute core):
  registered multipliers feeding a balanced adder tree.
- `rtl/nn_accel.sv` — front-end FSM with window addressing, MAC pipeline,
  post pipeline (requantization, write-back, argmax). The network is a table
  of layer descriptors written by the host, so a different network only needs
  new memory images, not new RTL.
- `rtl/sram_sp.sv` — synchronous-read memory (SRAM macro / block RAM).
- `model/nnc.py` — the compiler core: rewrites, quantization, the bit-exact
  integer reference model, memory-image export.
- `model/onnx_io.py`, `tools/compile.py` — ONNX front end and command line.
- `model/train.py` — numpy training of the built-in networks.
- `model/datasets.py` — MNIST, CIFAR-10 and Tiny Shakespeare loaders.
- `model/diffusion.py` — the diffusion sampler (DDIM) and the diffusion
  transformer's input layout, shared by training, the compiler and the host.
- `examples/` — LeNet-5, a CIFAR-10 CNN, a residual CIFAR-10 network, a
  vision transformer, a character-level language model (with 8-bit and with
  4-bit weights) and a diffusion transformer trained in PyTorch, with their
  ONNX files.
- `tests/test_compiler.py` — compiler tests. `tests/make_residual_net.py`
  builds a small random residual network for RTL regression.
- `tb/tb_nn_accel.sv` — self-checking testbench.
- `fpga/` — Tang Nano 20K demo, UART, build script and gate-level simulation
  models; `ddr3_fetch.sv`, the weight fetcher for the next board's DDR3
  (with `tb/ddr3_model.sv`); `fpga/tangmega138k/`, the Tang Mega 138K Pro
  design round it; `hdmi.sv` and `fpga/tangnano20k/hdmi_phy.sv`, the HDMI
  output (`tb/hdmi_monitor.sv`), and `hdmi_test.sv`, a small design with
  nothing else (`tb/tb_hdmi.sv`, `tools/hdmi_host.py`).
- `tools/host.py` — host side of the UART interface.
- `tools/spi_host.py` — host side of the chip's SPI interface, on a
  simulation or on the board (`fpga/uart_spi.sv`, the UART to SPI bridge;
  `fpga/tangnano20k/chip_board.sv`, the chip's top level on the board).
- `asic/` — physical design of the logic on SKY130: `prep.sh` separates
  the logic from its memories and maps it, `run.sh` and `config.yaml` run
  LibreLane, `nn_accel_wrap.sv` attaches the memories again for simulation,
  `report.py` summarizes a run; `sram_sp_sky130.sv` is the memory built from
  the PDK's SRAM macros and `sram_plan.py` lists the macros and their area;
  `nn_chip.sv`, `chip_top.sv` (the SPI slave around it), `chip_prep.sh`,
  `chip.sh` and `chip_cnn.yaml` lay out the logic together with the macros
  of one network; `chip_pads.sv`, `pads_prep.sh`, `chip_cnn_pads.yaml`,
  `pad_cfg.tcl` and `pdn_cfg.tcl` put that in a ring of pads; `finish.sh`
  (`finish_fill.sh`, `finish_gds.py`, `finish_fill.drc`, `finish_report.py`)
  adds the seal ring and the fill and checks them (`finish_fill2.py` is
  the fill that follows the gaps, `finish_map.py` maps a layer's density;
  `finish_slack.tcl`, `finish_wires.py` and `finish_trim.py` take the fill
  away from the nets with little slack, `finish_rc.py` and
  `finish_rc_def.py` put the die's fill into the flow's extraction).
- `tools/diagrams.py` — writes the block diagrams in `docs/img/`, in English
  and Chinese.
- `gpu/` — the network executor for GPUs (Vulkan): `layer.comp`, one layer
  descriptor per dispatch, and `suanpan_gpu.cpp`, which loads the memory
  images and compares every logit.

## Run

Requires `iverilog`, `verilator` (plus `yosys` for synthesis) and Python with
`numpy` and `onnx` (`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`).

```bash
make model      # downloads MNIST, trains, writes build/cnn/*.hex
make sim        # 100 images, Icarus Verilog
make sim-full   # all 10,000 images, Verilator
make wave       # one image, dumps build/tb.vcd
make lint
make synth      # SKY130 logic synthesis (needs yosys), PERIOD=<ps>
make test-compiler

make fpga-sim      # Tang Nano 20K wrapper, RTL simulation
make fpga          # synthesis, place and route -> build/fpga/top.fs
                   # (NET=<compiled network dir>, default build/cnn)
make fpga-gatesim  # simulate the routed netlist
make fpga-load     # load the bitstream into SRAM (lost at power-off)
make fpga-flash    # write the bitstream to the board's flash
make fpga-flash-data  # weights and FLASH_IMAGES test images to the flash, at 4 MB
make flash-sim     # SPI flash reader with the flash model
make hdmi-sim      # the HDMI picture alone, its TMDS output decoded (Verilator)
make hdmi-test     # its bitstream -> build/hdmi_test/top.fs; hdmi-load loads it
make fpga NET=build/dit SDRAM=1 HDMI=1  # the diffusion model with a monitor
make gpu-run NET=build/cnn   # the compiled network on a GPU (Linux, Vulkan)
make asic          # place and route the logic on SKY130 (Docker, 35 minutes)
make sim DDR3=1 W_RING=1 MEM=build/charlm  # weights from a DDR3 model
make mega-sim NET=build/charlm4-p32  # the Tang Mega 138K Pro design with that model
make mega NET=build/charlm4-p32 MEGA_HOST=user@host  # its bitstream (Gowin EDA, Linux)

python tools/host.py --port <serial device> ping
python tools/host.py --port <serial device> run --n 10000
python tools/host.py --port <serial device> cycles
python tools/host.py --port <serial device> --n 10 play   # step through the flash images
```

The `fpga` targets need `nextpnr-himbaechel` and `gowin_pack` on `PATH`; the
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) provides both.

Add `ARCH=mlp` (or `ARCH=stress`) to `model`, `sim`, `sim-full` or `wave` to
use another network instead of the default CNN. Add `LANES=16` to build a
network, the testbench and the synthesis for 16 MAC lanes, e.g.
`make cifar10-ci LANES=16 && make sim-full MEM=build/cifar10-ci-p16 LANES=16 N_FULL=32`.

## License

Apache-2.0. See [LICENSE](LICENSE).
