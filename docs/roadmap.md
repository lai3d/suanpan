# Roadmap

[中文版](roadmap.zh-CN.md)

The concrete work, stage by stage; [three-stages.md](three-stages.md) says
what each stage means. Update this file in the same commit as the work it
describes, and keep the Chinese version in step.

Status: **done** (✅), **in progress**, **next**, **planned**, **optional**,
**not started**.

## Stage 1: RTL and simulation (done)

| Item | Status |
|---|---|
| INT8 accelerator: convolution, max pooling, fully connected, residual connections | ✅ done |
| Bit-exact golden model, every logit compared | ✅ done |
| ONNX compiler (PyTorch LeNet-5, CIFAR-10 CNN, residual CIFAR-10 network, vision transformer) | ✅ done |
| Pre-layout synthesis estimates on SKY130 | ✅ done |

## Stage 2: FPGA (Tang Nano 20K)

| Item | Status |
|---|---|
| Wrapper, open-source build, gate-level simulation | ✅ done |
| Every network's full test set on the board, bit-exact | ✅ done |
| Residual CIFAR-10 network with its weights in SDRAM | ✅ done |
| SDRAM reads streamed within an open row (loading 14% -> 1.6%) | ✅ done |
| System clock 27 -> 54 MHz with the PLL (every network 2x faster) | ✅ done |
| Standalone: bitstream in flash, weights and demo images in SPI flash, copied to SDRAM at power-up; runs without a computer | ✅ done |
| Transformer support: matrix products of two activations (Q·Kᵀ, attention·V), softmax, LayerNorm, position embeddings, a 64-entry layer table and 4,096 parameter words; a small ViT trained in PyTorch, imported from ONNX, runs the CIFAR-10 test set on the board bit-exact (80.56%, weights in SDRAM, 20.6 ms per image) | ✅ done |
| A tiny diffusion transformer (DiT) generating 32×32 images on the board: attention engine and multi-step denoising, a scaled-down video-model workload | ✅ done: a class-conditioned DiT trained in PyTorch draws MNIST digits (4×4 patches, 64 tokens, 3 blocks, conditioning added to the tokens rather than adaLN, v-prediction); the host runs 20 DDIM steps, the board the model, every output of 200 steps bit-exact at 8 and 16 lanes; 1.31 million cycles a step (24.2 ms), 0.5% waiting for weights from SDRAM, compute-bound where the LM is bandwidth-bound; 16 lanes 742,618 (1.76x); up to 4,096 outputs. Not yet: the sampler on the board (standalone) |
| A small language model on the board, generating text token by token: causal attention with a KV cache, embedding lookup, RMSNorm, SiLU; weights streamed from SDRAM for every token, the bandwidth-bound regime of LLM decoding | ✅ done: causal softmax and the KV cache (K and transposed V written per token, `tok_pos`, set by the host with `T`), RMSNorm and activation tables (SiLU, GELU, sigmoid, tanh); a character-level model trained in PyTorch on Tiny Shakespeare (112,641 parameters, 55.47% next-character accuracy in INT8), imported from ONNX, generates text on the board one character per inference, bit-exact (640 tokens): 49,579 cycles (0.92 ms) per character, 58.7% of them loading weights from SDRAM at 95% of its bandwidth |
| Weight loading overlapped with computing (SDRAM mode): the weight memory becomes a ring with its own write port, filled from SDRAM layer after layer while the layers run | ✅ done: language model 49,579 -> 26,502 cycles per character (1.87x), the ring is the largest layer rounded up to whole block RAMs (no extra block RAM); residual network 0.6% waiting for weights instead of 1.6% |
| Wider datapath, P = 8 -> 16 lanes (compiler, layer table, testbenches; block RAM is the limit) | 16 lanes in the RTL, the compiler and the testbench (`LANES=16`), every network that compiles for them bit-exact in simulation; CIFAR-10 CNN and residual network 2.0x fewer cycles, character LM 1.71x, MNIST CNN and LeNet-5 slower (their first layer's outputs are padded to 16); attention heads, softmax and LayerNorm rows must be multiples of 16 (the ViT's heads of 24 are not); 377k µm², 3.2 ns. On the board (16-byte words throughout the wrapper; shallow buffers as two halves in one dual-port block RAM): MNIST CNN, CIFAR-10 CNN, LeNet-5 and the character LM bit-exact on their full test sets; only the CIFAR-10 CNN is faster there (3.69 ms instead of 7.37 ms), the LM stays SDRAM-bound, the residual network does not fit (51 of 46 block RAMs). ✅ done |
| 32 lanes, for the Tang Mega 138K Pro's DDR3 (32 bytes a cycle at 100 MHz is its 3.2 GB/s) | ✅ in simulation (`LANES=32`): every network that compiles for 32 lanes bit-exact (the regression networks with their token counts scaled by P/16); one RTL fix, softmax's row maximum again (it compared 16 of the 32 bytes), now a tree for any P up to 32 with at most two levels between registers; MLP 3.87x fewer cycles than 8 lanes, character LM 2.64x, DiT 2.80x, the CIFAR-10 networks no faster than at 16 (their 16-channel layers are padded to 32); 498k µm², 4.25 ns (the adder tree of 32 products); the DDR3 fetcher passes at 32 (one word a beat). Not run on the GPU executor or any board yet |
| 4-bit weights (INT4, two to a byte), the language model's bandwidth bottleneck halved | ✅ done: the `w4` descriptor bit (the descriptor widens to 320 bits, 63 of them spare) makes the weight pointer count half words, nibbles sign-extended into the same 8-bit multipliers; quantization-aware training keeps one scale per output channel (rounding after training lost 6.5 points of next-character accuracy, group scales of 16 still 2.1; trained with 4 bits: 1.4); the character LM with 4-bit hidden layers (52.34% on 512 positions, 55.47% with 8 bits) runs on the board bit-exact (640 tokens), weights 108.6 -> 56.3 KB, 26,502 -> 20,644 cycles per character at 8 lanes and 26,153 -> 12,187 (2.15x) at 16, where waiting for weights falls from 54.2% to 1.7%. Not yet: group scales, for models trained without the rounding |
| GPU executor: a compiled network's memory images run on a GPU (Vulkan), one layer descriptor per dispatch, every logit checked | ✅ done: every test network bit-exact on an AMD Radeon Pro 560 (and five on an Intel HD 630), 16 of 19 deliberate mistakes caught; 3 to 10 times faster than the board on the large networks, slower on the small ones |
| DDR3 weight fetcher for the Tang Mega 138K Pro: Gowin's DDR3 IP's user side (256-bit beats at 100 MHz) into the weight ring, with a model of that user side | ✅ in simulation (`fpga/ddr3_fetch.sv`, `tb/ddr3_model.sv`, `make sim DDR3=1`): four networks bit-exact with the smallest rings, 40% random stalls, read latencies of 1 to 2,000 cycles and weights at odd DDR3 addresses; all 14 deliberate mistakes caught. The interface is from the IP's port list and Sipeed's DDR3 test, so the board must confirm it; no 138K top level yet |
| HDMI output: input image, class, logits | optional |
| Weights streamed through a ring smaller than a layer (the 138K's 750 KB of block RAM cannot hold one of a 0.5B model's 4.4 MB matrices) | ✅ in simulation (`W_STREAM`, DDR3): a layer is handed over at once, the walk stops while its next word is not in, and the words it has read are written over; a layer with one output pixel (a decoder's token, a fully connected layer) may be longer than the ring, every logit bit-exact at 8, 16 and 32 lanes and with 4-bit weights; the character LM runs in 17 words (its largest layer is 1,088), waiting a third of the time, and does not wait at 64; 13 of 15 deliberate mistakes caught (the other two cannot change a result). Not yet: prefill (several tokens) of a layer longer than the ring, which needs each weight word applied to every token first |
| A board with DDR for real language models (100M–1B parameters): gigabytes per second instead of the Tang Nano's 0.2 GB/s, and a faster host link | survey done ([boards.md](boards.md)): open-source DDR reaches 1.6–3.2 GB/s at best and is experimental; with Gowin's tools on a Linux machine the Tang Mega 138K Pro (DDR3, 3.2 GB/s: 800 MT/s by Gowin's data sheet and its DDR3 IP; PCIe 3.0 x4) is the choice; the commercial Gowin EDA got a licence from Sipeed's server there and built a bitstream for the board's FPGA, also of Sipeed's DDR3 test with the DDR3 IP generated again. Not bought yet |

## Stage 3: ASIC (started)

| Item | Status |
|---|---|
| Full physical design on SKY130 with OpenLane (floorplan, placement, clock tree, routing, sign-off) | in progress: the logic alone, its memories replaced by ports, is placed, routed and checked with LibreLane (OpenLane 2's continuation), `make asic`: 0.870 mm², no design-rule or LVS difference, and the routed netlist runs ten networks bit-exact with the memories attached again; between flip-flops 6.2–6.4 ns at the typical corner (2.7 ns estimated before layout) and 12 ns at the slow one, which misses the 10 ns asked for. Not yet: the memories (next item), pads and a top level, timing met at the slow corner |
| Real SRAM macros instead of behavioural memories | in progress: `sram_sp` built from the SKY130 PDK's three OpenRAM macros (`asic/sram_sp_sky130.sv`) runs fifteen networks bit-exact on the macros' models (`make sram-sim`), and all eight faults put into it on purpose fail; at the default sizes the memories are 124 macros and 34.18 mm², 39 times the logic (`make sram-plan`). Sized to the MNIST CNN (10 macros, 2.28 mm²; the owner's choice for a first layout), the logic and the macros are placed, routed and checked together (`make chip`): 4.534 mm², design rules, LVS and XOR without a difference, the routed netlist bit-exact on ten images; 7.49 ns at the typical corner, set by a path between flip-flops (the logic alone: 6.2–6.4 ns): a memory's data comes after the falling edge, so with `MEM_REG` every memory has a register behind it and a word arrives two cycles after its address (`make sim MREG=1`, the same logits in 8,659 cycles instead of 8,651; without it the clock was 8.28 ns, set by a path out of a memory). Nothing is preloaded: with `LOAD` the host writes weights, parameters, activation tables and constant tensors through one port (`ld_sel`; `make sim LOAD=1`), and the layout is of that version. Not yet: a top level that brings the 649 pins down to a host's few wires, timing met at the slow corner |
| Power estimate | not started |
| Cost and schedule of a shared-wafer (multi-project) run | not started; a decision for the owner |
