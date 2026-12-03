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
| ONNX compiler (PyTorch LeNet-5, CIFAR-10 CNN, residual CIFAR-10 network) | ✅ done |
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
| Transformer support: matrix products of two activations (Q·Kᵀ, attention·V), softmax, LayerNorm; a small ViT on CIFAR-10 on the board. Done so far: layers without ReLU (signed activations); products of two activations, transpose, heads written into one tensor, four buffers; softmax; LayerNorm; per-pixel biases (position embeddings) and a 64-entry layer table | in progress |
| A tiny diffusion transformer (DiT) generating 32×32 images on the board: attention engine and multi-step denoising, a scaled-down video-model workload | planned |
| A small language model on the board, generating text token by token: causal attention with a KV cache, embedding lookup, RMSNorm, SiLU; weights streamed from SDRAM for every token, the bandwidth-bound regime of LLM decoding | planned |
| Wider datapath, P = 8 -> 16 lanes (compiler, layer table, testbenches; block RAM is the limit) | planned |
| HDMI output: input image, class, logits | optional |

## Stage 3: ASIC (not started)

| Item | Status |
|---|---|
| Full physical design on SKY130 with OpenLane (floorplan, placement, clock tree, routing, sign-off) | not started |
| Real SRAM macros instead of behavioural memories | not started |
| Power estimate | not started |
| Cost and schedule of a shared-wafer (multi-project) run | not started; a decision for the owner |
