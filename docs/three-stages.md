# Designing your own chip: three stages

[中文版](three-stages.zh-CN.md)

"Designing a chip yourself" can mean three quite different things. They differ
by orders of magnitude in cost and in what you hold at the end. This project
takes them one at a time and only moves on when the previous stage has
numbers to justify it.

| Stage | What you end up with | Cost | Status in this repo |
|---|---|---|---|
| 1. RTL + simulation | A design in Verilog that runs inference in a simulator | Free, open tools | Done |
| 2. FPGA | The same design running on real hardware | A development board | Runs on a Tang Nano 20K, bit-exact against the golden model |
| 3. ASIC tapeout | An actual chip | From thousands of dollars upward | Started: the logic, the memories of one small network and a ring of pads are placed, routed and checked as one layout on SKY130; nothing manufactured |

## Stage 1: RTL and simulation

You describe the hardware in a hardware description language and run it in a
simulator. Nothing physical exists, but the design is real: every register,
adder and memory is specified, and a synthesis tool can turn it into gates.

What this stage proves:

- **The design is correct.** Here that means bit-exact: all 10,000 MNIST test
  images produce the same logits as an integer reference model.
- **Roughly how big and fast it would be.** Synthesis onto an open cell
  library (SKY130) gives a gate count and a longest-path estimate.

What it cannot tell you: real wire delays, clock distribution, memory timing,
power. Those need a physical implementation.

Tools: Icarus Verilog and Verilator to simulate, Yosys to synthesize. All open
source. See the [README](../README.md) for what this stage produced.

## Stage 2: FPGA

An FPGA is a chip whose logic can be reprogrammed. Loading the design onto one
makes it run on real hardware, at real speed, with real memories and real
clocks, without manufacturing anything.

What this stage adds:

- **Evidence beyond simulation.** Timing is checked by a place-and-route tool
  against the actual device, and the result can be observed with a logic
  analyser or simply on LEDs.
- **A measured clock rate and resource usage** instead of estimates.
- **A way to connect to the outside world**: a host, a camera, a sensor.

What it costs: a development board. For this design the binding constraint is
block RAM, not logic. The first target is the Sipeed Tang Nano 20K, because it
is inexpensive, has enough block RAM, carries its own USB programmer, and is
supported by an open-source toolchain that runs on macOS and Linux.

Status: the demo in [`fpga/tangnano20k`](../fpga/tangnano20k) synthesizes,
places, routes and packs into a bitstream with the open flow, meeting timing
with a wide margin. A gate-level simulation of the routed netlist gives the
same answer as the RTL. On a physical board, the full test sets sent over
the UART give exactly the golden model's logits: 10,000 images each for the
MNIST CNN, LeNet-5 and the CIFAR-10 CNN, and 200 inputs of a small residual
network, with no mismatch. The cycle counts read back from the board equal
the simulated ones: with the PLL at 54 MHz an MNIST image takes 0.16 ms, a
CIFAR-10 image 7.4 ms. The residual CIFAR-10 network does not fit the board's block RAM,
so its weights live in the board's SDRAM and stream on chip layer by layer
while the layers run: all 10,000 test images give the golden logits
(87.72%), at 40.3 ms per image.

An FPGA is not a small ASIC. It is slower and far less power-efficient than
the same design as a custom chip, and FPGA-specific blocks (block RAM, DSP
multipliers) do not carry over. What carries over is the RTL and the
confidence that it works.

## Stage 3: ASIC tapeout

Here the design is manufactured. Synthesis is followed by physical design:
floorplanning, placement, clock-tree synthesis, routing, and sign-off checks
for timing, design rules and layout-versus-schematic. The output is a layout
file sent to a foundry.

Two very different versions of this exist:

- **Mature process, shared wafer.** Open process design kits such as SkyWater
  130 nm, together with open flows such as OpenLane, let an individual submit
  a small design on a multi-project shuttle. The cost is in the range of
  thousands to low tens of thousands of dollars and the turnaround is months.
- **Advanced process.** At 7 nm and below, mask sets, licensed tools and IP,
  and the engineering team put the cost in the tens of millions of dollars.
  This is company-scale work.

Cost figures here are rough orders of magnitude, not quotes; check current
shuttle pricing before planning around them.

Stage 3 is also where the parts this project has postponed become unavoidable:
real SRAM macros instead of behavioural memories, a pad ring, a clock and
reset strategy, power analysis, and a test plan for the fabricated part.

Status: the first step is taken. The accelerator's logic, with its memories
replaced by ports, goes through LibreLane (the continuation of OpenLane 2)
on SKY130 to a layout of 0.870 mm² that passes the design-rule and
layout-versus-netlist checks, and the routed netlist still gives the golden
model's logits in simulation. It also shows what the stage 1 estimate could
not: with real wires the longest path between flip-flops is 6.2 ns at the
typical corner, not 2.7 ns, and 12 ns at the slow corner. As configured
the memories would take 34 mm² of SRAM macros, 39 times the logic, so which
network a chip holds decides its size. Sized to the MNIST CNN, the logic
and ten macros are laid out together on 4.534 mm² and pass the same checks;
a 12.5 ns clock (80 MHz) is met there at every corner, and the longest
path is 6.25 ns at the typical corner. The memories' data comes
half a period late, so each has a register behind it, and the logic sets
the clock. A host loads that layout and reads its results over SPI: it has
seven signal pins, where the accelerator's own ports would be 649. With
a ring of the PDK's pads round it (21 pads, 7.145 mm²) it passes the same
checks and meets the same clock at every corner. Everything about
manufacturing is not started. See the
[README](../README.md#physical-design-stage-3-a-first-step).

## What a useful AI chip needs beyond the datapath

The multiply-accumulate core is the easy part. Three other things decide
whether a design is useful:

- **Memory.** Both the ASIC estimate and the FPGA build show the same thing:
  memory dominates area and is the scarce resource. Bandwidth to the weights,
  not multiplier count, usually limits throughput.
- **A programming model.** This design is driven by a table of layer
  descriptors written by the host, so a new network needs new memory images
  rather than new RTL. That table is the seed of an instruction set.
- **A software stack.** Something has to turn a trained model into those
  memory images. Here it is one Python script; for a real product it is a
  compiler, and it is routinely the larger half of the work.

## A realistic view

A small custom design will not beat a general-purpose GPU at being general.
It can win decisively in a narrow case: one class of model, a fixed
quantization format, a tight power budget. The sensible path is the one this
project follows: pick a workload, prove the design in simulation, prove it
again on an FPGA, and only then decide whether the numbers justify silicon.
