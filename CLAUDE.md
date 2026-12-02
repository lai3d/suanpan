# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

suanpan is an INT8 neural-network inference accelerator written in SystemVerilog, developed in three stages (see `docs/three-stages.md`). `README.md`, `docs/three-stages.md` and `docs/roadmap.md` each have a Chinese translation next to them (`*.zh-CN.md`); whenever you change one, change the other in the same commit, including every number. `docs/roadmap.md` lists the work item by item; update an item's status in the commit that changes it. Stage 1 is done: RTL verified in simulation against a bit-exact integer model, plus pre-layout synthesis estimates. Stage 2 is in progress: a Tang Nano 20K demo builds to a bitstream, passes gate-level simulation, and runs on a real board bit-exact against the golden model (full test sets of the MNIST CNN, LeNet-5 and CIFAR-10 CNN, and `build/restest`; the residual CIFAR-10 network runs with its weights in the board's SDRAM). It also runs standalone from the board's flash. There is no tapeout flow.

## Commands

Tools: `iverilog`, `verilator`, `yosys`, and Python with `numpy` (`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`). The Makefile calls `.venv/bin/python`; override with `PY=python`.

```bash
make model      # train + quantize + export memory images to build/<arch>/
make sim        # 100 images under Icarus Verilog (N=<count> to change)
make sim-full   # all 10,000 test images under Verilator
make wave       # one image, dumps build/tb.vcd
make lint       # verilator --lint-only -Wall on the RTL
make synth      # Yosys + ABC onto SKY130, PERIOD=<ps>
make test-compiler   # compiler tests incl. byte-exact ONNX round trip
make restest         # small random residual network -> build/restest (RTL regression)
make resnet          # compile examples/cifar10_resnet.onnx -> build/resnet
make lenet5          # compile examples/lenet5.onnx -> build/lenet5
make cifar10         # compile examples/cifar10.onnx (downloads CIFAR-10, 163 MB)
make cifar10-ci      # same network from the small .npz subsets in examples/

make fpga-sim      # Tang Nano 20K wrapper in RTL simulation
make fpga          # synth_gowin + nextpnr-himbaechel + gowin_pack -> build/fpga/top.fs
                   # NET=build/<network> picks the compiled network (default build/cnn)
make fpga-gatesim  # simulate the placed-and-routed netlist
make fpga-load     # openFPGALoader, SRAM (volatile); fpga-flash writes flash
```

The `fpga` targets need the OSS CAD Suite on `PATH` (Homebrew has no `nextpnr-himbaechel`). Vendor tools are not an option on macOS.

- `ARCH=cnn` (default), `ARCH=mlp` or `ARCH=stress` selects the network for `model`, `sim`, `sim-full` and `wave`. Each has its own `build/<arch>/` directory. `MEM=<dir>` points the simulation at any compiled network instead, e.g. `make sim-full MEM=build/lenet5 N_FULL=300`.
- `make test-compiler` needs `make model` to have been run for `cnn`, `mlp` and `stress`, because it round-trips their ONNX files.
- **CI has a 45-minute limit and has hit a limit before.** It runs every network; a 10,000-image run of a large network takes minutes there. When adding a network or lengthening a test, check the step timings of a recent run and trim image counts (`N`, `N_FULL`) rather than letting the job time out, which shows up as "cancelled", not as a failure. CIFAR-10 runs in CI from `examples/cifar10_*.npz` (32 test images) because the dataset server is slow.
- `build/restest` is the regression for the shortcut path and the third buffer: `make restest && make sim MEM=build/restest N=200`. None of `cnn`, `mlp`, `stress`, LeNet-5 or the plain CIFAR-10 network has a residual connection, so they pass even if that logic is broken.
- The residual CIFAR-10 network takes 2.2 million cycles per image: one image is minutes under Icarus and 10,000 are about an hour under Verilator. Use `N_FULL` and a second build directory (`VOBJ=build/obj2`) if another Verilator run is in progress, since `sim-full` rebuilds the binary in place.
- `examples/lenet5.onnx`, `examples/cifar10.onnx` and `examples/cifar10_resnet.onnx` are committed. Regenerating them needs PyTorch, which is not in the project environment: `uv run --python 3.13 --with torch --with onnx examples/train_lenet5.py`. That interpreter may lack system certificates, so let the project environment download a dataset first (`python model/datasets.py cifar10 examples` does, and also rewrites the CI subsets); do not disable certificate checks.
- The quickest check after an RTL change is `make sim N=5`. Before finishing, run `make lint` and `make sim-full` for `ARCH=cnn`, `ARCH=mlp` and `ARCH=stress`; CI runs all three. The MLP exercises the fully-connected path as a degenerate convolution. `stress` is not a useful network: it exists to hit hardware corner cases (padded convolutions at stride 1 and 2, max pooling over one-word and two-word pixels, a hidden layer with one-word windows so outputs complete on consecutive cycles, a single-channel input padded to 8, and a layer width that is not a multiple of 8). If you add a corner case to the RTL, extend `stress` to reach it.
- `sim` and `sim-full` exit non-zero unless the testbench prints `RESULT: PASS`.
- Verilator's generated makefile cannot build in a path containing spaces. If the checkout lives under one, pass `VOBJ=<dir without spaces>` to `make sim-full`.
- `make model` downloads MNIST into `data/` on first run. `build/`, `data/` and `.venv/` are not committed.

## The one invariant

`model/nnc.py` contains an integer-only reference (`int_layer` / `golden`) that must match the RTL datapath **bit for bit**. The testbench compares every logit, not just the predicted class. Any change to arithmetic in `rtl/nn_accel.sv` (rounding, saturation, widths, operand order) needs the same change in `int_layer`, and vice versa. The shared definition is:

```
acc = sum(w_int8 * x_int8) + bias_int32
hidden layer: y = clamp((acc * M + 2^(S-1)) >> S, 0, 127)
last layer:   logits = raw acc, class = argmax
```

## Architecture

The hardware is network-agnostic. A network is three memory images produced by the compiler (weights, parameters, layer table) plus a `meta.hex` the testbench reads; the RTL has no knowledge of MNIST or of a particular topology.

**One address walker for every layer type.** There is no convolution engine. Activations are stored HWC with the channel count zero-padded to a multiple of `P=8`, so one pixel is a whole number of 64-bit words and each kernel row of a window is a contiguous run of words. A window is `kh` rows of `kw` pixels; the pointer reads `rd_words` words of each pixel, then steps `pix_step` to the next pixel or `row_step` to the next kernel row. The window origin moves by `step_x` / `step_y` words, which is how stride is expressed. A fully-connected layer is one output pixel whose single "pixel" is the whole input. Padding is never stored: the origin starts at a negative address (`org`, two's complement, pointer arithmetic wraps) and a pair of image-coordinate counters (`ix_cur`, `iy_cur`) flag words that lie outside the image so stage 0 can zero them. Max pooling reuses the same walk but reads one word per pixel, takes a lane-wise maximum at stage 1, and writes whole words, bypassing the multipliers and the post pipeline.

**The layer table is the contract between Python and RTL.** Each layer is one 208-bit descriptor. Its bit layout is defined twice and must stay in sync: `CFG_FIELDS` in `model/nnc.py` and the header comment plus the `S_LOAD` state in `rtl/nn_accel.sv`. `compile_program()` in `nnc.py` is where a layer's geometry is turned into those fields and where weights are packed in the order the hardware reads them (per output channel: `ky`, `kx`, padded channel). The other contract is the 54-bit parameter word, one per output channel (`params.hex`): bias, multiplier M, shift S. Widths appear in the testbench and the FPGA wrapper too (`cfg_data`, `cfg_rom`), so a change to either format touches four files.

**Control flow in `nn_accel.sv`.** Only address generation is a state machine; everything after it is a feed-forward pipeline. The front end (`state`) issues one memory word per cycle in `S_MAC` and, on the last word of an output, moves the channel / pixel / row counters on so that the next output's first word follows in the very next cycle. Words flow through four stages (`v0`..`v3`: registered operands, registered products, adder tree, accumulate) carrying tags: `f` first word of an output, `l` last word, `e` last word of the layer. The accumulator starts from the bias on the first word. When a last word reaches stage 3 (`handoff`) the sum enters the post pipeline (`pv[0..6]`): four 9x17 multiplies, two combine stages, round, shift, clamp, write. Output bytes are assembled into a full word before being written. There are three activation buffers; each layer's descriptor names the one it reads (`src_buf`), the one it writes (`dst_buf`) and, for a residual layer, the one holding the shortcut (`skip_buf`). `allocate_buffers` in `nnc.py` assigns them by liveness, and a plain chain comes out alternating between 0 and 1.

Things that follow from this design:

- An output costs exactly as many cycles as its window has words, so windows can be one word long and several outputs can be in flight at once. Per-output state must travel as tags or be counted on the post side (`o_cnt`); a single "current output" register is not enough.
- `b_q` holds an output's parameter word for only one cycle when windows are one word long, which is why it is captured at stage 0 and carried along (`par_r0..2`), and why M and S continue down the post pipeline with the data (`p0_m`, `p*_s`) instead of being per-layer constants.
- The front end drains everything in flight (`S_DRAIN`) before changing layer, because the next layer reads the buffer the current one is still writing and `c_pool` and `c_last` are per-layer constants.

**The compiler has two front ends and one back end.** `model/train.py` (numpy training of the built-in networks) and `tools/compile.py` + `model/onnx_io.py` (ONNX import) both produce the same description (input shape, layer specs, float weights) and hand it to `model/nnc.py`, which owns the rewrites, quantization, the golden model, capacity checks and the export. A change to quantization or to a file format belongs in `nnc.py` only. The round-trip test (`train.py` -> ONNX -> `compile.py` must be byte-identical) is what keeps the two paths honest; if it fails after a change, one path was changed and the other was not.

**Networks are graphs of tensors, not lists of layers.** Tensor 0 is the input and tensor i+1 the output of layer i; `links[i] = (src, add)` says what layer i reads and which tensor, if any, is added before its ReLU. `geometry` copies these into each layer dict. Anything that walks a network (`float_forward`, `quantize`, `golden`, `pad_conv_channels`) keeps a list of tensors rather than a running value. A residual add is not a layer: the ONNX importer folds it into the convolution it follows, and the hardware adds the shortcut byte in the post pipeline (`p1_skip` … `p3_rc`). Shortcut tensors must be post-ReLU, because stored activations are 0..127; that is why projection shortcuts are rejected. Layout rewrites of the input (`rewrite_s2d`, `rewrite_fc_input`, `apply_overlap`) apply only when `input_is_private`.

**Rewrites must preserve the function exactly.** `pad_conv_channels`, `rewrite_fc_input`, `rewrite_s2d` and `apply_overlap` change layout, never results; `tests/test_compiler.py` checks each against the float model. Unsupported ONNX constructs raise `CompileError` with a reason. Do not add a fallback that compiles something approximately.

**Overlap packing is a compiler feature, not a hardware one.** `apply_overlap` marks the first layer (`geo[0]["ovl"]`); `compile_program` then emits a window of `ceil(kw/n)` words with `pix_step = n`, the weights are regrouped to match, and `export` writes the input with every word holding `n` consecutive pixels and with the zero padding stored (so that layer has `pad = 0`). The golden model still runs on the plain tensor, which is why logits must not change when it is switched on or off. `stress` opts out (`"overlap": False`) to keep the one-word-per-pixel first layer and its hardware padding covered; `compile.py --no-overlap` does the same for an ONNX model. `hardware_walk` in `tests/test_compiler.py` executes a layer descriptor the way the RTL does and is the quickest check of any change to window addressing.

**Input layout is part of the model.** The default CNN stores its input space-to-depth (`"s2d": 2` in `ARCHS`, or applied automatically by `rewrite_s2d` on the ONNX path): 2x2 pixel blocks become 4-channel pixels. It is a pure rearrangement done by the exporter; the hardware does not know about it. Anything that feeds images to the accelerator (the testbench's `images.hex`, the FPGA demo ROM) must use the same layout.

**Memories are black boxes in synthesis.** `rtl/sram_sp.sv` is a behavioral synchronous-read memory standing in for SRAM macros. `syn/synth.sh` reads it with `-lib`, so reported area and timing cover logic only. The testbench loads weight and bias images by hierarchical reference (`dut.u_wmem.mem`).

## Things that are easy to get wrong

- **Yosys adder mapping.** Yosys/ABC defaults are area-oriented and turn adders into ripple-carry chains, which hides the real critical path and makes timing jump between revisions for no RTL reason. `syn/synth.sh` deliberately maps to Kogge-Stone, passes `-noabc` to `synth`, and uses `syn/abc.script`; keep all three when changing the flow.
- **Reading ABC's timing.** ABC's area recovery relaxes every path up to the slowest one, so the path `stime -p` prints is not necessarily the cause. When timing regresses, compare against `main` under the same flow before touching RTL.
- **Shared adders are explicit on purpose.** `acc_y` (accumulate or bias) and `add_y` (Horner step or rounding) are each written as one adder with muxed operands. Writing them as separate `+` expressions in different FSM states makes Yosys merge them into a slower structure.
- **Icarus is the stricter front end.** It rejects enum assignment through a ternary (`state <= c ? A : B`) and warns on variable part-selects inside `always_comb`; use `if/else` and per-lane loops as the existing code does. Code must build under both Icarus and Verilator.
- **Make arguments, not strings.** `make sim MEM=build/x N=5` takes separate words. Passing them through one quoted shell variable makes `MEM` contain a space, and the model rule then runs `train.py` with garbage and the simulation with the default image count.
- **Layer constraints.** Convolution output channels must be a multiple of 8 (`compile_program()` asserts it), pooling is max only, the last layer uses one requantization scale because its raw sums are compared, and the layer table holds 8 entries (`MAX_LAYERS`).
- **Mutation-test new datapath logic.** The networks pass easily when a feature is simply not exercised. After adding logic, break it on purpose in a copy under `build/` (never by editing and reverting the working tree) and confirm `stress` fails.
- **Buffer sizes are parameters.** `A_AW`, `W_AW`, `B_AW` in `nn_accel.sv` bound the largest feature map, weight count and parameter count; `LIMITS` in `nnc.py` mirrors the defaults so the compiler can refuse networks that do not fit. The testbench has its own `A_AW` and `MAX_*` limits that must cover the network being run.

## FPGA flow

- **The FPGA design is built around one compiled network.** `nnc.export` writes `net_params.vh` into the network's directory: exact memory depths, address widths, and the paths of the memory images. `fpga/tangnano20k/top.sv` and `tb/tb_fpga_top.sv` `` `include `` it, so the network directory must be on the include path (`-I`); the Makefile and scripts do this from `NET`. Nothing about a particular network belongs in `top.sv`.
- **Memories are sized exactly on the FPGA, and to 2^AW elsewhere.** `nn_accel` takes `W_DEPTH`, `BUFA_DEPTH`, `BUFB_DEPTH`, `B_DEPTH` (0 = full). Buffer A holds the input and odd layers' outputs, buffer B even layers' outputs, so they differ. Addresses at or above a depth are never written; padded layers do read there, and those words are zeroed at stage 0, so do not add logic that uses `a_q` before the mask.

- **A failing gate-level simulation is not automatically a design bug.** Yosys' Gowin simulation library declares the block RAM (`SPX9`) and the multipliers as black boxes, so their outputs are X. `fpga/gowin_sim.v` holds behavioural models written from Yosys' own mapping files (`brams_map.v`, `dsp_map.v`), and `fpga/gatesim.sh` swaps them in. If synthesis starts using a cell that has no model there, the symptom is X on the outputs with a correct cycle count.
- **Partially initialized ROMs look uninitialized in a dump.** Yosys prints `INIT` MSB-first, so a ROM whose upper addresses are unused starts with a long run of `x`. Count defined bits before concluding a `$readmemh` did not load.
- **Block RAMs are limited to 18-bit data** in `fpga/tangnano20k/build.sh`, by running the memory-mapping step of `synth_gowin` by hand with a copy of Yosys' `brams.txt` that omits width 36. Any 36-bit `SPX9` makes nextpnr report hold violations on its `ADB*` pins, for every seed. Small, wide memories are the ones Yosys maps that way, so shrinking a buffer can make the violations appear.
- **UART protocol lives in three places** that must agree: the sequencer in `fpga/tangnano20k/top.sv`, the host model in `tb/tb_fpga_top.sv`, and `tools/host.py`. `host.py run --port <dev> --mem build/<network>` checks every logit on a real board, reads the output count from `meta.hex`, and ends with the board's cycle count (`'C'`); `python tools/host.py frames` exercises its framing without one. The board's USB bridge shows up as two serial ports; the UART is the second one (the first is the JTAG side).
- **The clock is 54 MHz by default**: `clkgen.sv` doubles the 27 MHz crystal with the rPLL (`FREQ=27` in `build.sh` / the Makefile skips it). `top.sv` derives the UART divider, timeouts, SDRAM waits and SDRAM read sampling point from `CLK_HZ`; `build.sh` sets them explicitly for synthesis. The testbenches take `-DCLK_MHZ` (default 54): RTL simulation feeds that clock straight in with the PLL off; GATE mode feeds 27 MHz and relies on the rPLL model in `fpga/gowin_sim.v`, which Yosys ships as a black box. To add a frequency, get the dividers from `gowin_pll` in the OSS CAD Suite, add a `case` to `build.sh` and `build_sdram_test.sh`, check the SDRAM waits in `sdram.sv` still meet the model's ns limits, and rescan the read latency on the board.
- **The UART runs at 3 Mbaud by default** (18 clocks per bit at 54 MHz; `BAUD=` in `build.sh`, `--baud` in `host.py`). The board's USB bridge handles it; `build.sh` refuses a rate that does not divide the clock exactly (1M, 1.5M, 3M were tested). The `GATE` default `CPB` in `tb/tb_fpga_top.sv` follows `CLK_MHZ`, which must match the build, because the netlist has no parameters.
- **Gate-level simulation runs at the real baud rate**, so it sends one image (`+N=1`) and checks its logits and cycle count. `make fpga-gatesim` takes about 4 minutes for the MNIST CNN; CIFAR-10 takes much longer, so CI only places and routes it.
- **The cycle count is the accelerator's busy time**, the same quantity `tb_nn_accel` prints as `cycles / inference (compute only)`. `'C'` on the board, the FPGA testbench (which counts the busy LED) and `tb_nn_accel` must agree. In SDRAM mode it also includes weight loading, which depends on refresh timing, so only the board and the FPGA testbench's busy LED agree there.
- **SDRAM mode (`SDRAM=1`) keeps the weights off chip.** `nn_accel` with `W_EXT` holds one layer's weights (`NET_WC_WORDS`, addressed from 0) and waits in `S_WWAIT` after loading each descriptor until `wl_ready`; `wseg.hex` gives each layer's segment of `weights.hex`. The wrapper (`top.sv`) fills it from SDRAM through `fpga/sdram.sv`; `make sim WEXT=1` checks the accelerator side with the testbench as loader. The SDRAM pins are placed by name (`O_sdram_*`, `IO_sdram_dq`), no constraints needed. The controller keeps one row open and issues a READ or WRITE every cycle within it; `req_ready` depends on `req_addr`, so requesters must hold a request until it is accepted. It samples read data `rd_lat` half cycles after READ (4 at 27 MHz, 5 at 54 MHz, odd = falling edge); the board adds about 7 ns (`T_D` in the model), which is why 54 MHz needs the half cycle. Test a latency or timing change with `make sdram-test` across seeds, scanning every half-cycle latency, and check that a whole cycle earlier or later fails. `tb/sdram_model.sv` checks tRCD, tRP, tWR, tRAS, tRFC and bus turnaround; one cycle already meets tRCD, so the second cycle the controller waits is margin.
- **Standalone mode (`FLASH=1`, the default) reads the configuration flash.** After configuration the MSPI pins 59-62 are user IO only because `gowin_pack --mspi_as_gpio` is passed; nextpnr places them from the `.cst` without any option. `fpga/spi_flash.sv` reads it (03h, 13.5 MHz). `top.sv`'s flash player checks a header at 4 MB (`tools/host.py flashimg`, `make fpga-flash-data`) and feeds the flash bytes into the same command receiver the UART uses, so `W` and `I` have one implementation; the receive mux must stay on the player until its last byte is taken (`playing` includes `pl_valid`). `'N'` over the UART is a button press. `make fpga-sim FLASH_DATA=1` fills `tb/spi_flash_model.sv` and checks every played reply; without it the model reads as erased flash and the wrapper must behave as before. On the board, listening on the UART while openFPGALoader loads gives garbage, so test playback with `tools/host.py play`, not by catching the power-up reply. `make fpga-flash` overwrites the board's factory demo.
- **Yosys' `IOBUF` simulation model is broken** (it never drives `O`), so `fpga/gowin_sim.v` replaces it; without that, every SDRAM read in gate-level simulation is z.
- **Board facts.** Pins are from Sipeed's example repo (clock 4, LEDs 15-20 active low, button 88, UART tx 69 / rx 70), and all of them work on the board. led[0] is the LED next to button S1 and is the class LSB; button 88 is S1. The button's polarity is still unverified, which is why the wrapper triggers on any debounced change.

## Reporting numbers

Synthesis results are pre-layout estimates: typical corner, no wire load, no SRAM timing, no power. When updating figures in `README.md`, keep that caveat and rerun `make synth` rather than reusing old values; small differences between runs or Yosys versions are mapper noise, not design changes.
