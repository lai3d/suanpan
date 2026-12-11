PY   ?= .venv/bin/python
RTL  := rtl/sram_sp.sv rtl/dot_unit.sv rtl/nn_accel.sv
TB   := tb/tb_nn_accel.sv
N    ?= 100
# Network to build and simulate: cnn (default) or mlp.
ARCH ?= cnn
# MAC lanes (the hardware's P, bytes per memory word): 8, 16 or 32. Networks
# compiled for 16 or 32 go to build/<name>-p16 or -p32; the testbench is
# built for LANES.
LANES ?= 8
LSUF := $(if $(filter-out 8,$(LANES)),-p$(LANES))
# Directory with the memory images. Override to run a network produced by
# tools/compile.py, e.g. `make sim MEM=build/lenet5`.
MEM  ?= build/$(ARCH)$(LSUF)
# Images for sim-full.
N_FULL ?= 10000
# Verilator's generated makefile cannot build in a path containing spaces;
# override VOBJ if this checkout lives under one.
VOBJ ?= build/obj

.PHONY: sdram-sim sdram-test model sim sim-full wave lint synth test-compiler restest signtest attntest smtest lntest vittest lmtest normtest w4test charlm charlm4 dit lenet5 cifar10 cifar10-ci resnet resnet-ci vit vit-ci fpga fpga-sim fpga-gatesim fpga-load fpga-flash fpga-flash-data flash-sim flash-test hdmi-sim hdmi-test hdmi-load gpu gpu-run asic asic-prep asic-sim asic-gatesim sram-sim sram-plan cf-sram chip-precheck chip-sim chip-top-sim chip-prep chip chip-gatesim chip-pads-sim chip-caravel-sim chip-caravel chip-caravel-gatesim chip-pads chip-pads-gatesim chip-finish chip-host-sim test-spi-host chip-board-sim chip-board chip-board-load mega-sim mega-top-sim mega clean

# Train + quantize the network, export memory images and golden vectors.
model $(MEM)/weights.hex:
	$(PY) model/train.py --arch $(ARCH) --onnx build/$(ARCH)$(LSUF)/model.onnx --lanes $(LANES)

# MREG=1: the memories' outputs registered (nn_accel's MEM_REG), with any
# of the modes below.
# WREG=1: the buffers' writes registered (nn_accel's WR_REG), likewise.
# LOAD=1: nothing preloaded, the testbench writes weights, parameters,
# activation tables and constant tensors through the host's write port.
# DDR3=1: weights loaded by fpga/ddr3_fetch.sv from a model of the DDR3 IP
# (tb/ddr3_model.sv), in a ring of W_RING words (default 2^14 - 1, 1 = the
# largest layer, 0 = the smallest that works); DDR3_SEED= varies its
# stalls, DDR3_STALL= (percent of cycles, default 10) and DDR3_LAT= (read
# latency in cycles, default 20) override the model's, DDR3_ORG= puts the
# weights at that word of DDR3 instead of 0.
# The fetcher streams (nn_accel's W_STREAM): W_RING=1 is the network's
# largest layer, as for SDRAM; W_RING=0 the smallest ring streaming allows
# (tools/min_ring.py: the largest layer with several output pixels, or a
# kernel), which for a decoder is a few dozen words.
DDR3_RING = $(if $(filter 1,$(W_RING)),$(shell $(PY) -c "print(max(int(l[-5:], 16) for l in open('$(MEM)/wseg.hex').read().split()))"),$(if $(filter 0,$(W_RING)),$(shell $(PY) tools/min_ring.py $(MEM)),$(W_RING)))
SIMDDR3 = $(if $(filter 1,$(DDR3)),-DDDR3 $(if $(W_RING),-DW_RING=$(DDR3_RING)))
DDR3ARGS = $(if $(DDR3_SEED),+DDR3_SEED=$(DDR3_SEED)) $(if $(DDR3_STALL),+DDR3_STALL=$(DDR3_STALL)) $(if $(DDR3_LAT),+DDR3_LAT=$(DDR3_LAT)) $(if $(DDR3_ORG),+DDR3_ORG=$(DDR3_ORG))
DDR3SRC = $(if $(filter 1,$(DDR3)),fpga/ddr3_fetch.sv tb/ddr3_model.sv)

# Quick check with Icarus Verilog (N images, default 100).
sim: $(MEM)/weights.hex
	iverilog -g2012 $(if $(WEXT),-DWEXT) $(if $(LOAD),-DLOAD) $(if $(MREG),-DMREG) $(if $(WREG),-DWREG) $(SIMDDR3) -DLANES=$(LANES) -o build/tb.vvp $(RTL) $(DDR3SRC) $(TB)
	vvp -n build/tb.vvp +MEM=$(MEM) +N=$(N) $(DDR3ARGS) | tee build/sim.log
	@grep -q "RESULT: PASS" build/sim.log

# Full 10,000-image test set with Verilator (compiled, much faster).
sim-full: $(MEM)/weights.hex
	verilator --binary --timing -Wno-fatal -O3 --Mdir $(VOBJ) $(if $(WEXT),-DWEXT) $(if $(LOAD),-DLOAD) $(if $(MREG),-DMREG) $(if $(WREG),-DWREG) $(SIMDDR3) -DLANES=$(LANES) \
	    --top-module tb_nn_accel -o tb $(RTL) $(DDR3SRC) $(TB) > build/verilator.log 2>&1 \
	    || (cat build/verilator.log; exit 1)
	$(VOBJ)/tb +MEM=$(MEM) +N=$(N_FULL) $(DDR3ARGS) | tee $(VOBJ)/sim-full.log
	@grep -q "RESULT: PASS" $(VOBJ)/sim-full.log

# Dump a waveform for one image -> build/tb.vcd
wave: $(MEM)/weights.hex
	iverilog -g2012 -o build/tb.vvp $(RTL) $(TB)
	vvp -n build/tb.vvp +MEM=$(MEM) +N=1 +VCD

WBITS = $(if $(filter 32,$(LANES)),256,$(if $(filter 16,$(LANES)),128,64))
lint:
	verilator --lint-only -Wall -Wno-UNUSEDSIGNAL -GP=$(LANES) --top-module nn_accel $(RTL)
	verilator --lint-only -Wall -Wno-UNUSEDSIGNAL -GP=$(LANES) -GW_EXT=1 -GW_STREAM=1 --top-module nn_accel $(RTL)
	verilator --lint-only -Wall -Wno-UNUSEDSIGNAL -GP=$(LANES) -GLOAD=1 --top-module nn_accel $(RTL)
	verilator --lint-only -Wall -Wno-UNUSEDSIGNAL -GP=$(LANES) -GMEM_REG=1 --top-module nn_accel $(RTL)
	verilator --lint-only -Wall -Wno-UNUSEDSIGNAL -GP=$(LANES) -GMEM_REG=1 -GW_EXT=1 -GW_STREAM=1 --top-module nn_accel $(RTL)
	verilator --lint-only -Wall -Wno-UNUSEDSIGNAL -GP=$(LANES) -GMEM_REG=1 -GWR_REG=1 -GW_EXT=1 -GW_STREAM=1 --top-module nn_accel $(RTL)
	verilator --lint-only -Wall -GWBITS=$(WBITS) -GRING_WORDS=1000 -GRING_AW=10 --top-module ddr3_fetch fpga/ddr3_fetch.sv
	verilator --lint-only -Wall -Wno-DECLFILENAME --top-module uart_spi fpga/uart.sv fpga/uart_spi.sv
	verilator --lint-only -Wall -Wno-DECLFILENAME --top-module hdmi_core fpga/uart.sv fpga/hdmi.sv fpga/tangnano20k/hdmi_core.sv

# Logic synthesis onto SKY130 (needs yosys); PERIOD is the target in ps.
PERIOD ?= 10000
synth:
	LANES=$(LANES) syn/synth.sh $(PERIOD)

# Physical design of the logic on SKY130 (asic/): `asic-prep` separates the
# logic from its memories and maps it to cells (needs yosys), `asic` runs
# place and route and the sign-off checks in LibreLane's Docker image (about
# 25 minutes). `asic-sim` runs the testbench on the separated logic with the
# memories attached again, `asic-gatesim` on a netlist of cells: the mapped
# one by default, the routed one with
# ASIC_NL=build/asic/runs/run/final/nl/nn_accel_logic.nl.v
ASIC_OUT := build/asic$(LSUF)
ASIC_NL  ?= $(ASIC_OUT)/nn_accel_logic_syn.v
SKY130_V ?= $(firstword $(wildcard $(HOME)/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_sc_hd/verilog))
asic-prep:
	LANES=$(LANES) asic/prep.sh $(PERIOD)

asic:
	LANES=$(LANES) PERIOD=$(PERIOD) asic/run.sh

asic-sim: $(MEM)/weights.hex asic-prep
	iverilog -g2012 -DLANES=$(LANES) -o $(ASIC_OUT)/tb.vvp rtl/sram_sp.sv \
	    $(ASIC_OUT)/nn_accel_logic.v asic/nn_accel_wrap.sv $(TB)
	vvp -n $(ASIC_OUT)/tb.vvp +MEM=$(MEM) +N=$(N) | tee $(ASIC_OUT)/sim.log
	@grep -q "RESULT: PASS" $(ASIC_OUT)/sim.log

# The memories as SRAM macros of the SKY130 PDK (asic/sram_sp_sky130.sv in
# place of rtl/sram_sp.sv, with the macros' own Verilog models): `sram-sim`
# runs the testbench on them, `sram-plan` lists the macros and their area
# (SRAM_NET=build/<network> for memories sized to one network). The models are
# copied with one line moved: they use `mem` before declaring it, which
# Icarus refuses.
SRAM_V   ?= $(firstword $(wildcard $(HOME)/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_sram_macros/verilog))
SRAM_LEF  = $(patsubst %/verilog,%/lef,$(SRAM_V))
SRAM_MACROS := sky130_sram_1kbyte_1rw1r_8x1024_8 sky130_sram_1kbyte_1rw1r_32x256_8 sky130_sram_2kbyte_1rw1r_32x512_8
SRAM_OUT := build/asic/sram
SRAM_MODELS := $(SRAM_MACROS:%=$(SRAM_OUT)/%.v)
$(SRAM_OUT)/%.v:
	@test -n "$(SRAM_V)" || (echo "no SKY130 SRAM macros: run make asic once, or set SRAM_V"; exit 1)
	@mkdir -p $(SRAM_OUT)
	sed -e '/^reg \[DATA_WIDTH-1:0\]  *mem \[0:RAM_DEPTH-1\];/d' \
	    -e 's/^\(  *\)\(parameter T_HOLD\)/\1reg [DATA_WIDTH-1:0] mem [0:RAM_DEPTH-1]; \2/' \
	    -e 's/parameter VERBOSE = 1 ;/parameter VERBOSE = 0 ;/' $(SRAM_V)/$*.v > $@
	@test `grep -c 'mem \[0:RAM_DEPTH-1\]' $@` = 1
	@test `grep -c 'parameter VERBOSE = 0 ;' $@` = 1

# ChipFoundry's SRAM macro for SKY130, CF_SRAM_1024x32, in place of the
# PDK's (asic/sram_sp_cf.sv): SRAM=cf with `sram-sim`, `sram-plan`,
# `chip-sim`, `chip-top-sim CHIP_MACROS=1`, `chip-prep`, `chip` and
# `chip-gatesim`; the chip in the shuttle's frame (`chip-caravel`) always has
# it, since the shuttle takes no OpenRAM macro. Its files are ChipFoundry's,
# for chips made there, and are not in this repository: `cf-sram` fetches
# them into build/ip with ChipFoundry's ipm (pip install cf-ipm, or
# chipfoundry-cli, which brings it; IPM=<path> if it is not on PATH).
CF_SRAM     ?= build/ip/CF_SRAM_1024x32
CF_SRAM_VER ?= v1.2.7
IPM         ?= ipm
CF_SRAM_V   := $(CF_SRAM)/hdl/CF_SRAM_1024x32.v $(CF_SRAM)/hdl/beh_models/CF_SRAM_1024x32.tt_180V_25C.v
cf-sram:
	$(IPM) install CF_SRAM_1024x32 --version $(CF_SRAM_VER) --ip-root $(CURDIR)/build/ip --ipm-root $(CURDIR)/build/ip/ipm
$(CF_SRAM_V):
	@echo "no $(CF_SRAM): run make cf-sram"; exit 1
# what a simulation on macros compiles: the wrapper, then the macros' models
# (-Dfunctional: ChipFoundry's model without its timing checks)
ifeq ($(SRAM),cf)
SRAM_SIM := -Dfunctional asic/sram_sp_cf.sv $(CF_SRAM_V)
SRAM_DEP := $(CF_SRAM_V)
else
SRAM_SIM  = asic/sram_sp_sky130.sv $(SRAM_MODELS)
SRAM_DEP  = $(SRAM_MODELS)
endif

sram-sim: $(MEM)/weights.hex $(SRAM_DEP)
	@mkdir -p $(SRAM_OUT)
	iverilog -g2012 -DLANES=$(LANES) $(if $(MREG),-DMREG) $(if $(WREG),-DWREG) -o $(SRAM_OUT)/tb$(LSUF).vvp $(SRAM_SIM) \
	    rtl/dot_unit.sv rtl/nn_accel.sv $(TB) 2> $(SRAM_OUT)/iverilog.log || (cat $(SRAM_OUT)/iverilog.log; exit 1)
	vvp -n $(SRAM_OUT)/tb$(LSUF).vvp +MEM=$(MEM) +N=$(N) | tee $(SRAM_OUT)/sim.log
	@grep -q "RESULT: PASS" $(SRAM_OUT)/sim.log

sram-plan:
	@$(PY) asic/sram_plan.py --lanes $(LANES) $(if $(filter cf,$(SRAM)),--cf,$(if $(SRAM_LEF),--lef $(SRAM_LEF))) $(if $(SRAM_NET),--net $(SRAM_NET))

# The logic and its SRAM macros in one layout. asic/nn_chip.sv is nn_accel
# with its memories sized to CHIP_NET (by default the MNIST CNN, whose
# floorplan is asic/chip_cnn.yaml) and loaded through ports; asic/chip_top.sv
# puts an SPI slave around it, and that is what is laid out. `chip-sim` runs
# tb_nn_accel on nn_chip in RTL, `chip-top-sim` runs tb_chip_top (an SPI
# host) on chip_top in RTL (on behavioural memories, which needs no PDK, or
# with CHIP_MACROS=1 on the macros' models), `chip-prep` maps chip_top to cells and macro
# instances, `chip` places, routes and checks it in LibreLane's Docker image
# (about 45 minutes; asic/report.py build/chip/runs/run for the summary), and
# `chip-gatesim` runs tb_chip_top on a netlist: the mapped one, or the routed
# one with CHIP_NL=build/chip/runs/run/final/nl/chip_top.nl.v
# (CHIP_N inputs, 1 by default: everything goes through SPI, SPI_HALF clock
# periods per half SPI period)
CHIP_NET ?= build/cnn
CHIP_OUT := build/chip
CHIP_NL  ?= $(CHIP_OUT)/chip_top_syn.v
CHIP_N   ?= 1
# the clock the layout is built and checked for, in ps: met at every corner
CHIP_PERIOD ?= 12500
SPI_HALF ?= 4
TB_TOP   := tb/tb_chip_top.sv
chip-sim: $(CHIP_NET)/weights.hex $(SRAM_DEP)
	@mkdir -p $(CHIP_OUT)
	iverilog -g2012 -DLANES=$(LANES) -DCHIP -I$(CHIP_NET) -o $(CHIP_OUT)/tb.vvp $(SRAM_SIM) \
	    rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv $(TB) 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	vvp -n $(CHIP_OUT)/tb.vvp +MEM=$(CHIP_NET) +N=$(N) | tee $(CHIP_OUT)/sim.log
	@grep -q "RESULT: PASS" $(CHIP_OUT)/sim.log

chip-top-sim: $(CHIP_NET)/weights.hex $(if $(CHIP_MACROS),$(SRAM_DEP))
	@mkdir -p $(CHIP_OUT)
	iverilog -g2012 -I$(CHIP_NET) -o $(CHIP_OUT)/tb_top.vvp $(if $(CHIP_MACROS),$(SRAM_SIM),rtl/sram_sp.sv) \
	    rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv asic/chip_top.sv $(TB_TOP) 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	vvp -n $(CHIP_OUT)/tb_top.vvp +MEM=$(CHIP_NET) +N=$(N) +SPI_HALF=$(SPI_HALF) | tee $(CHIP_OUT)/top_sim.log
	@grep -q "RESULT: PASS" $(CHIP_OUT)/top_sim.log

# The SPI host program (tools/spi_host.py) on chip_top: the simulation's SPI
# pins are driven by the program, which loads the network, runs N inputs and
# checks every logit. HOST_FLAGS: more of the program's options.
chip-host-sim: $(CHIP_NET)/weights.hex
	@mkdir -p $(CHIP_OUT)
	iverilog -g2012 -I$(CHIP_NET) -o $(CHIP_OUT)/tb_spi.vvp rtl/sram_sp.sv \
	    rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv asic/chip_top.sv tb/tb_spi_bridge.sv 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	$(PY) tools/spi_host.py --sim $(CHIP_OUT)/tb_spi.vvp --mem $(CHIP_NET) --n $(N) --spi-half $(SPI_HALF) $(HOST_FLAGS) run

# chip_top on the Tang Nano 20K behind a UART to SPI bridge
# (fpga/tangnano20k/chip_board.sv), with tools/spi_host.py as the host:
# `chip-board-sim` in simulation (the program's serial port is the
# simulation), `chip-board` builds the bitstream (OSS CAD Suite),
# `chip-board-load` puts it on the board; then
#   $(PY) tools/spi_host.py --port <serial device> --mem $(CHIP_NET) run
# 27 MHz: at 54 the build passes or fails with the placement (the reset is
# timed through the chip's synchronizer), and the serial port sets the rate
# anyway.
CHIP_FREQ ?= 27
CHIP_BOARD_RTL = rtl/sram_sp.sv rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv asic/chip_top.sv \
                 fpga/uart.sv fpga/uart_spi.sv fpga/tangnano20k/clkgen.sv fpga/tangnano20k/chip_board.sv
chip-board-sim: $(CHIP_NET)/weights.hex
	@mkdir -p $(CHIP_OUT)
	iverilog -g2012 -DCLK_MHZ=$(CHIP_FREQ) -I$(CHIP_NET) -o $(CHIP_OUT)/tb_board.vvp $(CHIP_BOARD_RTL) tb/tb_chip_board.sv 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	$(PY) tools/spi_host.py --board-sim $(CHIP_OUT)/tb_board.vvp ping
	$(PY) tools/spi_host.py --board-sim $(CHIP_OUT)/tb_board.vvp --mem $(CHIP_NET) --n $(N) $(HOST_FLAGS) run

chip-board: $(CHIP_NET)/weights.hex
	NET=$(CHIP_NET) FREQ=$(CHIP_FREQ) fpga/tangnano20k/build_chip.sh

chip-board-load:
	openFPGALoader -b tangnano20k build/fpga-chip/chip_board.fs

# The program's framing without a chip or a simulation.
test-spi-host:
	$(PY) tests/test_spi_host.py

chip-prep:
	NET=$(CHIP_NET) PY=$(PY) SRAM=$(SRAM) asic/chip_prep.sh $(CHIP_PERIOD)

chip:
	NET=$(CHIP_NET) PY=$(PY) PERIOD=$(CHIP_PERIOD) SRAM=$(SRAM) asic/chip.sh

# chip_top in its ring of pads (asic/chip_pads.sv, the PDK's sky130_fd_io
# cells): `chip-pads-sim` runs tb_chip_top through the pads' models (Icarus,
# with the PDK in ~/.ciel: not in CI; chip_top with its default 8 lanes, so
# a network compiled for 8), `chip-pads` lays it out
# (asic/chip_cnn_pads.yaml, build/chip/runs/pads; an hour and a half).
SKY130_IO_V ?= $(firstword $(wildcard $(HOME)/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_io/verilog))
PAD_MODELS   = $(SKY130_IO_V)/sky130_fd_io.v $(SKY130_IO_V)/sky130_ef_io.v $(SKY130_V)/primitives.v $(SKY130_V)/sky130_fd_sc_hd.v
chip-pads-sim: $(CHIP_NET)/weights.hex
	@test -n "$(SKY130_IO_V)" || (echo "no SKY130 pad models: run make chip once, or set SKY130_IO_V"; exit 1)
	@mkdir -p $(CHIP_OUT)
	iverilog -g2012 -DPADS -DPADS_POWER -DUSE_POWER_PINS -DFUNCTIONAL -DUNIT_DELAY='#1' -I$(CHIP_NET) -o $(CHIP_OUT)/tb_pads.vvp \
	    rtl/sram_sp.sv rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv asic/chip_top.sv asic/chip_pads.sv $(PAD_MODELS) \
	    $(TB_TOP) 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	vvp -n $(CHIP_OUT)/tb_pads.vvp +MEM=$(CHIP_NET) +N=$(N) +SPI_HALF=$(SPI_HALF) | grep -v -e '^ *$$' -e 'top_vrefcapv2' -e '^ *100$$' | tee $(CHIP_OUT)/pads_sim.log
	@grep -q "RESULT: PASS" $(CHIP_OUT)/pads_sim.log

chip-pads:
	NET=$(CHIP_NET) PY=$(PY) PERIOD=$(CHIP_PERIOD) PADS=1 asic/chip.sh

# chip_top in Caravel's user area, the SKY130 shuttle's frame
# (asic/user_project_wrapper.sv): `chip-caravel-sim` runs tb_chip_top
# through the wrapper (behavioural memories, no PDK needed), `chip-caravel`
# lays it out (asic/chip_cnn_caravel.yaml, build/chip/runs/caravel), and
# `chip-caravel-gatesim` runs the routed netlist.
chip-caravel-sim: $(CHIP_NET)/weights.hex
	@mkdir -p $(CHIP_OUT)
	iverilog -g2012 -DCARAVEL -I$(CHIP_NET) -o $(CHIP_OUT)/tb_caravel.vvp \
	    rtl/sram_sp.sv rtl/dot_unit.sv rtl/nn_accel.sv asic/nn_chip.sv asic/chip_top.sv asic/user_project_wrapper.sv \
	    $(TB_TOP) 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	vvp -n $(CHIP_OUT)/tb_caravel.vvp +MEM=$(CHIP_NET) +N=$(N) +SPI_HALF=$(SPI_HALF) | tee $(CHIP_OUT)/caravel_sim.log
	@grep -q "RESULT: PASS" $(CHIP_OUT)/caravel_sim.log

chip-caravel:
	NET=$(CHIP_NET) PY=$(PY) PERIOD=$(CHIP_PERIOD) CARAVEL=1 asic/chip.sh

# ChipFoundry's precheck on that layout, locally, in its Docker image
# (asic/precheck.sh: 20 minutes on an Apple machine, where x86 is emulated)
chip-precheck:
	asic/precheck.sh $(CHIP_OUT)/runs/caravel

CHIP_CARAVEL_NL ?= $(CHIP_OUT)/runs/caravel/final/nl/user_project_wrapper.nl.v
chip-caravel-gatesim: $(CHIP_NET)/weights.hex $(CF_SRAM_V)
	@test -n "$(SKY130_V)" || (echo "no SKY130 cell models: run make asic once, or set SKY130_V"; exit 1)
	iverilog -g2012 -DCARAVEL -DGATE -DFUNCTIONAL -Dfunctional -DUNIT_DELAY='#1' -I$(CHIP_NET) -o $(CHIP_OUT)/tb_caravel_gl.vvp \
	    $(CF_SRAM_V) $(SKY130_V)/primitives.v $(SKY130_V)/sky130_fd_sc_hd.v \
	    $(CHIP_CARAVEL_NL) $(TB_TOP) 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	vvp -n $(CHIP_OUT)/tb_caravel_gl.vvp +MEM=$(CHIP_NET) +N=$(CHIP_N) +SPI_HALF=$(SPI_HALF) | tee $(CHIP_OUT)/caravel_gatesim.log
	@grep -q "RESULT: PASS" $(CHIP_OUT)/caravel_gatesim.log

# A seal ring and fill for the layout `chip-pads` left (the PDK's
# generators and asic/finish_fill2.py), and the checks of the finished die
# (asic/finish.sh; about 50 minutes; exits non-zero if a check finds
# anything, the timing with the fill included) -> build/chip/finish/chip_die.gds
chip-finish:
	asic/finish.sh

# tb_chip_top on the routed netlist of chip_pads, through the pads' models:
# the netlist with supplies (final/pnl), since the pads' models need theirs
# connected, and so every cell and macro model has its supply pins too.
CHIP_PADS_NL ?= $(CHIP_OUT)/runs/pads/final/pnl/chip_pads.pnl.v
chip-pads-gatesim: $(CHIP_NET)/weights.hex $(SRAM_MODELS)
	@test -n "$(SKY130_IO_V)" || (echo "no SKY130 pad models: run make chip once, or set SKY130_IO_V"; exit 1)
	iverilog -g2012 -DPADS -DGATE -DUSE_POWER_PINS -DFUNCTIONAL -DUNIT_DELAY='#1' -I$(CHIP_NET) -o $(CHIP_OUT)/tb_pads_gl.vvp \
	    asic/pads_sim.v $(SRAM_MODELS) $(PAD_MODELS) \
	    $(CHIP_PADS_NL) $(TB_TOP) 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	vvp -n $(CHIP_OUT)/tb_pads_gl.vvp +MEM=$(CHIP_NET) +N=$(CHIP_N) +SPI_HALF=$(SPI_HALF) | grep -v -e '^ *$$' -e 'top_vrefcapv2' -e '^ *100$$' | tee $(CHIP_OUT)/pads_gatesim.log
	@grep -q "RESULT: PASS" $(CHIP_OUT)/pads_gatesim.log

chip-gatesim: $(CHIP_NET)/weights.hex $(SRAM_DEP)
	@test -n "$(SKY130_V)" || (echo "no SKY130 cell models: run make asic once, or set SKY130_V"; exit 1)
	iverilog -g2012 -DGATE -DFUNCTIONAL -DUNIT_DELAY='#1' -I$(CHIP_NET) -o $(CHIP_OUT)/tb_gl.vvp \
	    $(SRAM_SIM) $(SKY130_V)/primitives.v $(SKY130_V)/sky130_fd_sc_hd.v \
	    $(CHIP_NL) $(TB_TOP) 2> $(CHIP_OUT)/iverilog.log || (cat $(CHIP_OUT)/iverilog.log; exit 1)
	vvp -n $(CHIP_OUT)/tb_gl.vvp +MEM=$(CHIP_NET) +N=$(CHIP_N) +SPI_HALF=$(SPI_HALF) | tee $(CHIP_OUT)/gatesim.log
	@grep -q "RESULT: PASS" $(CHIP_OUT)/gatesim.log

asic-gatesim: $(MEM)/weights.hex
	@test -n "$(SKY130_V)" || (echo "no SKY130 cell models: run make asic once, or set SKY130_V"; exit 1)
	iverilog -g2012 -DLANES=$(LANES) -DFUNCTIONAL -DUNIT_DELAY='#1' -o $(ASIC_OUT)/tb_gl.vvp \
	    rtl/sram_sp.sv $(SKY130_V)/primitives.v $(SKY130_V)/sky130_fd_sc_hd.v \
	    $(ASIC_NL) asic/nn_accel_wrap.sv $(TB)
	vvp -n $(ASIC_OUT)/tb_gl.vvp +MEM=$(MEM) +N=$(N) | tee $(ASIC_OUT)/gatesim.log
	@grep -q "RESULT: PASS" $(ASIC_OUT)/gatesim.log

# Compiler tests: ONNX import, rewrites, error messages, and a byte-exact
# round trip through ONNX for cnn, mlp and stress (run `make model` for each
# of them first).
test-compiler:
	$(PY) tests/test_compiler.py

# A small random residual network -> build/restest. RTL regression for the
# shortcut path and the third buffer: `make restest && make sim MEM=build/restest N=200`
restest:
	$(PY) tests/make_residual_net.py --lanes $(LANES)

# A small random network with layers without ReLU -> build/signtest. RTL
# regression for signed activations, a signed shortcut and signed pooling.
signtest:
	$(PY) tests/make_residual_net.py --signed --lanes $(LANES)

attntest:
	$(PY) tests/make_residual_net.py --attn --lanes $(LANES)

# A small random network of softmax layers -> build/smtest. RTL regression
# for the softmax unit.
smtest:
	$(PY) tests/make_residual_net.py --smax --lanes $(LANES)

# A small random network of layernorm layers -> build/lntest. RTL regression
# for the layernorm unit.
lntest:
	$(PY) tests/make_residual_net.py --ln --lanes $(LANES)

# A two-block vision transformer on random weights -> build/vittest: 33
# layers, a position embedding (a constant tensor preloaded into a buffer).
vittest:
	$(PY) tests/make_residual_net.py --vit --lanes $(LANES)

# A random decoder attention block with a KV cache -> build/lmtest (one
# token per inference) and build/lmptest (6 tokens per inference). RTL
# regression for tok_pos, the causal softmax and the KV cache writes.
lmtest:
	$(PY) tests/make_residual_net.py --lm --lanes $(LANES)

# A random network of RMSNorm and activation-table layers -> build/normtest.
# RTL regression for the RMSNorm bit and the activation tables.
normtest:
	$(PY) tests/make_residual_net.py --norm --lanes $(LANES)

# 4-bit weights mixed with 8-bit -> build/w4test. RTL regression for the
# half-word weight pointer and the nibble unpacking.
w4test:
	$(PY) tests/make_residual_net.py --w4 --lanes $(LANES)

# Compile the PyTorch residual CIFAR-10 network in examples/ -> build/resnet
resnet:
	$(PY) tools/compile.py examples/cifar10_resnet.onnx --out build/resnet$(LSUF) --lanes $(LANES) --data cifar10

# Compile the PyTorch vision transformer in examples/ -> build/vit
vit:
	$(PY) tools/compile.py examples/cifar10_vit.onnx --out build/vit$(LSUF) --lanes $(LANES) --data cifar10

# Compile the PyTorch LeNet-5 in examples/ -> build/lenet5
lenet5:
	$(PY) tools/compile.py examples/lenet5.onnx --out build/lenet5$(LSUF) --lanes $(LANES) --data mnist

# Compile the PyTorch CIFAR-10 network in examples/ -> build/cifar10
# (downloads CIFAR-10, 163 MB, on first use)
cifar10:
	$(PY) tools/compile.py examples/cifar10.onnx --out build/cifar10$(LSUF) --lanes $(LANES) --data cifar10

# The same network from the small image subsets committed in examples/, so it
# can be compiled and simulated without the dataset. Quantization is
# calibrated on 128 images here, so accuracy differs from `make cifar10`.
resnet-ci:
	$(PY) tools/compile.py examples/cifar10_resnet.onnx --out build/resnet-ci$(LSUF) --lanes $(LANES) \
	    --calib examples/cifar10_calib.npz --test examples/cifar10_test.npz

cifar10-ci:
	$(PY) tools/compile.py examples/cifar10.onnx --out build/cifar10-ci$(LSUF) --lanes $(LANES) \
	    --calib examples/cifar10_calib.npz --test examples/cifar10_test.npz

vit-ci:
	$(PY) tools/compile.py examples/cifar10_vit.onnx --out build/vit-ci$(LSUF) --lanes $(LANES) \
	    --calib examples/cifar10_calib.npz --test examples/cifar10_test.npz

# The character-level language model in examples/ (Tiny Shakespeare, trained
# by examples/train_char_lm.py) -> build/charlm: one character per inference
# with a KV cache. Test vectors: 8 sequences of the validation text, then
# the golden model's greedy continuation of each prompt, which the RTL must
# reproduce logit by logit (640 tokens).
charlm:
	$(PY) tools/compile.py examples/char_lm.onnx --out build/charlm$(LSUF) --lanes $(LANES) \
	    --calib examples/char_lm_calib.npz --test examples/char_lm_test.npz \
	    --generate "ROMEO:" --generate "JULIET:"

# The same model trained with 4-bit weights (train_char_lm.py --w4): every
# hidden layer's weights two to a byte -> build/charlm4
charlm4:
	$(PY) tools/compile.py examples/char_lm_w4.onnx --out build/charlm4$(LSUF) --lanes $(LANES) \
	    --calib examples/char_lm_calib.npz --test examples/char_lm_test.npz --w4 \
	    --generate "ROMEO:" --generate "JULIET:"

# a diffusion transformer that draws MNIST digits (examples/mnist_dit.onnx, by
# examples/train_mnist_dit.py) -> build/dit: 8 inputs at random time steps,
# then the 20 DDIM steps of drawing each digit 0..9 (200 inferences)
dit:
	$(PY) tools/compile.py examples/mnist_dit.onnx --out build/dit$(LSUF) --lanes $(LANES) \
	    --calib examples/mnist_dit_calib.npz --test examples/mnist_dit_test.npz \
	    --n-test 8 --diffusion 10

# --- GPU executor (Linux: Vulkan, glslc, g++, libvulkan-dev) --------------
# Runs a compiled network's memory images on a GPU, layer descriptor by layer
# descriptor, and checks every logit against golden_logits.hex, e.g.
# `make gpu-run NET=build/charlm4` (GPU_N=<count> runs only the first inputs).
GPU_N ?=
gpu: build/gpu/suanpan_gpu build/gpu/layer.spv

build/gpu/layer.spv: gpu/layer.comp
	@mkdir -p build/gpu
	glslc --target-env=vulkan1.1 -O $< -o $@

build/gpu/suanpan_gpu: gpu/suanpan_gpu.cpp
	@mkdir -p build/gpu
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -o $@ $< -lvulkan

gpu-run: gpu
	build/gpu/suanpan_gpu $(NET) $(if $(GPU_N),--n $(GPU_N))

# --- Tang Nano 20K demo (needs the OSS CAD Suite on PATH) -----------------
FPGA_TOP := fpga/uart.sv fpga/sdram.sv fpga/spi_flash.sv fpga/tangnano20k/clkgen.sv fpga/tangnano20k/top.sv
# Compiled network the FPGA design is built around; its net_params.vh sizes
# the memories. E.g. `make fpga NET=build/cifar10`.
NET ?= build/cnn
# SDRAM=1: weights in the board's SDRAM, one layer on chip (see fpga/tangnano20k/top.sv)
SDRAM ?= 0
# System clock in MHz: 54 (the PLL, default) or 27 (the crystal directly)
FREQ ?= 54
FPGA_N ?= 3
# FLASH=1 (default): standalone mode, the wrapper plays weights and images
# from the configuration flash when it finds them there (see top.sv)
FLASH ?= 1
# FLASH_DATA=1: the simulations put a flash image in the flash model and
# check that it is played; otherwise the flash is erased and must be ignored
FLASH_DATA ?= 0
# HDMI=1: a frame buffer on the board's HDMI connector ('F', 'M'; fpga/hdmi.sv)
HDMI ?= 0
HDMISRC = $(if $(filter 1,$(HDMI)),fpga/hdmi.sv)
TBDEFS = -DCLK_MHZ=$(FREQ) $(if $(filter 1,$(SDRAM)),-DSDRAM) $(if $(filter 1,$(FLASH_DATA)),-DFLASH) $(if $(W_RING),-DW_RING=$(W_RING)) $(if $(filter 1,$(HDMI)),-DHDMI)

# RTL simulation of the board wrapper: the LEDs must show the golden class.
fpga-sim: $(NET)/net_params.vh
	iverilog -g2012 -I$(NET) $(TBDEFS) -o build/tb_fpga.vvp \
	    $(RTL) $(FPGA_TOP) $(HDMISRC) $(if $(HDMISRC),tb/hdmi_phy_model.sv tb/hdmi_monitor.sv) \
	    tb/sdram_model.sv tb/spi_flash_model.sv tb/tb_fpga_top.sv
	vvp -n build/tb_fpga.vvp +N=$(FPGA_N) | tee build/fpga-sim.log
	@grep -q "RESULT: PASS" build/fpga-sim.log

# --- Tang Mega 138K Pro (weights in DDR3) -----------------------------------
# The design without its PLL and DDR3 IP (fpga/tangmega138k/core.sv), with
# the model of the IP's user side in their place. NET= as above, at any
# lanes; W_RING= as for `make sim DDR3=1` (1 the largest layer, 0 the
# smallest ring, unset the wrapper's default), MEGA_MREG=0 without registered
# memory outputs, DDR3_SEED= / DDR3_STALL= / DDR3_LAT= for the model,
# DDR3_ORG= for where the weights go.
# (the memories are the vendor flow's variant, with a write cycle's output X)
MEGA_RTL := fpga/tangmega138k/sram_sp_gw5a.sv rtl/dot_unit.sv rtl/nn_accel.sv
MEGA_SRC := fpga/uart.sv fpga/ddr3_fetch.sv fpga/tangmega138k/core.sv
MEGA_MREG ?= 1
MEGA_RING = $(if $(filter 1,$(W_RING)),$(shell $(PY) -c "print(max(int(l[-5:], 16) for l in open('$(NET)/wseg.hex').read().split()))"),$(if $(filter 0,$(W_RING)),$(shell $(PY) tools/min_ring.py $(NET)),$(W_RING)))
MEGA_DEFS = $(if $(W_RING),-DW_RING=$(MEGA_RING)) $(if $(DDR3_ORG),-DW_ORG=$(DDR3_ORG)) $(if $(filter 0,$(MEGA_MREG)),-DNO_MREG)
mega-sim: $(NET)/net_params.vh
	iverilog -g2012 -I$(NET) -DSRAM_X $(MEGA_DEFS) -o build/tb_mega.vvp \
	    $(MEGA_RTL) $(MEGA_SRC) tb/ddr3_model.sv tb/tb_mega_core.sv
	vvp -n build/tb_mega.vvp +N=$(FPGA_N) $(DDR3ARGS) | tee build/mega-sim.log
	@grep -q "RESULT: PASS" build/mega-sim.log

# The same with the board's top level (top.sv) round the core, and models of
# the PLL and of the IP (tb/mega_ip_model.sv).
mega-top-sim: $(NET)/net_params.vh
	@mkdir -p build/mega-sim
	@printf 'localparam int MEGA_CPB = 8;\nlocalparam int MEGA_RX_TIMEOUT = 4000;\nlocalparam int MEGA_W_RING = %s;\nlocalparam int MEGA_W_ORG = %s;\nlocalparam bit MEGA_MREG = 1%sb%s;\n' \
	    "$(if $(W_RING),$(MEGA_RING),0)" "$(if $(DDR3_ORG),$(DDR3_ORG),0)" "'" "$(MEGA_MREG)" > build/mega-sim/mega_cfg.vh
	iverilog -g2012 -I$(NET) -Ibuild/mega-sim -DSRAM_X -DMEGA_TOP -o build/tb_mega_top.vvp \
	    $(MEGA_RTL) $(MEGA_SRC) fpga/tangmega138k/top.sv tb/ddr3_model.sv tb/mega_ip_model.sv tb/tb_mega_core.sv
	vvp -n build/tb_mega_top.vvp +N=$(FPGA_N) $(DDR3ARGS) | tee build/mega-top-sim.log
	@grep -q "RESULT: PASS" build/mega-top-sim.log

# The bitstream, with Gowin's own tools (Gowin EDA, Linux): on this machine,
# or on MEGA_HOST=user@host (MEGA_PORT=) over ssh; see build.sh. About half an
# hour. -> build/mega/top.fs
mega: $(NET)/net_params.vh
	NET=$(NET) MREG=$(MEGA_MREG) $(if $(W_RING),W_RING=$(MEGA_RING)) $(if $(DDR3_ORG),W_ORG=$(DDR3_ORG)) fpga/tangmega138k/build.sh

# SDRAM controller with the SDRAM model, and the board bring-up test, at
# both clocks the board runs at
sdram-sim:
	mkdir -p build
	for f in 27 54; do \
	    iverilog -g2012 -DCLK_MHZ=$$f -o build/tb_sdram.vvp fpga/uart.sv fpga/sdram.sv \
	        fpga/tangnano20k/clkgen.sv fpga/tangnano20k/sdram_test.sv \
	        tb/sdram_model.sv tb/tb_sdram_test.sv && \
	    vvp -n build/tb_sdram.vvp | tee build/sdram-sim.log && \
	    grep -q "RESULT: PASS" build/sdram-sim.log || exit 1; \
	done

# SPI flash reader with the flash model, through the board bring-up test
flash-sim:
	mkdir -p build
	iverilog -g2012 -o build/tb_flash.vvp fpga/uart.sv fpga/spi_flash.sv \
	    fpga/tangnano20k/clkgen.sv fpga/tangnano20k/flash_test.sv \
	    tb/spi_flash_model.sv tb/tb_flash_test.sv
	vvp -n build/tb_flash.vvp | tee build/flash-sim.log
	@grep -q "RESULT: PASS" build/flash-sim.log

# bring-up bitstream: reads the flash over the UART ('J', 'R'), for the board
flash-test:
	FREQ=$(FREQ) fpga/tangnano20k/build_flash_test.sh

sdram-test:
	FREQ=$(FREQ) fpga/tangnano20k/build_sdram_test.sh

# HDMI bring-up (640x480, a test pattern or a frame buffer written over the
# UART): the design without its clock and output primitives, its TMDS words
# decoded and compared pixel by pixel. Verilator: eleven frames of pixels take
# Icarus many minutes.
HDMI_SRC := fpga/uart.sv fpga/hdmi.sv fpga/tangnano20k/hdmi_core.sv
hdmi-sim:
	mkdir -p build
	verilator --binary --timing -Wno-fatal --top-module tb_hdmi --Mdir $(VOBJ)-hdmi \
	    -o tb_hdmi $(HDMI_SRC) tb/hdmi_monitor.sv tb/tb_hdmi.sv > build/hdmi-verilate.log 2>&1 \
	    || { tail -20 build/hdmi-verilate.log; exit 1; }
	$(VOBJ)-hdmi/tb_hdmi | tee build/hdmi-sim.log
	@grep -q "RESULT: PASS" build/hdmi-sim.log

# its bitstream -> build/hdmi_test/top.fs; tools/hdmi_host.py talks to it
hdmi-test:
	fpga/tangnano20k/build_hdmi_test.sh

hdmi-load:
	openFPGALoader -b tangnano20k build/hdmi_test/top.fs

# Synthesis, place and route, bitstream -> build/fpga/top.fs
fpga: $(NET)/net_params.vh
	NET=$(NET) SDRAM=$(SDRAM) FREQ=$(FREQ) FLASH=$(FLASH) HDMI=$(HDMI) fpga/tangnano20k/build.sh

# Simulate the exact netlist that was placed and routed.
fpga-gatesim: fpga
	NET=$(NET) IVFLAGS="$(TBDEFS)" \
	    fpga/gatesim.sh build/fpga/top_synth.v tb/tb_fpga_top.sv tb_fpga_top

# Load the bitstream into the FPGA's SRAM (lost at power-off) ...
fpga-load:
	openFPGALoader -b tangnano20k build/fpga/top.fs

# ... or write it to the board's flash so it survives a power cycle.
fpga-flash:
	openFPGALoader -b tangnano20k -f build/fpga/top.fs

# Standalone mode: the weights and the first FLASH_IMAGES test images of NET,
# written to the flash at 4 MB (the bitstream is at 0). The board plays them
# at power-up and on presses of S1; see fpga/tangnano20k/top.sv.
FLASH_IMAGES ?= 10
fpga-flash-data: $(NET)/net_params.vh
	$(PY) tools/host.py --mem $(NET) --n $(FLASH_IMAGES) flashimg
	openFPGALoader -b tangnano20k -f -o 0x400000 --file-type bin $(NET)/flash.bin

build/cnn/net_params.vh: build/cnn/weights.hex

clean:
	rm -rf build
