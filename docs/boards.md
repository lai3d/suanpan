# Survey: FPGA boards with DDR for running language models

[中文版](boards.zh-CN.md)

Surveyed 2026-12-04. Open-source FPGA support changes quickly, so check the
sources again before buying.

## Why another board

Decoding a language model token by token reads every weight once per token, so
tokens per second are at most memory bandwidth divided by model bytes. The
Tang Nano 20K's SDRAM gives about 0.2 GB/s and 8 MB; the character LM already
spends half its cycles at 16 lanes waiting for weights. A model of 100M–1B
parameters needs gigabytes per second and hundreds of megabytes, which means
DDR3/DDR4 next to a larger FPGA, and a host link faster than the 3 Mbaud UART.

Two facts shape the choice:

- Bandwidth comes from the FPGA's memory interface, not from the board: a
  board only connects the chip's DDR pins to memory chips or a slot.
- On macOS only the open-source flow runs (Yosys + nextpnr). Vendor tools
  (Gowin EDA, Vivado) need a Linux or Windows x86 machine, which the owner has.

## Candidates

"Open DDR" is whether a DDR controller runs on that part with open tools only.
Prices marked † are estimates that were not verified; the rest of each row is
from the sources below.

| Board | FPGA | DRAM | Peak GB/s, on paper → shown in the open flow | Open toolchain and open DDR | Host link | Price |
|---|---|---|---|---|---|---|
| Sipeed Tang Mega 138K Pro | Gowin GW5AST-138 (138K LUT4, 298 multipliers, 6.1 Mb BRAM) | DDR3, 32-bit, 1 GB, soldered; 800 MT/s by Gowin's data sheet (Sipeed's page says 1333) | 3.2 → none | Apicula: initial support, no HCLK, so no open DDR PHY. LiteX's DDR3 target for it uses the Gowin toolchain | PCIe 3.0 x4, GbE, 2× SFP+ | about US$175–240, easy to buy in China |
| Sipeed Tang Mega 60K / Tang Console | GW5AT-60 (60K LUT4, 118 multipliers) | DDR3, 1 chip, 1100 MT/s, 512 MB | 2.2 → none | Apicula: very simple designs only; no open DDR | USB 3.0 (CH569 bridge), PCIe x1, GbE | about US$100–150† |
| Sitlinv STLV7325 | Xilinx XC7K325T | DDR3 SO-DIMM slot, 64-bit, 1 GB stick | 12.8 → 1.6 | openXC7 ships a LiteX DDR demo for this board, cut to 16 bits; a full 64-bit build on a KC705 (same FPGA) failed memtest. Experimental | 2× GbE (RGMII), PCIe x4 (needs GTX, not in the open flow) | about US$250–400† |
| Sitlinv XC7K420T | Xilinx XC7K420T | DDR3, two 64-bit banks, soldered | 25.6 → 3.2 | The only open DDR build in openXC7's CI (32 bits at 800 MT/s), built but not tested on hardware. Experimental | UART only in the open flow (PCIe, SFP, SATA need GTX) | under US$170 in 2019† ; possibly refurbished chips |
| QMTech XC7K325T core board | XC7K325T | DDR3, 16-bit, 256 MB | 1.6 | openXC7 LiteX DDR demo. Experimental | 100M Ethernet (daughterboard) | about US$150–250† |
| Digilent Arty A7-100T / Nexys Video | XC7A100T / XC7A200T | DDR3(L), 16-bit, 256 / 512 MB | 1.6 | litex-boards still says to disable DDR3 with yosys+nextpnr on the Arty. Experimental | 100M Ethernet / GbE, USB 2 | about US$300 / 500–600† |
| ButterStick | Lattice ECP5-85 | DDR3L, 16-bit, up to 1 GB | about 1.6 → about 0.6 (LiteX default clock) | Mature: nextpnr-ecp5 with LiteDRAM's ECP5 PHY is the most proven open DDR flow | USB 2.0 HS, GbE | about US$200†, hard to get in China |
| OrangeCrab | ECP5-25/85 | DDR3L, 16-bit, 128–512 MB | about 0.6 | Mature | USB full speed only | about US$130† |
| Lattice CertusPro-NX eval | LFCPNX | DDR4 / LPDDR4 | — | prjoxide: early investigation only. Not supported | — | — |
| AMD Alveo U50 | Virtex UltraScale+ with HBM2 | 8 GB HBM2 | about 316 | Vivado only | PCIe Gen3 x16 | second-hand about ¥3–6k† |

Tokens per second at these bandwidths (upper bounds): a 1B-parameter INT4 model
is about 0.5 GB per token, so 1.6 GB/s gives about 3 tokens/s, 3.2 GB/s about
6, 316 GB/s several hundred if compute keeps up. A 100M-parameter INT8 model at
1.6 GB/s gives about 16, at 3.2 GB/s about 32.

### Measured on a GPU: generation follows bandwidth down to 4 bits

On 2026-12-05 llama.cpp (commit 7a7142b, Vulkan backend) ran Qwen2.5-3B-Instruct
(3.4B parameters, Qwen's own GGUF files) on the owner's 2017 MacBook Pro under
Ubuntu, all layers on its AMD Radeon Pro 560 (4 GB GDDR5, about 80 GB/s on
paper, no integer dot-product instructions). Speed is `llama-bench`'s 128-token
generation; perplexity is `llama-perplexity` on wikitext-2's test set, 512-token
context, the first 64 chunks (lower is better). GB/s read is the file size
times tokens per second, the weights read once per token.

| Weights | File | Tokens/s | GB/s read | Perplexity | Against 8-bit |
|---|---|---|---|---|---|
| 8-bit (Q8_0) | 3.36 GiB | 18.6 | about 67 | 8.68 ± 0.18 | — |
| 4-bit (Q4_K_M) | 1.95 GiB | 28.7 | about 60 | 8.91 ± 0.18 | +2.7% |
| 3-bit (Q3_K_M) | 1.60 GiB | 24.7 | about 42 | 9.44 ± 0.20 | +8.8% |
| 2-bit (Q2_K) | 1.28 GiB | 28.5 | about 39 | 13.05 ± 0.29 | +50% |

- From 8 to 4 bits generation is bound by memory bandwidth: both read near the
  card's bandwidth, and halving the bytes gave 54% more tokens a second for
  2.7% higher perplexity. The same holds for this accelerator: `charlm4` is
  3 points less accurate than 8-bit and waits for weights 1.7% of the time
  instead of 54%.
- Below 4 bits the GPU no longer fills its bandwidth: unpacking 2- and 3-bit
  weights costs more than reading them, so they are no faster, and much less
  accurate. 4 bits is the best point here.
- The accelerator does not pay that cost at 4 bits: a nibble is sign-extended
  into the same 8-bit multipliers. Below 4 bits it would need unpacking logic
  that keeps up with the bandwidth.
- The 8-bit file nearly fills the 4 GB card (llama.cpp warned that it could
  not fit its parameters), so its speed may be slightly low. Perplexity does
  not depend on that.
- The same card on the CPU alone (4 threads, 4-bit): 6.8 tokens/s.

### Measured on a GPU: speculative decoding is slower on this card

The same machine and target (Qwen2.5-3B-Instruct, 4-bit), with Qwen2.5-0.5B-Instruct
(4-bit, Qwen's GGUF, 0.49 GB) drafting tokens for it to verify: greedy decoding,
256 tokens, `llama-speculative`, one prompt asking for Python code and one for a
short story. Accepted is the share of drafted tokens the target kept.

| Setting | Code: tokens/s | Code: accepted | Story: tokens/s | Story: accepted |
|---|---|---|---|---|
| No speculation | 28.1 | — | 28.0 | — |
| Draft on the GPU, up to 2 tokens | 25.2 | 81% | 19.9 | 55% |
| Up to 4 | 20.4 | 69% | 13.5 | 40% |
| Up to 8 | 11.2 | 50% | 6.1 | 23% |
| Up to 16 | 11.1 | 33% | 4.9 | 12% |
| Draft on the CPU, up to 4 | 15.1 | 69% | 6.6 | 40% |

- Every setting is slower, although the draft guesses well. Speculation
  assumes that checking several tokens at once costs about as much as one,
  because the weights are read once either way. Here it does not: the target
  takes 35 ms for 1 token, 57 ms for 3, 103 ms for 5 and 299 ms for 9. With no
  matrix units or integer dot products, more than one token at a time makes the
  card compute-bound, the same reason 2-bit weights were no faster above.
- The draft is not cheap enough either: 15 ms a token (67 tokens/s), 42% of
  the target's time.
- Speculation without a draft model helps where the output repeats its input:
  `llama-cli --spec-type ngram-simple`, which guesses from n-grams already in
  the context, went from 27.6 to 34.0 tokens/s (+23%) when asked to return a
  given function with a docstring added, and gained nothing writing code from
  scratch (27.8 and 27.7).
- For this accelerator: speculation pays only when verification is
  bandwidth-bound with compute to spare. `charlm4` at 16 lanes waits for
  weights 1.7% of the time, so it would not gain either. A large model streaming
  its weights from DDR3 would be bandwidth-bound, and could gain if the
  hardware applied each weight word to several tokens, which it does not do
  now.

## Decision

- **Without vendor tools**, the best is 1.6–3.2 GB/s today, on experimental
  open DDR support (openXC7 + LiteDRAM on a Kintex-7 board). That is 8–16 times
  the Tang Nano 20K, far below the Mac's own memory.
- **With vendor tools on the owner's Linux machine: Tang Mega 138K Pro.** DDR3
  at 3.2 GB/s (800 MT/s, the rate Gowin's data sheet gives for this FPGA and
  the most its DDR3 IP accepts; Sipeed's page says 1333 MT/s, which would be
  5.3 GB/s; see below) and PCIe 3.0 x4, the same vendor as the current board, cheap and
  easy to buy in China. LiteX already supports its DDR3 and PCIe with the Gowin
  toolchain. Buy the Pro: the cheaper Dock was not checked for DDR3.
- **Later, for bandwidth near a GPU's: Alveo U50** (HBM2, Vivado on Linux).

Licence: Sipeed's wiki page for the board (version of 2026-11-09) says the
education (free) edition of Gowin EDA does not support it; it needs the
commercial edition, V1.9.9 or newer, with a licence. The same page lists
Sipeed's floating licence servers.

Checked on 2026-12-05 on the Linux machine (Ubuntu 24.04), before buying:

- The commercial edition V1.9.12.04 for Linux downloads without a login
  (966 MB; the address and checksum are in the Arch package listed under
  Sources).
- `IDE/bin/gwlicense.ini` names the server:
  `[license]` and `lic="gowinlic.sipeed.com:10559"`. That name and
  106.55.34.119 accept connections on port 10559; 45.33.107.56, the first
  server on Sipeed's page, did not answer.
- A counter driving one output, for `GW5AST-LV138FPG676AC1/I0` with device
  version C, went through synthesis, place and route and bitstream
  generation in 95 seconds (`gw_sh` with a Tcl script). With the licence
  pointed at an address where nothing listens, the same run stops at
  "License verification failed", so the build does depend on the server.
- Without a display `gw_sh` needs `QT_QPA_PLATFORM=offscreen`, and on
  Ubuntu 24.04 `LD_PRELOAD=/lib/x86_64-linux-gnu/libfreetype.so.6`, because
  the libfreetype shipped with the tool is too old for the system's
  fontconfig.

Gowin's DDR3 IP, checked the same day with the same licence (no further
licence feature was asked for):

- The IP (`ddr3`, "DDR3 Memory Interface") is generated from a Tcl script:
  `create_ipc`, `set_property -dict {CONFIG.Dq_Width {32} ...}`,
  `generate_target`. For 32 data bits from two 16-bit chips, a 400 MHz
  memory clock and a 1:4 clock ratio it takes about 2,950 LUTs, 5,750
  registers and 16 block RAMs.
- **Its memory clock is limited to 100–400 MHz on this device** (533 and
  666 are refused: "Valid value is (100,400)"), which is 800 MT/s: **3.2 GB/s,
  not the 5.3 GB/s of the chips' 1333 MT/s.** The limit is the same for
  every GW5AST-138 and GW5AT-138 part tried (device versions B and C, speed
  grades C1/I0 and C2/I1), and the clock ratio can only be 1:4. It is the
  device's specification, not only the IP's: the GW5AST data sheet
  (DS1239-1.0.3E) lists DDR3 at 800 Mbps; its "SSTL15 1333 Mbps" is the
  rate of the I/O standard. The GW5AT-60 is faster per pin (1100 Mbps in
  DS981-1.1.3E, and the IP accepts up to 550 MHz for it), but the Tang Mega
  60K's single 16-bit chip still gives 2.2 GB/s. Every DDR3 example in Sipeed's
  repository for the board runs at 400 MHz. The user side is a 100 MHz clock
  with 256 data bits a cycle (`rd_data[255:0]`, a 29-bit address,
  `cmd_ready` / `cmd_en`).
- Sipeed's DDR3 test for the board (`pro_ddr_test`, with the board's pin
  constraints), changed to device version C and with the IP generated
  again, went through synthesis, place and route and bitstream generation in
  6 minutes: 3,619 LUTs and ALUs (3%), 5,892 registers, no setup or hold
  violation, 124.6 MHz on the 100 MHz user clock.
- Without the pin constraints, place and route fails (PR1085: the DQ pins
  cannot be placed with their DQS).
- `read_ipc` crashes without a display, also on an `.ipc` file the tool
  wrote itself; setting the options with `set_property` works.
  `create_project` changes the working directory to the project's.

Not checked: anything on a board (calibration, reading back what was
written); the PCIe IP (`PCIe_SGDMA` is in the installation); regenerating the
PLL, which the build above took from Sipeed's files for device version B.
There is no faster vendor path: the `DDR3_PHY` IP in the installation is
marked deprecated and is offered only for the GW2A family ("No IP matching
ddr3phy is accessible" for this part). A PHY of our own from the I/O
primitives (the 1:8 input gearbox is specified to 1500 Mbps) would run
DDR3 outside the data sheet's 800 Mbps; LiteDRAM has one for this family,
and LiteX's target for the board defaults to a 50 MHz system clock at 1:2,
which is 200 MT/s. Sipeed's two pages disagree on the device version: the IDE page
says boards from July 2025 carry the GW5AST-138C, the board's page still
says to select B; read it off the chip. Every build needs the licence
server, which is a service Sipeed runs.

What the accelerator needs regardless of the board: compute that grows with the
bandwidth (25 GB/s of INT4 weights is about 256 MACs a cycle at 200 MHz; it has
8 or 16), a DDR controller, the KV cache in DRAM, a streamed layer table with
wider address fields, INT4 weights, and a USB or PCIe host link.

## For comparison: what a graphics card is made of

The owner's Linux laptop (MacBookPro14,3, 2017), which runs the GPU executor
and Gowin's tools, has the same three parts as suanpan on a board: a compute
chip, memory of its own next to it, and a bus to the host. The model names,
the 4 GB and the PCIe link were read from the machine; the bandwidths and
the compute figure are from the parts' public specifications, not measured.

```
┌───────────────────────── MacBookPro14,3 logic board ─────────────────────────┐
│                                                                              │
│  ┌──────────────────────────────┐          ┌─────────────────────────────┐   │
│  │ CPU: Intel Core i7-7820HQ    │          │ GPU: AMD Radeon Pro 560     │   │
│  │ (Kaby Lake-H, 4 cores)       │  PCIe    │ (Baffin / Polaris 21, 14 nm)│   │
│  │                              │  3.0 x8  │                             │   │
│  │  ┌────────────────────────┐  │◄────────►│  1,024 stream processors    │   │
│  │  │ Integrated GPU:        │  │ 8 GT/s   │  about 1.9 TFLOPS           │   │
│  │  │ Intel HD Graphics 630  │  │          │                             │   │
│  │  │ no memory of its own   │  │          └──────────┬──────────────────┘   │
│  │  └────────────────────────┘  │                     │ GDDR5, 128 bits      │
│  └───────────┬──────────────────┘                     │ about 100 GB/s       │
│              │ two channels                           ▼                      │
│              ▼                              ┌─────────────────────────────┐   │
│  ┌──────────────────────────────┐           │ 4 GB GDDR5                  │   │
│  │ 16 GB LPDDR3, about 30 GB/s  │           │ (chips soldered by the GPU) │   │
│  └──────────────────────────────┘           └─────────────────────────────┘   │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

| | The laptop's graphics card | suanpan on the Tang Mega 138K Pro |
|---|---|---|
| Compute chip | Radeon Pro 560 | the accelerator in the GW5AST-138 FPGA |
| Its own memory | 4 GB GDDR5, about 100 GB/s | 1 GB DDR3, 3.2 GB/s |
| Bus to the host | PCIe 3.0 x8 | UART at 2 Mbaud (the board has PCIe, unused so far) |
| Host | the laptop's CPU and 16 GB | a computer running `tools/host.py` |

Decoding a language model reads every weight once per token, so the memory
row sets the speed: about 100 GB/s against 3.2 GB/s.

## Risks

- Open DDR on Xilinx 7-series is experimental: openXC7's CI only proves that a
  bitstream builds, and its Kintex DDR demos build with `--timing-allow-fail`.
- nextpnr-xilinx does not support GTX transceivers or the PCIe block, so on
  Kintex boards PCIe, SFP+ and SATA need Vivado; plan on Ethernet instead.
- Open support for Gowin GW5A is early; without HCLK there is no open DDR3 PHY.
- AliExpress Kintex boards have sparse documentation, community pinouts and
  possibly refurbished chips.

## Sources

- Apicula (Gowin open support): https://github.com/YosysHQ/apicula
- LiteX boards: https://github.com/litex-hub/litex-boards
  - Tang Mega 138K Pro target: litex_boards/targets/sipeed_tang_mega_138k_pro.py
  - Sitlinv XC7K420T target and platform: litex_boards/targets/sitlinv_xc7k420t.py, litex_boards/platforms/sitlinv_xc7k420t.py
  - STLV7325 platform: litex_boards/platforms/sitlinv_stlv7325_v2.py
  - Arty target (DDR3 with yosys+nextpnr): litex_boards/targets/digilent_arty.py
  - ButterStick target and platform: litex_boards/targets/gsd_butterstick.py, litex_boards/platforms/gsd_butterstick.py
  - CertusPro-NX target: litex_boards/targets/lattice_certuspro_nx_evn.py
- openXC7: https://github.com/openXC7, toolchain installer https://github.com/openXC7/toolchain-installer, demo projects (CI matrix, `--timing-allow-fail`) https://github.com/openXC7/demo-projects, nextpnr-xilinx https://github.com/openXC7/nextpnr-xilinx
- KC705 64-bit vs 16-bit memtest: https://gist.github.com/hansemro/5f48f4098e59f9db2e34ae25cb0b6ecd
- prjoxide: https://github.com/gatecat/prjoxide
- Gowin EDA for Linux, download address and checksum: https://aur.archlinux.org/packages/gowin-eda
- Gowin data sheets: GW5AST, DS1239-1.0.3E, https://cdn.gowinsemi.com.cn/DS1239E.pdf; GW5AT, DS981-1.1.3E, https://cdn.gowinsemi.com.cn/DS981E.pdf
- LiteDRAM's PHY for the family: https://github.com/enjoy-digital/litedram/blob/master/litedram/phy/gw5ddrphy.py
- Sipeed's examples for the board (DDR3 test, pin constraints): https://github.com/sipeed/TangMega-138KPro-example
- Sipeed wikis: https://wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html, https://wiki.sipeed.com/hardware/en/tang/tang-mega-60k/mega-60k.html, https://wiki.sipeed.com/hardware/en/tang/tang-console/mega-console.html
- Tang Mega 138K prices: https://cnx-software.com/2023/10/01/sipeed-tang-mega-138k-pro-dock-features-gowin-gw5ast-fpga-risc-v-soc, https://www.cnx-software.com/2024/06/28/sipeed-tang-mega-138k-dock-is-a-lower-cost-gowin-gw5ast-fpga-risc-v-development-board/
- ButterStick: https://github.com/gregdavill/ButterStick
- XC7K420T board discussion: https://www.eevblog.com/forum/fpga/a-xilinx-kintex-7-board-on-aliexpress/

The Digilent pages refused automated access; their specifications come from the
LiteX pin files (16-bit DQ) and from the datasheets.
