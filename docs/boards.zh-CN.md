# 调研：带 DDR、能跑语言模型的 FPGA 开发板

[English](boards.md)

调研日期 2026-12-04。开源 FPGA 工具链的支持情况变化很快，购买前请重新核对下面的来源。

## 为什么要换板子

语言模型逐个 token 生成时，每个 token 都要把所有权重读一遍，所以每秒 token 数最多是内存带宽除以模型字节数。Tang Nano 20K 的 SDRAM 约 0.2 GB/s、8 MB；字符级语言模型在 16 条通道下已经有一半的周期在等权重。1 亿到 10 亿参数的模型需要每秒几 GB 的带宽和几百 MB 的容量，也就是要在更大的 FPGA 旁边配 DDR3/DDR4，并且要有比 3 Mbaud 串口更快的主机接口。

有两点决定了怎么选：

- 带宽由 FPGA 的内存接口决定，而不是板子：板子只负责把芯片的 DDR 引脚连到内存颗粒或插槽。
- macOS 上只能用开源流程（Yosys + nextpnr）。厂商工具（高云 Gowin EDA、Vivado）需要一台 x86 的 Linux 或 Windows 电脑，项目负责人有这样的电脑。

## 候选板子

"开源 DDR"指的是只用开源工具时，该芯片上能否跑起 DDR 控制器。标 † 的价格是估计值，未经核实；其余内容均出自下面列出的来源。

| 板子 | FPGA | 内存 | 峰值 GB/s：规格 → 开源流程中已实现 | 开源工具链和开源 DDR | 主机接口 | 价格 |
|---|---|---|---|---|---|---|
| Sipeed Tang Mega 138K Pro | 高云 GW5AST-138（138K LUT4，298 个乘法器，6.1 Mb 块 RAM） | DDR3，32 位，1 GB，焊在板上；按高云数据手册为 800 MT/s（Sipeed 的页面写 1333） | 3.2 → 无 | Apicula：初步支持，没有 HCLK，因此没有开源 DDR PHY。LiteX 为它做的 DDR3 设计用的是高云工具链 | PCIe 3.0 x4、千兆网、2× SFP+ | 约 175–240 美元，国内好买 |
| Sipeed Tang Mega 60K / Tang Console | GW5AT-60（60K LUT4，118 个乘法器） | DDR3，1 颗，1100 MT/s，512 MB | 2.2 → 无 | Apicula：只能跑很简单的设计；无开源 DDR | USB 3.0（CH569 桥接）、PCIe x1、千兆网 | 约 100–150 美元† |
| Sitlinv STLV7325 | Xilinx XC7K325T | DDR3 SO-DIMM 插槽，64 位，配 1 GB 内存条 | 12.8 → 1.6 | openXC7 为这块板子提供了 LiteX DDR 演示，但只用了 16 位；有人在同款芯片的 KC705 上跑全 64 位，内存测试失败。实验性质 | 2× 千兆网（RGMII）、PCIe x4（需要 GTX，开源流程不支持） | 约 250–400 美元† |
| Sitlinv XC7K420T | Xilinx XC7K420T | DDR3，两组 64 位，焊在板上 | 25.6 → 3.2 | openXC7 CI 中唯一的开源 DDR 构建（32 位，800 MT/s），只验证能构建，没有上板测试。实验性质 | 开源流程下只有串口（PCIe、SFP、SATA 需要 GTX） | 2019 年低于 170 美元†；芯片可能是翻新的 |
| QMTech XC7K325T 核心板 | XC7K325T | DDR3，16 位，256 MB | 1.6 | openXC7 有 LiteX DDR 演示。实验性质 | 百兆网（在底板上） | 约 150–250 美元† |
| Digilent Arty A7-100T / Nexys Video | XC7A100T / XC7A200T | DDR3(L)，16 位，256 / 512 MB | 1.6 | litex-boards 仍注明 Arty 用 yosys+nextpnr 时要关闭 DDR3。实验性质 | 百兆网 / 千兆网，USB 2 | 约 300 / 500–600 美元† |
| ButterStick | Lattice ECP5-85 | DDR3L，16 位，最多 1 GB | 约 1.6 → 约 0.6（LiteX 默认时钟） | 成熟：nextpnr-ecp5 加 LiteDRAM 的 ECP5 PHY，是验证最充分的开源 DDR 流程 | USB 2.0 高速、千兆网 | 约 200 美元†，国内难买 |
| OrangeCrab | ECP5-25/85 | DDR3L，16 位，128–512 MB | 约 0.6 | 成熟 | 只有 USB 全速 | 约 130 美元† |
| Lattice CertusPro-NX 评估板 | LFCPNX | DDR4 / LPDDR4 | — | prjoxide：只有早期研究。不支持 | — | — |
| AMD Alveo U50 | 带 HBM2 的 Virtex UltraScale+ | 8 GB HBM2 | 约 316 | 只能用 Vivado | PCIe Gen3 x16 | 二手约 3–6 千元† |

按这些带宽估算每秒 token 数（上限）：10 亿参数的 INT4 模型每个 token 约读 0.5 GB，所以 1.6 GB/s 约 3 token/s，3.2 GB/s 约 6，316 GB/s 在算力跟得上时可到几百。1 亿参数的 INT8 模型在 1.6 GB/s 下约 16 token/s，在 3.2 GB/s 下约 32。

### 在显卡上实测：降到 4 位为止，生成速度跟着带宽走

2026-12-05，用 llama.cpp（提交 7a7142b，Vulkan 后端）在项目负责人 2017 年的 MacBook Pro（装 Ubuntu）上跑 Qwen2.5-3B-Instruct（34 亿参数，Qwen 官方的 GGUF 文件），所有层都放在它的 AMD Radeon Pro 560 上（4 GB GDDR5，标称约 80 GB/s，没有整数点积指令）。速度是 `llama-bench` 生成 128 个 token 的结果；困惑度是 `llama-perplexity` 在 wikitext-2 测试集上测的，上下文 512 个 token，取前 64 段（越低越好）。每秒读取量是文件大小乘以每秒 token 数，即每个 token 把权重读一遍。

| 权重 | 文件 | token/s | 每秒读取 GB | 困惑度 | 比 8 位 |
|---|---|---|---|---|---|
| 8 位（Q8_0） | 3.36 GiB | 18.6 | 约 67 | 8.68 ± 0.18 | — |
| 4 位（Q4_K_M） | 1.95 GiB | 28.7 | 约 60 | 8.91 ± 0.18 | +2.7% |
| 3 位（Q3_K_M） | 1.60 GiB | 24.7 | 约 42 | 9.44 ± 0.20 | +8.8% |
| 2 位（Q2_K） | 1.28 GiB | 28.5 | 约 39 | 13.05 ± 0.29 | +50% |

- 从 8 位到 4 位，生成速度受内存带宽限制：两者读取量都接近这块卡的带宽，字节数减半换来每秒多 54% 的 token，困惑度只高 2.7%。本加速器也是这样：`charlm4` 的准确率比 8 位低 3 个百分点，等权重的时间从 54% 降到 1.7%。
- 4 位以下，显卡用不满带宽了：解开 2 位、3 位权重的计算比读取还费时，所以不会更快，准确度却差得多。在这里 4 位是最佳点。
- 本加速器在 4 位时没有这笔开销：半字节符号扩展后直接送进同样的 8 位乘法器。低于 4 位就需要能跟上带宽的解包逻辑。
- 8 位文件几乎占满 4 GB 显存（llama.cpp 警告放不下它的参数），所以它的速度可能略低。困惑度不受影响。
- 同一台机器只用 CPU（4 线程，4 位）：6.8 token/s。

### 在显卡上实测：在这块卡上投机解码反而更慢

同一台机器、同一个大模型（Qwen2.5-3B-Instruct，4 位），用 Qwen2.5-0.5B-Instruct（4 位，Qwen 官方的 GGUF，0.49 GB）打草稿、大模型验证：贪心解码，生成 256 个 token，用 `llama-speculative`，一个提示词要求写 Python 代码，一个要求写短篇故事。接受率是草稿 token 被大模型保留的比例。

| 设置 | 代码：token/s | 代码：接受率 | 故事：token/s | 故事：接受率 |
|---|---|---|---|---|
| 不投机 | 28.1 | — | 28.0 | — |
| 草稿在显卡上，每次最多 2 个 | 25.2 | 81% | 19.9 | 55% |
| 最多 4 个 | 20.4 | 69% | 13.5 | 40% |
| 最多 8 个 | 11.2 | 50% | 6.1 | 23% |
| 最多 16 个 | 11.1 | 33% | 4.9 | 12% |
| 草稿在 CPU 上，最多 4 个 | 15.1 | 69% | 6.6 | 40% |

- 每种设置都更慢，尽管草稿猜得不错。投机解码的前提是一次验证几个 token 和验证一个差不多贵，因为权重都只读一遍。这里不成立：大模型验证 1 个 token 要 35 ms，3 个 57 ms，5 个 103 ms，9 个 299 ms。这块卡没有矩阵单元，也没有整数点积指令，一次不止一个 token 就变成受算力限制，和上面 2 位权重不更快是同一个原因。
- 草稿模型也不够便宜：每个 token 15 ms（67 token/s），是大模型的 42%。
- 不用草稿模型的投机在输出复述输入时有用：`llama-cli --spec-type ngram-simple` 从上下文已有的 n-gram 里猜，在"给一个函数加上文档字符串再原样返回"时从 27.6 提到 34.0 token/s（+23%），从头写代码则没有收益（27.8 和 27.7）。
- 对本加速器：只有验证受带宽限制、算力有富余时投机才划算。`charlm4` 在 16 通道下只有 1.7% 的时间在等权重，所以也不会受益。从 DDR3 流入权重的大模型会受带宽限制，如果硬件让每个权重字同时用于几个 token（目前没有这个功能），就可能受益。

## 结论

- **不用厂商工具**，目前最好是 1.6–3.2 GB/s，而且依赖实验性质的开源 DDR 支持（Kintex-7 板子上的 openXC7 + LiteDRAM）。这是 Tang Nano 20K 的 8–16 倍，但远低于 Mac 自身的内存带宽。
- **在项目负责人的 Linux 电脑上用厂商工具：选 Tang Mega 138K Pro。** DDR3 为 3.2 GB/s（800 MT/s，这是高云数据手册给这颗 FPGA 的速率，也是它的 DDR3 IP 接受的最高值；Sipeed 的页面写 1333 MT/s，那对应 5.3 GB/s；见下文），PCIe 3.0 x4，和现在的板子同一家厂商，便宜，国内好买。LiteX 已经支持它的 DDR3 和 PCIe（用高云工具链）。要买 Pro 版：更便宜的 Dock 版有没有 DDR3 没有核实。
- **以后想要接近显卡的带宽：Alveo U50**（HBM2，在 Linux 上用 Vivado）。

许可证：Sipeed 文档里这块板子的页面（2026-11-09 的版本）写明，高云 EDA 免费的教育版不支持它，需要 V1.9.9 或更新的商业版，并要有许可证。同一页列出了 Sipeed 的浮动许可证服务器。

2026-12-05 在 Linux 电脑（Ubuntu 24.04）上做了检查，此时还没有买板子：

- Linux 商业版 V1.9.12.04 不用登录就能下载（966 MB；地址和校验值见"来源"里的 Arch 软件包）。
- 服务器写在 `IDE/bin/gwlicense.ini` 里：`[license]` 和 `lic="gowinlic.sipeed.com:10559"`。这个域名和 106.55.34.119 的 10559 端口能连上；Sipeed 页面上的第一台服务器 45.33.107.56 没有响应。
- 一个驱动单个输出的计数器，器件选 `GW5AST-LV138FPG676AC1/I0`、器件版本 C，用 95 秒走完综合、布局布线和比特流生成（`gw_sh` 加 Tcl 脚本）。把许可证指向一个没有服务的地址，同样的运行停在 "License verification failed"，所以构建确实依赖这台服务器。
- 没有显示器时 `gw_sh` 需要 `QT_QPA_PLATFORM=offscreen`；在 Ubuntu 24.04 上还需要 `LD_PRELOAD=/lib/x86_64-linux-gnu/libfreetype.so.6`，因为工具自带的 libfreetype 对系统的 fontconfig 来说太旧。

高云的 DDR3 IP，同一天用同一个许可证做了检查（没有要求别的许可证特性）：

- IP（`ddr3`，"DDR3 Memory Interface"）可以用 Tcl 脚本生成：`create_ipc`、`set_property -dict {CONFIG.Dq_Width {32} ...}`、`generate_target`。32 位数据、两颗 16 位颗粒、存储器时钟 400 MHz、时钟比 1:4 时，约占 2,950 个 LUT、5,750 个寄存器和 16 块块 RAM。
- **在这颗器件上，它的存储器时钟限制在 100–400 MHz**（533 和 666 被拒绝："Valid value is (100,400)"），即 800 MT/s：**3.2 GB/s，而不是颗粒 1333 MT/s 对应的 5.3 GB/s。** 试过的所有 GW5AST-138 和 GW5AT-138 型号（器件版本 B 和 C，速度等级 C1/I0 和 C2/I1）上限都一样，时钟比只能是 1:4。这是器件的规格，不只是 IP 的限制：GW5AST 数据手册（DS1239-1.0.3E）列出的 DDR3 是 800 Mbps；其中的 "SSTL15 1333 Mbps" 是这种电平标准的速率。GW5AT-60 每个引脚更快（DS981-1.1.3E 中为 1100 Mbps，IP 对它接受到 550 MHz），但 Tang Mega 60K 只有一颗 16 位颗粒，仍是 2.2 GB/s。Sipeed 仓库里这块板子的所有 DDR3 示例都跑在 400 MHz。用户一侧是 100 MHz 时钟，每个周期 256 位数据（`rd_data[255:0]`，29 位地址，`cmd_ready` / `cmd_en`）。
- Sipeed 为这块板子写的 DDR3 测试（`pro_ddr_test`，带板子的引脚约束），改成器件版本 C 并重新生成 IP 后，用 6 分钟走完综合、布局布线和比特流生成：3,619 个 LUT 和 ALU（3%），5,892 个寄存器，没有建立或保持时间违例，100 MHz 的用户时钟达到 124.6 MHz。
- 没有引脚约束时布局布线失败（PR1085：DQ 引脚无法和它们的 DQS 放在一起）。
- 没有显示器时 `read_ipc` 会崩溃，读工具自己写出的 `.ipc` 也一样；用 `set_property` 设置选项可行。`create_project` 会把工作目录切换到工程目录。

没有检查：任何需要板子的事（校准、读回写入的数据）；PCIe 的 IP（安装包里有 `PCIe_SGDMA`）；重新生成 PLL，上面的构建用的是 Sipeed 为器件版本 B 生成的文件。厂商这边没有更快的路：安装包里的 `DDR3_PHY` IP 标为已弃用，只提供给 GW2A 系列（在这个型号上报 "No IP matching ddr3phy is accessible"）。用 I/O 原语自己写 PHY（1:8 输入串并转换的规格是 1500 Mbps）就是让 DDR3 跑在数据手册的 800 Mbps 之外；LiteDRAM 有这个系列的 PHY，而 LiteX 为这块板子做的设计默认系统时钟 50 MHz、时钟比 1:2，即 200 MT/s。Sipeed 的两个页面对器件版本说法不一：IDE 页面说 2025 年 7 月起的板子用 GW5AST-138C，板子的页面仍写选 B；以芯片上的丝印为准。每次构建都要用到许可证服务器，而它是 Sipeed 运营的服务。

无论用哪块板子，加速器本身都需要：算力随带宽一起扩大（25 GB/s 的 INT4 权重在 200 MHz 下约需每周期 256 次乘加，现在是 8 或 16 次）、DDR 控制器、KV 缓存放进 DRAM、流式加载的层表和更宽的地址字段、INT4 权重，以及 USB 或 PCIe 主机接口。

## 对照：一块显卡由什么组成

仓库所有者的 Linux 笔记本（MacBookPro14,3，2017 款）用来跑 GPU 执行器和高云的工具。它的独立显卡和板子上的 suanpan 是同样的三部分：计算芯片、紧挨着它的专用内存、通往主机的总线。型号、4 GB 显存和 PCIe 链路是从机器上读到的；带宽和算力数字来自这些器件的公开规格，没有实测。

```
┌───────────────────────────── MacBookPro14,3 主板 ────────────────────────────┐
│                                                                              │
│  ┌──────────────────────────────┐          ┌─────────────────────────────┐   │
│  │ CPU: Intel Core i7-7820HQ    │          │ GPU: AMD Radeon Pro 560     │   │
│  │ (Kaby Lake-H, 4 核)          │  PCIe    │ (Baffin / Polaris 21, 14 nm)│   │
│  │                              │  3.0 x8  │                             │   │
│  │  ┌────────────────────────┐  │◄────────►│  1,024 个流处理器           │   │
│  │  │ 集成 GPU:              │  │ 8 GT/s   │  约 1.9 TFLOPS              │   │
│  │  │ Intel HD Graphics 630  │  │          │                             │   │
│  │  │ 没有自己的显存         │  │          └──────────┬──────────────────┘   │
│  │  └────────────────────────┘  │                     │ GDDR5, 128 位        │
│  └───────────┬──────────────────┘                     │ 约 100 GB/s          │
│              │ 双通道                                 ▼                      │
│              ▼                              ┌─────────────────────────────┐   │
│  ┌──────────────────────────────┐           │ 4 GB GDDR5                  │   │
│  │ 16 GB LPDDR3, 约 30 GB/s     │           │ (焊在 GPU 旁边的颗粒)       │   │
│  └──────────────────────────────┘           └─────────────────────────────┘   │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

| | 笔记本的独立显卡 | Tang Mega 138K Pro 上的 suanpan |
|---|---|---|
| 计算芯片 | Radeon Pro 560 | GW5AST-138 FPGA 里的加速器 |
| 专用内存 | 4 GB GDDR5，约 100 GB/s | 1 GB DDR3，3.2 GB/s |
| 通往主机的总线 | PCIe 3.0 x8 | 2 Mbaud 串口（板上有 PCIe，目前没用） |
| 主机 | 笔记本的 CPU 和 16 GB 内存 | 运行 `tools/host.py` 的电脑 |

语言模型解码时每个 token 要把全部权重读一遍，所以决定速度的是内存这一行：约 100 GB/s 对 3.2 GB/s。

## 风险

- Xilinx 7 系列上的开源 DDR 属于实验性质：openXC7 的 CI 只证明比特流能构建出来，它的 Kintex DDR 演示都带 `--timing-allow-fail` 构建。
- nextpnr-xilinx 不支持 GTX 收发器和 PCIe 硬核，所以 Kintex 板子上的 PCIe、SFP+、SATA 都要用 Vivado；主机接口只能考虑以太网。
- 高云 GW5A 的开源支持还处于早期；没有 HCLK 就没有开源的 DDR3 PHY。
- 速卖通上的 Kintex 板子文档少，引脚定义来自社区，芯片可能是翻新的。

## 来源

- Apicula（高云开源支持）：https://github.com/YosysHQ/apicula
- LiteX 板级支持：https://github.com/litex-hub/litex-boards
  - Tang Mega 138K Pro：litex_boards/targets/sipeed_tang_mega_138k_pro.py
  - Sitlinv XC7K420T：litex_boards/targets/sitlinv_xc7k420t.py、litex_boards/platforms/sitlinv_xc7k420t.py
  - STLV7325：litex_boards/platforms/sitlinv_stlv7325_v2.py
  - Arty（yosys+nextpnr 下的 DDR3）：litex_boards/targets/digilent_arty.py
  - ButterStick：litex_boards/targets/gsd_butterstick.py、litex_boards/platforms/gsd_butterstick.py
  - CertusPro-NX：litex_boards/targets/lattice_certuspro_nx_evn.py
- openXC7：https://github.com/openXC7，工具链安装器 https://github.com/openXC7/toolchain-installer，演示项目（CI 矩阵、`--timing-allow-fail`）https://github.com/openXC7/demo-projects，nextpnr-xilinx https://github.com/openXC7/nextpnr-xilinx
- KC705 64 位与 16 位内存测试：https://gist.github.com/hansemro/5f48f4098e59f9db2e34ae25cb0b6ecd
- prjoxide：https://github.com/gatecat/prjoxide
- 高云 EDA Linux 版的下载地址和校验值：https://aur.archlinux.org/packages/gowin-eda
- 高云数据手册：GW5AST，DS1239-1.0.3E，https://cdn.gowinsemi.com.cn/DS1239E.pdf；GW5AT，DS981-1.1.3E，https://cdn.gowinsemi.com.cn/DS981E.pdf
- LiteDRAM 为这个系列写的 PHY：https://github.com/enjoy-digital/litedram/blob/master/litedram/phy/gw5ddrphy.py
- Sipeed 为这块板子提供的示例（DDR3 测试、引脚约束）：https://github.com/sipeed/TangMega-138KPro-example
- Sipeed 文档：https://wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html、https://wiki.sipeed.com/hardware/en/tang/tang-mega-60k/mega-60k.html、https://wiki.sipeed.com/hardware/en/tang/tang-console/mega-console.html
- Tang Mega 138K 价格：https://cnx-software.com/2023/10/01/sipeed-tang-mega-138k-pro-dock-features-gowin-gw5ast-fpga-risc-v-soc、https://www.cnx-software.com/2024/06/28/sipeed-tang-mega-138k-dock-is-a-lower-cost-gowin-gw5ast-fpga-risc-v-development-board/
- ButterStick：https://github.com/gregdavill/ButterStick
- XC7K420T 板子讨论：https://www.eevblog.com/forum/fpga/a-xilinx-kintex-7-board-on-aliexpress/

Digilent 的网页拒绝自动访问；它们的规格来自 LiteX 的引脚文件（16 位 DQ）和数据手册。
