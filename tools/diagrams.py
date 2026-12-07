#!/usr/bin/env python3
"""Writes the README's block diagrams, docs/img/*.svg, in English and Chinese.

    python3 tools/diagrams.py

Each figure is one SVG template below; @key@ is replaced by the text of that
key in T, (English, Chinese). GitHub shows an SVG as an image, which does not
follow its dark theme, so the figures have a white background of their own.
Text does not wrap: after changing a label, look at the result
(rsvg-convert -o x.png docs/img/<name>.svg) for text that leaves its box.
"""
import pathlib
import re

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "img"

T = {
    # ---- overview
    "o_aria": ("A trained network goes through the compiler and becomes a layer table and memory "
               "images, which run in RTL simulation, on two FPGA boards, on a SKY130 chip and on a "
               "GPU; the first four run the same nn_accel RTL.",
               "训练好的网络经编译器变成层配置表和存储镜像，送到 RTL 仿真、两块 FPGA 板、SKY130 芯片和显卡；"
               "前四个使用同一份 nn_accel RTL。"),
    "net": ("Trained network", "训练好的网络"),
    "compiler": ("Compiler (nnc)", "编译器 nnc"),
    "c1": ("rewrites operators", "改写算子"),
    "c2": ("quantizes to INT8 / INT4", "量化到 INT8 / INT4"),
    "c3": ("integer golden model", "整数黄金模型"),
    "images": ("Layer table + images", "层配置表 + 存储镜像"),
    "images_s": ("weights, parameters, tables", "权重、参数、查找表"),
    "sim": ("RTL simulation", "RTL 仿真"),
    "sim_s": ("every logit of the regression networks bit-exact", "回归网络的每个 logit 逐位一致"),
    "nano_s": ("54 MHz, weights in SDRAM, runs on the board", "54 MHz，权重在 SDRAM，已上板"),
    "mega_s": ("DDR3 weights, 32 lanes: simulated, no board yet", "DDR3 取权重、32 条通道：只在仿真里，还没有板子"),
    "chip": ("Chip · SKY130", "芯片 · SKY130"),
    "chip_s": ("SPI and SRAM macros, laid out, not taped out", "SPI 接口加 SRAM 宏，版图完成，未流片"),
    "gpu": ("GPU executor · Vulkan", "显卡执行器 · Vulkan"),
    "gpu_s": ("one layer descriptor per dispatch", "一次 dispatch 执行一条层描述符"),
    "bar": ("Bar: runs the same nn_accel RTL", "色条：使用同一份 nn_accel RTL"),
    # ---- nn_accel
    "a_aria": ("Inside nn_accel: the host writes the layer table, weights, parameters and the input; "
               "the front-end FSM turns each layer descriptor into addresses; eight weights and "
               "eight activations a cycle enter the four-stage MAC pipeline; a sum goes through the "
               "post pipeline (times M, round, shift, clamp) back into an activation buffer; the "
               "last layer's sums leave as logits.",
               "nn_accel 内部：主机写入层配置表、权重、参数和输入；前端状态机把每条层描述符变成地址；"
               "权重和激活值每周期各 8 个进入四级乘加流水线；累加和经后处理流水线（乘 M、舍入、移位、钳位）"
               "写回激活缓冲区；最后一层的累加和作为 logit 输出。"),
    "host": ("Host", "主机"),
    "host_s": ("UART or SPI", "UART 或 SPI"),
    "h_cfg": ("layer table", "层配置表"),
    "h_w": ("weights", "权重"),
    "h_p": ("parameters", "参数"),
    "h_in": ("input", "输入"),
    "m_cfg": ("Layer table", "层配置表"),
    "m_w": ("Weights", "权重"),
    "m_p": ("Params (bias, M, S)", "参数（偏置、M、S）"),
    "m_buf": ("Activation buffers", "激活缓冲区 A B C D"),
    "m_buf_s": ("A–D: 4 × 2,048 × 64 bit", "4 × 2,048 × 64 bit"),
    "row": ("Row unit", "按行单元"),
    "row_io": ("reads a row, writes it back", "读一行，写回"),
    "fsm": ("Front-end FSM", "前端状态机"),
    "fsm_s": ("window address counters, one descriptor per layer", "窗口地址计数器，每层读一条描述符"),
    "desc": ("descriptor", "描述符"),
    "addr": ("read addresses", "读地址"),
    "ctl": ("control; zeroes words outside the image", "控制；图像外的字置零"),
    "s1a": ("Operand", "操作数"), "s1b": ("registers", "寄存器"),
    "s2a": ("8 int8", "8 个 int8"), "s2b": ("multipliers", "乘法器"),
    "s3a": ("Balanced", "平衡"), "s3b": ("adder tree", "加法树"),
    "s4a": ("32-bit", "32 位"), "s4b": ("accumulator", "累加器"),
    "mac": ("MAC pipeline: 8 pairs of inputs per cycle", "乘加流水线：每周期 8 对输入"),
    "w8": ("8 weights", "8 个权重"),
    "x8": ("8 activations", "8 个激活值"),
    "bias": ("bias as initial value", "偏置作初值"),
    "ms": ("M and S per channel", "每通道的 M、S"),
    "p1s": ("four 9×17", "四个 9×17 乘法"),
    "p2": ("Recombine", "重组"), "p2s": ("two stages", "两级"),
    "p3a": ("Round,", "舍入"), "p3b": ("shift by S", "右移 S 位"),
    "p4": ("Clamp to int8", "钳位到 int8"), "p4s": ("0..127 with ReLU", "ReLU 时 0..127"),
    "hid1": ("hidden", "隐藏层"), "hid2": ("layer", ""),
    "wb": ("int8 outputs", "int8 写回"),
    "post": ("Post pipeline: once per output", "后处理流水线：每个输出一次"),
    "act": ("Activation tables", "激活函数表"),
    "act_s": ("SiLU, GELU, sigmoid, tanh", "SiLU、GELU、sigmoid、tanh"),
    "lut": ("table lookup", "查表替换"),
    "out": ("Logits, argmax", "logit、argmax"),
    "out_s": ("to the host", "回主机"),
    "last": ("last layer", "最后一层"),
    # ---- chip_top
    "t_aria": ("The chip has seven signal pins: clk, rst_n, sclk, cs_n, mosi, miso, busy. Inside, "
               "an SPI slave with four commands drives the nn_accel logic, which has its memories "
               "as ten SRAM macros; the last run's logits are kept in flip-flops for the host to read.",
               "芯片有七个信号引脚：clk、rst_n、sclk、cs_n、mosi、miso、busy。内部是一个有四条命令的 SPI 从机，"
               "它驱动 nn_accel 的逻辑，存储器是十个 SRAM 宏；上一次运行的 logit 存在触发器里，供主机读出。"),
    "pins": ("7 signal pins", "7 根信号线"),
    "die": ("Die · SKY130, sized for the MNIST CNN", "芯片边界 · SKY130，按 MNIST CNN 定大小"),
    "spi": ("SPI slave", "SPI 从机"),
    "spi_s": ("mode 0, sampled by clk", "模式 0，由 clk 采样"),
    "logic": ("nn_accel logic", "nn_accel 逻辑"),
    "logic_s1": ("the whole accelerator", "整个加速器"),
    "logic_s2": ("8 lanes", "8 条通道"),
    "macros": ("10 SRAM macros", "10 个 SRAM 宏"),
    "macros_s": ("the accelerator's memories", "加速器的存储器"),
    "macros_s2": ("nothing preloaded", "没有预加载"),
    "lg": ("Logit store", "logit 存储"),
    "lg_s": ("the last run's, in flip-flops", "上一次运行的结果，触发器"),
    "wr": ("write, start", "写入、启动"),
    "st": ("status, class", "状态、类别"),
    "rd": ("read", "读出"),
}

HEAD = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 @W@ @H@" width="@W@" height="@H@" role="img" aria-label="@ARIA@">
<style>
  svg { color: #17212b; font-family: -apple-system, "Segoe UI", Helvetica, Arial, "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif; }
  .bg { fill: #ffffff; }
  .bx { fill: #ffffff; stroke: #17212b; stroke-width: 1.2; }
  .mem { fill: #eceff8; stroke: #17212b; stroke-width: 1.2; }
  .cr { fill: #dff1ef; stroke: #0c7a74; stroke-width: 1.4; }
  .die { fill: none; stroke: #17212b; stroke-width: 2; }
  .pend { fill: #ffffff; stroke: #17212b; stroke-width: 1.2; stroke-dasharray: 5 4; }
  .stripe { fill: #0c7a74; }
  .ln { fill: none; stroke: #17212b; stroke-width: 1.2; }
  .dl { fill: none; stroke: #17212b; stroke-width: 1.1; stroke-dasharray: 4 4; }
  .t { fill: #17212b; font-size: 13px; }
  .tb { fill: #17212b; font-size: 13.5px; font-weight: 600; }
  .ts { fill: #5a6775; font-size: 11.5px; }
  .tm { fill: #5a6775; font-size: 11.5px; font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
  .tc { fill: #0c7a74; font-size: 12px; font-weight: 600; }
  .ah { fill: #17212b; }
</style>
<defs>
  <marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="ah" d="M0 0 L10 5 L0 10 z"/></marker>
</defs>
<rect class="bg" x="0" y="0" width="@W@" height="@H@"/>
"""

OVERVIEW = (980, 440, "o_aria", """
<rect class="bx" x="20" y="170" width="130" height="70" rx="4"/>
<text class="tb" x="85" y="200" text-anchor="middle">@net@</text>
<text class="ts" x="85" y="220" text-anchor="middle">PyTorch → ONNX</text>

<rect class="bx" x="190" y="150" width="170" height="110" rx="4"/>
<text class="tb" x="275" y="182" text-anchor="middle">@compiler@</text>
<text class="ts" x="275" y="204" text-anchor="middle">@c1@</text>
<text class="ts" x="275" y="222" text-anchor="middle">@c2@</text>
<text class="ts" x="275" y="240" text-anchor="middle">@c3@</text>

<rect class="mem" x="400" y="170" width="180" height="70" rx="4"/>
<text class="tb" x="490" y="200" text-anchor="middle">@images@</text>
<text class="ts" x="490" y="220" text-anchor="middle">@images_s@</text>

<path class="ln" d="M150 205 H188" marker-end="url(#a)"/>
<path class="ln" d="M360 205 H398" marker-end="url(#a)"/>
<path class="ln" d="M580 205 H615"/>
<path class="ln" d="M615 52 V388"/>
<path class="ln" d="M615 52 H648" marker-end="url(#a)"/>
<path class="ln" d="M615 136 H648" marker-end="url(#a)"/>
<path class="ln" d="M615 220 H648" marker-end="url(#a)"/>
<path class="ln" d="M615 304 H648" marker-end="url(#a)"/>
<path class="ln" d="M615 388 H648" marker-end="url(#a)"/>

<rect class="bx" x="650" y="20" width="310" height="64" rx="4"/>
<rect class="stripe" x="650" y="20" width="6" height="64"/>
<text class="tb" x="672" y="46">@sim@</text>
<text class="ts" x="672" y="67">@sim_s@</text>

<rect class="bx" x="650" y="104" width="310" height="64" rx="4"/>
<rect class="stripe" x="650" y="104" width="6" height="64"/>
<text class="tb" x="672" y="130">FPGA · Tang Nano 20K</text>
<text class="ts" x="672" y="151">@nano_s@</text>

<rect class="pend" x="650" y="188" width="310" height="64" rx="4"/>
<rect class="stripe" x="650" y="188" width="6" height="64"/>
<text class="tb" x="672" y="214">FPGA · Tang Mega 138K Pro</text>
<text class="ts" x="672" y="235">@mega_s@</text>

<rect class="bx" x="650" y="272" width="310" height="64" rx="4"/>
<rect class="stripe" x="650" y="272" width="6" height="64"/>
<text class="tb" x="672" y="298">@chip@</text>
<text class="ts" x="672" y="319">@chip_s@</text>

<rect class="bx" x="650" y="356" width="310" height="64" rx="4"/>
<text class="tb" x="672" y="382">@gpu@</text>
<text class="ts" x="672" y="403">@gpu_s@</text>

<rect class="stripe" x="190" y="300" width="6" height="16"/>
<text class="ts" x="204" y="313">@bar@</text>
""")

NN_ACCEL = (980, 540, "a_aria", """
<rect class="bx" x="20" y="30" width="90" height="370" rx="4"/>
<text class="tb" x="65" y="212" text-anchor="middle">@host@</text>
<text class="ts" x="65" y="232" text-anchor="middle">@host_s@</text>
<text class="ts" x="155" y="52" text-anchor="middle">@h_cfg@</text>
<path class="ln" d="M110 60 H198" marker-end="url(#a)"/>
<text class="ts" x="155" y="172" text-anchor="middle">@h_w@</text>
<path class="ln" d="M110 180 H198" marker-end="url(#a)"/>
<text class="ts" x="155" y="257" text-anchor="middle">@h_p@</text>
<path class="ln" d="M110 265 H198" marker-end="url(#a)"/>
<text class="ts" x="155" y="347" text-anchor="middle">@h_in@</text>
<path class="ln" d="M110 355 H198" marker-end="url(#a)"/>

<rect class="mem" x="200" y="30" width="170" height="60" rx="4"/>
<text class="tb" x="285" y="56" text-anchor="middle">@m_cfg@</text>
<text class="tm" x="285" y="76" text-anchor="middle">64 × 320 bit</text>

<rect class="mem" x="200" y="150" width="170" height="60" rx="4"/>
<text class="tb" x="285" y="176" text-anchor="middle">@m_w@</text>
<text class="tm" x="285" y="196" text-anchor="middle">16,384 × 64 bit</text>

<rect class="mem" x="200" y="235" width="170" height="60" rx="4"/>
<text class="tb" x="285" y="261" text-anchor="middle">@m_p@</text>
<text class="tm" x="285" y="281" text-anchor="middle">4,096 × 54 bit</text>

<rect class="mem" x="200" y="320" width="170" height="80" rx="4"/>
<text class="tb" x="285" y="352" text-anchor="middle">@m_buf@</text>
<text class="tm" x="285" y="374" text-anchor="middle">@m_buf_s@</text>

<rect class="bx" x="200" y="440" width="170" height="70" rx="4"/>
<text class="tb" x="285" y="466" text-anchor="middle">@row@</text>
<text class="ts" x="285" y="484" text-anchor="middle">softmax · LayerNorm</text>
<text class="ts" x="285" y="500" text-anchor="middle">RMSNorm</text>
<path class="ln" d="M285 402 V438" marker-start="url(#a)" marker-end="url(#a)"/>
<text class="ts" x="295" y="424">@row_io@</text>

<rect class="bx" x="450" y="30" width="300" height="60" rx="4"/>
<text class="tb" x="600" y="56" text-anchor="middle">@fsm@</text>
<text class="ts" x="600" y="76" text-anchor="middle">@fsm_s@</text>
<path class="ln" d="M370 60 H448" marker-end="url(#a)"/>
<text class="ts" x="409" y="52" text-anchor="middle">@desc@</text>
<path class="dl" d="M460 90 V120 H285 V148" marker-end="url(#a)"/>
<text class="ts" x="372" y="113" text-anchor="middle">@addr@</text>
<path class="dl" d="M505 90 V148" marker-end="url(#a)"/>
<text class="ts" x="513" y="124">@ctl@</text>

<rect class="cr" x="450" y="150" width="110" height="60" rx="4"/>
<text class="t" x="505" y="176" text-anchor="middle">@s1a@</text>
<text class="t" x="505" y="194" text-anchor="middle">@s1b@</text>
<rect class="cr" x="580" y="150" width="110" height="60" rx="4"/>
<text class="t" x="635" y="176" text-anchor="middle">@s2a@</text>
<text class="t" x="635" y="194" text-anchor="middle">@s2b@</text>
<rect class="cr" x="710" y="150" width="110" height="60" rx="4"/>
<text class="t" x="765" y="176" text-anchor="middle">@s3a@</text>
<text class="t" x="765" y="194" text-anchor="middle">@s3b@</text>
<rect class="cr" x="840" y="150" width="110" height="60" rx="4"/>
<text class="t" x="895" y="176" text-anchor="middle">@s4a@</text>
<text class="t" x="895" y="194" text-anchor="middle">@s4b@</text>
<path class="ln" d="M560 180 H578" marker-end="url(#a)"/>
<path class="ln" d="M690 180 H708" marker-end="url(#a)"/>
<path class="ln" d="M820 180 H838" marker-end="url(#a)"/>
<text class="tc" x="635" y="230" text-anchor="middle">@mac@</text>

<path class="ln" d="M370 168 H448" marker-end="url(#a)"/>
<text class="ts" x="409" y="161" text-anchor="middle">@w8@</text>
<path class="ln" d="M370 335 H410 V196 H448" marker-end="url(#a)"/>
<text class="ts" x="418" y="318">@x8@</text>

<path class="ln" d="M370 265 H875"/>
<path class="ln" d="M875 265 V212" marker-end="url(#a)"/>
<path class="ln" d="M875 265 V338" marker-end="url(#a)"/>
<text class="ts" x="867" y="252" text-anchor="end">@bias@</text>
<text class="ts" x="867" y="300" text-anchor="end">@ms@</text>

<rect class="cr" x="840" y="340" width="110" height="60" rx="4"/>
<text class="t" x="895" y="366" text-anchor="middle">× M</text>
<text class="ts" x="895" y="385" text-anchor="middle">@p1s@</text>
<rect class="cr" x="710" y="340" width="110" height="60" rx="4"/>
<text class="t" x="765" y="366" text-anchor="middle">@p2@</text>
<text class="ts" x="765" y="385" text-anchor="middle">@p2s@</text>
<rect class="cr" x="580" y="340" width="110" height="60" rx="4"/>
<text class="t" x="635" y="366" text-anchor="middle">@p3a@</text>
<text class="t" x="635" y="384" text-anchor="middle">@p3b@</text>
<rect class="cr" x="450" y="340" width="110" height="60" rx="4"/>
<text class="t" x="505" y="366" text-anchor="middle">@p4@</text>
<text class="ts" x="505" y="385" text-anchor="middle">@p4s@</text>
<path class="ln" d="M925 210 V338" marker-end="url(#a)"/>
<text class="ts" x="932" y="284">@hid1@</text>
<text class="ts" x="932" y="299">@hid2@</text>
<path class="ln" d="M840 370 H822" marker-end="url(#a)"/>
<path class="ln" d="M710 370 H692" marker-end="url(#a)"/>
<path class="ln" d="M580 370 H562" marker-end="url(#a)"/>
<path class="ln" d="M450 375 H372" marker-end="url(#a)"/>
<text class="ts" x="411" y="392" text-anchor="middle">@wb@</text>
<text class="tc" x="700" y="420" text-anchor="middle">@post@</text>

<rect class="mem" x="450" y="440" width="170" height="70" rx="4"/>
<text class="tb" x="535" y="466" text-anchor="middle">@act@</text>
<text class="ts" x="535" y="484" text-anchor="middle">@act_s@</text>
<text class="tm" x="535" y="500" text-anchor="middle">8 × 256 × 8 bit</text>
<path class="ln" d="M480 440 V402" marker-end="url(#a)"/>
<text class="ts" x="488" y="426">@lut@</text>

<rect class="bx" x="840" y="30" width="110" height="60" rx="4"/>
<text class="tb" x="895" y="56" text-anchor="middle">@out@</text>
<text class="ts" x="895" y="76" text-anchor="middle">@out_s@</text>
<path class="ln" d="M895 150 V92" marker-end="url(#a)"/>
<text class="ts" x="887" y="126" text-anchor="end">@last@</text>
""")

CHIP_TOP = (980, 330, "t_aria", """
<rect class="bx" x="20" y="60" width="100" height="220" rx="4"/>
<text class="tb" x="70" y="166" text-anchor="middle">@host@</text>
<text class="ts" x="70" y="186" text-anchor="middle">@pins@</text>

<path class="ln" d="M120 80 H258" marker-end="url(#a)"/><text class="tm" x="189" y="74" text-anchor="middle">clk</text>
<path class="ln" d="M120 112 H258" marker-end="url(#a)"/><text class="tm" x="189" y="106" text-anchor="middle">rst_n</text>
<path class="ln" d="M120 144 H258" marker-end="url(#a)"/><text class="tm" x="189" y="138" text-anchor="middle">sclk</text>
<path class="ln" d="M120 176 H258" marker-end="url(#a)"/><text class="tm" x="189" y="170" text-anchor="middle">cs_n</text>
<path class="ln" d="M120 208 H258" marker-end="url(#a)"/><text class="tm" x="189" y="202" text-anchor="middle">mosi</text>
<path class="ln" d="M260 240 H122" marker-end="url(#a)"/><text class="tm" x="189" y="234" text-anchor="middle">miso</text>
<path class="ln" d="M260 272 H122" marker-end="url(#a)"/><text class="tm" x="189" y="266" text-anchor="middle">busy</text>

<rect class="die" x="260" y="30" width="700" height="280" rx="6"/>
<text class="ts" x="948" y="52" text-anchor="end">@die@</text>

<rect class="bx" x="290" y="70" width="170" height="210" rx="4"/>
<text class="tb" x="375" y="100" text-anchor="middle">@spi@</text>
<text class="ts" x="375" y="120" text-anchor="middle">@spi_s@</text>
<text class="tm" x="375" y="158" text-anchor="middle">01 WRITE</text>
<text class="tm" x="375" y="182" text-anchor="middle">02 RUN</text>
<text class="tm" x="375" y="206" text-anchor="middle">03 STATUS</text>
<text class="tm" x="375" y="230" text-anchor="middle">04 LOGITS</text>

<rect class="cr" x="540" y="70" width="170" height="120" rx="4"/>
<text class="tb" x="625" y="112" text-anchor="middle">@logic@</text>
<text class="ts" x="625" y="134" text-anchor="middle">@logic_s1@</text>
<text class="ts" x="625" y="152" text-anchor="middle">@logic_s2@</text>

<rect class="mem" x="770" y="70" width="160" height="120" rx="4"/>
<text class="tb" x="850" y="112" text-anchor="middle">@macros@</text>
<text class="ts" x="850" y="134" text-anchor="middle">@macros_s@</text>
<text class="ts" x="850" y="152" text-anchor="middle">@macros_s2@</text>

<rect class="mem" x="540" y="220" width="170" height="60" rx="4"/>
<text class="tb" x="625" y="246" text-anchor="middle">@lg@</text>
<text class="ts" x="625" y="266" text-anchor="middle">@lg_s@</text>

<path class="ln" d="M460 110 H538" marker-end="url(#a)"/>
<text class="ts" x="499" y="102" text-anchor="middle">@wr@</text>
<path class="ln" d="M540 160 H462" marker-end="url(#a)"/>
<text class="ts" x="499" y="152" text-anchor="middle">@st@</text>
<path class="ln" d="M712 130 H768" marker-start="url(#a)" marker-end="url(#a)"/>
<path class="ln" d="M625 190 V218" marker-end="url(#a)"/>
<path class="ln" d="M540 250 H462" marker-end="url(#a)"/>
<text class="ts" x="499" y="242" text-anchor="middle">@rd@</text>
""")

FIGURES = {"overview": OVERVIEW, "nn_accel": NN_ACCEL, "chip_top": CHIP_TOP}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def render(fig, lang):
    w, h, aria, body = fig
    text = (HEAD + body.strip() + "\n</svg>\n").replace("@W@", str(w)).replace("@H@", str(h)).replace("@ARIA@", f"@{aria}@")
    return re.sub(r"@(\w+)@", lambda m: esc(T[m.group(1)][lang]), text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fig in FIGURES.items():
        for lang, suffix in ((0, ""), (1, ".zh-CN")):
            path = OUT / f"{name}{suffix}.svg"
            path.write_text(render(fig, lang), encoding="utf-8")
            print(path.relative_to(OUT.parent.parent))


if __name__ == "__main__":
    main()
