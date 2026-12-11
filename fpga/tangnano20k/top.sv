// Tang Nano 20K demo: an image classifier with LED output and a UART host
// interface. The network is whichever one the compiler's net_params.vh
// describes; the memories are sized to it.
//
// After power-on (or any press/release of button S1) the wrapper
//   1. writes the layer table into the accelerator,
//   2. copies the demo image from ROM into activation buffer A. The ROM
//      already holds it as input words in the network's own layout,
//   3. starts inference and waits for `done`.
//
// FLASH = 1 adds a standalone mode. At power-up the wrapper reads a header
// at FLASH_BASE in the configuration flash (made by `tools/host.py flashimg`
// and written by `make fpga-flash-data`). If it describes this network, the wrapper
// plays the flash into the command receiver as if a host had sent it: 'W'
// and the weights (SDRAM = 1 only), then 'I' and image 0. Each press of S1
// plays the next image (wrapping), and the LEDs show its class; 'N' over the
// UART does the same as a press. Without a
// matching header nothing changes. The UART works in both cases; replies to
// played commands go out on it too.
//   flash layout, little-endian:
//     +0  "SPNF"   +4 weight words (32-bit)   +8 input words (16-bit)
//     +10 number of images (16-bit)   +12 MAC lanes, i.e. bytes per word
//     (32-bit; 0, as written before there was a choice, means 8)
//     +16 the weights, then the images, a word's bytes in order
//
// LEDs are active low:
//   led[3:0]  predicted class, binary
//   led[4]    lit while running
//   led[5]    lit when a result is being shown
//
// UART (8N1, through the board's USB bridge). Commands are accepted only
// while idle, one at a time:
//   'P'                         -> 'K'                       (ping)
//   'I' + NET_IN_WORDS*WB bytes -> class (1 byte) + NET_N_OUT logits
//         input words, each WB bytes little-endian;  logits are int32,
//         i.e. the image in buffer A's layout        little-endian
//   'C'                         -> uint32, little-endian: clock cycles the
//                                  accelerator was busy in the latest run
//   'H'                         -> uint32, little-endian: the clock, in Hz
//   'L'                         -> uint32, little-endian: of those cycles,
//                                  the ones spent waiting for a layer's
//                                  weights from SDRAM (0 without SDRAM)
//   'T' + 2 bytes               -> 'K'   tok_pos for the following runs
//         (little-endian; 0 after reset and for the demo image): the
//         position of the token in a decoder with a KV cache
//   'W' + NET_W_WORDS*WB bytes  -> 'K'                       (SDRAM = 1 only)
//         the weights, in weights.hex order, WB bytes little-endian each
//   'F' + 19,200 bytes          -> 'K'                       (HDMI only)
//         a frame for the monitor: 160x120 bytes, rows from the top
//   'M' + 1 byte                -> 'K'                       (HDMI only)
//         bit 0: the monitor shows the frame buffer (1) or the test
//         pattern (0, as after reset); bit 1: a byte of the frame is a
//         grey level (1) or a colour, red 7:5, green 4:2, blue 1:0 (0)
// WB, the bytes in a memory word, is the number of MAC lanes the network was
// compiled for (NET_LANES, 8 or 16).
// The class byte is the low byte of the argmax (of up to 4,096 outputs); the
// LEDs show its low four bits.
// If an image stalls for RX_TIMEOUT cycles the command is dropped, so a lost
// byte cannot leave the receiver out of step for good.
//
// SDRAM = 1 keeps the weights in the board's SDRAM instead of block RAM, for
// networks whose weights do not fit on chip. The accelerator's weight memory
// is then a ring of at least the largest layer (NET_WC_WORDS; by default
// rounded up to whole block RAMs, W_RING to choose), which the wrapper keeps
// filling from SDRAM with the layers' segments (wseg.hex) in order, also
// while a layer runs, so loading overlaps computing. The SDRAM is
// empty at power-up, so the host sends the weights with 'W' first; until
// then there is no demo run, and the button does nothing. 'W' is ignored
// until the SDRAM has finished its power-up sequence (about 0.6 ms). Each
// weight word occupies WB/4 consecutive 32-bit SDRAM words, low part first.
//
// Build with the network's output directory on the include path, e.g.
// -Ibuild/cnn; the memory images named in net_params.vh are read at synthesis
// time, relative to the repo root.
module top #(
    // system clock: the 27 MHz crystal, or the PLL (see clkgen.sv); build.sh
    // sets these together
    parameter int CLK_HZ    = 27_000_000,
    parameter bit PLL       = 1'b0,
    parameter int PLL_IDIV  = 0,
    parameter int PLL_FBDIV = 1,
    parameter int PLL_ODIV  = 16,
    parameter int POR_BITS  = 16,       // power-on reset length (2^POR_BITS cycles)
    parameter int CLKS_PER_BIT = CLK_HZ / 3_000_000,
    parameter int RX_TIMEOUT   = CLK_HZ / 8,        // 125 ms
    parameter bit SDRAM        = 1'b0,    // weights in SDRAM, see above
    parameter int W_RING       = 0,       // weight ring words with SDRAM: 0 the
                                          // default (below), else at least the
                                          // largest layer (1: exactly that)
    parameter int SDRAM_INIT   = CLK_HZ / 2500,     // SDRAM power-up wait: 400 us
    parameter int SDRAM_RD_LAT = CLK_HZ > 40_000_000 ? 5 : 4, // half cycles, see sdram.sv
    parameter bit FLASH        = 1'b0,    // standalone mode, see above
    parameter int FLASH_BASE   = 24'h400000
) (
    input  logic       clk_27m,       // crystal
    input  logic       btn,           // S1
    input  logic       uart_rx,
    output logic       uart_tx,
    output logic [5:0] led,

    // configuration SPI flash (needs gowin_pack --mspi_as_gpio)
    output logic       flash_cs_n,
    output logic       flash_sck,
    output logic       flash_mosi,
    input  logic       flash_miso,
`ifdef HDMI
    // HDMI connector: 640x480, see fpga/hdmi.sv and hdmi_phy.sv
    output logic       tmds_clk_p,
    output logic       tmds_clk_n,
    output logic [2:0] tmds_d_p,
    output logic [2:0] tmds_d_n,
`endif

    // the GW2AR-18's internal SDRAM; nextpnr places these by name
    output logic        O_sdram_clk,
    output logic        O_sdram_cke,
    output logic        O_sdram_cs_n,
    output logic        O_sdram_cas_n,
    output logic        O_sdram_ras_n,
    output logic        O_sdram_wen_n,
    output logic [3:0]  O_sdram_dqm,
    output logic [10:0] O_sdram_addr,
    output logic [1:0]  O_sdram_ba,
    inout  wire  [31:0] IO_sdram_dq
);
    `include "net_params.vh"
    localparam int WB    = NET_LANES;       // bytes in a memory word
    localparam int WBITS = 8 * WB;
    localparam int PARTS = WB / 4;          // 32-bit SDRAM words in one
    localparam int PB    = $clog2(PARTS);
    generate if (WB != 8 && WB != 16) begin : g_lanes
        $error("the FPGA wrapper takes networks compiled for 8 or 16 lanes");
    end endgenerate
    localparam int N_LAYERS = NET_LAYERS;
    localparam int IN_WORDS = NET_IN_WORDS;
    localparam int N_OUT    = NET_N_OUT;
    localparam int A_AW     = NET_A_AW;
    // HDMI (compile with -DHDMI, since it adds pins): a frame buffer the host
    // writes, shown on a monitor; the accelerator knows nothing of it. All of
    // it is inside `ifdef, states included, so that a build without it is the
    // netlist it was before (two unused states moved the placement, and one
    // network's clock went from 60.6 to 52.4 MHz).
`ifdef HDMI
    // 1, and yet kept in the two conditions that use it: without it the same
    // logic is synthesized another way, and the diffusion build with HDMI,
    // which fills the device, goes from 59 to 50 MHz for every seed tried
    // (nextpnr's worst path is then one through the flash reader's reset).
    localparam bit HDMI_EN = 1'b1;
`endif
    localparam int FB_N = 160 * 120;

    // ------------------------------------------------- clock and reset
    logic clk, pll_locked;
    clkgen #(.PLL(PLL), .IDIV(PLL_IDIV), .FBDIV(PLL_FBDIV), .ODIV(PLL_ODIV)) u_clk (
        .clk_in(clk_27m), .clk, .locked(pll_locked));

    // held in reset until the PLL has locked
    logic [POR_BITS:0] por = '0;
    logic              rst_n;
    assign rst_n = por[POR_BITS];
    always_ff @(posedge clk)
        if (!pll_locked) por <= '0;
        else if (!rst_n) por <= por + 1'b1;

    // Any change of the (debounced) button re-runs the demo, so the wrapper
    // does not depend on the button's polarity. The level seen right after
    // reset is taken as "released"; `press` marks a change away from it.
    logic [2:0]  btn_sync;
    logic [1:0]  btn_fill;
    logic [18:0] btn_cnt;
    logic        btn_state, btn_idle, rerun, press;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            btn_sync  <= '0;
            btn_fill  <= '0;
            btn_cnt   <= '0;
            btn_state <= 1'b0;
            btn_idle  <= 1'b0;
            rerun     <= 1'b0;
            press     <= 1'b0;
        end else begin
            btn_sync <= {btn_sync[1:0], btn};
            rerun    <= 1'b0;
            press    <= 1'b0;
            if (btn_fill != 2'd3) begin
                // the synchronizer is filling: take its level as idle
                btn_fill  <= btn_fill + 2'd1;
                btn_state <= btn_sync[1];
                btn_idle  <= btn_sync[1];
            end else if (btn_sync[2] == btn_state) begin
                btn_cnt <= '0;
            end else begin
                btn_cnt <= btn_cnt + 1'b1;
                if (&btn_cnt) begin          // stable for ~10 ms at 54 MHz
                    btn_state <= btn_sync[2];
                    rerun     <= 1'b1;
                    press     <= btn_sync[2] != btn_idle;
                end
            end
        end
    end

    // ------------------------------------------------------------ UART
    logic [7:0] rx_data, tx_data, urx_data;
    logic       rx_valid, tx_valid, tx_ready, urx_valid;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk, .rst_n, .rx(uart_rx), .data(urx_data), .valid(urx_valid));

    // the command receiver takes bytes from the UART, or from the flash
    // player while it plays (UART bytes are then ignored)
    logic       playing, pl_valid, flash_ok;
    logic [7:0] pl_data;
    assign rx_valid = playing ? pl_valid : urx_valid;
    assign rx_data  = playing ? pl_data  : urx_data;
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk, .rst_n, .data(tx_data), .valid(tx_valid), .ready(tx_ready), .tx(uart_tx));

    // ------------------------------------------------------------ ROMs
    // With the weights in SDRAM there is no demo, so no demo image either.
    localparam int IMG_DEPTH = SDRAM ? 1 : IN_WORDS;
    logic [319:0] cfg_rom  [0:N_LAYERS-1];
    logic [WBITS-1:0] img_rom [0:IMG_DEPTH-1];
    logic [39:0]  wseg_rom [0:N_LAYERS-1]; // {first word, word count} per layer
    initial begin
        $readmemh(NET_CFG_FILE, cfg_rom);
        if (!SDRAM) $readmemh(NET_DEMO_IMAGE_FILE, img_rom);
        $readmemh(NET_WSEG_FILE, wseg_rom);
    end

    // ----------------------------------------------------- accelerator
    logic         cfg_we, in_we, start, busy, done, logit_valid;
    logic [11:0]  tpos;            // tok_pos, set with 'T'
    logic [5:0]   cfg_addr;
    logic [319:0] cfg_data;
    logic [A_AW-1:0] in_addr;
    logic [WBITS-1:0] in_data;
    logic [11:0]  class_idx, logit_idx;
    logic signed [31:0] logit_data;

    // on-chip weight memory: the whole network, or with SDRAM a ring of at
    // least the largest layer (see the prefetch below). A block RAM holds 1,024 words of 18 bits, so by default the
    // largest layer is rounded up to a multiple of 1,024 words: as many
    // blocks, room to fetch ahead.
    localparam int RING_DEF   = (NET_WC_WORDS + 1023) / 1024 * 1024;
    localparam int RING_WORDS = W_RING == 0 ? RING_DEF
                              : W_RING > NET_WC_WORDS ? W_RING : NET_WC_WORDS;
    localparam int RING_AW    = RING_WORDS > 1 ? $clog2(RING_WORDS) : 1;
    localparam int WM_AW    = SDRAM ? RING_AW    : NET_W_AW;
    localparam int WM_WORDS = SDRAM ? RING_WORDS : NET_W_WORDS;

    // A buffer is split into half words (sram_sp's SPLIT, 2 x 8 bytes in a
    // dual-port block RAM, build.sh maps it to 1,024 x 18 bits) when that
    // takes fewer blocks: a buffer of n 16-byte words takes 8 * ceil(n / 1024)
    // blocks, split 4 * ceil(2n / 1024): fewer below 512 words, and for some
    // deeper ones (1,156: 12 instead of 16).
    function automatic bit split(input int n);
        split = WB == 16 && 4 * ((2 * n + 1023) / 1024) < 8 * ((n + 1023) / 1024);
    endfunction

    logic            wl_wait, wl_ready, w_we;
    logic [6:0]      wl_layer;
    logic [19:0]     wl_base;
    logic [WM_AW-1:0] w_waddr, wl_off;
    logic [WBITS-1:0] w_wdata;

    nn_accel #(
        .P(WB), .W_AW(WM_AW), .A_AW(A_AW), .B_AW(NET_P_AW),
        .W_DEPTH(WM_WORDS), .BUFA_DEPTH(NET_A_WORDS), .BUFB_DEPTH(NET_B_WORDS),
        .BUFC_DEPTH(NET_C_WORDS), .BUFD_DEPTH(NET_D_WORDS), .B_DEPTH(NET_P_WORDS), .L_DEPTH(N_LAYERS),
        .W_EXT(SDRAM),
        .BUF_SPLIT({split(NET_D_WORDS), split(NET_C_WORDS), split(NET_B_WORDS),
                    split(NET_A_WORDS)}),
        .W_FILE(SDRAM ? "" : NET_WEIGHTS_FILE),
        .B_FILE(NET_PARAMS_FILE),
        .BUFA_FILE(NET_BUFA_FILE), .BUFB_FILE(NET_BUFB_FILE),
        .BUFC_FILE(NET_BUFC_FILE), .BUFD_FILE(NET_BUFD_FILE),
        .ACT_TABLES(NET_ACT_TABLES), .ACT_FILE(NET_ACT_FILE)
    ) u_accel (
        .clk, .rst_n, .cfg_we, .cfg_addr, .cfg_data, .in_we, .in_addr, .in_data,
        .wl_wait, .wl_layer, .wl_base, .wl_ready, .wl_off, .wl_have(20'hFFFFF), .wl_free(),
        .w_we, .w_waddr, .w_wdata, .ld_sel(3'd0),
        .start, .tok_pos(tpos), .num_layers(7'(N_LAYERS)), .busy, .done, .class_idx,
        .logit_valid, .logit_idx, .logit_data
    );

    // ----------------------------------------------------------- SDRAM
    logic        sd_req_valid, sd_req_ready, sd_req_we, sd_rd_valid, sd_init_done;
    logic [20:0] sd_req_addr;
    logic [31:0] sd_req_wdata, sd_rd_data;

    // weight upload ('W'): 32-bit words assembled from the UART, one pending
    logic        up_mode;       // the sequencer is receiving weights
    logic        up_pend;
    logic [20:0] up_addr;
    logic [31:0] up_data;

    // Weight prefetch (SDRAM = 1). The weight memory is a ring of RING_WORDS
    // words. The fetcher streams the layers' segments (wseg.hex) from SDRAM
    // into it one after another, cycling through the layers without regard
    // to runs, as far ahead as the ring has room: it may not overwrite the
    // layer the accelerator is running (from free_cnt on). When the
    // accelerator asks for a layer it gets wl_ready as soon as all of that
    // layer's words are in, at once if they already are. The fetcher and the
    // accelerator both start at layer 0, after reset and after a 'W' upload,
    // and both go through every layer of every run in order, so they agree
    // on which layer comes next. Counts are in memory words; the counters
    // only ever differ by at most the ring's size, so they may wrap.
    localparam int CW = 24;
    logic [6:0]  pf_layer;          // layer whose segment is being fetched
    logic [19:0] pf_k;              // its next word
    logic [PB-1:0] pf_part;         // that word's next 32-bit part
    logic        pf_hi;             // ... is its last
    logic [CW-1:0] pf_cnt;          // words requested (all parts)
    logic [CW-1:0] wr_cnt;          // words written into the ring
    logic [CW-1:0] cons_cnt;        // first word of the next layer to hand over
    logic [CW-1:0] free_cnt;        // first word of the layer running now
    logic [WM_AW-1:0] wr_ra, cons_ra;   // the same two as ring addresses
    logic [WM_AW:0]   wr_next, cons_sum;
    logic [PB-1:0] rd_part;         // part of the word arriving next
    logic [WBITS-33:0] rd_lo;       // its parts so far
    logic [39:0] pf_seg, cons_seg;  // {first word, word count}
    logic        pf_word, pf_room, pf_valid;
    assign pf_seg   = wseg_rom[pf_layer[5:0]];
    assign cons_seg = wseg_rom[wl_layer[5:0]];
    assign pf_word  = pf_k != pf_seg[19:0];
    assign pf_hi    = &pf_part;
    assign pf_room  = pf_hi || (pf_cnt - free_cnt) < CW'(WM_WORDS);
    assign pf_valid = SDRAM && sd_init_done && !up_mode && pf_word && pf_room;
    assign wr_next  = (WM_AW+1)'(wr_ra) + 1'b1;
    assign cons_sum = (WM_AW+1)'(cons_ra) + (WM_AW+1)'(cons_seg[19:0]);

    assign sd_req_valid = up_mode ? up_pend : pf_valid;
    assign sd_req_we    = up_mode;
    assign sd_req_addr  = up_mode ? up_addr : 21'({pf_seg[39:20] + pf_k, pf_part});
    assign sd_req_wdata = up_data;

    generate if (SDRAM) begin : g_sdram
        sdram #(.INIT_WAIT(SDRAM_INIT), .REFRESH_INT(CLK_HZ / 1_000_000 * 14)) u_sdram (
            .clk, .rst_n, .rd_lat(4'(SDRAM_RD_LAT)),
            .req_valid(sd_req_valid), .req_ready(sd_req_ready), .req_we(sd_req_we),
            .req_addr(sd_req_addr), .req_wdata(sd_req_wdata),
            .rd_valid(sd_rd_valid), .rd_data(sd_rd_data), .init_done(sd_init_done),
            .sdram_clk(O_sdram_clk), .sdram_cke(O_sdram_cke), .sdram_cs_n(O_sdram_cs_n),
            .sdram_ras_n(O_sdram_ras_n), .sdram_cas_n(O_sdram_cas_n),
            .sdram_we_n(O_sdram_wen_n), .sdram_addr(O_sdram_addr), .sdram_ba(O_sdram_ba),
            .sdram_dqm(O_sdram_dqm), .sdram_dq(IO_sdram_dq));
    end else begin : g_no_sdram
        // leave the SDRAM deselected
        assign sd_req_ready = 1'b0;
        assign sd_rd_valid  = 1'b0;
        assign sd_rd_data   = '0;
        assign sd_init_done = 1'b0;
        assign O_sdram_clk = 1'b0;   assign O_sdram_cke = 1'b0;
        assign O_sdram_cs_n = 1'b1;  assign O_sdram_ras_n = 1'b1;
        assign O_sdram_cas_n = 1'b1; assign O_sdram_wen_n = 1'b1;
        assign O_sdram_dqm = 4'hf;   assign O_sdram_addr = '0;
        assign O_sdram_ba = '0;
        assign IO_sdram_dq = 32'bz;
    end endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pf_layer <= '0;  pf_k   <= '0;  pf_part  <= '0;    pf_cnt   <= '0;
            wr_cnt   <= '0;  wr_ra  <= '0;  cons_cnt <= '0;    cons_ra  <= '0;
            free_cnt <= '0;  rd_part <= '0; rd_lo   <= '0;
            wl_ready <= 1'b0;
            wl_off   <= '0;
            w_we     <= 1'b0;
            w_waddr  <= '0;
            w_wdata  <= '0;
        end else if (up_mode) begin
            // new weights: start again from layer 0 (no read is in flight,
            // and the accelerator is idle)
            pf_layer <= '0;  pf_k   <= '0;  pf_part  <= '0;    pf_cnt   <= '0;
            wr_cnt   <= '0;  wr_ra  <= '0;  cons_cnt <= '0;    cons_ra  <= '0;
            free_cnt <= '0;  rd_part <= '0;
            wl_ready <= 1'b0;
            w_we     <= 1'b0;
        end else begin
            wl_ready <= 1'b0;
            w_we     <= 1'b0;
            // request: PARTS 32-bit reads per word, low part first
            if (SDRAM && !pf_word) begin
                pf_layer <= (pf_layer == 7'(N_LAYERS - 1)) ? '0 : pf_layer + 1'b1;
                pf_k     <= '0;
            end else if (pf_valid && sd_req_ready) begin
                pf_part <= pf_part + 1'b1;
                if (pf_hi) begin
                    pf_k   <= pf_k + 1'b1;
                    pf_cnt <= pf_cnt + 1'b1;
                end
            end
            // data, in the order requested
            if (sd_rd_valid) begin
                rd_part <= rd_part + 1'b1;
                if (!(&rd_part)) begin
                    rd_lo <= (WBITS-32)'({sd_rd_data, rd_lo} >> 32);
                end else begin
                    w_we    <= 1'b1;
                    w_waddr <= wr_ra;
                    w_wdata <= {sd_rd_data, rd_lo};
                    wr_ra   <= (wr_next == (WM_AW+1)'(WM_WORDS)) ? '0 : WM_AW'(wr_next);
                    wr_cnt  <= wr_cnt + 1'b1;
                end
            end
            // hand a layer over: the one before it has drained
            if (SDRAM && wl_wait && !wl_ready) begin
                free_cnt <= cons_cnt;
                if ((wr_cnt - cons_cnt) >= CW'(cons_seg[19:0])) begin
                    wl_ready <= 1'b1;
                    wl_off   <= cons_ra;
                    cons_cnt <= cons_cnt + CW'(cons_seg[19:0]);
                    cons_ra  <= (cons_sum >= (WM_AW+1)'(WM_WORDS))
                              ? WM_AW'(cons_sum - (WM_AW+1)'(WM_WORDS)) : WM_AW'(cons_sum);
                end
            end
        end
    end

    // logits of the latest run, for the UART reply
    localparam int LG_AW = N_OUT > 1 ? $clog2(N_OUT) : 1;
    logic [31:0] logit_mem [0:N_OUT-1];
    always_ff @(posedge clk) if (logit_valid) logit_mem[logit_idx[LG_AW-1:0]] <= logit_data;

    // busy cycles of the latest run, measured the way tb_nn_accel does, and
    // those of them spent loading a layer's weights from SDRAM (the
    // accelerator waits in S_WWAIT meanwhile)
    logic [31:0] run_cycles, load_cycles;
    logic [31:0] qword;        // 'C' / 'H' / 'L' reply
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run_cycles  <= '0;
            load_cycles <= '0;
        end else if (start) begin
            run_cycles  <= '0;
            load_cycles <= '0;
        end else if (busy) begin
            run_cycles  <= run_cycles + 1'b1;
            if (wl_wait) load_cycles <= load_cycles + 1'b1;
        end
    end

    // ------------------------------------------------------- sequencer
    typedef enum logic [3:0] {
        T_CFG, T_IMG, T_START, T_WAIT, T_REPLY, T_IDLE, T_RX, T_PONG, T_CYC,
        T_WRX, T_WACK, T_TRX
`ifdef HDMI
        , T_FRX, T_MRX
`endif
    } tstate_t;
    tstate_t     tstate;
    logic [11:0] cnt;          // layer index, then input word index
    logic [WBITS-1:0] pixel;   // synchronous ROM read
    logic        pixel_v;
    logic [A_AW-1:0] pixel_addr;
    logic [7:0]  result;
    logic        have_result;
    logic        from_uart;    // the run in progress was requested over UART

    // UART image reception: bytes are shifted into a word, LSB first
    logic [WBITS-1:0] wsh;
    logic [3:0]      bcnt;
    logic            uw_we;
    logic [A_AW-1:0] uw_addr;
    logic [WBITS-1:0] uw_data;
    logic [$clog2(RX_TIMEOUT+1)-1:0] tcnt;

    // weight upload: bytes shifted into a 32-bit word, LSB first
    localparam int UP_WORDS = PARTS * NET_W_WORDS; // 32-bit SDRAM words
    logic [1:0]  ubcnt;
    logic [20:0] up_next;                          // next word to assemble
    assign up_mode = (tstate == T_WRX) || (tstate == T_WACK);

`ifdef HDMI
    // the monitor's frame buffer and mode
    logic        fb_we;
    logic [14:0] fb_wa, fb_n;      // fb_n: bytes of the frame received
    logic [7:0]  fb_wd;
    logic [1:0]  vmode;
`endif

    // UART reply: byte 0 is the class, then N_OUT little-endian int32
    localparam int REPLY_LEN = 1 + 4 * N_OUT;
    localparam int RC_W = $clog2(REPLY_LEN + 1);   // at least LG_AW + 2
    logic [RC_W-1:0] rcnt;
    logic [RC_W-1:0] ridx;
    logic [31:0] rword;
    logic [7:0]  rbyte;
    assign ridx  = rcnt - 1'b1;
    // read a cycle late, so that the memory can be block RAM (a diffusion
    // model has 1,024 logits); a byte is sent at least two cycles after rcnt
    // moves (tx_valid is high in between)
    always_ff @(posedge clk) rword <= logit_mem[ridx[LG_AW+1:2]];
    always_comb begin
        case (ridx[1:0])
            2'd0:    rbyte = rword[7:0];
            2'd1:    rbyte = rword[15:8];
            2'd2:    rbyte = rword[23:16];
            default: rbyte = rword[31:24];
        endcase
        if (rcnt == '0) rbyte = result;
    end

    localparam int IMG_AW = IN_WORDS > 1 ? $clog2(IN_WORDS) : 1;
    always_ff @(posedge clk) pixel <= img_rom[IMG_DEPTH > 1 ? cnt[IMG_AW-1:0] : '0];

    assign cfg_data = cfg_rom[cnt[5:0]];
    assign cfg_addr = cnt[5:0];
    assign cfg_we   = (tstate == T_CFG);
    assign in_we    = pixel_v | uw_we;
    assign in_addr  = uw_we ? uw_addr : pixel_addr;
    assign in_data  = uw_we ? uw_data : pixel;
    assign start    = (tstate == T_START);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tstate      <= T_CFG;
            cnt         <= '0;
            pixel_v     <= 1'b0;
            pixel_addr  <= '0;
            result      <= '0;
            tpos        <= '0;
            have_result <= 1'b0;
            from_uart   <= 1'b0;
            wsh         <= '0;
            bcnt        <= '0;
            uw_we       <= 1'b0;
            uw_addr     <= '0;
            uw_data     <= '0;
            tcnt        <= '0;
            rcnt        <= '0;
            qword       <= '0;
            tx_valid    <= 1'b0;
            tx_data     <= '0;
            ubcnt       <= '0;
            up_next     <= '0;
            up_pend     <= 1'b0;
            up_addr     <= '0;
            up_data     <= '0;
`ifdef HDMI
            fb_we       <= 1'b0;
            fb_wa       <= '0;
            fb_wd       <= '0;
            fb_n        <= '0;
            vmode       <= '0;
`endif
        end else begin
`ifdef HDMI
            fb_we      <= 1'b0;
`endif
            pixel_v    <= (tstate == T_IMG);
            pixel_addr <= cnt[A_AW-1:0];
            uw_we      <= 1'b0;
            tx_valid   <= 1'b0;

            case (tstate)
                T_CFG: begin
                    if (cnt == 12'(N_LAYERS - 1)) begin
                        cnt    <= '0;
                        // no demo until the host has sent the weights
                        if (SDRAM) tstate <= T_IDLE;
                        else       tstate <= T_IMG;
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end

                T_IMG: begin
                    if (cnt == 12'(IN_WORDS - 1)) begin
                        cnt    <= '0;
                        tstate <= T_START;
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end

                // the last input word (from ROM or UART) is written during
                // T_START, before the accelerator reads it
                T_START: tstate <= T_WAIT;

                T_WAIT: if (done) begin
                    result      <= class_idx[7:0];
                    have_result <= 1'b1;
                    rcnt        <= '0;
                    if (from_uart) tstate <= T_REPLY;
                    else           tstate <= T_IDLE;
                end

                T_REPLY: if (tx_ready && !tx_valid) begin
                    tx_data  <= rbyte;
                    tx_valid <= 1'b1;
                    rcnt     <= rcnt + 1'b1;
                    if (rcnt == ($bits(rcnt))'(REPLY_LEN - 1)) tstate <= T_IDLE;
                end

                T_IDLE: begin
                    if (rerun && !flash_ok) begin
                        have_result <= 1'b0;
                        from_uart   <= 1'b0;
                        tpos        <= '0;               // the demo image
                        cnt         <= '0;
                        tstate      <= T_CFG;
                    end else if (rx_valid && rx_data == "P") begin
                        tstate <= T_PONG;
                    end else if (rx_valid && rx_data == "C") begin
                        rcnt   <= '0;
                        qword  <= run_cycles;
                        tstate <= T_CYC;
                    end else if (rx_valid && rx_data == "H") begin
                        rcnt   <= '0;
                        qword  <= 32'(CLK_HZ);
                        tstate <= T_CYC;
                    end else if (rx_valid && rx_data == "L") begin
                        rcnt   <= '0;
                        qword  <= load_cycles;
                        tstate <= T_CYC;
                    end else if (rx_valid && rx_data == "T") begin
                        bcnt   <= '0;
                        tcnt   <= '0;
                        tstate <= T_TRX;
                    end else if (SDRAM && sd_init_done && rx_valid && rx_data == "W") begin
                        ubcnt   <= '0;
                        up_next <= '0;
                        up_pend <= 1'b0;
                        tcnt    <= '0;
                        tstate  <= T_WRX;
`ifdef HDMI
                    end else if (HDMI_EN && rx_valid && rx_data == "F") begin
                        fb_n   <= '0;
                        tcnt   <= '0;
                        tstate <= T_FRX;
                    end else if (HDMI_EN && rx_valid && rx_data == "M") begin
                        tcnt   <= '0;
                        tstate <= T_MRX;
`endif
                    end else if (rx_valid && rx_data == "I") begin
                        have_result <= 1'b0;
                        from_uart   <= 1'b1;
                        cnt         <= '0;
                        bcnt        <= '0;
                        tcnt        <= '0;
                        tstate      <= T_RX;
                    end
                end

                T_RX: begin
                    tcnt <= tcnt + 1'b1;
                    if (rx_valid) begin
                        tcnt <= '0;
                        wsh  <= {rx_data, wsh[WBITS-1:8]};
                        bcnt <= bcnt + 4'd1;
                        if (bcnt == 4'(WB - 1)) begin
                            bcnt    <= '0;
                            uw_we   <= 1'b1;
                            uw_addr <= cnt[A_AW-1:0];
                            uw_data <= {rx_data, wsh[WBITS-1:8]};
                            cnt     <= cnt + 1'b1;
                            if (cnt == 12'(IN_WORDS - 1)) tstate <= T_START;
                        end
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        tstate <= T_IDLE;                // stalled: drop the command
                    end
                end

                // tok_pos: two bytes, low first
                T_TRX: begin
                    tcnt <= tcnt + 1'b1;
                    if (rx_valid) begin
                        tcnt <= '0;
                        bcnt <= bcnt + 4'd1;
                        if (bcnt == 4'd0) begin
                            wsh[7:0] <= rx_data;
                        end else begin
                            tpos   <= {rx_data[3:0], wsh[7:0]};
                            tstate <= T_PONG;
                        end
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        tstate <= T_IDLE;                // stalled: drop the command
                    end
                end

`ifdef HDMI
                // a frame for the monitor, a byte a pixel
                T_FRX: begin
                    tcnt <= tcnt + 1'b1;
                    if (rx_valid) begin
                        tcnt  <= '0;
                        fb_we <= 1'b1;
                        fb_wa <= fb_n;
                        fb_wd <= rx_data;
                        fb_n  <= fb_n + 1'b1;
                        if (fb_n == 15'(FB_N - 1)) tstate <= T_PONG;
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        tstate <= T_IDLE;                // stalled: drop the command
                    end
                end

                T_MRX: begin
                    tcnt <= tcnt + 1'b1;
                    if (rx_valid) begin
                        vmode  <= rx_data[1:0];
                        tstate <= T_PONG;
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        tstate <= T_IDLE;                // stalled: drop the command
                    end
                end
`endif

                T_PONG: if (tx_ready && !tx_valid) begin
                    tx_data  <= "K";
                    tx_valid <= 1'b1;
                    tstate   <= T_IDLE;
                end

                // A word is written while the next four bytes arrive (a
                // write takes about ten cycles, four bytes 360 at 3 Mbaud).
                T_WRX: begin
                    tcnt <= tcnt + 1'b1;
                    if (up_pend && sd_req_ready) begin
                        up_pend <= 1'b0;
                        if (up_addr == 21'(UP_WORDS - 1)) tstate <= T_WACK;
                    end
                    if (rx_valid) begin
                        tcnt    <= '0;
                        up_data <= {rx_data, up_data[31:8]};
                        ubcnt   <= ubcnt + 2'd1;
                        if (ubcnt == 2'd3) begin
                            up_pend <= 1'b1;
                            up_addr <= up_next;
                            up_next <= up_next + 1'b1;
                        end
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        up_pend <= 1'b0;
                        tstate  <= T_IDLE;               // stalled: drop the command
                    end
                end

                T_WACK: if (tx_ready && !tx_valid) begin
                    tx_data  <= "K";
                    tx_valid <= 1'b1;
                    tstate   <= T_IDLE;
                end

                T_CYC: if (tx_ready && !tx_valid) begin
                    case (rcnt[1:0])
                        2'd0:    tx_data <= qword[7:0];
                        2'd1:    tx_data <= qword[15:8];
                        2'd2:    tx_data <= qword[23:16];
                        default: tx_data <= qword[31:24];
                    endcase
                    tx_valid <= 1'b1;
                    rcnt     <= rcnt + 1'b1;
                    if (rcnt == ($bits(rcnt))'(3)) tstate <= T_IDLE;
                end

                default: tstate <= T_CFG;
            endcase
        end
    end

    // ------------------------------------------------------------ HDMI
`ifdef HDMI
    logic       pclk, prst_n;
    logic [9:0] tmds_b, tmds_g, tmds_r;
    hdmi_video u_video (
        .wclk(clk), .fb_we, .fb_wa, .fb_wd, .mode(vmode),
        .pclk, .prst_n, .frame_tick(), .tmds_b, .tmds_g, .tmds_r);
    hdmi_phy u_phy (
        .clk_27m, .rst_n, .pclk, .prst_n, .locked(),
        .tmds_b, .tmds_g, .tmds_r, .tmds_clk_p, .tmds_clk_n, .tmds_d_p, .tmds_d_n);
`endif

    // ---------------------------------------------------- flash player
    logic        f_start, f_stop, f_valid, f_busy;
    logic [7:0]  f_data, f_cmd;
    logic [23:0] f_addr;

    typedef enum logic [2:0] {L_WAIT, L_HDR, L_CHECK, L_IDLE, L_CMD, L_DATA, L_BUSY, L_OFF} lstate_t;
    lstate_t     lstate;
    logic [127:0] hdr;
    logic [4:0]  hcnt;
    logic [31:0] h_wwords;
    logic [15:0] h_inwords, h_nimg;
    logic [15:0] img;              // image being or last played
    logic [23:0] img_base;         // flash address of image 0
    logic [23:0] fr_addr;
    logic [23:0] fr_left;          // bytes of the frame still to forward
    logic [7:0]  fr_cmd;
    logic        fr_weights;       // the frame is the weights
    logic        next_req;         // a press is waiting

    localparam int IMG_BYTES = WB * IN_WORDS;
    localparam int W_BYTES   = WB * NET_W_WORDS;
    logic [31:0] h_lanes;
    assign {h_lanes, h_nimg, h_inwords, h_wwords} = hdr[127:32];
    assign playing = lstate == L_CMD || lstate == L_DATA || pl_valid;

    generate if (FLASH) begin : g_flash
        spi_flash #(.HALF(2)) u_flash (
            .clk, .rst_n, .start(f_start), .cmd(8'h03), .with_addr(1'b1),
            .addr(f_addr), .stop(f_stop), .data(f_data), .valid(f_valid), .busy(f_busy),
            .spi_cs_n(flash_cs_n), .spi_sck(flash_sck), .spi_mosi(flash_mosi),
            .spi_miso(flash_miso));
    end else begin : g_no_flash
        assign flash_cs_n = 1'b1;
        assign flash_sck  = 1'b0;
        assign flash_mosi = 1'b0;
        assign f_data  = '0;
        assign f_valid = 1'b0;
        assign f_busy  = 1'b0;
    end endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lstate     <= L_WAIT;
            hdr        <= '0;
            hcnt       <= '0;
            img        <= '0;
            img_base   <= '0;
            fr_addr    <= '0;
            fr_left    <= '0;
            fr_cmd     <= '0;
            fr_weights <= 1'b0;
            next_req   <= 1'b0;
            flash_ok   <= 1'b0;
            f_start    <= 1'b0;
            f_stop     <= 1'b0;
            f_addr     <= '0;
            pl_valid   <= 1'b0;
            pl_data    <= '0;
        end else begin
            f_start  <= 1'b0;
            f_stop   <= 1'b0;
            pl_valid <= 1'b0;
            // a press, or 'N' over the UART, which does the same
            if (press || (flash_ok && !playing && tstate == T_IDLE && rx_valid && rx_data == "N"))
                next_req <= 1'b1;
            case (lstate)
                // after the power-on run (and the SDRAM's start-up), read the header
                L_WAIT: if (!FLASH) begin
                    lstate <= L_OFF;
                end else if (tstate == T_IDLE && (!SDRAM || sd_init_done) && !f_busy) begin
                    f_addr  <= 24'(FLASH_BASE);
                    f_start <= 1'b1;
                    hcnt    <= '0;
                    lstate  <= L_HDR;
                end
                L_HDR: if (f_valid) begin
                    hdr  <= {f_data, hdr[127:8]};
                    hcnt <= hcnt + 5'd1;
                    if (hcnt == 5'd15) begin
                        f_stop <= 1'b1;
                        lstate <= L_CHECK;
                    end
                end
                L_CHECK: begin
                    img_base <= 24'(FLASH_BASE + 16) + 24'(W_BYTES);
                    if (hdr[31:0] == "FNPS" && h_wwords == 32'(NET_W_WORDS)
                        && h_inwords == 16'(IN_WORDS) && h_nimg != '0
                        && (h_lanes == 32'(WB) || (h_lanes == '0 && WB == 8))) begin
                        flash_ok <= 1'b1;
                        if (SDRAM) begin
                            fr_cmd     <= "W";
                            fr_addr    <= 24'(FLASH_BASE + 16);
                            fr_left    <= 24'(W_BYTES);
                            fr_weights <= 1'b1;
                        end else begin
                            fr_cmd     <= "I";
                            fr_addr    <= 24'(FLASH_BASE + 16) + 24'(W_BYTES);
                            fr_left    <= 24'(IMG_BYTES);
                            fr_weights <= 1'b0;
                        end
                        lstate <= L_CMD;
                    end else begin
                        lstate <= L_OFF;
                    end
                end
                // a press: the next image, wrapping
                L_IDLE: if (next_req && tstate == T_IDLE) begin
                    next_req <= 1'b0;
                    if (img + 16'd1 == h_nimg) begin
                        img     <= '0;
                        fr_addr <= img_base;
                    end else begin
                        img     <= img + 16'd1;
                        fr_addr <= fr_addr + 24'(IMG_BYTES);
                    end
                    fr_cmd     <= "I";
                    fr_left    <= 24'(IMG_BYTES);
                    fr_weights <= 1'b0;
                    lstate     <= L_CMD;
                end
                // the command byte, then the frame's bytes as the flash delivers them
                L_CMD: if (tstate == T_IDLE && !f_busy) begin
                    pl_valid <= 1'b1;
                    pl_data  <= fr_cmd;
                    f_addr   <= fr_addr;
                    f_start  <= 1'b1;
                    lstate   <= L_DATA;
                end
                L_DATA: if (f_valid) begin
                    pl_valid <= 1'b1;
                    pl_data  <= f_data;
                    fr_left  <= fr_left - 24'd1;
                    if (fr_left == 24'd1) begin
                        f_stop <= 1'b1;
                        lstate <= L_BUSY;
                    end
                end
                // until the sequencer has finished with the frame
                L_BUSY: if (tstate == T_IDLE && !pl_valid) begin
                    if (fr_weights) begin
                        fr_cmd     <= "I";
                        fr_addr    <= img_base;
                        fr_left    <= 24'(IMG_BYTES);
                        fr_weights <= 1'b0;
                        img        <= '0;
                        lstate     <= L_CMD;
                    end else begin
                        lstate <= L_IDLE;
                    end
                end
                default: ;                    // L_OFF: UART only
            endcase
        end
    end

    assign led = ~{have_result, busy, result[3:0]};
endmodule
