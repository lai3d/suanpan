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
// LEDs are active low:
//   led[3:0]  predicted class, binary
//   led[4]    lit while running
//   led[5]    lit when a result is being shown
//
// UART (8N1, through the board's USB bridge). Commands are accepted only
// while idle, one at a time:
//   'P'                         -> 'K'                       (ping)
//   'I' + NET_IN_WORDS*8 bytes  -> class (1 byte) + NET_N_OUT logits
//         input words, each 8 bytes little-endian;   logits are int32,
//         i.e. the image in buffer A's layout        little-endian
//   'C'                         -> uint32, little-endian: clock cycles the
//                                  accelerator was busy in the latest run
//   'H'                         -> uint32, little-endian: the clock, in Hz
//   'W' + NET_W_WORDS*8 bytes   -> 'K'                       (SDRAM = 1 only)
//         the weights, in weights.hex order, 8 bytes little-endian each
// If an image stalls for RX_TIMEOUT cycles the command is dropped, so a lost
// byte cannot leave the receiver out of step for good.
//
// SDRAM = 1 keeps the weights in the board's SDRAM instead of block RAM, for
// networks whose weights do not fit on chip. The accelerator then holds one
// layer's weights at a time (NET_WC_WORDS) and, before each layer, the
// wrapper copies that layer's segment (wseg.hex) from SDRAM. The SDRAM is
// empty at power-up, so the host sends the weights with 'W' first; until
// then there is no demo run, and the button does nothing. 'W' is ignored
// until the SDRAM has finished its power-up sequence (about 0.6 ms). Each 64-bit
// weight word occupies two 32-bit SDRAM words, low half first.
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
    parameter int SDRAM_INIT   = CLK_HZ / 2500,     // SDRAM power-up wait: 400 us
    parameter int SDRAM_RD_LAT = CLK_HZ > 40_000_000 ? 5 : 4  // half cycles, see sdram.sv
) (
    input  logic       clk_27m,       // crystal
    input  logic       btn,           // S1
    input  logic       uart_rx,
    output logic       uart_tx,
    output logic [5:0] led,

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
    localparam int N_LAYERS = NET_LAYERS;
    localparam int IN_WORDS = NET_IN_WORDS;
    localparam int N_OUT    = NET_N_OUT;
    localparam int A_AW     = NET_A_AW;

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
    // does not depend on the button's polarity.
    logic [2:0]  btn_sync;
    logic [18:0] btn_cnt;
    logic        btn_state, rerun;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            btn_sync  <= '0;
            btn_cnt   <= '0;
            btn_state <= 1'b0;
            rerun     <= 1'b0;
        end else begin
            btn_sync <= {btn_sync[1:0], btn};
            rerun    <= 1'b0;
            if (btn_sync[2] == btn_state) begin
                btn_cnt <= '0;
            end else begin
                btn_cnt <= btn_cnt + 1'b1;
                if (&btn_cnt) begin          // stable for ~10 ms at 54 MHz
                    btn_state <= btn_sync[2];
                    rerun     <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------ UART
    logic [7:0] rx_data, tx_data;
    logic       rx_valid, tx_valid, tx_ready;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk, .rst_n, .rx(uart_rx), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk, .rst_n, .data(tx_data), .valid(tx_valid), .ready(tx_ready), .tx(uart_tx));

    // ------------------------------------------------------------ ROMs
    // With the weights in SDRAM there is no demo, so no demo image either.
    localparam int IMG_DEPTH = SDRAM ? 1 : IN_WORDS;
    logic [207:0] cfg_rom  [0:15];
    logic [63:0]  img_rom  [0:IMG_DEPTH-1];
    logic [39:0]  wseg_rom [0:15];     // {first word, word count} per layer
    initial begin
        $readmemh(NET_CFG_FILE, cfg_rom);
        if (!SDRAM) $readmemh(NET_DEMO_IMAGE_FILE, img_rom);
        $readmemh(NET_WSEG_FILE, wseg_rom);
    end

    // ----------------------------------------------------- accelerator
    logic         cfg_we, in_we, start, busy, done, logit_valid;
    logic [3:0]   cfg_addr;
    logic [207:0] cfg_data;
    logic [A_AW-1:0] in_addr;
    logic [63:0]  in_data;
    logic [7:0]   class_idx, logit_idx;
    logic signed [31:0] logit_data;

    // on-chip weight memory: the whole network, or one layer's worth
    localparam int WM_AW    = SDRAM ? NET_WC_AW    : NET_W_AW;
    localparam int WM_WORDS = SDRAM ? NET_WC_WORDS : NET_W_WORDS;

    logic            wl_wait, wl_ready, w_we;
    logic [4:0]      wl_layer;
    logic [19:0]     wl_base;
    logic [WM_AW-1:0] w_waddr;
    logic [63:0]     w_wdata;

    nn_accel #(
        .W_AW(WM_AW), .A_AW(A_AW), .B_AW(NET_P_AW),
        .W_DEPTH(WM_WORDS), .BUFA_DEPTH(NET_A_WORDS), .BUFB_DEPTH(NET_B_WORDS),
        .BUFC_DEPTH(NET_C_WORDS), .B_DEPTH(NET_P_WORDS),
        .W_EXT(SDRAM),
        .W_FILE(SDRAM ? "" : NET_WEIGHTS_FILE),
        .B_FILE(NET_PARAMS_FILE)
    ) u_accel (
        .clk, .rst_n, .cfg_we, .cfg_addr, .cfg_data, .in_we, .in_addr, .in_data,
        .wl_wait, .wl_layer, .wl_base, .wl_ready, .w_we, .w_waddr, .w_wdata,
        .start, .num_layers(5'(N_LAYERS)), .busy, .done, .class_idx,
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

    // layer loading: two SDRAM reads per weight word, low half first
    logic        ld_run;
    logic [20:0] ld_issue, ld_got, ld_total;
    logic [20:0] ld_base2;
    logic [31:0] ld_lo;

    assign sd_req_valid = up_mode ? up_pend : (ld_run && ld_issue != ld_total);
    assign sd_req_we    = up_mode;
    assign sd_req_addr  = up_mode ? up_addr : ld_base2 + ld_issue;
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
            ld_run   <= 1'b0;
            ld_issue <= '0;
            ld_got   <= '0;
            ld_total <= '0;
            ld_base2 <= '0;
            ld_lo    <= '0;
            wl_ready <= 1'b0;
            w_we     <= 1'b0;
            w_waddr  <= '0;
            w_wdata  <= '0;
        end else begin
            wl_ready <= 1'b0;
            w_we     <= 1'b0;
            if (!ld_run) begin
                if (SDRAM && wl_wait && !wl_ready) begin
                    ld_run   <= 1'b1;
                    ld_issue <= '0;
                    ld_got   <= '0;
                    ld_total <= {wseg_rom[wl_layer[3:0]][19:0], 1'b0};
                    ld_base2 <= {wl_base[19:0], 1'b0};
                end
            end else begin
                if (!up_mode && sd_req_valid && sd_req_ready) ld_issue <= ld_issue + 1'b1;
                if (sd_rd_valid) begin
                    ld_got <= ld_got + 1'b1;
                    if (!ld_got[0]) begin
                        ld_lo <= sd_rd_data;
                    end else begin
                        w_we    <= 1'b1;
                        w_waddr <= ld_got[WM_AW:1];
                        w_wdata <= {sd_rd_data, ld_lo};
                    end
                end
                if (ld_got == ld_total) begin
                    ld_run   <= 1'b0;
                    wl_ready <= 1'b1;
                end
            end
        end
    end

    // logits of the latest run, for the UART reply
    logic [31:0] logit_mem [0:15];
    always_ff @(posedge clk) if (logit_valid) logit_mem[logit_idx[3:0]] <= logit_data;

    // busy cycles of the latest run, measured the way tb_nn_accel does
    logic [31:0] run_cycles;
    logic [31:0] qword;        // 'C' / 'H' reply
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)     run_cycles <= '0;
        else if (start) run_cycles <= '0;
        else if (busy)  run_cycles <= run_cycles + 1'b1;
    end

    // ------------------------------------------------------- sequencer
    typedef enum logic [3:0] {
        T_CFG, T_IMG, T_START, T_WAIT, T_REPLY, T_IDLE, T_RX, T_PONG, T_CYC,
        T_WRX, T_WACK
    } tstate_t;
    tstate_t     tstate;
    logic [11:0] cnt;          // layer index, then input word index
    logic [63:0] pixel;        // synchronous ROM read
    logic        pixel_v;
    logic [A_AW-1:0] pixel_addr;
    logic [3:0]  result;
    logic        have_result;
    logic        from_uart;    // the run in progress was requested over UART

    // UART image reception: bytes are shifted into a word, LSB first
    logic [63:0]     wsh;
    logic [2:0]      bcnt;
    logic            uw_we;
    logic [A_AW-1:0] uw_addr;
    logic [63:0]     uw_data;
    logic [$clog2(RX_TIMEOUT+1)-1:0] tcnt;

    // weight upload: bytes shifted into a 32-bit word, LSB first
    localparam int UP_WORDS = 2 * NET_W_WORDS;     // 32-bit SDRAM words
    logic [1:0]  ubcnt;
    logic [20:0] up_next;                          // next word to assemble
    assign up_mode = (tstate == T_WRX) || (tstate == T_WACK);

    // UART reply: byte 0 is the class, then N_OUT little-endian int32
    localparam int REPLY_LEN = 1 + 4 * N_OUT;
    logic [6:0]  rcnt;
    logic [6:0]  ridx;
    logic [31:0] rword;
    logic [7:0]  rbyte;
    assign ridx  = rcnt - 7'd1;
    assign rword = logit_mem[ridx[5:2]];
    always_comb begin
        case (ridx[1:0])
            2'd0:    rbyte = rword[7:0];
            2'd1:    rbyte = rword[15:8];
            2'd2:    rbyte = rword[23:16];
            default: rbyte = rword[31:24];
        endcase
        if (rcnt == '0) rbyte = {4'd0, result};
    end

    always_ff @(posedge clk) pixel <= img_rom[cnt[$clog2(IN_WORDS)-1:0]];

    assign cfg_data = cfg_rom[cnt[3:0]];
    assign cfg_addr = cnt[3:0];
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
        end else begin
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
                    result      <= class_idx[3:0];
                    have_result <= 1'b1;
                    rcnt        <= '0;
                    if (from_uart) tstate <= T_REPLY;
                    else           tstate <= T_IDLE;
                end

                T_REPLY: if (tx_ready && !tx_valid) begin
                    tx_data  <= rbyte;
                    tx_valid <= 1'b1;
                    rcnt     <= rcnt + 7'd1;
                    if (rcnt == 7'(REPLY_LEN - 1)) tstate <= T_IDLE;
                end

                T_IDLE: begin
                    if (rerun) begin
                        have_result <= 1'b0;
                        from_uart   <= 1'b0;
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
                    end else if (SDRAM && sd_init_done && rx_valid && rx_data == "W") begin
                        ubcnt   <= '0;
                        up_next <= '0;
                        up_pend <= 1'b0;
                        tcnt    <= '0;
                        tstate  <= T_WRX;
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
                        wsh  <= {rx_data, wsh[63:8]};
                        bcnt <= bcnt + 3'd1;
                        if (bcnt == 3'd7) begin
                            uw_we   <= 1'b1;
                            uw_addr <= cnt[A_AW-1:0];
                            uw_data <= {rx_data, wsh[63:8]};
                            cnt     <= cnt + 1'b1;
                            if (cnt == 12'(IN_WORDS - 1)) tstate <= T_START;
                        end
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        tstate <= T_IDLE;                // stalled: drop the command
                    end
                end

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
                    rcnt     <= rcnt + 7'd1;
                    if (rcnt == 7'd3) tstate <= T_IDLE;
                end

                default: tstate <= T_CFG;
            endcase
        end
    end

    assign led = ~{have_result, busy, result};
endmodule
