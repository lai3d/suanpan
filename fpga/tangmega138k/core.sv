// Tang Mega 138K Pro: everything of the design that runs on the DDR3 IP's
// user clock (100 MHz): the accelerator with its weights streamed from DDR3
// (W_EXT, W_STREAM), the weight fetcher (fpga/ddr3_fetch.sv) and a UART host
// interface. Its ports are the UART, six LED signals and the user side of
// Gowin's DDR3 Memory Interface IP, so that the same module is the board's
// design (inside top.sv, with the PLL and the IP) and the simulation's (with
// tb/ddr3_model.sv in the IP's place, tb/tb_mega_core.sv). The network is
// whichever one the compiler's net_params.vh describes, at 8, 16 or 32 lanes.
//
// The DDR3 is empty at power-up, so there is no demo run: the host sends the
// weights with 'W' first. The layer table is written into the accelerator
// after reset.
//
// led (active high here; the board's are active low, top.sv inverts):
//   [3:0] predicted class, binary   [4] running   [5] a result is being shown
//
// UART (8N1), the Tang Nano 20K wrapper's protocol (fpga/tangnano20k/top.sv,
// tools/host.py), one command at a time, accepted only while idle:
//   'P'                         -> 'K'
//   'S'                         -> one byte: bit 0, the DDR3 is calibrated
//   'I' + NET_IN_WORDS*WB bytes -> class (1 byte) + NET_N_OUT int32 logits
//   'C'                         -> uint32: clock cycles the accelerator was
//                                  busy in the latest run
//   'H'                         -> uint32: the clock, in Hz
//   'L'                         -> uint32: of those cycles, the ones spent
//                                  waiting for a layer to be handed over
//                                  (with streamed weights a cycle or two a
//                                  layer: the waiting for words inside a
//                                  layer is not visible from here)
//   'T' + 2 bytes               -> 'K'   tok_pos for the following runs
//   'W' + NET_W_WORDS*WB bytes  -> 'K'   the weights, in weights.hex order;
//         'E' if a word arrived while the one before was still waiting for
//         the DDR3 (it was lost). Ignored until the DDR3 is calibrated.
// WB is the bytes in a memory word (NET_LANES); everything is little-endian.
// A command whose bytes stop coming for RX_TIMEOUT cycles is dropped.
//
// Weight word i is DDR3 word W_ORG + i (see ddr3_fetch.sv for the layout).
module mega_core #(
    parameter int CLK_HZ       = 100_000_000,
    parameter int CLKS_PER_BIT = CLK_HZ / 2_000_000,
    parameter int RX_TIMEOUT   = CLK_HZ / 8,        // 125 ms
    parameter int W_RING       = 0,       // weight ring words: 0 the largest
                                          // layer rounded up to 1,024 words,
                                          // else as given (at least what
                                          // tools/min_ring.py prints)
    parameter int W_ORG        = 0,       // DDR3 word of weight word 0
    parameter bit MEM_REG      = 1'b1     // nn_accel's: memory outputs registered
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         uart_rx,
    output logic         uart_tx,
    output logic [5:0]   led,
    // the DDR3 IP's user side
    input  logic         init_calib_complete,
    input  logic         cmd_ready,
    output logic [2:0]   cmd,
    output logic         cmd_en,
    output logic [28:0]  addr,
    input  logic         wr_data_rdy,
    output logic [255:0] wr_data,
    output logic         wr_data_en,
    output logic         wr_data_end,
    output logic [31:0]  wr_data_mask,
    input  logic [255:0] rd_data,
    input  logic         rd_data_valid
);
    `include "net_params.vh"
    localparam int WB    = NET_LANES;       // bytes in a memory word
    localparam int WBITS = 8 * WB;
    generate if (WB != 8 && WB != 16 && WB != 32) begin : g_lanes
        $error("the 138K wrapper takes networks compiled for 8, 16 or 32 lanes");
    end endgenerate
    localparam int N_LAYERS = NET_LAYERS;
    localparam int IN_WORDS = NET_IN_WORDS;
    localparam int N_OUT    = NET_N_OUT;
    localparam int A_AW     = NET_A_AW;

    localparam int RING_DEF   = (NET_WC_WORDS + 1023) / 1024 * 1024;
    localparam int RING_WORDS = W_RING == 0 ? RING_DEF : W_RING;
    localparam int RING_AW    = RING_WORDS > 1 ? $clog2(RING_WORDS) : 1;

    // ------------------------------------------------------------ UART
    logic [7:0] rx_data, tx_data;
    logic       rx_valid, tx_valid, tx_ready;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk, .rst_n, .rx(uart_rx), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk, .rst_n, .data(tx_data), .valid(tx_valid), .ready(tx_ready), .tx(uart_tx));

    // ------------------------------------------------------------ ROMs
    logic [319:0] cfg_rom  [0:N_LAYERS-1];
    logic [39:0]  wseg_rom [0:N_LAYERS-1]; // {first word, word count} per layer
    initial begin
        $readmemh(NET_CFG_FILE, cfg_rom);
        $readmemh(NET_WSEG_FILE, wseg_rom);
    end

    // ----------------------------------------------------- accelerator
    logic         cfg_we, start, busy, done, logit_valid;
    logic [11:0]  tpos;            // tok_pos, set with 'T'
    logic [5:0]   cfg_addr;
    logic [319:0] cfg_data;
    logic         uw_we;
    logic [A_AW-1:0]  uw_addr;
    logic [WBITS-1:0] uw_data;
    logic [11:0]  class_idx, logit_idx;
    logic signed [31:0] logit_data;

    logic               wl_wait, wl_ready, w_we;
    logic [6:0]         wl_layer, pf_layer;
    logic [19:0]        wl_base, wl_have, wl_free;
    logic [RING_AW-1:0] w_waddr, wl_off;
    logic [WBITS-1:0]   w_wdata;

    nn_accel #(
        .P(WB), .W_AW(RING_AW), .A_AW(A_AW), .B_AW(NET_P_AW),
        .W_DEPTH(RING_WORDS), .BUFA_DEPTH(NET_A_WORDS), .BUFB_DEPTH(NET_B_WORDS),
        .BUFC_DEPTH(NET_C_WORDS), .BUFD_DEPTH(NET_D_WORDS), .B_DEPTH(NET_P_WORDS), .L_DEPTH(N_LAYERS),
        .W_EXT(1'b1), .W_STREAM(1'b1), .MEM_REG(MEM_REG), .WR_REG(1'b1),
        .B_FILE(NET_PARAMS_FILE),
        .BUFA_FILE(NET_BUFA_FILE), .BUFB_FILE(NET_BUFB_FILE),
        .BUFC_FILE(NET_BUFC_FILE), .BUFD_FILE(NET_BUFD_FILE),
        .ACT_TABLES(NET_ACT_TABLES), .ACT_FILE(NET_ACT_FILE)
    ) u_accel (
        .clk, .rst_n, .cfg_we, .cfg_addr, .cfg_data,
        .in_we(uw_we), .in_addr(uw_addr), .in_data(uw_data),
        .wl_wait, .wl_layer, .wl_base, .wl_ready, .wl_off, .wl_have, .wl_free,
        .w_we, .w_waddr, .w_wdata, .ld_sel(3'd0),
        .start, .tok_pos(tpos), .num_layers(7'(N_LAYERS)), .busy, .done, .class_idx,
        .logit_valid, .logit_idx, .logit_data
    );

    // ------------------------------------------------- weights in DDR3
    logic             up_mode, up_valid, up_ready, up_last, up_busy;
    logic [WBITS-1:0] up_data;
    logic [39:0]      pf_seg, cons_seg;
    assign pf_seg   = wseg_rom[pf_layer[5:0]];
    assign cons_seg = wseg_rom[wl_layer[5:0]];

    ddr3_fetch #(.WBITS(WBITS), .RING_WORDS(RING_WORDS), .RING_AW(RING_AW)) u_fetch (
        .clk, .rst_n, .pf_layer, .pf_seg, .cons_len(cons_seg[19:0]),
        .n_layers(7'(N_LAYERS)), .w_org(20'(W_ORG)),
        .up_mode, .up_valid, .up_ready, .up_data, .up_last, .up_busy,
        .wl_wait, .wl_have, .wl_free, .wl_ready, .wl_off, .w_we, .w_waddr, .w_wdata,
        .init_calib_complete, .cmd_ready, .cmd, .cmd_en, .addr,
        .wr_data_rdy, .wr_data, .wr_data_en, .wr_data_end, .wr_data_mask,
        .rd_data, .rd_data_valid);

    // logits of the latest run, for the UART reply
    localparam int LG_AW = N_OUT > 1 ? $clog2(N_OUT) : 1;
    logic [31:0] logit_mem [0:N_OUT-1];
    always_ff @(posedge clk) if (logit_valid) logit_mem[logit_idx[LG_AW-1:0]] <= logit_data;

    // busy cycles of the latest run, measured the way tb_nn_accel does, and
    // those of them spent waiting for a layer to be handed over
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
        T_CFG, T_START, T_WAIT, T_REPLY, T_IDLE, T_RX, T_BYTE, T_CYC,
        T_WRX, T_WFIN, T_TRX
    } tstate_t;
    tstate_t     tstate;
    logic [11:0] cnt;          // layer index, then input word index
    logic [7:0]  result;
    logic        have_result;
    logic [7:0]  ans;          // T_BYTE's reply

    // bytes are shifted into a word, LSB first (inputs and weights)
    logic [WBITS-1:0] wsh;
    logic [5:0]       bcnt;
    logic [$clog2(RX_TIMEOUT+1)-1:0] tcnt;

    // weight upload: a word waits in up_data until the fetcher takes it,
    // which it does long before the next one is in (a word is at least 80
    // bit times; a write waits for a refresh at most)
    logic [20:0] up_cnt;       // words received
    logic        up_fail;      // the upload was given up
    logic        up_lost;      // a word arrived with one still waiting
    assign up_mode = (tstate == T_WRX) || (tstate == T_WFIN);

    // UART reply: byte 0 is the class, then N_OUT little-endian int32
    localparam int REPLY_LEN = 1 + 4 * N_OUT;
    localparam int RC_W = $clog2(REPLY_LEN + 1);   // at least LG_AW + 2
    logic [RC_W-1:0] rcnt;
    logic [RC_W-1:0] ridx;
    logic [31:0] rword;
    logic [7:0]  rbyte;
    assign ridx  = rcnt - 1'b1;
    // read a cycle late, so that the memory can be block RAM; a byte is sent
    // at least two cycles after rcnt moves (tx_valid is high in between)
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

    assign cfg_data = cfg_rom[cnt[5:0]];
    assign cfg_addr = cnt[5:0];
    assign cfg_we   = (tstate == T_CFG);
    assign start    = (tstate == T_START);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tstate      <= T_CFG;
            cnt         <= '0;
            result      <= '0;
            tpos        <= '0;
            have_result <= 1'b0;
            ans         <= '0;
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
            up_valid    <= 1'b0;
            up_data     <= '0;
            up_last     <= 1'b0;
            up_cnt      <= '0;
            up_fail     <= 1'b0;
            up_lost     <= 1'b0;
        end else begin
            uw_we    <= 1'b0;
            tx_valid <= 1'b0;

            case (tstate)
                T_CFG: begin
                    if (cnt == 12'(N_LAYERS - 1)) begin
                        cnt    <= '0;
                        tstate <= T_IDLE;
                    end else begin
                        cnt <= cnt + 1'b1;
                    end
                end

                // the last input word is written during T_START, before the
                // accelerator reads it
                T_START: tstate <= T_WAIT;

                T_WAIT: if (done) begin
                    result      <= class_idx[7:0];
                    have_result <= 1'b1;
                    rcnt        <= '0;
                    tstate      <= T_REPLY;
                end

                T_REPLY: if (tx_ready && !tx_valid) begin
                    tx_data  <= rbyte;
                    tx_valid <= 1'b1;
                    rcnt     <= rcnt + 1'b1;
                    if (rcnt == ($bits(rcnt))'(REPLY_LEN - 1)) tstate <= T_IDLE;
                end

                T_IDLE: begin
                    if (rx_valid && rx_data == "P") begin
                        ans    <= "K";
                        tstate <= T_BYTE;
                    end else if (rx_valid && rx_data == "S") begin
                        ans    <= {7'd0, init_calib_complete};
                        tstate <= T_BYTE;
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
                    end else if (init_calib_complete && rx_valid && rx_data == "W") begin
                        bcnt     <= '0;
                        tcnt     <= '0;
                        up_cnt   <= '0;
                        up_valid <= 1'b0;
                        up_fail  <= 1'b0;
                        up_lost  <= 1'b0;
                        tstate   <= T_WRX;
                    end else if (rx_valid && rx_data == "I") begin
                        have_result <= 1'b0;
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
                        bcnt <= bcnt + 6'd1;
                        if (bcnt == 6'(WB - 1)) begin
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
                        bcnt <= bcnt + 6'd1;
                        if (bcnt == 6'd0) begin
                            wsh[7:0] <= rx_data;
                        end else begin
                            tpos   <= {rx_data[3:0], wsh[7:0]};
                            ans    <= "K";
                            tstate <= T_BYTE;
                        end
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        tstate <= T_IDLE;                // stalled: drop the command
                    end
                end

                T_BYTE: if (tx_ready && !tx_valid) begin
                    tx_data  <= ans;
                    tx_valid <= 1'b1;
                    tstate   <= T_IDLE;
                end

                T_WRX: begin
                    tcnt <= tcnt + 1'b1;
                    if (up_valid && up_ready) begin
                        up_valid <= 1'b0;
                        if (up_last) tstate <= T_WFIN;
                    end
                    if (rx_valid) begin
                        tcnt <= '0;
                        wsh  <= {rx_data, wsh[WBITS-1:8]};
                        bcnt <= bcnt + 6'd1;
                        if (bcnt == 6'(WB - 1)) begin
                            bcnt     <= '0;
                            if (up_valid && !up_ready) up_lost <= 1'b1;
                            up_valid <= 1'b1;
                            up_data  <= {rx_data, wsh[WBITS-1:8]};
                            up_last  <= up_cnt == 21'(NET_W_WORDS - 1);
                            up_cnt   <= up_cnt + 1'b1;
                        end
                    end else if (tcnt == ($bits(tcnt))'(RX_TIMEOUT)) begin
                        up_valid <= 1'b0;                // stalled: drop the command
                        up_fail  <= 1'b1;
                        tstate   <= T_WFIN;
                    end
                end

                // the fetcher wants up_mode until its last write is out
                T_WFIN: if (!up_busy) begin
                    if (up_fail) begin
                        tstate <= T_IDLE;
                    end else begin
                        if (up_lost) ans <= "E";
                        else         ans <= "K";
                        tstate <= T_BYTE;
                    end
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

    assign led = {have_result, busy, result[3:0]};
endmodule
