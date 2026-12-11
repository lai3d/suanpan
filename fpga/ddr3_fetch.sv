// Weight fetcher for a DDR3 memory behind Gowin's DDR3 Memory Interface IP
// (the Tang Mega 138K Pro's DDR3: 32 data bits at 800 MT/s, a 1:4 clock
// ratio, so its user side moves one 256-bit beat per 100 MHz cycle). It does
// for nn_accel's weight ring (W_EXT = 1) what the Tang Nano 20K wrapper's
// prefetcher does from SDRAM: it streams the layers' segments (wseg.hex) into
// the ring in layer order, cycling through the network, as far ahead as the
// ring has room, never over the words of the running layer that nn_accel
// still needs. Unlike the SDRAM version it streams: nn_accel runs with
// W_STREAM = 1, a layer is handed over (wl_ready, wl_off) as soon as it is
// asked for, wl_have tells nn_accel how many of its words are in, and
// wl_free how many of them it is done with, so a layer with one output pixel
// may be longer than the ring (see nn_accel). Like the SDRAM version, it and
// the accelerator both start at layer 0 after reset and after an upload.
// Everything runs on the IP's user clock (clk_out); the accelerator is meant
// to run on the same clock.
//
// Layout in DDR3: weight word i (WBITS bits) is DDR3 word w_org + i, which
// is slot (w_org + i) % K of beat (w_org + i) / K,
// K = 256 / WBITS (4 at 8 lanes, 2 at 16, 1 at 32), low slot in the low bits;
// beat b is at IP address b * BEAT_STEP (the address counts DQ words, 32 bits
// on this board, and a beat is a burst of 8 of them).
//
// The user interface as used here, from Sipeed's DDR3 test for the board
// (the IP's instantiation template and its ddr3_test1): cmd 3'b001 reads,
// 3'b000 writes; a command is taken in a cycle with cmd_en and cmd_ready; a
// write's data goes with it (wr_data_en = wr_data_end = 1, when wr_data_rdy);
// read data come back in order, one beat a command, rd_data_valid, some
// cycles later, and cannot be held off. So reads are issued only while
// FIFO_BEATS has room for their data. This fetcher raises cmd_en only in a
// cycle where cmd_ready is high, the conservative reading of that handshake;
// tb/ddr3_model.sv checks it. The board has to confirm all of this.
//
// Upload: while up_mode is high the fetcher takes weight words from up_data,
// word 0 first, packs them into beats and writes them; reads stop, reads
// still in flight are dropped when they arrive, and the fetcher starts again
// from layer 0 when up_mode falls. up_mode must stay high until up_busy is
// low after the last word. An upload writes whole beats, so it overwrites the
// words of its first and last beat that lie outside it (zeros). w_org is
// read while up_mode is low and whenever a layer's segment is loaded, so it
// may change only for an upload, at least a cycle before up_mode rises.
module ddr3_fetch #(
    parameter int WBITS      = 64,     // accelerator word, P bytes
    parameter int RING_WORDS = 1024,   // the weight ring (nn_accel's W_DEPTH)
    parameter int RING_AW    = 10,
    parameter int FIFO_BEATS = 32,     // read beats in flight or waiting, a power of two
    parameter int BEAT_STEP  = 8       // IP address units per 256-bit beat
) (
    input  logic                clk,
    input  logic                rst_n,
    // segment table, looked up outside, combinationally: {first word, word count}
    output logic [6:0]          pf_layer,   // layer being fetched
    input  logic [39:0]         pf_seg,     // its segment
    input  logic [19:0]         cons_len,   // word count of the layer nn_accel asks for (wl_layer)
    input  logic [6:0]          n_layers,
    input  logic [19:0]         w_org,      // DDR3 word address of weight word 0
    // upload
    input  logic                up_mode,
    input  logic                up_valid,
    output logic                up_ready,
    input  logic [WBITS-1:0]    up_data,
    input  logic                up_last,
    output logic                up_busy,
    // nn_accel's weight ports
    input  logic                wl_wait,
    output logic [19:0]         wl_have,    // words of the running layer in the ring
    input  logic [19:0]         wl_free,    // words of it nn_accel is done with
    output logic                wl_ready,
    output logic [RING_AW-1:0]  wl_off,
    output logic                w_we,
    output logic [RING_AW-1:0]  w_waddr,
    output logic [WBITS-1:0]    w_wdata,
    // the DDR3 IP's user side
    input  logic                init_calib_complete,
    input  logic                cmd_ready,
    output logic [2:0]          cmd,
    output logic                cmd_en,
    output logic [28:0]         addr,
    input  logic                wr_data_rdy,
    output logic [255:0]        wr_data,
    output logic                wr_data_en,
    output logic                wr_data_end,
    output logic [31:0]         wr_data_mask,
    input  logic [255:0]        rd_data,
    input  logic                rd_data_valid
);
    localparam int K  = 256 / WBITS;            // words per beat
    localparam int KB = K > 1 ? $clog2(K) : 1;  // width of a slot index
    localparam int FB = $clog2(FIFO_BEATS);
    localparam int CW = 24;                     // word counters, may wrap

    // ------------------------------------------------------------ upload
    logic [255:0] up_beat;
    logic [KB-1:0] up_slot;
    logic [19:0]  up_bidx;      // next beat to write
    logic         wr_pend;
    logic [28:0]  wr_addr;
    logic         issue_wr;
    assign up_ready = up_mode && !wr_pend;
    assign up_busy  = wr_pend;
    assign issue_wr = wr_pend && init_calib_complete && cmd_ready && wr_data_rdy;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            up_beat <= '0;  up_slot <= '0;  up_bidx <= '0;
            wr_pend <= 1'b0; wr_addr <= '0;
        end else begin
            if (issue_wr) begin
                wr_pend <= 1'b0;
                up_beat <= '0;
            end
            if (!up_mode) begin
                up_slot <= (K == 1) ? '0 : KB'(w_org);
                up_bidx <= (K == 1) ? w_org : w_org >> KB;
            end else if (up_valid && up_ready) begin
                for (int s = 0; s < K; s++)
                    if (K == 1 || int'(up_slot) == s) up_beat[s*WBITS +: WBITS] <= up_data;
                if (K == 1 || int'(up_slot) == K - 1 || up_last) begin
                    wr_pend <= 1'b1;
                    wr_addr <= 29'(up_bidx) * 29'(BEAT_STEP);
                    up_bidx <= up_bidx + 1'b1;
                    up_slot <= '0;
                end else begin
                    up_slot <= up_slot + 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------------- prefetch
    logic         pf_init;      // pf_seg is that of a new layer: load it
    logic [20:0]  pf_w, pf_rem; // next word to request, words of the segment left
    logic [CW-1:0] pf_cnt;      // words requested
    logic [CW-1:0] wr_cnt;      // words written into the ring
    logic [CW-1:0] cons_cnt;    // first word of the next layer to hand over
    logic [CW-1:0] free_cnt;    // first word of the layer running now
    logic [CW-1:0] have;
    logic [RING_AW-1:0] wr_ra, cons_ra;
    logic [RING_AW:0]   wr_next, cons_back;
    logic         pf_word, room, credit, issue_rd;
    logic [KB:0]  n_b, to_end;  // words of the segment in this beat, words to its end
    logic [KB-1:0] slot0;       // the first of them
    logic [CW-1:0] g_r, slack_r;

    assign pf_word  = pf_rem != 0;
    assign slot0    = (K == 1) ? '0 : KB'(pf_w);
    assign to_end   = (KB+1)'(K) - (KB+1)'(slot0);
    assign n_b      = (pf_rem < 21'(to_end)) ? pf_rem[KB:0] : to_end;
    // The words the running layer still needs are the oldest in the ring:
    // those requested and not yet done with, pf_cnt - free_cnt - wl_free, may
    // not exceed the ring. The decision to read hangs on it, so it is kept in
    // registers as the room left, slack_r: exact in pf_cnt, two cycles behind
    // in free_cnt + wl_free (g_r, which has the ring's length added). That sum
    // never falls while a layer's words are needed (at a handover it goes
    // from at most the old layer's end, in the cycle the layer is asked for,
    // to exactly it; nn_accel clears wl_free only when the last layer is
    // done), so an old value only shows less room.
    assign room     = slack_r >= CW'(n_b) && slack_r <= CW'(RING_WORDS);
    // wl_have is wr_cnt - free_cnt, less a word whose write is still on its
    // way (w_we is registered: a word counted in wr_cnt is in the ring a cycle
    // later). It comes from a register, since nn_accel's stall hangs on it:
    // wr_cnt moves with w_we, so the value for the next cycle is this cycle's
    // wr_cnt less the next cycle's free_cnt.
    assign have     = up_mode ? '0
                    : wr_cnt - ((wl_wait && !wl_ready) ? cons_cnt : free_cnt);

    // read FIFO: a tag per read issued, its data when it arrives, in order
    logic [255:0]  fd   [0:FIFO_BEATS-1];
    logic [2*KB:0] ftag [0:FIFO_BEATS-1];   // {n_b, slot0}
    logic [FB:0]   wp_t, wp_d, rp;          // issue, arrival, unpack
    logic [15:0]   outstanding, discard;
    logic          keep;                    // an arriving beat is for us
    assign credit   = (wp_t - rp) < (FB+1)'(FIFO_BEATS);
    assign issue_rd = init_calib_complete && !up_mode && !pf_init && pf_word && room && credit
                   && !wr_pend && cmd_ready;
    assign keep     = rd_data_valid && !up_mode && discard == 0;

    assign cmd_en       = issue_wr || issue_rd;
    assign cmd          = issue_wr ? 3'b000 : 3'b001;
    assign addr         = issue_wr ? wr_addr : 29'(pf_w >> (K == 1 ? 0 : KB)) * 29'(BEAT_STEP);
    assign wr_data      = up_beat;
    assign wr_data_en   = issue_wr;
    assign wr_data_end  = issue_wr;
    assign wr_data_mask = '0;

    // unpacking: one word a cycle into the ring
    logic          avail;
    logic [KB:0]   u_cnt;                   // words of the current beat done
    logic [2*KB:0] u_tag;
    logic [255:0]  u_beat;
    logic [KB-1:0] u_slot;
    logic [WBITS-1:0] u_word;
    assign avail  = rp != wp_d;
    assign u_tag  = ftag[rp[FB-1:0]];
    assign u_beat = fd[rp[FB-1:0]];
    assign u_slot = (K == 1) ? '0 : KB'(u_tag[KB-1:0] + u_cnt[KB-1:0]);
    always_comb begin
        u_word = u_beat[WBITS-1:0];
        for (int s = 1; s < K; s++)
            if (int'(u_slot) == s) u_word = u_beat[s*WBITS +: WBITS];
    end

    assign wr_next  = (RING_AW+1)'(wr_ra) + 1'b1;
    // the ring address of word cons_cnt, counted back from the next word to
    // write: when nn_accel asks for a layer it has read every word of the one
    // before, so all of them have been written and at most a ring's worth
    // since (a layer can be longer than the ring, so counting forward from
    // the last layer's start would need a modulo)
    assign cons_back = (RING_AW+1)'(wr_cnt - cons_cnt);
    assign cons_ra   = ({1'b0, wr_ra} >= cons_back) ? RING_AW'({1'b0, wr_ra} - cons_back)
                     : RING_AW'({1'b0, wr_ra} + (RING_AW+1)'(RING_WORDS) - cons_back);

    always_ff @(posedge clk) begin
        if (issue_rd) ftag[wp_t[FB-1:0]] <= {n_b, slot0};
        if (keep)     fd[wp_d[FB-1:0]]   <= rd_data;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pf_layer <= '0;  pf_init <= 1'b1;  pf_w <= '0;  pf_rem <= '0;
            pf_cnt   <= '0;  wr_cnt  <= '0;    cons_cnt <= '0;  free_cnt <= '0;
            wr_ra    <= '0;
            wp_t <= '0;  wp_d <= '0;  rp <= '0;  u_cnt <= '0;
            outstanding <= '0;  discard <= '0;
            wl_ready <= 1'b0;  wl_off <= '0;  wl_have <= '0;
            g_r <= '0;  slack_r <= '0;
            w_we <= 1'b0;  w_waddr <= '0;  w_wdata <= '0;
        end else begin
            wl_have  <= (have >= CW'(1 << 20)) ? '1 : have[19:0];
            g_r      <= free_cnt + CW'(wl_free) + CW'(RING_WORDS);
            slack_r  <= g_r - pf_cnt - (issue_rd ? CW'(n_b) : '0);
            wl_ready <= 1'b0;
            w_we     <= 1'b0;
            outstanding <= outstanding + 16'(issue_rd) - 16'(rd_data_valid);
            if (up_mode) begin
                // new weights: start again from layer 0; reads in flight
                // (none are issued now) are dropped when they arrive
                pf_layer <= '0;  pf_init <= 1'b1;
                pf_cnt   <= '0;  wr_cnt  <= '0;    cons_cnt <= '0;  free_cnt <= '0;
                wr_ra    <= '0;
                wp_t <= '0;  wp_d <= '0;  rp <= '0;  u_cnt <= '0;
                discard <= outstanding - 16'(rd_data_valid);
            end else begin
                if (rd_data_valid && discard != 0) discard <= discard - 1'b1;
                // requests
                if (pf_init) begin
                    pf_w    <= {1'b0, pf_seg[39:20]} + {1'b0, w_org};
                    pf_rem  <= {1'b0, pf_seg[19:0]};
                    pf_init <= 1'b0;
                end else if (!pf_word) begin
                    pf_layer <= (pf_layer == n_layers - 1'b1) ? '0 : pf_layer + 1'b1;
                    pf_init  <= 1'b1;
                end else if (issue_rd) begin
                    pf_w   <= pf_w + 21'(n_b);
                    pf_rem <= pf_rem - 21'(n_b);
                    pf_cnt <= pf_cnt + CW'(n_b);
                    wp_t   <= wp_t + 1'b1;
                end
                if (keep) wp_d <= wp_d + 1'b1;
                // data into the ring, in the order requested
                if (avail) begin
                    w_we    <= 1'b1;
                    w_waddr <= wr_ra;
                    w_wdata <= u_word;
                    wr_ra   <= (wr_next == (RING_AW+1)'(RING_WORDS)) ? '0 : RING_AW'(wr_next);
                    wr_cnt  <= wr_cnt + 1'b1;
                    if (u_cnt + 1'b1 == u_tag[2*KB:KB]) begin
                        u_cnt <= '0;
                        rp    <= rp + 1'b1;
                    end else begin
                        u_cnt <= u_cnt + 1'b1;
                    end
                end
                // hand a layer over as soon as it is asked for (the one
                // before it has drained); its words follow, wl_have counts them
                if (wl_wait && !wl_ready) begin
                    free_cnt <= cons_cnt;
                    wl_ready <= 1'b1;
                    wl_off   <= cons_ra;
                    cons_cnt <= cons_cnt + CW'(cons_len);
                end
            end
        end
    end
endmodule
