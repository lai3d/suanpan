// The chip's top level: nn_chip (nn_accel sized to one compiled network, its
// memories loaded from outside) behind an SPI slave, so that a host needs
// four wires instead of nn_accel's 649 pins. Everything runs on clk; sclk,
// cs_n and mosi are sampled by it, so sclk may be at most clk / 8.
//
// SPI mode 0, most significant bit first. A command is the bytes sent while
// cs_n is low; the first byte says which. Words are little-endian.
//   01 WRITE  sel, address (2 bytes), then words: each is written when its
//             last byte is in, and the address moves on. sel and the bytes
//             of a word:
//               0     weights            P
//               1     parameters         7  (the low 54 bits)
//               2     activation tables  1
//               4..7  buffers A..D       P  (the input is buffer A from 0)
//               8     layer table        40
//             Ignored while a run is in progress.
//   02 RUN    tok_pos (2 bytes), number of layers (1 byte): starts a run.
//   03 STATUS answers, from the second byte on: status (bit 0 busy, bit 1 a
//             run has finished since the last RUN), the class (2 bytes), the
//             cycles the last run was busy (4 bytes).
//   04 LOGITS address (2 bytes), then answers the logits from that one on, 4
//             bytes each. Only while idle: a run writes the same memory.
// miso is 0 where a command has no answer. busy is also a pin.
//
// rst_n may fall and rise at any time: it resets at once, and the reset ends
// two clock edges after it rises, on a clock edge everywhere (rst_s).
//
// The logits of the last run are kept in a memory of their own (NET_N_OUT
// words, flip-flops when that is at most 16).
module chip_top #(
    parameter int P          = 8,
    parameter int W_AW       = 14,
    parameter int A_AW       = 11,
    parameter int MAX_LAYERS = 64
) (
    input  logic clk,
    input  logic rst_n,
    input  logic sclk,
    input  logic cs_n,
    input  logic mosi,
    output logic miso,
    output logic busy
);
`include "net_params.vh"
    localparam int LW = $clog2(MAX_LAYERS);
    localparam logic [7:0] C_WRITE = 8'h01, C_RUN = 8'h02, C_STATUS = 8'h03, C_LOGITS = 8'h04;

    // ------------------------------------------------------------ the pins
    logic [1:0] rst_s;
    logic       rst_ni;            // the reset everything else uses
    assign rst_ni = rst_s[1];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) rst_s <= '0;
        else        rst_s <= {rst_s[0], 1'b1};
    end

    logic [2:0] sclk_s;
    logic [1:0] cs_s, mosi_s;
    logic       rise, fall, sel_n, din;
    assign rise  = sclk_s[1] && !sclk_s[2];
    assign fall  = !sclk_s[1] && sclk_s[2];
    assign sel_n = cs_s[1];
    assign din   = mosi_s[1];

    // -------------------------------------------------------- accelerator
    logic               cfg_we, w_we, start, done, logit_valid;
    logic [LW-1:0]      cfg_addr;
    logic [319:0]       sh;            // the word being received, at the top
    logic [P*8-1:0]     w_wdata;
    logic [2:0]         ld_sel;
    logic [15:0]        addr;
    logic [11:0]        tok_pos, class_idx, logit_idx;
    logic [LW:0]        num_layers;
    logic signed [31:0] logit_data;
    logic [3:0]         sel;           // WRITE: the memory
    logic               fire;          // WRITE: a word is complete

    // a word shorter than the register sits in its top bytes
    always_comb begin
        if (sel == 4'd1)      w_wdata = (P*8)'(sh[319:264]);
        else if (sel == 4'd2) w_wdata = (P*8)'(sh[319:312]);
        else                  w_wdata = sh[319 -: P*8];
    end
    assign w_we     = fire && !sel[3];
    assign cfg_we   = fire && sel == 4'd8;
    assign ld_sel   = sel[2:0];
    assign cfg_addr = addr[LW-1:0];

    nn_chip #(.P(P), .W_AW(W_AW), .A_AW(A_AW), .MAX_LAYERS(MAX_LAYERS)) u_chip (
        .clk, .rst_n(rst_ni), .cfg_we, .cfg_addr, .cfg_data(sh),
        .in_we(1'b0), .in_addr({A_AW{1'b0}}), .in_data({P*8{1'b0}}),
        .wl_wait(), .wl_layer(), .wl_base(), .wl_ready(1'b0), .wl_off({W_AW{1'b0}}),
        .wl_have({20{1'b1}}), .wl_free(),
        .w_we, .w_waddr(addr[W_AW-1:0]), .w_wdata, .ld_sel,
        .start, .tok_pos, .num_layers, .busy, .done, .class_idx,
        .logit_valid, .logit_idx, .logit_data);

    // the logits of the last run
    logic [11:0] laddr;
    logic [31:0] l_q;
    sram_sp #(.DW(32), .AW(12), .DEPTH(NET_N_OUT)) u_lmem (
        .clk, .we(logit_valid), .be(1'b1), .addr(logit_valid ? logit_idx : laddr),
        .wdata(logit_data), .rdata(l_q));

    // ---------------------------------------------------------- commands
    logic [7:0]  rx, tx, cmd, rxb;
    logic [2:0]  bitc;
    logic [1:0]  hdr;              // bytes of the command still to come before its data
    logic        first;            // the next byte is the command
    logic [5:0]  wcnt, wlast;      // WRITE: byte of the word, its last byte
    logic [1:0]  lb;               // LOGITS: byte of the logit
    logic [1:0]  lreq;             // LOGITS: the next word is on its way
    logic [55:0] rsp;              // the answer, next byte lowest
    logic        done_seen;
    logic [31:0] cycles;
    assign rxb  = {rx[6:0], din};
    assign miso = tx[7];
    always_comb begin
        case (sel)
            4'd1:    wlast = 6'd6;
            4'd2:    wlast = 6'd0;
            4'd8:    wlast = 6'd39;
            default: wlast = 6'(P - 1);
        endcase
    end

    always_ff @(posedge clk or negedge rst_ni) begin
        if (!rst_ni) begin
            sclk_s     <= '0;
            cs_s       <= '1;
            mosi_s     <= '0;
            rx         <= '0;
            tx         <= '0;
            cmd        <= '0;
            bitc       <= '0;
            hdr        <= '0;
            first      <= 1'b1;
            wcnt       <= '0;
            lb         <= '0;
            lreq       <= '0;
            rsp        <= '0;
            sh         <= '0;
            sel        <= '0;
            addr       <= '0;
            laddr      <= '0;
            fire       <= 1'b0;
            start      <= 1'b0;
            tok_pos    <= '0;
            num_layers <= '0;
            done_seen  <= 1'b0;
            cycles     <= '0;
        end else begin
            sclk_s <= {sclk_s[1:0], sclk};
            cs_s   <= {cs_s[0], cs_n};
            mosi_s <= {mosi_s[0], mosi};

            start <= 1'b0;
            fire  <= 1'b0;
            if (fire) addr <= addr + 16'd1;
            if (busy) cycles <= cycles + 32'd1;
            if (done) done_seen <= 1'b1;

            // a logit asked for arrives two cycles later
            lreq <= {lreq[0], 1'b0};
            if (lreq[1]) begin
                rsp[31:0] <= l_q;
                laddr     <= laddr + 12'd1;
            end

            if (sel_n) begin
                bitc  <= '0;
                first <= 1'b1;
                tx    <= '0;
                rsp   <= '0;
            end else begin
                // the answer's next byte goes out from the falling edge
                // before a byte's first bit
                if (fall) begin
                    if (bitc == '0) tx <= rsp[7:0];
                    else            tx <= {tx[6:0], 1'b0};
                end
                if (rise) begin
                    rx   <= rxb;
                    bitc <= bitc + 3'd1;
                end
                if (rise && bitc == 3'd7) begin
                    rsp <= {8'd0, rsp[55:8]};
                    if (first) begin
                        first <= 1'b0;
                        cmd   <= rxb;
                        hdr   <= (rxb == C_LOGITS) ? 2'd2 : 2'd3;
                        wcnt  <= '0;
                        lb    <= '0;
                        if (rxb == C_STATUS) rsp <= {cycles, 4'd0, class_idx, 6'd0, done_seen, busy};
                    end else if (hdr != '0) begin
                        hdr <= hdr - 2'd1;
                        case (cmd)
                            C_WRITE: begin
                                if (hdr == 2'd3) sel <= rxb[3:0];
                                if (hdr == 2'd2) addr[7:0]  <= rxb;
                                if (hdr == 2'd1) addr[15:8] <= rxb;
                            end
                            C_RUN: begin
                                if (hdr == 2'd3) tok_pos[7:0]  <= rxb;
                                if (hdr == 2'd2) tok_pos[11:8] <= rxb[3:0];
                                if (hdr == 2'd1 && !busy) begin
                                    num_layers <= rxb[LW:0];
                                    start      <= 1'b1;
                                    done_seen  <= 1'b0;
                                    cycles     <= '0;
                                end
                            end
                            C_LOGITS: begin
                                if (hdr == 2'd2) laddr[7:0] <= rxb;
                                if (hdr == 2'd1) begin
                                    laddr[11:8] <= rxb[3:0];
                                    lreq[0]     <= 1'b1;
                                end
                            end
                            default: ;
                        endcase
                    end else if (cmd == C_WRITE) begin
                        sh <= {rxb, sh[319:8]};
                        if (wcnt == wlast) begin
                            wcnt <= '0;
                            fire <= !busy;
                        end else begin
                            wcnt <= wcnt + 6'd1;
                        end
                    end else if (cmd == C_LOGITS) begin
                        lb <= lb + 2'd1;
                        if (lb == 2'd3) lreq[0] <= 1'b1;
                    end
                end
            end
        end
    end

    initial if (P * 8 < 56) $fatal(1, "chip_top: a parameter word needs 7 bytes");
endmodule
