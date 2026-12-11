// nn_accel: a minimal INT8 inference accelerator for convolutional, pooling
// and fully-connected layers.
//
// Datapath (per output value):
//     acc  = sum(w_int8 * x_int8) + bias    P products per cycle
//     hidden layer: y = clamp((acc * M + 2^(S-1)) >>> S, 0, 127)  -> next buffer
//                   (a linear layer, without ReLU, clamps to -128..127 instead)
//     last layer  : raw acc streamed out as a logit, argmax tracked
//     pooling     : y = lane-wise maximum over the window, written as a word
//     shortcut    : a hidden layer can add another layer's output x before the
//                   clamp:  y = clamp((acc * M + ((x * K) << (S-14)) + 2^(S-1)) >>> S, 0, 127)
//     matmul      : the w operand can come from an activation buffer instead of
//                   the weight memory, so a layer multiplies two activations
//                   (attention's Q.K^T and A.V)
//     transpose   : with `eye` the x operand is the identity matrix instead of
//                   a buffer, so a matmul against it writes its w tensor transposed
//     softmax     : per output pixel (a row of C channels, C = out_ch):
//                   m = max x;  t = ((m - x) * K) >> KS;  e = EXP2[t % 32] >> (t / 32)
//                   (EXP2[f] = 2^15 * 2^(-f/32), 0 once t / 32 >= 16);
//                   R = floor(127 * 2^31 / sum e);  y = (e * R + 2^30) >> 31, 0..127
//                   K is skip_mult and KS sm_shift; the three passes over a row
//                   (max, sum, output) and the divider run in their own states.
//     layernorm   : per output pixel (a row of C channels, C = out_ch <= 512):
//                   S1 = sum x;  S2 = sum x^2;  D = C * S2 - S1^2;
//                   q = isqrt(D * 2^16), shifted left s places to bit 23;
//                   R = floor((2^38 - 1) / (q << s)), sh = 22 - s  (R = 0 if D = 0)
//                   z = ((C * x - S1) * R + 2^(sh-1)) >>> sh   (normalized x * 256)
//                   y = clamp((z * G + B) >>> S), G, B (which includes
//                   2^(S-1)) and S per channel. The parameter word holds
//                   M = G + 2^15 and bias = B - 2^13 * G, so that the multiply
//                   is unsigned: z * G + B = z' * M - z' * 2^15 + bias with
//                   z' = z + 2^13 >= 0. Two byte passes (statistics, output)
//                   share the softmax machinery.
//     causal      : a softmax over attention scores sees only the past: in
//                   output row r, channels c > r + tok_pos count as absent
//                   (left out of the maximum, e = 0, output 0)
//     rms         : RMSNorm, the layernorm unit with S1 taken as 0, so that
//                   D = C * S2 and z = C * x * R (the parameters carry no beta)
//     act         : after the clamp, the output byte q is replaced by
//                   T[act_sel][q], a 256-entry table of int8 (SiLU, GELU ...),
//                   preloaded like the weights. The table is read in the
//                   cycle q is registered, so the pipeline is no longer.
//     KV cache    : a layer with `kv` writes output pixel p as row tok_pos + p
//                   of its tensor (dst_base + (tok_pos + p) * dst_pstride);
//                   with `kvt` it writes it transposed, byte j of pixel p to
//                   byte tok_pos + p of pixel j (dst_pstride words a pixel),
//                   one byte at a time with byte enables. The cache tensors
//                   persist from one inference to the next; tok_pos is the
//                   position of the input's first token, set by the host.
// bias, M and S come from one parameter word per output channel; K is per layer.
// Stored activations are signed int8. A layer with ReLU only produces 0..127,
// which reads the same as signed, so pooling compares and the shortcut x are
// always signed.
//
// Timing: everything after address generation is a feed-forward pipeline.
// The MAC loop has four stages (register operands, multiply, adder tree,
// accumulate). When the last word of an output reaches the accumulator its
// sum drops into the post pipeline: four 9x17 multiplies (one per byte of
// acc, times M), recombine in two steps, round, shift, clamp, write back.
//
// Throughput: because the post pipeline accepts a new sum every cycle, the
// front end never waits. It issues the windows of consecutive outputs back to
// back, so an output costs exactly as many cycles as its window has words.
// The bias is the initial value of the accumulator and costs nothing.
//
// Layers. Activations are stored HWC with the channel count padded to a
// multiple of P, so a pixel is a whole number of P-byte words. A window is
// kh rows of kw pixels. The read pointer visits rd_words words of each pixel,
// then moves pix_step to the next pixel or row_step to the next kernel row;
// the window origin moves by step_x / step_y words per output column / row.
//   convolution      reads every word of a pixel (rd_words = words per pixel)
//   fully connected  is one output pixel whose single "pixel" is the whole input
//   pooling          reads one word per pixel; each output is one word of the
//                    output pixel, so the window is walked once per word
// Padding is not stored. The window origin starts outside the image (org is
// negative, two's complement) and every word whose pixel lies outside
// in_w x in_h is replaced by zero as it is read.
//
// The network is a small table of layer descriptors (the "program") in a
// memory the host writes through the cfg_* port while the core is idle.
// Each 320-bit entry is, LSB first (keep in sync with model/nnc.py):
//     [3:0]     kw         kernel width in pixels
//     [7:4]     kh         kernel rows
//     [19:8]    rd_words   words read per window pixel
//     [31:20]   pix_step   pointer step to the next pixel of a kernel row
//     [43:32]   row_step   pointer step to the next kernel row
//     [55:44]   step_x     window step per output column, in words
//     [67:56]   step_y     window step per output row, in words
//     [68]      causal     softmax: leave out channels c > row + tok_pos
//     [80:69]   org        address of the first window's first word
//     [81]      kv         write output pixel p at row tok_pos + p
//     [82]      kvt        write it transposed: byte j to pixel j, byte tok_pos + p
//     [83]      rms        layernorm without the mean: RMSNorm
//     [84]      act        each output byte goes through activation table act_sel
//     [87:85]   act_sel    which of the ACT_TABLES tables
//     [95:88]   in_w       input width in pixels
//     [103:96]  in_h       input height in pixels
//     [107:104] pad        padding in pixels
//     [111:108] stride     stride in pixels
//     [119:112] out_w      output columns
//     [127:120] out_h      output rows
//     [139:128] out_ch     outputs per output pixel
//     [159:140] w_base     first weight word of the layer
//     [171:160] b_base     first parameter word of the layer
//     [172]     pool       max pooling instead of multiply-accumulate
//     [173]     last       final layer: emit logits instead of requantising
//     [175:174] src_buf    activation buffer the layer reads
//     [177:176] dst_buf    activation buffer the layer writes
//     [179:178] skip_buf   activation buffer holding the shortcut tensor
//     [180]     skip_en    add the shortcut (residual connection)
//     [196:181] skip_mult  K, the shortcut's scale as a fraction of 2^14
//     [197]     lin        no ReLU: clamp the output to -128..127, not 0..127
//     [198]     wsrc_en    read the w operand from an activation buffer
//     [200:199] wsrc_buf   ... this one; w_base is then an address in it
//     [212:201] w_cstride  w words from one output channel's kernel to the next
//     [213]     eye        x operand is the identity: word k of output pixel
//                          px is 1 in byte px - 8k, else 0 (no buffer read)
//     [225:214] dst_base   address of the output's first word
//     [237:226] dst_pstride  words from one output pixel to the next
//     [249:238] skip_base  address of the shortcut tensor's first word
//     [250]     smax       softmax over each output pixel's channels
//     [254:251] sm_shift   KS (K is skip_mult)
//     [255]     ln         layernorm over each output pixel's channels
//     [256]     w4         4-bit weights, two to a byte: the w pointer counts
//                          half words (the low nibbles of word j, then its
//                          high nibbles), so w_base is word * 2 and w_cstride
//                          is in half words; each nibble is sign-extended
//     [319:257]            reserved, 0
//
// Parameter word, one per output channel: [31:0] bias, [47:32] M, [53:48] S.
//
// Weights for one output pixel are out_ch consecutive kernels, and the same
// kernels are reused for every pixel. There are four activation buffers; each
// layer names the one it reads, the one it writes, the one holding a shortcut
// and the one holding an activation used as its w operand, all different.
// A buffer can hold several tensors at different addresses. A plain chain
// alternates between buffers 0 and 1. The host loads the input into buffer 0
// at address 0.
//
// Off-chip weights (W_EXT = 1): the weight memory is then a ring of W_DEPTH
// words (any depth, not only a power of two) that the host fills with the
// layers' weights in order, through its own write port (w_we / w_waddr /
// w_wdata), at any time, also while a layer runs. After reading a layer's
// descriptor the accelerator waits with wl_wait high until the host pulses
// wl_ready with wl_off, the ring address of the layer's first word (the
// words of wseg.hex's segment follow, wrapping from W_DEPTH - 1 to 0). The
// host must not overwrite a layer's words before the accelerator asks for
// the next layer, which is when it has drained the current one. A host that
// writes each layer at 0 and only while wl_wait is high (wl_off = 0) needs
// no more than the largest layer. With W_EXT = 0 those ports are ignored.
//
// Streamed weights (W_STREAM = 1, with W_EXT): the host may hand a layer over
// before its words are in. wl_have is the number of the running layer's words
// in the ring, from word 0 on; the walk stops (no word issued) while the next
// weight word it needs is not among them. wl_free is the number of the layer's
// words, from word 0 on, that it will not read again, so the host may write
// over them: during the layer's last output pixel, the words it has read (a
// word counts from the cycle after the one its address is issued in, so the
// host's write, a cycle later still, cannot overtake the read), and 0
// otherwise: from the second cycle of wl_wait on (in its first it still
// counts the layer just finished, from which the host counts until it hands
// the next one over) and while idle. A layer with one
// output pixel (a fully connected layer, a decoder's token) reads its words
// once, in order, so it can be longer than the ring; a layer with several
// output pixels rereads them for every pixel, so it must fit. A kernel must
// also fit (w_knext wraps once).
//
// Loading from outside (LOAD = 1): nothing is preloaded on a chip, so the
// host's write port (w_we / w_waddr / w_wdata) then reaches every memory a
// network's images go into, chosen by ld_sel, only while idle:
//     0      the weights (with W_EXT: the ring, as without LOAD)
//     1      the parameters (the low 54 bits of w_wdata)
//     2      the activation tables (the low 8 bits)
//     4..7   buffers A..D, whole words (constant tensors, the zeros of a
//            KV cache; the input still goes through in_we)
// With LOAD = 0 ld_sel is ignored and the memories are as before.
//
// Registered memory outputs (MEM_REG = 1): an SRAM macro gives its data in the
// second half of the cycle, which leaves the logic behind it half a period.
// With MEM_REG every memory's output goes through a register first, so a word
// arrives two cycles after its address instead of one, and everything that
// meets it waits a cycle too: the tags into stage 0, the softmax and
// layernorm passes, the layer table's read (S_FETCH2). Two reads cannot wait,
// so their addresses come a cycle sooner: the shortcut word (counted at stage
// 2 instead of at the hand-off) and the layernorm's parameter word; and the
// post pipeline is a stage longer, for the activation table. Same results,
// a few cycles more per layer. With MEM_REG = 0 nothing changes.
module nn_accel #(
    parameter int P          = 8,    // MAC lanes (bytes per memory word)
    parameter int W_AW       = 14,   // weight memory address bits (words)
    parameter int A_AW       = 11,   // activation buffer address bits (words)
    parameter int B_AW       = 12,   // parameter memory address bits
    parameter int MAX_LAYERS = 64,
    // Memory depths in words; 0 means the full 2^AW. A design built for one
    // network can use the exact sizes the compiler reports (net_params.vh).
    // The compiler decides which tensors live in which activation buffer, so
    // the three rarely need the same depth.
    parameter int W_DEPTH    = 0,
    parameter int BUFA_DEPTH = 0,
    parameter int BUFB_DEPTH = 0,
    parameter int BUFC_DEPTH = 0,
    parameter int BUFD_DEPTH = 0,
    parameter int B_DEPTH    = 0,
    parameter int L_DEPTH    = 0,    // layer table entries (0 = MAX_LAYERS)
    parameter bit W_EXT      = 1'b0, // weights loaded per layer by the host
    parameter bit W_STREAM   = 1'b0, // ... and streamed during it (wl_have, wl_free)
    parameter bit LOAD       = 1'b0, // the host writes every memory (ld_sel)
    parameter bit MEM_REG    = 1'b0, // the memories' outputs are registered
    parameter bit WR_REG     = 1'b0, // the buffers' writes are registered
    parameter int ACT_TABLES = 8,    // activation tables of 256 bytes (0: none)
    parameter bit [3:0] BUF_SPLIT = 4'b0, // buffers (bit 0: A) stored as
                                     // half-width dual-port memories (FPGA
                                     // block RAM, see sram_sp)
    // optional $readmemh images for the weight and parameter memories (ROM
    // use), and for the buffers: constant tensors the compiler placed there
    parameter     W_FILE     = "",
    parameter     B_FILE     = "",
    parameter     BUFA_FILE  = "",
    parameter     BUFB_FILE  = "",
    parameter     BUFC_FILE  = "",
    parameter     BUFD_FILE  = "",
    parameter     ACT_FILE   = ""
) (
    input  logic                clk,
    input  logic                rst_n,

    // host: program the layer table (only while idle)
    input  logic                cfg_we,
    input  logic [$clog2(MAX_LAYERS)-1:0] cfg_addr,
    input  logic [319:0]        cfg_data,

    // host: load input activations into buffer A (only while idle)
    input  logic                in_we,
    input  logic [A_AW-1:0]     in_addr,
    input  logic [P*8-1:0]      in_data,

    // host: per-layer weight loading (W_EXT = 1 only)
    output logic                wl_wait,    // waiting for this layer's weights
    output logic [$clog2(MAX_LAYERS):0] wl_layer, // layer whose weights are wanted
    output logic [19:0]         wl_base,    // its first weight word
    input  logic                wl_ready,   // 1-cycle pulse: weights loaded
    input  logic [W_AW-1:0]     wl_off,     // with wl_ready: ring address of word 0
    input  logic [19:0]         wl_have,    // W_STREAM: words of this layer in the ring
    output logic [19:0]         wl_free,    // W_STREAM: words of it no longer needed
    input  logic                w_we,
    input  logic [W_AW-1:0]     w_waddr,    // ring address
    input  logic [P*8-1:0]      w_wdata,
    input  logic [2:0]          ld_sel,     // LOAD: the memory w_we writes

    // control
    input  logic                start,
    input  logic [11:0]         tok_pos,    // first token's position (KV cache)
    input  logic [$clog2(MAX_LAYERS):0] num_layers,
    output logic                busy,
    output logic                done,       // 1-cycle pulse
    output logic [11:0]         class_idx,  // argmax of the final layer

    // final-layer logits, streamed as they are produced
    output logic                logit_valid,
    output logic [11:0]         logit_idx,  // up to 4,096 outputs
    output logic signed [31:0]  logit_data
);
    localparam int LP = $clog2(P);
    localparam int LW = $clog2(MAX_LAYERS);
    localparam int W_WORDS = (W_DEPTH != 0) ? W_DEPTH    : (1 << W_AW);
    localparam int SKIP_SHIFT = 14;
    localparam int BUF0_WORDS = (BUFA_DEPTH != 0) ? BUFA_DEPTH : (1 << A_AW);
    localparam int BUF1_WORDS = (BUFB_DEPTH != 0) ? BUFB_DEPTH : (1 << A_AW);
    localparam int BUF2_WORDS = (BUFC_DEPTH != 0) ? BUFC_DEPTH : (1 << A_AW);
    localparam int BUF3_WORDS = (BUFD_DEPTH != 0) ? BUFD_DEPTH : (1 << A_AW);
    localparam int NB = 4;                   // activation buffers
    // the w pointer addresses either the weight memory (in half words when
    // the weights are 4-bit) or a buffer
    localparam int WP = (W_AW + 1 > A_AW) ? W_AW + 1 : A_AW;
    localparam int B_WORDS = (B_DEPTH != 0) ? B_DEPTH    : (1 << B_AW);

    // front end: walks layers, output pixels and kernel windows
    typedef enum logic [4:0] {
        S_IDLE, S_FETCH, S_FETCH2, S_LOAD, S_WWAIT, S_LAYER, S_MAC, S_DRAIN, S_NEXT, S_DONE,
        S_SM_MAX, S_SM_PASS, S_SM_DIV, S_LN_D, S_LN_MUL, S_LN_D4, S_LN_SQ, S_LN_NORM,
        S_KVOFF
    } state_t;
    state_t state;

    // ---------------------------------------------------------------- config
    logic [LW:0]  layer;
    logic [319:0] cfg, cfg_m;       // *_m: a memory's output as it comes

    sram_sp #(.DW(320), .AW(LW), .DEPTH(L_DEPTH != 0 ? L_DEPTH : MAX_LAYERS)) u_cfg (
        .clk, .we(cfg_we), .be(1'b1), .addr(cfg_we ? cfg_addr : layer[LW-1:0]),
        .wdata(cfg_data), .rdata(cfg_m));

    // fields of the current layer, latched in S_LOAD  (*_last = count - 1)
    logic [3:0]  c_kw_last, c_kh_last, c_pad, c_stride;
    logic [11:0] c_rd_last, c_pix_step, c_row_step, c_step_x, c_ch_last, c_b_base;
    logic [15:0] c_step_y, c_org;
    logic [7:0]  c_in_w, c_in_h, c_ow_last, c_oh_last;
    logic [19:0] c_w_base;
    logic        c_pool, c_last, c_sken, c_lin, c_wsen, c_eye;
    logic [1:0]  c_src, c_dst, c_skb, c_wsb;   // buffers: read, write, shortcut, w
    logic [15:0] c_skm;                 // shortcut multiplier K
    logic [11:0] c_wcs;                 // w words between output channels' kernels
    logic [A_AW-1:0] c_dbase, c_dps, c_skbase;
    logic [11:0] c_dw_last;             // words per output pixel - 1
    logic        c_smax;                // softmax layer
    logic [3:0]  c_smks;                // softmax: KS
    logic        c_ln;                  // layernorm layer
    logic        c_w4;                  // 4-bit weights, w_ptr counts half words
    logic        c_causal, c_kv, c_kvt;  // causal softmax, KV cache writes
    logic        c_rms, c_act;          // RMSNorm, activation table
    logic [2:0]  c_asel;                // which activation table
    logic [11:0] tpos;                  // tok_pos, latched at start

    // -------------------------------------------------------------- counters
    logic [11:0]     och;        // output channel (or output word, if pooling)
    logic [7:0]      px, py;     // output pixel
    logic [11:0]     kcw;        // word within the window pixel
    logic [3:0]      kx, kr;     // pixel within the kernel row, kernel row
    logic signed [8:0] ix0, iy0;        // image coordinates of the window origin
    logic signed [8:0] ix_cur, iy_cur;  // image coordinates of the current word
    logic [A_AW-1:0] a_ptr;      // activation read pointer
    logic [A_AW-1:0] pix_base;   // window origin for the current output pixel
    logic [A_AW-1:0] row_base;   // window origin for the current output row
    logic [WP-1:0]   w_ptr;      // running w address
    logic [WP-1:0]   w_chan;     // start of the current output channel's kernel
    logic [A_AW-1:0] w_aptr;     // w_ptr as a buffer address
    assign w_aptr = w_ptr[A_AW-1:0];
    logic [B_AW-1:0] b_ptr;      // running parameter address

    logic pix_end, row_end, mac_first, mac_last, ch_end, col_end, layer_end, oob;
    assign pix_end   = (kcw == c_rd_last);
    assign row_end   = pix_end && (kx == c_kw_last);
    assign mac_last  = row_end && (kr == c_kh_last);
    assign mac_first = (kcw == '0) && (kx == '0) && (kr == '0);
    assign ch_end    = (och == c_ch_last);
    assign col_end   = (px == c_ow_last);
    assign layer_end = ch_end && col_end && (py == c_oh_last);
    // the current word belongs to a pixel outside the image: read it as zero
    assign oob = iy_cur[8] || (iy_cur[7:0] >= c_in_h) ||
                 ix_cur[8] || (ix_cur[7:0] >= c_in_w);

    // Where the next output starts, so that its first word can be issued in
    // the cycle right after this output's last word.
    logic [A_AW-1:0]   pix_next, a_start;
    logic [11:0]       och_next;
    logic signed [8:0] ix0_next, iy0_next, neg_pad;
    assign neg_pad  = -$signed({5'd0, c_pad});
    assign och_next = ch_end ? 12'd0 : och + 12'd1;
    always_comb begin
        pix_next = pix_base;
        ix0_next = ix0;
        iy0_next = iy0;
        if (ch_end) begin
            if (!col_end) begin
                pix_next = pix_base + c_step_x[A_AW-1:0];
                ix0_next = ix0 + $signed({5'd0, c_stride});
            end else begin
                pix_next = row_base + c_step_y[A_AW-1:0];
                ix0_next = neg_pad;
                iy0_next = iy0 + $signed({5'd0, c_stride});
            end
        end
    end
    // pooling reads word `och` of every window pixel
    assign a_start = pix_next + (c_pool ? och_next[A_AW-1:0] : '0);

    // -------------------------------------------------------------- memories
    logic [P*8-1:0] w_q, a_q, sk_q;
    logic [P*8-1:0] buf_q [0:NB-1];
    logic [P*8-1:0] w_op;        // w operand: weight memory or a buffer
    logic [A_AW-1:0] sk_addr;    // shortcut read address
    logic [53:0]    b_q;         // {S[5:0], M[15:0], bias[31:0]}
    logic [P*8-1:0] w_m;
    logic [P*8-1:0] buf_m [0:NB-1];
    logic [53:0]    b_m;
    logic           dst_we;
    logic [A_AW-1:0] dst_addr;
    logic [P*8-1:0] dst_data;
    logic [P-1:0]   dst_be;      // byte enables (one byte at a time for kvt)

    // With W_EXT the weight memory is a ring the host writes through a port
    // of its own; w_ptr and w_chan wrap at its end (w_ring).
    logic [W_AW-1:0] c_w_off;    // ring address of the layer's first word
    logic [WP-1:0]   w_origin;   // w address of the layer's first word
    logic            w_ring;
    logic [WP-1:0]   w_inc, w_knext;
    logic [WP:0]     w_ksum, w_end;  // w_end: the ring's length in pointer units
    logic [W_AW-1:0] w_maddr;        // weight memory address
    logic            w_hd;           // the word read is used by its high nibbles
    logic [P*8-1:0]  w_n4;           // w_q's nibbles, sign-extended
    // W_STREAM: the weight word being read, counted from the layer's first
    // (in pointer units, half words for w4, without the ring's wrap), the
    // start of the current kernel likewise, and whether it is in the ring
    logic [21:0]     w_lc, w_lch, w_lnext;
    logic [20:0]     w_lword;        // w_lc in words
    logic [19:0]     w_lfree;        // words done with once w_lc is read
    logic            w_stall;        // S_MAC waits for that word
    logic            w_rd;           // a ring word is read (for testbenches)
    logic [19:0]     wl_free_r;
    assign w_lnext = w_lch + 22'(c_wcs);
    assign w_lword = c_w4 ? w_lc[21:1] : w_lc[20:0];
    assign w_lfree = c_w4 ? 20'((w_lc + 1'b1) >> 1) : 20'(w_lc + 1'b1);
    assign w_stall = W_STREAM && W_EXT && w_ring && (state == S_MAC)
                  && (w_lword >= {1'b0, wl_have});
    assign wl_free = (W_STREAM && W_EXT) ? wl_free_r : '0;
    assign w_rd    = w_ring && (state == S_MAC) && !w_stall;
    assign w_ring   = W_EXT && !c_wsen;
    assign w_end    = c_w4 ? (WP+1)'(2 * W_WORDS) : (WP+1)'(W_WORDS);
    assign w_origin = c_w4 ? (w_ring ? WP'({c_w_off, 1'b0}) : WP'({c_w_base, 1'b0}))
                           : (w_ring ? WP'(c_w_off)         : WP'(c_w_base));
    assign w_inc    = (w_ring && {1'b0, w_ptr} == w_end - 1'b1) ? '0 : w_ptr + 1'b1;
    assign w_ksum   = {1'b0, w_chan} + (WP+1)'(c_wcs);
    assign w_knext  = (w_ring && w_ksum >= w_end) ? WP'(w_ksum - w_end) : WP'(w_ksum);
    assign w_maddr  = c_w4 ? w_ptr[W_AW:1] : w_ptr[W_AW-1:0];
    for (genvar k = 0; k < P; k++) begin : g_n4
        assign w_n4[k*8 +: 8] = w_hd ? {{4{w_q[k*8+7]}}, w_q[k*8+4 +: 4]}
                                     : {{4{w_q[k*8+3]}}, w_q[k*8 +: 4]};
    end
    assign wl_wait  = (state == S_WWAIT);
    assign wl_layer = layer;
    assign wl_base  = c_w_base;

    // LOAD: which memory the host's write port writes
    logic          ld_w, ld_b, ld_act;
    logic [NB-1:0] ld_buf;
    logic [B_AW-1:0] ld_baddr;   // w_waddr at the width of each memory
    logic [A_AW-1:0] ld_aaddr;
    assign ld_baddr = B_AW'(w_waddr);
    assign ld_aaddr = A_AW'(w_waddr);
    assign ld_w   = w_we && (!LOAD || ld_sel == 3'd0);
    assign ld_b   = LOAD && w_we && ld_sel == 3'd1;
    assign ld_act = LOAD && w_we && ld_sel == 3'd2;
    for (genvar k = 0; k < NB; k++) begin : g_ld
        assign ld_buf[k] = LOAD && w_we && ld_sel == 3'(4 + k);
    end

    generate if (W_EXT) begin : g_wm
        sram_sdp #(.DW(P*8), .AW(W_AW), .DEPTH(W_WORDS)) u_wmem (
            .clk, .we(ld_w), .waddr(w_waddr), .wdata(w_wdata),
            .raddr(w_maddr), .rdata(w_m));
    end else begin : g_wm
        sram_sp #(.DW(P*8), .AW(W_AW), .DEPTH(W_WORDS), .FILE(W_FILE)) u_wmem (
            .clk, .we(LOAD && ld_w), .be(1'b1), .addr((LOAD && ld_w) ? w_waddr : w_maddr),
            .wdata(w_wdata), .rdata(w_m));
    end endgenerate

    sram_sp #(.DW(54), .AW(B_AW), .DEPTH(B_WORDS), .FILE(B_FILE)) u_bmem (
        .clk, .we(ld_b), .be(1'b1), .addr(ld_b ? ld_baddr : b_ptr),
        .wdata(w_wdata[53:0]), .rdata(b_m));

    // Four single-port buffers. In any one layer a buffer has at most one
    // role: source of the window walk, destination of the outputs, shortcut,
    // or w operand. The host writes the input into buffer 0 while idle.
    // Constant tensors (per-pixel biases) are preloaded (BUFx_FILE) at
    // addresses the compiler keeps free for the whole run.
    //
    // WR_REG: a layer's outputs go through a register of each buffer's own
    // (wq_*) and are written a cycle later, so that a buffer's address comes
    // from registers and one multiplexer (on an FPGA the write address is the
    // end of a long path through the output counters, and the block RAMs are
    // far apart). Nothing reads what a layer writes before the layer is over,
    // and S_DRAIN sees the post pipeline empty only in the cycle the last
    // write is in this register, so it is in the memory before S_NEXT ends.
    logic            buf_we   [0:NB-1];
    logic [P-1:0]    buf_be   [0:NB-1];
    logic [A_AW-1:0] buf_addr [0:NB-1];
    logic [P*8-1:0]  buf_wd   [0:NB-1];
    logic            wq_we    [0:NB-1];
    logic [P-1:0]    wq_be    [0:NB-1];
    logic [A_AW-1:0] wq_addr  [0:NB-1];
    logic [P*8-1:0]  wq_data  [0:NB-1];
    for (genvar k = 0; k < NB; k++) begin : g_wq
        if (WR_REG) begin : g_r
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) wq_we[k] <= 1'b0;
                else        wq_we[k] <= dst_we && (c_dst == 2'(k));
            end
            always_ff @(posedge clk) begin
                wq_be[k]   <= dst_be;
                wq_addr[k] <= dst_addr;
                wq_data[k] <= dst_data;
            end
        end else begin : g_c
            assign wq_we[k]   = dst_we && (c_dst == 2'(k));
            assign wq_be[k]   = dst_be;
            assign wq_addr[k] = dst_addr;
            assign wq_data[k] = dst_data;
        end
    end
    always_comb begin
        for (int k = 0; k < NB; k++) begin
            buf_we[k]   = wq_we[k];
            buf_be[k]   = wq_be[k];
            buf_addr[k] = buf_we[k]                        ? wq_addr[k] :
                          (c_sken && c_skb == 2'(k))       ? sk_addr  :
                          (c_wsen && c_wsb == 2'(k))       ? w_aptr : a_ptr;
            buf_wd[k]   = wq_data[k];
        end
        if (in_we) begin
            buf_we[0]   = 1'b1;
            buf_be[0]   = '1;
            buf_addr[0] = in_addr;
            buf_wd[0]   = in_data;
        end
        for (int k = 0; k < NB; k++) begin
            if (ld_buf[k]) begin
                buf_we[k]   = 1'b1;
                buf_be[k]   = '1;
                buf_addr[k] = ld_aaddr;
                buf_wd[k]   = w_wdata;
            end
        end
    end

    sram_sp #(.DW(P*8), .AW(A_AW), .DEPTH(BUF0_WORDS), .NBE(P), .FILE(BUFA_FILE),
            .SPLIT(BUF_SPLIT[0])) u_bufa (
        .clk, .we(buf_we[0]), .be(buf_be[0]), .addr(buf_addr[0]),
        .wdata(buf_wd[0]), .rdata(buf_m[0]));
    sram_sp #(.DW(P*8), .AW(A_AW), .DEPTH(BUF1_WORDS), .NBE(P), .FILE(BUFB_FILE),
            .SPLIT(BUF_SPLIT[1])) u_bufb (
        .clk, .we(buf_we[1]), .be(buf_be[1]), .addr(buf_addr[1]), .wdata(buf_wd[1]), .rdata(buf_m[1]));
    sram_sp #(.DW(P*8), .AW(A_AW), .DEPTH(BUF2_WORDS), .NBE(P), .FILE(BUFC_FILE),
            .SPLIT(BUF_SPLIT[2])) u_bufc (
        .clk, .we(buf_we[2]), .be(buf_be[2]), .addr(buf_addr[2]), .wdata(buf_wd[2]), .rdata(buf_m[2]));
    sram_sp #(.DW(P*8), .AW(A_AW), .DEPTH(BUF3_WORDS), .NBE(P), .FILE(BUFD_FILE),
            .SPLIT(BUF_SPLIT[3])) u_bufd (
        .clk, .we(buf_we[3]), .be(buf_be[3]), .addr(buf_addr[3]), .wdata(buf_wd[3]), .rdata(buf_m[3]));

    // MEM_REG: the register behind every memory (the activation tables'
    // further down)
    generate if (MEM_REG) begin : g_mr
        always_ff @(posedge clk) begin
            cfg <= cfg_m;
            w_q <= w_m;
            b_q <= b_m;
            for (int k = 0; k < NB; k++) buf_q[k] <= buf_m[k];
        end
    end else begin : g_mr
        assign cfg = cfg_m;
        assign w_q = w_m;
        assign b_q = b_m;
        for (genvar k = 0; k < NB; k++) begin : g_b
            assign buf_q[k] = buf_m[k];
        end
    end endgenerate

    assign a_q  = buf_q[c_src];
    assign sk_q = buf_q[c_skb];
    assign w_op = c_wsen ? buf_q[c_wsb] : c_w4 ? w_n4 : w_q;

    // ------------------------------------------------------------- MAC pipe
    //   cycle n   : address issued (state == S_MAC)
    //   cycle n+1 : memory data valid, registered                 (v0)
    //               (with MEM_REG the data and the tags of stage 0 are a
    //               cycle later: vm, fm ... hold them for that cycle)
    //   cycle n+2 : P products registered                         (v1)
    //   cycle n+3 : adder tree over the products, registered      (v2)
    //   cycle n+4 : partial sum added into the accumulator        (v3)
    // Stage 0 keeps the memory read (and the buffer select mux) out of the
    // multiplier path, and is where out-of-image words become zero.
    // Each word carries tags down the pipe: f = first word of an output,
    // l = last word of an output, e = last word of the layer, z = zero it.
    logic signed [15+LP:0] dot, dot_r;
    logic                  v0, v1, v2, v3;
    logic                  f0, f1, f2, f3;
    logic                  l0, l1, l2, l3;
    logic                  e0, e1, e2, e3;
    logic                  z0;
    logic                  vm, fm, lm, em, zm, ehm, whm;   // MEM_REG: before stage 0
    logic [LP-1:0]         elm;
    logic                  iss;                // a word is issued
    assign iss = (state == S_MAC) && !w_stall;
    logic                  eh0;                // eye: this word holds the 1
    logic [LP-1:0]         el0;                // eye: ... in this lane
    logic [P*8-1:0]        w_r, a_r;           // stage-0 operands
    logic signed [31:0]    acc;
    logic [53:0]           par_r0, par_r1, par_r2;   // parameters, aligned with f0..f2

    // one 32-bit adder: the first word of an output starts from the bias
    logic signed [31:0] acc_y;
    assign acc_y = (f3 ? $signed(par_r2[31:0]) : acc) + 32'(dot_r);

    // the sum of an output is complete when its last word reaches stage 3
    logic handoff;
    assign handoff = v3 && l3 && !c_pool;

    dot_unit #(.P(P)) u_dot (.clk, .en(v1), .w(w_r), .x(a_r), .sum(dot));

    // ------------------------------------------------------------- pooling
    // Lane-wise running maximum of the stage-0 words of one window (signed).
    logic [P*8-1:0] pool_acc, pool_y, pw_data;
    logic           pw_v;
    always_comb begin
        for (int k = 0; k < P; k++)
            pool_y[k*8 +: 8] = (f1 || $signed(a_r[k*8 +: 8]) > $signed(pool_acc[k*8 +: 8]))
                               ? a_r[k*8 +: 8] : pool_acc[k*8 +: 8];
    end

    // -------------------------------------------------------- post pipeline
    //   p0 : finished sum                       (also emits last-layer logits)
    //   p1 : b3*M, b2*M, b1*M, b0*M   where acc = {b3, b2, b1, b0}, b3 signed
    //   p2 : hi = b3*M << 8 + b2*M,   lo = b1*M << 8 + b0*M
    //   p3 : acc * M = (hi << 16) + lo
    //   p4 : + 2^(S-1)
    //   p5 : >>> S
    //   p6 : clamp to 0..127, then assembled into a word and written
    // M and S belong to the output, so they travel with it.
    //
    // Shortcut. Outputs are numbered as they are handed off (h_cnt); the
    // shortcut tensor has the output's shape, so its byte for output i is byte
    // i counted from skip_base (sk_ptr follows h_cnt a word at a time). The word is read during the hand-off cycle and
    // the byte follows the output down the pipeline:
    //   p1 : shortcut byte x        p2 : x * K
    //   p3 : (x*K + 2^13) << (S-14), which is the shortcut term and the
    //        rounding constant in one, since 2^13 << (S-14) = 2^(S-1)
    localparam int PN = MEM_REG ? 8 : 7;     // post pipeline stages (p7: MEM_REG)
    logic [PN-1:0]      pv;                  // stage valid
    logic [PN-1:0]      pe;                  // end-of-layer tag
    logic signed [31:0] p0_acc;
    logic [15:0]        p0_m;
    logic [5:0]         p0_s, p1_s, p2_s, p3_s, p4_s;
    logic signed [25:0] p1_pp [0:3];         // byte * M
    logic signed [34:0] p2_hi, p2_lo;
    logic signed [47:0] p3_prod, p3_rc, p4_rnd, p5_shf;
    logic [7:0]         q, q2;               // q2: q a stage on (MEM_REG)
    logic [LP-1:0]      h2_lane;             // MEM_REG: lane of the output at stage 2
    logic [15:0]        o_cnt;               // outputs (bytes, or words if pooling) written
    logic [15:0]        h_cnt;               // outputs handed off in this layer
    logic [LP-1:0]      p0_lane;             // lane of the shortcut byte
    logic [A_AW-1:0]    sk_ptr;              // shortcut word of output h_cnt
    logic [A_AW-1:0]    dp_addr, dp_pix;     // output word, start of its pixel
    logic [11:0]        dp_word;             // output word within the pixel
    logic [7:0]         p1_skip;
    logic signed [24:0] p2_sk;               // x * K, x signed
    logic [P*8-1:0]     sk_lanes;
    assign sk_addr  = sk_ptr;
    assign sk_lanes = sk_q >> {p0_lane, 3'b000};

    // the clamp, and the activation table addressed with its result, so that
    // the table's byte is ready when q is
    logic [7:0] q_c, q_o, act_q, act_m;
    always_comb begin
        if (!c_lin)
            q_c = p5_shf[47] ? 8'd0 : (|p5_shf[46:7]) ? 8'd127 : p5_shf[7:0];
        else if (p5_shf[47])
            q_c = (&p5_shf[46:7]) ? p5_shf[7:0] : 8'h80;
        else
            q_c = (|p5_shf[46:7]) ? 8'd127 : p5_shf[7:0];
    end
    generate
        if (ACT_TABLES > 0) begin : g_act
            localparam int AT_AW = $clog2(ACT_TABLES) + 8;
            logic [AT_AW-1:0] at_addr, ld_taddr;
            assign ld_taddr = AT_AW'(w_waddr);
            assign at_addr  = AT_AW'({c_asel, q_c});
            sram_sp #(.DW(8), .AW(AT_AW), .DEPTH(ACT_TABLES * 256), .FILE(ACT_FILE)) u_act (
                .clk, .we(ld_act), .be(1'b1),
                .addr(ld_act ? ld_taddr : at_addr), .wdata(w_wdata[7:0]),
                .rdata(act_m));
        end else begin : g_noact
            assign act_m = '0;
        end
        if (MEM_REG) begin : g_actr
            always_ff @(posedge clk) act_q <= act_m;
        end else begin : g_actr
            assign act_q = act_m;
        end
    endgenerate
    assign q_o = c_act ? act_q : MEM_REG ? q2 : q;

    // output word assembly: collect P bytes, then one full-word write
    logic [P*8-1:0] out_word, out_word_n;
    logic           word_full;
    always_comb begin
        for (int k = 0; k < P; k++)
            out_word_n[k*8 +: 8] = (o_cnt[LP-1:0] == LP'(k)) ? q_o : out_word[k*8 +: 8];
    end
    assign word_full = (o_cnt[LP-1:0] == LP'(P-1)) || pe[PN-1];
    // ------------------------------------------------------------- softmax
    // A row is read three times: one word per cycle for its maximum, then one
    // byte per cycle for the sum of e, then again for the outputs, with the
    // divider in between. One operation per stage, so that none of this is
    // slower than the MAC (at most two levels of the max tree a stage, which
    // covers P up to 32):
    //   max pass:   m0 word, m1 / m2 / m3 levels of the max tree, then m
    //   byte passes: b0 x  b1 d = m - x  b2 d * K  b3 t = >> KS  b4 e
    //                b5 sum += e (sum pass) or e * R as e[7:0] * R and e[15:8] * R
    //                b6 e * R + 2^30, whose bits 38:31 are y (output pass)
    // Rows are contiguous: row r starts at org + r * step_x.
    logic [A_AW-1:0]   sm_row;              // first word of the current row
    logic [11:0]       sm_cnt;              // words of the row issued in this pass
    logic [LP-1:0]     sm_lane;             // byte of a_q being processed
    logic [4:0]        mv;                  // max pass stage valid (mv[0]: a_q)
    logic              sm_first, sm_prime, sm_idone, sm_outp;
    logic [15:0]       sm_lim;              // causal: last channel row sees
    logic [11:0]       m_idx;               // word index of a_q in the max pass
    logic              b0_m, b1_m, b2_m, b3_m;  // causal: this byte is absent
    logic signed [7:0] sm_m;                // row maximum
    logic [31:0]       sm_sum;
    logic [37:0]       sm_dvd;              // dividend bits not yet brought down
    logic [32:0]       sm_rem;
    logic [23:0]       sm_r;                // R
    logic [5:0]        sm_dcnt;
    logic [P*8-1:0]    m0_w;
    // A tree, not a chain, which would set the clock, with at most two levels
    // between registers: m1 holds the maxima of the word's quarters (P <= 16:
    // one level at 8, two at 16) or of its groups of four bytes (P = 32, two
    // levels), m2 those of m1's halves (one level, or two at P = 32), m3 the
    // word's.
    localparam int M1  = P > 16 ? P / 4 : 4;            // entries of m1
    localparam int L1  = P > 16 ? 2 : LP - 2;           // levels into m1
    localparam int L2  = $clog2(M1) - 1;                // levels into m2
    logic signed [7:0] m1 [0:M1-1];
    logic signed [7:0] m1_n [0:M1-1];
    logic signed [7:0] m2 [0:1];
    logic signed [7:0] m2_n [0:1];
    logic signed [7:0] m3;
    logic signed [7:0] mp [0:P-1];
    logic signed [7:0] mq [0:M1-1];
    always_comb begin
        for (int k = 0; k < P; k++) mp[k] = m0_w[k*8 +: 8];
        for (int l = 0; l < L1; l++)              // level l leaves P >> (l + 1)
            for (int k = 0; k < P / 2; k++)
                if (k < (P >> (l + 1)))
                    mp[k] = (mp[2*k] > mp[2*k+1]) ? mp[2*k] : mp[2*k+1];
        for (int k = 0; k < M1; k++) m1_n[k] = mp[k];
    end
    always_comb begin
        for (int k = 0; k < M1; k++) mq[k] = m1[k];
        for (int l = 0; l < L2; l++)
            for (int k = 0; k < M1 / 2; k++)
                if (k < (M1 >> (l + 1)))
                    mq[k] = (mq[2*k] > mq[2*k+1]) ? mq[2*k] : mq[2*k+1];
        for (int k = 0; k < 2; k++) m2_n[k] = mq[k];
    end
    logic [9:0]        bv;                  // byte pass stage valid
    // MEM_REG: what goes into mv[0] and into b0 waits here for the data
    logic              mv_in, bv_in, b0m_in, mvm, bvm, b0mm;
    logic [11:0]       m_im;
    logic [LP-1:0]     sm_lane_m, sm_xl;
    assign mv_in  = (state == S_SM_MAX) && (sm_cnt <= c_rd_last);
    assign bv_in  = (state == S_SM_PASS) && !sm_prime && !sm_idone;
    assign b0m_in = c_causal && (16'({sm_cnt, sm_lane}) > sm_lim);
    assign sm_xl  = MEM_REG ? sm_lane_m : sm_lane;
    logic signed [7:0] b0_x;
    logic [8:0]        b1_d;
    logic [24:0]       b2_p, b3_t;
    logic [15:0]       b4_e;
    logic [31:0]       b5_lo, b5_hi;        // e[7:0] * R, e[15:8] * R
    logic [39:0]       b6_y;
    logic [LP-1:0]     sm_ob;               // output byte within the word
    logic [P*8-1:0]    sm_word, sm_word_n, sm_wdata;
    logic              sm_we;
    logic signed [7:0] sm_x;
    logic [15:0]       sm_exp;
    logic [32:0]       sm_rem2;
    assign sm_rem2 = {sm_rem[31:0], sm_dvd[37]};

    // ----------------------------------------------------------- layernorm
    // Statistics pass (b0 x, b1 |x|, b2 x^2): S1 += x at b0, S2 += x^2 at b2.
    // Then D (19 cycles), q = isqrt(D * 2^16) one bit a cycle, q shifted
    // up to bit 23, and R from the softmax divider. Output pass:
    //   b0 x  ln1 C * (x + 128)  ln2 u' = u + 2^17 = C * (x + 128) + K1
    //   ln3 u' * R as u' * R[7:0] and u' * R[14:8]
    //   ln4 u' * R + RND, RND = 2^(sh-1) + 2^(sh+13) - R * 2^17, without its
    //       low 7 bits (sh >= 7)
    //   ln5 z' = z + 2^13 = >> sh
    //   ln6 z' * M as z' * M[7:0] and z' * M[15:8]; bias - z' * 2^15
    //       (M, bias, S read for this channel)
    //   ln7 sum  ln8 >>> S  ln9 clamp
    // Every multiply is unsigned, and none has both operands wider than 9
    // bits: Yosys maps a signed multiply as one of the full output width.
    // K1 = 2^17 - S1 - 128 * C is per row, like RND.
    logic [9:0]         ln_c;               // C
    logic signed [17:0] ln_s1;
    logic [23:0]        ln_s2;
    logic [32:0]        ln_cs, ln_ss;       // C * S2, S1^2
    // C * S2 and |S1| * |S1| by shift and add, a multiplier bit a cycle
    logic [32:0]        ln_x2, ln_xs;       // S2, |S1|, shifted left
    logic [9:0]         ln_bc;              // bits of C not yet used
    logic [16:0]        ln_bs;              // bits of |S1| not yet used
    logic signed [19:0] ln_k1;              // 2^17 - S1 - 128 * C, >= 0
    logic signed [37:0] ln_rnd2;            // RND
    logic [32:0]        ln_d;               // D = C^2 * variance
    logic [47:0]        ln_rad;             // radicand bits not yet brought down
    logic [25:0]        ln_srem;
    logic [23:0]        ln_q;
    logic [4:0]         ln_sh;
    logic [3:0]         ln_sh7;             // sh - 7 (sh >= 7)
    logic [35:0]        ln_rnd;             // 2^(sh-1) + 2^(sh+13)
    logic [27:0]        ln_rem2;
    logic [25:0]        ln_trial;
    assign ln_rem2  = {ln_srem, ln_rad[47:46]};
    assign ln_trial = {ln_q, 2'b01};
    logic [17:0]        ln1_cx;
    logic [17:0]        ln2_u;              // u', 0 < u' < 2^18
    logic [25:0]        ln3_lo;
    logic [24:0]        ln3_hi;
    logic signed [37:0] ln4_sum;
    logic [30:0]        ln4_r;              // bits 37:7 of the sum (>= 0)
    assign ln4_sum  = $signed({4'b0, ln3_hi, 8'd0}) + $signed({12'b0, ln3_lo}) + ln_rnd2;
    logic [13:0]        ln5_z;              // z', |z| <= sqrt(511) * 256 < 2^13
    logic [21:0]        ln6_lo, ln6_hi;
    logic signed [33:0] ln6_b;              // bias - z' * 2^15
    logic [5:0]         ln6_s, ln7_s;
    logic signed [33:0] ln7_t, ln8_v;
    logic [7:0]         ln9_y;
    logic [8:0]         ln_ax;              // |x|
    assign ln_ax = b0_x[7] ? 9'(-$signed({b0_x[7], b0_x})) : {1'b0, b0_x};
    logic              sm_ov;               // an output byte leaves the pipeline
    logic [7:0]        sm_yb;               // ... this one
    assign sm_ov = c_ln ? bv[9] : bv[6];
    assign sm_yb = c_ln ? ln9_y : b6_y[38:31];
    logic [16:0]       ln_sq;               // x^2
    logic [14:0]       ln_r;                // R (< 2^15), a copy of sm_r
    always_comb begin
        sm_x = '0;
        for (int k = 0; k < P; k++)
            if (sm_xl == LP'(k)) sm_x = a_q[k*8 +: 8];
    end
    always_comb begin
        for (int k = 0; k < P; k++)
            sm_word_n[k*8 +: 8] = (sm_ob == LP'(k)) ? sm_yb : sm_word[k*8 +: 8];
    end
    always_comb begin
        case (b3_t[4:0])
            5'd0: sm_exp = 16'd32768;
            5'd1: sm_exp = 16'd32066;
            5'd2: sm_exp = 16'd31379;
            5'd3: sm_exp = 16'd30706;
            5'd4: sm_exp = 16'd30048;
            5'd5: sm_exp = 16'd29405;
            5'd6: sm_exp = 16'd28774;
            5'd7: sm_exp = 16'd28158;
            5'd8: sm_exp = 16'd27554;
            5'd9: sm_exp = 16'd26964;
            5'd10: sm_exp = 16'd26386;
            5'd11: sm_exp = 16'd25821;
            5'd12: sm_exp = 16'd25268;
            5'd13: sm_exp = 16'd24726;
            5'd14: sm_exp = 16'd24196;
            5'd15: sm_exp = 16'd23678;
            5'd16: sm_exp = 16'd23170;
            5'd17: sm_exp = 16'd22674;
            5'd18: sm_exp = 16'd22188;
            5'd19: sm_exp = 16'd21713;
            5'd20: sm_exp = 16'd21247;
            5'd21: sm_exp = 16'd20792;
            5'd22: sm_exp = 16'd20347;
            5'd23: sm_exp = 16'd19911;
            5'd24: sm_exp = 16'd19484;
            5'd25: sm_exp = 16'd19066;
            5'd26: sm_exp = 16'd18658;
            5'd27: sm_exp = 16'd18258;
            5'd28: sm_exp = 16'd17867;
            5'd29: sm_exp = 16'd17484;
            5'd30: sm_exp = 16'd17109;
            5'd31: sm_exp = 16'd16743;
            default: sm_exp = 16'd0;
        endcase
    end

    // kvt: every output byte is written on its own, to byte kt_col of its
    // output channel's pixel
    logic [A_AW-1:0] kt_addr;            // word of the current output byte
    logic [11:0]     kt_col;             // tok_pos + output pixel
    logic [11:0]     kt_ch;              // output channel
    // kv: dst_base + tok_pos * dst_pstride, by shift and add
    logic [A_AW-1:0] kv_acc, kv_md;
    logic [11:0]     kv_mr;
    assign dst_we    = c_pool ? pw_v : (c_smax || c_ln) ? sm_we :
                       c_kvt ? pv[PN-1] : (pv[PN-1] && word_full);
    assign dst_addr  = c_kvt ? kt_addr : dp_addr;
    assign dst_data  = c_pool ? pw_data : (c_smax || c_ln) ? sm_wdata :
                       c_kvt ? {P{q_o}} : out_word_n;
    assign dst_be    = c_kvt ? P'(1) << kt_col[LP-1:0] : '1;

    logic signed [31:0] best;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            layer       <= '0;
            och         <= '0;
            px          <= '0;
            py          <= '0;
            kcw         <= '0;
            kx          <= '0;
            kr          <= '0;
            ix0         <= '0;
            iy0         <= '0;
            ix_cur      <= '0;
            iy_cur      <= '0;
            a_ptr       <= '0;
            pix_base    <= '0;
            row_base    <= '0;
            w_ptr       <= '0;
            w_chan      <= '0;
            w_lc        <= '0;
            w_lch       <= '0;
            wl_free_r   <= '0;
            b_ptr       <= '0;
            c_kw_last   <= '0;
            c_kh_last   <= '0;
            c_pad       <= '0;
            c_stride    <= '0;
            c_rd_last   <= '0;
            c_pix_step  <= '0;
            c_row_step  <= '0;
            c_step_x    <= '0;
            c_step_y    <= '0;
            c_org       <= '0;
            c_in_w      <= '0;
            c_in_h      <= '0;
            c_ow_last   <= '0;
            c_oh_last   <= '0;
            c_ch_last   <= '0;
            c_w_base    <= '0;
            c_w_off     <= '0;
            c_b_base    <= '0;
            c_pool      <= 1'b0;
            c_last      <= 1'b0;
            c_lin       <= 1'b0;
            c_wsen      <= 1'b0;
            c_eye       <= 1'b0;
            c_wsb       <= '0;
            c_wcs       <= '0;
            c_dbase     <= '0;
            c_dps       <= '0;
            c_skbase    <= '0;
            c_dw_last   <= '0;
            c_smax      <= 1'b0;
            c_smks      <= '0;
            c_ln        <= 1'b0;
            c_w4        <= 1'b0;
            c_causal    <= 1'b0;
            c_rms       <= 1'b0;
            c_act       <= 1'b0;
            c_asel      <= '0;
            c_kv        <= 1'b0;
            c_kvt       <= 1'b0;
            tpos        <= '0;
            sm_lim      <= '0;
            kt_addr     <= '0;
            kt_col      <= '0;
            kt_ch       <= '0;
            kv_acc      <= '0;
            kv_md       <= '0;
            kv_mr       <= '0;
            ln_c        <= '0;
            ln_s1       <= '0;
            ln_s2       <= '0;
            ln_cs       <= '0;
            ln_ss       <= '0;
            ln_x2       <= '0;
            ln_xs       <= '0;
            ln_bc       <= '0;
            ln_bs       <= '0;
            ln_sh7      <= '0;
            ln_k1       <= '0;
            ln_rnd2     <= '0;
            ln_sq       <= '0;
            ln_r        <= '0;
            ln_d        <= '0;
            ln_rad      <= '0;
            ln_srem     <= '0;
            ln_q        <= '0;
            ln_sh       <= '0;
            ln_rnd      <= '0;
            ln1_cx      <= '0;
            ln2_u       <= '0;
            ln3_lo      <= '0;
            ln3_hi      <= '0;
            ln4_r       <= '0;
            ln5_z       <= '0;
            ln6_lo      <= '0;
            ln6_hi      <= '0;
            ln6_b       <= '0;
            ln6_s       <= '0;
            ln7_s       <= '0;
            ln7_t       <= '0;
            ln8_v       <= '0;
            ln9_y       <= '0;
            sm_row      <= '0;
            sm_cnt      <= '0;
            sm_lane     <= '0;
            mv          <= '0;
            m0_w        <= '0;
            for (int k = 0; k < M1; k++) m1[k] <= '0;
            for (int k = 0; k < 2; k++) m2[k] <= '0;
            m3          <= '0;
            bv          <= '0;
            b0_x        <= '0;
            b1_d        <= '0;
            b2_p        <= '0;
            b3_t        <= '0;
            b4_e        <= '0;
            b5_lo       <= '0;
            b5_hi       <= '0;
            b6_y        <= '0;
            sm_first    <= 1'b0;
            sm_prime    <= 1'b0;
            sm_idone    <= 1'b0;
            sm_outp     <= 1'b0;
            sm_m        <= '0;
            sm_sum      <= '0;
            sm_dvd      <= '0;
            sm_rem      <= '0;
            sm_r        <= '0;
            sm_dcnt     <= '0;
            sm_ob       <= '0;
            sm_word     <= '0;
            sm_wdata    <= '0;
            sm_we       <= 1'b0;
            v0          <= 1'b0;
            vm          <= 1'b0;
            fm          <= 1'b0;
            lm          <= 1'b0;
            em          <= 1'b0;
            zm          <= 1'b0;
            ehm         <= 1'b0;
            elm         <= '0;
            whm         <= 1'b0;
            mvm         <= 1'b0;
            bvm         <= 1'b0;
            b0mm        <= 1'b0;
            m_im        <= '0;
            sm_lane_m   <= '0;
            h2_lane     <= '0;
            q2          <= '0;
            w_hd        <= 1'b0;
            v1          <= 1'b0;
            v2          <= 1'b0;
            v3          <= 1'b0;
            f0          <= 1'b0;
            f1          <= 1'b0;
            f2          <= 1'b0;
            f3          <= 1'b0;
            l0          <= 1'b0;
            l1          <= 1'b0;
            l2          <= 1'b0;
            l3          <= 1'b0;
            e0          <= 1'b0;
            e1          <= 1'b0;
            e2          <= 1'b0;
            e3          <= 1'b0;
            z0          <= 1'b0;
            eh0         <= 1'b0;
            el0         <= '0;
            w_r         <= '0;
            a_r         <= '0;
            par_r0      <= '0;
            par_r1      <= '0;
            par_r2      <= '0;
            dot_r       <= '0;
            acc         <= '0;
            pool_acc    <= '0;
            pw_data     <= '0;
            pw_v        <= 1'b0;
            pv          <= '0;
            pe          <= '0;
            p0_acc      <= '0;
            p0_m        <= '0;
            p0_s        <= '0;
            h_cnt       <= '0;
            p0_lane     <= '0;
            sk_ptr      <= '0;
            dp_addr     <= '0;
            dp_pix      <= '0;
            dp_word     <= '0;
            p1_skip     <= '0;
            p2_sk       <= '0;
            c_sken      <= 1'b0;
            c_src       <= '0;
            c_dst       <= '0;
            c_skb       <= '0;
            c_skm       <= '0;
            p1_s        <= '0;
            p2_s        <= '0;
            p3_s        <= '0;
            p4_s        <= '0;
            for (int i = 0; i < 4; i++) p1_pp[i] <= '0;
            p2_hi       <= '0;
            p2_lo       <= '0;
            p3_prod     <= '0;
            p3_rc       <= '0;
            p4_rnd      <= '0;
            p5_shf      <= '0;
            q           <= '0;
            o_cnt       <= '0;
            out_word    <= '0;
            best        <= '0;
            busy        <= 1'b0;
            done        <= 1'b0;
            class_idx   <= '0;
            logit_valid <= 1'b0;
            logit_idx   <= '0;
            logit_data  <= '0;
        end else begin
            done        <= 1'b0;
            logit_valid <= 1'b0;

            // ------------------------------------------------------ softmax
            mvm       <= mv_in;
            bvm       <= bv_in;
            b0mm      <= b0m_in;
            m_im      <= sm_cnt;
            sm_lane_m <= sm_lane;
            mv <= {mv[3:0], MEM_REG ? mvm : mv_in};
            m_idx <= MEM_REG ? m_im : sm_cnt;
            if (mv[0])
                for (int k = 0; k < P; k++)
                    m0_w[k*8 +: 8] <= (c_causal && 16'({m_idx, LP'(k)}) > sm_lim)
                                      ? 8'h80 : a_q[k*8 +: 8];
            if (mv[1])
                for (int k = 0; k < M1; k++) m1[k] <= m1_n[k];
            if (mv[2])
                for (int k = 0; k < 2; k++) m2[k] <= m2_n[k];
            if (mv[3]) m3 <= (m2[0] > m2[1]) ? m2[0] : m2[1];

            bv <= {bv[8:0], MEM_REG ? bvm : bv_in};
            sm_we <= sm_ov && sm_outp && (sm_ob == LP'(P-1));
            b0_x <= sm_x;
            b0_m <= MEM_REG ? b0mm : b0m_in;
            if (bv[0]) b1_m <= b0_m;
            if (bv[1]) b2_m <= b1_m;
            if (bv[2]) b3_m <= b2_m;
            if (bv[0]) begin
                if (c_ln) b1_d <= ln_ax;
                else      b1_d <= 9'($signed(sm_m) - b0_x);
            end
            if (bv[1]) b2_p <= b1_d * c_skm;
            if (bv[1]) ln_sq <= b1_d * b1_d;
            ln_r <= sm_r[14:0];
            if (bv[2]) b3_t <= b2_p >> c_smks;
            // e = EXP2[t % 32] >> (t / 32), 0 once t / 32 >= 16
            if (bv[3]) b4_e <= (b3_m || |b3_t[24:9]) ? 16'd0 : sm_exp >> b3_t[8:5];
            if (bv[4] && !sm_outp && !c_ln) sm_sum <= sm_sum + 32'(b4_e);
            if (bv[4]) begin
                b5_lo <= b4_e[7:0]  * sm_r;
                b5_hi <= b4_e[15:8] * sm_r;
            end
            if (bv[5]) b6_y <= (40'(b5_hi) << 8) + 40'(b5_lo) + (40'd1 << 30);
            // layernorm statistics
            if (bv[0] && !sm_outp && !c_rms) ln_s1 <= ln_s1 + 18'(b0_x);
            if (bv[2] && !sm_outp) ln_s2 <= ln_s2 + 24'(ln_sq);
            // layernorm output
            // RND, once R is known (rows do not overlap)
            ln_rnd2 <= $signed({2'b0, ln_rnd}) - $signed({6'b0, ln_r, 17'd0});
            if (bv[0]) ln1_cx <= {~b0_x[7], b0_x[6:0]} * ln_c;
            if (bv[1]) ln2_u  <= 18'(ln1_cx + 18'(ln_k1));
            // R < 2^15
            if (bv[2]) begin
                ln3_lo <= ln_r[7:0]  * ln2_u;
                ln3_hi <= ln_r[14:8] * ln2_u;
            end
            if (bv[3]) ln4_r  <= ln4_sum[37:7];
            if (bv[4]) ln5_z  <= 14'(ln4_r >> ln_sh7);
            // b_ptr addresses the channel at ln5, so b_q is its parameter word
            // (the channel at ln4 with MEM_REG, where b_q takes a cycle more)
            if (bv[MEM_REG ? 3 : 4] && sm_outp && c_ln) b_ptr <= b_ptr + 1'b1;
            if (bv[5]) begin
                ln6_lo <= b_q[39:32] * ln5_z;
                ln6_hi <= b_q[47:40] * ln5_z;
                ln6_b  <= 34'($signed(b_q[31:0])) - $signed({5'b0, ln5_z, 15'd0});
                ln6_s  <= b_q[53:48];
            end
            if (bv[6]) begin
                ln7_t <= $signed({4'b0, ln6_hi, 8'd0}) + $signed({12'b0, ln6_lo}) + ln6_b;
                ln7_s <= ln6_s;
            end
            if (bv[7]) ln8_v <= ln7_t >>> ln7_s;
            if (bv[8]) begin
                if (ln8_v > 34'sd127)                      ln9_y <= 8'd127;
                else if (!c_lin && ln8_v < 34'sd0)         ln9_y <= 8'd0;
                else if (ln8_v < -34'sd128)                ln9_y <= 8'h80;
                else                                       ln9_y <= ln8_v[7:0];
            end
            if (sm_ov && sm_outp) begin
                sm_ob    <= sm_ob + 1'b1;
                sm_word  <= (sm_ob == LP'(P-1)) ? '0 : sm_word_n;
                sm_wdata <= sm_word_n;
            end

            // ------------------------------------------------ MAC pipeline
            vm  <= iss;
            fm  <= iss && mac_first;
            lm  <= iss && mac_last;
            em  <= iss && mac_last && layer_end;
            zm  <= oob;
            whm <= w_ptr[0];
            ehm <= (kcw == 12'(px[7:LP]));
            elm <= px[LP-1:0];
            v0 <= MEM_REG ? vm : iss;
            w_hd <= MEM_REG ? whm : w_ptr[0];   // with the address: w_q arrives with it
            f0 <= MEM_REG ? fm : iss && mac_first;
            l0 <= MEM_REG ? lm : iss && mac_last;
            e0 <= MEM_REG ? em : iss && mac_last && layer_end;
            z0 <= MEM_REG ? zm : oob;
            v1 <= v0;  f1 <= f0;  l1 <= l0;  e1 <= e0;
            v2 <= v1;  f2 <= f1;  l2 <= l1;  e2 <= e1;
            v3 <= v2;  f3 <= f2;  l3 <= l2;  e3 <= e2;
            eh0 <= MEM_REG ? ehm : (kcw == 12'(px[7:LP]));
            el0 <= MEM_REG ? elm : px[LP-1:0];
            if (v0) begin
                w_r <= w_op;
                if (z0)         a_r <= '0;
                else if (c_eye) a_r <= eh0 ? (P*8)'(1) << {el0, 3'b000} : '0;
                else            a_r <= a_q;
            end
            // b_q holds this output's parameters only in the cycle its first
            // word is at stage 0 (windows can be a single word long)
            if (v0 && f0) par_r0 <= b_q;
            if (v1 && f1) par_r1 <= par_r0;
            if (v2 && f2) par_r2 <= par_r1;
            if (v2) dot_r <= dot;
            if (v3) acc   <= acc_y;

            // ----------------------------------------------------- pooling
            pw_v <= v1 && l1 && c_pool;
            if (v1 && c_pool) begin
                pool_acc <= pool_y;
                if (l1) pw_data <= pool_y;
            end
            if (pw_v) o_cnt <= o_cnt + 16'd1;

            if (c_kvt && pv[PN-1]) begin
                if (kt_ch == c_ch_last) begin
                    kt_ch   <= '0;
                    kt_col  <= kt_col + 12'd1;
                    kt_addr <= c_dbase + A_AW'((kt_col + 12'd1) >> LP);
                end else begin
                    kt_ch   <= kt_ch + 12'd1;
                    kt_addr <= kt_addr + c_dps;
                end
            end
            // output words go to dst_base onward, dst_pstride apart per pixel
            if (dst_we) begin
                if (dp_word == c_dw_last) begin
                    dp_word <= '0;
                    dp_pix  <= dp_pix + c_dps;
                    dp_addr <= dp_pix + c_dps;
                end else begin
                    dp_word <= dp_word + 12'd1;
                    dp_addr <= dp_addr + 1'b1;
                end
            end

            // ----------------------------------------------- post pipeline
            pv <= {pv[PN-2:1], pv[0] & ~c_last, handoff};
            pe <= {pe[PN-2:0], e3};
            if (handoff) begin
                p0_acc <= acc_y;
                p0_m    <= par_r2[47:32];
                p0_s    <= par_r2[53:48];
                p0_lane <= h_cnt[LP-1:0];
                h_cnt   <= h_cnt + 16'd1;
                if (!MEM_REG && h_cnt[LP-1:0] == LP'(P-1)) sk_ptr <= sk_ptr + 1'b1;
            end
            // MEM_REG: the shortcut word is addressed a stage sooner
            if (MEM_REG && v2 && l2 && !c_pool) begin
                h2_lane <= h2_lane + 1'b1;
                if (h2_lane == LP'(P-1)) sk_ptr <= sk_ptr + 1'b1;
            end
            if (pv[0]) begin
                p1_pp[3] <= $signed({p0_acc[31], p0_acc[31:24]}) * $signed({1'b0, p0_m});
                p1_pp[2] <= $signed({1'b0, p0_acc[23:16]}) * $signed({1'b0, p0_m});
                p1_pp[1] <= $signed({1'b0, p0_acc[15:8]})  * $signed({1'b0, p0_m});
                p1_pp[0] <= $signed({1'b0, p0_acc[7:0]})   * $signed({1'b0, p0_m});
                p1_s     <= p0_s;
                p1_skip  <= sk_lanes[7:0];        // the word read at hand-off
            end
            if (pv[1]) begin
                p2_hi <= (35'(p1_pp[3]) <<< 8) + 35'(p1_pp[2]);
                p2_lo <= (35'(p1_pp[1]) <<< 8) + 35'(p1_pp[0]);
                p2_s  <= p1_s;
                p2_sk <= $signed(p1_skip) * $signed({1'b0, c_skm});
            end
            if (pv[2]) begin
                p3_prod <= (48'(p2_hi) <<< 16) + 48'(p2_lo);
                p3_rc   <= c_sken ? (48'(p2_sk) + 48'sd8192) <<< (p2_s - 6'(SKIP_SHIFT))
                                  : 48'sd1 <<< (p2_s - 6'd1);
                p3_s    <= p2_s;
            end
            if (pv[3]) begin
                p4_rnd <= p3_prod + p3_rc;
                p4_s   <= p3_s;
            end
            if (pv[4]) p5_shf <= p4_rnd >>> p4_s;
            // ReLU: negative -> 0; any bit above bit 6 set -> saturate at 127.
            // Linear: saturate at -128 / 127 unless bits 47..7 are all equal.
            if (pv[5]) q <= q_c;
            if (pv[6]) q2 <= q;
            if (pv[PN-1]) begin
                out_word <= word_full ? '0 : out_word_n;
                o_cnt    <= o_cnt + 16'd1;
            end

            // last layer: the sum itself is the result
            if (pv[0] && c_last) begin
                logit_valid <= 1'b1;
                logit_idx   <= o_cnt[11:0];
                logit_data  <= p0_acc;
                o_cnt       <= o_cnt + 16'd1;
                if (o_cnt == '0 || p0_acc > best) begin
                    best      <= p0_acc;
                    class_idx <= o_cnt[11:0];
                end
            end

            // --------------------------------------------------- front end
            case (state)
                S_IDLE: if (start) begin
                    layer <= '0;
                    tpos  <= tok_pos;
                    busy  <= 1'b1;
                    state <= S_FETCH;
                end

                // the layer table is a synchronous memory: one cycle to read
                // (two with MEM_REG)
                S_FETCH: begin
                    if (MEM_REG) state <= S_FETCH2;
                    else         state <= S_LOAD;
                end
                S_FETCH2: state <= S_LOAD;

                S_LOAD: begin
                    c_kw_last  <= cfg[3:0] - 4'd1;
                    c_kh_last  <= cfg[7:4] - 4'd1;
                    c_rd_last  <= cfg[19:8] - 12'd1;
                    c_pix_step <= cfg[31:20];
                    c_row_step <= cfg[43:32];
                    c_step_x   <= cfg[55:44];
                    c_step_y   <= 16'(cfg[67:56]);
                    c_causal   <= cfg[68];
                    c_org      <= 16'(cfg[80:69]);
                    c_kv       <= cfg[81];
                    c_kvt      <= cfg[82];
                    c_rms      <= cfg[83];
                    c_act      <= cfg[84];
                    c_asel     <= cfg[87:85];
                    c_in_w     <= cfg[95:88];
                    c_in_h     <= cfg[103:96];
                    c_pad      <= cfg[107:104];
                    c_stride   <= cfg[111:108];
                    c_ow_last  <= cfg[119:112] - 8'd1;
                    c_oh_last  <= cfg[127:120] - 8'd1;
                    c_ch_last  <= cfg[139:128] - 12'd1;
                    c_w_base   <= cfg[159:140];
                    c_b_base   <= cfg[171:160];
                    c_pool     <= cfg[172];
                    c_last     <= cfg[173];
                    c_src      <= cfg[175:174];
                    c_dst      <= cfg[177:176];
                    c_skb      <= cfg[179:178];
                    c_sken     <= cfg[180];
                    c_skm      <= cfg[196:181];
                    c_lin      <= cfg[197];
                    c_wsen     <= cfg[198];
                    c_wsb      <= cfg[200:199];
                    c_wcs      <= cfg[212:201];
                    c_eye      <= cfg[213];
                    c_dbase    <= cfg[214 +: A_AW];
                    c_dps      <= cfg[226 +: A_AW];
                    c_skbase   <= cfg[238 +: A_AW];
                    c_smax     <= cfg[250];
                    c_smks     <= cfg[254:251];
                    c_ln       <= cfg[255];
                    c_w4       <= cfg[256];
                    ln_c       <= cfg[137:128];
                    // words per output pixel: pooling counts words, else bytes
                    if (cfg[172]) c_dw_last <= cfg[139:128] - 12'd1;
                    else          c_dw_last <= (cfg[139:128] - 12'd1) >> LP;
                    if (W_EXT) state <= S_WWAIT;
                    else       state <= S_LAYER;
                end

                // the host counts wl_free from the new layer's first word
                // from the cycle after it hands it over, so it must be 0 by then
                S_WWAIT: begin
                    wl_free_r <= '0;
                    if (wl_ready) begin
                        c_w_off <= wl_off;
                        state   <= S_LAYER;
                    end
                end

                S_LAYER: begin
                    w_ptr    <= w_origin;
                    w_chan   <= w_origin;
                    w_lc     <= '0;
                    w_lch    <= '0;
                    b_ptr    <= c_b_base[B_AW-1:0];
                    sk_ptr   <= c_skbase;
                    dp_addr  <= c_dbase;
                    dp_pix   <= c_dbase;
                    dp_word  <= '0;
                    och      <= '0;
                    px       <= '0;
                    py       <= '0;
                    kcw      <= '0;
                    kx       <= '0;
                    kr       <= '0;
                    ix0      <= neg_pad;
                    iy0      <= neg_pad;
                    ix_cur   <= neg_pad;
                    iy_cur   <= neg_pad;
                    a_ptr    <= c_org[A_AW-1:0];
                    pix_base <= c_org[A_AW-1:0];
                    row_base <= c_org[A_AW-1:0];
                    o_cnt    <= '0;
                    h_cnt    <= '0;
                    h2_lane  <= '0;
                    out_word <= '0;
                    sm_row   <= c_org[A_AW-1:0];
                    sm_cnt   <= '0;
                    sm_first <= 1'b1;
                    sm_lane  <= '0;
                    sm_prime <= 1'b1;
                    sm_idone <= 1'b0;
                    sm_outp  <= 1'b0;
                    ln_s1    <= '0;
                    ln_s2    <= '0;
                    sm_lim   <= 16'(tpos);
                    kt_col   <= tpos;
                    kt_ch    <= '0;
                    kt_addr  <= c_dbase + A_AW'(tpos >> LP);
                    kv_acc   <= '0;
                    kv_md    <= c_dps;
                    kv_mr    <= tpos;
                    if (c_smax)    state <= S_SM_MAX;
                    else if (c_ln) state <= S_SM_PASS;   // statistics pass
                    else if (c_kv) state <= S_KVOFF;
                    else           state <= S_MAC;
                end

                // kv: the first output pixel goes to row tok_pos
                S_KVOFF: begin
                    if (kv_mr == '0) begin
                        dp_addr <= c_dbase + kv_acc;
                        dp_pix  <= c_dbase + kv_acc;
                        state   <= S_MAC;
                    end else begin
                        if (kv_mr[0]) kv_acc <= kv_acc + kv_md;
                        kv_md <= kv_md << 1;
                        kv_mr <= kv_mr >> 1;
                    end
                end

                // softmax, pass 1: the row's maximum, a word per cycle
                S_SM_MAX: begin
                    if (sm_cnt <= c_rd_last) begin
                        a_ptr  <= a_ptr + 1'b1;
                        sm_cnt <= sm_cnt + 12'd1;
                    end
                    if (mv[4]) begin
                        if (sm_first || m3 > sm_m) sm_m <= m3;
                        sm_first <= 1'b0;
                    end
                    if (sm_cnt > c_rd_last && mv == '0 && !(MEM_REG && mvm)) begin
                        a_ptr    <= sm_row;
                        sm_cnt   <= '0;
                        sm_lane  <= '0;
                        sm_prime <= 1'b1;
                        sm_idone <= 1'b0;
                        sm_outp  <= 1'b0;
                        sm_sum   <= '0;
                        state    <= S_SM_PASS;
                    end
                end

                // softmax, passes 2 and 3: a byte per cycle into b0. The next
                // word is addressed while the last byte of this one is used.
                S_SM_PASS: begin
                    if (sm_prime) begin
                        sm_prime <= 1'b0;
                    end else if (!sm_idone) begin
                        if (sm_lane == LP'(P-2)) a_ptr <= a_ptr + 1'b1;
                        sm_lane <= sm_lane + 1'b1;
                        if (sm_lane == LP'(P-1)) begin
                            sm_cnt <= sm_cnt + 12'd1;
                            if (sm_cnt == c_rd_last) sm_idone <= 1'b1;
                        end
                    // (with MEM_REG too: a row has at least P bytes, so bv is
                    // not empty while the last one waits for its data)
                    end else if (bv == '0 && !sm_we) begin
                        if (!sm_outp && c_ln) begin
                            state <= S_LN_D;
                        end else if (!sm_outp) begin
                            sm_dvd  <= 38'd127 << 31;
                            sm_rem  <= '0;
                            sm_dcnt <= 6'd37;
                            state   <= S_SM_DIV;
                        end else if (col_end && py == c_oh_last) begin
                            state <= S_DRAIN;
                        end else begin
                            if (!col_end) begin
                                px <= px + 8'd1;
                            end else begin
                                px <= '0;
                                py <= py + 8'd1;
                            end
                            sm_row   <= sm_row + c_step_x[A_AW-1:0];
                            sm_lim   <= sm_lim + 16'd1;
                            a_ptr    <= sm_row + c_step_x[A_AW-1:0];
                            sm_cnt   <= '0;
                            sm_first <= 1'b1;
                            sm_lane  <= '0;
                            sm_prime <= 1'b1;
                            sm_idone <= 1'b0;
                            sm_outp  <= 1'b0;
                            ln_s1    <= '0;
                            ln_s2    <= '0;
                            if (c_ln) state <= S_SM_PASS;
                            else      state <= S_SM_MAX;
                        end
                    end
                end

                // layernorm: D = C * S2 - S1^2 (and K1). The two products are
                // made by shift and add over 17 cycles: once a row, no
                // multiplier needed.
                S_LN_D: begin
                    ln_x2   <= 33'(ln_s2);
                    ln_xs   <= 33'(ln_s1[17] ? 17'(-ln_s1) : ln_s1[16:0]);
                    ln_bs   <= ln_s1[17] ? 17'(-ln_s1) : ln_s1[16:0];
                    ln_bc   <= ln_c;
                    ln_cs   <= '0;
                    ln_ss   <= '0;
                    ln_k1   <= 20'sd131072 - 20'(ln_s1) - $signed({3'b0, ln_c, 7'd0});
                    sm_dcnt <= 6'd16;
                    state   <= S_LN_MUL;
                end
                S_LN_MUL: begin
                    if (ln_bc[0]) ln_cs <= ln_cs + ln_x2;
                    if (ln_bs[0]) ln_ss <= ln_ss + ln_xs;
                    ln_x2   <= ln_x2 << 1;
                    ln_xs   <= ln_xs << 1;
                    ln_bc   <= ln_bc >> 1;
                    ln_bs   <= ln_bs >> 1;
                    sm_dcnt <= sm_dcnt - 6'd1;
                    if (sm_dcnt == '0) state <= S_LN_D4;
                end
                S_LN_D4: begin
                    ln_d    <= ln_cs - ln_ss;
                    ln_rad  <= {ln_cs[31:0] - ln_ss[31:0], 16'd0};
                    ln_srem <= '0;
                    ln_q    <= '0;
                    sm_dcnt <= 6'd23;
                    state   <= S_LN_SQ;
                end
                // q = isqrt(D * 2^16), one root bit a cycle
                S_LN_SQ: begin
                    if (ln_rem2 >= 28'(ln_trial)) begin
                        ln_srem <= 26'(ln_rem2 - 28'(ln_trial));
                        ln_q    <= {ln_q[22:0], 1'b1};
                    end else begin
                        ln_srem <= 26'(ln_rem2);
                        ln_q    <= {ln_q[22:0], 1'b0};
                    end
                    ln_rad  <= ln_rad << 2;
                    sm_dcnt <= sm_dcnt - 6'd1;
                    ln_sh   <= 5'd22;
                    if (sm_dcnt == '0) begin
                        if (ln_d == '0) begin
                            // a constant row: z = 0
                            sm_r     <= '0;
                            ln_rnd   <= (36'd1 << 21) + (36'd1 << 35);
                            ln_sh7   <= 4'd15;
                            a_ptr    <= sm_row;
                            sm_cnt   <= '0;
                            sm_lane  <= '0;
                            sm_prime <= 1'b1;
                            sm_idone <= 1'b0;
                            sm_outp  <= 1'b1;
                            sm_ob    <= '0;
                            sm_word  <= '0;
                            b_ptr    <= c_b_base[B_AW-1:0];
                            state    <= S_SM_PASS;
                        end else begin
                            state <= S_LN_NORM;
                        end
                    end
                end
                // shift q up to bit 23, then R = floor((2^38 - 1) / q)
                S_LN_NORM: begin
                    if (!ln_q[23]) begin
                        ln_q  <= ln_q << 1;
                        ln_sh <= ln_sh - 5'd1;
                    end else begin
                        sm_sum  <= 32'(ln_q);
                        sm_dvd  <= '1;
                        sm_rem  <= '0;
                        sm_dcnt <= 6'd37;
                        ln_rnd  <= (36'd1 << (ln_sh - 5'd1)) + (36'd1 << (6'(ln_sh) + 6'd13));
                        ln_sh7  <= 4'(ln_sh - 5'd7);
                        state   <= S_SM_DIV;
                    end
                end

                // softmax: R = floor(127 * 2^31 / sum), one quotient bit a cycle
                S_SM_DIV: begin
                    if (sm_rem2 >= 33'(sm_sum)) begin
                        sm_rem <= sm_rem2 - 33'(sm_sum);
                        sm_r   <= {sm_r[22:0], 1'b1};
                    end else begin
                        sm_rem <= sm_rem2;
                        sm_r   <= {sm_r[22:0], 1'b0};
                    end
                    sm_dvd  <= sm_dvd << 1;
                    sm_dcnt <= sm_dcnt - 6'd1;
                    if (sm_dcnt == '0) begin
                        a_ptr    <= sm_row;
                        sm_cnt   <= '0;
                        sm_lane  <= '0;
                        sm_prime <= 1'b1;
                        sm_idone <= 1'b0;
                        sm_outp  <= 1'b1;
                        sm_ob    <= '0;
                        sm_word  <= '0;
                        b_ptr    <= c_b_base[B_AW-1:0];
                        state    <= S_SM_PASS;
                    end
                end

                // Walk the window one word per cycle. A kernel's words are
                // read in order; kernels start w_cstride apart (for weights
                // in the weight memory, that is the kernel's length). On the
                // last word, every counter moves on to the next output so that
                // its first word follows in the very next cycle.
                S_MAC: if (!w_stall) begin
                    w_ptr <= w_inc;
                    w_lc  <= w_lc + 1'b1;
                    // on the last pixel, the words up to this one are done
                    // with once it is read, which is now: the host can write
                    // over it at the next edge at the earliest (a w4 word is
                    // read twice, low nibbles first)
                    if (w_ring && col_end && py == c_oh_last) wl_free_r <= w_lfree;
                    if (mac_last) begin
                        w_ptr  <= w_knext;
                        w_chan <= w_knext;
                        w_lc   <= w_lnext;
                        w_lch  <= w_lnext;
                        kcw      <= '0;
                        kx       <= '0;
                        kr       <= '0;
                        a_ptr    <= a_start;
                        pix_base <= pix_next;
                        ix0      <= ix0_next;
                        iy0      <= iy0_next;
                        ix_cur   <= ix0_next;
                        iy_cur   <= iy0_next;
                        och      <= och_next;
                        if (!ch_end) begin
                            // next output of the same pixel
                            b_ptr <= b_ptr + 1'b1;
                        end else begin
                            // next output pixel: same kernels, shifted window
                            w_ptr  <= w_origin;
                            w_chan <= w_origin;
                            w_lc   <= '0;
                            w_lch  <= '0;
                            b_ptr <= c_b_base[B_AW-1:0];
                            if (!col_end) begin
                                px <= px + 8'd1;
                            end else begin
                                px       <= '0;
                                py       <= py + 8'd1;
                                row_base <= pix_next;
                            end
                        end
                        if (layer_end) state <= S_DRAIN;
                    end else if (row_end) begin
                        kcw    <= '0;
                        kx     <= '0;
                        kr     <= kr + 4'd1;
                        a_ptr  <= a_ptr + c_row_step[A_AW-1:0];
                        ix_cur <= ix0;
                        iy_cur <= iy_cur + 9'sd1;
                    end else if (pix_end) begin
                        kcw    <= '0;
                        kx     <= kx + 4'd1;
                        a_ptr  <= a_ptr + c_pix_step[A_AW-1:0];
                        ix_cur <= ix_cur + 9'sd1;
                    end else begin
                        kcw   <= kcw + 12'd1;
                        a_ptr <= a_ptr + 1'b1;
                    end
                end

                // end of layer: the next layer reads the buffer this one is
                // still writing, so let everything in flight finish first
                S_DRAIN: if (!(MEM_REG && vm) && !v0 && !v1 && !v2 && !v3 && !pw_v && pv == '0) state <= S_NEXT;

                S_NEXT: begin
                    if (c_last || layer == num_layers - 1'b1) begin
                        state <= S_DONE;
                    end else begin
                        layer <= layer + 1'b1;
                        state <= S_FETCH;
                    end
                end

                // the host may start over (an upload) while idle: free nothing
                S_DONE: begin
                    wl_free_r <= '0;
                    done  <= 1'b1;
                    busy  <= 1'b0;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
