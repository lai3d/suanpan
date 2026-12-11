// Self-checking testbench: runs N MNIST test images through the accelerator
// and compares every logit and the predicted class against the bit-exact
// integer golden model exported by model/train.py. The network (layer table,
// weights, input size) comes entirely from the memory images, so the same
// testbench runs any architecture the exporter produces.
//
//   +MEM=<dir>   directory with the exported images (default build/cnn)
//   +N=<count>   number of images to run (default 100)
//   +VCD         dump waves to build/tb.vcd
//
// Inputs run in order and the activation buffers are not cleared between
// them, so a network with a KV cache sees the tokens of a sequence one
// inference after another; tokpos.hex gives each input's position.
//
// WEXT (compile with -DWEXT): the accelerator is built with W_EXT = 1, and
// the testbench plays the host that loads each layer's weights from wseg.hex
// into the weight memory while the accelerator waits, as the FPGA wrapper
// does from SDRAM. The memory is a ring of 2^W_AW - 1 words (not a power of
// two, so the wrap is a compare, not dropped carries): each layer goes where
// the last one ended, and the address wraps within layers too once the
// weights of all inputs run have passed its end. The weight memory starts as
// X, so a word read that was not loaded shows up as a mismatch.
//
// DDR3 (compile with -DDDR3, fpga/ddr3_fetch.sv and tb/ddr3_model.sv): the
// same accelerator, loaded by ddr3_fetch from a model of the DDR3 IP's user
// side. The testbench first uploads weights.hex through the fetcher, and
// uploads it again before the second half of the inputs, one word further
// on, while the fetcher may have reads in flight: those are for the same
// words, so only at a new address do they come out wrong if not dropped. The ring has W_RING words (-DW_RING=, default
// 2^W_AW - 1); the largest layer is the smallest ring that works.
//   +DDR3_SEED=<n>  the model's random stalls (default 1)
//   +DDR3_ORG=<n>   DDR3 word address of weight word 0 (default 0); odd
//                   values put segments mid-beat, which no network does
//
// LOAD (compile with -DLOAD): the accelerator is built with LOAD = 1 and
// nothing is preloaded: the testbench writes the weights, the parameters,
// the activation tables and the constant tensors through the host's write
// port (ld_sel) before the first input, as a chip's host must. The memories
// start as X, so a word that did not arrive shows up as a mismatch.
//
// MREG (compile with -DMREG, with any of the above but GATE and CHIP, which
// are what they are): the accelerator is built with MEM_REG = 1, its
// memories' outputs registered. Same logits, a few cycles more.
`timescale 1ns/1ps
`ifdef CHIP
`define LOAD
`endif
module tb_nn_accel;
`ifndef LANES
`define LANES 8
`endif
    localparam int P          = `LANES;     // must match the network (meta.hex)
`ifdef MREG
    localparam bit MR         = 1'b1;
`else
    localparam bit MR         = 1'b0;
`endif
`ifdef WREG
    localparam bit WQ         = 1'b1;   // the buffers' writes registered (WR_REG)
`else
    localparam bit WQ         = 1'b0;
`endif
    localparam int A_AW       = 11;
    localparam int MAX_LAYERS = 64;
    localparam int MAX_N      = 10000;
    localparam int MAX_IN     = 1 << A_AW;   // input words per image
    localparam int MAX_OUT    = 4096;        // outputs per image
    localparam int MAX_LOGITS = MAX_N * 128; // golden logits, all images

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;              // 100 MHz

    logic               cfg_we = 0;
    logic [5:0]         cfg_addr = 0;
    logic [319:0]       cfg_data = 0;
    logic               in_we = 0;
    logic [A_AW-1:0]    in_addr = 0;
    logic [P*8-1:0]     in_data = 0;
    logic               start = 0;
    logic [11:0]        tok_pos = 0;
    logic [6:0]         num_layers = 0;
    logic               busy, done, logit_valid;
    logic [11:0]        class_idx, logit_idx;
    logic signed [31:0] logit_data;

    // per-layer weight loading (WEXT only)
    localparam int W_AW = 14;
    logic [19:0]        wl_free;
`ifdef DDR3
    // driven by ddr3_fetch
    logic [19:0]        wl_have;
    logic               wl_wait, wl_ready;
    logic [6:0]         wl_layer;
    logic [19:0]        wl_base;
    logic               w_we;
    logic [W_AW-1:0]    w_waddr, wl_off;
    logic [P*8-1:0]     w_wdata;
`else
    logic [19:0]        wl_have = '1;      // the whole layer, always
    logic               wl_wait, wl_ready = 0;
    logic [6:0]         wl_layer;
    logic [19:0]        wl_base;
    logic               w_we = 0;
    logic [W_AW-1:0]    w_waddr = 0, wl_off = 0;
    logic [P*8-1:0]     w_wdata = 0;
`endif
    logic [2:0]         ld_sel = 0;

    // GATE: a synthesized netlist has no parameters and no named memories;
    // its weight and bias ROMs are baked in at synthesis time.
`ifdef CHIP
    // CHIP: nn_accel sized to the network, on SRAM macros (asic/nn_chip.sv),
    // or its netlist (with GATE); always loaded through the port (LOAD).
`ifdef GATE
    nn_chip dut (
`else
    nn_chip #(.P(P), .W_AW(W_AW), .A_AW(A_AW), .MAX_LAYERS(MAX_LAYERS)) dut (
`endif
`elsif GATE
    nn_accel dut (
`elsif DDR3
`ifndef W_RING
`define W_RING ((1 << 14) - 1)
`endif
    localparam int RING = `W_RING;
    nn_accel #(.P(P), .W_AW(W_AW), .A_AW(A_AW), .MAX_LAYERS(MAX_LAYERS), .W_EXT(1'b1),
               .W_STREAM(1'b1), .W_DEPTH(RING), .MEM_REG(MR), .WR_REG(WQ)) dut (
`elsif WEXT
    localparam int RING = (1 << W_AW) - 1;
    nn_accel #(.P(P), .W_AW(W_AW), .A_AW(A_AW), .MAX_LAYERS(MAX_LAYERS), .W_EXT(1'b1),
               .W_DEPTH(RING), .MEM_REG(MR), .WR_REG(WQ)) dut (
`elsif LOAD
    nn_accel #(.P(P), .W_AW(W_AW), .A_AW(A_AW), .MAX_LAYERS(MAX_LAYERS), .LOAD(1'b1),
               .MEM_REG(MR), .WR_REG(WQ)) dut (
`else
    nn_accel #(.P(P), .W_AW(W_AW), .A_AW(A_AW), .MAX_LAYERS(MAX_LAYERS), .MEM_REG(MR), .WR_REG(WQ)) dut (
`endif
        .clk, .rst_n, .cfg_we, .cfg_addr, .cfg_data, .in_we, .in_addr, .in_data,
        .wl_wait, .wl_layer, .wl_base, .wl_ready, .wl_off, .wl_have, .wl_free,
        .w_we, .w_waddr, .w_wdata, .ld_sel,
        .start, .tok_pos, .num_layers, .busy, .done, .class_idx,
        .logit_valid, .logit_idx, .logit_data
    );

`ifdef DDR3
    logic [P*8-1:0] wfull [0:(1 << 20) - 1];
    logic [39:0] wseg  [0:MAX_LAYERS-1];
    logic [6:0]  pf_layer;
    logic        up_mode = 0, up_valid = 0, up_ready, up_last = 0, up_busy;
    logic [P*8-1:0] up_data = 0;
    logic        d_calib, d_cmd_ready, d_cmd_en, d_wr_rdy, d_wr_en, d_wr_end;
    logic        d_rd_valid, d_rd_end;
    logic [2:0]  d_cmd;
    logic [28:0] d_addr;
    logic [255:0] d_wr_data, d_rd_data;
    logic [31:0] d_mask;
    int          d_errors;
    longint      d_reads, d_writes, wait_cycles = 0;
    int          w_words = 0;       // weight words in weights.hex
    logic [19:0] w_org;             // where they go in DDR3
    int          org0;              // +DDR3_ORG=, default 0

    ddr3_fetch #(.WBITS(P*8), .RING_WORDS(RING), .RING_AW(W_AW)) u_fetch (
        .clk, .rst_n, .pf_layer, .pf_seg(wseg[pf_layer[5:0]]), .cons_len(wseg[wl_layer[5:0]][19:0]),
        .n_layers(num_layers), .w_org(w_org), .up_mode, .up_valid, .up_ready, .up_data, .up_last, .up_busy,
        .wl_wait, .wl_have, .wl_free, .wl_ready, .wl_off, .w_we, .w_waddr, .w_wdata,
        .init_calib_complete(d_calib), .cmd_ready(d_cmd_ready), .cmd(d_cmd), .cmd_en(d_cmd_en),
        .addr(d_addr), .wr_data_rdy(d_wr_rdy), .wr_data(d_wr_data), .wr_data_en(d_wr_en),
        .wr_data_end(d_wr_end), .wr_data_mask(d_mask), .rd_data(d_rd_data),
        .rd_data_valid(d_rd_valid));
    ddr3_model u_ddr3 (
        .clk, .rst_n, .init_calib_complete(d_calib), .cmd_ready(d_cmd_ready), .cmd(d_cmd),
        .cmd_en(d_cmd_en), .addr(d_addr), .wr_data_rdy(d_wr_rdy), .wr_data(d_wr_data),
        .wr_data_en(d_wr_en), .wr_data_end(d_wr_end), .wr_data_mask(d_mask),
        .rd_data(d_rd_data), .rd_data_valid(d_rd_valid), .rd_data_end(d_rd_end),
        .burst(1'b0), .errors(d_errors), .reads(d_reads), .writes(d_writes));
    // every ring word read must be the weight word the walk is at: a word the
    // fetcher has not written yet, or has written over, shows up here first
    logic           rd_chk = 0, rd_chk1 = 0;
    logic [P*8-1:0] rd_exp, rd_exp1;
    int             rd_bad = 0;
    always @(posedge clk) begin
        // (the word is a cycle later with MEM_REG)
        rd_chk1 <= dut.w_rd;
        rd_exp1 <= wfull[wseg[wl_layer[5:0]][39:20] + dut.w_lword];
        rd_chk  <= MR ? rd_chk1 : dut.w_rd;
        rd_exp  <= MR ? rd_exp1 : wfull[wseg[wl_layer[5:0]][39:20] + dut.w_lword];
        if (rd_chk && dut.w_q !== rd_exp) begin
            if (rd_bad < 5)
                $display("DDR3: %0t layer %0d read %h, expected %h (word %0d of the layer)", $time,
                         wl_layer, dut.w_q, rd_exp, dut.w_lword);
            rd_bad <= rd_bad + 1;
        end
    end
    // waiting for weights: for a layer to be handed over, or for a word of it
    always @(posedge clk) if (busy && (wl_wait || dut.w_stall)) wait_cycles <= wait_cycles + 1;

    // org: where the weights go; the fetcher reads it while up_mode is low
    task automatic upload(input int org);
        w_org <= 20'(org);
        @(posedge clk);
        up_mode <= 1;
        @(posedge clk);
        for (int i = 0; i < w_words; i++) begin
            up_valid <= 1;
            up_data  <= wfull[i];
            up_last  <= i == w_words - 1;
            @(posedge clk);
            while (!up_ready) @(posedge clk);
        end
        up_valid <= 0;
        up_last  <= 0;
        @(posedge clk);
        while (up_busy) @(posedge clk);
        up_mode <= 0;
        @(posedge clk);
    endtask
`endif
`ifdef WEXT
    // the host side: all weights, and where each layer's are
    logic [P*8-1:0] wfull [0:(1 << W_AW) - 1];
    logic [39:0] wseg  [0:MAX_LAYERS-1];
    bit          wl_busy = 0;
    int          wl_i, wl_n, wl_delay, wl_bad = 0;
    int          wl_pos = 0;           // ring address of the next layer's first word
    longint      wl_loads = 0, wl_words = 0;
    always @(posedge clk) begin
        w_we     <= 0;
        wl_ready <= 0;
        if (wl_wait && !wl_busy && !wl_ready) begin
            if (wl_base !== wseg[wl_layer][39:20]) begin
                if (wl_bad < 10) $display("WEXT: layer %0d asks for base %0d, wseg says %0d",
                                          wl_layer, wl_base, wseg[wl_layer][39:20]);
                wl_bad++;
            end
            wl_busy  <= 1;
            wl_i     <= 0;
            wl_n     <= int'(wseg[wl_layer][19:0]);
            wl_delay <= 3;          // the SDRAM does not answer at once either
        end else if (wl_busy) begin
            if (wl_delay > 0) begin
                wl_delay <= wl_delay - 1;
            end else if (wl_i < wl_n) begin
                w_we    <= 1;
                w_waddr <= W_AW'((wl_pos + wl_i) % RING);
                w_wdata <= wfull[int'(wseg[wl_layer][39:20]) + wl_i];
                wl_i    <= wl_i + 1;
                wl_words++;
            end else begin
                wl_ready <= 1;
                wl_off   <= W_AW'(wl_pos);
                wl_pos   <= (wl_pos + wl_n) % RING;
                wl_busy  <= 0;
                wl_loads++;
            end
        end
    end
`endif

`ifdef LOAD
    // the host side: one image at a time, written word by word, up to the
    // memory's full depth (a word the file does not have stays X here and
    // is not written; a simulator without X writes it as it finds it)
    logic [P*8-1:0] ld_img [0:(1 << W_AW) - 1];
    int             ld_words = 0;
    task automatic ld_file(input logic [2:0] sel, input int depth, input string name);
        for (int i = 0; i < (1 << W_AW); i++) ld_img[i] = 'x;
        $readmemh(name, ld_img);
        for (int i = 0; i < depth; i++) begin
            if (!$isunknown(ld_img[i])) begin
                w_we    <= 1;
                ld_sel  <= sel;
                w_waddr <= W_AW'(i);
                w_wdata <= ld_img[i];
                ld_words++;
                @(posedge clk);
            end
        end
        w_we   <= 0;
        ld_sel <= 0;
        @(posedge clk);
    endtask
`endif

    logic [319:0] cfg_rom  [0:MAX_LAYERS-1];
    logic [31:0]  meta     [0:4];            // in_words, n_layers, n_out, constants, lanes
    logic [P*8-1:0] images [0:MAX_N*MAX_IN-1];
    logic [7:0]   labels   [0:MAX_N-1];
    logic [11:0]  tokpos   [0:MAX_N-1];
    logic [11:0]  g_class  [0:MAX_N-1];
    logic [31:0]  g_logits [0:MAX_LOGITS-1];

    string mem;
    int n, img, in_words, n_layers, n_out, errors, correct, logits_seen;
    longint busy_cycles;

    always @(posedge clk) begin
        if (busy) busy_cycles <= busy_cycles + 1;
        if (logit_valid) begin
            logits_seen <= logits_seen + 1;
            if (logit_data !== $signed(g_logits[img*n_out + int'(logit_idx)])) begin
                errors <= errors + 1;
                if (errors < 10)
                    $display("MISMATCH img %0d logit %0d: rtl %0d  golden %0d", img, logit_idx,
                             logit_data, $signed(g_logits[img*n_out + int'(logit_idx)]));
            end
        end
    end

    initial begin
        if (!$value$plusargs("MEM=%s", mem)) mem = "build/cnn";
        if (!$value$plusargs("N=%d", n)) n = 100;
        if ($test$plusargs("VCD")) begin
            $dumpfile("build/tb.vcd");
            $dumpvars(0, tb_nn_accel);
        end
        // weight and parameter memories are ROM images on the chip
`ifdef LOAD
`elsif DDR3
        if (!$value$plusargs("DDR3_ORG=%d", org0)) org0 = 0;
        w_org = 20'(org0);
        $readmemh({mem, "/weights.hex"}, wfull);
        for (int l = 0; l < MAX_LAYERS; l++) wseg[l] = '0;
        $readmemh({mem, "/wseg.hex"}, wseg);
        for (int l = 0; l < MAX_LAYERS; l++)
            if (int'(wseg[l][39:20] + wseg[l][19:0]) > w_words)
                w_words = int'(wseg[l][39:20] + wseg[l][19:0]);
        $readmemh({mem, "/params.hex"}, dut.u_bmem.mem);
`elsif WEXT
        $readmemh({mem, "/weights.hex"}, wfull);
        $readmemh({mem, "/wseg.hex"}, wseg);
        $readmemh({mem, "/params.hex"}, dut.u_bmem.mem);
`elsif GATE
`else
        $readmemh({mem, "/weights.hex"}, dut.g_wm.u_wmem.mem);
        $readmemh({mem, "/params.hex"}, dut.u_bmem.mem);
`endif
        $readmemh({mem, "/cfg.hex"}, cfg_rom);
        $readmemh({mem, "/meta.hex"}, meta);
        $readmemh({mem, "/images.hex"}, images);
        $readmemh({mem, "/labels.hex"}, labels);
        for (int i = 0; i < MAX_N; i++) tokpos[i] = '0;
        $readmemh({mem, "/tokpos.hex"}, tokpos);
        $readmemh({mem, "/golden_class.hex"}, g_class);
        $readmemh({mem, "/golden_logits.hex"}, g_logits);
        in_words = int'(meta[0]);
        n_layers = int'(meta[1]);
        n_out    = int'(meta[2]);
        if (n_out > MAX_OUT || n * n_out > MAX_LOGITS) begin
            $display("%0d images of %0d outputs: the testbench holds %0d outputs an image, %0d in all",
                     n, n_out, MAX_OUT, MAX_LOGITS);
            $display("RESULT: FAIL");
            $finish;
        end
        if (meta[4] !== 32'(P)) begin
            $display("%0s was compiled for %0d lanes, the testbench has %0d (LANES=)",
                     mem, meta[4], P);
            $display("RESULT: FAIL");
            $finish;
        end
`ifdef LOAD
`elsif GATE
`else
        // constant tensors (per-pixel biases), preloaded like the weights;
        // a bit of meta[3] per buffer that holds any
        if (meta[3][0]) $readmemh({mem, "/bufa.hex"}, dut.u_bufa.mem);
        if (meta[3][1]) $readmemh({mem, "/bufb.hex"}, dut.u_bufb.mem);
        if (meta[3][2]) $readmemh({mem, "/bufc.hex"}, dut.u_bufc.mem);
        if (meta[3][3]) $readmemh({mem, "/bufd.hex"}, dut.u_bufd.mem);
        // activation tables (SiLU, GELU ...), 256 bytes each
        $readmemh({mem, "/act.hex"}, dut.g_act.u_act.mem);
`endif
        errors = 0; correct = 0; logits_seen = 0; busy_cycles = 0;

        repeat (4) @(posedge clk);
        rst_n <= 1;
        @(posedge clk);

        // program the layer table
        num_layers <= n_layers[6:0];
        for (int l = 0; l < n_layers; l++) begin
            cfg_we   <= 1;
            cfg_addr <= l[5:0];
            cfg_data <= cfg_rom[l];
            @(posedge clk);
        end
        cfg_we <= 0;
        @(posedge clk);
`ifdef LOAD
        ld_file(3'd0, 1 << W_AW, {mem, "/weights.hex"});
        ld_file(3'd1, 1 << 12, {mem, "/params.hex"});
        ld_file(3'd2, 1 << 11, {mem, "/act.hex"});
        if (meta[3][0]) ld_file(3'd4, 1 << A_AW, {mem, "/bufa.hex"});
        if (meta[3][1]) ld_file(3'd5, 1 << A_AW, {mem, "/bufb.hex"});
        if (meta[3][2]) ld_file(3'd6, 1 << A_AW, {mem, "/bufc.hex"});
        if (meta[3][3]) ld_file(3'd7, 1 << A_AW, {mem, "/bufd.hex"});
`endif
`ifdef DDR3
        while (!d_calib) @(posedge clk);
        upload(org0);
`endif

        for (img = 0; img < n; img++) begin
`ifdef DDR3
            if (img == n / 2 && img > 0) upload(org0 + 1);
`endif
            for (int i = 0; i < in_words; i++) begin
                in_we   <= 1;
                in_addr <= i[A_AW-1:0];
                in_data <= images[img*in_words + i];
                @(posedge clk);
            end
            in_we   <= 0;
            tok_pos <= tokpos[img];
            start   <= 1;
            @(posedge clk);
            start <= 0;
            @(posedge clk);
            while (!done) @(posedge clk);

            if (class_idx !== g_class[img]) begin
                errors++;
                $display("MISMATCH img %0d class: rtl %0d  golden %0d",
                         img, class_idx, g_class[img]);
            end
            if (class_idx === labels[img]) correct++;
            @(posedge clk);
        end

        $display("--------------------------------------------------");
        $display("network           : %0s (%0d layers)", mem, n_layers);
        $display("images run        : %0d", n);
        $display("logits checked    : %0d (expected %0d)", logits_seen, n * n_out);
        $display("mismatches        : %0d", errors);
        $display("accuracy vs label : %0d / %0d", correct, n);
`ifdef DDR3
        $display("cycles / inference: %0d (including weight loading)", busy_cycles / longint'(n));
        $display("waiting for weights: %0d cycles per inference (%0d%%)", wait_cycles / longint'(n),
                 busy_cycles > 0 ? wait_cycles * 100 / busy_cycles : 0);
        $display("DDR3              : %0d weight words, ring %0d words, %0d beats read, %0d written",
                 w_words, RING, d_reads, d_writes);
        if (rd_bad > 0) $display("DDR3              : %0d ring reads of the wrong word", rd_bad);
        errors += d_errors + rd_bad;
`elsif WEXT
        $display("cycles / inference: %0d (including weight loading)", busy_cycles / longint'(n));
        $display("weight loads      : %0d layers, %0d words per inference",
                 wl_loads / longint'(n), wl_words / longint'(n));
        errors += wl_bad;
`else
        $display("cycles / inference: %0d (compute only)", busy_cycles / longint'(n));
`ifdef LOAD
        $display("loaded by the host: %0d words", ld_words);
`endif
`endif
        if (errors == 0 && logits_seen == n * n_out) $display("RESULT: PASS");
        else                                         $display("RESULT: FAIL");
        $finish;
    end
endmodule
