// Testbench for the chip's top level (asic/chip_top.sv): the host is an SPI
// master and has nothing but the seven pins. It writes the layer table, the
// weights, the parameters, the activation tables and the constant tensors,
// then for every input writes it, starts a run, waits for busy to fall, and
// reads the status and the logits back, which must be the golden model's.
// During the first run it also sends a RUN and a WRITE, which a busy chip
// ignores.
// The network's net_params.vh must be on the include path (the chip is built
// for it); with -DGATE the chip is a netlist, without parameters; with
// -DPADS it is chip_pads (asic/chip_pads.sv), chip_top in its ring of pads
// on the PDK's models, and the testbench also holds the supply pads.
// With -DCARAVEL it is user_project_wrapper (asic/user_project_wrapper.sv),
// chip_top in the shuttle's frame, with or without -DGATE.
//   +MEM=<dir>      the network (default build/cnn)
//   +N=<count>      inputs to run (default 10)
//   +SPI_HALF=<n>   half an SPI clock period in clk periods (default 4, the
//                   fastest the chip takes; the edges fall between clk's)
`timescale 1ns/1ps
module tb_chip_top;
`include "net_params.vh"
    localparam int P          = NET_LANES;
    localparam int MAX_N      = 10000;
    localparam int MAX_IN     = 1 << 11;
    localparam int MAX_LOGITS = MAX_N * 128;

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic sclk = 0, cs_n = 1, mosi = 0;
    logic miso, busy;

`ifdef PADS
    // a pad is an inout; the supplies: 1.8 V for the core, 3.3 V for the pads
    wire    clk_pad = clk, rst_n_pad = rst_n, sclk_pad = sclk, cs_n_pad = cs_n, mosi_pad = mosi;
    wire    miso_pad, busy_pad;
    assign  miso = miso_pad;
    assign  busy = busy_pad;
    supply1 v18, v33;
    supply0 gnd;
    chip_pads dut (
        .clk_pad, .rst_n_pad, .sclk_pad, .cs_n_pad, .mosi_pad, .miso_pad, .busy_pad,
        .vccd_w(v18), .vccd_s(v18), .vccd_e(v18), .vccd_n(v18),
        .vssd_w(gnd), .vssd_s(gnd), .vssd_e(gnd), .vssd_n(gnd),
        .vddio_s(v33), .vddio_n(v33), .vssio_s(gnd), .vssio_n(gnd), .vdda_e(v33), .vssa_e(gnd)
    );
`elsif CARAVEL
    // Caravel's wrapper (asic/user_project_wrapper.sv, or its netlist): the
    // seven signals on pads 8 to 14, the frame's other inputs held unknown,
    // since nothing may depend on them. Its other outputs must be tied: 0,
    // and the output disables 1 except on the two pads that drive.
    logic [37:0] io_in;
    wire  [37:0] io_out, io_oeb;
    wire         wbs_ack_o;
    wire  [31:0] wbs_dat_o;
    wire [127:0] la_data_out;
    wire   [2:0] user_irq;
    wire  [28:0] analog_io;
    always_comb begin
        io_in       = 'x;
        io_in[12:8] = {mosi, cs_n, sclk, rst_n, clk};
    end
    assign miso = io_out[13];
    assign busy = io_out[14];
    user_project_wrapper dut (
        .wb_clk_i(1'bx), .wb_rst_i(1'bx), .wbs_stb_i(1'bx), .wbs_cyc_i(1'bx), .wbs_we_i(1'bx),
        .wbs_sel_i(4'bx), .wbs_dat_i(32'bx), .wbs_adr_i(32'bx), .wbs_ack_o, .wbs_dat_o,
        .la_data_in(128'bx), .la_data_out, .la_oenb(128'bx),
        .io_in, .io_out, .io_oeb, .analog_io, .user_clock2(1'bx), .user_irq
    );
    int tie_errors = 0;
    always @(negedge clk) if ($time > 50) begin
        if ((io_out & ~38'h6000) !== 38'b0 || io_oeb !== ~38'h6000 || wbs_ack_o !== 1'b0 ||
            wbs_dat_o !== 32'b0 || la_data_out !== 128'b0 || user_irq !== 3'b0) begin
            if (tie_errors == 0) $display("ERROR: an output of the wrapper that must be tied is not, at %0t", $time);
            tie_errors++;
        end
    end
`elsif GATE
    chip_top dut (.clk, .rst_n, .sclk, .cs_n, .mosi, .miso, .busy);
`else
    chip_top #(.P(P)) dut (.clk, .rst_n, .sclk, .cs_n, .mosi, .miso, .busy);
`endif

    logic [319:0]   cfg_rom [0:63];
    logic [31:0]    meta    [0:4];
    logic [P*8-1:0] wimg    [0:(1 << 14) - 1];
    logic [55:0]    pimg    [0:4095];
    logic [7:0]     aimg    [0:2047];
    logic [P*8-1:0] images  [0:MAX_N*MAX_IN-1];
    logic [11:0]    tokpos  [0:MAX_N-1];
    logic [11:0]    g_class [0:MAX_N-1];
    logic [31:0]    g_logits [0:MAX_LOGITS-1];

    string  mem;
    int     n, half, in_words, n_layers, n_out, errors, logits_seen, words_sent;
    longint busy_cycles, bytes_sent, status_cycles, run_cycles;
    time    hp;

    always @(posedge clk) if (busy) busy_cycles <= busy_cycles + 1;

    // Nothing waits for long between SPI frames: 200000 cycles with no
    // run under way, +MAX_RUN (5 million) with one. A chip that does not
    // answer, or whose busy never falls (a wrapper with a pin wrong), ends
    // the test here and not at the job's time limit.
    int idle = 0, max_run;
    initial if (!$value$plusargs("MAX_RUN=%d", max_run)) max_run = 5000000;
    always @(posedge clk) begin
        idle <= (cs_n === 1'b0) ? 0 : idle + 1;
        if (idle >= (busy === 1'b1 ? max_run : 200000)) begin
            $display("ERROR: %0d cycles with no SPI frame, busy %b, at %0t", idle, busy, $time);
            $display("RESULT: FAIL");
            $finish;
        end
    end

    // ------------------------------------------------------------ SPI host
    task automatic spi_byte(input logic [7:0] b, output logic [7:0] r);
        for (int i = 7; i >= 0; i--) begin
            mosi = b[i];
            #hp sclk = 1;
            r[i] = miso;
            #hp sclk = 0;
        end
        bytes_sent++;
    endtask
    task automatic send(input logic [7:0] b);
        logic [7:0] r;
        spi_byte(b, r);
    endtask
    task automatic open_cmd(input logic [7:0] c);
        cs_n = 0;
        #hp;
        send(c);
    endtask
    task automatic close_cmd;
        #hp cs_n = 1;
        #(4 * hp);
    endtask
    task automatic open_write(input int sel, input int addr);
        open_cmd(8'h01);
        send(8'(sel));
        send(8'(addr));
        send(8'(addr >> 8));
    endtask
    task automatic send_word(input logic [319:0] w, input int nbytes);
        for (int i = 0; i < nbytes; i++) send(w[i*8 +: 8]);
        words_sent++;
    endtask

    // a memory image: the words the file has (the rest stay unknown here and
    // are not sent), in one command per run of them
    task automatic load_words(input int sel, input int depth);
        bit open = 0;
        for (int i = 0; i < depth; i++) begin
            if ($isunknown(wimg[i])) begin
                if (open) close_cmd();
                open = 0;
            end else begin
                if (!open) open_write(sel, i);
                open = 1;
                send_word(320'(wimg[i]), P);
            end
        end
        if (open) close_cmd();
    endtask
    task automatic load_file(input int sel, input int depth, input string name);
        for (int i = 0; i < (1 << 14); i++) wimg[i] = 'x;
        $readmemh(name, wimg);
        load_words(sel, depth);
    endtask

    logic [7:0] st, b0, b1, b2, b3;
    logic [11:0] cls;
    logic [31:0] cyc, lg;

    initial begin
        if (!$value$plusargs("MEM=%s", mem)) mem = "build/cnn";
        if (!$value$plusargs("N=%d", n)) n = 10;
        if (!$value$plusargs("SPI_HALF=%d", half)) half = 4;
        hp = half * 10ns;
        if ($test$plusargs("VCD")) begin
            $dumpfile("build/tb_chip_top.vcd");
            $dumpvars(0, tb_chip_top);
        end
        $readmemh({mem, "/cfg.hex"}, cfg_rom);
        $readmemh({mem, "/meta.hex"}, meta);
        $readmemh({mem, "/images.hex"}, images);
        for (int i = 0; i < MAX_N; i++) tokpos[i] = '0;
        $readmemh({mem, "/tokpos.hex"}, tokpos);
        $readmemh({mem, "/golden_class.hex"}, g_class);
        $readmemh({mem, "/golden_logits.hex"}, g_logits);
        in_words = int'(meta[0]);
        n_layers = int'(meta[1]);
        n_out    = int'(meta[2]);
        if (n_layers != NET_LAYERS || n_out != NET_N_OUT || n * n_out > MAX_LOGITS) begin
            $display("%0s is not the network the chip was built for, or too many inputs", mem);
            $display("RESULT: FAIL");
            $finish;
        end
        errors = 0; logits_seen = 0; busy_cycles = 0; bytes_sent = 0; words_sent = 0;
        status_cycles = 0;

        repeat (4) @(posedge clk);
        rst_n <= 1;
        repeat (4) @(posedge clk);
        #3;                         // the host's edges are not the chip's

        // the layer table goes between the weights and the parameters, so
        // that a write reaching the wrong memory spoils one already loaded
        load_file(0, NET_W_WORDS, {mem, "/weights.hex"});
        open_write(8, 0);
        for (int l = 0; l < n_layers; l++) send_word(cfg_rom[l], 40);
        close_cmd();
        for (int i = 0; i < 4096; i++) pimg[i] = 'x;
        $readmemh({mem, "/params.hex"}, pimg);
        open_write(1, 0);
        for (int i = 0; i < NET_P_WORDS; i++) send_word(320'(pimg[i]), 7);
        close_cmd();
        if (NET_ACT_TABLES > 0) begin
            $readmemh({mem, "/act.hex"}, aimg);
            open_write(2, 0);
            for (int i = 0; i < NET_ACT_TABLES * 256; i++) send_word(320'(aimg[i]), 1);
            close_cmd();
        end
        if (meta[3][0]) load_file(4, NET_A_WORDS, {mem, "/bufa.hex"});
        if (meta[3][1]) load_file(5, NET_B_WORDS, {mem, "/bufb.hex"});
        if (meta[3][2]) load_file(6, NET_C_WORDS, {mem, "/bufc.hex"});
        if (meta[3][3]) load_file(7, NET_D_WORDS, {mem, "/bufd.hex"});

        for (int img = 0; img < n; img++) begin
            open_write(4, 0);
            for (int i = 0; i < in_words; i++) send_word(320'(images[img*in_words + i]), P);
            close_cmd();
            open_cmd(8'h02);
            send(tokpos[img][7:0]);
            send({4'd0, tokpos[img][11:8]});
            send(8'(n_layers));
            close_cmd();
            wait (busy === 1'b1);
            // the status of a run in progress
            open_cmd(8'h03);
            spi_byte(8'h00, st);
            close_cmd();
            if (st !== 8'h01 && busy === 1'b1) begin
                errors++;
                $display("MISMATCH img %0d status %h while busy, expected 01", img, st);
            end
            if (img == 0) begin
                // while the first run is busy: a second RUN and a WRITE over
                // the last weight word, both of which the chip must ignore
                // (a short run may be over before the WRITE; the word is
                // put right again below either way)
                open_cmd(8'h02);
                send(8'h00);
                send(8'h00);
                send(8'(n_layers));
                close_cmd();
                open_write(0, NET_W_WORDS - 1);
                send_word('1, P);
                close_cmd();
                words_sent--;
            end
            wait (busy === 1'b0);
            if (img == 0) begin
                $readmemh({mem, "/weights.hex"}, wimg);
                // a WRITE given up in the middle of a word writes nothing and
                // leaves nothing behind for the next one
                open_write(0, NET_W_WORDS - 1);
                send(8'hff);
                send(8'hff);
                send(8'hff);
                close_cmd();
                open_write(0, NET_W_WORDS - 1);
                send_word(320'(wimg[NET_W_WORDS - 1]), P);
                close_cmd();
                words_sent--;
            end
            #(4 * hp);

            open_cmd(8'h03);
            spi_byte(8'h00, st);
            spi_byte(8'h00, b0);
            spi_byte(8'h00, b1);
            cls = {b1[3:0], b0};
            spi_byte(8'h00, b0);
            spi_byte(8'h00, b1);
            spi_byte(8'h00, b2);
            spi_byte(8'h00, b3);
            cyc = {b3, b2, b1, b0};
            close_cmd();
            status_cycles += longint'(cyc);
            if (st !== 8'h02) begin
                errors++;
                $display("MISMATCH img %0d status %h, expected 02", img, st);
            end
            if (cls !== g_class[img]) begin
                errors++;
                $display("MISMATCH img %0d class: chip %0d  golden %0d", img, cls, g_class[img]);
            end

            open_cmd(8'h04);
            send(8'h00);
            send(8'h00);
            for (int i = 0; i < n_out; i++) begin
                spi_byte(8'h00, b0);
                spi_byte(8'h00, b1);
                spi_byte(8'h00, b2);
                spi_byte(8'h00, b3);
                lg = {b3, b2, b1, b0};
                logits_seen++;
                if (lg !== g_logits[img*n_out + i]) begin
                    errors++;
                    if (errors < 10)
                        $display("MISMATCH img %0d logit %0d: chip %0d  golden %0d", img, i,
                                 $signed(lg), $signed(g_logits[img*n_out + i]));
                end
            end
            close_cmd();
        end
        // a command given up in the middle of a byte leaves nothing behind
        cs_n = 0;
        #hp;
        for (int i = 0; i < 3; i++) begin
            mosi = 1;
            #hp sclk = 1;
            #hp sclk = 0;
        end
        close_cmd();
        // logits by their address, each after a LOGITS given up in the
        // middle of one; and after each a command without an answer, during
        // which miso must stay 0 whatever the last answer left unsent
        for (int i = 0; i < n_out - 1 && i < 16; i++) begin
            open_cmd(8'h04);
            send(8'h00);
            send(8'h00);
            send(8'h00);
            send(8'h00);
            close_cmd();
            open_cmd(8'h04);
            send(8'(i));
            send(8'(i >> 8));
            spi_byte(8'h00, b0);
            spi_byte(8'h00, b1);
            spi_byte(8'h00, b2);
            spi_byte(8'h00, b3);
            close_cmd();
            if ({b3, b2, b1, b0} !== g_logits[(n - 1)*n_out + i]) begin
                errors++;
                $display("MISMATCH logit %0d read by address", i);
            end
            cs_n = 0;
            #hp;
            spi_byte(8'h01, b0);
            spi_byte(8'h00, b1);
            spi_byte(8'h00, b2);
            spi_byte(8'h00, b3);
            close_cmd();
            if ({b3, b2, b1, b0} !== 32'd0) begin
                errors++;
                $display("MISMATCH miso %h during a command without an answer", {b3, b2, b1, b0});
            end
        end
        if (status_cycles != busy_cycles) begin
            errors++;
            $display("MISMATCH cycles: the status says %0d, busy was high for %0d",
                     status_cycles, busy_cycles);
        end

        run_cycles = busy_cycles;

        // a reset shorter than a clock period, between two rising edges (8
        // of the 10 ns: in a netlist it goes through a tree of buffers), in
        // the middle of a run: busy falls without a clock, the status then
        // shows no run in progress and none finished, and the last input,
        // sent and run again, gives its class (the memories keep their
        // contents through a reset)
        open_write(4, 0);
        for (int i = 0; i < in_words; i++) send_word(320'(images[(n - 1)*in_words + i]), P);
        close_cmd();
        open_cmd(8'h02);
        send(tokpos[n - 1][7:0]);
        send({4'd0, tokpos[n - 1][11:8]});
        send(8'(n_layers));
        #hp cs_n = 1;
        if (busy === 1'b1) begin
            @(posedge clk);
            #1 rst_n = 0;
            #7.5;
            if (busy !== 1'b0) begin
                errors++;
                $display("MISMATCH busy is %b 7.5 ns into a reset", busy);
            end
            #0.5 rst_n = 1;
        end else begin
            wait (busy === 1'b1);
            wait (busy === 1'b0);
            rst_n = 0;
            repeat (2) @(posedge clk);
            #3 rst_n = 1;
        end
        repeat (8) @(posedge clk);
        #3;
        open_cmd(8'h03);
        spi_byte(8'h00, st);
        close_cmd();
        if (st !== 8'h00 || busy !== 1'b0) begin
            errors++;
            $display("MISMATCH status %h, busy %b after a reset", st, busy);
        end
        open_write(4, 0);
        for (int i = 0; i < in_words; i++) send_word(320'(images[(n - 1)*in_words + i]), P);
        close_cmd();
        open_cmd(8'h02);
        send(tokpos[n - 1][7:0]);
        send({4'd0, tokpos[n - 1][11:8]});
        send(8'(n_layers));
        close_cmd();
        wait (busy === 1'b0);
        repeat (4) @(posedge clk);
        #3;
        open_cmd(8'h03);
        spi_byte(8'h00, st);
        spi_byte(8'h00, b0);
        spi_byte(8'h00, b1);
        close_cmd();
        if (st !== 8'h02 || {b1[3:0], b0} !== g_class[n - 1]) begin
            errors++;
            $display("MISMATCH after a reset: status %h class %0d, expected 02 and %0d",
                     st, {b1[3:0], b0}, g_class[n - 1]);
        end
        // and a reset forgets that a run has finished
        @(posedge clk);
        #1 rst_n = 0;
        #8 rst_n = 1;
        repeat (8) @(posedge clk);
        #3;
        open_cmd(8'h03);
        spi_byte(8'h00, st);
        close_cmd();
        if (st !== 8'h00) begin
            errors++;
            $display("MISMATCH status %h after a reset, expected 00", st);
        end

        $display("--------------------------------------------------");
        $display("network           : %0s (%0d layers)", mem, n_layers);
        $display("images run        : %0d", n);
        $display("logits checked    : %0d (expected %0d)", logits_seen, n * n_out);
`ifdef CARAVEL
        $display("tied outputs      : %0d cycles with one not as tied", tie_errors);
        errors += tie_errors;
`endif
        $display("mismatches        : %0d", errors);
        $display("cycles / inference: %0d (compute only)", run_cycles / longint'(n));
        $display("sent over SPI     : %0d words, %0d bytes, SPI clock = clk / %0d",
                 words_sent, bytes_sent, 2 * half);
        if (errors == 0 && logits_seen == n * n_out) $display("RESULT: PASS");
        else                                         $display("RESULT: FAIL");
        $finish;
    end
endmodule
