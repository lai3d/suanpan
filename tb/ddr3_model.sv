// Model of the user side of Gowin's DDR3 Memory Interface IP as the Tang
// Mega 138K Pro uses it (32 DQ bits, BL8, 1:4: one 256-bit beat a command),
// for simulating ddr3_fetch. It is written from the IP's port list and
// Sipeed's DDR3 test, not from the IP itself, so its timing is a guess with
// the right shape, not the IP's: calibration takes INIT cycles; cmd_ready
// drops for REF_BUSY cycles every REF_INT (refresh, tREFI 7.8 us and tRFC
// 260 ns at 100 MHz), for ROW_MISS cycles when a command leaves the open row
// (the address's bits above the 10-bit column), and at random (STALL_PCT
// percent of cycles, from +DDR3_SEED; +DDR3_STALL= and +DDR3_LAT= override
// STALL_PCT and RD_LAT); read data come back in order RD_LAT
// cycles or more after the command, one beat each, never two in one cycle.
// Writes are stored at once. The memory holds MAX_BEATS beats. Unwritten beats read as X, so a beat the
// fetcher reads but nobody wrote shows up as a wrong logit.
//
// It counts as errors everything a client must not do: a command before
// init_calib_complete or in a cycle without cmd_ready, a command other than
// read (001) or write (000), an address that is not a whole beat, a write
// without its data in the same cycle (or data without a write, or data when
// wr_data_rdy is low), wr_data_end differing from wr_data_en, a nonzero
// mask, and burst raised.
module ddr3_model #(
    parameter int INIT      = 200,
    parameter int RD_LAT    = 20,
    parameter int REF_INT   = 780,
    parameter int REF_BUSY  = 26,
    parameter int ROW_MISS  = 4,
    parameter int STALL_PCT = 10,
    parameter int BEAT_STEP = 8,
    parameter int MAX_BEATS = 1 << 18
) (
    input  logic         clk,
    input  logic         rst_n,
    output logic         init_calib_complete,
    output logic         cmd_ready,
    input  logic [2:0]   cmd,
    input  logic         cmd_en,
    input  logic [28:0]  addr,
    output logic         wr_data_rdy,
    input  logic [255:0] wr_data,
    input  logic         wr_data_en,
    input  logic         wr_data_end,
    input  logic [31:0]  wr_data_mask,
    output logic [255:0] rd_data,
    output logic         rd_data_valid,
    output logic         rd_data_end,
    input  logic         burst,
    output int           errors,
    output longint       reads,
    output longint       writes
);
    logic [255:0] mem [0:MAX_BEATS-1];   // starts as X
    int unsigned seed;
    int     cyc, busy_until, stall, rd_lat;
    longint row_open;
    // reads in flight: data and the cycle they are due
    logic [255:0] q_data [$];
    int           q_due  [$];
    int           last_due;

    initial begin
        if (!$value$plusargs("DDR3_SEED=%d", seed)) seed = 1;
        if (seed == 0) seed = 1;
        if (!$value$plusargs("DDR3_STALL=%d", stall)) stall = STALL_PCT;
        if (!$value$plusargs("DDR3_LAT=%d", rd_lat)) rd_lat = RD_LAT;
        $display("DDR3 model: seed %0d, stalls %0d%%, read latency %0d cycles", seed, stall, rd_lat);
        errors = 0; reads = 0; writes = 0;
    end

    // xorshift32: the same sequence under Icarus and Verilator
    function automatic int unsigned rnd();
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    endfunction

    task automatic bad(input string what);
        if (errors < 10) $display("DDR3 model, cycle %0d: %0s", cyc, what);
        errors++;
    endtask

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            init_calib_complete <= 0;
            cmd_ready     <= 0;
            wr_data_rdy   <= 0;
            rd_data_valid <= 0;
            rd_data_end   <= 0;
            rd_data       <= 'x;
            cyc = 0; busy_until = 0; last_due = 0; row_open = -1;
            q_data.delete(); q_due.delete();
        end else begin
            cyc++;
            // the client's side of this cycle
            if (burst) bad("burst raised");
            if (wr_data_end !== wr_data_en) bad("wr_data_end differs from wr_data_en");
            if (wr_data_en && !wr_data_rdy) bad("write data while wr_data_rdy is low");
            if (cmd_en) begin
                if (!init_calib_complete) bad("command before calibration");
                else if (!cmd_ready)      bad("command without cmd_ready");
                if (addr % BEAT_STEP != 0) bad($sformatf("address %0h is not a whole beat", addr));
                if (addr / BEAT_STEP >= MAX_BEATS) bad($sformatf("address %0h beyond the model", addr));
                if (longint'(addr >> 10) != row_open) begin
                    busy_until = cyc + ROW_MISS;
                    row_open   = longint'(addr >> 10);
                end
                case (cmd)
                3'b001: begin
                    if (wr_data_en) bad("write data with a read");
                    last_due = (cyc + rd_lat > last_due + 1) ? cyc + rd_lat : last_due + 1;
                    q_due.push_back(last_due);
                    q_data.push_back(mem[addr / BEAT_STEP]);
                    reads++;
                end
                3'b000: begin
                    if (!wr_data_en) bad("write without its data");
                    if (wr_data_mask != 0) bad("write mask in use");
                    mem[addr / BEAT_STEP] = wr_data;
                    writes++;
                end
                default: bad($sformatf("command %b", cmd));
                endcase
            end else if (wr_data_en) begin
                bad("write data without a command");
            end
            // the model's side of the next cycle
            if (cyc >= INIT) init_calib_complete <= 1;
            if (cyc % REF_INT == 0) busy_until = cyc + REF_BUSY;
            cmd_ready   <= cyc >= INIT && cyc >= busy_until && (rnd() % 100) >= stall;
            wr_data_rdy <= cyc >= INIT && (rnd() % 100) >= stall / 2;
            if (q_due.size() != 0 && q_due[0] <= cyc) begin
                rd_data_valid <= 1;
                rd_data_end   <= 1;
                rd_data       <= q_data.pop_front();
                void'(q_due.pop_front());
            end else begin
                rd_data_valid <= 0;
                rd_data_end   <= 0;
                rd_data       <= 'x;
            end
        end
    end
endmodule
