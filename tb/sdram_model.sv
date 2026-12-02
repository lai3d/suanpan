// Behavioural model of the GW2AR-18's embedded SDR SDRAM (32-bit, 4 banks x
// 2048 rows x 256 columns), enough to check the controller in fpga/sdram.sv:
//   - commands are decoded on the rising edge of the SDRAM clock;
//   - ACTIVE / READ / WRITE / PRECHARGE / REFRESH / MODE REGISTER SET, with
//     auto-precharge on A10, burst length 1;
//   - read data for a READ at edge k is driven from T_AC after edge k+CL-1
//     until T_OH after edge k+CL, both delayed by T_D for the board's clock
//     and data paths, and the bus is high-impedance outside that window;
//     between two back-to-back reads the bus is X from tOH to tAC;
//   - protocol errors (access to a closed row, ACTIVE on an open bank,
//     REFRESH with a bank open, access before MRS, too little time between
//     commands: tRCD, tRC, tRFC, tRP, tWR, tRAS; a WRITE while read data is
//     on the bus) are counted in `errors` and reported.
// Only the low MEM_AW bits of the word address are stored, to keep the model
// small; the rest must be zero.
`timescale 1ns/1ps
module sdram_model #(
    parameter int  MEM_AW = 21,
    parameter real T_AC   = 6.0,
    parameter real T_OH   = 2.5,
    parameter real T_D    = 7.0,   // board: clock out plus data back, ns
    // minimum command spacing, ns (typical of a 166 MHz 64 Mbit SDR part)
    parameter real T_RCD  = 18.0,
    parameter real T_RP   = 18.0,
    parameter real T_RAS  = 42.0,
    parameter real T_RC   = 60.0,
    parameter real T_RFC  = 60.0,
    parameter real T_WR   = 15.0
) (
    input  logic        clk,
    input  logic        cke,
    input  logic        cs_n,
    input  logic        ras_n,
    input  logic        cas_n,
    input  logic        we_n,
    input  logic [10:0] addr,
    input  logic [1:0]  ba,
    input  logic [3:0]  dqm,
    inout  wire  [31:0] dq
);
    logic [31:0] mem [0:(1 << MEM_AW) - 1];
    logic        open_  [0:3];
    logic [10:0] row    [0:3];
    realtime     t_act  [0:3];   // time of the last ACTIVE per bank
    realtime     t_pre  [0:3];   // ... PRECHARGE
    realtime     t_wr   [0:3];   // ... WRITE
    realtime     t_ref = -1e6;
    realtime     now;
    longint      t_rd_last = -100;  // cycle whose read data is the latest
    longint      cyc = 0;
    int          cl = 0;         // 0 until the mode register is set
    int          errors = 0;
    longint      reads = 0, writes = 0, refreshes = 0;

    logic [31:0] dq_drv;
    logic        dq_en = 0;
    assign dq = dq_en ? dq_drv : 32'bz;

    // pending read data, indexed by the cycle it appears
    logic [31:0] rq_data [0:7];
    logic        rq_v    [0:7];

    initial begin
        for (int b = 0; b < 4; b++) begin
            open_[b] = 0; t_act[b] = -1e6; t_pre[b] = -1e6; t_wr[b] = -1e6;
        end
        for (int i = 0; i < 8; i++) rq_v[i] = 0;
    end

    function automatic int unsigned word_addr(input logic [1:0] b, input logic [10:0] r,
                                              input logic [7:0] c);
        logic [20:0] a;
        a = {b, r, c};
        if (a >> MEM_AW != 0) begin
            $display("SDRAM model: address %h outside the modelled %0d bits", a, MEM_AW);
            errors++;
        end
        return a[MEM_AW-1:0];
    endfunction

    task automatic err(input string what);
        if (errors < 10) $display("SDRAM model, cycle %0d: %0s", cyc, what);
        errors++;
    endtask

    always @(posedge clk) begin
        int slot;
        cyc++;
        now = $realtime;
        // read data due this edge
        slot = int'(cyc % 8);
        if (rq_v[slot]) begin
            rq_v[slot] = 0;
            if (dq_en) dq_drv <= #(T_OH + T_D) 'x;
            dq_drv <= #(T_AC + T_D) rq_data[slot];
            dq_en  <= #(T_AC + T_D) 1'b1;
        end else if (dq_en) begin
            dq_en  <= #(T_OH + T_D) 1'b0;
            dq_drv <= #(T_OH + T_D) 'x;
        end

        if (cke && !cs_n) begin
            case ({ras_n, cas_n, we_n})
                3'b011: begin                                     // ACTIVE
                    if (cl == 0) err("ACTIVE before MODE REGISTER SET");
                    if (open_[ba]) err($sformatf("ACTIVE on open bank %0d", ba));
                    if (now - t_act[ba] < T_RC) err("ACTIVE too soon after ACTIVE (tRC)");
                    if (now - t_ref < T_RFC) err("ACTIVE too soon after REFRESH (tRFC)");
                    if (now - t_pre[ba] < T_RP) err("ACTIVE too soon after PRECHARGE (tRP)");
                    open_[ba] = 1; row[ba] = addr; t_act[ba] = now;
                end
                3'b101, 3'b100: begin                             // READ / WRITE
                    if (!open_[ba]) err($sformatf("access to closed bank %0d", ba));
                    else if (now - t_act[ba] < T_RCD) err("access too soon after ACTIVE (tRCD)");
                    if (we_n) begin
                        rq_data[(cyc + cl - 1) % 8] = mem[word_addr(ba, row[ba], addr[7:0])];
                        rq_v[(cyc + cl - 1) % 8]    = 1;
                        t_rd_last = cyc + cl - 1;
                        reads++;
                    end else begin
                        if (dqm != 4'b0000) err("partial writes are not modelled");
                        if (cyc <= t_rd_last + 1) err("WRITE while read data is on the bus");
                        t_wr[ba] = now;
                        mem[word_addr(ba, row[ba], addr[7:0])] = dq;
                        writes++;
                    end
                    if (addr[10]) open_[ba] = 0;                  // auto-precharge
                end
                3'b010: begin                                     // PRECHARGE
                    for (int b = 0; b < 4; b++)
                        if (addr[10] || b == ba) begin
                            if (open_[b] && now - t_wr[b] < T_WR) err("PRECHARGE too soon after WRITE (tWR)");
                            if (open_[b] && now - t_act[b] < T_RAS) err("PRECHARGE too soon after ACTIVE (tRAS)");
                            open_[b] = 0; t_pre[b] = now;
                        end
                end
                3'b001: begin                                     // REFRESH
                    for (int b = 0; b < 4; b++)
                        if (open_[b]) err($sformatf("REFRESH with bank %0d open", b));
                    if (now - t_ref < T_RFC) err("REFRESH too soon after REFRESH (tRFC)");
                    for (int b = 0; b < 4; b++)
                        if (now - t_pre[b] < T_RP) err("REFRESH too soon after PRECHARGE (tRP)");
                    t_ref = now;
                    refreshes++;
                end
                3'b000: begin                                     // MODE REGISTER SET
                    if (addr[2:0] != 3'b000) err("only burst length 1 is modelled");
                    cl = addr[6:4];
                    if (cl != 2 && cl != 3) err($sformatf("CAS latency %0d", cl));
                end
                default: ;                                        // NOP
            endcase
        end
    end
endmodule
