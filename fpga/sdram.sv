// Controller for the 64 Mbit SDR SDRAM inside the GW2AR-18 (Tang Nano 20K):
// 32-bit data, 4 banks x 2048 rows x 256 columns, so a word address is 21
// bits {bank, row, column}.
//
// One row is kept open at a time (open-row policy), CAS latency 2, burst
// length 1. A request to the open row is issued in the cycle it is accepted,
// so sequential reads or writes stream at one 32-bit word per cycle; the
// row changes every 256 words, and a request to another row first
// precharges and activates (about 5 cycles). Every timing parameter is met
// by waiting whole clock cycles; the waits are long enough for any clock up
// to 67.5 MHz (14.8 ns): tRCD and tRAS 3 cycles, tRP 2, tWR 3, tRFC 8.
// Auto-refresh is issued between accesses, with all banks precharged.
//
// The SDRAM is clocked with the inverted system clock, so commands and write
// data launched on a rising edge are sampled half a cycle later, in the
// middle of their valid window. The dq pins are sampled rd_lat / 2 cycles
// after the edge that launches the READ command (rd_lat counts half cycles;
// odd values sample on the falling edge). The SDRAM registers the command
// half a cycle later and, with CL = 2, drives the data from tAC after its
// next edge until tOH after the one after that; on the board the clock and
// data paths add about 7 ns more. So the data is valid from 1.5 cycles +
// ~13 ns to 2.5 cycles + ~9 ns after launch: rd_lat = 4 (2 cycles) at
// 27 MHz, 5 (2.5 cycles) at 54 MHz. It is an input so that it can be
// checked on the board without rebuilding (`make sdram-test`).
//
// Interface: a request is accepted in a cycle where req_valid and req_ready
// are both high. req_ready depends on req_addr (it is high only when the
// addressed row is open), so a requester must hold the request, address
// included, until it is accepted: the controller opens the row for whatever
// request is waiting. Read data comes back, in order, with rd_valid.
module sdram #(
    parameter int INIT_WAIT   = 16384,  // > 200 us at 27 MHz before the first command
    parameter int REFRESH_INT = 384     // cycles between refreshes (< 15.6 us; < 1024)
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [3:0]  rd_lat,       // half cycles

    input  logic        req_valid,
    output logic        req_ready,
    input  logic        req_we,
    input  logic [20:0] req_addr,
    input  logic [31:0] req_wdata,
    output logic        rd_valid,
    output logic [31:0] rd_data,
    output logic        init_done,

    output logic        sdram_clk,
    output logic        sdram_cke,
    output logic        sdram_cs_n,
    output logic        sdram_ras_n,
    output logic        sdram_cas_n,
    output logic        sdram_we_n,
    output logic [10:0] sdram_addr,
    output logic [1:0]  sdram_ba,
    output logic [3:0]  sdram_dqm,
    inout  wire  [31:0] sdram_dq
);
    // {cs_n, ras_n, cas_n, we_n}
    localparam logic [3:0] C_NOP = 4'b0111, C_ACT = 4'b0011, C_READ = 4'b0101,
                           C_WRITE = 4'b0100, C_PRE = 4'b0010, C_REF = 4'b0001,
                           C_MRS = 4'b0000;
    // mode register: write burst = programmed, CAS latency 2, sequential, BL 1
    localparam logic [10:0] MODE = 11'b000_0_010_0_000;

    assign sdram_clk = ~clk;
    assign sdram_cke = 1'b1;
    assign sdram_dqm = 4'b0000;

    logic [3:0]  cmd;
    logic [31:0] dq_out;
    logic        dq_oe;
    assign {sdram_cs_n, sdram_ras_n, sdram_cas_n, sdram_we_n} = cmd;
    assign sdram_dq = dq_oe ? dq_out : 32'bz;

    typedef enum logic [2:0] {
        S_INIT, S_PREALL, S_REF1, S_REF2, S_MRS, S_IDLE, S_REF
    } state_t;
    state_t      state;
    logic [14:0] wait_cnt;
    logic [9:0]  ref_cnt;
    logic        ref_due;

    // the open row
    logic        row_open;
    logic [12:0] open_row;       // {bank, row}
    logic [1:0]  wr_rec;         // cycles until a precharge may follow a write

    // read capture: dq is registered on both edges every cycle; a tag
    // travels alongside
    logic [31:0] dq_in, dq_in_n;
    logic [7:0]  rtag;
    always_ff @(posedge clk) dq_in   <= sdram_dq;
    always_ff @(negedge clk) dq_in_n <= sdram_dq;

    logic hit;
    assign hit = row_open && open_row == req_addr[20:8];
    // a write must not drive dq while read data may still be on it
    assign req_ready = state == S_IDLE && wait_cnt == '0 && !ref_due && hit
                       && !(req_we && rtag != '0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_INIT;
            wait_cnt   <= 15'(INIT_WAIT);
            ref_cnt    <= '0;
            ref_due    <= 1'b0;
            cmd        <= C_NOP;
            sdram_addr <= '0;
            sdram_ba   <= '0;
            dq_out     <= '0;
            dq_oe      <= 1'b0;
            row_open   <= 1'b0;
            open_row   <= '0;
            wr_rec     <= '0;
            init_done  <= 1'b0;
            rtag       <= '0;
            rd_valid   <= 1'b0;
            rd_data    <= '0;
        end else begin
            cmd      <= C_NOP;
            dq_oe    <= 1'b0;
            rtag     <= {rtag[6:0], 1'b0};
            rd_valid <= 1'b0;
            if (rtag[rd_lat[3:1]]) begin
                rd_valid <= 1'b1;
                if (rd_lat[0]) rd_data <= dq_in_n;
                else           rd_data <= dq_in;
            end
            if (wr_rec != '0) wr_rec <= wr_rec - 1'b1;

            if (init_done) begin
                if (ref_cnt == 10'(REFRESH_INT - 1)) begin
                    ref_cnt <= '0;
                    ref_due <= 1'b1;
                end else begin
                    ref_cnt <= ref_cnt + 1'b1;
                end
            end

            if (wait_cnt != '0) begin
                wait_cnt <= wait_cnt - 1'b1;
            end else begin
                case (state)
                    S_INIT: begin
                        cmd        <= C_PRE;
                        sdram_addr <= 11'b100_0000_0000;   // A10: all banks
                        wait_cnt   <= 15'd3;
                        state      <= S_PREALL;
                    end
                    S_PREALL: begin
                        cmd      <= C_REF;
                        wait_cnt <= 15'd7;
                        state    <= S_REF1;
                    end
                    S_REF1: begin
                        cmd      <= C_REF;
                        wait_cnt <= 15'd7;
                        state    <= S_REF2;
                    end
                    S_REF2: begin
                        cmd        <= C_MRS;
                        sdram_addr <= MODE;
                        sdram_ba   <= 2'b00;
                        wait_cnt   <= 15'd3;
                        state      <= S_MRS;
                    end
                    S_MRS: begin
                        init_done <= 1'b1;
                        state     <= S_IDLE;
                    end
                    S_IDLE: begin
                        if (ref_due || (req_valid && row_open && !hit)) begin
                            // close the row first (tWR after a write; tRAS
                            // is covered by the tRCD wait after ACTIVE)
                            if (row_open) begin
                                if (wr_rec == '0) begin
                                    cmd        <= C_PRE;
                                    sdram_addr <= 11'b100_0000_0000;
                                    row_open   <= 1'b0;
                                    wait_cnt   <= 15'd1;      // tRP: 2 cycles
                                end
                            end else begin
                                ref_due  <= 1'b0;
                                cmd      <= C_REF;
                                wait_cnt <= 15'd7;            // tRFC
                                state    <= S_REF;
                            end
                        end else if (req_valid && !row_open) begin
                            cmd        <= C_ACT;
                            sdram_ba   <= req_addr[20:19];
                            sdram_addr <= req_addr[18:8];
                            row_open   <= 1'b1;
                            open_row   <= req_addr[20:8];
                            wait_cnt   <= 15'd2;              // tRCD, tRAS: 3 cycles
                        end else if (req_valid && req_ready) begin
                            sdram_ba   <= req_addr[20:19];
                            sdram_addr <= {3'b000, req_addr[7:0]};   // A10 = 0: row stays open
                            if (req_we) begin
                                cmd    <= C_WRITE;
                                dq_out <= req_wdata;
                                dq_oe  <= 1'b1;
                                wr_rec <= 2'd2;
                            end else begin
                                cmd  <= C_READ;
                                rtag <= {rtag[6:0], 1'b1};
                            end
                        end
                    end
                    S_REF:  state <= S_IDLE;
                    default: state <= S_IDLE;
                endcase
            end
        end
    end
endmodule
