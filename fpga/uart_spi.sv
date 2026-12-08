// A UART to SPI bridge: an SPI master (mode 0, most significant bit first)
// driven by frames on a UART, for a host that has a serial port and a chip
// that has asic/chip_top.sv's SPI slave. On the Tang Nano 20K it sits next
// to chip_top in the same FPGA (fpga/tangnano20k/chip_board.sv); it is not
// part of the chip.
//
//   'P'                          -> 'K'
//   'X' w (2 bytes) r (2 bytes), then w bytes
//                                -> r bytes
//         one SPI command: cs_n low, the w bytes out, then r bytes of zeros
//         out whose answers are sent back, cs_n high. Nothing comes back
//         for the w bytes, so a command that only writes has no answer.
//   'B'                          -> 1 byte: bit 0 is the busy pin
//   'R'                          -> 'K', after a reset of the chip
// Lengths are little-endian.
//
// The r bytes are paced by the UART's transmitter: the SPI clock stops
// between them. An SPI byte takes 16 * HALF clock periods, which must be
// less than a UART byte (10 * CLKS_PER_BIT), since the w bytes come as fast
// as the host sends them. A frame the host gives up (no byte for TIMEOUT
// clock periods) is ended: cs_n goes high.
module uart_spi #(
    parameter int CLKS_PER_BIT = 18,
    parameter int HALF         = 4,          // half an SPI clock period, in clk periods
    parameter int TIMEOUT      = 6_750_000,
    parameter int RST_CYCLES   = 16
) (
    input  logic clk,
    input  logic rst_n,
    input  logic rx,
    output logic tx,
    output logic sclk,
    output logic cs_n,
    output logic mosi,
    input  logic miso,
    input  logic busy_pin,
    output logic chip_rst_n
);
    localparam int TW = $clog2(TIMEOUT + 1);
    localparam int DW = $clog2((RST_CYCLES > 4 * HALF ? RST_CYCLES : 4 * HALF) + 1);

    logic [7:0] rx_data, tx_data;
    logic       rx_valid, tx_valid, tx_ready;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk, .rst_n, .rx, .data(rx_data), .valid(rx_valid));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk, .rst_n, .data(tx_data), .valid(tx_valid), .ready(tx_ready), .tx);

    typedef enum logic [3:0] {
        B_IDLE, B_HDR, B_OPEN, B_W, B_WS, B_R, B_RS, B_CLOSE, B_GAP, B_RESET, B_TX
    } bstate_t;
    bstate_t state, after_tx;

    logic [15:0]   wlen, rlen;
    logic [1:0]    hn;
    logic [DW-1:0] dly;
    logic [TW-1:0] idle;

    // the SPI byte in progress
    logic       e_busy, e_ph, e_done;
    logic [2:0] e_bit;
    logic [7:0] e_out, e_in;
    logic [DW-1:0] e_cnt;

    assign tx_valid = (state == B_TX) && tx_ready;

    // The chip's reset comes out of a flip-flop that has no reset of its
    // own: with one, the place and route tool times this module's reset
    // through that flip-flop into the chip's, as one path (it missed 54 MHz
    // by that alone).
    logic chip_rst;
    always_ff @(posedge clk) chip_rst_n <= !chip_rst;    // chip_rst is 1 in reset

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= B_IDLE;
            after_tx   <= B_IDLE;
            wlen       <= '0;
            rlen       <= '0;
            hn         <= '0;
            dly        <= '0;
            idle       <= '0;
            tx_data    <= '0;
            sclk       <= 1'b0;
            cs_n       <= 1'b1;
            mosi       <= 1'b0;
            chip_rst   <= 1'b1;
            e_busy     <= 1'b0;
            e_ph       <= 1'b0;
            e_done     <= 1'b0;
            e_bit      <= '0;
            e_out      <= '0;
            e_in       <= '0;
            e_cnt      <= '0;
        end else begin
            e_done     <= 1'b0;
            chip_rst   <= 1'b0;
            if (dly != '0) dly <= dly - 1'b1;

            if (e_busy) begin
                if (e_cnt != '0) e_cnt <= e_cnt - 1'b1;
                else begin
                    e_cnt <= DW'(HALF - 1);
                    e_ph  <= !e_ph;
                    if (!e_ph) begin
                        sclk <= 1'b1;
                        e_in <= {e_in[6:0], miso};
                    end else begin
                        sclk <= 1'b0;
                        if (e_bit == '0) begin
                            e_busy <= 1'b0;
                            e_done <= 1'b1;
                        end else begin
                            e_bit <= e_bit - 3'd1;
                            mosi  <= e_out[e_bit - 3'd1];
                        end
                    end
                end
            end

            case (state)
                B_IDLE: if (rx_valid) begin
                    case (rx_data)
                        "P": begin
                            tx_data  <= "K";
                            after_tx <= B_IDLE;
                            state    <= B_TX;
                        end
                        "B": begin
                            tx_data  <= {7'd0, busy_pin};
                            after_tx <= B_IDLE;
                            state    <= B_TX;
                        end
                        "R": begin
                            dly   <= DW'(RST_CYCLES);
                            state <= B_RESET;
                        end
                        "X": begin
                            hn    <= '0;
                            idle  <= '0;
                            state <= B_HDR;
                        end
                        default: ;
                    endcase
                end
                B_HDR: if (rx_valid) begin
                    idle <= '0;
                    hn   <= hn + 2'd1;
                    case (hn)
                        2'd0: wlen[7:0]  <= rx_data;
                        2'd1: wlen[15:8] <= rx_data;
                        2'd2: rlen[7:0]  <= rx_data;
                        default: begin
                            rlen[15:8] <= rx_data;
                            cs_n       <= 1'b0;
                            dly        <= DW'(HALF);
                            state      <= B_OPEN;
                        end
                    endcase
                end else if (idle == TW'(TIMEOUT)) state <= B_IDLE;
                else idle <= idle + 1'b1;
                B_OPEN: if (dly == '0) begin
                    idle <= '0;
                    if (wlen != '0)      state <= B_W;
                    else if (rlen != '0) state <= B_R;
                    else begin
                        dly   <= DW'(HALF);
                        state <= B_CLOSE;
                    end
                end
                B_W: if (rx_valid) begin
                    idle   <= '0;
                    e_out  <= rx_data;
                    mosi   <= rx_data[7];
                    e_bit  <= 3'd7;
                    e_ph   <= 1'b0;
                    e_cnt  <= DW'(HALF - 1);
                    e_busy <= 1'b1;
                    state  <= B_WS;
                end else if (idle == TW'(TIMEOUT)) begin
                    dly   <= DW'(HALF);
                    state <= B_CLOSE;
                end else idle <= idle + 1'b1;
                B_WS: if (e_done) begin
                    wlen <= wlen - 16'd1;
                    if (wlen != 16'd1)   state <= B_W;
                    else if (rlen != '0) state <= B_R;
                    else begin
                        dly   <= DW'(HALF);
                        state <= B_CLOSE;
                    end
                end
                B_R: begin
                    e_out  <= '0;
                    mosi   <= 1'b0;
                    e_bit  <= 3'd7;
                    e_ph   <= 1'b0;
                    e_cnt  <= DW'(HALF - 1);
                    e_busy <= 1'b1;
                    state  <= B_RS;
                end
                B_RS: if (e_done) begin
                    tx_data <= e_in;
                    rlen    <= rlen - 16'd1;
                    if (rlen != 16'd1) after_tx <= B_R;
                    else               after_tx <= B_CLOSE;
                    state <= B_TX;
                end
                B_TX: if (tx_ready) begin
                    dly   <= DW'(HALF);          // for B_CLOSE
                    state <= after_tx;
                end
                B_CLOSE: if (dly == '0) begin
                    cs_n  <= 1'b1;
                    dly   <= DW'(4 * HALF);
                    state <= B_GAP;
                end
                B_GAP: if (dly == '0) state <= B_IDLE;
                B_RESET: begin
                    chip_rst <= 1'b1;
                    if (dly == '0) begin
                        chip_rst <= 1'b0;
                        tx_data    <= "K";
                        after_tx   <= B_IDLE;
                        state      <= B_TX;
                    end
                end
                default: state <= B_IDLE;
            endcase
        end
    end
endmodule
