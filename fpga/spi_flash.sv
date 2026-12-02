// Read-only SPI flash reader (mode 0), for the configuration flash of the
// Tang Nano 20K once the FPGA has booted from it.
//
// A pulse on `start` lowers CS, sends `cmd`, then the 24-bit `addr` if
// `with_addr`, and from then on clocks bytes in, presenting each one on
// `data` with a one-cycle `valid`, until `stop` (any cycle) raises CS again.
// `busy` is high from `start` until CS is back up. With cmd = 8'h03 (READ)
// this streams the flash from `addr` onwards; with 8'h9F (JEDEC ID) the
// first three bytes are the manufacturer and device ID.
//
// SCK is clk / (2 * HALF). READ (03h) is specified up to at least 33 MHz on
// common parts; HALF = 2 at 54 MHz gives 13.5 MHz.
module spi_flash #(
    parameter int HALF = 2
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,
    input  logic [7:0]  cmd,
    input  logic        with_addr,
    input  logic [23:0] addr,
    input  logic        stop,
    output logic [7:0]  data,
    output logic        valid,
    output logic        busy,

    output logic        spi_cs_n,
    output logic        spi_sck,
    output logic        spi_mosi,
    input  logic        spi_miso
);
    typedef enum logic [1:0] {F_IDLE, F_OUT, F_IN, F_END} fstate_t;
    fstate_t     fstate;
    logic [31:0] osh;                  // bits still to send, MSB first
    logic [5:0]  ocnt;                 // how many
    logic [7:0]  ish;
    logic [2:0]  icnt;
    logic [$clog2(HALF+1)-1:0] hc;

    assign busy = fstate != F_IDLE;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fstate   <= F_IDLE;
            spi_cs_n <= 1'b1;
            spi_sck  <= 1'b0;
            spi_mosi <= 1'b0;
            osh      <= '0;
            ocnt     <= '0;
            ish      <= '0;
            icnt     <= '0;
            hc       <= '0;
            data     <= '0;
            valid    <= 1'b0;
        end else begin
            valid <= 1'b0;
            case (fstate)
                F_IDLE: if (start) begin
                    spi_cs_n <= 1'b0;
                    spi_sck  <= 1'b0;
                    if (with_addr) begin
                        osh  <= {cmd, addr};
                        ocnt <= 6'd32;
                    end else begin
                        osh  <= {cmd, 24'd0};
                        ocnt <= 6'd8;
                    end
                    spi_mosi <= cmd[7];
                    icnt     <= '0;
                    hc       <= '0;
                    fstate   <= F_OUT;
                end
                F_OUT, F_IN: begin
                    if (stop) begin
                        spi_sck <= 1'b0;
                        hc      <= '0;
                        fstate  <= F_END;
                    end else if (hc != ($bits(hc))'(HALF - 1)) begin
                        hc <= hc + 1'b1;
                    end else begin
                        hc      <= '0;
                        spi_sck <= !spi_sck;
                        if (!spi_sck) begin
                            // rising edge: the flash samples MOSI, we sample MISO
                            if (fstate == F_IN) begin
                                ish  <= {ish[6:0], spi_miso};
                                icnt <= icnt + 3'd1;
                                if (icnt == 3'd7) begin
                                    data  <= {ish[6:0], spi_miso};
                                    valid <= 1'b1;
                                end
                            end
                        end else begin
                            // falling edge: next bit out, or switch to reading
                            if (fstate == F_OUT) begin
                                osh  <= {osh[30:0], 1'b0};
                                ocnt <= ocnt - 6'd1;
                                spi_mosi <= osh[30];
                                if (ocnt == 6'd1) fstate <= F_IN;
                            end
                        end
                    end
                end
                F_END: begin
                    // CS high for at least HALF cycles before the next command
                    spi_cs_n <= 1'b1;
                    if (hc != ($bits(hc))'(HALF - 1)) hc <= hc + 1'b1;
                    else if (spi_cs_n) fstate <= F_IDLE;
                end
                default: fstate <= F_IDLE;
            endcase
        end
    end
endmodule
