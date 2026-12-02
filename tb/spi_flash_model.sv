// Behavioural SPI NOR flash, mode 0, enough for fpga/spi_flash.sv: READ (03h)
// with a 24-bit address, streaming on past the end of the first byte, and
// JEDEC ID (9Fh). `mem` holds 2^AW bytes; addresses wrap, and bytes never
// written read as FFh, like erased flash. Data changes
// T_V ns after a falling SCK edge, as on a real part.
`timescale 1ns/1ps
module spi_flash_model #(
    parameter int  AW  = 20,
    parameter real T_V = 6.0
) (
    input  logic cs_n,
    input  logic sck,
    input  logic mosi,
    output logic miso
);
    logic [7:0]  mem [0:(1 << AW) - 1];
    logic [7:0]  cmd;
    logic [23:0] addr;
    int          nbit;            // bits received since CS fell
    logic [7:0]  obyte;
    int          obit;
    int          errors = 0;
    localparam logic [23:0] JEDEC = 24'hEF4017;   // a W25Q64-style ID

    initial miso = 1'bz;
    always @(negedge cs_n) begin nbit = 0; cmd = 0; addr = 0; end
    always @(posedge cs_n) miso <= #(T_V) 1'bz;

    always @(posedge sck) if (!cs_n) begin
        if (nbit < 8) cmd = {cmd[6:0], mosi};
        else if (nbit < 32 && cmd == 8'h03) addr = {addr[22:0], mosi};
        nbit++;
    end

    // output: the next bit after each falling edge once the command (and
    // address) is in
    always @(negedge sck) if (!cs_n) begin
        if (cmd == 8'h9F && nbit >= 8) begin
            obit = nbit - 8;
            if (obit < 24) miso <= #(T_V) JEDEC[23 - obit];
            else           miso <= #(T_V) 1'b1;
        end else if (cmd == 8'h03 && nbit >= 32) begin
            obit  = nbit - 32;
            obyte = mem[(addr + obit / 8) & ((1 << AW) - 1)];
            if ($isunknown(obyte)) obyte = 8'hff;        // erased
            miso <= #(T_V) obyte[7 - obit % 8];
        end else if (nbit == 8 && cmd != 8'h03 && cmd != 8'h9F) begin
            $display("SPI flash model: unsupported command %h", cmd);
            errors++;
        end
    end
endmodule
