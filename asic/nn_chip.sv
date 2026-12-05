// nn_accel with its memories sized to one compiled network, the block that
// goes through physical design together with its SRAM macros (asic/chip.sh).
// The network's net_params.vh must be on the include path, as for the FPGA
// top level. Address widths stay nn_accel's defaults, so the ports are the
// ones tb_nn_accel drives; only the depths follow the network: the layer
// table, the parameters, the four buffers (an unused one is a single word),
// the activation tables (none if the network has none), and the weights,
// all of them on the chip (no W_EXT).
//
// The FILE parameters are for simulation: asic/sram_sp_sky130.sv copies the
// images into the macros' models. On a chip nothing is preloaded, and the
// weights, the parameters and the activation tables have no write port yet,
// so this block is a layout exercise, not a working chip.
module nn_chip #(
    parameter int P          = 8,
    parameter int W_AW       = 14,
    parameter int A_AW       = 11,
    parameter int MAX_LAYERS = 64
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                cfg_we,
    input  logic [$clog2(MAX_LAYERS)-1:0] cfg_addr,
    input  logic [319:0]        cfg_data,
    input  logic                in_we,
    input  logic [A_AW-1:0]     in_addr,
    input  logic [P*8-1:0]      in_data,
    output logic                wl_wait,
    output logic [$clog2(MAX_LAYERS):0] wl_layer,
    output logic [19:0]         wl_base,
    input  logic                wl_ready,
    input  logic [W_AW-1:0]     wl_off,
    input  logic                w_we,
    input  logic [W_AW-1:0]     w_waddr,
    input  logic [P*8-1:0]      w_wdata,
    input  logic                start,
    input  logic [11:0]         tok_pos,
    input  logic [$clog2(MAX_LAYERS):0] num_layers,
    output logic                busy,
    output logic                done,
    output logic [11:0]         class_idx,
    output logic                logit_valid,
    output logic [11:0]         logit_idx,
    output logic signed [31:0]  logit_data
);
`include "net_params.vh"

    nn_accel #(
        .P(P), .W_AW(W_AW), .A_AW(A_AW), .MAX_LAYERS(MAX_LAYERS),
        .W_DEPTH(NET_W_WORDS), .BUFA_DEPTH(NET_A_WORDS), .BUFB_DEPTH(NET_B_WORDS),
        .BUFC_DEPTH(NET_C_WORDS), .BUFD_DEPTH(NET_D_WORDS), .B_DEPTH(NET_P_WORDS),
        .L_DEPTH(NET_LAYERS), .ACT_TABLES(NET_ACT_TABLES),
        .W_FILE(NET_WEIGHTS_FILE), .B_FILE(NET_PARAMS_FILE),
        .BUFA_FILE(NET_BUFA_FILE), .BUFB_FILE(NET_BUFB_FILE),
        .BUFC_FILE(NET_BUFC_FILE), .BUFD_FILE(NET_BUFD_FILE),
        .ACT_FILE(NET_ACT_FILE)
    ) u_acc (
        .clk, .rst_n, .cfg_we, .cfg_addr, .cfg_data, .in_we, .in_addr, .in_data,
        .wl_wait, .wl_layer, .wl_base, .wl_ready, .wl_off, .w_we, .w_waddr, .w_wdata,
        .start, .tok_pos, .num_layers, .busy, .done, .class_idx,
        .logit_valid, .logit_idx, .logit_data
    );

    initial if (NET_LANES != P) $fatal(1, "nn_chip: the network was compiled for %0d lanes", NET_LANES);
endmodule
