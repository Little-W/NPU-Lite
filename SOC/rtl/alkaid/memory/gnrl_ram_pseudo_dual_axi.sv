/*
 The MIT License (MIT)

 Copyright © 2025 Yusen Wang @yusen.w@qq.com
 */

`timescale 1ns/1ps
`include "defines.svh"

// Compatibility name for the former pseudo-dual RAM integration point.
// Its bus is now natively AXI4-Full; there is no AXI4-to-AXI-Lite conversion
// in this path.  The legacy raw-data outputs remain observation-only signals
// for timing instrumentation in older test benches.
module gnrl_ram_pseudo_dual_axi #(
    parameter integer ADDR_WIDTH = 16,
    parameter integer DATA_WIDTH = 32,
    parameter bit     INIT_MEM = 1'b1,
    parameter         INIT_FILE = "prog.mem",
    parameter integer C_S_AXI_ID_WIDTH   = 2,
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 16,
    parameter bit     REGISTER_RDATA = 1'b0,
    parameter integer OUTSTANDING_DEPTH = 8
) (
    input  wire                              S_AXI_ACLK,
    input  wire                              S_AXI_ARESETN,
    input  wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_AWID,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_AWADDR,
    input  wire [7:0]                        S_AXI_AWLEN,
    input  wire [2:0]                        S_AXI_AWSIZE,
    input  wire [1:0]                        S_AXI_AWBURST,
    input  wire                              S_AXI_AWLOCK,
    input  wire [3:0]                        S_AXI_AWCACHE,
    input  wire [2:0]                        S_AXI_AWPROT,
    input  wire [3:0]                        S_AXI_AWQOS,
    input  wire                              S_AXI_AWVALID,
    output wire                              S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_WDATA,
    input  wire [C_S_AXI_DATA_WIDTH/8-1:0]   S_AXI_WSTRB,
    input  wire                              S_AXI_WLAST,
    input  wire                              S_AXI_WVALID,
    output wire                              S_AXI_WREADY,
    output wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_BID,
    output wire [1:0]                        S_AXI_BRESP,
    output wire                              S_AXI_BVALID,
    input  wire                              S_AXI_BREADY,
    input  wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_ARID,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_ARADDR,
    input  wire [7:0]                        S_AXI_ARLEN,
    input  wire [2:0]                        S_AXI_ARSIZE,
    input  wire [1:0]                        S_AXI_ARBURST,
    input  wire                              S_AXI_ARLOCK,
    input  wire [3:0]                        S_AXI_ARCACHE,
    input  wire [2:0]                        S_AXI_ARPROT,
    input  wire [3:0]                        S_AXI_ARQOS,
    input  wire                              S_AXI_ARVALID,
    output wire                              S_AXI_ARREADY,
    output wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_RID,
    output wire [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_RDATA,
    output wire [1:0]                        S_AXI_RRESP,
    output wire                              S_AXI_RLAST,
    output wire                              S_AXI_RVALID,
    input  wire                              S_AXI_RREADY,
    output wire [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_RDATA_RAW,
    output wire [C_S_AXI_DATA_WIDTH-1:0]     S_AXI_RDATA_FIFO_HEAD,
    output wire                              S_AXI_RDATA_FIFO_NONEMPTY
);

    wire [ADDR_WIDTH-1:0]           ram_waddr;
    wire [ADDR_WIDTH-1:0]           ram_raddr;
    wire [DATA_WIDTH-1:0]           ram_wdata;
    wire [(DATA_WIDTH/8)-1:0]       ram_we_mask;
    wire                            ram_we;
    wire [DATA_WIDTH-1:0]           ram_rdata;

    // Keep the AXI4-Full transaction state outside of the memory array.  The
    // synchronous read port below matches FPGA block-RAM inference templates;
    // IDs, bursts, lock and outstanding descriptors remain in the controller.
    pdram_axi_controller #(
        .ADDR_WIDTH(ADDR_WIDTH), .DATA_WIDTH(DATA_WIDTH),
        .C_S_AXI_ID_WIDTH(C_S_AXI_ID_WIDTH),
        .C_S_AXI_DATA_WIDTH(C_S_AXI_DATA_WIDTH),
        .C_S_AXI_ADDR_WIDTH(C_S_AXI_ADDR_WIDTH),
        .REGISTER_RDATA(REGISTER_RDATA),
        .OUTSTANDING_DEPTH(OUTSTANDING_DEPTH)
    ) axi_controller_inst (
        .S_AXI_ACLK, .S_AXI_ARESETN,
        .S_AXI_AWID, .S_AXI_AWADDR, .S_AXI_AWLEN, .S_AXI_AWSIZE,
        .S_AXI_AWBURST, .S_AXI_AWLOCK, .S_AXI_AWCACHE, .S_AXI_AWPROT,
        .S_AXI_AWQOS, .S_AXI_AWVALID, .S_AXI_AWREADY,
        .S_AXI_WDATA, .S_AXI_WSTRB, .S_AXI_WLAST, .S_AXI_WVALID,
        .S_AXI_WREADY, .S_AXI_BID, .S_AXI_BRESP, .S_AXI_BVALID,
        .S_AXI_BREADY, .S_AXI_ARID, .S_AXI_ARADDR, .S_AXI_ARLEN,
        .S_AXI_ARSIZE, .S_AXI_ARBURST, .S_AXI_ARLOCK, .S_AXI_ARCACHE,
        .S_AXI_ARPROT, .S_AXI_ARQOS, .S_AXI_ARVALID, .S_AXI_ARREADY,
        .S_AXI_RID, .S_AXI_RDATA, .S_AXI_RRESP, .S_AXI_RLAST,
        .S_AXI_RVALID, .S_AXI_RREADY,
        .S_AXI_RDATA_RAW, .S_AXI_RDATA_FIFO_HEAD,
        .S_AXI_RDATA_FIFO_NONEMPTY,
        .ram_waddr, .ram_raddr, .ram_wdata, .ram_we_mask, .ram_we,
        .ram_rdata
    );

    gnrl_ram_pseudo_dual #(
        .ADDR_WIDTH(ADDR_WIDTH), .DATA_WIDTH(DATA_WIDTH),
        .INIT_MEM(INIT_MEM), .INIT_FILE(INIT_FILE)
    ) ram_inst (
        .clk(S_AXI_ACLK), .rst_n(S_AXI_ARESETN),
        .we_i(ram_we), .we_mask_i(ram_we_mask),
        .waddr_i(ram_waddr), .data_i(ram_wdata),
        .raddr_i(ram_raddr), .data_o(ram_rdata)
    );

endmodule
