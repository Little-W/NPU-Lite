`timescale 1ns/1ps

// NPU DMA uses native ID8/address64/data64.  The downstream M2 arbiter
// accepts one read and one write at a time.  The boundary keeps the native
// response IDs without widening every CPU-fabric channel.  The FIFO contains
// all five AXI4-Full channels and STAGES is its registered delay count.
module npu_axi_master_boundary #(
    parameter int FABRIC_ID_WIDTH = 2,
    parameter int STAGES = 1
) (
    input wire clk,
    input wire rst_n,
    input  wire [7:0] S_AXI_AWID,
    input  wire [63:0] S_AXI_AWADDR,
    input  wire [7:0] S_AXI_AWLEN,
    input  wire [2:0] S_AXI_AWSIZE,
    input  wire [1:0] S_AXI_AWBURST,
    input  wire S_AXI_AWLOCK,
    input  wire [3:0] S_AXI_AWCACHE,
    input  wire [2:0] S_AXI_AWPROT,
    input  wire [3:0] S_AXI_AWQOS,
    input  wire S_AXI_AWVALID,
    output wire S_AXI_AWREADY,
    input  wire [63:0] S_AXI_WDATA,
    input  wire [7:0] S_AXI_WSTRB,
    input  wire S_AXI_WLAST,
    input  wire S_AXI_WVALID,
    output wire S_AXI_WREADY,
    output wire [7:0] S_AXI_BID,
    output wire [1:0] S_AXI_BRESP,
    output wire S_AXI_BVALID,
    input  wire S_AXI_BREADY,
    input  wire [7:0] S_AXI_ARID,
    input  wire [63:0] S_AXI_ARADDR,
    input  wire [7:0] S_AXI_ARLEN,
    input  wire [2:0] S_AXI_ARSIZE,
    input  wire [1:0] S_AXI_ARBURST,
    input  wire S_AXI_ARLOCK,
    input  wire [3:0] S_AXI_ARCACHE,
    input  wire [2:0] S_AXI_ARPROT,
    input  wire [3:0] S_AXI_ARQOS,
    input  wire S_AXI_ARVALID,
    output wire S_AXI_ARREADY,
    output wire [7:0] S_AXI_RID,
    output wire [63:0] S_AXI_RDATA,
    output wire [1:0] S_AXI_RRESP,
    output wire S_AXI_RLAST,
    output wire S_AXI_RVALID,
    input  wire S_AXI_RREADY,
    output wire [FABRIC_ID_WIDTH-1:0] M_AXI_AWID,
    output wire [63:0] M_AXI_AWADDR,
    output wire [7:0] M_AXI_AWLEN,
    output wire [2:0] M_AXI_AWSIZE,
    output wire [1:0] M_AXI_AWBURST,
    output wire M_AXI_AWLOCK,
    output wire [3:0] M_AXI_AWCACHE,
    output wire [2:0] M_AXI_AWPROT,
    output wire [3:0] M_AXI_AWQOS,
    output wire M_AXI_AWVALID,
    input  wire M_AXI_AWREADY,
    output wire [63:0] M_AXI_WDATA,
    output wire [7:0] M_AXI_WSTRB,
    output wire M_AXI_WLAST,
    output wire M_AXI_WVALID,
    input  wire M_AXI_WREADY,
    input  wire [FABRIC_ID_WIDTH-1:0] M_AXI_BID,
    input  wire [1:0] M_AXI_BRESP,
    input  wire M_AXI_BVALID,
    output wire M_AXI_BREADY,
    output wire [FABRIC_ID_WIDTH-1:0] M_AXI_ARID,
    output wire [63:0] M_AXI_ARADDR,
    output wire [7:0] M_AXI_ARLEN,
    output wire [2:0] M_AXI_ARSIZE,
    output wire [1:0] M_AXI_ARBURST,
    output wire M_AXI_ARLOCK,
    output wire [3:0] M_AXI_ARCACHE,
    output wire [2:0] M_AXI_ARPROT,
    output wire [3:0] M_AXI_ARQOS,
    output wire M_AXI_ARVALID,
    input  wire M_AXI_ARREADY,
    input  wire [FABRIC_ID_WIDTH-1:0] M_AXI_RID,
    input  wire [63:0] M_AXI_RDATA,
    input  wire [1:0] M_AXI_RRESP,
    input  wire M_AXI_RLAST,
    input  wire M_AXI_RVALID,
    output wire M_AXI_RREADY
);
    wire [7:0] fifo_AWID;
    wire [63:0] fifo_AWADDR;
    wire [7:0] fifo_AWLEN;
    wire [2:0] fifo_AWSIZE;
    wire [1:0] fifo_AWBURST;
    wire fifo_AWLOCK;
    wire [3:0] fifo_AWCACHE;
    wire [2:0] fifo_AWPROT;
    wire [3:0] fifo_AWQOS;
    wire fifo_AWVALID;
    wire fifo_AWREADY;
    wire fifo_S_AXI_AWREADY;
    wire [63:0] fifo_WDATA;
    wire [7:0] fifo_WSTRB;
    wire fifo_WLAST;
    wire fifo_WVALID;
    wire fifo_WREADY;
    wire [7:0] fifo_BID;
    wire [1:0] fifo_BRESP;
    wire fifo_BVALID;
    wire fifo_BREADY;
    wire [7:0] fifo_ARID;
    wire [63:0] fifo_ARADDR;
    wire [7:0] fifo_ARLEN;
    wire [2:0] fifo_ARSIZE;
    wire [1:0] fifo_ARBURST;
    wire fifo_ARLOCK;
    wire [3:0] fifo_ARCACHE;
    wire [2:0] fifo_ARPROT;
    wire [3:0] fifo_ARQOS;
    wire fifo_ARVALID;
    wire fifo_ARREADY;
    wire [7:0] fifo_RID;
    wire [63:0] fifo_RDATA;
    wire [1:0] fifo_RRESP;
    wire fifo_RLAST;
    wire fifo_RVALID;
    wire fifo_RREADY;
    // M2 owns only one downstream write at a time.  A channel FIFO may hold
    // two W beats, but it must never let W from a later AW pass the WLAST of
    // the active transaction before its B has been captured.  Gate *AW
    // admission* (not the FIFO's data path) until the downstream B handshake;
    // this preserves the generic FIFO's no-combinational-path property and
    // keeps the one-entry M2 ownership contract explicit.
    reg write_admitted_q;
    reg [7:0] read_id_q, write_id_q;
    wire s_aw_fire = S_AXI_AWVALID && S_AXI_AWREADY;
    wire m_b_capture = M_AXI_BVALID && M_AXI_BREADY;
    assign S_AXI_AWREADY = fifo_S_AXI_AWREADY && !write_admitted_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            read_id_q <= '0;
            write_id_q <= '0;
            write_admitted_q <= 1'b0;
        end else begin
            if (M_AXI_ARVALID && M_AXI_ARREADY) read_id_q <= fifo_ARID;
            if (M_AXI_AWVALID && M_AXI_AWREADY) write_id_q <= fifo_AWID;
            if (s_aw_fire)
                write_admitted_q <= 1'b1;
            else if (m_b_capture)
                write_admitted_q <= 1'b0;
        end
    end
    // A zero-latency target may return its first beat with AR acceptance.
    assign fifo_RID = (M_AXI_ARVALID && M_AXI_ARREADY) ? fifo_ARID : read_id_q;
    assign fifo_BID = (M_AXI_AWVALID && M_AXI_AWREADY) ? fifo_AWID : write_id_q;
    assign M_AXI_ARID = '0;
    assign M_AXI_AWID = '0;
    assign M_AXI_AWADDR = fifo_AWADDR;
    assign M_AXI_AWLEN = fifo_AWLEN;
    assign M_AXI_AWSIZE = fifo_AWSIZE;
    assign M_AXI_AWBURST = fifo_AWBURST;
    assign M_AXI_AWLOCK = fifo_AWLOCK;
    assign M_AXI_AWCACHE = fifo_AWCACHE;
    assign M_AXI_AWPROT = fifo_AWPROT;
    assign M_AXI_AWQOS = fifo_AWQOS;
    assign M_AXI_AWVALID = fifo_AWVALID;
    assign fifo_AWREADY = M_AXI_AWREADY;
    assign M_AXI_WDATA = fifo_WDATA;
    assign M_AXI_WSTRB = fifo_WSTRB;
    assign M_AXI_WLAST = fifo_WLAST;
    assign M_AXI_WVALID = fifo_WVALID;
    assign fifo_WREADY = M_AXI_WREADY;
    assign fifo_BRESP = M_AXI_BRESP;
    assign fifo_BVALID = M_AXI_BVALID;
    assign M_AXI_BREADY = fifo_BREADY;
    assign M_AXI_ARADDR = fifo_ARADDR;
    assign M_AXI_ARLEN = fifo_ARLEN;
    assign M_AXI_ARSIZE = fifo_ARSIZE;
    assign M_AXI_ARBURST = fifo_ARBURST;
    assign M_AXI_ARLOCK = fifo_ARLOCK;
    assign M_AXI_ARCACHE = fifo_ARCACHE;
    assign M_AXI_ARPROT = fifo_ARPROT;
    assign M_AXI_ARQOS = fifo_ARQOS;
    assign M_AXI_ARVALID = fifo_ARVALID;
    assign fifo_ARREADY = M_AXI_ARREADY;
    assign fifo_RDATA = M_AXI_RDATA;
    assign fifo_RRESP = M_AXI_RRESP;
    assign fifo_RLAST = M_AXI_RLAST;
    assign fifo_RVALID = M_AXI_RVALID;
    assign M_AXI_RREADY = fifo_RREADY;
    axi_full_pingpong #(
        .C_AXI_ID_WIDTH(8), .C_AXI_ADDR_WIDTH(64), .C_AXI_DATA_WIDTH(64),
        .STAGES(STAGES)
    ) u_fifo (
        .clk(clk), .rst_n(rst_n),
        .S_AXI_AWID(S_AXI_AWID),
        .M_AXI_AWID(fifo_AWID),
        .S_AXI_AWADDR(S_AXI_AWADDR),
        .M_AXI_AWADDR(fifo_AWADDR),
        .S_AXI_AWLEN(S_AXI_AWLEN),
        .M_AXI_AWLEN(fifo_AWLEN),
        .S_AXI_AWSIZE(S_AXI_AWSIZE),
        .M_AXI_AWSIZE(fifo_AWSIZE),
        .S_AXI_AWBURST(S_AXI_AWBURST),
        .M_AXI_AWBURST(fifo_AWBURST),
        .S_AXI_AWLOCK(S_AXI_AWLOCK),
        .M_AXI_AWLOCK(fifo_AWLOCK),
        .S_AXI_AWCACHE(S_AXI_AWCACHE),
        .M_AXI_AWCACHE(fifo_AWCACHE),
        .S_AXI_AWPROT(S_AXI_AWPROT),
        .M_AXI_AWPROT(fifo_AWPROT),
        .S_AXI_AWQOS(S_AXI_AWQOS),
        .M_AXI_AWQOS(fifo_AWQOS),
        .S_AXI_AWVALID(S_AXI_AWVALID && !write_admitted_q),
        .M_AXI_AWVALID(fifo_AWVALID),
        .S_AXI_AWREADY(fifo_S_AXI_AWREADY),
        .M_AXI_AWREADY(fifo_AWREADY),
        .S_AXI_WDATA(S_AXI_WDATA),
        .M_AXI_WDATA(fifo_WDATA),
        .S_AXI_WSTRB(S_AXI_WSTRB),
        .M_AXI_WSTRB(fifo_WSTRB),
        .S_AXI_WLAST(S_AXI_WLAST),
        .M_AXI_WLAST(fifo_WLAST),
        .S_AXI_WVALID(S_AXI_WVALID),
        .M_AXI_WVALID(fifo_WVALID),
        .S_AXI_WREADY(S_AXI_WREADY),
        .M_AXI_WREADY(fifo_WREADY),
        .S_AXI_BID(S_AXI_BID),
        .M_AXI_BID(fifo_BID),
        .S_AXI_BRESP(S_AXI_BRESP),
        .M_AXI_BRESP(fifo_BRESP),
        .S_AXI_BVALID(S_AXI_BVALID),
        .M_AXI_BVALID(fifo_BVALID),
        .S_AXI_BREADY(S_AXI_BREADY),
        .M_AXI_BREADY(fifo_BREADY),
        .S_AXI_ARID(S_AXI_ARID),
        .M_AXI_ARID(fifo_ARID),
        .S_AXI_ARADDR(S_AXI_ARADDR),
        .M_AXI_ARADDR(fifo_ARADDR),
        .S_AXI_ARLEN(S_AXI_ARLEN),
        .M_AXI_ARLEN(fifo_ARLEN),
        .S_AXI_ARSIZE(S_AXI_ARSIZE),
        .M_AXI_ARSIZE(fifo_ARSIZE),
        .S_AXI_ARBURST(S_AXI_ARBURST),
        .M_AXI_ARBURST(fifo_ARBURST),
        .S_AXI_ARLOCK(S_AXI_ARLOCK),
        .M_AXI_ARLOCK(fifo_ARLOCK),
        .S_AXI_ARCACHE(S_AXI_ARCACHE),
        .M_AXI_ARCACHE(fifo_ARCACHE),
        .S_AXI_ARPROT(S_AXI_ARPROT),
        .M_AXI_ARPROT(fifo_ARPROT),
        .S_AXI_ARQOS(S_AXI_ARQOS),
        .M_AXI_ARQOS(fifo_ARQOS),
        .S_AXI_ARVALID(S_AXI_ARVALID),
        .M_AXI_ARVALID(fifo_ARVALID),
        .S_AXI_ARREADY(S_AXI_ARREADY),
        .M_AXI_ARREADY(fifo_ARREADY),
        .S_AXI_RID(S_AXI_RID),
        .M_AXI_RID(fifo_RID),
        .S_AXI_RDATA(S_AXI_RDATA),
        .M_AXI_RDATA(fifo_RDATA),
        .S_AXI_RRESP(S_AXI_RRESP),
        .M_AXI_RRESP(fifo_RRESP),
        .S_AXI_RLAST(S_AXI_RLAST),
        .M_AXI_RLAST(fifo_RLAST),
        .S_AXI_RVALID(S_AXI_RVALID),
        .M_AXI_RVALID(fifo_RVALID),
        .S_AXI_RREADY(S_AXI_RREADY),
        .M_AXI_RREADY(fifo_RREADY)
    );
endmodule
