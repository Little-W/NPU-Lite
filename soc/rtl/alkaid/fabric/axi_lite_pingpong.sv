/*
 * Elastic AXI4-Full channel pipelines.
 *
 * The historical file name is retained for source-list compatibility.  Both
 * public wrappers below now carry the complete AXI4 metadata, including ID,
 * burst shape and lock.  No AXI4-to-Lite conversion happens in this path.
 */

module alkaid_axi_pingpong_stage #(
    parameter int DATA_WIDTH = 1
) (
    input wire clk, input wire rst_n,
    input wire in_valid, output wire in_ready,
    input wire [DATA_WIDTH-1:0] in_data,
    output wire out_valid, input wire out_ready,
    output wire [DATA_WIDTH-1:0] out_data
);
    // Every configured stage is one ordinary valid/ready FIFO entry.  More
    // capacity is expressed by cascading STAGES entries in axi_pingpong_pipeline;
    // the storage primitive itself never owns routing or cross-channel state.
    logic [DATA_WIDTH-1:0] data_q;
    logic valid_q;
    wire push = in_valid && in_ready;
    wire pop = out_valid && out_ready;

    assign out_valid = valid_q;
    // An empty registered FIFO never presents a transaction.  Its payload is
    // a protocol don't-care; drive a constant rather than leaking the
    // upstream combinational cone into the downstream channel.
    assign out_data = valid_q ? data_q : '0;
    // A full entry remains back-pressured for this cycle, even if its output
    // is consumed.  This keeps READY a function of local FIFO occupancy only.
    assign in_ready = !valid_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_q <= 1'b0;
        end else if (valid_q) begin
            if (pop) valid_q <= 1'b0;
        end else if (push) begin
            valid_q <= 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        if (!valid_q && push) begin
            data_q <= in_data;
        end
    end
endmodule

module axi_pingpong_pipeline #(
    parameter int DATA_WIDTH = 1,
    parameter int STAGES = 0
) (
    input wire clk, input wire rst_n,
    input wire in_valid, output wire in_ready,
    input wire [DATA_WIDTH-1:0] in_data,
    output wire out_valid, input wire out_ready,
    output wire [DATA_WIDTH-1:0] out_data
);
    wire valid_link [0:STAGES];
    wire ready_link [0:STAGES];
    wire [DATA_WIDTH-1:0] data_link [0:STAGES];
    assign valid_link[0] = in_valid;
    assign data_link[0] = in_data;
    assign in_ready = ready_link[0];
    assign out_valid = valid_link[STAGES];
    assign out_data = data_link[STAGES];
    assign ready_link[STAGES] = out_ready;
    for (genvar stage = 0; stage < STAGES; stage++) begin : g_stage
        alkaid_axi_pingpong_stage #(.DATA_WIDTH(DATA_WIDTH)) u_stage (
            .clk(clk), .rst_n(rst_n), .in_valid(valid_link[stage]),
            .in_ready(ready_link[stage]), .in_data(data_link[stage]),
            .out_valid(valid_link[stage+1]), .out_ready(ready_link[stage+1]),
            .out_data(data_link[stage+1])
        );
    end
`ifndef SYNTHESIS
    if ((STAGES < 0) || (STAGES > 2)) begin : g_invalid_stage_count
        initial $fatal(1, "AXI ping-pong STAGES must be in the range 0..2");
    end
`endif
endmodule

// Kept under the legacy name to avoid source-list churn.  This is a native
// AXI4-Full read pipeline: all AR and R metadata travels with each beat.
module axi_lite_read_pingpong #(
    parameter int C_AXI_ID_WIDTH = 1,
    parameter int C_AXI_DATA_WIDTH = 32,
    parameter int C_AXI_ADDR_WIDTH = 32,
    // Each channel receives STAGES ordinary registered FIFO entries.  This
    // wrapper is retained for the read-only M0 port; full AXI links use the
    // five-channel wrapper below.
    parameter int STAGES = 0
) (
    input wire clk, input wire rst_n,
    input wire [C_AXI_ID_WIDTH-1:0] S_AXI_ARID,
    input wire [C_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input wire [7:0] S_AXI_ARLEN,
    input wire [2:0] S_AXI_ARSIZE,
    input wire [1:0] S_AXI_ARBURST,
    input wire S_AXI_ARLOCK,
    input wire [3:0] S_AXI_ARCACHE,
    input wire [2:0] S_AXI_ARPROT,
    input wire [3:0] S_AXI_ARQOS,
    input wire S_AXI_ARVALID, output wire S_AXI_ARREADY,
    output wire [C_AXI_ID_WIDTH-1:0] S_AXI_RID,
    output wire [C_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0] S_AXI_RRESP, output wire S_AXI_RLAST,
    output wire S_AXI_RVALID, input wire S_AXI_RREADY,
    output wire [C_AXI_ID_WIDTH-1:0] M_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0] M_AXI_ARLEN,
    output wire [2:0] M_AXI_ARSIZE,
    output wire [1:0] M_AXI_ARBURST,
    output wire M_AXI_ARLOCK,
    output wire [3:0] M_AXI_ARCACHE,
    output wire [2:0] M_AXI_ARPROT,
    output wire [3:0] M_AXI_ARQOS,
    output wire M_AXI_ARVALID, input wire M_AXI_ARREADY,
    input wire [C_AXI_ID_WIDTH-1:0] M_AXI_RID,
    input wire [C_AXI_DATA_WIDTH-1:0] M_AXI_RDATA,
    input wire [1:0] M_AXI_RRESP, input wire M_AXI_RLAST,
    input wire M_AXI_RVALID, output wire M_AXI_RREADY
);
    localparam int AR_WIDTH = C_AXI_ID_WIDTH + C_AXI_ADDR_WIDTH + 25;
    localparam int R_WIDTH = C_AXI_ID_WIDTH + C_AXI_DATA_WIDTH + 3;
    wire [AR_WIDTH-1:0] s_ar_payload = {S_AXI_ARID, S_AXI_ARADDR, S_AXI_ARLEN,
        S_AXI_ARSIZE, S_AXI_ARBURST, S_AXI_ARLOCK, S_AXI_ARCACHE, S_AXI_ARPROT, S_AXI_ARQOS};
    wire [AR_WIDTH-1:0] m_ar_payload;
    wire [R_WIDTH-1:0] m_r_payload = {M_AXI_RID, M_AXI_RDATA, M_AXI_RRESP, M_AXI_RLAST};
    wire [R_WIDTH-1:0] s_r_payload;
    axi_pingpong_pipeline #(.DATA_WIDTH(AR_WIDTH), .STAGES(STAGES)) u_ar (
        .clk(clk), .rst_n(rst_n), .in_valid(S_AXI_ARVALID), .in_ready(S_AXI_ARREADY),
        .in_data(s_ar_payload), .out_valid(M_AXI_ARVALID), .out_ready(M_AXI_ARREADY), .out_data(m_ar_payload));
    axi_pingpong_pipeline #(.DATA_WIDTH(R_WIDTH), .STAGES(STAGES)) u_r (
        .clk(clk), .rst_n(rst_n), .in_valid(M_AXI_RVALID), .in_ready(M_AXI_RREADY),
        .in_data(m_r_payload), .out_valid(S_AXI_RVALID), .out_ready(S_AXI_RREADY), .out_data(s_r_payload));
    assign {M_AXI_ARID, M_AXI_ARADDR, M_AXI_ARLEN, M_AXI_ARSIZE, M_AXI_ARBURST,
        M_AXI_ARLOCK, M_AXI_ARCACHE, M_AXI_ARPROT, M_AXI_ARQOS} = m_ar_payload;
    assign {S_AXI_RID, S_AXI_RDATA, S_AXI_RRESP, S_AXI_RLAST} = s_r_payload;
endmodule

// Kept under the legacy name to avoid source-list churn.  All five AXI4-Full
// channels are elastic independently; metadata cannot be detached from a
// request when STAGES is nonzero.  A wrapper is placed at one boundary of the
// crossbar, so it always contains all five AXI4-Full channels.
module axi_lite_pingpong #(
    parameter int C_AXI_ID_WIDTH = 1,
    parameter int C_AXI_DATA_WIDTH = 32,
    parameter int C_AXI_ADDR_WIDTH = 32,
    parameter int STAGES = 0
) (
    input wire clk, input wire rst_n,
    input wire [C_AXI_ID_WIDTH-1:0] S_AXI_AWID,
    input wire [C_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input wire [7:0] S_AXI_AWLEN,
    input wire [2:0] S_AXI_AWSIZE,
    input wire [1:0] S_AXI_AWBURST,
    input wire S_AXI_AWLOCK,
    input wire [3:0] S_AXI_AWCACHE,
    input wire [2:0] S_AXI_AWPROT,
    input wire [3:0] S_AXI_AWQOS,
    input wire S_AXI_AWVALID, output wire S_AXI_AWREADY,
    input wire [C_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input wire [(C_AXI_DATA_WIDTH/8)-1:0] S_AXI_WSTRB,
    input wire S_AXI_WLAST, input wire S_AXI_WVALID, output wire S_AXI_WREADY,
    output wire [C_AXI_ID_WIDTH-1:0] S_AXI_BID,
    output wire [1:0] S_AXI_BRESP, output wire S_AXI_BVALID, input wire S_AXI_BREADY,
    input wire [C_AXI_ID_WIDTH-1:0] S_AXI_ARID,
    input wire [C_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input wire [7:0] S_AXI_ARLEN,
    input wire [2:0] S_AXI_ARSIZE,
    input wire [1:0] S_AXI_ARBURST,
    input wire S_AXI_ARLOCK,
    input wire [3:0] S_AXI_ARCACHE,
    input wire [2:0] S_AXI_ARPROT,
    input wire [3:0] S_AXI_ARQOS,
    input wire S_AXI_ARVALID, output wire S_AXI_ARREADY,
    output wire [C_AXI_ID_WIDTH-1:0] S_AXI_RID,
    output wire [C_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0] S_AXI_RRESP, output wire S_AXI_RLAST,
    output wire S_AXI_RVALID, input wire S_AXI_RREADY,
    output wire [C_AXI_ID_WIDTH-1:0] M_AXI_AWID,
    output wire [C_AXI_ADDR_WIDTH-1:0] M_AXI_AWADDR,
    output wire [7:0] M_AXI_AWLEN,
    output wire [2:0] M_AXI_AWSIZE,
    output wire [1:0] M_AXI_AWBURST,
    output wire M_AXI_AWLOCK,
    output wire [3:0] M_AXI_AWCACHE,
    output wire [2:0] M_AXI_AWPROT,
    output wire [3:0] M_AXI_AWQOS,
    output wire M_AXI_AWVALID, input wire M_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0] M_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] M_AXI_WSTRB,
    output wire M_AXI_WLAST, output wire M_AXI_WVALID, input wire M_AXI_WREADY,
    input wire [C_AXI_ID_WIDTH-1:0] M_AXI_BID,
    input wire [1:0] M_AXI_BRESP, input wire M_AXI_BVALID, output wire M_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0] M_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0] M_AXI_ARLEN,
    output wire [2:0] M_AXI_ARSIZE,
    output wire [1:0] M_AXI_ARBURST,
    output wire M_AXI_ARLOCK,
    output wire [3:0] M_AXI_ARCACHE,
    output wire [2:0] M_AXI_ARPROT,
    output wire [3:0] M_AXI_ARQOS,
    output wire M_AXI_ARVALID, input wire M_AXI_ARREADY,
    input wire [C_AXI_ID_WIDTH-1:0] M_AXI_RID,
    input wire [C_AXI_DATA_WIDTH-1:0] M_AXI_RDATA,
    input wire [1:0] M_AXI_RRESP, input wire M_AXI_RLAST,
    input wire M_AXI_RVALID, output wire M_AXI_RREADY
);
    localparam int AW_WIDTH = C_AXI_ID_WIDTH + C_AXI_ADDR_WIDTH + 25;
    localparam int W_WIDTH = C_AXI_DATA_WIDTH + (C_AXI_DATA_WIDTH/8) + 1;
    localparam int B_WIDTH = C_AXI_ID_WIDTH + 2;
    localparam int R_WIDTH = C_AXI_ID_WIDTH + C_AXI_DATA_WIDTH + 3;
    wire [AW_WIDTH-1:0] s_aw_payload = {S_AXI_AWID, S_AXI_AWADDR, S_AXI_AWLEN,
        S_AXI_AWSIZE, S_AXI_AWBURST, S_AXI_AWLOCK, S_AXI_AWCACHE, S_AXI_AWPROT, S_AXI_AWQOS};
    wire [AW_WIDTH-1:0] m_aw_payload;
    wire [W_WIDTH-1:0] s_w_payload = {S_AXI_WDATA, S_AXI_WSTRB, S_AXI_WLAST};
    wire [W_WIDTH-1:0] m_w_payload;
    wire [B_WIDTH-1:0] m_b_payload = {M_AXI_BID, M_AXI_BRESP};
    wire [B_WIDTH-1:0] s_b_payload;
    wire [AW_WIDTH-1:0] s_ar_payload = {S_AXI_ARID, S_AXI_ARADDR, S_AXI_ARLEN,
        S_AXI_ARSIZE, S_AXI_ARBURST, S_AXI_ARLOCK, S_AXI_ARCACHE, S_AXI_ARPROT, S_AXI_ARQOS};
    wire [AW_WIDTH-1:0] m_ar_payload;
    wire [R_WIDTH-1:0] m_r_payload = {M_AXI_RID, M_AXI_RDATA, M_AXI_RRESP, M_AXI_RLAST};
    wire [R_WIDTH-1:0] s_r_payload;
    axi_pingpong_pipeline #(.DATA_WIDTH(AW_WIDTH), .STAGES(STAGES)) u_aw (
        .clk(clk), .rst_n(rst_n), .in_valid(S_AXI_AWVALID), .in_ready(S_AXI_AWREADY),
        .in_data(s_aw_payload), .out_valid(M_AXI_AWVALID), .out_ready(M_AXI_AWREADY), .out_data(m_aw_payload));
    axi_pingpong_pipeline #(.DATA_WIDTH(W_WIDTH), .STAGES(STAGES)) u_w (
        .clk(clk), .rst_n(rst_n), .in_valid(S_AXI_WVALID), .in_ready(S_AXI_WREADY),
        .in_data(s_w_payload), .out_valid(M_AXI_WVALID), .out_ready(M_AXI_WREADY), .out_data(m_w_payload));
    axi_pingpong_pipeline #(.DATA_WIDTH(B_WIDTH), .STAGES(STAGES)) u_b (
        .clk(clk), .rst_n(rst_n), .in_valid(M_AXI_BVALID), .in_ready(M_AXI_BREADY),
        .in_data(m_b_payload), .out_valid(S_AXI_BVALID), .out_ready(S_AXI_BREADY), .out_data(s_b_payload));
    axi_pingpong_pipeline #(.DATA_WIDTH(AW_WIDTH), .STAGES(STAGES)) u_ar (
        .clk(clk), .rst_n(rst_n), .in_valid(S_AXI_ARVALID), .in_ready(S_AXI_ARREADY),
        .in_data(s_ar_payload), .out_valid(M_AXI_ARVALID), .out_ready(M_AXI_ARREADY), .out_data(m_ar_payload));
    axi_pingpong_pipeline #(.DATA_WIDTH(R_WIDTH), .STAGES(STAGES)) u_r (
        .clk(clk), .rst_n(rst_n), .in_valid(M_AXI_RVALID), .in_ready(M_AXI_RREADY),
        .in_data(m_r_payload), .out_valid(S_AXI_RVALID), .out_ready(S_AXI_RREADY), .out_data(s_r_payload));
    assign {M_AXI_AWID, M_AXI_AWADDR, M_AXI_AWLEN, M_AXI_AWSIZE, M_AXI_AWBURST,
        M_AXI_AWLOCK, M_AXI_AWCACHE, M_AXI_AWPROT, M_AXI_AWQOS} = m_aw_payload;
    assign {M_AXI_WDATA, M_AXI_WSTRB, M_AXI_WLAST} = m_w_payload;
    assign {S_AXI_BID, S_AXI_BRESP} = s_b_payload;
    assign {M_AXI_ARID, M_AXI_ARADDR, M_AXI_ARLEN, M_AXI_ARSIZE, M_AXI_ARBURST,
        M_AXI_ARLOCK, M_AXI_ARCACHE, M_AXI_ARPROT, M_AXI_ARQOS} = m_ar_payload;
    assign {S_AXI_RID, S_AXI_RDATA, S_AXI_RRESP, S_AXI_RLAST} = s_r_payload;
endmodule
