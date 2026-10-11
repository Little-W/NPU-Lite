// L1BUF 与七类客户端之间的固定路由边界。
// 本模块只拼接/拆分请求总线并实例化存储器，不增加队列或改变握手时序。
module npu_l1_client_fabric #(
    parameter int unsigned L1_BYTES = 1024 * 1024,
    parameter int unsigned L1_BANKS = 4,
    parameter bit MATRIX_W4A8_ONLY = 1'b0
) (
    input logic clk_i,
    input logic reset_n,
    input logic fe_req_valid_i,
    output logic fe_req_ready_o,
    input logic fe_req_write_i,
    input logic [19:0] fe_req_addr_i,
    input logic [63:0] fe_req_wdata_i,
    input logic [7:0] fe_req_wstrb_i,
    output logic fe_rsp_valid_o,
    input logic fe_rsp_ready_i,
    output logic [63:0] fe_rsp_rdata_o,
    output logic [2:0] fe_rsp_status_o,
    input logic dma_req_valid_i,
    output logic dma_req_ready_o,
    input logic dma_req_write_i,
    input logic [20:0] dma_req_addr_i,
    input logic [63:0] dma_req_wdata_i,
    input logic [7:0] dma_req_wstrb_i,
    output logic dma_rsp_valid_o,
    input logic dma_rsp_ready_i,
    output logic [63:0] dma_rsp_rdata_o,
    output logic [2:0] dma_rsp_status_o,
    input logic [1:0] mv_req_valid_i,
    output logic [1:0] mv_req_ready_o,
    input logic [1:0] mv_req_write_i,
    input logic [39:0] mv_req_addr_i,
    input logic [127:0] mv_req_wdata_i,
    input logic [15:0] mv_req_wstrb_i,
    output logic [1:0] mv_rsp_valid_o,
    input logic [1:0] mv_rsp_ready_i,
    output logic [127:0] mv_rsp_rdata_o,
    output logic [5:0] mv_rsp_status_o,
    input logic complex_req_valid_i,
    output logic complex_req_ready_o,
    input logic complex_req_write_i,
    input logic [19:0] complex_req_addr_i,
    input logic [63:0] complex_req_wdata_i,
    input logic [7:0] complex_req_wstrb_i,
    output logic complex_rsp_valid_o,
    input logic complex_rsp_ready_i,
    output logic [63:0] complex_rsp_rdata_o,
    output logic [2:0] complex_rsp_status_o,
    input logic dma_copy_req_valid_i,
    output logic dma_copy_req_ready_o,
    input logic [20:0] dma_copy_req_addr_i,
    input logic [63:0] dma_copy_req_wdata_i,
    input logic [7:0] dma_copy_req_wstrb_i,
    output logic dma_copy_rsp_valid_o,
    input logic dma_copy_rsp_ready_i,
    output logic [2:0] dma_copy_rsp_status_o,
    input logic complex_write_req_valid_i,
    output logic complex_write_req_ready_o,
    input logic [19:0] complex_write_req_addr_i,
    input logic [63:0] complex_write_req_wdata_i,
    input logic [7:0] complex_write_req_wstrb_i,
    output logic complex_write_rsp_valid_o,
    input logic complex_write_rsp_ready_i,
    output logic [2:0] complex_write_rsp_status_o,
    input logic panel_req_valid_i,
    output logic panel_req_ready_o,
    input logic panel_req_write_i,
    input logic panel_req_b_only_i,
    input logic panel_req_compact_a_i,
    input logic [1:0] panel_req_dtype_i,
    input logic [19:0] panel_req_a_base_i,
    input logic [19:0] panel_req_b_base_i,
    input logic [19:0] panel_req_c_base_i,
    input logic [14:0] panel_req_group_i,
    input logic [2:0] panel_req_pair_i,
    input logic [16*64-1:0] panel_req_wdata_i,
    output logic panel_rsp_valid_o,
    input logic panel_rsp_ready_i,
    output logic [32*64-1:0] panel_rsp_rdata_o,
    output logic [2:0] panel_rsp_status_o,
    output logic [6:0] write_pending_o,
    output logic panel_write_pending_o,
    output logic l1_idle_o,
    output logic any_req_fire_o
);
    localparam int unsigned CLIENTS = 7;
    logic [CLIENTS-1:0] req_valid, req_ready, req_write, rsp_valid, rsp_ready;
    logic [CLIENTS*21-1:0] req_addr;
    logic [CLIENTS*64-1:0] req_wdata, rsp_rdata;
    logic [CLIENTS*8-1:0] req_wstrb;
    logic [CLIENTS*3-1:0] rsp_status;

    // 客户端编号固定为 FE、DMA、矩阵/向量双端口、Complex、DMA copy、Complex 写回。
    assign req_valid = {complex_write_req_valid_i, dma_copy_req_valid_i,
        complex_req_valid_i, mv_req_valid_i, dma_req_valid_i, fe_req_valid_i};
    assign req_write = {1'b1, 1'b1, complex_req_write_i, mv_req_write_i,
        dma_req_write_i, fe_req_write_i};
    assign req_addr = {
        1'b0, complex_write_req_addr_i,
        dma_copy_req_addr_i,
        1'b0, complex_req_addr_i,
        1'b0, mv_req_addr_i[39:20],
        1'b0, mv_req_addr_i[19:0],
        dma_req_addr_i,
        1'b0, fe_req_addr_i
    };
    assign req_wdata = {complex_write_req_wdata_i, dma_copy_req_wdata_i,
        complex_req_wdata_i, mv_req_wdata_i, dma_req_wdata_i, fe_req_wdata_i};
    assign req_wstrb = {complex_write_req_wstrb_i, dma_copy_req_wstrb_i,
        complex_req_wstrb_i, mv_req_wstrb_i, dma_req_wstrb_i, fe_req_wstrb_i};
    assign rsp_ready = {complex_write_rsp_ready_i, dma_copy_rsp_ready_i,
        complex_rsp_ready_i, mv_rsp_ready_i, dma_rsp_ready_i, fe_rsp_ready_i};

    assign fe_req_ready_o = req_ready[0];
    assign dma_req_ready_o = req_ready[1];
    assign mv_req_ready_o = req_ready[2 +: 2];
    assign complex_req_ready_o = req_ready[4];
    assign dma_copy_req_ready_o = req_ready[5];
    assign complex_write_req_ready_o = req_ready[6];
    assign fe_rsp_valid_o = rsp_valid[0];
    assign dma_rsp_valid_o = rsp_valid[1];
    assign mv_rsp_valid_o = rsp_valid[2 +: 2];
    assign complex_rsp_valid_o = rsp_valid[4];
    assign dma_copy_rsp_valid_o = rsp_valid[5];
    assign complex_write_rsp_valid_o = rsp_valid[6];
    assign fe_rsp_rdata_o = rsp_rdata[0*64 +: 64];
    assign dma_rsp_rdata_o = rsp_rdata[1*64 +: 64];
    assign mv_rsp_rdata_o = rsp_rdata[2*64 +: 128];
    assign complex_rsp_rdata_o = rsp_rdata[4*64 +: 64];
    assign fe_rsp_status_o = rsp_status[0*3 +: 3];
    assign dma_rsp_status_o = rsp_status[1*3 +: 3];
    assign mv_rsp_status_o = rsp_status[2*3 +: 6];
    assign complex_rsp_status_o = rsp_status[4*3 +: 3];
    assign dma_copy_rsp_status_o = rsp_status[5*3 +: 3];
    assign complex_write_rsp_status_o = rsp_status[6*3 +: 3];
    assign any_req_fire_o = |(req_valid & req_ready);

    npu_l1buf #(
        .CLIENTS(CLIENTS), .L1_BYTES(L1_BYTES), .BANKS(L1_BANKS),
        .PANEL_BC_64B_ALIGNED(MATRIX_W4A8_ONLY)
    ) u_l1buf (
        .clk_i, .reset_n,
        .req_valid_i(req_valid), .req_ready_o(req_ready),
        .req_write_i(req_write), .req_addr_i(req_addr),
        .req_wdata_i(req_wdata), .req_wstrb_i(req_wstrb),
        .rsp_valid_o(rsp_valid), .rsp_ready_i(rsp_ready),
        .rsp_rdata_o(rsp_rdata), .rsp_status_o(rsp_status),
        .panel_req_valid_i, .panel_req_ready_o, .panel_req_write_i,
        .panel_req_b_only_i, .panel_req_compact_a_i, .panel_req_dtype_i,
        .panel_req_a_base_i, .panel_req_b_base_i, .panel_req_c_base_i,
        .panel_req_group_i, .panel_req_pair_i, .panel_req_wdata_i,
        .panel_rsp_valid_o, .panel_rsp_ready_i, .panel_rsp_rdata_o,
        .panel_rsp_status_o, .write_pending_o, .panel_write_pending_o,
        .l1_idle_o
    );
endmodule
