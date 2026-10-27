// L1BUF 与七类客户端之间的固定路由边界。
// 宽Matrix读采用共享请求/响应队列和固定bank通路，窄客户端保留普通地址仲裁。
module npu_l1_client_fabric #(
    parameter int unsigned L1_BYTES = 2 * 1024 * 1024,
    parameter int unsigned L1_BANKS = 16,
    parameter int unsigned MATRIX_READ_DATA_W = 256,
    parameter bit MATRIX_W4A8_ONLY = 1'b0,
    parameter bit MATRIX_PARALLEL_READ_ENABLE = 1'b0,
    parameter bit COMPLEX_PARALLEL_READ_ENABLE = 1'b0,
    parameter bit NATIVE_DMA_ENABLE = 1'b0,
    parameter int NATIVE_DATA_W = 64
) (
  input logic pv_read_valid_i,output logic pv_read_ready_o,
  input logic [20:0] pv_read_addr_i,
  output logic pv_read_rsp_valid_o,input logic pv_read_rsp_ready_i,
  output logic [127:0] pv_read_rsp_data_o,output logic [2:0] pv_read_rsp_status_o,
  input logic matrix_read_valid_i,output logic matrix_read_ready_o,
  input logic [20:0] matrix_read_addr_i,
  input logic [MATRIX_READ_DATA_W/64-1:0] matrix_read_mask_i,
  output logic matrix_read_rsp_valid_o,input logic matrix_read_rsp_ready_i,
  output logic [MATRIX_READ_DATA_W-1:0] matrix_read_rsp_data_o,output logic [2:0] matrix_read_rsp_status_o,
  input logic wide_read_valid_i,output logic wide_read_ready_o,
  input logic [20:0] wide_read_addr_i,
  output logic wide_read_rsp_valid_o,input logic wide_read_rsp_ready_i,
  output logic [NATIVE_DATA_W-1:0] wide_read_rsp_data_o,output logic [2:0] wide_read_rsp_status_o,
  input logic wide_write_valid_i,output logic wide_write_ready_o,
  input logic [20:0] wide_write_addr_i,input logic [NATIVE_DATA_W-1:0] wide_write_data_i,
  input logic [NATIVE_DATA_W/8-1:0] wide_write_strb_i,
  output logic wide_write_rsp_valid_o,input logic wide_write_rsp_ready_i,
  output logic [2:0] wide_write_rsp_status_o,
    output logic wide_write_pending_o,
    input logic clk_i,
    input logic reset_n,
    input logic fe_req_valid_i,
    output logic fe_req_ready_o,
    input logic fe_req_write_i,
    input logic [20:0] fe_req_addr_i,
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
    input logic [41:0] mv_req_addr_i,
    input logic [127:0] mv_req_wdata_i,
    input logic [15:0] mv_req_wstrb_i,
    output logic [1:0] mv_rsp_valid_o,
    input logic [1:0] mv_rsp_ready_i,
    output logic [127:0] mv_rsp_rdata_o,
    output logic [5:0] mv_rsp_status_o,
    input logic complex_req_valid_i,
    output logic complex_req_ready_o,
    input logic complex_req_write_i,
    input logic [20:0] complex_req_addr_i,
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
    input logic [20:0] complex_write_req_addr_i,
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
    input logic [20:0] panel_req_a_base_i,
    input logic [20:0] panel_req_b_base_i,
    input logic [20:0] panel_req_c_base_i,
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
    localparam int unsigned LANES = NATIVE_DATA_W/64;
    localparam int unsigned MATRIX_LANES=MATRIX_READ_DATA_W/64;
    localparam int unsigned MATRIX_BASE = 7 + (NATIVE_DMA_ENABLE ? 2*LANES : 0);
    localparam bit NATIVE_MATRIX_READ=MATRIX_PARALLEL_READ_ENABLE && MATRIX_LANES<=L1_BANKS;
    localparam int unsigned COMPLEX_BASE = MATRIX_BASE + (MATRIX_PARALLEL_READ_ENABLE && !NATIVE_MATRIX_READ ? MATRIX_LANES : 0);
    localparam int unsigned CLIENTS = COMPLEX_BASE + (COMPLEX_PARALLEL_READ_ENABLE ? 2 : 0);
    logic [CLIENTS-1:0] write_pending;
    logic memory_idle,matrix_read_idle,pv_read_idle;
    logic [1:0] wide_idle;
    logic [CLIENTS-1:0] req_valid, req_ready, req_write, rsp_valid, rsp_ready;
    logic [CLIENTS*21-1:0] req_addr;
    logic [CLIENTS*64-1:0] req_wdata, rsp_rdata;
    logic [CLIENTS*8-1:0] req_wstrb;
    logic [CLIENTS*3-1:0] rsp_status;

    // 客户端编号固定为 FE、DMA、矩阵/向量双端口、Complex、DMA copy、Complex 写回。
    assign req_valid[0+:7] = {complex_write_req_valid_i, dma_copy_req_valid_i,
        complex_req_valid_i, mv_req_valid_i, dma_req_valid_i, fe_req_valid_i};
    assign req_write[0+:7] = {1'b1, 1'b1, complex_req_write_i, mv_req_write_i,
        dma_req_write_i, fe_req_write_i};
    assign req_addr[0+:7*21] = {
        complex_write_req_addr_i,
        dma_copy_req_addr_i,
        complex_req_addr_i,
        mv_req_addr_i[41:21],
        mv_req_addr_i[20:0],
        dma_req_addr_i,
        fe_req_addr_i
    };
    assign req_wdata[0+:7*64] = {complex_write_req_wdata_i, dma_copy_req_wdata_i,
        complex_req_wdata_i, mv_req_wdata_i, dma_req_wdata_i, fe_req_wdata_i};
    assign req_wstrb[0+:7*8] = {complex_write_req_wstrb_i, dma_copy_req_wstrb_i,
        complex_req_wstrb_i, mv_req_wstrb_i, dma_req_wstrb_i, fe_req_wstrb_i};
    assign rsp_ready[0+:7] = {complex_write_rsp_ready_i, dma_copy_rsp_ready_i,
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

    assign write_pending_o=write_pending[6:0];
    assign l1_idle_o=memory_idle && (&wide_idle) && matrix_read_idle && pv_read_idle;
    if(NATIVE_DMA_ENABLE)begin:g_native_dma
      npu_l1_wide_port #(.DATA_W(NATIVE_DATA_W),.L1_BYTES(L1_BYTES)) u_read(
        .clk_i(clk_i),
        .reset_n(reset_n),
        .req_valid_i(wide_read_valid_i),
        .req_read_mask_i({LANES{1'b1}}),
        .req_ready_o(wide_read_ready_o),
        .req_write_i(1'b0),
        .req_addr_i(wide_read_addr_i),
        .req_wdata_i({NATIVE_DATA_W{1'b0}}),
        .req_wstrb_i({(NATIVE_DATA_W/8){1'b0}}),
        .rsp_valid_o(wide_read_rsp_valid_o),
        .rsp_ready_i(wide_read_rsp_ready_i),
        .rsp_rdata_o(wide_read_rsp_data_o),
        .rsp_status_o(wide_read_rsp_status_o),
        .idle_o(wide_idle[0]),
        .lane_req_valid_o(req_valid[(7+0*LANES)*1 +: LANES]),
        .lane_req_ready_i(req_ready[(7+0*LANES)*1 +: LANES]),
        .lane_req_write_o(req_write[(7+0*LANES)*1 +: LANES]),
        .lane_req_addr_o(req_addr[(7+0*LANES)*21 +: LANES*21]),
        .lane_req_wdata_o(req_wdata[(7+0*LANES)*64 +: LANES*64]),
        .lane_req_wstrb_o(req_wstrb[(7+0*LANES)*8 +: LANES*8]),
        .lane_rsp_valid_i(rsp_valid[(7+0*LANES)*1 +: LANES]),
        .lane_rsp_ready_o(rsp_ready[(7+0*LANES)*1 +: LANES]),
        .lane_rsp_rdata_i(rsp_rdata[(7+0*LANES)*64 +: LANES*64]),
        .lane_rsp_status_i(rsp_status[(7+0*LANES)*3 +: LANES*3])
      );
      npu_l1_wide_port #(.DATA_W(NATIVE_DATA_W),.L1_BYTES(L1_BYTES)) u_write(
        .clk_i(clk_i),
        .reset_n(reset_n),
        .req_valid_i(wide_write_valid_i),
        .req_read_mask_i({LANES{1'b1}}),
        .req_ready_o(wide_write_ready_o),
        .req_write_i(1'b1),
        .req_addr_i(wide_write_addr_i),
        .req_wdata_i(wide_write_data_i),
        .req_wstrb_i(wide_write_strb_i),
        .rsp_valid_o(wide_write_rsp_valid_o),
        .rsp_ready_i(wide_write_rsp_ready_i),
        .rsp_rdata_o(),
        .rsp_status_o(wide_write_rsp_status_o),
        .idle_o(wide_idle[1]),
        .lane_req_valid_o(req_valid[(7+1*LANES)*1 +: LANES]),
        .lane_req_ready_i(req_ready[(7+1*LANES)*1 +: LANES]),
        .lane_req_write_o(req_write[(7+1*LANES)*1 +: LANES]),
        .lane_req_addr_o(req_addr[(7+1*LANES)*21 +: LANES*21]),
        .lane_req_wdata_o(req_wdata[(7+1*LANES)*64 +: LANES*64]),
        .lane_req_wstrb_o(req_wstrb[(7+1*LANES)*8 +: LANES*8]),
        .lane_rsp_valid_i(rsp_valid[(7+1*LANES)*1 +: LANES]),
        .lane_rsp_ready_o(rsp_ready[(7+1*LANES)*1 +: LANES]),
        .lane_rsp_rdata_i(rsp_rdata[(7+1*LANES)*64 +: LANES*64]),
        .lane_rsp_status_i(rsp_status[(7+1*LANES)*3 +: LANES*3])
      );
      assign wide_write_pending_o=wide_write_valid_i || !wide_idle[1] ||
        (|write_pending[7+LANES+:LANES]);
    end else begin:g_no_native_dma
      assign wide_idle=2'b11;
      assign wide_write_pending_o=1'b0;
      assign wide_read_ready_o=1'b0;assign wide_write_ready_o=1'b0;
      assign wide_read_rsp_valid_o=1'b0;assign wide_write_rsp_valid_o=1'b0;
      assign wide_read_rsp_data_o='0;
      assign wide_read_rsp_status_o='0;assign wide_write_rsp_status_o='0;
    end

    logic native_read_ready,native_rsp_valid;
    logic [MATRIX_READ_DATA_W-1:0] native_rsp_data;
    logic [2:0] native_rsp_status;
    if(NATIVE_MATRIX_READ)begin:g_native_matrix_read
      assign matrix_read_ready_o=native_read_ready;
      assign matrix_read_rsp_valid_o=native_rsp_valid;
      assign matrix_read_rsp_data_o=native_rsp_data;
      assign matrix_read_rsp_status_o=native_rsp_status;
      // 原生宽口的占用已由memory_idle包含。
      assign matrix_read_idle=1;
    end else if(MATRIX_PARALLEL_READ_ENABLE)begin:g_matrix_read
      npu_l1_wide_port #(.DATA_W(MATRIX_READ_DATA_W),.READ_MASK_ENABLE(1),.L1_BYTES(L1_BYTES)) u_read(
        .clk_i,.reset_n,.req_valid_i(matrix_read_valid_i),.req_ready_o(matrix_read_ready_o),
        .req_write_i(1'b0),.req_read_mask_i(matrix_read_mask_i),.req_addr_i(matrix_read_addr_i),
        .req_wdata_i({MATRIX_READ_DATA_W{1'b0}}),.req_wstrb_i({(MATRIX_READ_DATA_W/8){1'b0}}),
        .rsp_valid_o(matrix_read_rsp_valid_o),.rsp_ready_i(matrix_read_rsp_ready_i),
        .rsp_rdata_o(matrix_read_rsp_data_o),.rsp_status_o(matrix_read_rsp_status_o),.idle_o(matrix_read_idle),
        .lane_req_valid_o(req_valid[MATRIX_BASE+:MATRIX_LANES]),.lane_req_ready_i(req_ready[MATRIX_BASE+:MATRIX_LANES]),
        .lane_req_write_o(req_write[MATRIX_BASE+:MATRIX_LANES]),.lane_req_addr_o(req_addr[MATRIX_BASE*21+:MATRIX_LANES*21]),
        .lane_req_wdata_o(req_wdata[MATRIX_BASE*64+:MATRIX_READ_DATA_W]),.lane_req_wstrb_o(req_wstrb[MATRIX_BASE*8+:MATRIX_READ_DATA_W/8]),
        .lane_rsp_valid_i(rsp_valid[MATRIX_BASE+:MATRIX_LANES]),.lane_rsp_ready_o(rsp_ready[MATRIX_BASE+:MATRIX_LANES]),
        .lane_rsp_rdata_i(rsp_rdata[MATRIX_BASE*64+:MATRIX_READ_DATA_W]),.lane_rsp_status_i(rsp_status[MATRIX_BASE*3+:MATRIX_LANES*3]));
    end else begin:g_no_matrix_read
      assign matrix_read_ready_o=0;assign matrix_read_rsp_valid_o=0;assign matrix_read_rsp_data_o=0;
      assign matrix_read_rsp_status_o=0;assign matrix_read_idle=1;
    end

    // 两个普通64-bit bank客户端组成128-bit PV读口；RAM本身不增加物理读端口。
    if(COMPLEX_PARALLEL_READ_ENABLE)begin:g_complex_read
      npu_l1_wide_port #(.DATA_W(128),.L1_BYTES(L1_BYTES)) u_read(
        .clk_i,.reset_n,.req_valid_i(pv_read_valid_i),.req_ready_o(pv_read_ready_o),
        .req_write_i(1'b0),.req_read_mask_i(2'b11),.req_addr_i(pv_read_addr_i),.req_wdata_i(128'd0),.req_wstrb_i(16'd0),
        .rsp_valid_o(pv_read_rsp_valid_o),.rsp_ready_i(pv_read_rsp_ready_i),
        .rsp_rdata_o(pv_read_rsp_data_o),.rsp_status_o(pv_read_rsp_status_o),.idle_o(pv_read_idle),
        .lane_req_valid_o(req_valid[COMPLEX_BASE+:2]),.lane_req_ready_i(req_ready[COMPLEX_BASE+:2]),
        .lane_req_write_o(req_write[COMPLEX_BASE+:2]),.lane_req_addr_o(req_addr[COMPLEX_BASE*21+:42]),
        .lane_req_wdata_o(req_wdata[COMPLEX_BASE*64+:128]),.lane_req_wstrb_o(req_wstrb[COMPLEX_BASE*8+:16]),
        .lane_rsp_valid_i(rsp_valid[COMPLEX_BASE+:2]),.lane_rsp_ready_o(rsp_ready[COMPLEX_BASE+:2]),
        .lane_rsp_rdata_i(rsp_rdata[COMPLEX_BASE*64+:128]),.lane_rsp_status_i(rsp_status[COMPLEX_BASE*3+:6]));
    end else begin:g_no_complex_read
      assign pv_read_ready_o=0;assign pv_read_rsp_valid_o=0;assign pv_read_rsp_data_o=0;
      assign pv_read_rsp_status_o=0;assign pv_read_idle=1;
    end

    npu_l1buf #(
        .CLIENTS(CLIENTS), .L1_BYTES(L1_BYTES), .BANKS(L1_BANKS),
        .NATIVE_READ_ENABLE(NATIVE_MATRIX_READ),.NATIVE_READ_DATA_W(MATRIX_READ_DATA_W),
        .PANEL_BC_64B_ALIGNED(MATRIX_W4A8_ONLY)
    ) u_l1buf (
        .clk_i, .reset_n,
        .native_req_valid_i(NATIVE_MATRIX_READ && matrix_read_valid_i),.native_req_ready_o(native_read_ready),
        .native_req_addr_i(matrix_read_addr_i),.native_req_mask_i(matrix_read_mask_i),
        .native_rsp_valid_o(native_rsp_valid),.native_rsp_ready_i(matrix_read_rsp_ready_i),
        .native_rsp_data_o(native_rsp_data),.native_rsp_status_o(native_rsp_status),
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
        .panel_rsp_status_o, .write_pending_o(write_pending), .panel_write_pending_o,
        .l1_idle_o(memory_idle)
    );
endmodule
