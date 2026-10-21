// DMA、程序流和 descriptor 共用的外存路径。
// 本模块集中处理请求公平仲裁、ready 隔离 FIFO、AXI MIF 转换及错误状态。
module npu_mif_system_path #(
  parameter int unsigned AXI_ADDR_W = 40,
  parameter int unsigned AXI_ID_W = 8,
  parameter int unsigned READ_OUTSTANDING = 8,
  parameter int unsigned DATA_W = 64,
  parameter int unsigned DMA_WINDOW_WHILE_PROGRAM_WAITS = 4
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          error_clear_i,

  input  logic [2:0]    req_valid_i,
  output logic [2:0]    req_ready_o,
  input  logic [2:0]    req_write_i,
  input  logic [3*48-1:0] req_addr_i,
  input  logic [3*DATA_W-1:0] req_wdata_i,
  input  logic [3*(DATA_W/8)-1:0]  req_wstrb_i,
  input  logic [3*8-1:0]  req_burst_len_i,

  output logic [2:0]    rsp_valid_o,
  input  logic [2:0]    rsp_ready_i,
  output logic [3*DATA_W-1:0] rsp_rdata_o,
  output logic [3*3-1:0]  rsp_status_o,

  input  logic [47:0]   addr_base_i,
  input  logic [47:0]   addr_limit_i,
  output logic          activity_o,
  output logic          idle_o,
  output logic          error_valid_o,
  output logic [47:0]   error_addr_o,
  output logic [2:0]    error_status_o,

  output logic [AXI_ID_W-1:0] m_axi_awid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_awaddr_o,
  output logic [7:0]    m_axi_awlen_o,
  output logic [2:0]    m_axi_awsize_o,
  output logic [1:0]    m_axi_awburst_o,
  output logic          m_axi_awlock_o,
  output logic [3:0]    m_axi_awcache_o,
  output logic [2:0]    m_axi_awprot_o,
  output logic [3:0]    m_axi_awqos_o,
  output logic          m_axi_awvalid_o,
  input  logic          m_axi_awready_i,
  output logic [DATA_W-1:0]   m_axi_wdata_o,
  output logic [DATA_W/8-1:0]    m_axi_wstrb_o,
  output logic          m_axi_wlast_o,
  output logic          m_axi_wvalid_o,
  input  logic          m_axi_wready_i,
  input  logic [AXI_ID_W-1:0] m_axi_bid_i,
  input  logic [1:0]    m_axi_bresp_i,
  input  logic          m_axi_bvalid_i,
  output logic          m_axi_bready_o,

  output logic [AXI_ID_W-1:0] m_axi_arid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_araddr_o,
  output logic [7:0]    m_axi_arlen_o,
  output logic [2:0]    m_axi_arsize_o,
  output logic [1:0]    m_axi_arburst_o,
  output logic          m_axi_arlock_o,
  output logic [3:0]    m_axi_arcache_o,
  output logic [2:0]    m_axi_arprot_o,
  output logic [3:0]    m_axi_arqos_o,
  output logic          m_axi_arvalid_o,
  input  logic          m_axi_arready_i,
  input  logic [AXI_ID_W-1:0] m_axi_rid_i,
  input  logic [DATA_W-1:0]   m_axi_rdata_i,
  input  logic [1:0]    m_axi_rresp_i,
  input  logic          m_axi_rlast_i,
  input  logic          m_axi_rvalid_i,
  output logic          m_axi_rready_o
);
  logic mif_req_valid, mif_req_ready, mif_req_write;
  logic [47:0] mif_req_addr;
  logic [DATA_W-1:0] mif_req_wdata;
  logic [DATA_W/8-1:0] mif_req_wstrb;
  logic [7:0] mif_req_burst_len;
  logic mif_rsp_valid, mif_rsp_ready;
  logic [DATA_W-1:0] mif_rsp_rdata;
  logic [2:0] mif_rsp_status;
  logic master_req_valid, master_req_ready, master_req_write;
  logic [47:0] master_req_addr;
  logic [DATA_W-1:0] master_req_wdata;
  logic [DATA_W/8-1:0] master_req_wstrb;
  logic [7:0] master_req_burst_len;
  localparam int REQ_W=57+DATA_W+DATA_W/8;
  logic [REQ_W-1:0] req_payload, master_req_payload;
  logic unused_req_empty;
  typedef struct packed {
    logic write;
    logic [47:0] addr;
    logic [DATA_W-1:0] data;
    logic [DATA_W/8-1:0] strobe;
    logic [7:0] burst_len;
  } request_t;
  logic [2:0] ingress_valid, ingress_ready;
  request_t ingress_head [3];
  logic arbiter_activity, master_idle;
  logic [2:0] return_valid, return_ready;
  logic [3*DATA_W-1:0] return_data;
  logic [3*3-1:0] return_status;

  // 响应在仲裁器确认归属后独立排队，客户端反压不再直通两级仲裁及 master。
  // ready 只由本地占用产生，输出停顿期间数据和状态保持不变。
  for (genvar client=0; client<3; client++) begin : g_return_cut
    npu_sync_fifo #(.WIDTH(DATA_W+3), .DEPTH(2), .CUT_READY(1'b1),
                    .REGISTER_STORAGE(1'b1)) u_fifo (
      .clk_i, .reset_n, .clear_i(1'b0),
      .s_valid_i(return_valid[client]), .s_ready_o(return_ready[client]),
      .s_data_i({return_status[client*3+:3],return_data[client*DATA_W +: DATA_W]}),
      .m_valid_o(rsp_valid_o[client]), .m_ready_i(rsp_ready_i[client]),
      .m_data_o({rsp_status_o[client*3+:3],rsp_rdata_o[client*DATA_W +: DATA_W]}),
      .empty_after_o()
    );
  end

  // 每个请求源先进入独立的寄存 FIFO。上游 ready 仅由本队列占用决定，
  // 不再穿过两级仲裁与 DMA 的地址/长度选择逻辑；正常流量仍支持每拍一项。
  // FIFO 按拍保序，突发长度与数据一同保存，不改变后续响应的归属。
  for (genvar client=0; client<3; client++) begin : g_ingress_cut
    npu_sync_fifo #(.WIDTH($bits(request_t)), .DEPTH(2), .CUT_READY(1'b1)) u_fifo (
      .clk_i, .reset_n, .clear_i(1'b0),
      .s_valid_i(req_valid_i[client]), .s_ready_o(req_ready_o[client]),
      .s_data_i({req_write_i[client],req_addr_i[client*48+:48],
                 req_wdata_i[client*DATA_W +: DATA_W],req_wstrb_i[client*(DATA_W/8)+:DATA_W/8],
                 req_burst_len_i[client*8+:8]}),
      .m_valid_o(ingress_valid[client]), .m_ready_i(ingress_ready[client]),
      .m_data_o(ingress_head[client]), .empty_after_o()
    );
  end
  // activity 是有进展的握手脉冲；不能把阻塞中的非空队列误报为持续进展。
  assign activity_o = arbiter_activity || (|(req_valid_i & req_ready_o)) ||
                      (|(rsp_valid_o & rsp_ready_i));
  // 入口和出口队列未排空时，不得向软复位/排空控制报告空闲。
  assign idle_o = master_idle && !(|ingress_valid) && !master_req_valid && !(|rsp_valid_o);

  // 索引 0/1/2 分别表示 DMA、程序流和 descriptor 请求源。
  npu_mif_request_arbiter #(
    .READ_OUTSTANDING(READ_OUTSTANDING), .DATA_W(DATA_W),
    .DMA_WINDOW_WHILE_PROGRAM_WAITS(DMA_WINDOW_WHILE_PROGRAM_WAITS)
  ) u_request_arbiter (
    .clk_i(clk_i), .reset_n(reset_n),
    .dma_req_valid_i(ingress_valid[0]), .dma_req_ready_o(ingress_ready[0]),
    .dma_req_write_i(ingress_head[0].write), .dma_req_addr_i(ingress_head[0].addr),
    .dma_req_wdata_i(ingress_head[0].data), .dma_req_wstrb_i(ingress_head[0].strobe),
    .dma_req_burst_len_i(ingress_head[0].burst_len),
    .dma_rsp_valid_o(return_valid[0]), .dma_rsp_ready_i(return_ready[0]),
    .dma_rsp_rdata_o(return_data[0*DATA_W +: DATA_W]), .dma_rsp_status_o(return_status[0*3 +: 3]),
    .program_req_valid_i(ingress_valid[1]), .program_req_ready_o(ingress_ready[1]),
    .program_req_write_i(ingress_head[1].write), .program_req_addr_i(ingress_head[1].addr),
    .program_req_wdata_i(ingress_head[1].data), .program_req_wstrb_i(ingress_head[1].strobe),
    .program_req_burst_len_i(ingress_head[1].burst_len),
    .program_rsp_valid_o(return_valid[1]), .program_rsp_ready_i(return_ready[1]),
    .program_rsp_rdata_o(return_data[1*DATA_W +: DATA_W]), .program_rsp_status_o(return_status[1*3 +: 3]),
    .descriptor_req_valid_i(ingress_valid[2]), .descriptor_req_ready_o(ingress_ready[2]),
    .descriptor_req_write_i(ingress_head[2].write), .descriptor_req_addr_i(ingress_head[2].addr),
    .descriptor_req_wdata_i(ingress_head[2].data), .descriptor_req_wstrb_i(ingress_head[2].strobe),
    .descriptor_req_burst_len_i(ingress_head[2].burst_len),
    .descriptor_rsp_valid_o(return_valid[2]), .descriptor_rsp_ready_i(return_ready[2]),
    .descriptor_rsp_rdata_o(return_data[2*DATA_W +: DATA_W]), .descriptor_rsp_status_o(return_status[2*3 +: 3]),
    .mif_req_valid_o(mif_req_valid), .mif_req_ready_i(mif_req_ready),
    .mif_req_write_o(mif_req_write), .mif_req_addr_o(mif_req_addr),
    .mif_req_wdata_o(mif_req_wdata), .mif_req_wstrb_o(mif_req_wstrb),
    .mif_req_burst_len_o(mif_req_burst_len),
    .mif_rsp_valid_i(mif_rsp_valid), .mif_rsp_ready_o(mif_rsp_ready),
    .mif_rsp_rdata_i(mif_rsp_rdata), .mif_rsp_status_i(mif_rsp_status),
    .activity_o(arbiter_activity)
  );

  // 两项 FIFO 在仲裁器与 AXI master 之间隔离 ready 组合路径。
  assign req_payload = {mif_req_write, mif_req_addr, mif_req_wdata,
                        mif_req_wstrb, mif_req_burst_len};
  npu_sync_fifo #(.WIDTH(REQ_W), .DEPTH(2), .CUT_READY(1'b1)) u_req_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(mif_req_valid), .s_ready_o(mif_req_ready), .s_data_i(req_payload),
    .m_valid_o(master_req_valid), .m_ready_i(master_req_ready),
    .m_data_o(master_req_payload), .empty_after_o(unused_req_empty)
  );
  assign {master_req_write, master_req_addr, master_req_wdata,
          master_req_wstrb, master_req_burst_len} = master_req_payload;

  npu_axi_mif_master #(
    .AXI_ADDR_W(AXI_ADDR_W), .AXI_ID_W(AXI_ID_W),
    .READ_OUTSTANDING(READ_OUTSTANDING), .DATA_W(DATA_W)
  ) u_axi_mif_master (
    .clk_i(clk_i), .reset_n(reset_n),
    .req_valid_i(master_req_valid), .req_ready_o(master_req_ready),
    .req_write_i(master_req_write), .req_addr_i(master_req_addr),
    .req_wdata_i(master_req_wdata), .req_wstrb_i(master_req_wstrb),
    .req_burst_len_i(master_req_burst_len),
    .rsp_valid_o(mif_rsp_valid), .rsp_ready_i(mif_rsp_ready),
    .rsp_rdata_o(mif_rsp_rdata), .rsp_status_o(mif_rsp_status),
    .addr_base_i(addr_base_i), .addr_limit_i(addr_limit_i),
    .m_axi_awid_o(m_axi_awid_o), .m_axi_awaddr_o(m_axi_awaddr_o),
    .m_axi_awlen_o(m_axi_awlen_o), .m_axi_awsize_o(m_axi_awsize_o),
    .m_axi_awburst_o(m_axi_awburst_o), .m_axi_awlock_o(m_axi_awlock_o),
    .m_axi_awcache_o(m_axi_awcache_o), .m_axi_awprot_o(m_axi_awprot_o),
    .m_axi_awqos_o(m_axi_awqos_o), .m_axi_awvalid_o(m_axi_awvalid_o),
    .m_axi_awready_i(m_axi_awready_i), .m_axi_wdata_o(m_axi_wdata_o),
    .m_axi_wstrb_o(m_axi_wstrb_o), .m_axi_wlast_o(m_axi_wlast_o),
    .m_axi_wvalid_o(m_axi_wvalid_o), .m_axi_wready_i(m_axi_wready_i),
    .m_axi_bid_i(m_axi_bid_i), .m_axi_bresp_i(m_axi_bresp_i),
    .m_axi_bvalid_i(m_axi_bvalid_i), .m_axi_bready_o(m_axi_bready_o),
    .m_axi_arid_o(m_axi_arid_o), .m_axi_araddr_o(m_axi_araddr_o),
    .m_axi_arlen_o(m_axi_arlen_o), .m_axi_arsize_o(m_axi_arsize_o),
    .m_axi_arburst_o(m_axi_arburst_o), .m_axi_arlock_o(m_axi_arlock_o),
    .m_axi_arcache_o(m_axi_arcache_o), .m_axi_arprot_o(m_axi_arprot_o),
    .m_axi_arqos_o(m_axi_arqos_o), .m_axi_arvalid_o(m_axi_arvalid_o),
    .m_axi_arready_i(m_axi_arready_i), .m_axi_rid_i(m_axi_rid_i),
    .m_axi_rdata_i(m_axi_rdata_i), .m_axi_rresp_i(m_axi_rresp_i),
    .m_axi_rlast_i(m_axi_rlast_i), .m_axi_rvalid_i(m_axi_rvalid_i),
    .m_axi_rready_o(m_axi_rready_o), .error_clear_i(error_clear_i),
    .error_valid_o(error_valid_o), .error_addr_o(error_addr_o),
    .error_status_o(error_status_o), .mif_idle_o(master_idle)
  );
endmodule
