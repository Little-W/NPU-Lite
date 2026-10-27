// SoC 计算集群：封装 DMA、矩阵/向量、Complex 与共享 L1 客户端互连。
// 任务请求/完成使用 package 载荷，避免顶层在各计算引擎间展开重复宽信号。
module npu_single_core_engines #(
  parameter int unsigned MATRIX_PHYSICAL_PE_COUNT = 16,
  // 普通 L1 流水包含仲裁、RAM 与返回寄存；保留足够的在途项覆盖往返延迟。
  parameter int unsigned MV_RESPONSE_TAG_DEPTH = 8,
  parameter int DATA_W=64,AXI_ADDR_W=40,AXI_ID_W=7,
  parameter int unsigned L1_BYTES = 2 * 1024 * 1024,
  parameter int unsigned L1_BANKS = 16,
  parameter int unsigned MATRIX_L1_DATA_W = 256,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  parameter bit MATRIX_SCALAR_ENABLE = 1'b1,
  parameter bit MATRIX_W4A8_ONLY = 1'b0,
  parameter bit MATRIX_MQR1_REQUANT_ENABLE = 1'b1,
  parameter bit VECTOR_ENABLE = 1'b1,
  parameter int COMPLEX_ONLINE_LANES=4,
  parameter bit COMPLEX_GENERIC_SUM_STREAMS = 1'b1,
  parameter bit COMPLEX_GENERIC_SOFTMAX_STAT = 1'b1,
  parameter bit COMPLEX_FP16_MIXED_PIPELINE = 1'b1,
  parameter bit COMPLEX_MIXED_FMA_STREAM = 1'b1,
  parameter bit COMPLEX_LEGACY_SLOW_CONTROLLER = 1'b1,
  parameter bit COMPLEX_QWEN_NORM_ONLY_CONTROLLER = 1'b0,
  parameter int unsigned COMPLEX_RMS_A8_CACHE_DEPTH = 2048
) (
  output logic [AXI_ID_W-1:0] m_axi_awid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_awaddr_o,
  output logic [7:0] m_axi_awlen_o,
  output logic [2:0] m_axi_awsize_o,
  output logic [1:0] m_axi_awburst_o,
  output logic  m_axi_awlock_o,
  output logic [3:0] m_axi_awcache_o,
  output logic [2:0] m_axi_awprot_o,
  output logic [3:0] m_axi_awqos_o,
  output logic  m_axi_awvalid_o,
  input logic  m_axi_awready_i,
  output logic [DATA_W-1:0] m_axi_wdata_o,
  output logic [DATA_W/8-1:0] m_axi_wstrb_o,
  output logic  m_axi_wlast_o,
  output logic  m_axi_wvalid_o,
  input logic  m_axi_wready_i,
  input logic [AXI_ID_W-1:0] m_axi_bid_i,
  input logic [1:0] m_axi_bresp_i,
  input logic  m_axi_bvalid_i,
  output logic  m_axi_bready_o,
  output logic [AXI_ID_W-1:0] m_axi_arid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_araddr_o,
  output logic [7:0] m_axi_arlen_o,
  output logic [2:0] m_axi_arsize_o,
  output logic [1:0] m_axi_arburst_o,
  output logic  m_axi_arlock_o,
  output logic [3:0] m_axi_arcache_o,
  output logic [2:0] m_axi_arprot_o,
  output logic [3:0] m_axi_arqos_o,
  output logic  m_axi_arvalid_o,
  input logic  m_axi_arready_i,
  input logic [AXI_ID_W-1:0] m_axi_rid_i,
  input logic [DATA_W-1:0] m_axi_rdata_i,
  input logic [1:0] m_axi_rresp_i,
  input logic  m_axi_rlast_i,
  input logic  m_axi_rvalid_i,
  output logic  m_axi_rready_o,
  input logic [47:0] addr_base_i,addr_limit_i,
  input logic clk_i,
  input logic reset_n,
  input logic hazard_reset_n_i,
  input logic interface_error_clear_i,

  // engine_task_i[0:3] 对应 DMA、Matrix、Vector、Complex。
  input  npu_engine_pkg::npu_engine_task_req_t [3:0] engine_task_i,
  output logic [3:0] engine_task_ready_o,
  output npu_engine_pkg::npu_engine_task_done_t [3:0] engine_done_o,
  input  logic [3:0] engine_done_ready_i,

  // CPU 命令前端是共享 L1 的一个客户端。
  input  logic        fe_req_valid_i,
  output logic        fe_req_ready_o,
  input  logic        fe_req_write_i,
  input  logic [20:0] fe_req_addr_i,
  input  logic [63:0] fe_req_wdata_i,
  input  logic [7:0]  fe_req_wstrb_i,
  output logic        fe_rsp_valid_o,
  input  logic        fe_rsp_ready_i,
  output logic [63:0] fe_rsp_rdata_o,
  output logic [2:0]  fe_rsp_status_o,

  // 系统内存 MIF 通道只承载 DMA 的 DDR 请求。
  output logic        dma_mem_req_valid_o,
  input  logic        dma_mem_req_ready_i,
  output logic        dma_mem_req_write_o,
  output logic [47:0] dma_mem_req_addr_o,
  output logic [63:0] dma_mem_req_wdata_o,
  output logic [7:0]  dma_mem_req_wstrb_o,
  output logic [7:0]  dma_mem_req_burst_len_o,
  input  logic        dma_mem_rsp_valid_i,
  output logic        dma_mem_rsp_ready_o,
  input  logic [63:0] dma_mem_rsp_rdata_i,
  input  logic [2:0]  dma_mem_rsp_status_i,

  // 矩阵/向量与 L1 panel 通路的活动及共享存储器状态。
  output logic l1_idle_o,
  output logic l1_request_fire_o,
  output logic panel_request_fire_o,
  output logic matrix_vector_protocol_error_o,
  output logic [63:0] matrix_compute_window_cycles_o,
  output logic [63:0] matrix_active_step_cycles_o,
  output logic [63:0] matrix_active_pe_slots_o,
  output logic [63:0] matrix_available_pe_slots_o,
  output npu_rtl_pkg::npu_numeric_event_t numeric_event_o,
  output npu_rtl_pkg::npu_numeric_event_t complex_numeric_event_o,

  // Ethernet DMA 旁带接口直通 DMA 引擎。
  input  logic [63:0] eth_rx_tdata_i,
  input  logic [7:0]  eth_rx_tkeep_i,
  input  logic        eth_rx_tlast_i,
  input  logic        eth_rx_tvalid_i,
  output logic        eth_rx_tready_o,
  input  logic        external_dma_start_i,
  input  logic [47:0] external_dma_dst_addr_i,
  input  logic [20:0] external_dma_byte_count_i,
  output logic        external_dma_ready_o,
  output logic        external_dma_active_o,
  output logic        external_dma_done_o,
  output logic        external_dma_protocol_error_o,
  output logic        external_dma_bus_error_o,
  output logic [2:0]  external_dma_bus_error_status_o,
  output logic [47:0] external_dma_fault_addr_o
);
  import npu_engine_pkg::*;
  logic wide_read_valid,wide_read_ready,wide_read_rsp_valid,wide_read_rsp_ready;
  logic wide_write_valid,wide_write_ready,wide_write_rsp_valid,wide_write_rsp_ready;
  logic [20:0] wide_read_addr,wide_write_addr;
  logic fast_l1_req_valid,fast_l1_req_ready,fast_l1_rsp_valid,fast_l1_rsp_ready;
  logic [20:0] fast_l1_req_addr;
  logic [MATRIX_L1_DATA_W-1:0] fast_l1_rsp_data;
  logic [MATRIX_L1_DATA_W/64-1:0] fast_l1_req_mask;
  logic [2:0] fast_l1_rsp_status;
  logic [DATA_W-1:0] wide_read_rsp_data,wide_write_data;
  logic [DATA_W/8-1:0] wide_write_strb;
  logic [2:0] wide_read_rsp_status,wide_write_rsp_status;
  logic wide_write_pending;
  logic [11:0] dma_command_id_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)dma_command_id_q<=0;
    else if(engine_task_i[0].valid && engine_task_ready_o[0])
      dma_command_id_q<=engine_task_i[0].command_id;
  assign engine_done_o[0].command_id=dma_command_id_q;

  logic dma_l1_req_valid, dma_l1_req_ready, dma_l1_req_write;
  logic [20:0] dma_l1_req_addr;
  logic [63:0] dma_l1_req_wdata;
  logic [7:0] dma_l1_req_wstrb;
  logic dma_l1_rsp_valid, dma_l1_rsp_ready;
  logic [63:0] dma_l1_rsp_rdata;
  logic [2:0] dma_l1_rsp_status;
  logic dma_copy_l1_req_valid, dma_copy_l1_req_ready;
  logic [20:0] dma_copy_l1_req_addr;
  logic [63:0] dma_copy_l1_req_wdata;
  logic [7:0] dma_copy_l1_req_wstrb;
  logic dma_copy_l1_rsp_valid, dma_copy_l1_rsp_ready;
  logic [2:0] dma_copy_l1_rsp_status;

  logic [1:0] mv_l1_req_valid, mv_l1_req_ready, mv_l1_req_write;
  logic [41:0] mv_l1_req_addr;
  logic [127:0] mv_l1_req_wdata;
  logic [15:0] mv_l1_req_wstrb;
  logic [1:0] mv_l1_rsp_valid, mv_l1_rsp_ready;
  logic [127:0] mv_l1_rsp_rdata;
  logic [5:0] mv_l1_rsp_status;
  logic mv_panel_req_valid, mv_panel_req_ready, mv_panel_req_write;
  logic mv_panel_req_b_only, mv_panel_req_compact_a;
  logic [1:0] mv_panel_req_dtype;
  logic [20:0] mv_panel_req_a_base, mv_panel_req_b_base, mv_panel_req_c_base;
  logic [14:0] mv_panel_req_group;
  logic [2:0] mv_panel_req_pair;
  logic [16*64-1:0] mv_panel_req_wdata;
  logic mv_panel_rsp_valid, mv_panel_rsp_ready;
  logic [32*64-1:0] mv_panel_rsp_rdata;
  logic [2:0] mv_panel_rsp_status;
  logic mv_protocol_error;

  logic pv_read_valid,pv_read_ready,pv_read_rsp_valid,pv_read_rsp_ready;
  logic [20:0] pv_read_addr;logic [127:0] pv_read_rsp_data;logic [2:0] pv_read_rsp_status;
  logic complex_l1_req_valid, complex_l1_req_ready, complex_l1_req_write;
  logic [20:0] complex_l1_req_addr;
  logic [63:0] complex_l1_req_wdata;
  logic [7:0] complex_l1_req_wstrb;
  logic complex_l1_rsp_valid, complex_l1_rsp_ready;
  logic [63:0] complex_l1_rsp_rdata;
  logic [2:0] complex_l1_rsp_status;
  logic complex_l1_write_req_valid, complex_l1_write_req_ready;
  logic [20:0] complex_l1_write_req_addr;
  logic [63:0] complex_l1_write_req_wdata;
  logic [7:0] complex_l1_write_req_wstrb;
  logic complex_l1_write_rsp_valid, complex_l1_write_rsp_ready;
  logic [2:0] complex_l1_write_rsp_status;

  logic [6:0] l1_write_pending;
  logic panel_write_pending;
  logic complex_write_intent;
  logic [20:0] complex_write_intent_addr;
  npu_write_event_pkg::npu_write_event_t [3:0] write_hazard_candidates;
  npu_write_event_pkg::npu_write_event_t [4:0] accepted_write_events;
  logic recent_write_valid, external_write_hazard_valid, external_write_hazard_all;
  logic [20:0] recent_write_addr, external_write_hazard_addr;
  logic [7:0] recent_write_wstrb;

  assign panel_request_fire_o = mv_panel_req_valid && mv_panel_req_ready;
  assign matrix_vector_protocol_error_o = mv_protocol_error;

  // 写后读旁路跟踪集中在计算集群内，避免顶层交叉连接五类写入源。
  assign write_hazard_candidates = {
    {complex_write_intent, complex_write_intent_addr, 8'd0},
    {dma_copy_l1_req_valid, dma_copy_l1_req_addr[20:0], 8'd0},
    {dma_l1_req_valid && dma_l1_req_write, dma_l1_req_addr[20:0], 8'd0},
    {fe_req_valid_i && fe_req_write_i, fe_req_addr_i, 8'd0}
  };
  assign accepted_write_events = {
    {complex_l1_req_valid && complex_l1_req_ready && complex_l1_req_write,
      complex_l1_req_addr, complex_l1_req_wstrb},
    {complex_l1_write_req_valid && complex_l1_write_req_ready,
      complex_l1_write_req_addr, complex_l1_write_req_wstrb},
    {dma_l1_req_valid && dma_l1_req_ready && dma_l1_req_write,
      dma_l1_req_addr[20:0], dma_l1_req_wstrb},
    {dma_copy_l1_req_valid && dma_copy_l1_req_ready,
      dma_copy_l1_req_addr[20:0], dma_copy_l1_req_wstrb},
    {fe_req_valid_i && fe_req_ready_o && fe_req_write_i,
      fe_req_addr_i, fe_req_wstrb_i}
  };

  npu_matrix_write_hazard u_matrix_write_hazard (
    .clk_i, .reset_n(hazard_reset_n_i),
    .hazard_candidates_i(write_hazard_candidates),
    .accepted_writes_i(accepted_write_events),
    .hazard_valid_o(external_write_hazard_valid),
    .hazard_addr_o(external_write_hazard_addr),
    .hazard_multiple_o(external_write_hazard_all),
    .recent_write_valid_o(recent_write_valid),
    .recent_write_addr_o(recent_write_addr),
    .recent_write_strb_o(recent_write_wstrb)
  );

  npu_dma_dispatch #(.DATA_W(DATA_W),.AXI_ADDR_W(AXI_ADDR_W),
    .AXI_ID_W(AXI_ID_W),.L1_BYTES(L1_BYTES)) u_dma_engine (
    .addr_base_i,.addr_limit_i,
    .wide_read_valid_o(wide_read_valid),
    .wide_read_ready_i(wide_read_ready),
    .wide_read_addr_o(wide_read_addr),
    .wide_read_rsp_valid_i(wide_read_rsp_valid),
    .wide_read_rsp_ready_o(wide_read_rsp_ready),
    .wide_read_rsp_data_i(wide_read_rsp_data),
    .wide_read_rsp_status_i(wide_read_rsp_status),
    .wide_write_valid_o(wide_write_valid),
    .wide_write_ready_i(wide_write_ready),
    .wide_write_addr_o(wide_write_addr),
    .wide_write_data_o(wide_write_data),
    .wide_write_strb_o(wide_write_strb),
    .wide_write_rsp_valid_i(wide_write_rsp_valid),
    .wide_write_rsp_ready_o(wide_write_rsp_ready),
    .wide_write_rsp_status_i(wide_write_rsp_status),
    .m_axi_awid_o,
    .m_axi_awaddr_o,
    .m_axi_awlen_o,
    .m_axi_awsize_o,
    .m_axi_awburst_o,
    .m_axi_awlock_o,
    .m_axi_awcache_o,
    .m_axi_awprot_o,
    .m_axi_awqos_o,
    .m_axi_awvalid_o,
    .m_axi_awready_i,
    .m_axi_wdata_o,
    .m_axi_wstrb_o,
    .m_axi_wlast_o,
    .m_axi_wvalid_o,
    .m_axi_wready_i,
    .m_axi_bid_i,
    .m_axi_bresp_i,
    .m_axi_bvalid_i,
    .m_axi_bready_o,
    .m_axi_arid_o,
    .m_axi_araddr_o,
    .m_axi_arlen_o,
    .m_axi_arsize_o,
    .m_axi_arburst_o,
    .m_axi_arlock_o,
    .m_axi_arcache_o,
    .m_axi_arprot_o,
    .m_axi_arqos_o,
    .m_axi_arvalid_o,
    .m_axi_arready_i,
    .m_axi_rid_i,
    .m_axi_rdata_i,
    .m_axi_rresp_i,
    .m_axi_rlast_i,
    .m_axi_rvalid_i,
    .m_axi_rready_o,

    .clk_i, .reset_n,
    .task_valid_i(engine_task_i[0].valid), .task_ready_o(engine_task_ready_o[0]),
    .opcode_i(engine_task_i[0].opcode), .command_id_i(engine_task_i[0].command_id),
    .desc_i(engine_task_i[0].descriptor),
    .done_valid_o(engine_done_o[0].valid), .done_ready_i(engine_done_ready_i[0]),
    .done_status_o(engine_done_o[0].status), .done_fault_addr_o(engine_done_o[0].fault_addr),
    .done_progress_o(engine_done_o[0].progress),
    .l1_req_valid_o(dma_l1_req_valid), .l1_req_ready_i(dma_l1_req_ready),
    .l1_req_write_o(dma_l1_req_write), .l1_req_addr_o(dma_l1_req_addr),
    .l1_req_wdata_o(dma_l1_req_wdata), .l1_req_wstrb_o(dma_l1_req_wstrb),
    .l1_rsp_valid_i(dma_l1_rsp_valid), .l1_rsp_ready_o(dma_l1_rsp_ready),
    .l1_rsp_rdata_i(dma_l1_rsp_rdata), .l1_rsp_status_i(dma_l1_rsp_status),
    .l1_copy_write_req_valid_o(dma_copy_l1_req_valid),
    .l1_copy_write_req_ready_i(dma_copy_l1_req_ready),
    .l1_copy_write_req_addr_o(dma_copy_l1_req_addr),
    .l1_copy_write_req_data_o(dma_copy_l1_req_wdata),
    .l1_copy_write_req_strb_o(dma_copy_l1_req_wstrb),
    .l1_copy_write_rsp_valid_i(dma_copy_l1_rsp_valid),
    .l1_copy_write_rsp_ready_o(dma_copy_l1_rsp_ready),
    .l1_copy_write_rsp_status_i(dma_copy_l1_rsp_status),
    .mif_req_valid_o(dma_mem_req_valid_o), .mif_req_ready_i(dma_mem_req_ready_i),
    .mif_req_write_o(dma_mem_req_write_o), .mif_req_addr_o(dma_mem_req_addr_o),
    .mif_req_wdata_o(dma_mem_req_wdata_o), .mif_req_wstrb_o(dma_mem_req_wstrb_o),
    .mif_req_burst_len_o(dma_mem_req_burst_len_o),
    .mif_rsp_valid_i(dma_mem_rsp_valid_i), .mif_rsp_ready_o(dma_mem_rsp_ready_o),
    .mif_rsp_rdata_i(dma_mem_rsp_rdata_i), .mif_rsp_status_i(dma_mem_rsp_status_i),
    .s_axis_eth_rx_tdata_i(eth_rx_tdata_i), .s_axis_eth_rx_tkeep_i(eth_rx_tkeep_i),
    .s_axis_eth_rx_tlast_i(eth_rx_tlast_i), .s_axis_eth_rx_tvalid_i(eth_rx_tvalid_i),
    .s_axis_eth_rx_tready_o(eth_rx_tready_o), .external_axis_start_i(external_dma_start_i),
    .external_axis_dst_addr_i(external_dma_dst_addr_i),
    .external_axis_byte_count_i(external_dma_byte_count_i),
    .external_axis_ready_o(external_dma_ready_o), .external_axis_active_o(external_dma_active_o),
    .external_axis_done_o(external_dma_done_o),
    .external_axis_protocol_error_o(external_dma_protocol_error_o),
    .external_axis_bus_error_o(external_dma_bus_error_o),
    .external_axis_bus_error_status_o(external_dma_bus_error_status_o),
    .external_axis_fault_addr_o(external_dma_fault_addr_o)
  );

  npu_matrix_vector_engine #(
    .FAST_L1_DATA_W(MATRIX_L1_DATA_W),
    .PHYSICAL_PE_COUNT(MATRIX_PHYSICAL_PE_COUNT),
    .RESPONSE_TAG_DEPTH(MV_RESPONSE_TAG_DEPTH), .BYPASS_ENTRIES(2),
    .SCALAR_ENABLE(MATRIX_SCALAR_ENABLE), .MATRIX_W4A8_ONLY(MATRIX_W4A8_ONLY),
    .MATRIX_MQR1_REQUANT_ENABLE(MATRIX_MQR1_REQUANT_ENABLE),
    .VECTOR_ENABLE(VECTOR_ENABLE), .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_matrix_vector_engine (
    .fast_l1_req_valid_o(fast_l1_req_valid),.fast_l1_req_ready_i(fast_l1_req_ready),
    .fast_l1_req_addr_o(fast_l1_req_addr),.fast_l1_req_mask_o(fast_l1_req_mask),.fast_l1_rsp_valid_i(fast_l1_rsp_valid),
    .fast_l1_rsp_ready_o(fast_l1_rsp_ready),.fast_l1_rsp_data_i(fast_l1_rsp_data),
    .fast_l1_rsp_status_i(fast_l1_rsp_status),
    .clk_i, .reset_n,
    .matrix_task_valid_i(engine_task_i[1].valid),
    .matrix_task_ready_o(engine_task_ready_o[1]),
    .matrix_opcode_i(engine_task_i[1].opcode),
    .matrix_command_id_i(engine_task_i[1].command_id),
    .matrix_desc_i(engine_task_i[1].descriptor),
    .matrix_done_valid_o(engine_done_o[1].valid),
    .matrix_done_ready_i(engine_done_ready_i[1]),
    .matrix_done_command_id_o(engine_done_o[1].command_id),
    .matrix_done_status_o(engine_done_o[1].status),
    .matrix_done_fault_addr_o(engine_done_o[1].fault_addr),
    .matrix_done_progress_o(engine_done_o[1].progress),
    .vector_task_valid_i(engine_task_i[2].valid),
    .vector_task_ready_o(engine_task_ready_o[2]),
    .vector_opcode_i(engine_task_i[2].opcode),
    .vector_command_id_i(engine_task_i[2].command_id),
    .vector_desc_i(engine_task_i[2].descriptor),
    .vector_done_valid_o(engine_done_o[2].valid),
    .vector_done_ready_i(engine_done_ready_i[2]),
    .vector_done_status_o(engine_done_o[2].status),
    .vector_done_fault_addr_o(engine_done_o[2].fault_addr),
    .vector_done_progress_o(engine_done_o[2].progress),
    .l1_req_valid_o(mv_l1_req_valid), .l1_req_ready_i(mv_l1_req_ready),
    .l1_req_write_o(mv_l1_req_write), .l1_req_addr_o(mv_l1_req_addr),
    .l1_req_wdata_o(mv_l1_req_wdata), .l1_req_wstrb_o(mv_l1_req_wstrb),
    .l1_rsp_valid_i(mv_l1_rsp_valid), .l1_rsp_ready_o(mv_l1_rsp_ready),
    .l1_rsp_rdata_i(mv_l1_rsp_rdata), .l1_rsp_status_i(mv_l1_rsp_status),
    .panel_req_valid_o(mv_panel_req_valid), .panel_req_ready_i(mv_panel_req_ready),
    .panel_req_write_o(mv_panel_req_write), .panel_req_b_only_o(mv_panel_req_b_only),
    .panel_req_compact_a_o(mv_panel_req_compact_a), .panel_req_dtype_o(mv_panel_req_dtype),
    .panel_req_a_base_o(mv_panel_req_a_base), .panel_req_b_base_o(mv_panel_req_b_base),
    .panel_req_c_base_o(mv_panel_req_c_base), .panel_req_group_o(mv_panel_req_group),
    .panel_req_pair_o(mv_panel_req_pair), .panel_req_wdata_o(mv_panel_req_wdata),
    .panel_rsp_valid_i(mv_panel_rsp_valid), .panel_rsp_ready_o(mv_panel_rsp_ready),
    .panel_rsp_rdata_i(mv_panel_rsp_rdata), .panel_rsp_status_i(mv_panel_rsp_status),
    .protocol_error_clear_i(interface_error_clear_i), .bypass_clear_i(1'b0),
    .external_write_valid_i(recent_write_valid), .external_write_addr_i(recent_write_addr),
    .external_write_byte_mask_i(recent_write_wstrb),
    .external_write_hazard_valid_i(external_write_hazard_valid || wide_write_pending),
    .external_write_hazard_addr_i(external_write_hazard_addr),
    .external_write_hazard_all_i(external_write_hazard_all || wide_write_pending),
    .bypass_hit_count_o(), .vector_l1_count_o(), .l1_outstanding_o(),
    .bypass_occupancy_o(), .protocol_error_o(mv_protocol_error),
    .matrix_pe_grant_count_o(),
    .matrix_compute_window_cycles_o(matrix_compute_window_cycles_o),
    .matrix_active_step_cycles_o(matrix_active_step_cycles_o),
    .matrix_active_pe_slots_o(matrix_active_pe_slots_o),
    .matrix_available_pe_slots_o(matrix_available_pe_slots_o),
    .numeric_event_o(numeric_event_o),
    .vector_pe_grant_count_o(), .matrix_pe_wait_cycle_count_o(),
    .vector_pe_wait_cycle_count_o(), .pe_conflict_cycle_count_o(),
    .pe_idle_cycle_count_o()
  );
  assign engine_done_o[3].command_id = engine_task_i[3].command_id;

  npu_complex_engine #(
    .ONLINE_LANES(COMPLEX_ONLINE_LANES),
    .ENABLE_GENERIC_SUM_STREAMS(COMPLEX_GENERIC_SUM_STREAMS),
    .ENABLE_GENERIC_SOFTMAX_STAT(COMPLEX_GENERIC_SOFTMAX_STAT),
    .ENABLE_FP16_MIXED_PIPELINE(COMPLEX_FP16_MIXED_PIPELINE),
    .ENABLE_MIXED_FMA_STREAM(COMPLEX_MIXED_FMA_STREAM),
    .ENABLE_LEGACY_SLOW_CONTROLLER(COMPLEX_LEGACY_SLOW_CONTROLLER),
    .ENABLE_QWEN_NORM_ONLY_CONTROLLER(COMPLEX_QWEN_NORM_ONLY_CONTROLLER),
    .RMS_A8_CACHE_DEPTH(COMPLEX_RMS_A8_CACHE_DEPTH)
  ) u_complex_engine (
    .pv_read_valid_o(pv_read_valid),.pv_read_ready_i(pv_read_ready),.pv_read_addr_o(pv_read_addr),
    .pv_read_rsp_valid_i(pv_read_rsp_valid),.pv_read_rsp_ready_o(pv_read_rsp_ready),
    .pv_read_rsp_data_i(pv_read_rsp_data),.pv_read_rsp_status_i(pv_read_rsp_status),
    .numeric_event_o(complex_numeric_event_o),
    .write_intent_o(complex_write_intent), .write_intent_addr_o(complex_write_intent_addr),
    .external_write_hazard_i(wide_write_pending || (|l1_write_pending[3:0]) || l1_write_pending[5] ||
      panel_write_pending || (fe_req_valid_i && fe_req_write_i) ||
      dma_copy_l1_req_valid || (dma_l1_req_valid && dma_l1_req_write) ||
      (|(mv_l1_req_valid & mv_l1_req_write))),
    .clk_i, .reset_n,
    .task_valid_i(engine_task_i[3].valid), .task_ready_o(engine_task_ready_o[3]),
    .opcode_i(engine_task_i[3].opcode), .command_id_i(engine_task_i[3].command_id),
    .desc_i(engine_task_i[3].descriptor), .done_valid_o(engine_done_o[3].valid),
    .done_ready_i(engine_done_ready_i[3]), .done_status_o(engine_done_o[3].status),
    .done_fault_addr_o(engine_done_o[3].fault_addr),
    .done_progress_o(engine_done_o[3].progress),
    .l1_req_valid_o(complex_l1_req_valid), .l1_req_ready_i(complex_l1_req_ready),
    .l1_req_write_o(complex_l1_req_write), .l1_req_addr_o(complex_l1_req_addr),
    .l1_req_wdata_o(complex_l1_req_wdata), .l1_req_wstrb_o(complex_l1_req_wstrb),
    .l1_rsp_valid_i(complex_l1_rsp_valid), .l1_rsp_ready_o(complex_l1_rsp_ready),
    .l1_rsp_rdata_i(complex_l1_rsp_rdata), .l1_rsp_status_i(complex_l1_rsp_status),
    .l1_write_req_valid_o(complex_l1_write_req_valid),
    .l1_write_req_ready_i(complex_l1_write_req_ready),
    .l1_write_req_addr_o(complex_l1_write_req_addr),
    .l1_write_req_wdata_o(complex_l1_write_req_wdata),
    .l1_write_req_wstrb_o(complex_l1_write_req_wstrb),
    .l1_write_rsp_valid_i(complex_l1_write_rsp_valid),
    .l1_write_rsp_ready_o(complex_l1_write_rsp_ready),
    .l1_write_rsp_status_i(complex_l1_write_rsp_status)
  );

  npu_l1_client_fabric #(
    .L1_BYTES(L1_BYTES), .L1_BANKS(L1_BANKS),.MATRIX_READ_DATA_W(MATRIX_L1_DATA_W),
    .NATIVE_DMA_ENABLE(1),.NATIVE_DATA_W(DATA_W),
    .MATRIX_PARALLEL_READ_ENABLE(MATRIX_PHYSICAL_PE_COUNT==128),
    .COMPLEX_PARALLEL_READ_ENABLE(COMPLEX_ONLINE_LANES==8),
    .MATRIX_W4A8_ONLY(MATRIX_W4A8_ONLY)
  ) u_l1_fabric (
    .pv_read_valid_i(pv_read_valid),.pv_read_ready_o(pv_read_ready),.pv_read_addr_i(pv_read_addr),
    .pv_read_rsp_valid_o(pv_read_rsp_valid),.pv_read_rsp_ready_i(pv_read_rsp_ready),
    .pv_read_rsp_data_o(pv_read_rsp_data),.pv_read_rsp_status_o(pv_read_rsp_status),
    .matrix_read_valid_i(fast_l1_req_valid),.matrix_read_ready_o(fast_l1_req_ready),
    .matrix_read_addr_i(fast_l1_req_addr),.matrix_read_mask_i(fast_l1_req_mask),.matrix_read_rsp_valid_o(fast_l1_rsp_valid),
    .matrix_read_rsp_ready_i(fast_l1_rsp_ready),.matrix_read_rsp_data_o(fast_l1_rsp_data),
    .matrix_read_rsp_status_o(fast_l1_rsp_status),
    .wide_read_valid_i(wide_read_valid),
    .wide_read_ready_o(wide_read_ready),
    .wide_read_addr_i(wide_read_addr),
    .wide_read_rsp_valid_o(wide_read_rsp_valid),
    .wide_read_rsp_ready_i(wide_read_rsp_ready),
    .wide_read_rsp_data_o(wide_read_rsp_data),
    .wide_read_rsp_status_o(wide_read_rsp_status),
    .wide_write_valid_i(wide_write_valid),
    .wide_write_ready_o(wide_write_ready),
    .wide_write_addr_i(wide_write_addr),
    .wide_write_data_i(wide_write_data),
    .wide_write_strb_i(wide_write_strb),
    .wide_write_rsp_valid_o(wide_write_rsp_valid),
    .wide_write_rsp_ready_i(wide_write_rsp_ready),
    .wide_write_rsp_status_o(wide_write_rsp_status),
    .wide_write_pending_o(wide_write_pending),
    .clk_i, .reset_n,
    .fe_req_valid_i, .fe_req_ready_o, .fe_req_write_i, .fe_req_addr_i,
    .fe_req_wdata_i, .fe_req_wstrb_i,
    .fe_rsp_valid_o, .fe_rsp_ready_i, .fe_rsp_rdata_o, .fe_rsp_status_o,
    .dma_req_valid_i(dma_l1_req_valid), .dma_req_ready_o(dma_l1_req_ready),
    .dma_req_write_i(dma_l1_req_write), .dma_req_addr_i(dma_l1_req_addr),
    .dma_req_wdata_i(dma_l1_req_wdata), .dma_req_wstrb_i(dma_l1_req_wstrb),
    .dma_rsp_valid_o(dma_l1_rsp_valid), .dma_rsp_ready_i(dma_l1_rsp_ready),
    .dma_rsp_rdata_o(dma_l1_rsp_rdata), .dma_rsp_status_o(dma_l1_rsp_status),
    .mv_req_valid_i(mv_l1_req_valid), .mv_req_ready_o(mv_l1_req_ready),
    .mv_req_write_i(mv_l1_req_write), .mv_req_addr_i(mv_l1_req_addr),
    .mv_req_wdata_i(mv_l1_req_wdata), .mv_req_wstrb_i(mv_l1_req_wstrb),
    .mv_rsp_valid_o(mv_l1_rsp_valid), .mv_rsp_ready_i(mv_l1_rsp_ready),
    .mv_rsp_rdata_o(mv_l1_rsp_rdata), .mv_rsp_status_o(mv_l1_rsp_status),
    .complex_req_valid_i(complex_l1_req_valid), .complex_req_ready_o(complex_l1_req_ready),
    .complex_req_write_i(complex_l1_req_write), .complex_req_addr_i(complex_l1_req_addr),
    .complex_req_wdata_i(complex_l1_req_wdata), .complex_req_wstrb_i(complex_l1_req_wstrb),
    .complex_rsp_valid_o(complex_l1_rsp_valid), .complex_rsp_ready_i(complex_l1_rsp_ready),
    .complex_rsp_rdata_o(complex_l1_rsp_rdata), .complex_rsp_status_o(complex_l1_rsp_status),
    .dma_copy_req_valid_i(dma_copy_l1_req_valid), .dma_copy_req_ready_o(dma_copy_l1_req_ready),
    .dma_copy_req_addr_i(dma_copy_l1_req_addr), .dma_copy_req_wdata_i(dma_copy_l1_req_wdata),
    .dma_copy_req_wstrb_i(dma_copy_l1_req_wstrb),
    .dma_copy_rsp_valid_o(dma_copy_l1_rsp_valid), .dma_copy_rsp_ready_i(dma_copy_l1_rsp_ready),
    .dma_copy_rsp_status_o(dma_copy_l1_rsp_status),
    .complex_write_req_valid_i(complex_l1_write_req_valid),
    .complex_write_req_ready_o(complex_l1_write_req_ready),
    .complex_write_req_addr_i(complex_l1_write_req_addr),
    .complex_write_req_wdata_i(complex_l1_write_req_wdata),
    .complex_write_req_wstrb_i(complex_l1_write_req_wstrb),
    .complex_write_rsp_valid_o(complex_l1_write_rsp_valid),
    .complex_write_rsp_ready_i(complex_l1_write_rsp_ready),
    .complex_write_rsp_status_o(complex_l1_write_rsp_status),
    .panel_req_valid_i(mv_panel_req_valid), .panel_req_ready_o(mv_panel_req_ready),
    .panel_req_write_i(mv_panel_req_write), .panel_req_b_only_i(mv_panel_req_b_only),
    .panel_req_compact_a_i(mv_panel_req_compact_a), .panel_req_dtype_i(mv_panel_req_dtype),
    .panel_req_a_base_i(mv_panel_req_a_base), .panel_req_b_base_i(mv_panel_req_b_base),
    .panel_req_c_base_i(mv_panel_req_c_base), .panel_req_group_i(mv_panel_req_group),
    .panel_req_pair_i(mv_panel_req_pair), .panel_req_wdata_i(mv_panel_req_wdata),
    .panel_rsp_valid_o(mv_panel_rsp_valid), .panel_rsp_ready_i(mv_panel_rsp_ready),
    .panel_rsp_rdata_o(mv_panel_rsp_rdata), .panel_rsp_status_o(mv_panel_rsp_status),
    .write_pending_o(l1_write_pending), .panel_write_pending_o(panel_write_pending),
    .l1_idle_o(l1_idle_o), .any_req_fire_o(l1_request_fire_o)
  );
endmodule
