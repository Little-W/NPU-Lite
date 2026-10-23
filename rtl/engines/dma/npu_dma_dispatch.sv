// 保留通用 DMA 功能；满足连续行合同的任务直接采用原生宽流水。
module npu_dma_dispatch #(
  parameter int DATA_W=64,AXI_ADDR_W=40,AXI_ID_W=7,L1_BYTES=2*1024*1024
)(

  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,

  output logic          l1_copy_write_req_valid_o,
  input  logic          l1_copy_write_req_ready_i,
  output logic [20:0]   l1_copy_write_req_addr_o,
  output logic [63:0]   l1_copy_write_req_data_o,
  output logic [7:0]    l1_copy_write_req_strb_o,
  input  logic          l1_copy_write_rsp_valid_i,
  output logic          l1_copy_write_rsp_ready_o,
  input  logic [2:0]    l1_copy_write_rsp_status_i,

  output logic          mif_req_valid_o,
  input  logic          mif_req_ready_i,
  output logic          mif_req_write_o,
  output logic [47:0]   mif_req_addr_o,
  output logic [63:0]   mif_req_wdata_o,
  output logic [7:0]    mif_req_wstrb_o,
  output logic [7:0]    mif_req_burst_len_o,
  input  logic          mif_rsp_valid_i,
  output logic          mif_rsp_ready_o,
  input  logic [63:0]   mif_rsp_rdata_i,
  input  logic [2:0]    mif_rsp_status_i,

  // Board Ethernet RX sideband.  This path bypasses the descriptor command
  // decoder and uses the same response-backed MIF writer as descriptor DMA.
  input  logic [63:0]   s_axis_eth_rx_tdata_i,
  input  logic [7:0]    s_axis_eth_rx_tkeep_i,
  input  logic          s_axis_eth_rx_tlast_i,
  input  logic          s_axis_eth_rx_tvalid_i,
  output logic          s_axis_eth_rx_tready_o,
  input  logic          external_axis_start_i,
  input  logic [47:0]   external_axis_dst_addr_i,
  input  logic [20:0]   external_axis_byte_count_i,
  output logic          external_axis_ready_o,
  output logic          external_axis_active_o,
  output logic          external_axis_done_o,
  output logic          external_axis_protocol_error_o,
  output logic          external_axis_bus_error_o,
  output logic [2:0]    external_axis_bus_error_status_o,
  output logic [47:0]   external_axis_fault_addr_o,
  input logic [47:0] addr_base_i,addr_limit_i,
  output logic wide_read_valid_o,input logic wide_read_ready_i,
  output logic [20:0] wide_read_addr_o,
  input logic wide_read_rsp_valid_i,output logic wide_read_rsp_ready_o,
  input logic [DATA_W-1:0] wide_read_rsp_data_i,input logic [2:0] wide_read_rsp_status_i,
  output logic wide_write_valid_o,input logic wide_write_ready_i,
  output logic [20:0] wide_write_addr_o,output logic [DATA_W-1:0] wide_write_data_o,
  output logic [DATA_W/8-1:0] wide_write_strb_o,
  input logic wide_write_rsp_valid_i,output logic wide_write_rsp_ready_o,
  input logic [2:0] wide_write_rsp_status_i,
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
  output logic  m_axi_rready_o);
  import npu_engine_pkg::*;
  typedef enum logic [2:0] {IDLE=0,LEGACY=1,WIDE_START=2,WIDE_WAIT=3,DONE=4,
                          DECODE_WAIT=5,SELECT=6} state_t;
  state_t state_q;
  logic eligible,decode_valid,src_l1,dst_l1;
  logic [47:0] src,dst,src_q,dst_q;
  logic [31:0] row_bytes,rows,src_stride,dst_stride;
  logic [31:0] row_bytes_q,rows_left_q,src_stride_q,dst_stride_q;
  logic src_l1_q,dst_l1_q;
  logic [8:0] burst_limit_q;logic [4:0] outstanding_limit_q;
  logic old_task_ready,old_done_valid;
  logic [7:0] old_status,wide_status,status_q;
  logic [47:0] old_fault,wide_fault,fault_q;
  logic [63:0] old_progress,wide_progress,progress_q;
  logic raw_ready,raw_done,legacy_external_ready;
  logic [7:0] opcode_q;
  wire native_active=state_q==WIDE_START || state_q==WIDE_WAIT;
  wire task_fire=task_valid_i && task_ready_o;
  // 上游在 ready 前保持描述符，先预解码，再握手；不复制整个描述符。
  // 以太网旁带请求只在 IDLE 开始，不能打断已经保留的解码任务。
  wire decode_start=state_q==IDLE && task_valid_i && old_task_ready &&
    !external_axis_start_i && !external_axis_active_o;
  assign task_ready_o=state_q==SELECT && old_task_ready;
  assign done_valid_o=state_q==LEGACY ? old_done_valid : state_q==DONE;
  assign done_status_o=state_q==LEGACY ? old_status : status_q;
  assign done_fault_addr_o=state_q==LEGACY ? old_fault : fault_q;
  assign done_progress_o=state_q==LEGACY ? old_progress : progress_q;
  assign external_axis_ready_o=state_q==IDLE && legacy_external_ready;
  npu_dma_wide_decode #(.DATA_W(DATA_W),.L1_BYTES(L1_BYTES)) u_decode(
    .clk_i,.reset_n,.start_i(decode_start),.result_valid_o(decode_valid),
    .desc_i,.opcode_i,.eligible_o(eligible),.src_l1_o(src_l1),.dst_l1_o(dst_l1),
    .src_addr_o(src),.dst_addr_o(dst),.row_bytes_o(row_bytes),.rows_o(rows),
    .src_stride_o(src_stride),.dst_stride_o(dst_stride));
  npu_dma_engine u_legacy(
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(state_q==SELECT && task_valid_i && !eligible),
    .task_ready_o(old_task_ready),
    .opcode_i(opcode_i),
    .command_id_i(command_id_i),
    .desc_i(desc_i),
    .done_valid_o(old_done_valid),
    .done_ready_i(state_q==LEGACY && done_ready_i),
    .done_status_o(old_status),
    .done_fault_addr_o(old_fault),
    .done_progress_o(old_progress),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .l1_copy_write_req_valid_o(l1_copy_write_req_valid_o),
    .l1_copy_write_req_ready_i(l1_copy_write_req_ready_i),
    .l1_copy_write_req_addr_o(l1_copy_write_req_addr_o),
    .l1_copy_write_req_data_o(l1_copy_write_req_data_o),
    .l1_copy_write_req_strb_o(l1_copy_write_req_strb_o),
    .l1_copy_write_rsp_valid_i(l1_copy_write_rsp_valid_i),
    .l1_copy_write_rsp_ready_o(l1_copy_write_rsp_ready_o),
    .l1_copy_write_rsp_status_i(l1_copy_write_rsp_status_i),
    .mif_req_valid_o(mif_req_valid_o),
    .mif_req_ready_i(mif_req_ready_i),
    .mif_req_write_o(mif_req_write_o),
    .mif_req_addr_o(mif_req_addr_o),
    .mif_req_wdata_o(mif_req_wdata_o),
    .mif_req_wstrb_o(mif_req_wstrb_o),
    .mif_req_burst_len_o(mif_req_burst_len_o),
    .mif_rsp_valid_i(mif_rsp_valid_i),
    .mif_rsp_ready_o(mif_rsp_ready_o),
    .mif_rsp_rdata_i(mif_rsp_rdata_i),
    .mif_rsp_status_i(mif_rsp_status_i),
    .s_axis_eth_rx_tdata_i(s_axis_eth_rx_tdata_i),
    .s_axis_eth_rx_tkeep_i(s_axis_eth_rx_tkeep_i),
    .s_axis_eth_rx_tlast_i(s_axis_eth_rx_tlast_i),
    .s_axis_eth_rx_tvalid_i(s_axis_eth_rx_tvalid_i),
    .s_axis_eth_rx_tready_o(s_axis_eth_rx_tready_o),
    .external_axis_start_i(external_axis_start_i && state_q==IDLE),
    .external_axis_dst_addr_i(external_axis_dst_addr_i),
    .external_axis_byte_count_i(external_axis_byte_count_i),
    .external_axis_ready_o(legacy_external_ready),
    .external_axis_active_o(external_axis_active_o),
    .external_axis_done_o(external_axis_done_o),
    .external_axis_protocol_error_o(external_axis_protocol_error_o),
    .external_axis_bus_error_o(external_axis_bus_error_o),
    .external_axis_bus_error_status_o(external_axis_bus_error_status_o),
    .external_axis_fault_addr_o(external_axis_fault_addr_o)
  );
  npu_dma_burst_copy #(.DATA_W(DATA_W),.AXI_ADDR_W(AXI_ADDR_W),.AXI_ID_W(AXI_ID_W),.L1_BYTES(L1_BYTES)) u_wide(
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(state_q==WIDE_START),
    .task_ready_o(raw_ready),
    .src_l1_i(src_l1_q),
    .dst_l1_i(dst_l1_q),
    .src_addr_i(src_q),
    .dst_addr_i(dst_q),
    .byte_count_i(row_bytes_q),
    .max_burst_beats_i(burst_limit_q),.max_outstanding_i(outstanding_limit_q),
    .addr_base_i(addr_base_i),
    .addr_limit_i(addr_limit_i),
    .done_valid_o(raw_done),
    .done_ready_i(state_q==WIDE_WAIT),
    .done_status_o(wide_status),
    .done_fault_addr_o(wide_fault),
    .done_progress_o(wide_progress),
    .l1_read_req_valid_o(wide_read_valid_o),
    .l1_read_req_ready_i(wide_read_ready_i),
    .l1_read_req_addr_o(wide_read_addr_o),
    .l1_read_rsp_valid_i(wide_read_rsp_valid_i),
    .l1_read_rsp_ready_o(wide_read_rsp_ready_o),
    .l1_read_rsp_data_i(wide_read_rsp_data_i),
    .l1_read_rsp_status_i(wide_read_rsp_status_i),
    .l1_write_req_valid_o(wide_write_valid_o),
    .l1_write_req_ready_i(wide_write_ready_i),
    .l1_write_req_addr_o(wide_write_addr_o),
    .l1_write_req_data_o(wide_write_data_o),
    .l1_write_req_strb_o(wide_write_strb_o),
    .l1_write_rsp_valid_i(wide_write_rsp_valid_i),
    .l1_write_rsp_ready_o(wide_write_rsp_ready_o),
    .l1_write_rsp_status_i(wide_write_rsp_status_i),
    .m_axi_awid_o(m_axi_awid_o),
    .m_axi_awaddr_o(m_axi_awaddr_o),
    .m_axi_awlen_o(m_axi_awlen_o),
    .m_axi_awsize_o(m_axi_awsize_o),
    .m_axi_awburst_o(m_axi_awburst_o),
    .m_axi_awlock_o(m_axi_awlock_o),
    .m_axi_awcache_o(m_axi_awcache_o),
    .m_axi_awprot_o(m_axi_awprot_o),
    .m_axi_awqos_o(m_axi_awqos_o),
    .m_axi_awvalid_o(m_axi_awvalid_o),
    .m_axi_awready_i(m_axi_awready_i),
    .m_axi_wdata_o(m_axi_wdata_o),
    .m_axi_wstrb_o(m_axi_wstrb_o),
    .m_axi_wlast_o(m_axi_wlast_o),
    .m_axi_wvalid_o(m_axi_wvalid_o),
    .m_axi_wready_i(m_axi_wready_i),
    .m_axi_bid_i(m_axi_bid_i),
    .m_axi_bresp_i(m_axi_bresp_i),
    .m_axi_bvalid_i(m_axi_bvalid_i),
    .m_axi_bready_o(m_axi_bready_o),
    .m_axi_arid_o(m_axi_arid_o),
    .m_axi_araddr_o(m_axi_araddr_o),
    .m_axi_arlen_o(m_axi_arlen_o),
    .m_axi_arsize_o(m_axi_arsize_o),
    .m_axi_arburst_o(m_axi_arburst_o),
    .m_axi_arlock_o(m_axi_arlock_o),
    .m_axi_arcache_o(m_axi_arcache_o),
    .m_axi_arprot_o(m_axi_arprot_o),
    .m_axi_arqos_o(m_axi_arqos_o),
    .m_axi_arvalid_o(m_axi_arvalid_o),
    .m_axi_arready_i(m_axi_arready_i),
    .m_axi_rid_i(m_axi_rid_i),
    .m_axi_rdata_i(m_axi_rdata_i),
    .m_axi_rresp_i(m_axi_rresp_i),
    .m_axi_rlast_i(m_axi_rlast_i),
    .m_axi_rvalid_i(m_axi_rvalid_i),
    .m_axi_rready_o(m_axi_rready_o)
  );
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      opcode_q<=0;burst_limit_q<=1;outstanding_limit_q<=1;
      state_q<=IDLE;src_q<=0;dst_q<=0;row_bytes_q<=0;rows_left_q<=0;
      src_stride_q<=0;dst_stride_q<=0;src_l1_q<=0;dst_l1_q<=0;
      status_q<=0;fault_q<=0;progress_q<=0;
    end else begin
      if(decode_start) state_q<=DECODE_WAIT;
      if(state_q==DECODE_WAIT && decode_valid) state_q<=SELECT;
      if(task_fire)begin
        opcode_q<=opcode_i;
        state_q<=eligible ? WIDE_START : LEGACY;
        burst_limit_q<={1'b0,desc_i[16'h44*8+:8]}+9'd1;
        outstanding_limit_q<=desc_i[16'h45*8+:5];
        src_q<=src;dst_q<=dst;row_bytes_q<=row_bytes;rows_left_q<=rows;
        src_stride_q<=src_stride;dst_stride_q<=dst_stride;
        src_l1_q<=src_l1;dst_l1_q<=dst_l1;status_q<=0;fault_q<=0;progress_q<=0;
      end
      if(state_q==LEGACY && old_done_valid && done_ready_i)state_q<=IDLE;
      if(state_q==WIDE_START && raw_ready)state_q<=WIDE_WAIT;
      if(state_q==WIDE_WAIT && raw_done)begin
        status_q<=wide_status;fault_q<=wide_fault;progress_q<=progress_q+wide_progress;
        if(wide_status!=0 || rows_left_q==1)state_q<=DONE;
        else begin
          rows_left_q<=rows_left_q-1'b1;src_q<=src_q+48'(src_stride_q);
          dst_q<=dst_q+48'(dst_stride_q);state_q<=WIDE_START;
        end
      end
      if(state_q==DONE && done_ready_i)state_q<=IDLE;
    end
  end
endmodule
