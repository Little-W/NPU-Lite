// 通用连续区间搬运：DDR 与 L1 均采用原生拍宽，读、写及返回确认独立推进。
// 字节尾部由 WSTRB 保留邻接数据；非对齐起点应由上层窄访问路径处理。
module npu_dma_burst_copy #(
  parameter int unsigned DATA_W=256,AXI_ADDR_W=40,AXI_ID_W=8,
  parameter int unsigned L1_BYTES=2*1024*1024,
  parameter int unsigned READ_OUTSTANDING=8,FIFO_DEPTH=32,
  localparam int BYTES=DATA_W/8,SHIFT=$clog2(BYTES)
)(
  input logic clk_i,reset_n,
  input logic task_valid_i,output logic task_ready_o,
  input logic src_l1_i,dst_l1_i,
  input logic [47:0] src_addr_i,dst_addr_i,
  input logic [31:0] byte_count_i,
  input logic [8:0] max_burst_beats_i,input logic [4:0] max_outstanding_i,
  input logic [47:0] addr_base_i,addr_limit_i,
  output logic done_valid_o,input logic done_ready_i,
  output logic [7:0] done_status_o,
  output logic [47:0] done_fault_addr_o,output logic [63:0] done_progress_o,
  output logic l1_read_req_valid_o,input logic l1_read_req_ready_i,
  output logic [20:0] l1_read_req_addr_o,
  input logic l1_read_rsp_valid_i,output logic l1_read_rsp_ready_o,
  input logic [DATA_W-1:0] l1_read_rsp_data_i,input logic [2:0] l1_read_rsp_status_i,
  output logic l1_write_req_valid_o,input logic l1_write_req_ready_i,
  output logic [20:0] l1_write_req_addr_o,
  output logic [DATA_W-1:0] l1_write_req_data_o,
  output logic [BYTES-1:0] l1_write_req_strb_o,
  input logic l1_write_rsp_valid_i,output logic l1_write_rsp_ready_o,
  input logic [2:0] l1_write_rsp_status_i,
  output logic [AXI_ID_W-1:0] m_axi_awid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_awaddr_o,
  output logic [7:0] m_axi_awlen_o,output logic [2:0] m_axi_awsize_o,
  output logic [1:0] m_axi_awburst_o,output logic m_axi_awlock_o,
  output logic [3:0] m_axi_awcache_o,output logic [2:0] m_axi_awprot_o,
  output logic [3:0] m_axi_awqos_o,
  output logic m_axi_awvalid_o,input logic m_axi_awready_i,
  output logic [DATA_W-1:0] m_axi_wdata_o,output logic [BYTES-1:0] m_axi_wstrb_o,
  output logic m_axi_wlast_o,m_axi_wvalid_o,input logic m_axi_wready_i,
  input logic [AXI_ID_W-1:0] m_axi_bid_i,input logic [1:0] m_axi_bresp_i,
  input logic m_axi_bvalid_i,output logic m_axi_bready_o,
  output logic [AXI_ID_W-1:0] m_axi_arid_o,
  output logic [AXI_ADDR_W-1:0] m_axi_araddr_o,
  output logic [7:0] m_axi_arlen_o,output logic [2:0] m_axi_arsize_o,
  output logic [1:0] m_axi_arburst_o,output logic m_axi_arlock_o,
  output logic [3:0] m_axi_arcache_o,output logic [2:0] m_axi_arprot_o,
  output logic [3:0] m_axi_arqos_o,
  output logic m_axi_arvalid_o,input logic m_axi_arready_i,
  input logic [AXI_ID_W-1:0] m_axi_rid_i,input logic [DATA_W-1:0] m_axi_rdata_i,
  input logic [1:0] m_axi_rresp_i,input logic m_axi_rlast_i,m_axi_rvalid_i,
  output logic m_axi_rready_o
);
  import npu_rtl_pkg::*;
  localparam int MAX_PENDING=READ_OUTSTANDING>8 ? 8 : READ_OUTSTANDING;
  logic active_q,done_q,src_l1_q,dst_l1_q;
  logic [47:0] src_q,dst_q,read_cursor_q,write_cursor_q;
  logic [31:0] bytes_q,total_q,read_left_q,aw_left_q;
  logic [31:0] read_issued_q,read_returned_q,written_q,write_acks_q;
  logic [3:0] pending_b_q,read_pending_q,outstanding_limit_q;
  logic [8:0] burst_limit_q,read_beat_q,read_length;
  logic read_length_ready,read_length_valid;
  logic [8:0] w_index_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  logic read_req_valid,read_req_ready,read_valid,read_ready;
  logic [DATA_W-1:0] read_data;
  logic [2:0] read_status;
  logic read_master_idle;
  logic read_address_valid,read_address_ready;
  logic [56:0] read_address_head;
  logic data_valid,data_ready,input_ready;
  logic [DATA_W-1:0] data_head;
  logic header_ready,header_valid;
  logic [8:0] header_beats,read_burst,write_burst;
  logic b_addr_ready,b_addr_valid;
  logic [47:0] b_addr;
  wire accept=task_valid_i && task_ready_o;
  wire read_request_fire=read_req_valid && read_req_ready;
  wire l1_read_fire=l1_read_req_valid_o && l1_read_req_ready_i;
  wire source_valid=src_l1_q ? l1_read_rsp_valid_i : read_valid;
  wire source_fire=active_q && source_valid && input_ready;
  wire [2:0] source_status=src_l1_q ? l1_read_rsp_status_i : read_status;
  wire source_error=src_l1_q ? source_status>=NPU_L1_ECC_UNCORRECT : source_status!=NPU_MEM_OK;
  wire aw_fire=m_axi_awvalid_o && m_axi_awready_i;
  wire w_fire=m_axi_wvalid_o && m_axi_wready_i;
  wire b_fire=m_axi_bvalid_i && m_axi_bready_o;
  wire l1_write_fire=l1_write_req_valid_o && l1_write_req_ready_i;
  wire sink_fire=dst_l1_q ? l1_write_fire : w_fire;
  wire l1_ack=l1_write_rsp_valid_i && l1_write_rsp_ready_o;
  wire read_finish=source_fire && !src_l1_q && read_length_valid && read_beat_q+1==read_length;
  wire [48:0] src_end={1'b0,src_addr_i}+49'(byte_count_i);
  wire [48:0] dst_end={1'b0,dst_addr_i}+49'(byte_count_i);
  // DDR 读取以整拍发出，权限检查覆盖尾拍所有实际读取字节。
  wire [48:0] physical_src_end={1'b0,src_addr_i}+
    (((49'(byte_count_i)+49'(BYTES-1))>>SHIFT)<<SHIFT);
  wire source_fits=src_l1_i ? src_end<=49'(L1_BYTES) :
    src_addr_i>=addr_base_i && physical_src_end!=0 &&
    physical_src_end-1<=49'(addr_limit_i) &&
    ((physical_src_end-1)>>AXI_ADDR_W)==0;
  wire destination_fits=dst_l1_i ? dst_end<=49'(L1_BYTES) :
    dst_addr_i>=addr_base_i && dst_end!=0 && dst_end-1<=49'(addr_limit_i) &&
    ((dst_end-1)>>AXI_ADDR_W)==0;
  wire bad_address=src_addr_i[SHIFT-1:0]!=0 || dst_addr_i[SHIFT-1:0]!=0 ||
    !source_fits || !destination_fits || src_end[48] || dst_end[48];
  wire overlap=src_l1_i==dst_l1_i && src_end>{1'b0,dst_addr_i} &&
    dst_end>{1'b0,src_addr_i};
  wire transfer_complete=read_returned_q==total_q && written_q==total_q &&
    (dst_l1_q ? write_acks_q==total_q : aw_left_q==0 && pending_b_q==0) &&
    !read_address_valid && read_master_idle;
  logic [BYTES-1:0] tail_strobe;
  always_comb begin
    read_burst=read_left_q>32'(burst_limit_q) ? burst_limit_q : 9'(read_left_q);
    if(13'(read_burst)>((13'd4096-{1'b0,read_cursor_q[11:0]})>>SHIFT))
      read_burst=9'((13'd4096-{1'b0,read_cursor_q[11:0]})>>SHIFT);
    write_burst=aw_left_q>32'(burst_limit_q) ? burst_limit_q : 9'(aw_left_q);
    if(13'(write_burst)>((13'd4096-{1'b0,write_cursor_q[11:0]})>>SHIFT))
      write_burst=9'((13'd4096-{1'b0,write_cursor_q[11:0]})>>SHIFT);
    tail_strobe='1;
    if(written_q+1==total_q && bytes_q[SHIFT-1:0]!=0)
      for(integer lane=0;lane<BYTES;lane++)tail_strobe[lane]=lane<integer'(bytes_q[SHIFT-1:0]);
  end
  assign task_ready_o=!active_q && !done_q;
  assign done_valid_o=done_q;
  assign done_status_o=status_q;
  assign done_fault_addr_o=fault_q;
  assign done_progress_o=status_q==NPU_STATUS_SUCCESS ? {32'd0,bytes_q} : 64'd0;
  assign read_req_valid=active_q && !src_l1_q && read_left_q!=0 &&
    read_length_ready && read_pending_q<outstanding_limit_q;
  assign read_ready=active_q && !src_l1_q && input_ready;
  assign l1_read_req_valid_o=active_q && src_l1_q && read_left_q!=0;
  assign l1_read_req_addr_o=read_cursor_q[20:0];
  assign l1_read_rsp_ready_o=active_q && src_l1_q && input_ready;
  npu_sync_fifo #(.WIDTH(DATA_W),.DEPTH(FIFO_DEPTH),.CUT_READY(1),.REGISTER_STORAGE(0),.BLOCK_RAM(1)) u_data(
    .clk_i,.reset_n,.clear_i(accept),.s_valid_i(active_q && source_valid),.s_ready_o(input_ready),
    .s_data_i(src_l1_q ? l1_read_rsp_data_i : read_data),
    .m_valid_o(data_valid),.m_ready_i(data_ready),.m_data_o(data_head),.empty_after_o());
  assign l1_write_req_valid_o=active_q && dst_l1_q && data_valid;
  assign l1_write_req_addr_o=21'(dst_q+(48'(written_q)<<SHIFT));
  assign l1_write_req_data_o=data_head;
  assign l1_write_req_strb_o=status_q==NPU_STATUS_SUCCESS ? tail_strobe : '0;
  assign l1_write_rsp_ready_o=active_q && dst_l1_q;
  assign data_ready=active_q && (dst_l1_q ? l1_write_req_ready_i : header_valid && m_axi_wready_i);
  assign m_axi_awid_o='0;
  assign m_axi_awaddr_o=write_cursor_q[AXI_ADDR_W-1:0];
  assign m_axi_awlen_o=8'(write_burst-1'b1);
  assign m_axi_awsize_o=3'(SHIFT);
  assign m_axi_awburst_o=2'b01;
  assign m_axi_awlock_o=0;
  assign m_axi_awcache_o=4'b0011;
  assign m_axi_awprot_o=0;
  assign m_axi_awqos_o=0;
  assign m_axi_awvalid_o=active_q && !dst_l1_q && aw_left_q!=0 &&
    header_ready && b_addr_ready && pending_b_q<outstanding_limit_q;
  assign m_axi_wdata_o=data_head;
  assign m_axi_wstrb_o=status_q==NPU_STATUS_SUCCESS ? tail_strobe : '0;
  assign m_axi_wlast_o=w_index_q+1==header_beats;
  assign m_axi_wvalid_o=active_q && !dst_l1_q && header_valid && data_valid;
  assign m_axi_bready_o=active_q && !dst_l1_q && b_addr_valid;
  npu_sync_fifo #(.WIDTH(9),.DEPTH(8),.CUT_READY(1),.REGISTER_STORAGE(1)) u_write_lengths(
    .clk_i,.reset_n,.clear_i(accept),.s_valid_i(aw_fire),.s_ready_o(header_ready),.s_data_i(write_burst),
    .m_valid_o(header_valid),.m_ready_i(w_fire && m_axi_wlast_o),.m_data_o(header_beats),.empty_after_o());
  npu_sync_fifo #(.WIDTH(48),.DEPTH(8),.CUT_READY(1),.REGISTER_STORAGE(1)) u_write_response_addresses(
    .clk_i,.reset_n,.clear_i(accept),.s_valid_i(aw_fire),.s_ready_o(b_addr_ready),.s_data_i(write_cursor_q),
    .m_valid_o(b_addr_valid),.m_ready_i(b_fire),.m_data_o(b_addr),.empty_after_o());
  // 返回拍按请求顺序退休，以每段最后一拍归还动态 outstanding 信用。
  npu_sync_fifo #(.WIDTH(9),.DEPTH(8),.CUT_READY(1),.REGISTER_STORAGE(1)) u_read_lengths(
    .clk_i,.reset_n,.clear_i(accept),.s_valid_i(read_request_fire),
    .s_ready_o(read_length_ready),.s_data_i(read_burst),
    .m_valid_o(read_length_valid),.m_ready_i(read_finish),.m_data_o(read_length),.empty_after_o());
  // 截断 burst 选择→MIF 地址权限比较→cursor 使能的反馈路径。队列接收时
  // 同时保留长度标签和 outstanding 信用；两个寄存器项支持持续每拍准入。
  // 地址及长度一起保存，cursor 前进后仍向 MIF 保持原请求，反压不能改写它。
  npu_sync_fifo #(.WIDTH(57),.DEPTH(2),.CUT_READY(1),.REGISTER_STORAGE(1)) u_read_addresses(
    .clk_i,.reset_n,.clear_i(accept),.s_valid_i(read_req_valid),.s_ready_o(read_req_ready),
    .s_data_i({read_cursor_q,read_burst}),
    .m_valid_o(read_address_valid),.m_ready_i(read_address_ready),
    .m_data_o(read_address_head),.empty_after_o());
  npu_axi_mif_master #(.AXI_ADDR_W(AXI_ADDR_W),.AXI_ID_W(AXI_ID_W),
    .DATA_W(DATA_W),.READ_OUTSTANDING(READ_OUTSTANDING)) u_read_master(
    .clk_i,.reset_n,.req_valid_i(read_address_valid),.req_ready_o(read_address_ready),
    .req_write_i(1'b0),.req_addr_i(read_address_head[56:9]),.req_wdata_i({DATA_W{1'b0}}),
    .req_wstrb_i({BYTES{1'b0}}),.req_burst_len_i(8'(read_address_head[8:0]-1'b1)),
    .rsp_valid_o(read_valid),.rsp_ready_i(read_ready),.rsp_rdata_o(read_data),.rsp_status_o(read_status),
    .addr_base_i,.addr_limit_i,
    .m_axi_awid_o(),.m_axi_awaddr_o(),.m_axi_awlen_o(),.m_axi_awsize_o(),.m_axi_awburst_o(),
    .m_axi_awlock_o(),.m_axi_awcache_o(),.m_axi_awprot_o(),.m_axi_awqos_o(),
    .m_axi_awvalid_o(),.m_axi_awready_i(1'b0),.m_axi_wdata_o(),.m_axi_wstrb_o(),
    .m_axi_wlast_o(),.m_axi_wvalid_o(),.m_axi_wready_i(1'b0),
    .m_axi_bid_i({AXI_ID_W{1'b0}}),.m_axi_bresp_i(2'd0),.m_axi_bvalid_i(1'b0),.m_axi_bready_o(),
    .m_axi_arid_o,.m_axi_araddr_o,.m_axi_arlen_o,.m_axi_arsize_o,.m_axi_arburst_o,
    .m_axi_arlock_o,.m_axi_arcache_o,.m_axi_arprot_o,.m_axi_arqos_o,.m_axi_arvalid_o,
    .m_axi_arready_i,.m_axi_rid_i,.m_axi_rdata_i,.m_axi_rresp_i,.m_axi_rlast_i,
    .m_axi_rvalid_i,.m_axi_rready_o,.error_clear_i(accept),.error_valid_o(),
    .error_addr_o(),.error_status_o(),.mif_idle_o(read_master_idle));
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      active_q<=0;done_q<=0;src_l1_q<=0;dst_l1_q<=0;
      src_q<=0;dst_q<=0;read_cursor_q<=0;write_cursor_q<=0;
      bytes_q<=0;total_q<=0;read_left_q<=0;aw_left_q<=0;
      read_issued_q<=0;read_returned_q<=0;written_q<=0;write_acks_q<=0;
      pending_b_q<=0;read_pending_q<=0;read_beat_q<=0;outstanding_limit_q<=1;burst_limit_q<=1;
      w_index_q<=0;status_q<=NPU_STATUS_SUCCESS;fault_q<=0;
    end else begin
      if(done_q && done_ready_i)done_q<=0;
      if(accept)begin
        src_l1_q<=src_l1_i;dst_l1_q<=dst_l1_i;src_q<=src_addr_i;dst_q<=dst_addr_i;
        read_cursor_q<=src_addr_i;write_cursor_q<=dst_addr_i;bytes_q<=byte_count_i;
        total_q<=32'((33'(byte_count_i)+33'(BYTES-1))>>SHIFT);
        read_left_q<=32'((33'(byte_count_i)+33'(BYTES-1))>>SHIFT);
        aw_left_q<=32'((33'(byte_count_i)+33'(BYTES-1))>>SHIFT);
        read_issued_q<=0;read_returned_q<=0;written_q<=0;write_acks_q<=0;
        pending_b_q<=0;read_pending_q<=0;read_beat_q<=0;
        outstanding_limit_q<=max_outstanding_i==0 ? 4'd1 :
          max_outstanding_i>5'(MAX_PENDING) ? 4'(MAX_PENDING) : 4'(max_outstanding_i);
        burst_limit_q<=max_burst_beats_i==0 ? 9'd1 :
          max_burst_beats_i>256 ? 9'd256 : max_burst_beats_i;
        w_index_q<=0;fault_q<=0;status_q<=NPU_STATUS_SUCCESS;
        if(byte_count_i==0 || bad_address || overlap)begin
          active_q<=0;done_q<=1;
          status_q<=byte_count_i==0 ? NPU_STATUS_BAD_SHAPE :
            overlap ? NPU_STATUS_ADDR_OVERLAP : NPU_STATUS_ADDR_FAULT;
          fault_q<=bad_address && (!source_fits || src_end[48] ||
            src_addr_i[SHIFT-1:0]!=0) ? src_addr_i : dst_addr_i;
        end else active_q<=1;
      end else if(active_q)begin
        if(read_request_fire || l1_read_fire)begin
          read_cursor_q<=read_cursor_q+(48'(src_l1_q ? 9'd1 : read_burst)<<SHIFT);
          read_left_q<=read_left_q-32'(src_l1_q ? 9'd1 : read_burst);
          read_issued_q<=read_issued_q+32'(src_l1_q ? 9'd1 : read_burst);
        end
        if(source_fire)read_returned_q<=read_returned_q+1'b1;
        if(aw_fire)begin
          write_cursor_q<=write_cursor_q+(48'(write_burst)<<SHIFT);
          aw_left_q<=aw_left_q-32'(write_burst);
        end
        if(source_fire && !src_l1_q)read_beat_q<=read_finish ? 9'd0 : read_beat_q+1'b1;
        case({read_request_fire,read_finish})
          2'b10:read_pending_q<=read_pending_q+1'b1;
          2'b01:read_pending_q<=read_pending_q-1'b1;
          default:begin end
        endcase
        case({aw_fire,b_fire})
          2'b10:pending_b_q<=pending_b_q+1'b1;
          2'b01:pending_b_q<=pending_b_q-1'b1;
          default:begin end
        endcase
        if(w_fire)w_index_q<=m_axi_wlast_o ? 9'd0 : w_index_q+1'b1;
        if(sink_fire)written_q<=written_q+1'b1;
        if(l1_ack)write_acks_q<=write_acks_q+1'b1;
        if(status_q==NPU_STATUS_SUCCESS)begin
          if(source_fire && source_error)begin
            status_q<=!src_l1_q ? npu_mem_to_task_status(source_status) :
              source_status==NPU_L1_ECC_UNCORRECT ? NPU_STATUS_L1_ECC_UNCORRECTABLE :
              source_status==NPU_L1_ADDR_FAULT ? NPU_STATUS_ADDR_FAULT : NPU_STATUS_BAD_DESC;
            fault_q<=src_q+(48'(read_returned_q)<<SHIFT);
          end else if((b_fire && (m_axi_bresp_i[1] || m_axi_bid_i!=0)) ||
                       (l1_ack && l1_write_rsp_status_i>=NPU_L1_ECC_UNCORRECT))begin
            status_q<=b_fire ? (m_axi_bresp_i==2'b11 ? NPU_STATUS_BUS_DECERR : NPU_STATUS_BUS_SLVERR) :
              l1_write_rsp_status_i==NPU_L1_ECC_UNCORRECT ? NPU_STATUS_L1_ECC_UNCORRECTABLE :
              l1_write_rsp_status_i==NPU_L1_ADDR_FAULT ? NPU_STATUS_ADDR_FAULT : NPU_STATUS_BAD_DESC;
            fault_q<=dst_l1_q ? dst_q+(48'(write_acks_q)<<SHIFT) : b_addr;
          end
        end
        if(transfer_complete)begin active_q<=0;done_q<=1;end
      end
    end
  end
endmodule
