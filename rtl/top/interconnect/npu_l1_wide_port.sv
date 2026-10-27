// 兼容宽口按64-bit lane拆分请求；连续Matrix宽读优先走原生bank口以减少通用互连。
// 每条 lane 独立排队，返回仅按同组顺序合并，允许多组请求覆盖 L1 延迟。
module npu_l1_wide_port #(
  parameter int unsigned DATA_W=256,
  parameter bit READ_MASK_ENABLE=1'b0,
  parameter int unsigned L1_BYTES=2*1024*1024,
  parameter int unsigned RESPONSE_DEPTH=8,
  localparam int unsigned LANES=DATA_W/64,
  localparam int unsigned BYTES=DATA_W/8
)(
  input logic clk_i,reset_n,
  input logic req_valid_i,output logic req_ready_o,
  input logic req_write_i,input logic [20:0] req_addr_i,
  input logic [LANES-1:0] req_read_mask_i,
  input logic [DATA_W-1:0] req_wdata_i,input logic [BYTES-1:0] req_wstrb_i,
  output logic rsp_valid_o,input logic rsp_ready_i,
  output logic [DATA_W-1:0] rsp_rdata_o,output logic [2:0] rsp_status_o,
  output logic [LANES-1:0] lane_req_valid_o,input logic [LANES-1:0] lane_req_ready_i,
  output logic [LANES-1:0] lane_req_write_o,
  output logic [LANES*21-1:0] lane_req_addr_o,
  output logic [LANES*64-1:0] lane_req_wdata_o,
  output logic [LANES*8-1:0] lane_req_wstrb_o,
  input logic [LANES-1:0] lane_rsp_valid_i,output logic [LANES-1:0] lane_rsp_ready_o,
  input logic [LANES*64-1:0] lane_rsp_rdata_i,
  input logic [LANES*3-1:0] lane_rsp_status_i,
  output logic idle_o
);
  import npu_rtl_pkg::*;
  typedef struct packed {
    logic active;
    logic write;
    logic [20:0] addr;
    logic [63:0] data;
    logic [7:0] strobe;
  } lane_request_t;
  logic [LANES-1:0] input_ready,output_valid;
  logic [66:0] output_data[LANES];
  localparam int COUNT_W=$clog2(RESPONSE_DEPTH+16);
  logic [COUNT_W-1:0] outstanding_q;
  // 越界或非 word 对齐时，给所有 lane 注入 L1 自身会拒绝的非对齐地址，
  // 避免高位进位被截断后写到 L1 头部；仍通过同一有序响应队列返回错误。
  logic bad_address;
  always_comb begin
    bad_address=req_addr_i[2:0]!=0;
    for(integer lane=0;lane<LANES;lane++)
      if(req_write_i || !READ_MASK_ENABLE || req_read_mask_i[lane])
        bad_address |= {1'b0,req_addr_i}+22'(lane*8+8)>22'(L1_BYTES);
  end
  wire accept=req_valid_i && req_ready_o;
  assign req_ready_o=&input_ready;
  assign rsp_valid_o=&output_valid;
  assign idle_o=outstanding_q==0;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)outstanding_q<='0;
    else case({accept,rsp_valid_o && rsp_ready_i})
      2'b10:outstanding_q<=outstanding_q+1'b1;
      2'b01:outstanding_q<=outstanding_q-1'b1;
      default:begin end
    endcase
  initial begin
    if(DATA_W<64 || DATA_W>4096 || (DATA_W&(DATA_W-1))!=0)
      $fatal(1,"L1 DATA_W must be a power of two in [64,4096]");
  end
  for(genvar lane=0;lane<LANES;lane++)begin:g_lane
    lane_request_t head;
    logic request_valid,request_ready,response_ready;
    logic [COUNT_W-1:0] pending_q;
    wire real_issue=lane_req_valid_o[lane] && lane_req_ready_i[lane];
    wire real_return=lane_rsp_valid_i[lane] && lane_rsp_ready_o[lane];
    // 无效lane仍保留一个有序令牌，但不访问RAM。等待较早的真实返回进入FIFO后
    // 才注入零响应，防止部分宽度请求越过上一拍宽请求，或读取L1边界之外。
    wire synthetic=request_valid && !head.active && pending_q==0;
    assign lane_req_valid_o[lane]=request_valid && head.active;
    assign request_ready=head.active ? lane_req_ready_i[lane] :
        response_ready && pending_q==0;
    assign lane_rsp_ready_o[lane]=response_ready && !synthetic;
    always_ff @(posedge clk_i or negedge reset_n)
      if(!reset_n)pending_q<=0;
      else case({real_issue,real_return})
        2'b10:pending_q<=pending_q+1'b1;
        2'b01:pending_q<=pending_q-1'b1;
        default:begin end
      endcase
    npu_sync_fifo #(.WIDTH($bits(lane_request_t)),.DEPTH(2),
      .CUT_READY(1),.REGISTER_STORAGE(1)) u_request(
      .clk_i,.reset_n,.clear_i(1'b0),
      .s_valid_i(accept),.s_ready_o(input_ready[lane]),
      .s_data_i({req_write_i || !READ_MASK_ENABLE || req_read_mask_i[lane],
                   req_write_i,bad_address ? 21'd1 : req_addr_i+21'(lane*8),
                   req_wdata_i[lane*64+:64],req_wstrb_i[lane*8+:8]}),
      .m_valid_o(request_valid),.m_ready_i(request_ready),
      .m_data_o(head),.empty_after_o());
    assign lane_req_write_o[lane]=head.write;
    assign lane_req_addr_o[lane*21+:21]=head.addr;
    assign lane_req_wdata_o[lane*64+:64]=head.data;
    assign lane_req_wstrb_o[lane*8+:8]=head.strobe;
    npu_sync_fifo #(.WIDTH(67),.DEPTH(RESPONSE_DEPTH),
      .CUT_READY(1),.REGISTER_STORAGE(1)) u_response(
      .clk_i,.reset_n,.clear_i(1'b0),
      .s_valid_i(lane_rsp_valid_i[lane] || synthetic),.s_ready_o(response_ready),
      .s_data_i(synthetic ? 67'd0 : {lane_rsp_status_i[lane*3+:3],lane_rsp_rdata_i[lane*64+:64]}),
      .m_valid_o(output_valid[lane]),.m_ready_i(rsp_valid_o && rsp_ready_i),
      .m_data_o(output_data[lane]),.empty_after_o());
    assign rsp_rdata_o[lane*64+:64]=output_data[lane][63:0];
  end
  always_comb begin
    rsp_status_o=NPU_L1_OK;
    for(integer lane=0;lane<LANES;lane++)
      if(output_data[lane][66:64]>rsp_status_o)
        rsp_status_o=output_data[lane][66:64];
  end
endmodule
