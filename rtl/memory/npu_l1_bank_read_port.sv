`default_nettype none
// 连续宽读只保留一个请求队列和一份响应额度，不展开成每 lane 通用客户端。
// bank 端口为固定连线；读回经两段 barrel rotate 恢复软件可见的连续地址顺序。
module npu_l1_bank_read_port #(
  parameter int DATA_W=4096, BANKS=64, L1_BYTES=2*1024*1024,
  localparam int LANES=DATA_W/64, BANK_W=$clog2(BANKS),
  localparam int ROW_W=(L1_BYTES/(BANKS*8)<=1 ? 1 : $clog2(L1_BYTES/(BANKS*8))), SPLIT=(BANK_W+1)/2
)(
  input wire logic clk_i,reset_n,
  input wire logic req_valid_i,output logic req_ready_o,
  input wire logic [20:0] req_addr_i,input wire logic [LANES-1:0] req_mask_i,
  output logic rsp_valid_o,input wire logic rsp_ready_i,
  output logic [DATA_W-1:0] rsp_data_o,output logic [2:0] rsp_status_o,
  output logic issue_valid_o,input wire logic issue_ready_i,
  output logic [BANKS-1:0] bank_mask_o,
  output logic [BANK_W-1:0] bank_start_o,
  output logic [BANKS*ROW_W-1:0] bank_rows_o,
  input wire logic [BANKS*64-1:0] bank_data_i,
  output logic idle_o
);
  import npu_rtl_pkg::*;
  typedef struct packed {
    logic [BANKS-1:0] physical_mask;
    logic [LANES-1:0] logical_mask;
    logic [ROW_W-1:0] row;
    logic [BANK_W-1:0] start;
    logic [2:0] status;
  } request_t;
  typedef struct packed {
    logic [BANK_W-1:0] start;
    logic [LANES-1:0] mask;
    logic [2:0] status;
  } tag_t;
  request_t head;
  logic request_valid,request_ready,response_ready;
  logic [3:0] reserved_q;
  logic [2:0] valid_q;
  tag_t tag_q[3],rotate_tag_q;
  logic rotate_valid_q;
  logic [BANKS*64-1:0] rotate_data_q;
  logic [2:0] input_status;
  logic [BANKS-1:0] input_mask[0:BANK_W];
  wire [BANK_W-1:0] input_start=req_addr_i[3+:BANK_W];
  wire pop=rsp_valid_o && rsp_ready_i;
  wire issue=issue_valid_o && issue_ready_i;
  // 额度覆盖命令寄存器、两拍BRAM、旋转寄存器以及八项响应FIFO。
  // 消费当拍可直接归还额度，因此稳态不插入第九拍气泡。
  assign issue_valid_o=request_valid && (reserved_q<8 || pop);
  assign request_ready=issue_valid_o && issue_ready_i;
  assign idle_o=!request_valid && reserved_q==0 && !req_valid_i;
  always_comb begin
    input_status=NPU_L1_OK;
    for(integer lane=0;lane<LANES;lane++)
      if(req_mask_i[lane] && {1'b0,req_addr_i}+22'(8*lane+8)>22'(L1_BYTES))
        input_status=NPU_L1_ADDR_FAULT;
    if(req_addr_i[2:0]!=0)input_status=NPU_L1_PROTOCOL_ERROR;
  end
  assign input_mask[0]={{(BANKS-LANES){1'b0}},req_mask_i};
  for(genvar level=0;level<BANK_W;level++)begin:g_mask_rotate
    assign input_mask[level+1]=input_start[level]
      ? (input_mask[level] << (1<<level)) | (input_mask[level] >> (BANKS-(1<<level)))
      : input_mask[level];
  end
  npu_sync_fifo #(.WIDTH($bits(request_t)),.DEPTH(2),.CUT_READY(1),
      .REGISTER_STORAGE(1)) u_request(
    .clk_i,.reset_n,.clear_i(1'b0),.s_valid_i(req_valid_i),.s_ready_o(req_ready_o),
    .s_data_i({input_mask[BANK_W],req_mask_i,req_addr_i[3+BANK_W+:ROW_W],input_start,input_status}),
    .m_valid_o(request_valid),.m_ready_i(request_ready),.m_data_o(head),.empty_after_o());
  assign bank_mask_o=head.status==NPU_L1_OK ? head.physical_mask : '0;
  assign bank_start_o=head.start;
  for(genvar bank=0;bank<BANKS;bank++)begin:g_row
    if(bank==BANKS-1)
      assign bank_rows_o[bank*ROW_W+:ROW_W]=head.row;
    else
      assign bank_rows_o[bank*ROW_W+:ROW_W]=head.row+ROW_W'(BANK_W'(bank)<head.start);
  end
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin reserved_q<=0;valid_q<=0;rotate_valid_q<=0;end
    else begin
      valid_q<={valid_q[1:0],issue};
      rotate_valid_q<=valid_q[2];
      case({issue,pop})
        2'b10:reserved_q<=reserved_q+1'b1;
        2'b01:reserved_q<=reserved_q-1'b1;
        default:begin end
      endcase
    end
  end
  always_ff @(posedge clk_i)begin
    tag_q[0]<={head.start,head.logical_mask,head.status};
    tag_q[1]<=tag_q[0];tag_q[2]<=tag_q[1];
    rotate_tag_q<=tag_q[2];
  end
  // 64个bank的任意起点需要六级2:1选择；中间寄存以隔断长组合通路。
  for(genvar level=0;level<=BANK_W;level++)begin:g_rotate
    wire [BANKS*64-1:0] data;
    for(genvar bank=0;bank<BANKS;bank++)begin:g_bank
      if(level==0)assign data[bank*64+:64]=bank_data_i[bank*64+:64];
      else if(level<=SPLIT)
        assign data[bank*64+:64]=tag_q[2].start[level-1]
          ? g_rotate[level-1].data[((bank+(1<<(level-1)))%BANKS)*64+:64]
          : g_rotate[level-1].data[bank*64+:64];
      else if(level==SPLIT+1)
        assign data[bank*64+:64]=rotate_tag_q.start[level-1]
          ? rotate_data_q[((bank+(1<<(level-1)))%BANKS)*64+:64]
          : rotate_data_q[bank*64+:64];
      else
        assign data[bank*64+:64]=rotate_tag_q.start[level-1]
          ? g_rotate[level-1].data[((bank+(1<<(level-1)))%BANKS)*64+:64]
          : g_rotate[level-1].data[bank*64+:64];
    end
  end
  always_ff @(posedge clk_i)rotate_data_q<=g_rotate[SPLIT].data;
  logic [DATA_W-1:0] result_data;
  for(genvar lane=0;lane<LANES;lane++)begin:g_output
    assign result_data[lane*64+:64]=rotate_tag_q.status==NPU_L1_OK && rotate_tag_q.mask[lane]
      ? g_rotate[BANK_W].data[lane*64+:64] : 64'd0;
  end
  npu_sync_fifo #(.WIDTH(DATA_W+3),.DEPTH(8),.CUT_READY(1),.REGISTER_STORAGE(1)) u_response(
    .clk_i,.reset_n,.clear_i(1'b0),.s_valid_i(rotate_valid_q),.s_ready_o(response_ready),
    .s_data_i({rotate_tag_q.status,result_data}),
    .m_valid_o(rsp_valid_o),.m_ready_i(rsp_ready_i),.m_data_o({rsp_status_o,rsp_data_o}),.empty_after_o());
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n)begin
    assert(reserved_q<=8)else $fatal(1,"native L1 read credit overflow");
    if(rotate_valid_q)assert(response_ready)else $fatal(1,"native L1 return overflow");
  end
`endif
  initial if(LANES>BANKS || DATA_W<64 || DATA_W%64!=0 || BANKS<4 || (BANKS&(BANKS-1))!=0)
    $fatal(1,"native L1 read requires up to one word per physical bank");
endmodule

`default_nettype wire
