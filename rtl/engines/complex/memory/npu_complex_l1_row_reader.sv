// 连续行读取：有界多在途、按接受顺序返回；错误后仍排空本行，禁止残留响应跨任务。
// 只处理字节范围，不解释算子、浮点格式或模型位置；下游负责解包与转换。
module npu_complex_l1_row_reader #(
  parameter int unsigned ADDR_WIDTH = 21,
  parameter int unsigned DATA_BYTES = 8,
  parameter int unsigned MAX_OUTSTANDING = 8,
  parameter int unsigned BYTE_COUNT_WIDTH = 9,
  parameter int unsigned MAX_BYTES = 256,
  parameter bit STOP_ON_FAULT = 1'b0
)(
  input logic clk_i, reset_n,
  input logic start_valid_i,
  output logic start_ready_o,
  input logic [ADDR_WIDTH-1:0] base_i,
  input logic [BYTE_COUNT_WIDTH-1:0] byte_count_i,
  output logic req_valid_o,
  input logic req_ready_i,
  output logic [ADDR_WIDTH-1:0] req_addr_o,
  input logic rsp_valid_i,
  output logic rsp_ready_o,
  input logic [2:0] rsp_status_i,
  output logic beat_valid_o,
  input logic beat_ready_i,
  output logic [$clog2(DATA_BYTES)-1:0] beat_byte_offset_o,
  output logic [BYTE_COUNT_WIDTH-1:0] beat_row_byte_index_o,
  output logic done_valid_o,
  input logic done_ready_i,
  output logic [2:0] done_status_o,
  output logic [ADDR_WIDTH-1:0] done_fault_addr_o
);
  localparam int OFFSET_BITS=$clog2(DATA_BYTES);
  localparam int COUNT_WIDTH=$clog2((MAX_BYTES+2*DATA_BYTES-2)/DATA_BYTES+1);
  logic active_q, done_q,held_request_q;
  logic [COUNT_WIDTH-1:0] issued_q, retired_q, total_q;
  logic [OFFSET_BITS-1:0] byte_offset_q;
  logic [2:0] status_q;
  logic [BYTE_COUNT_WIDTH-1:0] byte_index_q;
  localparam int PENDING_WIDTH=$clog2(MAX_OUTSTANDING+1);
  logic [PENDING_WIDTH-1:0] pending_q;
  logic [ADDR_WIDTH-1:0] request_addr_q, response_addr_q, fault_addr_q;
  wire [COUNT_WIDTH-1:0] pending = issued_q-retired_q; // 仅用于非综合一致性断言
  wire start = start_valid_i && start_ready_o;
  wire issue = req_valid_o && req_ready_i;
  wire retire = beat_valid_o && beat_ready_i;
  wire [ADDR_WIDTH:0] range_end = {1'b0,base_i} + (ADDR_WIDTH+1)'(byte_count_i);
  wire range_overflow = range_end[ADDR_WIDTH] && |range_end[ADDR_WIDTH-1:0];

  assign start_ready_o = !active_q && !done_q;
  // 故障后不再发新请求；已呈现而受反压的请求必须保持，接受后再排空。
  assign req_valid_o = active_q && issued_q<total_q && pending_q<PENDING_WIDTH'(MAX_OUTSTANDING) &&
      (!STOP_ON_FAULT || status_q==0 || held_request_q);
  assign req_addr_o = request_addr_q;
  assign beat_valid_o = active_q && pending_q!=0 && rsp_valid_i;
  assign rsp_ready_o = active_q && pending_q!=0 && beat_ready_i;
  // 返回游标随真正退休的beat递增，输出不再穿过retired计数减法或首拍选择。
  assign beat_byte_offset_o = byte_offset_q;
  assign beat_row_byte_index_o = byte_index_q;
  assign done_valid_o = done_q;
  assign done_status_o = status_q;
  assign done_fault_addr_o = fault_addr_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) begin
      active_q<=0;done_q<=0;issued_q<=0;retired_q<=0;total_q<=0;held_request_q<=0;
      byte_offset_q<=0;byte_index_q<=0;pending_q<=0;status_q<=0;request_addr_q<=0;response_addr_q<=0;fault_addr_q<=0;
    end else begin
      if(done_q && done_ready_i)done_q<=0;
      held_request_q<=req_valid_o && !req_ready_i;
      if(start)begin
        // 首尾允许半拍对齐，整段必须处于地址空间内；默认上限256 byte。
        active_q<=byte_count_i!=0 && byte_count_i<=MAX_BYTES && !range_overflow;
        done_q<=byte_count_i==0 || byte_count_i>MAX_BYTES || range_overflow;
        status_q<=byte_count_i==0 || byte_count_i>MAX_BYTES || range_overflow ? 3'd1 : 3'd0;
        fault_addr_q<=base_i;
        byte_offset_q<=base_i[OFFSET_BITS-1:0];byte_index_q<=0;pending_q<=0;issued_q<=0;retired_q<=0;
        total_q<=COUNT_WIDTH'(((BYTE_COUNT_WIDTH+1)'(byte_count_i)+
            (BYTE_COUNT_WIDTH+1)'(base_i[OFFSET_BITS-1:0])+DATA_BYTES-1)>>OFFSET_BITS);
        request_addr_q<={base_i[ADDR_WIDTH-1:OFFSET_BITS],{OFFSET_BITS{1'b0}}};
        response_addr_q<={base_i[ADDR_WIDTH-1:OFFSET_BITS],{OFFSET_BITS{1'b0}}};
      end else begin
        // 单独的小位宽信用计数避免issued-retired减法进入valid/ready控制链。
        case({issue,retire})
          2'b10:pending_q<=pending_q+1'b1;
          2'b01:pending_q<=pending_q-1'b1;
          default:begin end
        endcase
        if(issue)begin issued_q<=issued_q+1'b1;request_addr_q<=request_addr_q+ADDR_WIDTH'(DATA_BYTES);end
        if(retire)begin
          byte_offset_q<=0;
          byte_index_q<=byte_offset_q!=0
            ? BYTE_COUNT_WIDTH'(DATA_BYTES)-BYTE_COUNT_WIDTH'(byte_offset_q) : byte_index_q+BYTE_COUNT_WIDTH'(DATA_BYTES);
          retired_q<=retired_q+1'b1;response_addr_q<=response_addr_q+ADDR_WIDTH'(DATA_BYTES);
          if(status_q==0 && rsp_status_i!=0)begin
            status_q<=rsp_status_i;fault_addr_q<=response_addr_q;
          end
          if(retired_q+1'b1==total_q || (STOP_ON_FAULT &&
              (status_q!=0 || rsp_status_i!=0) && issued_q==retired_q+1'b1 &&
              !issue && !held_request_q))begin active_q<=0;done_q<=1;end
        end
        if(STOP_ON_FAULT && active_q && status_q!=0 && issued_q==retired_q &&
            !held_request_q && !issue)begin active_q<=0;done_q<=1;end
      end
    end
  end
  initial begin
    if((DATA_BYTES!=8 && DATA_BYTES!=16) || ADDR_WIDTH<10 || MAX_OUTSTANDING<1 || MAX_OUTSTANDING>32 ||
        MAX_BYTES<1 || BYTE_COUNT_WIDTH<9 || BYTE_COUNT_WIDTH>ADDR_WIDTH)
      $fatal(1,"invalid row-reader address width or outstanding limit");
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i) if(reset_n)begin
    assert(retired_q<=issued_q && pending<=COUNT_WIDTH'(MAX_OUTSTANDING) &&
           pending==COUNT_WIDTH'(pending_q))
      else $fatal(1,"row-reader credit accounting failure");
    if(done_q)assert(!active_q && issued_q==retired_q)
      else $fatal(1,"row-reader completed before accepted reads drained");
  end
`endif
endmodule
