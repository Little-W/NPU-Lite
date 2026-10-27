// 单组W4A8取数与计算生命周期；只解释公开K128面板，不包含模型名称/层号。
// 参数化宽读口读取A128B与B1024B；八项信用隐藏bank返回延迟，错误后排空已经接受的事务。
module npu_matrix_parallel_group_feeder #(
  parameter int DATA_W=256,
  localparam int BYTES=DATA_W/8,
  localparam int A_BEATS=(128+BYTES-1)/BYTES,
  localparam int B_BEATS=1024/BYTES,
  localparam int TOTAL_BEATS=A_BEATS+B_BEATS,
  localparam int SUM_BYTES=BYTES<128 ? BYTES : 128,
  localparam int SUM_BITS=8+$clog2(SUM_BYTES)
) (
  input logic clk_i,reset_n,
  input logic task_valid_i,output logic task_ready_o,
  input logic [20:0] a_base_i,b_base_i,
  input logic [4:0] columns_i,input logic [11:0] tag_i,
  output logic active_o,array_clear_o,
  output npu_matrix_parallel_pkg::parallel_step_t array_o,
  input logic array_ready_i,
  input npu_matrix_parallel_pkg::parallel_result_t array_i,
  output logic array_result_ready_o,
  output logic done_valid_o,input logic done_ready_i,
  output logic [7:0] done_status_o,output logic [47:0] done_fault_addr_o,
  output logic [63:0] done_progress_o,
  output logic [16*32-1:0] result_o,
  output logic signed [31:0] activation_sum_o,
  output logic mem_req_valid_o,input logic mem_req_ready_i,
  output logic [20:0] mem_req_addr_o,
  output logic [DATA_W/64-1:0] mem_req_mask_o,
  input logic mem_rsp_valid_i,output logic mem_rsp_ready_o,
  input logic [DATA_W-1:0] mem_rsp_data_i,input logic [2:0] mem_rsp_status_i
);
  import npu_engine_pkg::*;
  typedef enum logic [2:0] {IDLE,READ,PACKET,COMPUTE,DRAIN,DONE} state_t;
  state_t state_q;
  logic [20:0] a_base_q,b_base_q;
  logic [4:0] columns_q;
  logic [11:0] tag_q;
  logic [5:0] issued_q,received_q;
  logic [3:0] pending_q;
  logic stop_q,held_q,half_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  wire start=task_valid_i && task_ready_o;
  wire issue=mem_req_valid_o && mem_req_ready_i;
  wire receive=mem_rsp_valid_i && mem_rsp_ready_o;
    // 新布局整plane一次写入；等写入退休后再读，避免同址BRAM读写歧义。
  wire packet_request=state_q==PACKET && !stop_q;
  wire [21:0] a_end={1'b0,a_base_i}+22'd128;
  wire [21:0] b_end={1'b0,b_base_i}+22'd1024;
  wire bad_a=a_base_i[2:0]!=0 || a_end>22'h200000;
  wire bad_b=b_base_i[2:0]!=0 || b_end>22'h200000;
  wire [20:0] response_addr=received_q<6'(A_BEATS) ? a_base_q+21'(received_q*BYTES) :
      b_base_q+21'((int'(received_q)-A_BEATS)*BYTES);
  wire beat_sum_valid;
  wire signed [SUM_BITS-1:0] beat_sum;
  logic signed [15:0] activation_sum_q;
  logic [2:0] activation_sum_beats_q;
  // 复用A有效字节计算affine校正，屏蔽宽口未使用字节，消除第二次L1扫描。
  npu_signed_byte_sum_pipeline #(.BYTES(SUM_BYTES)) u_activation_sum(
    .clk_i,.reset_n,.clear_i(start),
    .s_valid_i(receive && received_q<6'(A_BEATS) && mem_rsp_status_i==0 && !stop_q),
    .s_data_i(mem_rsp_data_i[SUM_BYTES*8-1:0]),.m_valid_o(beat_sum_valid),.m_sum_o(beat_sum));
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)begin activation_sum_q<=0;activation_sum_beats_q<=0;end
    else if(start)begin activation_sum_q<=0;activation_sum_beats_q<=0;end
    else if(beat_sum_valid)begin
      activation_sum_q<=activation_sum_q+16'(beat_sum);
      activation_sum_beats_q<=activation_sum_beats_q+1'b1;
    end
  assign activation_sum_o=32'(activation_sum_q);
  wire buffer_ready;
  wire [1:0] buffer_loaded;
  logic reduced_valid;
  logic reduce_ready;
  logic [767:0] reduced_data;
  logic [11:0] reduced_tag;
  assign task_ready_o=state_q==IDLE;
  assign active_o=state_q!=IDLE;
  assign array_clear_o=start;
  assign done_valid_o=state_q==DONE;
  assign done_status_o=status_q;
  assign done_fault_addr_o=fault_q;
  assign done_progress_o=status_q==NPU_STATUS_SUCCESS ? {59'd0,columns_q} : 64'd0;
  // L1响应为已注册事务；同拍返回一项时可立即复用信用，容量仍为八项。
  // 请求被反压后，returned信用已在pending中扣除，地址/valid仍保持至接受。
  // 错误响应也须退休；stop/held继续负责停止新事务并排空已公布的请求。
  assign mem_req_valid_o=(state_q==READ || state_q==DRAIN) && issued_q<6'(TOTAL_BEATS) &&
      (pending_q<8 || receive) && (!stop_q || held_q);
  assign mem_req_addr_o=issued_q<6'(A_BEATS) ? a_base_q+21'(issued_q*BYTES) :
      b_base_q+21'((int'(issued_q)-A_BEATS)*BYTES);
  assign mem_rsp_ready_o=(state_q==READ || state_q==DRAIN) && pending_q!=0;
  for(genvar lane=0;lane<DATA_W/64;lane++)
    assign mem_req_mask_o[lane]=issued_q>=6'(A_BEATS) || (int'(issued_q)*BYTES+lane*8)<128;
  npu_matrix_parallel_group_buffer #(.DATA_W(DATA_W)) u_buffer(
    .clk_i,.reset_n,.clear_i(start),
    .load_valid_i(receive && mem_rsp_status_i==0 && !stop_q),
    .load_weights_i(received_q>=6'(A_BEATS)),.load_context_i(1'b0),
    .load_index_i(received_q<6'(A_BEATS) ? received_q[4:0] : 5'(int'(received_q)-A_BEATS)),
    .load_data_i(mem_rsp_data_i),.loaded_o(buffer_loaded),
    .packet_valid_i(packet_request),.packet_ready_o(buffer_ready),
    .packet_context_i(1'b0),.packet_half_i(half_q),.packet_tag_i(tag_q),
    .packet_columns_i(16'hffff>>(16-columns_q)),
    .packet_o(array_o),.packet_ready_i(array_ready_i));
  assign array_result_ready_o=state_q==COMPUTE && reduce_ready;
  npu_matrix_plane_reduce_pipeline u_reduce(
    .clk_i,.reset_n,.clear_i(start),
    .s_valid_i(array_i.valid && state_q==COMPUTE),.s_ready_o(reduce_ready),
    .s_data_i(array_i.partials),.s_tag_i(array_i.tag),
    .m_valid_o(reduced_valid),.m_ready_i(state_q==COMPUTE && activation_sum_beats_q==3'(A_BEATS)),
    .m_data_o(reduced_data),.m_tag_o(reduced_tag));
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      state_q<=IDLE;issued_q<=0;received_q<=0;pending_q<=0;
      stop_q<=0;held_q<=0;half_q<=0;status_q<=0;fault_q<=0;
      a_base_q<=0;b_base_q<=0;columns_q<=0;tag_q<=0;result_o<=0;
    end else if(start)begin
      a_base_q<=a_base_i;b_base_q<=b_base_i;columns_q<=columns_i;tag_q<=tag_i;
      issued_q<=0;received_q<=0;pending_q<=0;stop_q<=0;held_q<=0;half_q<=0;
      status_q<=NPU_STATUS_SUCCESS;fault_q<=0;result_o<=0;
      if(columns_i==0 || columns_i>16)begin state_q<=DONE;status_q<=NPU_STATUS_BAD_SHAPE;end
      else if(bad_a || bad_b)begin
        state_q<=DONE;status_q<=NPU_STATUS_ADDR_FAULT;
        fault_q<=bad_a ? {27'd0,a_base_i} : {27'd0,b_base_i};
      end else state_q<=READ;
    end else begin
      held_q<=mem_req_valid_o && !mem_req_ready_i;
      case({issue,receive})
        2'b10:pending_q<=pending_q+1'b1;
        2'b01:pending_q<=pending_q-1'b1;
        default:begin end
      endcase
      if(issue)issued_q<=issued_q+1'b1;
      if(receive)begin
        received_q<=received_q+1'b1;
        if(!stop_q && mem_rsp_status_i!=0)begin
          stop_q<=1;status_q<=memory_status_to_task(mem_rsp_status_i);
          fault_q<={27'd0,response_addr};state_q<=DRAIN;
        end else if(!stop_q && received_q==6'(TOTAL_BEATS-1))state_q<=PACKET;
      end
      // 两个half由同一个完整plane缓存连续发射；错误仍排空已接受的读事务。
      if(packet_request && buffer_ready)begin
        half_q<=1;
        if(half_q)state_q<=COMPUTE;
      end
      if(state_q==COMPUTE && reduced_valid && activation_sum_beats_q==3'(A_BEATS))begin
        for(integer c=0;c<16;c++)result_o[c*32+:32]<=reduced_data[c*48+:32];
        state_q<=DONE;
      end
      if(state_q==DRAIN && pending_q==0 && !held_q && !mem_req_valid_o)state_q<=DONE;
      if(state_q==DONE && done_ready_i)state_q<=IDLE;
    end
  end
`ifndef SYNTHESIS
  logic was_blocked_q;
  logic [20:0] held_addr_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)was_blocked_q<=0;
    else begin
      if(was_blocked_q)assert(mem_req_valid_o && mem_req_addr_o==held_addr_q)
        else $fatal(1,"parallel matrix read changed under backpressure");
      was_blocked_q<=mem_req_valid_o && !mem_req_ready_i;
      held_addr_q<=mem_req_addr_o;
      if(state_q==COMPUTE && reduced_valid && activation_sum_beats_q==3'(A_BEATS))begin
      assert(activation_sum_beats_q==3'(A_BEATS))else $fatal(1,"parallel group did not retire all activation sums");
        assert(reduced_tag==tag_q)else $fatal(1,"parallel result crossed a task");
        for(integer c=0;c<16;c++)
          assert(reduced_data[c*48+32+:16]=={16{reduced_data[c*48+31]}})
            else $fatal(1,"K128 W4A8 partial exceeded signed INT32");
      end
      assert(pending_q<=8 && received_q<=issued_q)else $fatal(1,"parallel read credit corruption");
    end
`endif
endmodule
