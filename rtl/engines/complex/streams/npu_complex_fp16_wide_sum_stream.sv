// FP16 输入的精确宽整数归约；每拍接收四元素，FINAL 仅执行一次 FP32 RNE。
module npu_complex_fp16_wide_sum_stream (
  input logic clk_i, reset_n, clear_i,
  input logic task_valid_i, desc_valid_i,
  output logic task_ready_o,
  input logic [20:0] src_base_i, dst_base_i, src_row_stride_i, dst_row_stride_i,
  input logic [8:0] length_i,
  input logic [5:0] rows_i,
  input logic [2:0] slice_role_i,
  output logic done_valid_o,
  input logic done_ready_i,
  output logic [7:0] done_status_o,
  output logic [47:0] done_fault_addr_o,
  output logic [63:0] done_progress_o,
  output logic write_intent_o,
  output logic [20:0] write_intent_addr_o,
  output logic l1_req_valid_o,
  input logic l1_req_ready_i,
  output logic l1_req_write_o,
  output logic [20:0] l1_req_addr_o,
  output logic [63:0] l1_req_wdata_o,
  output logic [7:0] l1_req_wstrb_o,
  input logic l1_rsp_valid_i,
  output logic l1_rsp_ready_o,
  input logic [63:0] l1_rsp_rdata_i,
  input logic [2:0] l1_rsp_status_i
);
  import npu_engine_pkg::*;
  typedef enum logic [3:0] {IDLE,ROW_START,SCAN,DRAIN,RESULT,WRITE_REQ,WRITE_WAIT,DONE} state_t;
  state_t state_q;
  // 与 L1 端口保持同宽，源、目的和跨行递增均覆盖完整 2 MiB。
  logic [20:0] src_q,dst_q,src_stride_q,dst_stride_q;
  logic [8:0] length_q;
  logic [5:0] rows_q,row_q;
  logic [6:0] beats_q,issued_q;
  logic [2:0] role_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  logic [5:0] progress_q;
  // 跨片只保存精确整数及特殊值标志，不保存已舍入的 FP32 和。
  logic slice_active_q;
  logic [12:0] slice_count_q;
  logic signed [52:0] slice_sum_q;
  logic [2:0] slice_special_q;
  logic [31:0] result_q;
  // 首个读错误到达时，已保持 valid 的读请求仍须握手，再一并排空。
  logic pending_read_q;
  logic tag_ready,tag_valid,tag_pop,tag_empty_after;
  logic [5:0] tag_index;
  wire start=task_valid_i&&task_ready_o;
  wire count_valid=slice_role_i==0||{1'b0,slice_count_q}+{5'd0,length_i}<=4096;
  wire sequence_valid=(slice_role_i==0&&!slice_active_q)||
      (slice_role_i==1&&rows_i==1&&{1'b0,slice_count_q}+{5'd0,length_i}<=4096)||
      (slice_role_i==2&&rows_i==1&&slice_active_q&&{1'b0,slice_count_q}+{5'd0,length_i}<=4096);
  wire response_fire=l1_rsp_valid_i&&l1_rsp_ready_o;
  wire read_error=state_q==SCAN&&response_fire&&l1_rsp_status_i!=0;
  wire issue=(state_q==SCAN&&issued_q<beats_q&&tag_ready)||
      (state_q==DRAIN&&pending_read_q);
  wire read_fire=issue&&l1_req_ready_i;
  wire [8:0] element_base={1'b0,tag_index,2'b00};
  wire last_response={1'b0,tag_index}+7'd1==beats_q;
  logic [3:0] keep;
  always_comb begin
    for(int lane=0;lane<4;lane++) keep[lane]=element_base+9'(lane)<length_q;
  end
  // 明确同步BRAM，避免LUTRAM到同slice读寄存器的过短保持路径；读延迟不变。
  npu_sync_fifo #(.WIDTH(6),.DEPTH(8),.BLOCK_RAM(1'b1)) u_read_tags (
    .clk_i,.reset_n,.clear_i(clear_i||start||state_q==ROW_START),
    .s_valid_i(read_fire),.s_ready_o(tag_ready),.s_data_i(issued_q[5:0]),
    .m_valid_o(tag_valid),.m_ready_i(tag_pop),.m_data_o(tag_index),.empty_after_o(tag_empty_after)
  );
  assign tag_pop=response_fire&&(state_q==SCAN||state_q==DRAIN);
  logic sum_valid;
  logic signed [52:0] exact_sum;
  logic [2:0] exact_special;
  logic [31:0] rounded_sum;
  npu_fp16_wide_sum_datapath u_sum (
    .clk_i,.reset_n,.clear_i(clear_i||start),.row_start_i(state_q==ROW_START),
    .initial_sum_i(slice_active_q&&role_q!=0?slice_sum_q:53'sd0),
    .initial_special_i(slice_active_q&&role_q!=0?slice_special_q:3'd0),
    .s_valid_i(state_q==SCAN&&response_fire&&l1_rsp_status_i==0),
    .s_last_i(last_response),.s_data_i(l1_rsp_rdata_i),.s_keep_i(keep),
    .m_valid_o(sum_valid),.m_sum_o(exact_sum),.m_special_o(exact_special),.m_fp32_o(rounded_sum)
  );
  assign task_ready_o=state_q==IDLE;
  assign done_valid_o=state_q==DONE;
  assign done_status_o=status_q;
  assign done_fault_addr_o=fault_q;
  assign done_progress_o={58'd0,progress_q};
  assign l1_req_valid_o=issue||state_q==WRITE_REQ;
  assign l1_req_write_o=state_q==WRITE_REQ;
  assign l1_req_addr_o=state_q==WRITE_REQ?dst_q:src_q+{10'd0,issued_q,3'b000};
  assign l1_req_wdata_o={32'd0,result_q};
  assign l1_req_wstrb_o=state_q==WRITE_REQ?8'h0f:8'd0;
  assign l1_rsp_ready_o=((state_q==SCAN||state_q==DRAIN)&&tag_valid)||state_q==WRITE_WAIT;
  assign write_intent_o=state_q==WRITE_REQ;
  assign write_intent_addr_o=dst_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) begin
      state_q<=IDLE; slice_active_q<=0; slice_count_q<=0; slice_sum_q<=0; slice_special_q<=0;
      src_q<=0;dst_q<=0;src_stride_q<=0;dst_stride_q<=0;length_q<=0;rows_q<=0;row_q<=0;
      beats_q<=0;issued_q<=0;role_q<=0;status_q<=0;fault_q<=0;progress_q<=0;result_q<=0;pending_read_q<=0;
    end else if(clear_i) begin
      state_q<=IDLE;slice_active_q<=0;slice_count_q<=0;slice_sum_q<=0;slice_special_q<=0;pending_read_q<=0;
    end else if(start) begin
      state_q<=desc_valid_i&&sequence_valid?ROW_START:DONE;
      status_q<=!desc_valid_i?NPU_STATUS_BAD_DESC:
          !count_valid?NPU_STATUS_BAD_SHAPE:sequence_valid?NPU_STATUS_SUCCESS:NPU_STATUS_BAD_DESC;
      src_q<=src_base_i;dst_q<=dst_base_i;src_stride_q<=src_row_stride_i;dst_stride_q<=dst_row_stride_i;
      length_q<=length_i;rows_q<=rows_i;row_q<=0;beats_q<=7'((length_i+9'd3)>>2);issued_q<=0;
      role_q<=slice_role_i;progress_q<=0;fault_q<=0;pending_read_q<=0;
      if(!desc_valid_i||!sequence_valid) begin slice_active_q<=0;slice_count_q<=0;end
    end else begin
      case(state_q)
        IDLE: begin end
        ROW_START: begin issued_q<=0;state_q<=SCAN;end
        SCAN: begin
          if(read_fire) issued_q<=issued_q+1'b1;
          if(read_error) begin
            status_q<=memory_status_to_task(l1_rsp_status_i);
            fault_q<={27'd0,src_q+{12'd0,tag_index,3'b000}};
            slice_active_q<=0;slice_count_q<=0;
            pending_read_q<=issue&&!l1_req_ready_i;
            state_q<=tag_empty_after&&!(issue&&!l1_req_ready_i)?DONE:DRAIN;
          end else if(response_fire&&last_response) state_q<=RESULT;
        end
        DRAIN: begin
          if(read_fire) begin pending_read_q<=0;issued_q<=issued_q+1'b1;end
          if(!pending_read_q&&(!tag_valid||tag_empty_after)) state_q<=DONE;
        end
        RESULT: if(sum_valid) begin
          result_q<=rounded_sum;
          if(role_q==1) begin
            slice_sum_q<=exact_sum;slice_special_q<=exact_special;
            slice_active_q<=1;slice_count_q<=slice_count_q+{4'd0,length_q};state_q<=DONE;
          end else state_q<=WRITE_REQ;
        end
        WRITE_REQ: if(l1_req_ready_i) state_q<=WRITE_WAIT;
        WRITE_WAIT: if(response_fire) begin
          if(l1_rsp_status_i!=0) begin
            status_q<=memory_status_to_task(l1_rsp_status_i);fault_q<={27'd0,dst_q};
            slice_active_q<=0;slice_count_q<=0;state_q<=DONE;
          end else begin
            progress_q<=progress_q+1'b1;
            if(role_q==2) begin slice_active_q<=0;slice_count_q<=0;state_q<=DONE;end
            else if(row_q+1'b1==rows_q) state_q<=DONE;
            else begin row_q<=row_q+1'b1;src_q<=src_q+src_stride_q;dst_q<=dst_q+dst_stride_q;state_q<=ROW_START;end
          end
        end
        DONE: if(done_ready_i) state_q<=IDLE;
        default: state_q<=DONE;
      endcase
    end
  end
endmodule
