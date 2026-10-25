// 通用M/N/K宽阵列控制器：不含独立MAC，所有计算经外部统一PE组完成。
// 每次缓存最多16个K向量步，按M分配1/2/4/8行，其余plane分担K；B跨行复用。
module npu_matrix_parallel_tile_engine (
  input logic clk_i,reset_n,input logic task_valid_i,output logic task_ready_o,
  input logic [7:0] opcode_i,input logic [2047:0] desc_i,input logic [11:0] tag_i,
  input logic result_only_i,w4_only_i,output logic eligible_o,active_o,array_clear_o,
  output logic [1:0] dtype_o,output logic w4_o,compact_c_o,
  output npu_matrix_parallel_pkg::parallel_step_t array_o,input logic array_ready_i,
  input npu_matrix_parallel_pkg::parallel_result_t array_i,output logic array_result_ready_o,
  output logic mem_req_valid_o,input logic mem_req_ready_i,output logic [20:0] mem_req_addr_o,
  input logic mem_rsp_valid_i,output logic mem_rsp_ready_o,input logic [255:0] mem_rsp_data_i,
  input logic [2:0] mem_rsp_status_i,
  output logic write_valid_o,write_write_o,input logic write_ready_i,output logic [20:0] write_base_o,
  output logic [2:0] write_pair_o,output logic [1023:0] write_data_o,
  input logic write_rsp_valid_i,output logic write_rsp_ready_o,input logic [2:0] write_rsp_status_i,
  input logic [1023:0] write_rsp_data_i,
  output logic [511:0] raw_result_o,
  output logic done_valid_o,input logic done_ready_i,output logic [7:0] done_status_o,
  output logic [47:0] done_fault_o,output logic [63:0] done_progress_o
);
  import npu_engine_pkg::*;
  typedef enum logic [4:0] {IDLE,LOAD_A,LOAD_B,PACKET,WAIT_RESULT,MERGE,
      OUT_EVEN,OUT_ODD,OUT_CAPTURE,OUT_REQUEST,OUT_WAIT,DRAIN,DONE,SEED_REQ,SEED_WAIT,SEED_LO,SEED_HI} state_t;
  state_t state_q;
  logic [4:0] dec_rows,dec_columns,rows_q,columns_q;
  logic [12:0] dec_k,dec_groups,k_q,groups_q,base_q;
  logic [1:0] dec_dtype,dtype_q,row_log2_q;
  logic dec_w4,dec_compact_a,dec_compact_c,dec_accumulate,w4_q,compact_a_q,compact_c_q,accumulate_q;
  logic [1023:0] seed_q;
  logic [8:0] dec_stride,a_stride_q;
  logic [2:0] dec_beats,a_beats_q;
  logic [20:0] a_base_q,b_base_q,c_base_q;
  logic [11:0] tag_q;
  logic [7:0] status_q;
  logic [47:0] fault_q;
  logic weights_q,issued_all_q,stop_q,held_q,row_block_q;
  logic [3:0] request_group_q,response_group_q,step_q;
  logic [1:0] request_beat_q,response_beat_q;
  logic [3:0] pending_q;
  logic [4:0] merge_read_q;
  logic merge_write_q;
  logic [3:0] merge_column_q;
  logic [2:0] output_pair_q;
  logic [47:0] even_q[16];
  logic [1023:0] output_data_q;
  wire [4:0] chunk_groups=groups_q-base_q>=16 ? 5'd16 : 5'(groups_q-base_q);
  wire [1:0] split_log2=2'd3-row_log2_q;
  wire [2:0] beats=weights_q ? (dtype_q==NPU_DTYPE_INT16 ? 3'd1 : 3'd2) : a_beats_q;
  wire start=task_valid_i && task_ready_o;
  wire issue=mem_req_valid_o && mem_req_ready_i;
  wire receive=mem_rsp_valid_i && mem_rsp_ready_o;
  wire last_response={1'b0,response_group_q}+5'd1==chunk_groups &&
      {1'b0,response_beat_q}+3'd1==beats;
  wire [12:0] request_index=base_q+13'(request_group_q);
  wire [12:0] response_index=base_q+13'(response_group_q);
  wire [21:0] request_offset=weights_q ?
      (22'(request_index)<<(dtype_q==NPU_DTYPE_INT16 ? 5 : 6)) : request_index*a_stride_q;
  wire [21:0] response_offset=weights_q ?
      (22'(response_index)<<(dtype_q==NPU_DTYPE_INT16 ? 5 : 6)) : response_index*a_stride_q;
  wire [21:0] response_address=(weights_q ? {1'b0,b_base_q} : {1'b0,a_base_q})+
      response_offset+({20'd0,response_beat_q}<<5);
  npu_matrix_parallel_tile_decode u_decode(
    .opcode_i,.desc_i,.result_only_i,.w4_only_i,.eligible_o,
    .rows_o(dec_rows),.columns_o(dec_columns),.k_o(dec_k),.dtype_o(dec_dtype),
    .w4_o(dec_w4),.compact_c_o(dec_compact_c),.compact_a_o(dec_compact_a),.accumulate_o(dec_accumulate),
    .a_stride_o(dec_stride),.a_beats_o(dec_beats),.groups_o(dec_groups));
  assign task_ready_o=state_q==IDLE;
  assign active_o=state_q!=IDLE;
  assign array_clear_o=start;
  // clear与命令接受同沿，配置必须使用此时的新descriptor，不得锁存前一任务精度。
  assign dtype_o=state_q==IDLE ? dec_dtype : dtype_q;
  assign w4_o=state_q==IDLE ? dec_w4 : w4_q;
  assign compact_c_o=compact_c_q;
  assign done_valid_o=state_q==DONE;assign done_status_o=status_q;
  assign done_fault_o=fault_q;
  assign done_progress_o=status_q==NPU_STATUS_SUCCESS ? 64'(rows_q)*64'(columns_q) : 64'd0;
  // 已注册L1响应当拍归还一项读信用，八项容量不变；A/B均保持原顺序及错误排空。
  assign mem_req_valid_o=(state_q==LOAD_A || state_q==LOAD_B || state_q==DRAIN) &&
      !issued_all_q && (pending_q<8 || receive) && (!stop_q || held_q);
  assign mem_req_addr_o=(weights_q ? b_base_q : a_base_q)+request_offset[20:0]+
      ({19'd0,request_beat_q}<<5);
  assign mem_rsp_ready_o=pending_q!=0 && (state_q==LOAD_A || state_q==LOAD_B || state_q==DRAIN);
  logic packet_ready,merge_ready,merged_valid;
  logic [8*16*48-1:0] merged_data;
  wire packet_request=state_q==PACKET && ({1'b0,step_q}<<split_log2)<chunk_groups;
  npu_matrix_parallel_tile_buffer u_buffer(
    .clk_i,.reset_n,.clear_i(start),.rows_i(rows_q),.columns_i(columns_q),.row_log2_i(row_log2_q),
    .dtype_i(dtype_q),.w4a8_i(w4_q),.compact_a_i(compact_a_q),
    .load_valid_i(receive && !stop_q && mem_rsp_status_i==0),.load_weights_i(weights_q),
    .load_group_i(response_group_q),.load_beat_i(response_beat_q),.load_data_i(mem_rsp_data_i),
    .packet_valid_i(packet_request),.packet_ready_o(packet_ready),.row_block_i(row_block_q),
    .step_i(step_q),.chunk_groups_i(chunk_groups),.chunk_base_i(base_q),.k_i(k_q),.tag_i(tag_q),
    .packet_o(array_o),.packet_ready_i(array_ready_i));
  npu_matrix_parallel_row_merge u_merge(
    .clk_i,.reset_n,.clear_i(start),.s_valid_i(array_i.valid && state_q==WAIT_RESULT),
    .s_ready_o(merge_ready),.row_log2_i(row_log2_q),.s_data_i(array_i.partials),
    .m_valid_o(merged_valid),.m_ready_i(state_q==MERGE && merge_write_q && merge_column_q==15),
    .m_data_o(merged_data));
  assign array_result_ready_o=state_q==WAIT_RESULT && merge_ready;
  wire merge_read=state_q==MERGE && merge_read_q<16;
  wire output_read=state_q==OUT_EVEN || state_q==OUT_ODD;
  wire [3:0] ram_column=merge_read ? merge_read_q[3:0] :
      {output_pair_q,state_q==OUT_ODD};
  wire [47:0] ram_data[16];
  for(genvar row=0;row<16;row++)begin:g_psum
    wire valid_row=row<rows_q;
    wire in_block=(row/8)==row_block_q && (row%8)<(1<<row_log2_q);
    wire [47:0] partial=merged_data[((row%8)*16+merge_column_q)*48+:48];
    wire [47:0] sum=(base_q==0 && !accumulate_q ? 48'd0 : ram_data[row])+partial;
    wire seed_write=state_q==SEED_LO || state_q==SEED_HI;
    wire [31:0] seed_word=state_q==SEED_LO ? seed_q[row*64+:32] : seed_q[row*64+32+:32];
    wire [47:0] seed_value={{16{seed_word[31]}},seed_word};
    npu_sync_sdp_ram #(.WIDTH(48),.DEPTH(16),.BLOCK_RAM(1)) u_ram(
      .clk_i,.write_valid_i(valid_row && (seed_write || (state_q==MERGE && merge_write_q && in_block))),
      .write_addr_i(seed_write ? {output_pair_q,state_q==SEED_HI} : merge_column_q),
      .write_data_i(seed_write ? seed_value : sum),
      .read_valid_i((merge_read && in_block) || output_read),.read_addr_i(ram_column),.read_data_o(ram_data[row]));
  end
  function automatic logic [31:0] clipped(input logic signed [47:0] value);
    if(value>48'sh00007fffffff)return 32'h7fffffff;
    if(value< -48'sh000080000000)return 32'h80000000;
    return value[31:0];
  endfunction
  assign write_valid_o=state_q==OUT_REQUEST || state_q==SEED_REQ;
  assign write_write_o=state_q==OUT_REQUEST;
  assign write_base_o=c_base_q;assign write_pair_o=output_pair_q;assign write_data_o=output_data_q;
  assign write_rsp_ready_o=state_q==OUT_WAIT || state_q==SEED_WAIT;
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      state_q<=IDLE;status_q<=0;fault_q<=0;weights_q<=0;issued_all_q<=0;stop_q<=0;held_q<=0;
      request_group_q<=0;response_group_q<=0;request_beat_q<=0;response_beat_q<=0;pending_q<=0;
      base_q<=0;step_q<=0;row_block_q<=0;merge_read_q<=0;merge_write_q<=0;merge_column_q<=0;
      output_pair_q<=0;rows_q<=0;columns_q<=0;k_q<=0;groups_q<=0;row_log2_q<=0;
      dtype_q<=NPU_DTYPE_INT8;w4_q<=0;accumulate_q<=0;compact_a_q<=0;compact_c_q<=0;a_stride_q<=0;a_beats_q<=0;
      a_base_q<=0;b_base_q<=0;c_base_q<=0;tag_q<=0;
    end else if(start)begin
      state_q<=eligible_o ? (dec_accumulate ? SEED_REQ : LOAD_A) : DONE;status_q<=eligible_o ? NPU_STATUS_SUCCESS : NPU_STATUS_BAD_DESC;
      fault_q<=0;rows_q<=dec_rows;columns_q<=dec_columns;k_q<=dec_k;groups_q<=dec_groups;
      row_log2_q<=dec_rows<=1 ? 0 : dec_rows<=2 ? 1 : dec_rows<=4 ? 2 : 3;
      dtype_q<=dec_dtype;w4_q<=dec_w4;accumulate_q<=dec_accumulate;compact_a_q<=dec_compact_a;compact_c_q<=dec_compact_c;
      a_stride_q<=dec_stride;a_beats_q<=dec_beats;
      a_base_q<=desc_i[64+:21];b_base_q<=desc_i[128+:21];c_base_q<=desc_i[256+:21];tag_q<=tag_i;
      base_q<=0;step_q<=0;row_block_q<=0;weights_q<=0;issued_all_q<=0;stop_q<=0;held_q<=0;
      request_group_q<=0;response_group_q<=0;request_beat_q<=0;response_beat_q<=0;pending_q<=0;
      merge_read_q<=0;merge_write_q<=0;merge_column_q<=0;output_pair_q<=0;
    end else begin
      held_q<=mem_req_valid_o && !mem_req_ready_i;
      merge_write_q<=merge_read;
      if(merge_read)begin merge_column_q<=merge_read_q[3:0];merge_read_q<=merge_read_q+1'b1;end
      case({issue,receive})
        2'b10:pending_q<=pending_q+1'b1;
        2'b01:pending_q<=pending_q-1'b1;
        default:begin end
      endcase
      if(issue)begin
        if({1'b0,request_beat_q}+3'd1==beats)begin
          request_beat_q<=0;request_group_q<=request_group_q+1'b1;
          if({1'b0,request_group_q}+5'd1==chunk_groups)issued_all_q<=1;
        end else request_beat_q<=request_beat_q+1'b1;
      end
      if(receive)begin
        if({1'b0,response_beat_q}+3'd1==beats)begin response_beat_q<=0;response_group_q<=response_group_q+1'b1;end
        else response_beat_q<=response_beat_q+1'b1;
        if(!stop_q && mem_rsp_status_i!=0)begin
          status_q<=memory_status_to_task(mem_rsp_status_i);fault_q<={26'd0,response_address};
          stop_q<=1;state_q<=DRAIN;
        end else if(!stop_q && last_response)begin
          request_group_q<=0;response_group_q<=0;request_beat_q<=0;response_beat_q<=0;issued_all_q<=0;
          if(!weights_q)begin weights_q<=1;state_q<=LOAD_B;end
          else begin state_q<=PACKET;step_q<=0;row_block_q<=0;end
        end
      end
      if(state_q==PACKET && packet_request && packet_ready)begin
        step_q<=step_q+1'b1;
        if((({1'b0,step_q}+5'd1)<<split_log2)>=chunk_groups)state_q<=WAIT_RESULT;
      end
      if(state_q==WAIT_RESULT && merged_valid)begin state_q<=MERGE;merge_read_q<=0;merge_write_q<=0;end
      if(state_q==MERGE && merge_write_q && merge_column_q==15)begin
        merge_write_q<=0;step_q<=0;
        if(!row_block_q && rows_q>8)begin row_block_q<=1;state_q<=PACKET;end
        else if(base_q+13'(chunk_groups)<groups_q)begin
          base_q<=base_q+13'(chunk_groups);weights_q<=0;row_block_q<=0;state_q<=LOAD_A;
        end else begin output_pair_q<=0;state_q<=OUT_EVEN;end
      end
      if(state_q==SEED_REQ && write_ready_i)state_q<=SEED_WAIT;
      if(state_q==SEED_WAIT && write_rsp_valid_i)begin
        if(write_rsp_status_i!=0)begin
          status_q<=memory_status_to_task(write_rsp_status_i);fault_q<={27'd0,c_base_q};state_q<=DONE;
        end else state_q<=SEED_LO;
      end
      if(state_q==SEED_LO)state_q<=SEED_HI;
      if(state_q==SEED_HI)begin
        if(output_pair_q==7)begin output_pair_q<=0;state_q<=LOAD_A;end
        else begin output_pair_q<=output_pair_q+1'b1;state_q<=SEED_REQ;end
      end
      if(state_q==OUT_EVEN)state_q<=OUT_ODD;
      if(state_q==OUT_ODD)state_q<=OUT_CAPTURE;
      if(state_q==OUT_CAPTURE)state_q<=OUT_REQUEST;
      if(state_q==OUT_REQUEST && write_ready_i)state_q<=OUT_WAIT;
      if(state_q==OUT_WAIT && write_rsp_valid_i)begin
        if(write_rsp_status_i!=0)begin
          status_q<=memory_status_to_task(write_rsp_status_i);fault_q<={27'd0,c_base_q};state_q<=DONE;
        end else if(output_pair_q==7)state_q<=DONE;
        else begin output_pair_q<=output_pair_q+1'b1;state_q<=OUT_EVEN;end
      end
      if(state_q==DRAIN && pending_q==0 && !held_q && !mem_req_valid_o)state_q<=DONE;
      if(state_q==DONE && done_ready_i)state_q<=IDLE;
    end
  end
  // 数据仅由有效状态消费，不要求异步清零。与控制复位分离，避免综合器推导冲突的set/reset。
  // CE与原控制块相同，C种子捕获、SDP RAM读延迟及输出握手时刻均保持不变。
  always_ff @(posedge clk_i)if(reset_n && !start)begin
    if(state_q==SEED_WAIT && write_rsp_valid_i && write_rsp_status_i==0)
      seed_q<=write_rsp_data_i;
    if(state_q==OUT_ODD)
      for(integer row=0;row<16;row++)even_q[row]<=ram_data[row];
    if(state_q==OUT_CAPTURE)begin
      for(integer row=0;row<16;row++)begin
        output_data_q[row*64+:32]<=row<rows_q && {output_pair_q,1'b0}<columns_q ? clipped($signed(even_q[row])) : 32'd0;
        output_data_q[row*64+32+:32]<=row<rows_q && {output_pair_q,1'b1}<columns_q ? clipped($signed(ram_data[row])) : 32'd0;
      end
      raw_result_o[output_pair_q*64+:64]<={ram_data[0][31:0],even_q[0][31:0]};
    end
  end
`ifndef SYNTHESIS
  logic held_before_q;logic [20:0] held_addr_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)held_before_q<=0;
    else begin
      if(held_before_q)assert(mem_req_valid_o && held_addr_q==mem_req_addr_o)
        else $fatal(1,"generic tile request changed under backpressure");
      held_before_q<=mem_req_valid_o && !mem_req_ready_i;held_addr_q<=mem_req_addr_o;
      if(array_i.valid && array_result_ready_o)assert(array_i.tag==tag_q)
        else $fatal(1,"generic tile PE result tag mismatch");
      assert(pending_q<=8)else $fatal(1,"generic tile memory credit overflow");
    end
`endif
endmodule
