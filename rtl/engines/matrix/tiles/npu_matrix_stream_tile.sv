// 通用连续 group 部分和组件；尚未接入整核指令，不代表整核已有该峰值。
module npu_matrix_stream_tile #(
  parameter int unsigned ROWS=8,COLUMNS=16,TAG_WIDTH=16
)(
  input wire clk_i,reset_n,clear_i,
  input wire [1:0] dtype_i,input wire w4a8_i,
  input wire s_valid_i,output wire s_ready_o,
  input wire s_first_i,s_last_i,input wire [TAG_WIDTH-1:0] s_tag_i,
  input wire [ROWS*64-1:0] s_a_i,input wire [COLUMNS*32-1:0] s_b_i,
  output wire m_valid_o,input wire m_ready_i,
  output wire [COLUMNS*48-1:0] m_partial_o,
  output wire [TAG_WIDTH-1:0] m_tag_o,output wire [$clog2(ROWS+1)-1:0] m_row_o,
  output wire m_last_o,output wire physical_step_o
);
  // 指令期间 dtype/w4a8 保持不变；clear 丢弃输入、完成标记与上下文使用权。
  // A 为每行八个 INT8，B 为每列八个 packed INT4，均复用较宽模式端口。
  typedef struct packed {
    logic first,last;
    logic [TAG_WIDTH-1:0] tag;
    logic [ROWS*64-1:0] a;
    logic [COLUMNS*32-1:0] b;
  } packet_t;
  initial begin
    if (ROWS < 1 || COLUMNS < 1 || TAG_WIDTH < 1)
      $fatal(1,"stream tile dimensions and tag width must be positive");
  end
  packet_t input_head;
  logic input_valid,input_ready,input_fifo_ready;
  // 两拍同步释放复位；启动前不接收输入，避免各行仍在复位时丢数据。
  logic [1:0] startup_q;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n) startup_q<='0;
    else startup_q<={startup_q[0],1'b1};
  logic [1:0] compute_context_q;
  logic [3:0] context_busy_q;
  logic end_valid_q;
`ifndef SYNTHESIS
  logic group_open_q;
`endif
  logic [1:0] end_context_q,result_context;
  logic [TAG_WIDTH-1:0] context_tag_q [4];
  logic result_valid,result_ready,end_ready;
  logic [$clog2(ROWS+1)-1:0] output_row_q;
  logic [47:0] results [ROWS][COLUMNS];
  logic [COLUMNS*48-1:0] m_partial_comb;
  assign m_partial_o = m_partial_comb;
  wire fire=input_valid && input_ready;
  wire retire=m_valid_o && m_ready_i && m_last_o;
  assign input_ready=startup_q[1] && !clear_i &&
      (!input_head.first || !context_busy_q[compute_context_q]);
  assign s_ready_o=input_fifo_ready && startup_q[1] && !clear_i;
  assign physical_step_o=fire;
  assign m_valid_o=result_valid && !clear_i;
  assign m_tag_o=context_tag_q[result_context];
  assign m_row_o=output_row_q;
  assign m_last_o=output_row_q==ROWS-1;
  assign result_ready=m_ready_i && m_last_o && !clear_i;
  npu_sync_fifo #(.WIDTH($bits(packet_t)),.DEPTH(2),.CUT_READY(1),.REGISTER_STORAGE(1)) u_inputs(
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
    .s_valid_i(s_valid_i && startup_q[1] && !clear_i),.s_ready_o(input_fifo_ready),
    .s_data_i({s_first_i,s_last_i,s_tag_i,s_a_i,s_b_i}),
    .m_valid_o(input_valid),.m_ready_i(input_ready),.m_data_o(input_head),.empty_after_o());
  // 四个累加 context 的信用覆盖计算、最后产品寄存和逐行结果输出。
  npu_sync_fifo #(.WIDTH(2),.DEPTH(4),.CUT_READY(1),.REGISTER_STORAGE(1)) u_results(
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
    .s_valid_i(end_valid_q),.s_ready_o(end_ready),.s_data_i(end_context_q),
    .m_valid_o(result_valid),.m_ready_i(result_ready),.m_data_o(result_context),.empty_after_o());
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      compute_context_q<=0;context_busy_q<=0;
`ifndef SYNTHESIS
      group_open_q<=0;
`endif
      end_valid_q<=0;end_context_q<=0;output_row_q<=0;
    end else if(clear_i)begin
      compute_context_q<=0;context_busy_q<=0;
`ifndef SYNTHESIS
      group_open_q<=0;
`endif
      end_valid_q<=0;end_context_q<=0;output_row_q<=0;
    end else begin
      end_valid_q<=fire && input_head.last;
      if(fire && input_head.last)begin
        end_context_q<=compute_context_q;
        compute_context_q<=compute_context_q+1'b1;
      end
      if(retire)context_busy_q[result_context]<=0;
      if(fire && input_head.first)context_busy_q[compute_context_q]<=1;
`ifndef SYNTHESIS
      if(fire)group_open_q<=!input_head.last;
`endif
      if(m_valid_o && m_ready_i)output_row_q<=m_last_o ? '0 : output_row_q+1'b1;
    end
  end
  always_ff @(posedge clk_i)
    if(fire && input_head.first)context_tag_q[compute_context_q]<=input_head.tag;
  for(genvar row=0;row<ROWS;row++)begin:g_row
    // 每行保存模式和 clear，替代外部控制直驱全部 PE 的产品及累加写使能。
    // 保留这些少量副本，避免综合合并后重新形成全阵列高扇出控制网。
    logic [1:0] reset_release_q;
    logic [1:0] dtype_q;
    logic w4a8_q,clear_q;
    always_ff @(posedge clk_i or negedge reset_n)
      if(!reset_n) reset_release_q<='0;
      else reset_release_q<={reset_release_q[0],1'b1};
    always_ff @(posedge clk_i)begin
      dtype_q<=dtype_i;
      w4a8_q<=w4a8_i;
      clear_q<=clear_i;
    end
    for(genvar column=0;column<COLUMNS;column++)begin:g_column
      npu_matrix_outer_pe #(.PIPELINED_PRODUCT(1),.ACCUM_CONTEXTS(4),.STREAM_GROUP_INIT(1)) u_pe(
        .clk_i(clk_i),.reset_n(reset_release_q[1]),.accum_clear_i(clear_q),.accum_load_i(1'b0),
        .accum_control_context_i(compute_context_q),.accum_read_context_i(result_context),
        .accum_read_alt_context_i(2'd0),.accum_read_third_context_i(2'd0),.accum_read_fourth_context_i(2'd0),
        .accum_load_value_i(48'd0),.output_shift_i(1'b0),.output_shift_value_i(48'd0),
        .step_valid_i(fire),.step_first_i(input_head.first),.dtype_i(dtype_q),.w4a8_i(w4a8_q),.w6a8_i(1'b0),
        .operand_a_i(input_head.a[row*64+:64]),.operand_b_i(input_head.b[column*32+:32]),
        .accum_o(results[row][column]),.accum_alt_o(),.accum_third_o(),.accum_fourth_o(),.pipeline_pending_o());
    end
  end
  always_comb begin
    m_partial_comb='0;
    for(integer row=0;row<ROWS;row++)
      if(output_row_q==row)
        for(integer column=0;column<COLUMNS;column++)
          m_partial_comb[column*48+:48]=results[row][column];
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && !clear_i)begin
    if(fire && input_head.first==group_open_q)$fatal(1,"invalid group boundary");
    if(end_valid_q && !end_ready)$fatal(1,"context completion overflow");
  end
`endif
endmodule
