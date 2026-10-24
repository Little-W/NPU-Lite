// 统一PE组：传统16列命令使用plane0，split-K/多行命令使用全部plane。
// 两种模式复用同一批乘法器与累加context，不能同时接收；切换前必须排空。
module npu_matrix_parallel_pe_bank #(
  parameter int unsigned PLANES=8,COLUMNS=16,TAG_WIDTH=12,
  localparam int unsigned PE_COUNT=PLANES*COLUMNS
)(
  input logic clk_i,reset_n,clear_i,operand_clear_i,parallel_mode_i,
  input logic [1:0] dtype_i,input logic w4a8_i,w6a8_i,
  input logic legacy_valid_i,output logic legacy_ready_o,
  input logic [3:0] legacy_context_i,legacy_read_context_i,
  input logic [COLUMNS-1:0] legacy_mask_i,
  input logic [COLUMNS*64-1:0] legacy_a_i,
  input logic [COLUMNS*32-1:0] legacy_b_i,
  input logic seed_valid_i,input logic [3:0] seed_context_i,
  input logic [COLUMNS-1:0] seed_mask_i,
  input logic [COLUMNS*48-1:0] seed_data_i,
  output logic [COLUMNS*48-1:0] legacy_result_o,
  input logic s_valid_i,output logic s_ready_o,
  input logic s_first_i,s_last_i,input logic [TAG_WIDTH-1:0] s_tag_i,
  input logic [PLANES-1:0] s_plane_mask_i,
  input logic [COLUMNS-1:0] s_column_mask_i,
  input logic [PLANES*64-1:0] s_a_i,
  input logic [PLANES*COLUMNS*32-1:0] s_b_i,
  output logic m_valid_o,input logic m_ready_i,
  output logic [PLANES*COLUMNS*48-1:0] m_partial_o,
  output logic [TAG_WIDTH-1:0] m_tag_o,
  output logic pipeline_pending_o,physical_step_o,
  output logic [$clog2(PE_COUNT+1)-1:0] active_pe_count_o
);
  (* ASYNC_REG="TRUE" *) logic [1:0] startup_q;
  logic [1:0] compute_context_q,result_context,end_context_q;
  logic [3:0] context_busy_q;
  logic group_open_q,end_valid_q,result_valid,result_ready;
  logic [TAG_WIDTH-1:0] context_tag_q[4];
  logic [PE_COUNT-1:0] context_mask_q[4];
  wire available=!context_busy_q[compute_context_q];
  wire accept_parallel=s_valid_i && s_ready_o;
  wire accept_legacy=legacy_valid_i && legacy_ready_o;
  logic input_valid_q,input_parallel_q,input_first_q,input_last_q;
  logic [3:0] input_context_q;
  logic [PE_COUNT-1:0] input_enable_q;
  // 流式PE不物理清零全部载荷；传统clear语义用每context/列的有效代际恢复。
  // 首次未seed的传统乘加在退休处覆盖旧值，显式seed则保留原48-bit起始值。
  logic [COLUMNS-1:0] legacy_initialized_q[16];
  logic [COLUMNS-1:0] input_legacy_first_q;
  logic [PLANES*COLUMNS*64-1:0] input_a_q;
  logic [PLANES*COLUMNS*32-1:0] input_b_q;
  wire issue_parallel=input_valid_q && input_parallel_q;
  wire seed=seed_valid_i && !parallel_mode_i && !pipeline_pending_o;
  wire [PE_COUNT-1:0] pe_pending;
  wire result_queue_ready;
  assign legacy_ready_o=startup_q[1] && !clear_i && !operand_clear_i && !parallel_mode_i && !seed_valid_i;
  assign s_ready_o=startup_q[1] && !clear_i && !operand_clear_i && parallel_mode_i &&
      (!s_first_i || available);
  assign m_valid_o=result_valid && parallel_mode_i && !clear_i;
  assign result_ready=m_ready_i && parallel_mode_i && !clear_i;
  assign m_tag_o=context_tag_q[result_context];
  assign physical_step_o=input_valid_q && !clear_i;
  assign active_pe_count_o=enabled_count;
  logic [$clog2(PE_COUNT+1)-1:0] enabled_count;
  always_comb begin
    enabled_count=0;
    for(integer c=0;c<PE_COUNT;c++)
      if(!clear_i && input_valid_q && input_enable_q[c])enabled_count=enabled_count+1'b1;
  end
  // 包含FIFO结果/已占context，不允许旧模式的未退休结果跨模式。
  assign pipeline_pending_o=input_valid_q || (|pe_pending) || end_valid_q ||
      (|context_busy_q);
  npu_sync_fifo #(.WIDTH(2),.DEPTH(4),.CUT_READY(1),.REGISTER_STORAGE(1)) u_results(
    .clk_i,.reset_n,.clear_i,.s_valid_i(end_valid_q),.s_ready_o(result_queue_ready),
    .s_data_i(end_context_q),.m_valid_o(result_valid),.m_ready_i(result_ready),
    .m_data_o(result_context),.empty_after_o());
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      startup_q<=0;compute_context_q<=0;context_busy_q<=0;group_open_q<=0;
      input_valid_q<=0;end_valid_q<=0;end_context_q<=0;
      for(integer c=0;c<16;c++)legacy_initialized_q[c]<=0;
    end else begin
      startup_q<={startup_q[0],1'b1};
      if(clear_i)begin
        compute_context_q<=0;context_busy_q<=0;group_open_q<=0;
        input_valid_q<=0;end_valid_q<=0;
        for(integer c=0;c<16;c++)legacy_initialized_q[c]<=0;
      end else begin
        input_valid_q<=!operand_clear_i && (accept_parallel || accept_legacy);
        end_valid_q<=issue_parallel && input_last_q;
        if(issue_parallel && input_last_q)end_context_q<=input_context_q[1:0];
        if(m_valid_o && m_ready_i)context_busy_q[result_context]<=0;
        if(accept_parallel)begin
          if(s_first_i)context_busy_q[compute_context_q]<=1;
          if(s_last_i)compute_context_q<=compute_context_q+1'b1;
          group_open_q<=!s_last_i;
        end
        if(seed)
          legacy_initialized_q[seed_context_i]<=legacy_initialized_q[seed_context_i] | seed_mask_i;
        if(accept_legacy && (dtype_i==npu_engine_pkg::NPU_DTYPE_INT8 || dtype_i==npu_engine_pkg::NPU_DTYPE_INT16))
          legacy_initialized_q[legacy_context_i]<=legacy_initialized_q[legacy_context_i] | legacy_mask_i;
      end
    end
  end
  always_ff @(posedge clk_i)begin
    if(accept_parallel)begin
      input_parallel_q<=1;input_first_q<=s_first_i;input_last_q<=s_last_i;
      input_context_q<={2'b00,compute_context_q};
      for(integer p=0;p<PLANES;p++)
        for(integer c=0;c<COLUMNS;c++)begin
          input_a_q[(p*COLUMNS+c)*64+:64]<=s_a_i[p*64+:64];
          input_enable_q[p*COLUMNS+c]<=s_plane_mask_i[p] && s_column_mask_i[c];
          if(s_first_i)context_mask_q[compute_context_q][p*COLUMNS+c]<=s_plane_mask_i[p] && s_column_mask_i[c];
        end
      input_b_q<=s_b_i;
      if(s_first_i)context_tag_q[compute_context_q]<=s_tag_i;
    end else if(accept_legacy)begin
      input_parallel_q<=0;input_first_q<=0;input_last_q<=0;
      input_context_q<=legacy_context_i;
      input_legacy_first_q<=~legacy_initialized_q[legacy_context_i];
      input_enable_q<={{(PE_COUNT-COLUMNS){1'b0}},legacy_mask_i};
      input_a_q[0+:COLUMNS*64]<=legacy_a_i;
      input_b_q[0+:COLUMNS*32]<=legacy_b_i;
    end
  end
  for(genvar p=0;p<PLANES;p++)begin:g_plane
    (* ASYNC_REG="TRUE",DONT_TOUCH="TRUE" *) logic [1:0] reset_release_q;
    (* DONT_TOUCH="TRUE" *) logic [1:0] dtype_q;
    (* DONT_TOUCH="TRUE" *) logic w4_q,w6_q,clear_q;
    always_ff @(posedge clk_i or negedge reset_n)
      if(!reset_n)reset_release_q<=0;
      else reset_release_q<={reset_release_q[0],1'b1};
    always_ff @(posedge clk_i)begin
      dtype_q<=dtype_i;w4_q<=w4a8_i;w6_q<=w6a8_i;clear_q<=clear_i;
    end
    for(genvar c=0;c<COLUMNS;c++)begin:g_column
      wire [47:0] value;
      wire enable=input_valid_q && input_enable_q[p*COLUMNS+c];
      npu_matrix_outer_pe #(.PIPELINED_PRODUCT(1),.ACCUM_CONTEXTS(16),.STREAM_GROUP_INIT(1)) u_pe(
        .clk_i,.reset_n(reset_release_q[1]),.accum_clear_i(clear_q),
        .accum_load_i(seed && p==0 && seed_mask_i[c]),
        .accum_control_context_i(seed ? seed_context_i : input_context_q),
        .accum_read_context_i(parallel_mode_i ? {2'b00,result_context} : legacy_read_context_i),
        .accum_read_alt_context_i(4'd0),.accum_read_third_context_i(4'd0),.accum_read_fourth_context_i(4'd0),
        .accum_load_value_i(seed_data_i[c*48+:48]),.output_shift_i(1'b0),.output_shift_value_i(48'd0),
        .step_valid_i(enable),.step_first_i(input_parallel_q ? input_first_q : input_legacy_first_q[c]),
        .dtype_i(dtype_q),.w4a8_i(w4_q),.w6a8_i(w6_q),
        .operand_a_i(input_a_q[(p*COLUMNS+c)*64+:64]),
        .operand_b_i(input_b_q[(p*COLUMNS+c)*32+:32]),
        .accum_o(value),.accum_alt_o(),.accum_third_o(),.accum_fourth_o(),
        .pipeline_pending_o(pe_pending[p*COLUMNS+c]));
      assign m_partial_o[(p*COLUMNS+c)*48+:48]=context_mask_q[result_context][p*COLUMNS+c] ? value : 48'd0;
      if(p==0)assign legacy_result_o[c*48+:48]=legacy_initialized_q[legacy_read_context_i][c] ? value : 48'd0;
    end
  end
`ifndef SYNTHESIS
  initial if(PLANES<1 || COLUMNS<1 || COLUMNS>16 || TAG_WIDTH<1)
    $fatal(1,"invalid shared parallel PE dimensions");
  always_ff @(posedge clk_i)if(reset_n && !clear_i)begin
    if(accept_parallel && s_first_i==group_open_q)$fatal(1,"invalid parallel group boundary");
    if(end_valid_q && !result_queue_ready)$fatal(1,"parallel result context overflow");
    if(seed_valid_i && pipeline_pending_o)$fatal(1,"matrix seed overtook pending arithmetic");
    if(input_valid_q && input_parallel_q && !parallel_mode_i)$fatal(1,"matrix mode changed in flight");
  end
`endif
endmodule
