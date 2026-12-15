// 标量复合函数与连续 (score-max)->EXP 共用一条 EXP 流水。
// 连续请求按序退休；切换请求类型前排空原流，避免结果跨任务或跨操作串线。
module npu_complex_math_dispatch (
  input  wire        clk_i,           // 时钟
  input  wire        reset_n,         // 低有效异步复位
  input  wire        req_valid_i,     // 上游数学请求有效
  output wire        req_ready_o,     // 上游数学请求就绪
  input  wire [3:0]  operation_i,     // 数学操作码
  input  wire [31:0] operand0_i,      // 操作数 0
  input  wire [31:0] operand1_i,      // 操作数 1
  output wire        rsp_valid_o,     // 上游数学响应有效
  input  wire        rsp_ready_i,     // 上游数学响应就绪
  output wire [31:0] result_o,        // 数学运算结果
  output wire        alu_req_valid_o, // 共享标量 ALU 请求有效
  input  wire        alu_req_ready_i, // 共享标量 ALU 请求就绪
  output wire [1:0]  alu_operation_o, // 共享标量 ALU 操作码
  output wire [31:0] alu_operand0_o,  // 共享标量 ALU 操作数 0
  output wire [31:0] alu_operand1_o,  // 共享标量 ALU 操作数 1
  input  wire        alu_rsp_valid_i, // 共享标量 ALU 响应有效
  output wire        alu_rsp_ready_o, // 共享标量 ALU 响应就绪
  input  wire [31:0] alu_rsp_result_i // 共享标量 ALU 响应结果
);
  // 每条数学请求保留完整操作/操作数，入口时序与下游算术 ready 解耦，稳态 II=1。
  typedef struct packed {logic [3:0] operation; logic [31:0] operand0, operand1;} math_request_t;
  math_request_t queued_request;
  wire queued_valid, queued_ready, unused_request_empty, queue_input_ready;
  // 在途上限为 255，8-bit 无符号计数即可完整覆盖，消除冗余高位触发器与比较器。
  logic [7:0] accepted_pending_q;
  logic stream_context_q;
  // 保留原准入合同：标量只允许一个在途，EXP 连续流允许同类多在途；不得提前接受异类请求。
  wire incoming_stream = operation_i == npu_complex_math_seq_pkg::MATH_SUB_EXP_STREAM;
  wire admit = (accepted_pending_q == 8'd0) ||
      (stream_context_q && incoming_stream && (accepted_pending_q != 8'd255));
  assign req_ready_o = admit && queue_input_ready;
  wire accepted = req_valid_i && req_ready_o;
  wire retired = rsp_valid_o && rsp_ready_i;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      accepted_pending_q <= 8'd0;
      stream_context_q <= 1'b0;
    end else begin
      if (accepted && accepted_pending_q == 8'd0) stream_context_q <= incoming_stream;
      case ({accepted, retired})
        2'b10: accepted_pending_q <= accepted_pending_q + 8'd1;
        2'b01: accepted_pending_q <= accepted_pending_q - 8'd1;
        default: begin end
      endcase
    end
  end
  npu_sync_fifo #(.WIDTH($bits(math_request_t)), .DEPTH(2), .CUT_READY(1'b1)) u_request_queue (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(req_valid_i && admit), .s_ready_o(queue_input_ready),
    .s_data_i({operation_i, operand0_i, operand1_i}),
    .m_valid_o(queued_valid), .m_ready_i(queued_ready),
    .m_data_o(queued_request), .empty_after_o(unused_request_empty)
  );
  import npu_complex_math_seq_pkg::MATH_SUB_EXP_STREAM;
  typedef enum logic [1:0] {IDLE, RECIPE, STREAM, DIRECT_ADD} mode_t;
  mode_t mode_q;
  // 入口已将总在途限制在 <=255，当 u_request_queue 非空时下游 pending_q <= 254 恒成立，
  // 因而无需在出队路径重复比较 pending_q < 255，同步缩短出队关键路径并节省 LUT。
  logic [7:0] pending_q;
  logic seq_ready, seq_valid;
  logic [31:0] seq_result;
  logic seq_exp_valid, seq_exp_ready, seq_exp_rsp_ready;
  logic [31:0] seq_exp_operand;
  logic sub_valid, sub_ready, sub_req_ready;
  logic [31:0] sub_result;
  logic exp_valid, exp_ready, exp_req_ready;
  logic [31:0] exp_result;
  logic [31:0] completed_result_q;
  wire unused_sub_tag, unused_exp_tag;
  wire stream_request = (mode_q == IDLE || mode_q == STREAM) &&
      queued_request.operation == MATH_SUB_EXP_STREAM;
  // EXP 行完成后差值加法器空闲；用同一五级流水处理有序分母求和，
  // 不再为一次 ADD 绕行复合函数的 launch/wait/return 状态。
  wire add_request = (mode_q == IDLE) &&
      (queued_request.operation == npu_complex_math_seq_pkg::MATH_ADD);
  wire recipe_request = (mode_q == IDLE) &&
      (queued_request.operation != MATH_SUB_EXP_STREAM) && !add_request;
  assign queued_ready = (stream_request || add_request) ? sub_req_ready :
                        (recipe_request && seq_ready);
  wire request_fire = queued_valid && queued_ready;
  wire stream_fire = request_fire && stream_request;
  assign rsp_valid_o = (mode_q == STREAM)     ? exp_valid :
                       (mode_q == DIRECT_ADD) ? sub_valid :
                       (mode_q == RECIPE && seq_valid);
  // 标量控制器在准备下一次请求时仍读取上一次结果，不能在回到 IDLE 后
  // 切回 recipe 的旧载荷；stream/ADD/recipe 必须共享同一完成值保持合同。
  assign result_o = (mode_q == IDLE)       ? completed_result_q :
                    (mode_q == STREAM)     ? exp_result :
                    (mode_q == DIRECT_ADD) ? sub_result : seq_result;
  wire response_fire = rsp_valid_o && rsp_ready_i;
  // 按当前模式直接取对应通道响应有效，避免 pending_q 与 mode_q 串行经过 rsp_valid_o 三路选择。
  wire stream_retire = (mode_q == STREAM) && exp_valid && rsp_ready_i;
  wire scalar_retire = ((mode_q == RECIPE && seq_valid) ||
                        (mode_q == DIRECT_ADD && sub_valid)) && rsp_ready_i;
  // 与共享标量 ADD 一致：RNE 下异号零相加为 +0，两个 -0 才保留 -0。
  wire [31:0] add_rhs = (queued_request.operand0[30:0] == 31'd0 &&
                         queued_request.operand1[30:0] == 31'd0)
      ? {queued_request.operand0[31] && queued_request.operand1[31], 31'd0}
      : queued_request.operand1;

  npu_fp32_add_pipeline #(.TAG_WIDTH(1)) u_score_difference (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(queued_valid && (stream_request || add_request)),
    .s_ready_o(sub_req_ready), .s_lhs_i(queued_request.operand0),
    .s_rhs_i(add_request ? add_rhs : {~queued_request.operand1[31], queued_request.operand1[30:0]}),
    .s_tag_i(1'b0),
    .m_valid_o(sub_valid), .m_ready_i(sub_ready),
    .m_result_o(sub_result), .m_tag_o(unused_sub_tag)
  );
  // EXP 只实例化一次。RECIPE 中的多级复合函数同样使用此物理通路。
  npu_complex_exp_pipeline #(.TAG_WIDTH(1)) u_exp (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(mode_q == STREAM ? sub_valid : seq_exp_valid), .s_ready_o(exp_req_ready),
    .s_value_i(mode_q == STREAM ? sub_result : seq_exp_operand), .s_tag_i(1'b0),
    .m_valid_o(exp_valid), .m_ready_i(exp_ready),
    .m_result_o(exp_result), .m_tag_o(unused_exp_tag)
  );
  assign sub_ready = (mode_q == DIRECT_ADD) ? rsp_ready_i : (mode_q == STREAM && exp_req_ready);
  assign seq_exp_ready = (mode_q == RECIPE) && exp_req_ready;
  assign exp_ready = (mode_q == STREAM) ? rsp_ready_i : (mode_q == RECIPE && seq_exp_rsp_ready);
  npu_complex_math_seq #(.EXTERNAL_EXP_PIPELINE(1'b1)) u_recipe (
    .clk_i(clk_i), .reset_n(reset_n), .req_valid_i(queued_valid && recipe_request), .req_ready_o(seq_ready),
    .operation_i(queued_request.operation), .operand0_i(queued_request.operand0), .operand1_i(queued_request.operand1),
    .rsp_valid_o(seq_valid), .rsp_ready_i(mode_q == RECIPE && rsp_ready_i), .result_o(seq_result),
    .alu_req_valid_o(alu_req_valid_o), .alu_req_ready_i(alu_req_ready_i),
    .alu_operation_o(alu_operation_o), .alu_operand0_o(alu_operand0_o), .alu_operand1_o(alu_operand1_o),
    .alu_rsp_valid_i(alu_rsp_valid_i), .alu_rsp_ready_o(alu_rsp_ready_o), .alu_rsp_result_i(alu_rsp_result_i),
    .exp_req_valid_o(seq_exp_valid), .exp_req_ready_i(seq_exp_ready), .exp_operand_o(seq_exp_operand),
    .exp_rsp_valid_i(exp_valid && mode_q == RECIPE), .exp_rsp_ready_o(seq_exp_rsp_ready),
    .exp_result_i(exp_result)
  );

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      mode_q <= IDLE;
      pending_q <= 8'd0;
      completed_result_q <= 32'd0;
    end else begin
      if (response_fire) completed_result_q <= result_o;
      if (mode_q == IDLE && request_fire)
        mode_q <= stream_request ? STREAM : add_request ? DIRECT_ADD : RECIPE;
      if (scalar_retire) mode_q <= IDLE;
      case ({stream_fire, stream_retire})
        2'b10: pending_q <= pending_q + 8'd1;
        2'b01: pending_q <= pending_q - 8'd1;
        default: begin end
      endcase
      if (mode_q == STREAM && pending_q == 8'd1 && stream_retire && !stream_fire) mode_q <= IDLE;
    end
  end
endmodule
