// 标量复合函数与连续(score-max)->EXP共用一条EXP流水。
// 连续请求按序退休；切换请求类型前排空原流，避免结果跨任务或跨操作串线。
module npu_complex_math_dispatch (
  input logic clk_i,reset_n,
  input logic req_valid_i,output logic req_ready_o,
  input logic [3:0] operation_i,input logic [31:0] operand0_i,operand1_i,
  output logic rsp_valid_o,input logic rsp_ready_i,output logic [31:0] result_o,
  output logic alu_req_valid_o,input logic alu_req_ready_i,
  output logic [1:0] alu_operation_o,output logic [31:0] alu_operand0_o,alu_operand1_o,
  input logic alu_rsp_valid_i,output logic alu_rsp_ready_o,input logic [31:0] alu_rsp_result_i
);
  import npu_complex_math_seq_pkg::MATH_SUB_EXP_STREAM;
  typedef enum logic [1:0] {IDLE,RECIPE,STREAM,DIRECT_ADD} mode_t;
  mode_t mode_q;
  logic [8:0] pending_q;
  logic seq_ready,seq_valid;
  logic [31:0] seq_result;
  logic seq_exp_valid,seq_exp_ready,seq_exp_rsp_ready;
  logic [31:0] seq_exp_operand;
  logic sub_valid,sub_ready,sub_req_ready;
  logic [31:0] sub_result;
  logic exp_valid,exp_ready,exp_req_ready;
  logic [31:0] exp_result;
  logic [31:0] completed_result_q;
  wire stream_request=(mode_q==IDLE || mode_q==STREAM) &&
      operation_i==MATH_SUB_EXP_STREAM;
  // EXP行完成后差值加法器空闲；用同一五级流水处理有序分母求和，
  // 不再为一次ADD绕行复合函数的launch/wait/return状态。
  wire add_request=mode_q==IDLE && operation_i==npu_complex_math_seq_pkg::MATH_ADD;
  wire recipe_request=mode_q==IDLE && operation_i!=MATH_SUB_EXP_STREAM && !add_request;
  assign req_ready_o=stream_request ? sub_req_ready && pending_q<9'd255 :
      add_request ? sub_req_ready : recipe_request && seq_ready;
  wire request_fire=req_valid_i && req_ready_o;
  wire stream_fire=request_fire && stream_request;
  assign rsp_valid_o=mode_q==STREAM ? exp_valid : mode_q==DIRECT_ADD ? sub_valid :
      mode_q==RECIPE && seq_valid;
  // 标量控制器在准备下一次请求时仍读取上一次结果，不能在回到IDLE后
  // 切回recipe的旧载荷；stream/ADD/recipe必须共享同一完成值保持合同。
  assign result_o=mode_q==IDLE ? completed_result_q : mode_q==STREAM ? exp_result :
      mode_q==DIRECT_ADD ? sub_result : seq_result;
  wire response_fire=rsp_valid_o && rsp_ready_i;
  // 与共享标量ADD一致：RNE下异号零相加为+0，两个-0才保留-0。
  wire [31:0] add_rhs=(operand0_i[30:0]==0 && operand1_i[30:0]==0) ?
      {operand0_i[31] && operand1_i[31],31'd0} : operand1_i;

  npu_fp32_add_pipeline #(.TAG_WIDTH(1)) u_score_difference (
    .clk_i,.reset_n,.clear_i(1'b0),
    .s_valid_i(req_valid_i && ((stream_request && pending_q<9'd255) || add_request)),
    .s_ready_o(sub_req_ready),.s_lhs_i(operand0_i),
    .s_rhs_i(add_request ? add_rhs : {~operand1_i[31],operand1_i[30:0]}),.s_tag_i(1'b0),
    .m_valid_o(sub_valid),.m_ready_i(sub_ready),.m_result_o(sub_result),.m_tag_o());
  // EXP只实例化一次。RECIPE中的多级复合函数同样使用此物理通路。
  npu_complex_exp_pipeline #(.TAG_WIDTH(1)) u_exp (
    .clk_i,.reset_n,.clear_i(1'b0),
    .s_valid_i(mode_q==STREAM ? sub_valid : seq_exp_valid),.s_ready_o(exp_req_ready),
    .s_value_i(mode_q==STREAM ? sub_result : seq_exp_operand),.s_tag_i(1'b0),
    .m_valid_o(exp_valid),.m_ready_i(exp_ready),.m_result_o(exp_result),.m_tag_o());
  assign sub_ready=mode_q==DIRECT_ADD ? rsp_ready_i : mode_q==STREAM && exp_req_ready;
  assign seq_exp_ready=mode_q==RECIPE && exp_req_ready;
  assign exp_ready=mode_q==STREAM ? rsp_ready_i : mode_q==RECIPE && seq_exp_rsp_ready;
  npu_complex_math_seq #(.EXTERNAL_EXP_PIPELINE(1'b1)) u_recipe (
    .clk_i,.reset_n,.req_valid_i(req_valid_i && recipe_request),.req_ready_o(seq_ready),
    .operation_i,.operand0_i,.operand1_i,
    .rsp_valid_o(seq_valid),.rsp_ready_i(mode_q==RECIPE && rsp_ready_i),.result_o(seq_result),
    .alu_req_valid_o,.alu_req_ready_i,.alu_operation_o,.alu_operand0_o,.alu_operand1_o,
    .alu_rsp_valid_i,.alu_rsp_ready_o,.alu_rsp_result_i,
    .exp_req_valid_o(seq_exp_valid),.exp_req_ready_i(seq_exp_ready),.exp_operand_o(seq_exp_operand),
    .exp_rsp_valid_i(exp_valid && mode_q==RECIPE),.exp_rsp_ready_o(seq_exp_rsp_ready),
    .exp_result_i(exp_result));

  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) begin mode_q<=IDLE;pending_q<=0;completed_result_q<=0;end
    else begin
      if(response_fire)completed_result_q<=result_o;
      if(mode_q==IDLE && request_fire)
        mode_q<=stream_request ? STREAM : add_request ? DIRECT_ADD : RECIPE;
      if((mode_q==RECIPE || mode_q==DIRECT_ADD) && response_fire) mode_q<=IDLE;
      case({stream_fire,mode_q==STREAM && response_fire})
        2'b10:pending_q<=pending_q+1'b1;
        2'b01:pending_q<=pending_q-1'b1;
        default:begin end
      endcase
      if(mode_q==STREAM && pending_q==1 && response_fire && !stream_fire) mode_q<=IDLE;
    end
  end
endmodule
