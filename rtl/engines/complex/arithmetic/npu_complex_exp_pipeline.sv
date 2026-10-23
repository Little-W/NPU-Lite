// 与math_seq/CModel相同的FP32 EXP近似；将依赖串行recipe展开为有效流。
// 原来的十次乘法、八次加减分别RNE；特殊值同样沿流水携带，不插队、不改变tag。
module npu_complex_exp_pipeline #(parameter int TAG_WIDTH=16)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i,output logic s_ready_o,
  input logic [31:0] s_value_i,input logic [TAG_WIDTH-1:0] s_tag_i,
  output logic m_valid_o,input logic m_ready_i,
  output logic [31:0] m_result_o,output logic [TAG_WIDTH-1:0] m_tag_o
);
  import npu_complex_math_seq_pkg::*;
  logic [6:0] valid,ready,zero;
  logic [31:0] reduced [7],polynomial [7],scale [7];
  logic [TAG_WIDTH-1:0] tag [7];
  logic reduce_valid,reduce_ready,request_ready;
  logic [31:0] reduce_r,reduce_s;
  logic reduce_zero;
  logic [TAG_WIDTH-1:0] reduce_tag;
  npu_complex_exp_reduce_pipeline #(.TAG_WIDTH(TAG_WIDTH)) u_reduce(
    .clk_i,.reset_n,.clear_i,.s_valid_i(s_valid_i && !clear_i),.s_ready_o(request_ready),
    .s_value_i,.s_tag_i,.m_valid_o(reduce_valid),.m_ready_i(reduce_ready),
    .m_reduced_o(reduce_r),.m_scale_o(reduce_s),.m_zero_o(reduce_zero),.m_tag_o(reduce_tag));
  assign s_ready_o=request_ready && !clear_i;
  logic [TAG_WIDTH+64:0] reduce_data;
  npu_sync_fifo #(.WIDTH(TAG_WIDTH+65),.DEPTH(2),.CUT_READY(1'b1),.REGISTER_STORAGE(1'b1)) u_reduce_cut(
    .clk_i,.reset_n,.clear_i,.s_valid_i(reduce_valid),.s_ready_o(reduce_ready),
    .s_data_i({reduce_r,reduce_s,reduce_zero,reduce_tag}),
    .m_valid_o(valid[0]),.m_ready_i(ready[0]),.m_data_o(reduce_data),.empty_after_o());
  assign {reduced[0],scale[0],zero[0],tag[0]}=reduce_data;
  assign polynomial[0]=32'h3ab60b61;
  for(genvar stage=0;stage<6;stage++) begin:g_horner
    npu_complex_exp_polynomial_stage #(.TAG_WIDTH(TAG_WIDTH),.COEFFICIENT(exp_coefficient(3'(stage)))) u_stage(
      .clk_i,.reset_n,.clear_i,.s_valid_i(valid[stage]),.s_ready_o(ready[stage]),
      .s_reduced_i(reduced[stage]),.s_polynomial_i(polynomial[stage]),
      .s_scale_i(scale[stage]),.s_zero_i(zero[stage]),.s_tag_i(tag[stage]),
      .m_valid_o(valid[stage+1]),.m_ready_i(ready[stage+1]),
      .m_reduced_o(reduced[stage+1]),.m_polynomial_o(polynomial[stage+1]),
      .m_scale_o(scale[stage+1]),.m_zero_o(zero[stage+1]),.m_tag_o(tag[stage+1]));
  end
  logic result_valid;
  logic [31:0] result;
  logic [TAG_WIDTH:0] result_tag;
  npu_fp32_mul_pipeline #(.TAG_WIDTH(TAG_WIDTH+1)) u_pow2(
    .clk_i,.reset_n,.clear_i,.s_valid_i(valid[6]),.s_ready_o(ready[6]),
    .s_lhs_i(polynomial[6]),.s_rhs_i(scale[6]),.s_lhs_i32_i(1'b0),
    .s_tag_i({zero[6],tag[6]}),
    .m_valid_o(result_valid),.m_ready_i,.m_result_o(result),.m_tag_o(result_tag));
  assign m_valid_o=result_valid && !clear_i;
  assign m_result_o=result_tag[TAG_WIDTH] ? 32'd0 : result;
  assign m_tag_o=result_tag[TAG_WIDTH-1:0];
endmodule
