// 一阶Horner单元：先乘法RNE，再加法RNE，不能直接替换成一次舍入的FMA。
// 每拍可接收一个元素；输出标准FIFO切断跨多阶的ready组合链。
module npu_complex_exp_polynomial_stage #(
  parameter int TAG_WIDTH=16, parameter logic [31:0] COEFFICIENT=32'h3f800000
)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i, output logic s_ready_o,
  input logic [31:0] s_reduced_i,s_polynomial_i,s_scale_i,
  input logic s_zero_i,input logic [TAG_WIDTH-1:0] s_tag_i,
  output logic m_valid_o,input logic m_ready_i,
  output logic [31:0] m_reduced_o,m_polynomial_o,m_scale_o,
  output logic m_zero_o,output logic [TAG_WIDTH-1:0] m_tag_o
);
  localparam int META_W=TAG_WIDTH+65,OUT_W=TAG_WIDTH+97;
  logic mul_valid,mul_ready,add_valid,add_ready;
  logic [31:0] mul_result,add_result;
  logic [META_W-1:0] mul_tag,add_tag;
  npu_fp32_mul_pipeline #(.TAG_WIDTH(META_W)) u_mul(
    .clk_i,.reset_n,.clear_i,.s_valid_i,.s_ready_o,
    .s_lhs_i(s_reduced_i),.s_rhs_i(s_polynomial_i),.s_lhs_i32_i(1'b0),
    .s_tag_i({s_reduced_i,s_scale_i,s_zero_i,s_tag_i}),
    .m_valid_o(mul_valid),.m_ready_i(mul_ready),.m_result_o(mul_result),.m_tag_o(mul_tag));
  npu_fp32_add_pipeline #(.TAG_WIDTH(META_W)) u_add(
    .clk_i,.reset_n,.clear_i,.s_valid_i(mul_valid),.s_ready_o(mul_ready),
    .s_lhs_i(COEFFICIENT),.s_rhs_i(mul_result),.s_tag_i(mul_tag),
    .m_valid_o(add_valid),.m_ready_i(add_ready),.m_result_o(add_result),.m_tag_o(add_tag));
  logic [OUT_W-1:0] data;
  npu_sync_fifo #(.WIDTH(OUT_W),.DEPTH(2),.CUT_READY(1'b1),.REGISTER_STORAGE(1'b1)) u_output_cut(
    .clk_i,.reset_n,.clear_i,.s_valid_i(add_valid),.s_ready_o(add_ready),
    .s_data_i({add_result,add_tag}),
    .m_valid_o,.m_ready_i,.m_data_o(data),.empty_after_o());
  assign {m_polynomial_o,m_reduced_o,m_scale_o,m_zero_o,m_tag_o}=data;
endmodule
