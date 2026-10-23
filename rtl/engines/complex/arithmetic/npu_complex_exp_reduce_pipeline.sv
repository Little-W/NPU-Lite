// EXP 范围约简：沿用 log2(e)、ln2_hi/lo 与每步 FP32 RNE，不改变数学近似。
// 两个常量乘积并行，依次完成两次减法；元数据随算术标签走，不靠固定延时猜归属。
module npu_complex_exp_reduce_pipeline #(parameter int TAG_WIDTH=16)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i, output logic s_ready_o,
  input logic [31:0] s_value_i, input logic [TAG_WIDTH-1:0] s_tag_i,
  output logic m_valid_o, input logic m_ready_i,
  output logic [31:0] m_reduced_o,m_scale_o,
  output logic m_zero_o, output logic [TAG_WIDTH-1:0] m_tag_o
);
  import npu_complex_math_seq_pkg::*;
  localparam int INPUT_TAG=TAG_WIDTH+33,ROUND_W=TAG_WIDTH+97;
  localparam int SUB_TAG=TAG_WIDTH+65,RESULT_TAG=TAG_WIDTH+33;
  wire invalid=s_value_i[30:23]==8'hff && |s_value_i[22:0];
  wire zero_result=invalid || (s_value_i[31] && s_value_i[30:0]>31'h4180_0000);
  wire [31:0] argument=zero_result ? 32'd0 :
      !s_value_i[31] && s_value_i[30:0]>31'h4180_0000 ? 32'h4180_0000 : s_value_i;
  logic range_valid,range_ready;
  logic [31:0] range_value;
  logic [INPUT_TAG-1:0] range_tag;
  npu_fp32_mul_pipeline #(.TAG_WIDTH(INPUT_TAG)) u_log2e(
    .clk_i,.reset_n,.clear_i,.s_valid_i,.s_ready_o,
    .s_lhs_i(argument),.s_rhs_i(32'h3fb8_aa3b),.s_lhs_i32_i(1'b0),
    .s_tag_i({argument,zero_result,s_tag_i}),
    .m_valid_o(range_valid),.m_ready_i(range_ready),
    .m_result_o(range_value),.m_tag_o(range_tag));

  // |x log2(e)|<24：仅需七位整数，不综合通用64位浮点转整数移位器。
  logic [6:0] quotient,rounded;
  logic [23:0] significand,remainder,halfway;
  logic [31:0] exponent_fp,scale;
  logic [7:0] biased;
  always_comb begin
    significand={range_value[30:23]!=0,range_value[22:0]};
    quotient=0;remainder=0;halfway=1;
    case(range_value[30:23])
      126: begin remainder=significand;halfway=24'h800000;end
      127: begin quotient={6'd0,significand[23]};remainder=significand&24'h7fffff;halfway=24'h400000;end
      128: begin quotient={5'd0,significand[23:22]};remainder=significand&24'h3fffff;halfway=24'h200000;end
      129: begin quotient={4'd0,significand[23:21]};remainder=significand&24'h1fffff;halfway=24'h100000;end
      130: begin quotient={3'd0,significand[23:20]};remainder=significand&24'h0fffff;halfway=24'h080000;end
      131: begin quotient={2'd0,significand[23:19]};remainder=significand&24'h07ffff;halfway=24'h040000;end
      default: begin end
    endcase
    rounded=quotient+7'(remainder>halfway || (remainder==halfway && quotient[0]));
    exponent_fp=fp32_from_exp_integer(range_value[31],rounded);
    biased=range_value[31] ? 8'd127-{1'd0,rounded} : 8'd127+{1'd0,rounded};
    scale={1'b0,biased,23'd0};
  end
  logic round_valid,round_ready;
  logic [ROUND_W-1:0] round_data;
  wire [31:0] round_x=round_data[ROUND_W-1-:32];
  wire [31:0] round_n=round_data[ROUND_W-33-:32];
  wire [31:0] round_scale=round_data[TAG_WIDTH+32-:32];
  wire round_zero=round_data[TAG_WIDTH];
  wire [TAG_WIDTH-1:0] round_tag=round_data[TAG_WIDTH-1:0];
  npu_sync_fifo #(.WIDTH(ROUND_W),.DEPTH(2),.CUT_READY(1'b1),.REGISTER_STORAGE(1'b1)) u_round_cut(
    .clk_i,.reset_n,.clear_i,.s_valid_i(range_valid),.s_ready_o(range_ready),
    .s_data_i({range_tag[INPUT_TAG-1-:32],exponent_fp,scale,range_tag[TAG_WIDTH:0]}),
    .m_valid_o(round_valid),.m_ready_i(round_ready),.m_data_o(round_data),.empty_after_o());

  logic [1:0] product_ready,product_valid,product_consume;
  logic [31:0] product [2];
  logic [INPUT_TAG-1:0] product_tag [2];
  assign round_ready=&product_ready;
  for(genvar lane=0;lane<2;lane++) begin:g_constants
    npu_fp32_mul_pipeline #(.TAG_WIDTH(INPUT_TAG)) u_mul(
      .clk_i,.reset_n,.clear_i,.s_valid_i(round_valid && (&product_ready)),
      .s_ready_o(product_ready[lane]),.s_lhs_i(round_n),
      .s_rhs_i(lane==0 ? 32'h3f317180 : 32'h3717f7d1),.s_lhs_i32_i(1'b0),
      .s_tag_i({lane==0 ? round_x : round_scale,round_zero,round_tag}),
      .m_valid_o(product_valid[lane]),.m_ready_i(product_consume[lane]),
      .m_result_o(product[lane]),.m_tag_o(product_tag[lane]));
  end
  logic sub0_ready,sub0_valid,sub0_consume;
  logic [31:0] sub0_result;
  logic [SUB_TAG-1:0] sub0_tag;
  assign product_consume[0]=sub0_ready && product_valid[1];
  assign product_consume[1]=sub0_ready && product_valid[0];
  npu_fp32_add_pipeline #(.TAG_WIDTH(SUB_TAG)) u_sub_hi(
    .clk_i,.reset_n,.clear_i,.s_valid_i(&product_valid),.s_ready_o(sub0_ready),
    .s_lhs_i(product_tag[0][INPUT_TAG-1-:32]),.s_rhs_i({~product[0][31],product[0][30:0]}),
    .s_tag_i({product[1],product_tag[1]}),
    .m_valid_o(sub0_valid),.m_ready_i(sub0_consume),.m_result_o(sub0_result),.m_tag_o(sub0_tag));
  logic [RESULT_TAG-1:0] result_tag;
  npu_fp32_add_pipeline #(.TAG_WIDTH(RESULT_TAG)) u_sub_lo(
    .clk_i,.reset_n,.clear_i,.s_valid_i(sub0_valid),.s_ready_o(sub0_consume),
    .s_lhs_i(sub0_result),.s_rhs_i({~sub0_tag[SUB_TAG-1],sub0_tag[SUB_TAG-2-:31]}),
    .s_tag_i(sub0_tag[RESULT_TAG-1:0]),
    .m_valid_o,.m_ready_i,.m_result_o(m_reduced_o),.m_tag_o(result_tag));
  assign {m_scale_o,m_zero_o,m_tag_o}=result_tag;
endmodule
