// 固定 64-bit 逻辑字与复用算术流水之间的适配。
// 一个 FP16 字分成两组各 32 bit 的有序操作，tag 标记首/末组，
// 返回时组装原 64-bit 字；FP32 只用低 32 bit，保留原单次操作。
// NaN、次正规数、RNE 和定点转换仍使用同一个底层算术模块。
module npu_mixed_fma_word_pipeline #(parameter int unsigned TAG_WIDTH=24)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i, output logic s_ready_o,
  input logic s_fp16_i,
  input logic [63:0] s_a_i,s_b_i,s_c_i,
  input logic s_a_i32_i,
  input logic [4:0] s_a_fraction_bits_i,
  input logic [TAG_WIDTH-1:0] s_tag_i,
  output logic m_valid_o,input logic m_ready_i,
  output logic [63:0] m_result_o,
  output logic [TAG_WIDTH-1:0] m_tag_o
);
  wire advance = u_arithmetic.advance; // Testbench observes actual core progress.
  localparam logic [1:0] KIND_FP32=2'd0,KIND_FIRST=2'd1,KIND_LAST=2'd2;
  logic pending_q;
  logic [31:0] upper_a_q,upper_b_q,upper_c_q,lower_result_q;
  logic pending_i32_q;
  logic [4:0] pending_fraction_q;
  logic [TAG_WIDTH-1:0] pending_tag_q;
  wire core_ready,core_valid;
  wire [63:0] core_result;
  wire [TAG_WIDTH+1:0] core_tag;
  wire [1:0] core_kind=core_tag[TAG_WIDTH+1:TAG_WIDTH];
  wire core_response_ready=core_kind==KIND_FIRST || m_ready_i;
  wire input_fire=s_valid_i && s_ready_o;
  wire pending_fire=pending_q && core_ready && !clear_i;
  assign s_ready_o=!pending_q && core_ready && !clear_i;
  assign m_valid_o=core_valid && core_kind!=KIND_FIRST && !clear_i;
  assign m_tag_o=core_tag[TAG_WIDTH-1:0];
  assign m_result_o=core_kind==KIND_LAST
    ? {core_result[31:0],lower_result_q} : {32'd0,core_result[31:0]};

  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) pending_q<=1'b0;
    else if(clear_i) pending_q<=1'b0;
    else if(pending_fire) pending_q<=1'b0;
    else if(input_fire && s_fp16_i) pending_q<=1'b1;
  end
  always_ff @(posedge clk_i) begin
    if(input_fire && s_fp16_i) begin
      upper_a_q<=s_a_i[63:32];upper_b_q<=s_b_i[63:32];upper_c_q<=s_c_i[63:32];
      pending_i32_q<=s_a_i32_i;pending_fraction_q<=s_a_fraction_bits_i;
      pending_tag_q<=s_tag_i;
    end
    if(core_valid && core_response_ready && !clear_i && core_kind==KIND_FIRST)
      lower_result_q<=core_result[31:0];
  end
  npu_mixed_fma_pipeline #(.TAG_WIDTH(TAG_WIDTH+2)) u_arithmetic (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
    .s_valid_i((pending_q || s_valid_i) && !clear_i),.s_ready_o(core_ready),
    .s_fp16_i(pending_q || s_fp16_i),
    .s_a_i(pending_q ? {32'd0,upper_a_q} : {32'd0,s_a_i[31:0]}),
    .s_b_i(pending_q ? {32'd0,upper_b_q} : {32'd0,s_b_i[31:0]}),
    .s_c_i(pending_q ? {32'd0,upper_c_q} : {32'd0,s_c_i[31:0]}),
    .s_a_i32_i(pending_q ? pending_i32_q : s_a_i32_i),
    .s_a_fraction_bits_i(pending_q ? pending_fraction_q : s_a_fraction_bits_i),
    .s_tag_i(pending_q ? {KIND_LAST,pending_tag_q}
      : {s_fp16_i ? KIND_FIRST : KIND_FP32,s_tag_i}),
    .m_valid_o(core_valid),.m_ready_i(core_response_ready),
    .m_result_o(core_result),.m_tag_o(core_tag)
  );
endmodule
