// 固定 64-bit 公共字：四 lane 可每拍处理整字；小配置按片段复用。
// 所有配置保持 FP32 低 32 bit、输出标签、回压与 clear 的共同规则。
module npu_mixed_fma_word_pipeline #(
  parameter int unsigned TAG_WIDTH=24,
  parameter int unsigned FP16_ELEMENTS=1,
  parameter bit NATIVE_INPUT_FAST_PATH = 1'b0
)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i,output logic s_ready_o,input logic s_fp16_i,
  input logic [63:0] s_a_i,s_b_i,s_c_i,input logic s_a_i32_i,
  input logic [4:0] s_a_fraction_bits_i,input logic [TAG_WIDTH-1:0] s_tag_i,
  output logic m_valid_o,input logic m_ready_i,output logic [63:0] m_result_o,
  output logic [TAG_WIDTH-1:0] m_tag_o
);
  localparam int GROUP_BITS=16*FP16_ELEMENTS,GROUPS=4/FP16_ELEMENTS;
  logic pending_q;
  logic [1:0] pending_phase_q;
  logic [63:0] remaining_a_q,remaining_b_q,remaining_c_q,prefix_result_q;
  logic [63:0] assembled_result;
  initial begin
    if (FP16_ELEMENTS != 1 && FP16_ELEMENTS != 2 && FP16_ELEMENTS != 4)
      $fatal(1,"FP16_ELEMENTS must be 1, 2 or 4");
  end
  logic pending_i32_q;
  logic [4:0] pending_fraction_q;
  logic [TAG_WIDTH-1:0] pending_tag_q;
  wire core_ready,core_valid;
  wire [63:0] core_result;
  wire [TAG_WIDTH+2:0] core_tag;
  wire core_fp16=core_tag[TAG_WIDTH+2];
  wire [1:0] core_phase=core_tag[TAG_WIDTH+1:TAG_WIDTH];
  wire final_group=!core_fp16 || core_phase==2'(GROUPS-1);
  wire core_response_ready=!final_group || m_ready_i;
  wire input_fire=s_valid_i && s_ready_o;
  wire pending_fire=pending_q && core_ready && !clear_i;
  assign s_ready_o=!pending_q && core_ready && !clear_i;
  assign m_valid_o=core_valid && final_group && !clear_i;
  assign m_tag_o=core_tag[TAG_WIDTH-1:0];
  // 最后一组覆盖当前字的最高片段；四 lane 配置一次覆盖全部 64 bit。
  // 不使用 [63:64] 这样的空切片，也不依赖上一条指令留下的高位。
  always_comb begin
    assembled_result=prefix_result_q;
    assembled_result[integer'(core_phase)*GROUP_BITS+:GROUP_BITS]=core_result[GROUP_BITS-1:0];
  end
  assign m_result_o=core_fp16 ? assembled_result : {32'd0,core_result[31:0]};
  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n)begin pending_q<=0;pending_phase_q<=0;end
    else if(clear_i)begin pending_q<=0;pending_phase_q<=0;end
    else if(pending_fire)begin
      if(pending_phase_q==2'(GROUPS-1))pending_q<=0;
      else pending_phase_q<=pending_phase_q+1'b1;
    end else if(input_fire && s_fp16_i && GROUPS > 1)begin pending_q<=1;pending_phase_q<=1;end
  end
  // payload 不作异步复位：pending/valid 的清除即可保证旧载荷不可见。
  always_ff @(posedge clk_i)begin
    if(input_fire && s_fp16_i)begin
      remaining_a_q<=s_a_i>>GROUP_BITS;remaining_b_q<=s_b_i>>GROUP_BITS;
      remaining_c_q<=s_c_i>>GROUP_BITS;pending_i32_q<=s_a_i32_i;
      pending_fraction_q<=s_a_fraction_bits_i;pending_tag_q<=s_tag_i;
    end else if(pending_fire)begin
      remaining_a_q<=remaining_a_q>>GROUP_BITS;remaining_b_q<=remaining_b_q>>GROUP_BITS;
      remaining_c_q<=remaining_c_q>>GROUP_BITS;
    end
    if(core_valid && core_response_ready && !clear_i && core_fp16 && !final_group)
      prefix_result_q[integer'(core_phase)*GROUP_BITS+:GROUP_BITS]<=core_result[GROUP_BITS-1:0];
  end
  npu_mixed_fma_pipeline #(.TAG_WIDTH(TAG_WIDTH+3),.FP16_LANES(FP16_ELEMENTS),
    .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)) u_arithmetic(
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
    .s_valid_i((pending_q||s_valid_i)&&!clear_i),.s_ready_o(core_ready),
    .s_fp16_i(pending_q||s_fp16_i),
    .s_a_i(pending_q ? {{(64-GROUP_BITS){1'b0}},remaining_a_q[GROUP_BITS-1:0]} :
      s_fp16_i ? {{(64-GROUP_BITS){1'b0}},s_a_i[GROUP_BITS-1:0]} : {32'd0,s_a_i[31:0]}),
    .s_b_i(pending_q ? {{(64-GROUP_BITS){1'b0}},remaining_b_q[GROUP_BITS-1:0]} :
      s_fp16_i ? {{(64-GROUP_BITS){1'b0}},s_b_i[GROUP_BITS-1:0]} : {32'd0,s_b_i[31:0]}),
    .s_c_i(pending_q ? {{(64-GROUP_BITS){1'b0}},remaining_c_q[GROUP_BITS-1:0]} :
      s_fp16_i ? {{(64-GROUP_BITS){1'b0}},s_c_i[GROUP_BITS-1:0]} : {32'd0,s_c_i[31:0]}),
    .s_a_i32_i(pending_q?pending_i32_q:s_a_i32_i),
    .s_a_fraction_bits_i(pending_q?pending_fraction_q:s_a_fraction_bits_i),
    .s_tag_i(pending_q?{1'b1,pending_phase_q,pending_tag_q}:{s_fp16_i,2'd0,s_tag_i}),
    .m_valid_o(core_valid),.m_ready_i(core_response_ready),.m_result_o(core_result),.m_tag_o(core_tag));
endmodule
