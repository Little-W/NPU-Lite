/*
 * Elastic four-stage split-half RoPE pipeline.
 *
 * Stage 0 evaluates the four signed INT16 products, stage 1 performs the
 * butterfly, stage 2 takes the absolute value and splits quotient/remainder,
 * and stage 3 performs round-to-nearest-even Q1.15 narrowing and INT16
 * saturation. All stages retain their payload while the output is
 * backpressured. With ready asserted the pipeline accepts and retires one pair
 * on every cycle.
 */
module npu_complex_rope_pipeline (
  input  logic               clk_i,
  input  logic               reset_n,
  input  logic               clear_i,

  input  logic               s_valid_i,
  output logic               s_ready_o,
  input  logic signed [15:0] s_x0_i,
  input  logic signed [15:0] s_x1_i,
  input  logic signed [15:0] s_cos_i,
  input  logic signed [15:0] s_sin_i,
  input  logic [20:0]        s_dst0_addr_i,
  input  logic [20:0]        s_dst1_addr_i,

  output logic               m_valid_o,
  input  logic               m_ready_i,
  output logic signed [15:0] m_y0_o,
  output logic signed [15:0] m_y1_o,
  // 与结果同拍保持；每位表示对应分量在 RNE 后发生 INT16 饱和。
  output logic [1:0]         m_saturated_o,
  output logic [20:0]        m_dst0_addr_o,
  output logic [20:0]        m_dst1_addr_o
);

  logic stage0_valid_q;
  // 乘积FF不跨蝶形级合并；保留原四拍弹性流水，仍允许乘法映射DSP。
  (* dont_touch="true" *) logic signed [31:0] stage0_x0_cos_q;
  (* dont_touch="true" *) logic signed [31:0] stage0_x1_sin_q;
  (* dont_touch="true" *) logic signed [31:0] stage0_x1_cos_q;
  (* dont_touch="true" *) logic signed [31:0] stage0_x0_sin_q;
  logic [20:0] stage0_dst0_addr_q;
  logic [20:0] stage0_dst1_addr_q;

  logic stage1_valid_q;
  (* use_dsp="no" *) logic signed [32:0] stage1_sum0_q;
  (* use_dsp="no" *) logic signed [32:0] stage1_sum1_q;
  logic [20:0] stage1_dst0_addr_q;
  logic [20:0] stage1_dst1_addr_q;

  logic stage2_valid_q;
  logic stage2_sign0_q, stage2_sign1_q;
  logic [17:0] stage2_quotient0_q, stage2_quotient1_q;
  logic [14:0] stage2_remainder0_q, stage2_remainder1_q;
  logic [20:0] stage2_dst0_addr_q;
  logic [20:0] stage2_dst1_addr_q;

  logic stage3_valid_q;
  logic signed [15:0] stage3_y0_q;
  logic signed [15:0] stage3_y1_q;
  logic [1:0] stage3_saturated_q;
  logic [20:0] stage3_dst0_addr_q;
  logic [20:0] stage3_dst1_addr_q;

  wire stage3_ready = !stage3_valid_q || m_ready_i;
  wire stage2_ready = !stage2_valid_q || stage3_ready;
  wire stage1_ready = !stage1_valid_q || stage2_ready;
  wire stage0_ready = !stage0_valid_q || stage1_ready;
  wire signed [32:0] stage0_sum0 =
    {stage0_x0_cos_q[31], stage0_x0_cos_q} -
    {stage0_x1_sin_q[31], stage0_x1_sin_q};
  wire signed [32:0] stage0_sum1 =
    {stage0_x1_cos_q[31], stage0_x1_cos_q} +
    {stage0_x0_sin_q[31], stage0_x0_sin_q};

  function automatic logic [16:0] round_sat_q15_parts(
    input logic sign,
    input logic [17:0] quotient,
    input logic [14:0] remainder
  );
    logic increment;
    logic signed [18:0] rounded;
    begin
      increment = remainder > 15'h4000 ||
                  (remainder == 15'h4000 && quotient[0]);
      rounded = sign
        ? -$signed({1'b0, quotient} + {18'd0, increment})
        :  $signed({1'b0, quotient} + {18'd0, increment});
      if (rounded > 19'sd32767)
        round_sat_q15_parts = {1'b1,16'h7fff};
      else if (rounded < -19'sd32768)
        round_sat_q15_parts = {1'b1,16'h8000};
      else
        round_sat_q15_parts = {1'b0,rounded[15:0]};
    end
  endfunction

  assign s_ready_o = stage0_ready;
  assign m_valid_o = stage3_valid_q;
  assign m_y0_o = stage3_y0_q;
  assign m_y1_o = stage3_y1_q;
  assign m_saturated_o = stage3_valid_q ? stage3_saturated_q : 2'd0;
  assign m_dst0_addr_o = stage3_dst0_addr_q;
  assign m_dst1_addr_o = stage3_dst1_addr_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      stage0_valid_q <= 1'b0;
      stage1_valid_q <= 1'b0;
      stage2_valid_q <= 1'b0;
      stage3_valid_q <= 1'b0;
    end else if (clear_i) begin
      stage0_valid_q <= 1'b0;
      stage1_valid_q <= 1'b0;
      stage2_valid_q <= 1'b0;
      stage3_valid_q <= 1'b0;
    end else begin
      if (stage3_ready)
        stage3_valid_q <= stage2_valid_q;
      if (stage2_ready)
        stage2_valid_q <= stage1_valid_q;
      if (stage1_ready)
        stage1_valid_q <= stage0_valid_q;
      if (stage0_ready)
        stage0_valid_q <= s_valid_i;
    end
  end

  always_ff @(posedge clk_i) begin
    if (!clear_i) begin
      if (stage0_ready && s_valid_i) begin
        stage0_x0_cos_q <= s_x0_i * s_cos_i;
        stage0_x1_sin_q <= s_x1_i * s_sin_i;
        stage0_x1_cos_q <= s_x1_i * s_cos_i;
        stage0_x0_sin_q <= s_x0_i * s_sin_i;
        stage0_dst0_addr_q <= s_dst0_addr_i;
        stage0_dst1_addr_q <= s_dst1_addr_i;
      end
      if (stage1_ready && stage0_valid_q) begin
        stage1_sum0_q <= stage0_sum0;
        stage1_sum1_q <= stage0_sum1;
        stage1_dst0_addr_q <= stage0_dst0_addr_q;
        stage1_dst1_addr_q <= stage0_dst1_addr_q;
      end
      if (stage2_ready && stage1_valid_q) begin
        logic [32:0] magnitude0, magnitude1;
        magnitude0 = stage1_sum0_q[32]
            ? (~$unsigned(stage1_sum0_q) + 1'b1)
            : $unsigned(stage1_sum0_q);
        magnitude1 = stage1_sum1_q[32]
            ? (~$unsigned(stage1_sum1_q) + 1'b1)
            : $unsigned(stage1_sum1_q);
        stage2_sign0_q <= stage1_sum0_q[32];
        stage2_sign1_q <= stage1_sum1_q[32];
        stage2_quotient0_q <= magnitude0[32:15];
        stage2_quotient1_q <= magnitude1[32:15];
        stage2_remainder0_q <= magnitude0[14:0];
        stage2_remainder1_q <= magnitude1[14:0];
        stage2_dst0_addr_q <= stage1_dst0_addr_q;
        stage2_dst1_addr_q <= stage1_dst1_addr_q;
      end
      if (stage3_ready && stage2_valid_q) begin
        {stage3_saturated_q[0],stage3_y0_q} <= round_sat_q15_parts(
            stage2_sign0_q, stage2_quotient0_q, stage2_remainder0_q);
        {stage3_saturated_q[1],stage3_y1_q} <= round_sat_q15_parts(
            stage2_sign1_q, stage2_quotient1_q, stage2_remainder1_q);
        stage3_dst0_addr_q <= stage2_dst0_addr_q;
        stage3_dst1_addr_q <= stage2_dst1_addr_q;
      end
    end
  end

endmodule
