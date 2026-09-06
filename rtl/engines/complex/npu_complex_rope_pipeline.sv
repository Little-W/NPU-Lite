/*
 * Elastic two-stage Qwen split-half RoPE pipeline.
 *
 * Stage 0 evaluates the four signed INT16 products. Stage 1 performs the
 * butterfly, round-to-nearest-even Q1.15 narrowing, and INT16 saturation.
 * Both stages retain their payload while the output is backpressured. With
 * ready asserted the pipeline accepts and retires one pair on every cycle.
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
  input  logic [19:0]        s_dst0_addr_i,
  input  logic [19:0]        s_dst1_addr_i,

  output logic               m_valid_o,
  input  logic               m_ready_i,
  output logic signed [15:0] m_y0_o,
  output logic signed [15:0] m_y1_o,
  output logic [19:0]        m_dst0_addr_o,
  output logic [19:0]        m_dst1_addr_o
);

  logic stage0_valid_q;
  logic signed [31:0] stage0_x0_cos_q;
  logic signed [31:0] stage0_x1_sin_q;
  logic signed [31:0] stage0_x1_cos_q;
  logic signed [31:0] stage0_x0_sin_q;
  logic [19:0] stage0_dst0_addr_q;
  logic [19:0] stage0_dst1_addr_q;

  logic stage1_valid_q;
  logic signed [15:0] stage1_y0_q;
  logic signed [15:0] stage1_y1_q;
  logic [19:0] stage1_dst0_addr_q;
  logic [19:0] stage1_dst1_addr_q;

  wire stage1_ready = !stage1_valid_q || m_ready_i;
  wire stage0_ready = !stage0_valid_q || stage1_ready;
  wire signed [32:0] stage0_sum0 =
    {stage0_x0_cos_q[31], stage0_x0_cos_q} -
    {stage0_x1_sin_q[31], stage0_x1_sin_q};
  wire signed [32:0] stage0_sum1 =
    {stage0_x1_cos_q[31], stage0_x1_cos_q} +
    {stage0_x0_sin_q[31], stage0_x0_sin_q};

  function automatic logic signed [15:0] round_sat_q15(
    input logic signed [32:0] value
  );
    logic [32:0] magnitude;
    logic [17:0] quotient;
    logic [14:0] remainder;
    logic increment;
    logic signed [18:0] rounded;
    begin
      magnitude = value[32] ? (~$unsigned(value) + 1'b1) :
                              $unsigned(value);
      quotient = magnitude[32:15];
      remainder = magnitude[14:0];
      increment = remainder > 15'h4000 ||
                  (remainder == 15'h4000 && quotient[0]);
      rounded = value[32]
        ? -$signed({1'b0, quotient} + {18'd0, increment})
        :  $signed({1'b0, quotient} + {18'd0, increment});
      if (rounded > 19'sd32767)
        round_sat_q15 = 16'sh7fff;
      else if (rounded < -19'sd32768)
        round_sat_q15 = -16'sd32768;
      else
        round_sat_q15 = rounded[15:0];
    end
  endfunction

  assign s_ready_o = stage0_ready;
  assign m_valid_o = stage1_valid_q;
  assign m_y0_o = stage1_y0_q;
  assign m_y1_o = stage1_y1_q;
  assign m_dst0_addr_o = stage1_dst0_addr_q;
  assign m_dst1_addr_o = stage1_dst1_addr_q;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      stage0_valid_q <= 1'b0;
      stage1_valid_q <= 1'b0;
    end else if (clear_i) begin
      stage0_valid_q <= 1'b0;
      stage1_valid_q <= 1'b0;
    end else begin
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
        stage1_y0_q <= round_sat_q15(stage0_sum0);
        stage1_y1_q <= round_sat_q15(stage0_sum1);
        stage1_dst0_addr_q <= stage0_dst0_addr_q;
        stage1_dst1_addr_q <= stage0_dst1_addr_q;
      end
    end
  end

endmodule
