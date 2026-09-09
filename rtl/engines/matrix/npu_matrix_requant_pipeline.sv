/*
 * Fully pipelined Matrix affine epilogue.
 *
 * One lane accepts one INT32 accumulator every cycle.  LANES defaults to the
 * Direct array's output-pair bandwidth: two columns for each of sixteen rows.
 * The zero-point correction implements
 *   dot(a-za,b-zb) = dot(a,b) - zb*sum(a) - za*sum(b) + K*za*zb.
 * The following stages multiply by a positive fixed-point coefficient,
 * round to nearest even, add the output zero point and saturate to the
 * configured activation interval.  There is no dependency on Complex.
 */
module npu_matrix_requant_pipeline #(
  parameter int unsigned LANES = 32
) (
  input  logic                         clk_i,
  input  logic                         reset_n,
  input  logic                         flush_i,
  input  logic                         valid_i,
  input  logic signed [LANES*32-1:0]   accumulator_i,
  input  logic signed [LANES*32-1:0]   activation_sum_i,
  input  logic signed [LANES*16-1:0]   weight_sum_i,
  input  logic signed [LANES*8-1:0]    weight_zero_point_i,
  input  logic signed [LANES*32-1:0]   prior_result_i,
  input  logic        [LANES*32-1:0]   multiplier_i,
  input  logic        [LANES*6-1:0]    shift_i,
  input  logic signed [31:0]           input_zero_point_i,
  input  logic        [12:0]           group_size_i,
  input  logic signed [31:0]           output_zero_point_i,
  input  logic signed [31:0]           activation_min_i,
  input  logic signed [31:0]           activation_max_i,
  output logic                         valid_o,
  output logic signed [LANES*32-1:0]   result_o
);

  logic valid_correct_q;
  logic valid_product_q;
  logic valid_result_q;
  logic signed [31:0] corrected_q [0:LANES-1];
  logic signed [63:0] product_q [0:LANES-1];
  logic [31:0] multiplier_q [0:LANES-1];
  logic [5:0] shift_correct_q [0:LANES-1];
  logic [5:0] shift_q [0:LANES-1];
  logic signed [31:0] output_zero_point_q;
  logic signed [31:0] activation_min_q;
  logic signed [31:0] activation_max_q;
  logic signed [31:0] prior_result_correct_q [0:LANES-1];
  logic signed [31:0] prior_result_q [0:LANES-1];
  logic signed [31:0] output_zero_point_qq;
  logic signed [31:0] activation_min_qq;
  logic signed [31:0] activation_max_qq;
  logic signed [31:0] result_q [0:LANES-1];

  for (genvar lane = 0; lane < LANES; lane++) begin : g_lane
    logic signed [31:0] accumulator_value;
    logic signed [31:0] activation_sum_value;
    logic signed [15:0] weight_sum_value;
    logic signed [7:0] weight_zero_point_value;
    logic signed [63:0] accumulator_wide;
    logic signed [63:0] activation_sum_wide;
    logic signed [63:0] weight_sum_wide;
    logic signed [63:0] weight_zero_point_wide;
    logic signed [63:0] input_zero_point_wide;
    logic signed [63:0] group_size_wide;
    logic signed [63:0] corrected_next;
    logic signed [31:0] corrected_saturated;
    logic signed [63:0] product_next;
    logic [63:0] product_magnitude;
    logic [63:0] quotient;
    logic [63:0] remainder;
    logic [63:0] remainder_mask;
    logic [63:0] halfway;
    logic increment;
    logic signed [64:0] rounded_signed;
    logic signed [64:0] offset_value;
    logic signed [31:0] result_next;

    always @* begin
      accumulator_value = accumulator_i[lane*32 +: 32];
      activation_sum_value = activation_sum_i[lane*32 +: 32];
      weight_sum_value = weight_sum_i[lane*16 +: 16];
      weight_zero_point_value = weight_zero_point_i[lane*8 +: 8];
      accumulator_wide = {{32{accumulator_value[31]}}, accumulator_value};
      activation_sum_wide =
        {{32{activation_sum_value[31]}}, activation_sum_value};
      weight_sum_wide = {{48{weight_sum_value[15]}}, weight_sum_value};
      weight_zero_point_wide =
        {{56{weight_zero_point_value[7]}}, weight_zero_point_value};
      input_zero_point_wide =
        {{32{input_zero_point_i[31]}}, input_zero_point_i};
      group_size_wide = {51'd0, group_size_i};
      corrected_next = accumulator_wide
        - weight_zero_point_wide * activation_sum_wide
        - input_zero_point_wide * weight_sum_wide
        + group_size_wide * input_zero_point_wide * weight_zero_point_wide;
      if (corrected_next > $signed(64'sh0000_0000_7fff_ffff))
        corrected_saturated = 32'sh7fff_ffff;
      else if (corrected_next < $signed(64'shffff_ffff_8000_0000))
        corrected_saturated = 32'sh8000_0000;
      else
        corrected_saturated = corrected_next[31:0];
      product_next = corrected_q[lane]
        * $signed(multiplier_q[lane]);

      product_magnitude = product_q[lane][63]
        ? (~$unsigned(product_q[lane]) + 1'b1)
        : $unsigned(product_q[lane]);
      quotient = product_magnitude >> shift_q[lane];
      remainder_mask = (64'd1 << shift_q[lane]) - 1'b1;
      remainder = product_magnitude & remainder_mask;
      halfway = 64'd1 << (shift_q[lane] - 1'b1);
      increment = remainder > halfway ||
        (remainder == halfway && quotient[0]);
      rounded_signed = product_q[lane][63]
        ? -$signed({1'b0, quotient + {{63{1'b0}}, increment}})
        : $signed({1'b0, quotient + {{63{1'b0}}, increment}});
      offset_value = rounded_signed
        + {{33{prior_result_q[lane][31]}}, prior_result_q[lane]}
        + {{33{output_zero_point_qq[31]}}, output_zero_point_qq};
      if (offset_value < $signed(
          {{33{activation_min_qq[31]}}, activation_min_qq}))
        result_next = activation_min_qq;
      else if (offset_value > $signed(
               {{33{activation_max_qq[31]}}, activation_max_qq}))
        result_next = activation_max_qq;
      else
        result_next = offset_value[31:0];
    end

    always_ff @(posedge clk_i) begin
      if (valid_i) begin
        corrected_q[lane] <= corrected_saturated;
        multiplier_q[lane] <= multiplier_i[lane*32 +: 32];
        shift_correct_q[lane] <= shift_i[lane*6 +: 6];
        prior_result_correct_q[lane] <= prior_result_i[lane*32 +: 32];
      end
      if (valid_correct_q) begin
        product_q[lane] <= product_next;
        shift_q[lane] <= shift_correct_q[lane];
        prior_result_q[lane] <= prior_result_correct_q[lane];
      end
      if (valid_product_q)
        result_q[lane] <= result_next;
    end

    assign result_o[lane*32 +: 32] = result_q[lane];
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      valid_correct_q <= 1'b0;
      valid_product_q <= 1'b0;
      valid_result_q <= 1'b0;
    end else if (flush_i) begin
      valid_correct_q <= 1'b0;
      valid_product_q <= 1'b0;
      valid_result_q <= 1'b0;
    end else begin
      valid_correct_q <= valid_i;
      valid_product_q <= valid_correct_q;
      valid_result_q <= valid_product_q;
    end
  end

  always_ff @(posedge clk_i) begin
    if (valid_i) begin
      output_zero_point_q <= output_zero_point_i;
      activation_min_q <= activation_min_i;
      activation_max_q <= activation_max_i;
    end
    if (valid_correct_q) begin
      output_zero_point_qq <= output_zero_point_q;
      activation_min_qq <= activation_min_q;
      activation_max_qq <= activation_max_q;
    end
  end

  assign valid_o = valid_result_q;

`ifndef SYNTHESIS
  always_ff @(posedge clk_i) begin
    if (valid_i) begin
      for (integer lane = 0; lane < LANES; lane++) begin
        if (multiplier_i[lane*32 +: 32] == 0 ||
            multiplier_i[lane*32 + 31] ||
            shift_i[lane*6 +: 6] == 0)
          $fatal(1, "Matrix requant multiplier/shift is invalid");
      end
      if (activation_min_i > activation_max_i)
        $fatal(1, "Matrix requant activation interval is invalid");
    end
  end
`endif

endmodule
