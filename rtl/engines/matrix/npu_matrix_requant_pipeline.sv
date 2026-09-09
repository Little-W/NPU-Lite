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

  /*
   * The affine correction has three independent products.  Keeping all
   * three products and their 64-bit reduction in one clock period made the
   * Direct MQR1 epilogue miss 100 MHz on the target Artix-7.  The terms are
   * therefore registered separately, then the K*za*zb term and final
   * reduction use their own stages.  Input acceptance and result bandwidth
   * remain one complete LANES-wide vector per cycle.
   */
  logic valid_terms_q;
  logic valid_group_q;
  logic valid_correct_q;
  logic valid_product_q;
  logic valid_round_q;
  logic valid_result_q;

  logic signed [31:0] accumulator_terms_q [0:LANES-1];
  logic signed [39:0] activation_correction_terms_q [0:LANES-1];
  logic signed [47:0] weight_correction_terms_q [0:LANES-1];
  logic signed [20:0] group_weight_terms_q [0:LANES-1];
  logic [31:0] multiplier_terms_q [0:LANES-1];
  logic [5:0] shift_terms_q [0:LANES-1];
  logic signed [31:0] prior_result_terms_q [0:LANES-1];

  logic signed [31:0] accumulator_group_q [0:LANES-1];
  logic signed [39:0] activation_correction_group_q [0:LANES-1];
  logic signed [47:0] weight_correction_group_q [0:LANES-1];
  logic signed [52:0] group_correction_group_q [0:LANES-1];
  logic [31:0] multiplier_group_q [0:LANES-1];
  logic [5:0] shift_group_q [0:LANES-1];
  logic signed [31:0] prior_result_group_q [0:LANES-1];

  logic signed [31:0] corrected_q [0:LANES-1];
  logic [31:0] multiplier_correct_q [0:LANES-1];
  logic [5:0] shift_correct_q [0:LANES-1];
  logic signed [31:0] prior_result_correct_q [0:LANES-1];

  logic signed [63:0] product_q [0:LANES-1];
  logic [5:0] shift_product_q [0:LANES-1];
  logic signed [31:0] prior_result_product_q [0:LANES-1];
  logic signed [64:0] rounded_q [0:LANES-1];
  logic signed [31:0] prior_result_round_q [0:LANES-1];
  logic signed [31:0] result_q [0:LANES-1];

  logic signed [31:0] input_zero_point_terms_q;
  logic signed [31:0] output_zero_point_terms_q;
  logic signed [31:0] activation_min_terms_q;
  logic signed [31:0] activation_max_terms_q;
  logic signed [31:0] output_zero_point_group_q;
  logic signed [31:0] activation_min_group_q;
  logic signed [31:0] activation_max_group_q;
  logic signed [31:0] output_zero_point_correct_q;
  logic signed [31:0] activation_min_correct_q;
  logic signed [31:0] activation_max_correct_q;
  logic signed [31:0] output_zero_point_product_q;
  logic signed [31:0] activation_min_product_q;
  logic signed [31:0] activation_max_product_q;
  logic signed [31:0] output_zero_point_round_q;
  logic signed [31:0] activation_min_round_q;
  logic signed [31:0] activation_max_round_q;

  for (genvar lane = 0; lane < LANES; lane++) begin : g_lane
    logic signed [31:0] accumulator_value;
    logic signed [31:0] activation_sum_value;
    logic signed [15:0] weight_sum_value;
    logic signed [7:0] weight_zero_point_value;
    logic signed [39:0] activation_correction_next;
    logic signed [47:0] weight_correction_next;
    logic signed [20:0] group_weight_next;
    logic signed [52:0] group_correction_next;
    logic signed [63:0] accumulator_group_wide;
    logic signed [63:0] activation_correction_group_wide;
    logic signed [63:0] weight_correction_group_wide;
    logic signed [63:0] group_correction_group_wide;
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
    logic signed [64:0] prior_result_round_wide;
    logic signed [64:0] output_zero_point_round_wide;
    logic signed [64:0] activation_min_round_wide;
    logic signed [64:0] activation_max_round_wide;
    logic signed [64:0] offset_value;
    logic signed [31:0] result_next;

    always @* begin
      accumulator_value = accumulator_i[lane*32 +: 32];
      activation_sum_value = activation_sum_i[lane*32 +: 32];
      weight_sum_value = weight_sum_i[lane*16 +: 16];
      weight_zero_point_value = weight_zero_point_i[lane*8 +: 8];
      activation_correction_next =
        weight_zero_point_value * activation_sum_value;
      weight_correction_next = input_zero_point_i * weight_sum_value;
      group_weight_next =
        $signed({1'b0, group_size_i}) * weight_zero_point_value;
      group_correction_next =
        input_zero_point_terms_q * group_weight_terms_q[lane];
      accumulator_group_wide = {
        {32{accumulator_group_q[lane][31]}}, accumulator_group_q[lane]
      };
      activation_correction_group_wide = {
        {24{activation_correction_group_q[lane][39]}},
        activation_correction_group_q[lane]
      };
      weight_correction_group_wide = {
        {16{weight_correction_group_q[lane][47]}},
        weight_correction_group_q[lane]
      };
      group_correction_group_wide = {
        {11{group_correction_group_q[lane][52]}},
        group_correction_group_q[lane]
      };
      corrected_next = accumulator_group_wide
        - activation_correction_group_wide
        - weight_correction_group_wide
        + group_correction_group_wide;
      if (corrected_next > $signed(64'sh0000_0000_7fff_ffff))
        corrected_saturated = 32'sh7fff_ffff;
      else if (corrected_next < $signed(64'shffff_ffff_8000_0000))
        corrected_saturated = 32'sh8000_0000;
      else
        corrected_saturated = corrected_next[31:0];
      product_next = corrected_q[lane]
        * $signed(multiplier_correct_q[lane]);

      product_magnitude = product_q[lane][63]
        ? (~$unsigned(product_q[lane]) + 1'b1)
        : $unsigned(product_q[lane]);
      quotient = product_magnitude >> shift_product_q[lane];
      remainder_mask = (64'd1 << shift_product_q[lane]) - 1'b1;
      remainder = product_magnitude & remainder_mask;
      halfway = 64'd1 << (shift_product_q[lane] - 1'b1);
      increment = remainder > halfway ||
        (remainder == halfway && quotient[0]);
      rounded_signed = product_q[lane][63]
        ? -$signed({1'b0, quotient + {{63{1'b0}}, increment}})
        : $signed({1'b0, quotient + {{63{1'b0}}, increment}});
      prior_result_round_wide = {
        {33{prior_result_round_q[lane][31]}}, prior_result_round_q[lane]
      };
      output_zero_point_round_wide = {
        {33{output_zero_point_round_q[31]}}, output_zero_point_round_q
      };
      activation_min_round_wide = {
        {33{activation_min_round_q[31]}}, activation_min_round_q
      };
      activation_max_round_wide = {
        {33{activation_max_round_q[31]}}, activation_max_round_q
      };
      offset_value = rounded_q[lane]
        + prior_result_round_wide
        + output_zero_point_round_wide;
      if (offset_value < activation_min_round_wide)
        result_next = activation_min_round_q;
      else if (offset_value > activation_max_round_wide)
        result_next = activation_max_round_q;
      else
        result_next = offset_value[31:0];
    end

    always_ff @(posedge clk_i) begin
      if (valid_i) begin
        accumulator_terms_q[lane] <= accumulator_value;
        activation_correction_terms_q[lane] <= activation_correction_next;
        weight_correction_terms_q[lane] <= weight_correction_next;
        group_weight_terms_q[lane] <= group_weight_next;
        multiplier_terms_q[lane] <= multiplier_i[lane*32 +: 32];
        shift_terms_q[lane] <= shift_i[lane*6 +: 6];
        prior_result_terms_q[lane] <= prior_result_i[lane*32 +: 32];
      end
      if (valid_terms_q) begin
        accumulator_group_q[lane] <= accumulator_terms_q[lane];
        activation_correction_group_q[lane] <=
          activation_correction_terms_q[lane];
        weight_correction_group_q[lane] <=
          weight_correction_terms_q[lane];
        group_correction_group_q[lane] <= group_correction_next;
        multiplier_group_q[lane] <= multiplier_terms_q[lane];
        shift_group_q[lane] <= shift_terms_q[lane];
        prior_result_group_q[lane] <= prior_result_terms_q[lane];
      end
      if (valid_group_q) begin
        corrected_q[lane] <= corrected_saturated;
        multiplier_correct_q[lane] <= multiplier_group_q[lane];
        shift_correct_q[lane] <= shift_group_q[lane];
        prior_result_correct_q[lane] <= prior_result_group_q[lane];
      end
      if (valid_correct_q) begin
        product_q[lane] <= product_next;
        shift_product_q[lane] <= shift_correct_q[lane];
        prior_result_product_q[lane] <= prior_result_correct_q[lane];
      end
      if (valid_product_q) begin
        rounded_q[lane] <= rounded_signed;
        prior_result_round_q[lane] <= prior_result_product_q[lane];
      end
      if (valid_round_q)
        result_q[lane] <= result_next;
    end

    assign result_o[lane*32 +: 32] = result_q[lane];
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      valid_terms_q <= 1'b0;
      valid_group_q <= 1'b0;
      valid_correct_q <= 1'b0;
      valid_product_q <= 1'b0;
      valid_round_q <= 1'b0;
      valid_result_q <= 1'b0;
    end else if (flush_i) begin
      valid_terms_q <= 1'b0;
      valid_group_q <= 1'b0;
      valid_correct_q <= 1'b0;
      valid_product_q <= 1'b0;
      valid_round_q <= 1'b0;
      valid_result_q <= 1'b0;
    end else begin
      valid_terms_q <= valid_i;
      valid_group_q <= valid_terms_q;
      valid_correct_q <= valid_group_q;
      valid_product_q <= valid_correct_q;
      valid_round_q <= valid_product_q;
      valid_result_q <= valid_round_q;
    end
  end

  always_ff @(posedge clk_i) begin
    if (valid_i) begin
      input_zero_point_terms_q <= input_zero_point_i;
      output_zero_point_terms_q <= output_zero_point_i;
      activation_min_terms_q <= activation_min_i;
      activation_max_terms_q <= activation_max_i;
    end
    if (valid_terms_q) begin
      output_zero_point_group_q <= output_zero_point_terms_q;
      activation_min_group_q <= activation_min_terms_q;
      activation_max_group_q <= activation_max_terms_q;
    end
    if (valid_group_q) begin
      output_zero_point_correct_q <= output_zero_point_group_q;
      activation_min_correct_q <= activation_min_group_q;
      activation_max_correct_q <= activation_max_group_q;
    end
    if (valid_correct_q) begin
      output_zero_point_product_q <= output_zero_point_correct_q;
      activation_min_product_q <= activation_min_correct_q;
      activation_max_product_q <= activation_max_correct_q;
    end
    if (valid_product_q) begin
      output_zero_point_round_q <= output_zero_point_product_q;
      activation_min_round_q <= activation_min_product_q;
      activation_max_round_q <= activation_max_product_q;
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
