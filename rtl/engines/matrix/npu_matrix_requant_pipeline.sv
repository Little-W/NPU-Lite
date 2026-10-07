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
  parameter int unsigned LANES = 32,
  parameter int unsigned ACTIVATION_SUM_BITS = 32,
  /* Specialized LLM profiles use symmetric per-token A8 (za=0).  Keep the
   * general affine path as the default for all existing integrations. */
  parameter bit ASSUME_ZERO_INPUT_ZERO_POINT = 1'b0,
  /* The standard MQR1 Q31 ABI stores a normalized positive multiplier with
   * seven low zero bits.  This optional specialization computes the exact
   * 24-bit significand product and restores those seven zeros after multiply. */
  parameter bit ASSUME_Q31_LOW7_ZERO = 1'b0,
  localparam int unsigned ACTIVATION_DELTA_BITS = ACTIVATION_SUM_BITS + 1,
  localparam int unsigned ACTIVATION_CORRECTION_BITS =
    ACTIVATION_DELTA_BITS + 8,
  localparam int unsigned CORRECTED_BITS =
    (ACTIVATION_SUM_BITS <= 21) ? 33 : 40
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
  logic valid_rounded_q;
  logic valid_result_q;

  logic signed [31:0] accumulator_terms_q [0:LANES-1];
  logic signed [ACTIVATION_SUM_BITS-1:0] activation_sum_terms_q [0:LANES-1];
  logic signed [23:0] weight_correction_terms_q [0:LANES-1];
  logic signed [7:0] weight_zero_point_terms_q [0:LANES-1];
  logic [31:0] multiplier_terms_q [0:LANES-1];
  logic [5:0] shift_terms_q [0:LANES-1];
  logic signed [31:0] prior_result_terms_q [0:LANES-1];

  logic signed [31:0] accumulator_group_q [0:LANES-1];
  logic signed [ACTIVATION_CORRECTION_BITS-1:0] activation_correction_group_q [0:LANES-1];
  logic signed [23:0] weight_correction_group_q [0:LANES-1];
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
  /* The product quotient is consumed only after adding two signed INT32
   * offsets. Values outside [-2^34, 2^34-1] cannot return to INT32 range,
   * so keep its low 35 bits plus predecoded overflow/sign flags. This avoids
   * carrying a 64-bit quotient per lane into the round stage. */
  logic signed [34:0] quotient_low_round_q [0:LANES-1];
  logic quotient_overflow_round_q [0:LANES-1];
  logic quotient_negative_round_q [0:LANES-1];
  logic increment_round_q [0:LANES-1];
  logic signed [34:0] rounded_q [0:LANES-1];
  logic signed [31:0] prior_result_round_q [0:LANES-1];
  logic signed [31:0] prior_result_rounded_q [0:LANES-1];
  logic signed [31:0] result_q [0:LANES-1];

  logic signed [20:0] group_zero_scale_input;
  logic signed [20:0] group_zero_scale_q;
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
  logic signed [31:0] output_zero_point_rounded_q;
  logic signed [31:0] activation_min_rounded_q;
  logic signed [31:0] activation_max_rounded_q;

  for (genvar lane = 0; lane < LANES; lane++) begin : g_lane
    logic signed [31:0] accumulator_value;
    logic signed [ACTIVATION_SUM_BITS-1:0] activation_sum_value;
    logic signed [15:0] weight_sum_value;
    logic signed [7:0] weight_zero_point_value;
    logic signed [ACTIVATION_DELTA_BITS-1:0] activation_delta_next;
    logic signed [ACTIVATION_CORRECTION_BITS-1:0] activation_correction_next;
    logic signed [23:0] weight_correction_next;
    logic signed [CORRECTED_BITS-1:0] accumulator_group_wide;
    logic signed [CORRECTED_BITS-1:0] activation_correction_group_wide;
    logic signed [CORRECTED_BITS-1:0] weight_correction_group_wide;
    logic signed [CORRECTED_BITS-1:0] corrected_next;
    logic signed [31:0] corrected_saturated;
    logic signed [63:0] product_next;
    logic signed [56:0] product_m24_next;
    logic signed [63:0] quotient_product_next;
    logic [62:0] product_sign_mismatch;
    logic [63:0] product_sign_mismatch_prefix;
    logic [5:0] overflow_check_index;
    logic quotient_overflow_next;
    logic [6:0] byte_any;
    logic [7:0] byte_prefix;
    logic [7:0] round_byte;
    logic [7:0] round_partial;
    logic [2:0] round_byte_index;
    logic [2:0] round_byte_bit;
    logic [5:0] round_lsb_index;
    logic [3:0] round_partial_shift;
    logic guard_bit;
    logic sticky_bit;
    logic increment;
    logic guard_product_next;
    logic sticky_product_next;
    logic increment_product_next;
    logic signed [34:0] quotient_low_plus_increment;
    logic signed [34:0] rounded_signed;
    logic signed [35:0] rounded_wide;
    logic signed [35:0] prior_result_round_wide;
    logic signed [35:0] output_zero_point_round_wide;
    logic signed [35:0] activation_min_round_wide;
    logic signed [35:0] activation_max_round_wide;
    logic signed [35:0] offset_value;
    logic signed [31:0] result_next;

    always @* begin
      accumulator_value = accumulator_i[lane*32 +: 32];
      activation_sum_value = $signed(activation_sum_i[lane*32 +: ACTIVATION_SUM_BITS]);
      weight_sum_value = weight_sum_i[lane*16 +: 16];
      weight_zero_point_value = weight_zero_point_i[lane*8 +: 8];
      if (ASSUME_ZERO_INPUT_ZERO_POINT)
        activation_delta_next = $signed({
          activation_sum_terms_q[lane][ACTIVATION_SUM_BITS-1],
          activation_sum_terms_q[lane]
        });
      else
        activation_delta_next =
          $signed({activation_sum_terms_q[lane][ACTIVATION_SUM_BITS-1],
                   activation_sum_terms_q[lane]})
          - $signed({{(ACTIVATION_DELTA_BITS-21){group_zero_scale_q[20]}},
                     group_zero_scale_q});
      activation_correction_next = weight_zero_point_terms_q[lane] *
                                   activation_delta_next;
      if (ASSUME_ZERO_INPUT_ZERO_POINT)
        weight_correction_next = 24'sd0;
      else
        weight_correction_next =
          $signed(input_zero_point_i[7:0]) * weight_sum_value;
      accumulator_group_wide = {
        {(CORRECTED_BITS-32){accumulator_group_q[lane][31]}},
        accumulator_group_q[lane]
      };
      activation_correction_group_wide = {
        {(CORRECTED_BITS-ACTIVATION_CORRECTION_BITS){
          activation_correction_group_q[lane][ACTIVATION_CORRECTION_BITS-1]}},
        activation_correction_group_q[lane]
      };
      weight_correction_group_wide = {
        {(CORRECTED_BITS-24){weight_correction_group_q[lane][23]}},
        weight_correction_group_q[lane]
      };
      corrected_next = accumulator_group_wide
        - activation_correction_group_wide
        - weight_correction_group_wide;
      if (corrected_next > $signed({{(CORRECTED_BITS-32){1'b0}}, 32'h7fff_ffff}))
        corrected_saturated = 32'sh7fff_ffff;
      else if (corrected_next < $signed({{(CORRECTED_BITS-32){1'b1}}, 32'h8000_0000}))
        corrected_saturated = 32'sh8000_0000;
      else
        corrected_saturated = corrected_next[31:0];
      if (ASSUME_Q31_LOW7_ZERO) begin
        product_m24_next = $signed(corrected_q[lane]) *
          $signed({1'b0, multiplier_correct_q[lane][30:7]});
        product_next = {product_m24_next, 7'b0};
      end else begin
        product_m24_next = 57'sd0;
        product_next = corrected_q[lane]
          * $signed(multiplier_correct_q[lane]);
      end

      quotient_product_next = $signed(product_q[lane]) >>> shift_product_q[lane];
      product_sign_mismatch = product_q[lane][62:0] ^
        {63{product_q[lane][63]}};
      product_sign_mismatch_prefix[63] = 1'b0;
      for (integer mismatch_index = 62; mismatch_index >= 0;
           mismatch_index = mismatch_index - 1)
        product_sign_mismatch_prefix[mismatch_index] =
          product_sign_mismatch_prefix[mismatch_index+1] |
          product_sign_mismatch[mismatch_index];
      overflow_check_index = shift_product_q[lane] + 6'd34;
      quotient_overflow_next = (shift_product_q[lane] < 6'd29) &&
        product_sign_mismatch_prefix[overflow_check_index];
      guard_product_next = 1'b0;
      byte_any = 8'd0;
      byte_prefix = 8'd0;
      for (integer byte_index = 0; byte_index < 7; byte_index++) begin
        byte_any[byte_index] = |product_q[lane][byte_index*8 +: 8];
        byte_prefix[byte_index+1] = byte_prefix[byte_index] |
                                    byte_any[byte_index];
      end
      round_byte = 8'd0;
      round_partial = 8'd0;
      round_byte_index = 3'd0;
      round_byte_bit = 3'd0;
      round_lsb_index = 6'd0;
      round_partial_shift = 4'd8;
      sticky_product_next = 1'b0;
      if (shift_product_q[lane] != 0) begin
        round_lsb_index = shift_product_q[lane] - 6'd1;
        round_byte_index = round_lsb_index[5:3];
        round_byte_bit = round_lsb_index[2:0];
        round_byte = 8'(product_q[lane] >> {round_byte_index, 3'b000});
        round_partial_shift = 4'd8 - {1'b0, round_byte_bit};
        round_partial = round_byte << round_partial_shift;
        guard_product_next = round_byte[round_byte_bit];
        sticky_product_next = byte_prefix[round_byte_index] |
                              (|round_partial);
      end
      increment_product_next = guard_product_next &&
        (sticky_product_next || quotient_product_next[0]);
      increment = increment_round_q[lane];
      quotient_low_plus_increment = $signed(quotient_low_round_q[lane]) +
        $signed({34'd0, increment});
      rounded_signed = '0;
      if (quotient_overflow_round_q[lane]) begin
        if (quotient_negative_round_q[lane])
          rounded_signed = -35'sd17179869184;
        else
          rounded_signed = 35'sd17179869183;
      end else begin
        if (!quotient_negative_round_q[lane] &&
            quotient_low_plus_increment[34])
          rounded_signed = 35'sd17179869183;
        else
          rounded_signed = quotient_low_plus_increment;
      end
      rounded_wide = {
        {1{rounded_q[lane][34]}}, rounded_q[lane]
      };
      prior_result_round_wide = {
        {4{prior_result_rounded_q[lane][31]}}, prior_result_rounded_q[lane]
      };
      output_zero_point_round_wide = {
        {4{output_zero_point_rounded_q[31]}}, output_zero_point_rounded_q
      };
      activation_min_round_wide = {
        {4{activation_min_rounded_q[31]}}, activation_min_rounded_q
      };
      activation_max_round_wide = {
        {4{activation_max_rounded_q[31]}}, activation_max_rounded_q
      };
      offset_value = rounded_wide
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
        activation_sum_terms_q[lane] <= activation_sum_value;
        weight_correction_terms_q[lane] <= weight_correction_next;
        weight_zero_point_terms_q[lane] <= weight_zero_point_value;
        multiplier_terms_q[lane] <= multiplier_i[lane*32 +: 32];
        shift_terms_q[lane] <= shift_i[lane*6 +: 6];
        prior_result_terms_q[lane] <= prior_result_i[lane*32 +: 32];
      end
      if (valid_terms_q) begin
        accumulator_group_q[lane] <= accumulator_terms_q[lane];
        activation_correction_group_q[lane] <= activation_correction_next;
        weight_correction_group_q[lane] <=
          weight_correction_terms_q[lane];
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
        quotient_low_round_q[lane] <= quotient_product_next[34:0];
        quotient_overflow_round_q[lane] <= quotient_overflow_next;
        quotient_negative_round_q[lane] <= product_q[lane][63];
        increment_round_q[lane] <= increment_product_next;
        prior_result_round_q[lane] <= prior_result_product_q[lane];
      end
      if (valid_round_q)
        rounded_q[lane] <= rounded_signed;
      /* The payload register is intentionally free-running; valid_rounded_q
       * qualifies its value and avoids one enable mux per output lane. */
      prior_result_rounded_q[lane] <= prior_result_round_q[lane];
      if (valid_rounded_q)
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
      valid_rounded_q <= 1'b0;
      valid_result_q <= 1'b0;
    end else if (flush_i) begin
      valid_terms_q <= 1'b0;
      valid_group_q <= 1'b0;
      valid_correct_q <= 1'b0;
      valid_product_q <= 1'b0;
      valid_round_q <= 1'b0;
      valid_rounded_q <= 1'b0;
      valid_result_q <= 1'b0;
    end else begin
      valid_terms_q <= valid_i;
      valid_group_q <= valid_terms_q;
      valid_correct_q <= valid_group_q;
      valid_product_q <= valid_correct_q;
      valid_round_q <= valid_product_q;
      valid_rounded_q <= valid_round_q;
      valid_result_q <= valid_rounded_q;
    end
  end

  /* The Direct controller validates input_zero_point_i as sign-extended
   * INT8 before issuing this pipeline. K and za are common to every output
   * lane, so form their 21-bit product once, then apply each lane's signed
   * INT8 weight zero point. This preserves K*za*zb while avoiding repeated
   * wide multiplies; the 32-bit port remains for ABI compatibility. */
  assign group_zero_scale_input = ASSUME_ZERO_INPUT_ZERO_POINT
    ? 21'sd0
    : $signed({1'b0, group_size_i}) * $signed(input_zero_point_i[7:0]);

  always_ff @(posedge clk_i) begin
    if (valid_i) begin
      group_zero_scale_q <= group_zero_scale_input;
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
    if (valid_round_q) begin
      output_zero_point_rounded_q <= output_zero_point_round_q;
      activation_min_rounded_q <= activation_min_round_q;
      activation_max_rounded_q <= activation_max_round_q;
    end
  end

  assign valid_o = valid_result_q;

`ifndef SYNTHESIS
  always_ff @(posedge clk_i) begin
    if (valid_i) begin
      if (ASSUME_ZERO_INPUT_ZERO_POINT && input_zero_point_i != 0)
        $fatal(1, "symmetric-A8 requant profile requires input zero point zero");
      if (input_zero_point_i[31:8] != {24{input_zero_point_i[7]}})
        $fatal(1, "Matrix requant input zero point must be sign-extended INT8");
      for (integer lane = 0; lane < LANES; lane++) begin
        if (multiplier_i[lane*32 +: 32] == 0 ||
            multiplier_i[lane*32 + 31] ||
            shift_i[lane*6 +: 6] == 0)
          $fatal(1, "Matrix requant multiplier/shift is invalid");
        if (ASSUME_Q31_LOW7_ZERO &&
            (!multiplier_i[lane*32 + 30] ||
             multiplier_i[lane*32 +: 7] != 7'd0))
          $fatal(1, "Q31 low-7 specialization requires normalized M24 multiplier");
      end
      if (ACTIVATION_SUM_BITS < 32) begin
        for (integer lane = 0; lane < LANES; lane++) begin
          if (activation_sum_i[lane*32 +: 32] !=
              {{(32-ACTIVATION_SUM_BITS){activation_sum_i[lane*32+ACTIVATION_SUM_BITS-1]}},
               activation_sum_i[lane*32 +: ACTIVATION_SUM_BITS]})
            $fatal(1, "activation sum exceeds configured signed width");
        end
      end
      if (activation_min_i > activation_max_i)
        $fatal(1, "Matrix requant activation interval is invalid");
    end
  end
`endif

endmodule
