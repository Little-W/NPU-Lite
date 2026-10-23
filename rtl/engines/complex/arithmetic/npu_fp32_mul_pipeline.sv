// 通用FP32乘法流水：EXP的独立RNE阶段与算术参考共同复用，不改变FP32乘法规则。
/* IEEE-754 binary32 multiplier with one accepted operation per cycle.
 *
 * The eight elastic stages capture the request, prepare optional signed INT32
 * conversion, round/pack that conversion, classify and normalize subnormals,
 * multiply significands, select the product scale, prepare product rounding,
 * and round/pack. INT32
 * conversion is used by the
 * Complex FP32_MAC instruction to consume raw Matrix INT32 accumulators
 * without involving the scalar CPU.
 */
module npu_fp32_mul_pipeline #(
  parameter int unsigned TAG_WIDTH = 20
) (
  input  logic                 clk_i,
  input  logic                 reset_n,
  input  logic                 clear_i,
  input  logic                 s_valid_i,
  output logic                 s_ready_o,
  input  logic [31:0]          s_lhs_i,
  input  logic [31:0]          s_rhs_i,
  input  logic                 s_lhs_i32_i,
  input  logic [TAG_WIDTH-1:0] s_tag_i,
  output logic                 m_valid_o,
  input  logic                 m_ready_i,
  output logic [31:0]          m_result_o,
  output logic [TAG_WIDTH-1:0] m_tag_o
);
  import npu_engine_pkg::*;

  logic vin_q, vprep_q, v0_q, v1_q, v2_q, vshift_q, v3_q, v4_q;
  wire r4 = !v4_q || m_ready_i;
  wire r3 = !v3_q || r4;
  wire rshift = !vshift_q || r3;
  wire r2 = !v2_q || rshift;
  wire r1 = !v1_q || r2;
  wire r0 = !v0_q || r1;
  wire rprep = !vprep_q || r0;
  wire rin = !vin_q || rprep;
  assign s_ready_o = rin;
  assign m_valid_o = v4_q;

  logic [31:0] raw_lhs_in_q, raw_rhs_in_q;
  logic lhs_i32_in_q;
  logic [TAG_WIDTH-1:0] tag_in_q;
  logic [31:0] raw_lhs_prep_q, raw_rhs_prep_q;
  logic lhs_i32_prep_q, lhs_sign_prep_q;
  logic [31:0] lhs_magnitude_prep_q;
  logic [4:0] lhs_msb_prep_q;
  logic [TAG_WIDTH-1:0] tag_prep_q;
  logic [31:0] lhs0_q, rhs0_q;
  logic [TAG_WIDTH-1:0] tag0_q;

  logic special1_q;
  logic [31:0] special_result1_q;
  logic result_sign1_q;
  logic [23:0] lhs_mant1_q, rhs_mant1_q;
  logic signed [10:0] lhs_exp1_q, rhs_exp1_q;
  logic [TAG_WIDTH-1:0] tag1_q;

  logic special2_q;
  logic [31:0] special_result2_q;
  logic result_sign2_q;
  logic [47:0] product2_q;
  logic signed [11:0] result_exp2_q;
  logic [TAG_WIDTH-1:0] tag2_q;

  logic special_shift_q, subnormal_shift_q, zero_shift_q;
  logic [31:0] special_result_shift_q;
  logic result_sign_shift_q;
  logic [47:0] product_shift_q;
  logic signed [11:0] result_exp_shift_q;
  logic [5:0] shift_amount_q;
  logic [TAG_WIDTH-1:0] tag_shift_q;

  logic special3_q, subnormal3_q, zero3_q;
  logic [31:0] special_result3_q;
  logic result_sign3_q;
  logic signed [11:0] result_exp3_q;
  logic [23:0] mantissa3_q;
  logic increment3_q;
  logic [TAG_WIDTH-1:0] tag3_q;

  logic [31:0] result4_q;
  logic [TAG_WIDTH-1:0] tag4_q;
  assign m_result_o = result4_q;
  assign m_tag_o = tag4_q;

  function automatic logic [4:0] highest_one32(input logic [31:0] value);
    unique casez (value)
      32'b1???????????????????????????????: highest_one32 = 5'd31;
      32'b01??????????????????????????????: highest_one32 = 5'd30;
      32'b001?????????????????????????????: highest_one32 = 5'd29;
      32'b0001????????????????????????????: highest_one32 = 5'd28;
      32'b00001???????????????????????????: highest_one32 = 5'd27;
      32'b000001??????????????????????????: highest_one32 = 5'd26;
      32'b0000001?????????????????????????: highest_one32 = 5'd25;
      32'b00000001????????????????????????: highest_one32 = 5'd24;
      32'b000000001???????????????????????: highest_one32 = 5'd23;
      32'b0000000001??????????????????????: highest_one32 = 5'd22;
      32'b00000000001?????????????????????: highest_one32 = 5'd21;
      32'b000000000001????????????????????: highest_one32 = 5'd20;
      32'b0000000000001???????????????????: highest_one32 = 5'd19;
      32'b00000000000001??????????????????: highest_one32 = 5'd18;
      32'b000000000000001?????????????????: highest_one32 = 5'd17;
      32'b0000000000000001????????????????: highest_one32 = 5'd16;
      32'b00000000000000001???????????????: highest_one32 = 5'd15;
      32'b000000000000000001??????????????: highest_one32 = 5'd14;
      32'b0000000000000000001?????????????: highest_one32 = 5'd13;
      32'b00000000000000000001????????????: highest_one32 = 5'd12;
      32'b000000000000000000001???????????: highest_one32 = 5'd11;
      32'b0000000000000000000001??????????: highest_one32 = 5'd10;
      32'b00000000000000000000001?????????: highest_one32 = 5'd9;
      32'b000000000000000000000001????????: highest_one32 = 5'd8;
      32'b0000000000000000000000001???????: highest_one32 = 5'd7;
      32'b00000000000000000000000001??????: highest_one32 = 5'd6;
      32'b000000000000000000000000001?????: highest_one32 = 5'd5;
      32'b0000000000000000000000000001????: highest_one32 = 5'd4;
      32'b00000000000000000000000000001???: highest_one32 = 5'd3;
      32'b000000000000000000000000000001??: highest_one32 = 5'd2;
      32'b0000000000000000000000000000001?: highest_one32 = 5'd1;
      default: highest_one32 = 5'd0;
    endcase
  endfunction

  function automatic logic [4:0] normalize_shift24(input logic [23:0] value);
    unique casez (value)
      24'b1???????????????????????: normalize_shift24 = 5'd0;
      24'b01??????????????????????: normalize_shift24 = 5'd1;
      24'b001?????????????????????: normalize_shift24 = 5'd2;
      24'b0001????????????????????: normalize_shift24 = 5'd3;
      24'b00001???????????????????: normalize_shift24 = 5'd4;
      24'b000001??????????????????: normalize_shift24 = 5'd5;
      24'b0000001?????????????????: normalize_shift24 = 5'd6;
      24'b00000001????????????????: normalize_shift24 = 5'd7;
      24'b000000001???????????????: normalize_shift24 = 5'd8;
      24'b0000000001??????????????: normalize_shift24 = 5'd9;
      24'b00000000001?????????????: normalize_shift24 = 5'd10;
      24'b000000000001????????????: normalize_shift24 = 5'd11;
      24'b0000000000001???????????: normalize_shift24 = 5'd12;
      24'b00000000000001??????????: normalize_shift24 = 5'd13;
      24'b000000000000001?????????: normalize_shift24 = 5'd14;
      24'b0000000000000001????????: normalize_shift24 = 5'd15;
      24'b00000000000000001???????: normalize_shift24 = 5'd16;
      24'b000000000000000001??????: normalize_shift24 = 5'd17;
      24'b0000000000000000001?????: normalize_shift24 = 5'd18;
      24'b00000000000000000001????: normalize_shift24 = 5'd19;
      24'b000000000000000000001???: normalize_shift24 = 5'd20;
      24'b0000000000000000000001??: normalize_shift24 = 5'd21;
      24'b00000000000000000000001?: normalize_shift24 = 5'd22;
      default: normalize_shift24 = 5'd23;
    endcase
  endfunction

  logic [31:0] converted_lhs0_d;
  always_comb begin
    logic [23:0] truncated;
    logic [31:0] remainder;
    logic [31:0] halfway;
    logic [24:0] rounded;
    logic increment;
    logic [4:0] msb_index;
    integer shift_amount;
    integer exponent;

    converted_lhs0_d = raw_lhs_prep_q;
    truncated = 24'd0;
    remainder = 32'd0;
    halfway = 32'd0;
    rounded = 25'd0;
    increment = 1'b0;
    msb_index = 5'd0;
    shift_amount = 0;
    exponent = 0;
    if (lhs_i32_prep_q) begin
      if (lhs_magnitude_prep_q == 0)
        converted_lhs0_d = 32'd0;
      else begin
        msb_index = lhs_msb_prep_q;
        exponent = 127 + integer'(msb_index);
        if (msb_index <= 23) begin
          truncated = 24'(lhs_magnitude_prep_q << (23 - msb_index));
          converted_lhs0_d = {
            lhs_sign_prep_q, 8'(exponent), truncated[22:0]
          };
        end else begin
          shift_amount = integer'(msb_index) - 23;
          truncated = 24'(lhs_magnitude_prep_q >> shift_amount);
          remainder = lhs_magnitude_prep_q &
              ((32'd1 << shift_amount) - 1'b1);
          halfway = 32'd1 << (shift_amount - 1);
          increment = remainder > halfway ||
                      (remainder == halfway && truncated[0]);
          rounded = {1'b0, truncated[23:0]} + {24'd0, increment};
          if (rounded[24]) begin
            exponent = exponent + 1;
            converted_lhs0_d = {
              lhs_sign_prep_q, 8'(exponent), rounded[23:1]
            };
          end else
            converted_lhs0_d = {
              lhs_sign_prep_q, 8'(exponent), rounded[22:0]
            };
        end
      end
    end
  end

  logic special1_d;
  logic [31:0] special_result1_d;
  logic result_sign1_d;
  logic [23:0] lhs_mant1_d, rhs_mant1_d;
  logic signed [10:0] lhs_exp1_d, rhs_exp1_d;
  always_comb begin
    logic [7:0] lhs_exp_field, rhs_exp_field;
    logic [4:0] lhs_shift, rhs_shift;
    lhs_exp_field = lhs0_q[30:23];
    rhs_exp_field = rhs0_q[30:23];
    lhs_shift = normalize_shift24({1'b0, lhs0_q[22:0]});
    rhs_shift = normalize_shift24({1'b0, rhs0_q[22:0]});
    special1_d = 1'b1;
    special_result1_d = 32'd0;
    result_sign1_d = lhs0_q[31] ^ rhs0_q[31];
    lhs_mant1_d = lhs_exp_field == 0 ? {1'b0, lhs0_q[22:0]} :
                                            {1'b1, lhs0_q[22:0]};
    rhs_mant1_d = rhs_exp_field == 0 ? {1'b0, rhs0_q[22:0]} :
                                            {1'b1, rhs0_q[22:0]};
    lhs_exp1_d = lhs_exp_field == 0 ? -11'sd126 :
                 $signed({3'd0, lhs_exp_field}) - 11'sd127;
    rhs_exp1_d = rhs_exp_field == 0 ? -11'sd126 :
                 $signed({3'd0, rhs_exp_field}) - 11'sd127;
    if (fp32_is_nan(lhs0_q) || fp32_is_nan(rhs0_q) ||
        ((fp32_is_inf(lhs0_q) && fp32_is_zero(rhs0_q)) ||
         (fp32_is_inf(rhs0_q) && fp32_is_zero(lhs0_q))))
      special_result1_d = 32'h7fc0_0000;
    else if (fp32_is_inf(lhs0_q) || fp32_is_inf(rhs0_q))
      special_result1_d = {result_sign1_d, 8'hff, 23'd0};
    else if (fp32_is_zero(lhs0_q) || fp32_is_zero(rhs0_q))
      special_result1_d = {result_sign1_d, 31'd0};
    else begin
      special1_d = 1'b0;
      if (lhs_exp_field == 0) begin
        lhs_mant1_d = {1'b0, lhs0_q[22:0]} << lhs_shift;
        lhs_exp1_d = -11'sd126 - $signed({6'd0, lhs_shift});
      end
      if (rhs_exp_field == 0) begin
        rhs_mant1_d = {1'b0, rhs0_q[22:0]} << rhs_shift;
        rhs_exp1_d = -11'sd126 - $signed({6'd0, rhs_shift});
      end
    end
  end

  logic [47:0] product2_d;
  logic signed [11:0] result_exp2_d;
  always_comb begin
    product2_d = lhs_mant1_q * rhs_mant1_q;
    result_exp2_d =
      $signed({lhs_exp1_q[10], lhs_exp1_q}) +
      $signed({rhs_exp1_q[10], rhs_exp1_q});
  end

  logic subnormal_shift_d, zero_shift_d;
  logic signed [11:0] result_exp_shift_d;
  logic [5:0] shift_amount_d;
  always_comb begin
    integer shift_amount;
    integer unbiased;

    shift_amount = product2_q[47] ? 24 : 23;
    unbiased = integer'($signed(result_exp2_q));
    if (product2_q[47])
      unbiased = unbiased + 1;
    result_exp_shift_d = 12'(unbiased);
    subnormal_shift_d = unbiased < -126;
    if (unbiased < -126)
      shift_amount = shift_amount + (-126 - unbiased);
    zero_shift_d = shift_amount > 48;
    shift_amount_d = shift_amount > 48 ? 6'd48 : 6'(shift_amount);
  end

  logic increment3_d;
  logic [23:0] mantissa3_d;
  always_comb begin
    logic [47:0] remainder_mask;
    logic [47:0] remainder;
    logic [47:0] halfway;
    remainder_mask = 48'd0;
    remainder = 48'd0;
    halfway = 48'd1;
    if (zero_shift_q) begin
      mantissa3_d = 24'd0;
      increment3_d = 1'b0;
    end else begin
      mantissa3_d = 24'(product_shift_q >> shift_amount_q);
      remainder_mask = shift_amount_q == 48 ? 48'hffff_ffff_ffff :
                       ((48'd1 << shift_amount_q) - 1'b1);
      remainder = product_shift_q & remainder_mask;
      halfway = 48'd1 << (shift_amount_q - 1'b1);
      increment3_d = remainder > halfway ||
                     (remainder == halfway && mantissa3_d[0]);
    end
  end

  logic [31:0] result4_d;
  always_comb begin
    logic [24:0] rounded;
    logic [22:0] fraction;
    integer unbiased;
    result4_d = special_result3_q;
    rounded = 25'd0;
    fraction = 23'd0;
    unbiased = integer'($signed(result_exp3_q));
    if (!special3_q) begin
      if (zero3_q)
        result4_d = {result_sign3_q, 31'd0};
      else begin
        rounded = {1'b0, mantissa3_q} + {24'd0, increment3_q};
        if (subnormal3_q) begin
          if (rounded[23])
            result4_d = {result_sign3_q, 8'd1, 23'd0};
          else
            result4_d = {result_sign3_q, 8'd0, rounded[22:0]};
        end else begin
          if (rounded[24]) begin
            fraction = rounded[23:1];
            unbiased = unbiased + 1;
          end else
            fraction = rounded[22:0];
          if (unbiased > 127)
            result4_d = {result_sign3_q, 8'hff, 23'd0};
          else
            result4_d = {
              result_sign3_q, 8'(unbiased + 127), fraction
            };
        end
      end
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      vin_q <= 1'b0;
      vprep_q <= 1'b0;
      v0_q <= 1'b0;
      v1_q <= 1'b0;
      v2_q <= 1'b0;
      vshift_q <= 1'b0;
      v3_q <= 1'b0;
      v4_q <= 1'b0;
    end else if (clear_i) begin
      vin_q <= 1'b0;
      vprep_q <= 1'b0;
      v0_q <= 1'b0;
      v1_q <= 1'b0;
      v2_q <= 1'b0;
      vshift_q <= 1'b0;
      v3_q <= 1'b0;
      v4_q <= 1'b0;
    end else begin
      if (r4) v4_q <= v3_q;
      if (r3) v3_q <= vshift_q;
      if (rshift) vshift_q <= v2_q;
      if (r2) v2_q <= v1_q;
      if (r1) v1_q <= v0_q;
      if (r0) v0_q <= vprep_q;
      if (rprep) vprep_q <= vin_q;
      if (rin) vin_q <= s_valid_i;
    end
  end

  always_ff @(posedge clk_i) begin
    if (!clear_i) begin
      if (rin && s_valid_i) begin
        raw_lhs_in_q <= s_lhs_i;
        raw_rhs_in_q <= s_rhs_i;
        lhs_i32_in_q <= s_lhs_i32_i;
        tag_in_q <= s_tag_i;
      end
      if (rprep && vin_q) begin
        raw_lhs_prep_q <= raw_lhs_in_q;
        raw_rhs_prep_q <= raw_rhs_in_q;
        lhs_i32_prep_q <= lhs_i32_in_q;
        lhs_sign_prep_q <= raw_lhs_in_q[31];
        lhs_magnitude_prep_q <= raw_lhs_in_q[31] ?
            (~raw_lhs_in_q + 1'b1) : raw_lhs_in_q;
        lhs_msb_prep_q <= highest_one32(
            raw_lhs_in_q[31] ? (~raw_lhs_in_q + 1'b1) : raw_lhs_in_q);
        tag_prep_q <= tag_in_q;
      end
      if (r0 && vprep_q) begin
        lhs0_q <= converted_lhs0_d;
        rhs0_q <= raw_rhs_prep_q;
        tag0_q <= tag_prep_q;
      end
      if (r1 && v0_q) begin
        special1_q <= special1_d;
        special_result1_q <= special_result1_d;
        result_sign1_q <= result_sign1_d;
        lhs_mant1_q <= lhs_mant1_d;
        rhs_mant1_q <= rhs_mant1_d;
        lhs_exp1_q <= lhs_exp1_d;
        rhs_exp1_q <= rhs_exp1_d;
        tag1_q <= tag0_q;
      end
      if (r2 && v1_q) begin
        special2_q <= special1_q;
        special_result2_q <= special_result1_q;
        result_sign2_q <= result_sign1_q;
        product2_q <= product2_d;
        result_exp2_q <= result_exp2_d;
        tag2_q <= tag1_q;
      end
      if (rshift && v2_q) begin
        special_shift_q <= special2_q;
        special_result_shift_q <= special_result2_q;
        result_sign_shift_q <= result_sign2_q;
        product_shift_q <= product2_q;
        subnormal_shift_q <= subnormal_shift_d;
        zero_shift_q <= zero_shift_d;
        result_exp_shift_q <= result_exp_shift_d;
        shift_amount_q <= shift_amount_d;
        tag_shift_q <= tag2_q;
      end
      if (r3 && vshift_q) begin
        special3_q <= special_shift_q;
        special_result3_q <= special_result_shift_q;
        result_sign3_q <= result_sign_shift_q;
        subnormal3_q <= subnormal_shift_q;
        zero3_q <= zero_shift_q;
        result_exp3_q <= result_exp_shift_q;
        mantissa3_q <= mantissa3_d;
        increment3_q <= increment3_d;
        tag3_q <= tag_shift_q;
      end
      if (r4 && v3_q) begin
        result4_q <= result4_d;
        tag4_q <= tag3_q;
      end
    end
  end
endmodule
