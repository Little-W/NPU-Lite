/* IEEE-754 binary32 adder with one accepted operation per cycle.
 *
 * The five elastic stages split classification/ordering, alignment,
 * add/subtract, normalization, and round/pack.  Arithmetic matches
 * npu_engine_pkg::fp32_add, including canonical NaN, signed-zero pass-through,
 * sticky alignment, and round-to-nearest-even.  Tags are opaque and remain
 * paired with results under arbitrary output backpressure.
 */
module npu_fp32_add_pipeline #(
  parameter int unsigned TAG_WIDTH = 20
) (
  input  logic                 clk_i,
  input  logic                 reset_n,
  input  logic                 clear_i,
  input  logic                 s_valid_i,
  output logic                 s_ready_o,
  input  logic [31:0]          s_lhs_i,
  input  logic [31:0]          s_rhs_i,
  input  logic [TAG_WIDTH-1:0] s_tag_i,
  output logic                 m_valid_o,
  input  logic                 m_ready_i,
  output logic [31:0]          m_result_o,
  output logic [TAG_WIDTH-1:0] m_tag_o
);
  import npu_engine_pkg::*;

  logic v0_q, v1_q, v2_q, v3_q, v4_q;
  wire r4 = !v4_q || m_ready_i;
  wire r3 = !v3_q || r4;
  wire r2 = !v2_q || r3;
  wire r1 = !v1_q || r2;
  wire r0 = !v0_q || r1;
  assign s_ready_o = r0;
  assign m_valid_o = v4_q;

  logic special0_q;
  logic [31:0] special_result0_q;
  logic [8:0] large_exp0_q, small_exp0_q;
  logic [23:0] large_mant0_q, small_mant0_q;
  logic large_sign0_q, small_sign0_q;
  logic [TAG_WIDTH-1:0] tag0_q;

  logic special1_q;
  logic [31:0] special_result1_q;
  logic [8:0] exp1_q;
  logic [27:0] large_ext1_q, aligned_small1_q;
  logic large_sign1_q, small_sign1_q;
  logic [TAG_WIDTH-1:0] tag1_q;

  logic special2_q, zero2_q;
  logic [31:0] special_result2_q;
  logic [8:0] exp2_q;
  logic [26:0] work_ext2_q;
  logic result_sign2_q;
  logic [TAG_WIDTH-1:0] tag2_q;

  logic special3_q, zero3_q;
  logic [31:0] special_result3_q;
  logic [8:0] exp3_q;
  logic [26:0] work_ext3_q;
  logic result_sign3_q;
  logic [TAG_WIDTH-1:0] tag3_q;

  logic [31:0] result4_q;
  logic [TAG_WIDTH-1:0] tag4_q;
  assign m_result_o = result4_q;
  assign m_tag_o = tag4_q;

  logic special0_d;
  logic [31:0] special_result0_d;
  logic [8:0] large_exp0_d, small_exp0_d;
  logic [23:0] large_mant0_d, small_mant0_d;
  logic large_sign0_d, small_sign0_d;
  always_comb begin
    logic [7:0] lhs_exp, rhs_exp;
    logic [23:0] lhs_mant, rhs_mant;
    logic lhs_larger;
    lhs_exp = s_lhs_i[30:23];
    rhs_exp = s_rhs_i[30:23];
    lhs_mant = lhs_exp == 0 ? {1'b0, s_lhs_i[22:0]}
                            : {1'b1, s_lhs_i[22:0]};
    rhs_mant = rhs_exp == 0 ? {1'b0, s_rhs_i[22:0]}
                            : {1'b1, s_rhs_i[22:0]};
    special0_d = 1'b1;
    special_result0_d = 32'd0;
    large_exp0_d = 9'd0;
    small_exp0_d = 9'd0;
    large_mant0_d = 24'd0;
    small_mant0_d = 24'd0;
    large_sign0_d = 1'b0;
    small_sign0_d = 1'b0;
    lhs_larger = 1'b0;
    if (fp32_is_nan(s_lhs_i) || fp32_is_nan(s_rhs_i))
      special_result0_d = 32'h7fc0_0000;
    else if (fp32_is_inf(s_lhs_i) || fp32_is_inf(s_rhs_i)) begin
      if (fp32_is_inf(s_lhs_i) && fp32_is_inf(s_rhs_i) &&
          s_lhs_i[31] != s_rhs_i[31])
        special_result0_d = 32'h7fc0_0000;
      else
        special_result0_d = fp32_is_inf(s_lhs_i) ? s_lhs_i : s_rhs_i;
    end else if (fp32_is_zero(s_lhs_i))
      special_result0_d = s_rhs_i;
    else if (fp32_is_zero(s_rhs_i))
      special_result0_d = s_lhs_i;
    else begin
      special0_d = 1'b0;
      lhs_larger =
        ({1'b0, (lhs_exp == 0 ? 8'd1 : lhs_exp)} >
         {1'b0, (rhs_exp == 0 ? 8'd1 : rhs_exp)}) ||
        ((lhs_exp == rhs_exp) && lhs_mant >= rhs_mant);
      if (lhs_larger) begin
        large_exp0_d = {1'b0, (lhs_exp == 0 ? 8'd1 : lhs_exp)};
        small_exp0_d = {1'b0, (rhs_exp == 0 ? 8'd1 : rhs_exp)};
        large_mant0_d = lhs_mant;
        small_mant0_d = rhs_mant;
        large_sign0_d = s_lhs_i[31];
        small_sign0_d = s_rhs_i[31];
      end else begin
        large_exp0_d = {1'b0, (rhs_exp == 0 ? 8'd1 : rhs_exp)};
        small_exp0_d = {1'b0, (lhs_exp == 0 ? 8'd1 : lhs_exp)};
        large_mant0_d = rhs_mant;
        small_mant0_d = lhs_mant;
        large_sign0_d = s_rhs_i[31];
        small_sign0_d = s_lhs_i[31];
      end
    end
  end

  logic [27:0] aligned_small1_d;
  always_comb begin
    logic [27:0] small_ext;
    logic [27:0] discarded_mask;
    integer shift_amount;
    small_ext = {1'b0, small_mant0_q, 3'b000};
    discarded_mask = 28'd0;
    shift_amount = {23'd0, large_exp0_q} - {23'd0, small_exp0_q};
    if (shift_amount >= 28)
      aligned_small1_d = small_ext == 0 ? 28'd0 : 28'd1;
    else begin
      aligned_small1_d = small_ext >> shift_amount;
      discarded_mask = shift_amount == 0 ? 28'd0 :
                       ((28'd1 << shift_amount) - 1'b1);
      aligned_small1_d[0] = aligned_small1_d[0] |
                            (|(small_ext & discarded_mask));
    end
  end

  logic [26:0] work_ext2_d;
  logic [8:0] exp2_d;
  logic zero2_d;
  always_comb begin
    logic sticky;
    logic [27:0] sum_ext;
    exp2_d = exp1_q;
    zero2_d = 1'b0;
    sticky = 1'b0;
    sum_ext = 28'd0;
    if (large_sign1_q == small_sign1_q) begin
      sum_ext = large_ext1_q + aligned_small1_q;
      if (sum_ext[27]) begin
        sticky = sum_ext[0];
        work_ext2_d = sum_ext[27:1];
        work_ext2_d[0] = work_ext2_d[0] | sticky;
        exp2_d = exp1_q + 1'b1;
      end else
        work_ext2_d = sum_ext[26:0];
    end else begin
      work_ext2_d = large_ext1_q[26:0] - aligned_small1_q[26:0];
      zero2_d = work_ext2_d == 0;
    end
  end

  logic [26:0] work_ext3_d;
  logic [8:0] exp3_d;
  always_comb begin
    logic [4:0] leading_zeros;
    logic [4:0] shift_amount;
    logic [8:0] available_shift;

    work_ext3_d = work_ext2_q;
    exp3_d = exp2_q;
    leading_zeros = 5'd0;
    shift_amount = 5'd0;
    available_shift = exp2_q > 1 ? exp2_q - 1'b1 : 9'd0;

    // Encode the leading-zero count and shift once.  A repeated procedural
    // shift synthesizes as a long dependent LUT chain and cannot meet the
    // 100 MHz full-core timing target.
    casez (work_ext2_q)
      27'b1??????????????????????????: leading_zeros = 5'd0;
      27'b01?????????????????????????: leading_zeros = 5'd1;
      27'b001????????????????????????: leading_zeros = 5'd2;
      27'b0001???????????????????????: leading_zeros = 5'd3;
      27'b00001??????????????????????: leading_zeros = 5'd4;
      27'b000001?????????????????????: leading_zeros = 5'd5;
      27'b0000001????????????????????: leading_zeros = 5'd6;
      27'b00000001???????????????????: leading_zeros = 5'd7;
      27'b000000001??????????????????: leading_zeros = 5'd8;
      27'b0000000001?????????????????: leading_zeros = 5'd9;
      27'b00000000001????????????????: leading_zeros = 5'd10;
      27'b000000000001???????????????: leading_zeros = 5'd11;
      27'b0000000000001??????????????: leading_zeros = 5'd12;
      27'b00000000000001?????????????: leading_zeros = 5'd13;
      27'b000000000000001????????????: leading_zeros = 5'd14;
      27'b0000000000000001???????????: leading_zeros = 5'd15;
      27'b00000000000000001??????????: leading_zeros = 5'd16;
      27'b000000000000000001?????????: leading_zeros = 5'd17;
      27'b0000000000000000001????????: leading_zeros = 5'd18;
      27'b00000000000000000001???????: leading_zeros = 5'd19;
      27'b000000000000000000001??????: leading_zeros = 5'd20;
      27'b0000000000000000000001?????: leading_zeros = 5'd21;
      27'b00000000000000000000001????: leading_zeros = 5'd22;
      27'b000000000000000000000001???: leading_zeros = 5'd23;
      27'b0000000000000000000000001??: leading_zeros = 5'd24;
      27'b00000000000000000000000001?: leading_zeros = 5'd25;
      27'b000000000000000000000000001: leading_zeros = 5'd26;
      default: leading_zeros = 5'd0;
    endcase
    if (!special2_q && !zero2_q) begin
      shift_amount = available_shift < {4'd0, leading_zeros}
          ? available_shift[4:0] : leading_zeros;
      work_ext3_d = work_ext2_q << shift_amount;
      exp3_d = exp2_q - {4'd0, shift_amount};
    end
  end

  logic [31:0] result4_d;
  always_comb begin
    logic [23:0] mantissa;
    logic [24:0] rounded;
    logic [8:0] rounded_exp;
    logic increment;
    result4_d = special_result3_q;
    mantissa = 24'd0;
    rounded = 25'd0;
    rounded_exp = 9'd0;
    increment = 1'b0;
    if (!special3_q) begin
      if (zero3_q)
        result4_d = 32'd0;
      else begin
        mantissa = work_ext3_q[26:3];
        increment = work_ext3_q[2] &&
                    (work_ext3_q[1] || work_ext3_q[0] || mantissa[0]);
        rounded = {1'b0, mantissa} + {24'd0, increment};
        rounded_exp = exp3_q;
        if (rounded[24]) begin
          mantissa = rounded[24:1];
          rounded_exp = rounded_exp + 1'b1;
        end else
          mantissa = rounded[23:0];
        if (rounded_exp >= 255)
          result4_d = {result_sign3_q, 8'hff, 23'd0};
        else if (rounded_exp == 1 && !mantissa[23])
          result4_d = {result_sign3_q, 8'd0, mantissa[22:0]};
        else
          result4_d = {
            result_sign3_q, rounded_exp[7:0], mantissa[22:0]
          };
      end
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      v0_q <= 1'b0;
      v1_q <= 1'b0;
      v2_q <= 1'b0;
      v3_q <= 1'b0;
      v4_q <= 1'b0;
    end else if (clear_i) begin
      v0_q <= 1'b0;
      v1_q <= 1'b0;
      v2_q <= 1'b0;
      v3_q <= 1'b0;
      v4_q <= 1'b0;
    end else begin
      if (r4) v4_q <= v3_q;
      if (r3) v3_q <= v2_q;
      if (r2) v2_q <= v1_q;
      if (r1) v1_q <= v0_q;
      if (r0) v0_q <= s_valid_i;
    end
  end

  always_ff @(posedge clk_i) begin
    if (!clear_i) begin
      if (r0 && s_valid_i) begin
        special0_q <= special0_d;
        special_result0_q <= special_result0_d;
        large_exp0_q <= large_exp0_d;
        small_exp0_q <= small_exp0_d;
        large_mant0_q <= large_mant0_d;
        small_mant0_q <= small_mant0_d;
        large_sign0_q <= large_sign0_d;
        small_sign0_q <= small_sign0_d;
        tag0_q <= s_tag_i;
      end
      if (r1 && v0_q) begin
        special1_q <= special0_q;
        special_result1_q <= special_result0_q;
        exp1_q <= large_exp0_q;
        large_ext1_q <= {1'b0, large_mant0_q, 3'b000};
        aligned_small1_q <= aligned_small1_d;
        large_sign1_q <= large_sign0_q;
        small_sign1_q <= small_sign0_q;
        tag1_q <= tag0_q;
      end
      if (r2 && v1_q) begin
        special2_q <= special1_q;
        special_result2_q <= special_result1_q;
        exp2_q <= exp2_d;
        work_ext2_q <= work_ext2_d;
        zero2_q <= zero2_d;
        result_sign2_q <= large_sign1_q;
        tag2_q <= tag1_q;
      end
      if (r3 && v2_q) begin
        special3_q <= special2_q;
        special_result3_q <= special_result2_q;
        exp3_q <= exp3_d;
        work_ext3_q <= work_ext3_d;
        zero3_q <= zero2_q;
        result_sign3_q <= result_sign2_q;
        tag3_q <= tag2_q;
      end
      if (r4 && v3_q) begin
        result4_q <= result4_d;
        tag4_q <= tag3_q;
      end
    end
  end
endmodule
