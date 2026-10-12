// RMSNorm + Dynamic A8 子引擎共享的状态、常量与定点辅助函数。
package npu_complex_rms_a8_pkg;
  // 共享乘法级的阶段归属、组序号与有效 lane 数；随载荷登记并随反压保持。
  typedef struct packed {
    logic cache;
    logic gamma;
    logic [12:0] group_index;
    logic [3:0] lanes;
  } multiply_tag_t;

  localparam logic [3:0] MATH_RSQRT = 4'd5;
  localparam logic [3:0] MATH_MUL = 4'd6;
  localparam logic [3:0] MATH_DIV = 4'd7;
  localparam logic [3:0] MATH_ADD = 4'd8;
  localparam logic [3:0] MATH_RECIP = 4'd10;
  localparam logic [1:0] FP_ALU_SUB = 2'd1;
  localparam logic [1:0] FP_ALU_MUL = 2'd2;

  typedef enum logic [5:0] {
    ST_IDLE,
    ST_STATE0_REQ, ST_STATE0_RSP,
    ST_STATE1_REQ, ST_STATE1_RSP,
    ST_STATE2_REQ, ST_STATE2_RSP,
    ST_QPARAM_REQ, ST_QPARAM_RSP,
    ST_CLEAR_READY_REQ, ST_CLEAR_READY_RSP,
    ST_PASS1,
    ST_MATH_REQ, ST_MATH_RSP,
    ST_INT_TO_FP32_CAPTURE,
    ST_INT_TO_FP32_LEADING,
    ST_INT_TO_FP32_ROUND,
    ST_INT_TO_FP32_PACK,
    ST_PASS2,
    ST_META_REQ, ST_META_RSP,
    ST_DONE
  } state_t;

  function automatic logic fp32_positive_finite(input logic [31:0] value);
    return !value[31] && value[30:0] != 0 && value[30:23] != 8'hff;
  endfunction
  function automatic logic [31:0] uint64_to_fp32(input logic [63:0] value);
    integer bit_index;
    integer leading;
    integer shift;
    logic found;
    logic [22:0] shifted_fraction;
    logic [63:0] remainder;
    logic [63:0] halfway;
    logic [22:0] rounded_fraction;
    logic round_up;
    logic [7:0] exponent;
    begin
      leading = 0;
      found = 1'b0;
      for (bit_index = 63; bit_index >= 0; bit_index = bit_index - 1) begin
        if (!found && value[bit_index]) begin
          leading = bit_index;
          found = 1'b1;
        end
      end
      if (!found) begin
        uint64_to_fp32 = 32'd0;
      end else if (leading <= 23) begin
        shifted_fraction = 23'(value << (23 - leading));
        uint64_to_fp32 = {1'b0, 8'(127 + leading), shifted_fraction};
      end else begin
        shift = leading - 23;
        shifted_fraction = 23'(value >> shift);
        remainder = value & ((64'd1 << shift) - 1'b1);
        halfway = 64'd1 << (shift - 1);
        round_up = remainder > halfway ||
                   (remainder == halfway && shifted_fraction[0]);
        rounded_fraction = shifted_fraction + {22'd0, round_up};
        exponent = 8'(127 + leading);
        if (round_up && shifted_fraction == 23'h7f_ffff)
          uint64_to_fp32 = {1'b0, exponent + 1'b1, 23'd0};
        else
          uint64_to_fp32 = {1'b0, exponent, rounded_fraction};
      end
    end
  endfunction
  function automatic logic q31_valid(input logic [31:0] value);
    integer fixed_shift;
    begin
      fixed_shift = 157 - integer'(value[30:23]);
      q31_valid = fp32_positive_finite(value) &&
                  fixed_shift >= 1 && fixed_shift <= 63;
    end
  endfunction
  function automatic logic [31:0] q31_multiplier(input logic [22:0] fraction);
    return {1'b0, 1'b1, fraction, 7'd0};
  endfunction
  function automatic logic [7:0] q31_shift(input logic [7:0] exponent);
    return 8'(157 - integer'(exponent));
  endfunction
endpackage
