// Reusable bit-level conversions used by the mixed FP32/FP16 FMA pipeline.
package npu_mixed_fma_helpers_pkg;
  function automatic logic [31:0] i32_mag_to_fp32(
    input logic sign,
    input logic [31:0] magnitude,
    input logic [4:0] msb_index,
    input logic [4:0] fraction_bits
  );
    logic [31:0] remainder, halfway;
    logic [23:0] mantissa;
    logic [24:0] rounded;
    integer shift_amount, exponent;
    begin
      if (magnitude == 0)
        return 32'd0;
      exponent = 127 + integer'(msb_index) - integer'(fraction_bits);
      if (msb_index <= 23) begin
        mantissa = 24'(magnitude << (23 - integer'(msb_index)));
        return {sign, 8'(exponent), mantissa[22:0]};
      end
      shift_amount = integer'(msb_index) - 23;
      mantissa = 24'(magnitude >> shift_amount);
      remainder = magnitude & ((32'd1 << shift_amount) - 1'b1);
      halfway = 32'd1 << (shift_amount - 1);
      rounded = {1'b0, mantissa} +
          {24'd0, remainder > halfway ||
                   (remainder == halfway && mantissa[0])};
      if (rounded[24])
        return {sign, 8'(exponent + 1), rounded[23:1]};
      return {sign, 8'(exponent), rounded[22:0]};
    end
  endfunction

  function automatic logic [15:0] i16_mag_to_fp16(
    input logic sign,
    input logic [15:0] magnitude,
    input logic [3:0] msb_index,
    input logic [4:0] fraction_bits
  );
    logic [31:0] work, remainder, halfway;
    integer exponent, shift_amount;
    begin
      if (magnitude == 0)
        return 16'd0;
      exponent = integer'(msb_index) - integer'(fraction_bits);
      if (exponent > 15)
        return {sign, 5'h1f, 10'd0};
      if (exponent >= -14) begin
        shift_amount = integer'(msb_index) - 10;
        if (shift_amount <= 0)
          work = {16'd0, magnitude} << -shift_amount;
        else begin
          work = {16'd0, magnitude} >> shift_amount;
          remainder = {16'd0, magnitude} & ((32'd1 << shift_amount) - 1'b1);
          halfway = 32'd1 << (shift_amount - 1);
          work = work + 32'(remainder > halfway ||
                            (remainder == halfway && work[0]));
        end
        if (work[11]) begin
          work = work >> 1;
          exponent = exponent + 1;
        end
        if (exponent > 15)
          return {sign, 5'h1f, 10'd0};
        return {sign, 5'(exponent + 15), work[9:0]};
      end
      // A binary16 subnormal has an LSB weight of 2^-24.
      shift_amount = integer'(fraction_bits) - 24;
      if (shift_amount <= 0)
        work = {16'd0, magnitude} << -shift_amount;
      else begin
        work = {16'd0, magnitude} >> shift_amount;
        remainder = {16'd0, magnitude} & ((32'd1 << shift_amount) - 1'b1);
        halfway = 32'd1 << (shift_amount - 1);
        work = work + 32'(remainder > halfway ||
                          (remainder == halfway && work[0]));
      end
      if (work >= 1024)
        return {sign, 5'd1, 10'd0};
      return {sign, 5'd0, work[9:0]};
    end
  endfunction

  // Balanced, constant-slice encoders. Zero is handled by each caller.
  function automatic logic [4:0] leading32_tree(input logic [31:0] value);
    logic [15:0] half;
    logic [7:0] octet;
    logic [3:0] nibble;
    logic pair_msb;
    begin
      leading32_tree[4] = |value[31:16];
      half = leading32_tree[4] ? value[31:16] : value[15:0];
      leading32_tree[3] = |half[15:8];
      octet = leading32_tree[3] ? half[15:8] : half[7:0];
      leading32_tree[2] = |octet[7:4];
      nibble = leading32_tree[2] ? octet[7:4] : octet[3:0];
      leading32_tree[1] = |nibble[3:2];
      pair_msb = leading32_tree[1] ? nibble[3] : nibble[1];
      leading32_tree[0] = pair_msb;
    end
  endfunction

  function automatic logic [5:0] lzc24(input logic [23:0] value);
    begin
      lzc24 = value == 0 ? 6'd24 :
          6'd23 - {1'b0, leading32_tree({8'd0, value})};
    end
  endfunction

  function automatic logic [3:0] lzc11(input logic [10:0] value);
    begin
      lzc11 = value == 0 ? 4'd11 :
          4'(5'd10 - leading32_tree({21'd0, value}));
    end
  endfunction

  function automatic logic [5:0] leading54(input logic [53:0] value);
    logic upper;
    logic [31:0] half;
    begin
      upper = |value[53:32];
      half = upper ? {10'd0, value[53:32]} : value[31:0];
      leading54 = {upper, leading32_tree(half)};
    end
  endfunction

  function automatic logic [4:0] leading28(input logic [27:0] value);
    begin
      leading28 = leading32_tree({4'd0, value});
    end
  endfunction

  function automatic logic [53:0] shr_sticky54(
    input logic [53:0] value,
    input logic [5:0] amount
  );
    logic [53:0] shifted;
    logic sticky;
    begin
      shifted = value;
      sticky = 1'b0;
      if (amount[5]) begin
        sticky = |shifted[31:0];
        shifted = {32'd0, shifted[53:32]};
      end
      if (amount[4]) begin
        sticky = sticky | (|shifted[15:0]);
        shifted = {16'd0, shifted[53:16]};
      end
      if (amount[3]) begin
        sticky = sticky | (|shifted[7:0]);
        shifted = {8'd0, shifted[53:8]};
      end
      if (amount[2]) begin
        sticky = sticky | (|shifted[3:0]);
        shifted = {4'd0, shifted[53:4]};
      end
      if (amount[1]) begin
        sticky = sticky | (|shifted[1:0]);
        shifted = {2'd0, shifted[53:2]};
      end
      if (amount[0]) begin
        sticky = sticky | shifted[0];
        shifted = {1'b0, shifted[53:1]};
      end
      shifted[0] = shifted[0] | sticky;
      return shifted;
    end
  endfunction

  function automatic logic [27:0] shr_sticky28(
    input logic [27:0] value,
    input logic [4:0] amount
  );
    logic [27:0] shifted;
    logic sticky;
    begin
      shifted = value;
      sticky = 1'b0;
      if (amount[4]) begin
        sticky = |shifted[15:0];
        shifted = {16'd0, shifted[27:16]};
      end
      if (amount[3]) begin
        sticky = sticky | (|shifted[7:0]);
        shifted = {8'd0, shifted[27:8]};
      end
      if (amount[2]) begin
        sticky = sticky | (|shifted[3:0]);
        shifted = {4'd0, shifted[27:4]};
      end
      if (amount[1]) begin
        sticky = sticky | (|shifted[1:0]);
        shifted = {2'd0, shifted[27:2]};
      end
      if (amount[0]) begin
        sticky = sticky | shifted[0];
        shifted = {1'b0, shifted[27:1]};
      end
      shifted[0] = shifted[0] | sticky;
      return shifted;
    end
  endfunction

endpackage
