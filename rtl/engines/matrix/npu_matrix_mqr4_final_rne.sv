/* One-final-rounding helper for MQR4 tiled output normalization. */
module npu_matrix_mqr4_final_rne (
  input  logic signed [127:0] raw_i,
  input  logic [7:0]          common_shift_i,
  input  logic [7:0]          global_row_shift_i,
  input  logic [7:0]          output_shift_i,
  output logic signed [15:0]  code_o,
  output logic                 saturated_o,
  output logic                 overflow_o
);
  localparam logic [127:0] WIDE_MAX = {1'b0, {127{1'b1}}};
  logic [127:0] magnitude;
  logic [127:0] aligned_magnitude;
  logic [127:0] quotient;
  logic [127:0] remainder;
  logic [127:0] half;
  logic sign;
  logic [7:0] align_shift;
  logic align_overflow;
  logic round_up;
  logic [127:0] rounded_magnitude;

  always @* begin
    sign = raw_i[127];
    magnitude = sign ? (~raw_i + 1'b1) : raw_i;
    align_shift = 8'd0;
    align_overflow = global_row_shift_i < common_shift_i;
    if (global_row_shift_i >= common_shift_i)
      align_shift = global_row_shift_i - common_shift_i;
    if (align_shift >= 8'd128 ||
        (align_shift != 0 && magnitude > (WIDE_MAX >> align_shift)))
      align_overflow = 1'b1;
    aligned_magnitude = align_overflow ? WIDE_MAX :
      (magnitude << align_shift);
    if (output_shift_i >= 8'd128) begin
      quotient = 128'd0;
      remainder = aligned_magnitude;
      half = WIDE_MAX;
    end else if (output_shift_i == 0) begin
      quotient = aligned_magnitude;
      remainder = 128'd0;
      half = 128'd0;
    end else begin
      quotient = aligned_magnitude >> output_shift_i;
      remainder = aligned_magnitude & ((128'd1 << output_shift_i) - 1'b1);
      half = 128'd1 << (output_shift_i - 1'b1);
    end
    round_up = (remainder > half) ||
      ((remainder == half) && quotient[0]);
    rounded_magnitude = quotient + {{127{1'b0}}, round_up};
    saturated_o = align_overflow || output_shift_i >= 8'd128 ||
      (!sign && rounded_magnitude > 128'd32767) ||
      (sign && rounded_magnitude > 128'd32768);
    overflow_o = align_overflow || output_shift_i >= 8'd128;
    if (saturated_o) begin
      code_o = sign ? -16'sd32768 : 16'sd32767;
    end else if (sign) begin
      code_o = -$signed(rounded_magnitude[15:0]);
    end else begin
      code_o = $signed(rounded_magnitude[15:0]);
    end
  end
endmodule
