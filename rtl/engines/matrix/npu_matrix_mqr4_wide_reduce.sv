/*
 * MQR4 wide-domain helpers shared by the tiled Matrix controller.
 *
 * ACCUMULATE stores a signed 128-bit raw partial and the column's common
 * exponent.  A full-N output scale cannot be selected from one N tile, so
 * REDUCE first combines each tile's {max_abs_raw, row_shift} summary.  FINAL
 * then aligns one raw partial to the global row exponent and performs the
 * single nearest-even rounding required by the MQR4 contract.
 */
module npu_matrix_mqr4_summary_reduce (
  input  logic         clk_i,
  input  logic         reset_n,
  input  logic         start_i,
  input  logic         summary_valid_i,
  input  logic [7:0]   summary_row_shift_i,
  input  logic [127:0] summary_max_abs_i,
  input  logic         finish_i,
  output logic         summary_ready_o,
  output logic         result_valid_o,
  input  logic         result_ready_i,
  output logic [7:0]   global_row_shift_o,
  output logic [127:0] global_max_abs_o,
  output logic [7:0]   output_shift_o,
  output logic [31:0]  output_scale_bits_o,
  output logic         overflow_o
);
  localparam logic [127:0] WIDE_MAX = {1'b0, {127{1'b1}}};

  logic         active_q;
  logic         have_summary_q;
  logic [7:0]   row_shift_q;
  logic [127:0] max_abs_q;
  logic         overflow_q;

  logic [7:0] shift_delta;
  logic [127:0] shifted_existing;
  logic [127:0] shifted_incoming;
  logic shift_existing_overflow;
  logic shift_incoming_overflow;
  integer output_shift_index;
  integer signed output_scale_exponent;

  always @* begin
    shift_delta = 8'd0;
    shifted_existing = max_abs_q;
    shifted_incoming = summary_max_abs_i;
    shift_existing_overflow = 1'b0;
    shift_incoming_overflow = 1'b0;
    if (summary_row_shift_i > row_shift_q) begin
      shift_delta = summary_row_shift_i - row_shift_q;
      if (shift_delta >= 8'd128 ||
          (shift_delta != 0 && max_abs_q > (WIDE_MAX >> shift_delta)))
        shift_existing_overflow = 1'b1;
      else
        shifted_existing = max_abs_q << shift_delta;
    end else if (row_shift_q > summary_row_shift_i) begin
      shift_delta = row_shift_q - summary_row_shift_i;
      if (shift_delta >= 8'd128 ||
          (shift_delta != 0 && summary_max_abs_i > (WIDE_MAX >> shift_delta)))
        shift_incoming_overflow = 1'b1;
      else
        shifted_incoming = summary_max_abs_i << shift_delta;
    end
  end

  assign summary_ready_o = active_q && !result_valid_o;
  assign global_row_shift_o = row_shift_q;
  assign global_max_abs_o = max_abs_q;
  assign overflow_o = overflow_q;

  /* CModel starts at one and chooses the smallest power-of-two INT16
   * normalization shift.  This is only evaluated from registered reduce
   * state; a controller may pipeline it before FINAL without changing the
   * numerical contract. */
  always @* begin
    output_shift_o = 8'd63;
    for (output_shift_index = 1; output_shift_index < 63;
         output_shift_index = output_shift_index + 1) begin
      if (max_abs_q <= (128'd32767 << output_shift_index) &&
          output_shift_o == 8'd63)
        output_shift_o = output_shift_index;
    end
    output_scale_bits_o = 32'd0;
    output_scale_exponent = $signed({1'b0, output_shift_o}) -
      $signed({1'b0, row_shift_q});
    if (output_scale_exponent >= -126 && output_scale_exponent <= 127)
      output_scale_bits_o[30:23] = output_scale_exponent + 127;
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_q <= 1'b0;
      have_summary_q <= 1'b0;
      row_shift_q <= 8'd0;
      max_abs_q <= 128'd0;
      overflow_q <= 1'b0;
      result_valid_o <= 1'b0;
    end else begin
      if (start_i) begin
        active_q <= 1'b1;
        have_summary_q <= 1'b0;
        row_shift_q <= 8'd0;
        max_abs_q <= 128'd0;
        overflow_q <= 1'b0;
        result_valid_o <= 1'b0;
      end
      if (summary_valid_i && summary_ready_o) begin
        if (!have_summary_q) begin
          have_summary_q <= 1'b1;
          row_shift_q <= summary_row_shift_i;
          max_abs_q <= summary_max_abs_i;
        end else if (summary_row_shift_i > row_shift_q) begin
          row_shift_q <= summary_row_shift_i;
          if (shift_existing_overflow) begin
            max_abs_q <= WIDE_MAX;
            overflow_q <= 1'b1;
          end else if (shifted_existing >= summary_max_abs_i) begin
            max_abs_q <= shifted_existing;
          end else begin
            max_abs_q <= summary_max_abs_i;
          end
        end else if (summary_row_shift_i < row_shift_q) begin
          if (shift_incoming_overflow) begin
            max_abs_q <= WIDE_MAX;
            overflow_q <= 1'b1;
          end else if (max_abs_q >= shifted_incoming) begin
            max_abs_q <= max_abs_q;
          end else begin
            max_abs_q <= shifted_incoming;
          end
        end else if (summary_max_abs_i > max_abs_q) begin
          max_abs_q <= summary_max_abs_i;
        end
      end
      if (finish_i && active_q && !result_valid_o) begin
        active_q <= 1'b0;
        result_valid_o <= 1'b1;
      end else if (result_valid_o && result_ready_i) begin
        result_valid_o <= 1'b0;
      end
    end
  end
endmodule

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
    rounded_magnitude = quotient + round_up;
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
