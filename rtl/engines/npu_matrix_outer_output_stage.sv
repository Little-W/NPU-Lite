module npu_matrix_outer_output_stage (
  input  logic signed [63:0] accumulator_i,
  input  logic [63:0]        old_beat_i,
  input  logic [7:0]         opcode_i,
  input  logic [1:0]         dtype_i,
  input  logic [7:0]         shift_i,
  input  logic [2:0]         byte_lane_i,
  input  logic               high_nibble_i,

  output logic [31:0]        local_psum_data_o,
  output logic [63:0]        direct_write_data_o,
  output logic [7:0]         direct_write_strobe_o,
  output logic [63:0]        merged_write_data_o,
  output logic [7:0]         merged_write_strobe_o
);

  import npu_engine_pkg::*;

  function automatic logic [31:0] saturate_int32(
    input logic signed [64:0] value
  );
    begin
      if (value < -65'sd2147483648)
        return 32'h8000_0000;
      if (value > 65'sd2147483647)
        return 32'h7fff_ffff;
      return value[31:0];
    end
  endfunction

  function automatic logic signed [63:0] round_shift_nearest_even(
    input logic signed [63:0] value,
    input logic [7:0] shift
  );
    logic negative;
    logic [63:0] magnitude;
    logic [63:0] quotient;
    logic [63:0] remainder;
    logic [63:0] halfway;
    logic increment;
    logic [63:0] rounded_magnitude;
    begin
      negative = value < 0;
      magnitude =
        negative ? $unsigned(-value) : $unsigned(value);
      if (shift == 0) begin
        quotient = magnitude;
        remainder = 64'd0;
        halfway = 64'd0;
        increment = 1'b0;
      end else begin
        quotient = magnitude >> shift;
        remainder = magnitude & ((64'd1 << shift) - 1'b1);
        halfway = 64'd1 << (shift - 1'b1);
        increment =
          remainder > halfway ||
          (remainder == halfway && quotient[0]);
      end
      rounded_magnitude =
        quotient + {{63{1'b0}}, increment};
      if (negative)
        return -$signed(rounded_magnitude);
      return $signed(rounded_magnitude);
    end
  endfunction

  function automatic logic signed [31:0] requant_output32(
    input logic signed [63:0] value,
    input logic [7:0] shift,
    input logic [1:0] dtype
  );
    begin
      return 32'(
        clip_to_dtype(
          round_shift_nearest_even(value, shift), dtype
        )
      );
    end
  endfunction

  logic [31:0] selected_old_word;
  logic signed [64:0] accumulator_ext;
  logic signed [64:0] accumulated_ext;
  logic [31:0] accumulator_int32;
  logic [31:0] accumulated_int32;
  logic [31:0] selected_int32;

  always_comb begin
    if (byte_lane_i[2])
      selected_old_word = old_beat_i[63:32];
    else
      selected_old_word = old_beat_i[31:0];

    accumulator_ext = {
      accumulator_i[63],
      accumulator_i
    };
    accumulated_ext =
      accumulator_ext +
      (
        opcode_i == NPU_MATRIX_GEMM_ACCUM
          ? {{33{selected_old_word[31]}}, selected_old_word}
          : 65'sd0
      );
    accumulator_int32 = saturate_int32(accumulator_ext);
    accumulated_int32 = saturate_int32(accumulated_ext);
    selected_int32 =
      opcode_i == NPU_MATRIX_GEMM_ACCUM
        ? accumulated_int32 : accumulator_int32;

    local_psum_data_o = accumulator_int32;
    direct_write_data_o = 64'd0;
    direct_write_strobe_o = 8'h0f;
    if (byte_lane_i[2]) begin
      direct_write_data_o[63:32] = accumulator_int32;
      direct_write_strobe_o = 8'hf0;
    end else begin
      direct_write_data_o[31:0] = accumulator_int32;
    end

    if (
      opcode_i == NPU_MATRIX_GEMM_ACCUM ||
      dtype_i == NPU_DTYPE_INT32
    ) begin
      merged_write_data_o = old_beat_i;
      if (byte_lane_i[2])
        merged_write_data_o[63:32] = selected_int32;
      else
        merged_write_data_o[31:0] = selected_int32;
      merged_write_strobe_o =
        byte_lane_i[2] ? 8'hf0 : 8'h0f;
    end else begin
      merged_write_data_o =
        store_element_data(
          old_beat_i,
          requant_output32(
            accumulator_i,
            shift_i,
            dtype_i
          ),
          byte_lane_i,
          high_nibble_i,
          dtype_i
        );
      merged_write_strobe_o =
        store_element_strb(byte_lane_i, dtype_i);
    end
  end

endmodule
