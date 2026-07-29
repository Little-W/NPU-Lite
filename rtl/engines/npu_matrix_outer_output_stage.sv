module npu_matrix_outer_output_stage #(
  parameter int unsigned TAG_W = 13
) (
  input  logic               clk_i,
  input  logic               reset_n,
  input  logic               clear_i,

  input  logic               input_valid_i,
  output logic               input_ready_o,
  input  logic signed [63:0] accumulator_i,
  input  logic [7:0]         opcode_i,
  input  logic [1:0]         dtype_i,
  input  logic [7:0]         shift_i,
  input  logic [TAG_W-1:0]   tag_i,

  output logic               output_valid_o,
  input  logic               output_ready_i,
  output logic [TAG_W-1:0]   tag_o,

  /*
   * The L1 read response and its element position arrive after the
   * accumulator preparation pipeline.  Keeping them on this final merge
   * port lets the variable shift execute while the L1 read is in flight.
   */
  input  logic [63:0]        old_beat_i,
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

  /*
   * Stage 0 is deliberately a raw input register.  It cuts the asynchronous
   * accumulator-bank read mux away from the variable shift and clipping
   * logic.
   */
  logic stage0_valid_q;
  logic signed [63:0] stage0_accumulator_q;
  logic [7:0] stage0_opcode_q;
  logic [1:0] stage0_dtype_q;
  logic [7:0] stage0_shift_q;
  logic [TAG_W-1:0] stage0_tag_q;

  /*
   * Stage 1 performs the absolute-value and variable-shift work.  The
   * quotient and discarded bits are registered before rounding.
   */
  logic stage1_valid_q;
  logic signed [63:0] stage1_accumulator_q;
  logic [63:0] stage1_quotient_q;
  logic [63:0] stage1_remainder_q;
  logic [63:0] stage1_halfway_q;
  logic stage1_negative_q;
  logic stage1_shift_zero_q;
  logic [31:0] stage1_accumulator_int32_q;
  logic [7:0] stage1_opcode_q;
  logic [1:0] stage1_dtype_q;
  logic [TAG_W-1:0] stage1_tag_q;

  /*
   * Stage 2 contains only registered, prepared values.  The final merge with
   * the current L1 beat is intentionally outside the elastic registers.
   */
  logic stage2_valid_q;
  logic signed [63:0] stage2_accumulator_q;
  logic [31:0] stage2_accumulator_int32_q;
  logic signed [31:0] stage2_requantized_q;
  logic [7:0] stage2_opcode_q;
  logic [1:0] stage2_dtype_q;
  logic [TAG_W-1:0] stage2_tag_q;

  wire stage2_ready =
    !stage2_valid_q || output_ready_i;
  wire stage1_ready =
    !stage1_valid_q || stage2_ready;
  wire stage0_ready =
    !stage0_valid_q || stage1_ready;

  assign input_ready_o = stage0_ready;
  assign output_valid_o = stage2_valid_q;
  assign tag_o = stage2_tag_q;

  logic stage0_negative;
  logic [63:0] stage0_magnitude;
  logic [63:0] stage0_shift_mask;
  logic [63:0] stage0_quotient;
  logic [63:0] stage0_remainder;
  logic [63:0] stage0_halfway;
  logic signed [64:0] stage0_accumulator_ext;

  always_comb begin
    stage0_negative = stage0_accumulator_q < 0;
    stage0_magnitude = stage0_negative
      ? $unsigned(-stage0_accumulator_q)
      : $unsigned(stage0_accumulator_q);
    stage0_accumulator_ext = {
      stage0_accumulator_q[63],
      stage0_accumulator_q
    };

    if (stage0_shift_q == 0) begin
      stage0_shift_mask = 64'd0;
      stage0_quotient = stage0_magnitude;
      stage0_remainder = 64'd0;
      stage0_halfway = 64'd0;
    end else begin
      stage0_shift_mask =
        (64'd1 << stage0_shift_q) - 1'b1;
      stage0_quotient =
        stage0_magnitude >> stage0_shift_q;
      stage0_remainder =
        stage0_magnitude & stage0_shift_mask;
      stage0_halfway =
        64'd1 << (stage0_shift_q - 1'b1);
    end
  end

  logic stage1_increment;
  logic [63:0] stage1_rounded_magnitude;
  logic signed [63:0] stage1_rounded;
  logic signed [31:0] stage1_clipped;

  always_comb begin
    stage1_increment =
      !stage1_shift_zero_q &&
      (
        stage1_remainder_q > stage1_halfway_q ||
        (
          stage1_remainder_q == stage1_halfway_q &&
          stage1_quotient_q[0]
        )
      );
    stage1_rounded_magnitude =
      stage1_quotient_q +
      {{63{1'b0}}, stage1_increment};
    stage1_rounded = stage1_negative_q
      ? -$signed(stage1_rounded_magnitude)
      : $signed(stage1_rounded_magnitude);
    stage1_clipped = 32'(
      clip_to_dtype(stage1_rounded, stage1_dtype_q)
    );
  end

  /*
   * Only the occupancy bits require reset.  Payload registers are ignored
   * whenever their corresponding valid bit is low, so leaving them without
   * reset removes a wide reset tree from this datapath.
   */
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      stage0_valid_q <= 1'b0;
      stage1_valid_q <= 1'b0;
      stage2_valid_q <= 1'b0;
    end else if (clear_i) begin
      stage0_valid_q <= 1'b0;
      stage1_valid_q <= 1'b0;
      stage2_valid_q <= 1'b0;
    end else begin
      if (stage2_ready) begin
        stage2_valid_q <= stage1_valid_q;
      end

      if (stage1_ready) begin
        stage1_valid_q <= stage0_valid_q;
      end

      if (stage0_ready) begin
        stage0_valid_q <= input_valid_i;
      end
    end
  end

  always_ff @(posedge clk_i) begin
    if (!clear_i) begin
      if (stage2_ready && stage1_valid_q) begin
        stage2_accumulator_q <= stage1_accumulator_q;
        stage2_accumulator_int32_q <=
          stage1_accumulator_int32_q;
        stage2_requantized_q <= stage1_clipped;
        stage2_opcode_q <= stage1_opcode_q;
        stage2_dtype_q <= stage1_dtype_q;
        stage2_tag_q <= stage1_tag_q;
      end

      if (stage1_ready && stage0_valid_q) begin
        stage1_accumulator_q <= stage0_accumulator_q;
        stage1_quotient_q <= stage0_quotient;
        stage1_remainder_q <= stage0_remainder;
        stage1_halfway_q <= stage0_halfway;
        stage1_negative_q <= stage0_negative;
        stage1_shift_zero_q <= stage0_shift_q == 0;
        stage1_accumulator_int32_q <=
          saturate_int32(stage0_accumulator_ext);
        stage1_opcode_q <= stage0_opcode_q;
        stage1_dtype_q <= stage0_dtype_q;
        stage1_tag_q <= stage0_tag_q;
      end

      if (stage0_ready && input_valid_i) begin
        stage0_accumulator_q <= accumulator_i;
        stage0_opcode_q <= opcode_i;
        stage0_dtype_q <= dtype_i;
        stage0_shift_q <= shift_i;
        stage0_tag_q <= tag_i;
      end
    end
  end

  logic [31:0] selected_old_word;
  logic signed [64:0] accumulated_ext;
  logic [31:0] accumulated_int32;
  logic [31:0] selected_int32;

  always_comb begin
    selected_old_word = byte_lane_i[2]
      ? old_beat_i[63:32] : old_beat_i[31:0];
    accumulated_ext = {
      stage2_accumulator_q[63],
      stage2_accumulator_q
    } + (
      stage2_opcode_q == NPU_MATRIX_GEMM_ACCUM
        ? {{33{selected_old_word[31]}}, selected_old_word}
        : 65'sd0
    );
    accumulated_int32 = saturate_int32(accumulated_ext);
    selected_int32 =
      stage2_opcode_q == NPU_MATRIX_GEMM_ACCUM
        ? accumulated_int32
        : stage2_accumulator_int32_q;

    local_psum_data_o = stage2_accumulator_int32_q;

    direct_write_data_o = 64'd0;
    direct_write_strobe_o = 8'h0f;
    if (byte_lane_i[2]) begin
      direct_write_data_o[63:32] =
        stage2_accumulator_int32_q;
      direct_write_strobe_o = 8'hf0;
    end else begin
      direct_write_data_o[31:0] =
        stage2_accumulator_int32_q;
    end

    if (
      stage2_opcode_q == NPU_MATRIX_GEMM_ACCUM ||
      stage2_dtype_q == NPU_DTYPE_INT32
    ) begin
      merged_write_data_o = old_beat_i;
      if (byte_lane_i[2])
        merged_write_data_o[63:32] = selected_int32;
      else
        merged_write_data_o[31:0] = selected_int32;
      merged_write_strobe_o =
        byte_lane_i[2] ? 8'hf0 : 8'h0f;
    end else begin
      merged_write_data_o = store_element_data(
        old_beat_i,
        stage2_requantized_q,
        byte_lane_i,
        high_nibble_i,
        stage2_dtype_q
      );
      merged_write_strobe_o =
        store_element_strb(byte_lane_i, stage2_dtype_q);
    end
  end

endmodule
