module npu_matrix_psum_pipeline #(
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          clear_i,
  input  logic          block_start_i,
  input  logic [1:0]    block_dtype_i,

  output logic          request_slot_ready_o,
  input  logic          request_accept_i,
  input  logic [10:0]   request_tag_i,
  input  logic          request_last_step_i,

  input  logic          response_valid_i,
  input  logic [10:0]   response_tag_i,
  input  logic          response_elementwise_i,
  input  logic [1:0]    response_dtype_a_i,
  input  logic [1:0]    response_dtype_b_i,
  input  logic [GROUP_COUNT-1:0] response_group_enable_i,
  input  logic          response_pair_valid_i,
  input  logic          response_error_i,
  input  logic [GROUP_OPERAND_W-1:0] response_contributions_i,

  output logic          response_update_o,
  output logic          response_error_o,
  output logic          block_done_o,
  output logic [GROUP_OPERAND_W-1:0] block_sum_o,
  output logic          request_outstanding_o
);

  import npu_engine_pkg::*;

  logic block_active_q;
  logic [1:0] block_dtype_q;
  logic request_outstanding_q;
  logic [10:0] request_tag_q;
  logic request_last_step_q;
  logic [63:0] segment_accum_q [0:GROUP_COUNT-1];
  logic [63:0] segment_sum [0:GROUP_COUNT-1];
  logic block_done_q;

  initial begin : check_psum_pipeline_parameters
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Matrix partial-sum pipeline supports 4 to 16 groups");
    if ((GROUP_COUNT & (GROUP_COUNT - 1)) != 0)
      $fatal(1, "Matrix partial-sum group count must be a power of 2");
  end

  wire response_metadata_valid =
    response_tag_i == request_tag_q &&
    !response_elementwise_i &&
    response_dtype_a_i == block_dtype_q &&
    response_dtype_b_i == block_dtype_q &&
    response_group_enable_i == {GROUP_COUNT{1'b1}} &&
    response_pair_valid_i &&
    !response_error_i;

  assign request_slot_ready_o =
    block_active_q &&
    (block_dtype_q == NPU_DTYPE_INT8 ||
     block_dtype_q == NPU_DTYPE_INT16) &&
    !request_outstanding_q;
  assign request_outstanding_o = request_outstanding_q;
  assign response_update_o =
    response_valid_i &&
    block_active_q &&
    request_outstanding_q &&
    response_metadata_valid;
  assign response_error_o =
    response_valid_i &&
    block_active_q &&
    (
      !request_outstanding_q ||
      !response_metadata_valid
    );
  assign block_done_o = block_done_q;
  for (genvar group = 0;
       group < GROUP_COUNT;
       group++) begin : g_block_sum
    assign block_sum_o[group * 64 +: 64] = segment_accum_q[group];
  end

  generate
    for (genvar group = 0;
         group < GROUP_COUNT;
         group++) begin : g_segment_adder
      npu_matrix_segmented_adder64 u_segment_adder (
        .dtype_i(block_dtype_q),
        .a_i(segment_accum_q[group]),
        .b_i(response_contributions_i[group * 64 +: 64]),
        .sum_o(segment_sum[group])
      );

    end
  endgenerate

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      block_active_q <= 1'b0;
      block_dtype_q <= 2'd0;
      request_outstanding_q <= 1'b0;
      request_tag_q <= 11'd0;
      request_last_step_q <= 1'b0;
      block_done_q <= 1'b0;
      for (integer group = 0; group < GROUP_COUNT; group++)
        segment_accum_q[group] <= 64'd0;
    end else if (clear_i) begin
      block_active_q <= 1'b0;
      request_outstanding_q <= 1'b0;
      request_last_step_q <= 1'b0;
      block_done_q <= 1'b0;
      for (integer group = 0; group < GROUP_COUNT; group++)
        segment_accum_q[group] <= 64'd0;
    end else begin
      block_done_q <= 1'b0;

      if (block_start_i) begin
        block_active_q <=
          block_dtype_i == NPU_DTYPE_INT8 ||
          block_dtype_i == NPU_DTYPE_INT16;
        block_dtype_q <= block_dtype_i;
        request_outstanding_q <= 1'b0;
        request_last_step_q <= 1'b0;
        for (integer group = 0; group < GROUP_COUNT; group++)
          segment_accum_q[group] <= 64'd0;
      end

      if (request_accept_i) begin
        request_outstanding_q <= 1'b1;
        request_tag_q <= request_tag_i;
        request_last_step_q <= request_last_step_i;
      end

      if (response_update_o) begin
        request_outstanding_q <= 1'b0;
        for (integer group = 0; group < GROUP_COUNT; group++)
          segment_accum_q[group] <= segment_sum[group];
        if (request_last_step_q) begin
          block_active_q <= 1'b0;
          block_done_q <= 1'b1;
        end
      end else if (response_error_o) begin
        block_active_q <= 1'b0;
        request_outstanding_q <= 1'b0;
      end
    end
  end

endmodule
