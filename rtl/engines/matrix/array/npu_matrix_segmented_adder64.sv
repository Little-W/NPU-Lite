module npu_matrix_segmented_adder64 (
  input  logic [1:0]  dtype_i,
  input  npu_engine_pkg::npu_matrix_accum_add_word_t a_i,
  input  npu_engine_pkg::npu_matrix_accum_add_word_t b_i,
  output npu_engine_pkg::npu_matrix_accum_add_word_t sum_o
);

  import npu_engine_pkg::*;

  logic [63:0] lane_high_mask;
  logic [63:0] low_lane_sum;

  /* The FPGA maps this form to one carry chain.  Clearing the sign bit of
   * each independent lane blocks carry propagation across the lane boundary;
   * XOR then restores that lane's modulo sign bit.  INT8 (including W4A8 and
   * W6A8) uses two signed32 lanes; INT16 uses one signed64 lane. */
  always @* begin
    case (dtype_i)
      NPU_DTYPE_INT8:
        lane_high_mask = 64'h8000_0000_8000_0000;
      default:
        lane_high_mask = 64'h8000_0000_0000_0000;
    endcase
    low_lane_sum = (a_i & ~lane_high_mask) + (b_i & ~lane_high_mask);
    sum_o = low_lane_sum ^ ((a_i ^ b_i) & lane_high_mask);
  end

endmodule
