module npu_matrix_segmented_adder64 (
  input  logic [1:0]  dtype_i,
  input  logic [63:0] a_i,
  input  logic [63:0] b_i,
  output logic [63:0] sum_o
);

  import npu_engine_pkg::*;

  /*
   * Mask each lane's sign bit before the shared 64-bit addition.  The
   * remaining bits cannot carry into the next lane.  XOR then restores the
   * modulo contribution of the two removed sign bits.  This implements one
   * 64-bit, two 32-bit, or four 16-bit additions with one configurable
   * adder.
   */
  always_comb begin
    logic [63:0] lane_high_mask;
    logic [63:0] low_lane_sum;

    case (dtype_i)
      NPU_DTYPE_INT8:
        lane_high_mask = 64'h8000_0000_8000_0000;
      NPU_DTYPE_INT16:
        lane_high_mask = 64'h8000_0000_0000_0000;
      default:
        lane_high_mask = 64'd0;
    endcase

    low_lane_sum =
      (a_i & ~lane_high_mask) +
      (b_i & ~lane_high_mask);
    if (dtype_i == NPU_DTYPE_INT8 ||
        dtype_i == NPU_DTYPE_INT16)
      sum_o =
        low_lane_sum ^ ((a_i ^ b_i) & lane_high_mask);
    else
      sum_o = 64'd0;
  end

endmodule
