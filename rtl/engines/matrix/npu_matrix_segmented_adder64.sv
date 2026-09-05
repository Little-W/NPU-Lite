module npu_matrix_segmented_adder64 (
  input  logic [1:0]  dtype_i,
  input  logic [63:0] a_i,
  input  logic [63:0] b_i,
  output logic [63:0] sum_o
);

  import npu_engine_pkg::*;

  /*
   * The physical datapath is one 64-bit carry chain.  Masking the high bit
   * of each active lane cuts carry propagation at 16-bit or 32-bit
   * boundaries; XOR restores that bit after the addition.  The same chain
   * therefore implements four 16-bit INT4 accumulators, two 32-bit INT8
   * accumulators, or one 64-bit INT16 accumulator.
   *
   * Matrix dispatch accepts only INT4/INT8/INT16 here.  The default uses the
   * widest configuration so the result does not need a second 64-bit output
   * mux solely for an unreachable encoding.
   */
  always_comb begin
    logic [63:0] lane_high_mask;
    logic [63:0] low_lane_sum;

    case (dtype_i)
      NPU_DTYPE_INT4:
        lane_high_mask = 64'h8000_8000_8000_8000;
      NPU_DTYPE_INT8:
        lane_high_mask = 64'h8000_0000_8000_0000;
      default:
        lane_high_mask = 64'h8000_0000_0000_0000;
    endcase

    low_lane_sum =
      (a_i & ~lane_high_mask) +
      (b_i & ~lane_high_mask);
    sum_o = low_lane_sum ^ ((a_i ^ b_i) & lane_high_mask);
  end

endmodule
