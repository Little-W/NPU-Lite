module npu_matrix_segmented_adder64 (
  input  logic [1:0]  dtype_i,
  input  logic [63:0] a_i,
  input  logic [63:0] b_i,
  output logic [63:0] sum_o
);

  import npu_engine_pkg::*;

  logic [63:0] lane_high_mask;
  logic [63:0] low_lane_sum;

  /* The FPGA maps this form to one carry chain.  Clearing the sign bit of
   * each independent lane blocks carry propagation across the lane boundary;
   * XOR then restores that lane's modulo sign bit.  W4A4 uses four signed16
   * lanes, INT8 (including W4A8/W6A8) uses two signed32 lanes, and INT16
   * uses one signed64 lane. */
  always @* begin
    case (dtype_i)
      NPU_DTYPE_INT4:
        lane_high_mask = 64'h8000_8000_8000_8000;
      NPU_DTYPE_INT8:
        lane_high_mask = 64'h8000_0000_8000_0000;
      default:
        lane_high_mask = 64'h8000_0000_0000_0000;
    endcase
    low_lane_sum = (a_i & ~lane_high_mask) + (b_i & ~lane_high_mask);
    sum_o = low_lane_sum ^ ((a_i ^ b_i) & lane_high_mask);
  end

endmodule
