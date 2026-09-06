module npu_matrix_outer_operand_array_packer #(
  parameter int unsigned PE_ROWS = 16,
  parameter int unsigned PE_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (PE_ROWS / 4) * (PE_COLS / 4),
  localparam int unsigned A_LOCAL_W = GROUP_COUNT * 64,
  localparam int unsigned B_LOCAL_W = GROUP_COUNT * 256,
  localparam int unsigned B_COL_COUNT = GROUP_COUNT * 4
) (
  input  logic [1:0] dtype_i,
  input  logic [A_LOCAL_W-1:0] a_local_i,
  input  logic [B_LOCAL_W-1:0] b_local_i,
  output logic [PE_ROWS*64-1:0] row_operands_o,
  output logic [PE_COLS*64-1:0] col_operands_o
);

  import npu_engine_pkg::*;

  wire unused_input_bits = ^{a_local_i, b_local_i};

  /*
   * The full 16x16 array consumes four K values per INT8 step.  The row
   * word is {A[k+3], A[k+2], A[k+1], A[k]}, and the column word uses the
   * same order for B.  For INT16 the PE reads the low sixteen bits, so the
   * K0 entry is already in the required location.
   */
  initial begin : check_array_packer_parameters
    if (PE_ROWS != GROUP_COUNT || PE_COLS > B_COL_COUNT)
      $fatal(1, "Array operand packer requires one A row per group");
  end

  for (genvar row = 0; row < PE_ROWS; row++) begin : g_row
    always_comb begin
      if (dtype_i == NPU_DTYPE_INT16)
        row_operands_o[row * 64 +: 64] = {
          48'd0,
          a_local_i[(row * 4 + 0) * 16 +: 16]
        };
      else
        row_operands_o[row * 64 +: 64] = {
          32'd0,
          a_local_i[(row * 4 + 3) * 16 +: 8],
          a_local_i[(row * 4 + 2) * 16 +: 8],
          a_local_i[(row * 4 + 1) * 16 +: 8],
          a_local_i[(row * 4 + 0) * 16 +: 8]
        };
    end
  end

  for (genvar col = 0; col < PE_COLS; col++) begin : g_col
    always_comb begin
      if (dtype_i == NPU_DTYPE_INT16)
        col_operands_o[col * 64 +: 64] = {
          48'd0,
          b_local_i[(0 * B_COL_COUNT + col) * 16 +: 16]
        };
      else
        col_operands_o[col * 64 +: 64] = {
          32'd0,
          b_local_i[(3 * B_COL_COUNT + col) * 16 +: 8],
          b_local_i[(2 * B_COL_COUNT + col) * 16 +: 8],
          b_local_i[(1 * B_COL_COUNT + col) * 16 +: 8],
          b_local_i[(0 * B_COL_COUNT + col) * 16 +: 8]
        };
    end
  end

endmodule
