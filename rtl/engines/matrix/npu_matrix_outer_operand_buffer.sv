module npu_matrix_outer_operand_buffer #(
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned A_LOCAL_W = GROUP_COUNT * 64,
  localparam int unsigned B_LOCAL_W = GROUP_COUNT * 256,
  localparam int unsigned ROW_INDEX_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT),
  localparam int unsigned B_COL_COUNT = GROUP_COUNT * 4,
  localparam int unsigned B_COL_INDEX_W =
    (B_COL_COUNT <= 1) ? 1 : $clog2(B_COL_COUNT)
) (
  input  logic          clk_i,
  input  logic          clear_i,

  input  logic          a_write_valid_i,
  input  logic [ROW_INDEX_W-1:0] a_write_row_i,
  input  logic [1:0]    a_write_k_i,
  input  logic [15:0]   a_write_data_i,

  input  logic          b_write_valid_i,
  input  logic [1:0]    b_write_k_i,
  input  logic [B_COL_INDEX_W-1:0] b_write_col_i,
  input  logic [15:0]   b_write_data_i,

  output logic [A_LOCAL_W-1:0] a_local_o,
  output logic [B_LOCAL_W-1:0] b_local_o
);

  /*
   * One local entry always occupies sixteen bits.  INT8 uses its low byte;
   * INT16 uses all sixteen bits.  Keeping the same storage shape for the two
   * data types lets the outer-product array read four adjacent K values in
   * one step, and avoids data-dependent bit selection in the load path.
   *
   * A is stored as A[row][k]; B is stored as B[k][column].  The flattened
   * output ports use the same order, so each generated register has a fixed
   * write target and a fixed output slice.
   */
  logic [15:0] a_q [0:GROUP_COUNT-1][0:3];
  logic [15:0] b_q [0:3][0:B_COL_COUNT-1];

  initial begin : check_operand_buffer_parameters
    if (BASE_MUL_ROWS == 0 || BASE_MUL_COLS == 0)
      $fatal(1, "Base multiplier dimensions must be positive");
    if ((BASE_MUL_ROWS % 4) != 0 ||
        (BASE_MUL_COLS % 4) != 0)
      $fatal(1, "Base multiplier dimensions must be multiples of 4");
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Outer operand buffer supports 4 to 16 groups");
    if ((GROUP_COUNT & (GROUP_COUNT - 1)) != 0)
      $fatal(1, "Outer operand buffer group count must be a power of 2");
  end

  for (genvar row = 0; row < GROUP_COUNT; row++) begin : g_a_storage
    for (genvar k = 0; k < 4; k++) begin : g_a_k
      always_ff @(posedge clk_i) begin
        if (clear_i)
          a_q[row][k] <= 16'd0;
        else if (a_write_valid_i &&
                 a_write_row_i == ROW_INDEX_W'(row) &&
                 a_write_k_i == 2'(k))
          a_q[row][k] <= a_write_data_i;
      end

      always_comb
        a_local_o[(row * 4 + k) * 16 +: 16] = a_q[row][k];
    end
  end

  for (genvar k = 0; k < 4; k++) begin : g_b_storage_k
    for (genvar col = 0; col < B_COL_COUNT; col++) begin : g_b_storage_col
      always_ff @(posedge clk_i) begin
        if (clear_i)
          b_q[k][col] <= 16'd0;
        else if (b_write_valid_i &&
                 b_write_k_i == 2'(k) &&
                 b_write_col_i == B_COL_INDEX_W'(col))
          b_q[k][col] <= b_write_data_i;
      end

      always_comb
        b_local_o[(k * B_COL_COUNT + col) * 16 +: 16] = b_q[k][col];
    end
  end

endmodule
