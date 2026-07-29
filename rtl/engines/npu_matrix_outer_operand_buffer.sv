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
   * Each slot keeps only the bits that can be used by a supported data type.
   *
   * A[k=0] may contain INT16, A[k=1] may contain INT8, and A[k=2:3]
   * contain INT4.  The same rule applies to B, with the active column count
   * increasing with the configured group count as the element width narrows.
   *
   * The padded outputs retain a regular sixteen-bit slot layout.  Constant
   * upper bits do not require storage.
   */
  logic [3:0] a_low4_q [0:GROUP_COUNT-1][0:3];
  logic [3:0] a_mid4_q [0:GROUP_COUNT-1][0:1];
  logic [7:0] a_high8_q [0:GROUP_COUNT-1];

  logic [3:0] b_low4_q [0:3][0:B_COL_COUNT-1];
  logic [3:0] b_mid4_q [0:1][0:GROUP_COUNT*2-1];
  logic [7:0] b_high8_q [0:GROUP_COUNT-1];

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

  integer row_index;
  integer k_index;
  integer col_index;
  always_ff @(posedge clk_i) begin
    if (clear_i) begin
      for (row_index = 0; row_index < GROUP_COUNT; row_index++) begin
        for (k_index = 0; k_index < 4; k_index++)
          a_low4_q[row_index][k_index] <= 4'd0;
        for (k_index = 0; k_index < 2; k_index++)
          a_mid4_q[row_index][k_index] <= 4'd0;
        a_high8_q[row_index] <= 8'd0;
      end

      for (k_index = 0; k_index < 4; k_index++)
        for (col_index = 0; col_index < B_COL_COUNT; col_index++)
          b_low4_q[k_index][col_index] <= 4'd0;
      for (k_index = 0; k_index < 2; k_index++)
        for (col_index = 0; col_index < GROUP_COUNT * 2; col_index++)
          b_mid4_q[k_index][col_index] <= 4'd0;
      for (col_index = 0; col_index < GROUP_COUNT; col_index++)
        b_high8_q[col_index] <= 8'd0;
    end else begin
      if (a_write_valid_i) begin
        a_low4_q[a_write_row_i][a_write_k_i] <=
          a_write_data_i[3:0];
        if (a_write_k_i < 2)
          a_mid4_q[a_write_row_i][a_write_k_i[0]] <=
            a_write_data_i[7:4];
        if (a_write_k_i == 0)
          a_high8_q[a_write_row_i] <= a_write_data_i[15:8];
      end

      if (b_write_valid_i) begin
        b_low4_q[b_write_k_i][b_write_col_i] <=
          b_write_data_i[3:0];
        if (b_write_k_i < 2 &&
            b_write_col_i <
              B_COL_INDEX_W'(GROUP_COUNT * 2))
          b_mid4_q[b_write_k_i[0]][
            b_write_col_i[B_COL_INDEX_W-2:0]
          ] <=
            b_write_data_i[7:4];
        if (b_write_k_i == 0 &&
            b_write_col_i < B_COL_INDEX_W'(GROUP_COUNT))
          b_high8_q[
            b_write_col_i[ROW_INDEX_W-1:0]
          ] <=
            b_write_data_i[15:8];
      end
    end
  end

  for (genvar a_row = 0;
       a_row < GROUP_COUNT;
       a_row++) begin : g_a_row
    for (genvar a_k = 0; a_k < 4; a_k++) begin : g_a_k
      localparam integer A_SLOT = (a_row * 4 + a_k) * 16;
      if (a_k == 0) begin : g_a_k0
        always_comb
          a_local_o[A_SLOT +: 16] = {
            a_high8_q[a_row],
            a_mid4_q[a_row][0],
            a_low4_q[a_row][0]
          };
      end else if (a_k == 1) begin : g_a_k1
        always_comb
          a_local_o[A_SLOT +: 16] = {
            8'd0,
            a_mid4_q[a_row][1],
            a_low4_q[a_row][1]
          };
      end else begin : g_a_kn
        always_comb
          a_local_o[A_SLOT +: 16] = {
            12'd0,
            a_low4_q[a_row][a_k]
          };
      end
    end
  end

  for (genvar b_k = 0; b_k < 4; b_k++) begin : g_b_k
    for (genvar b_col = 0;
         b_col < B_COL_COUNT;
         b_col++) begin : g_b_col
      localparam integer B_SLOT =
        (b_k * B_COL_COUNT + b_col) * 16;
      if (b_k == 0 && b_col < GROUP_COUNT) begin : g_b_k0_w16
        always_comb
          b_local_o[B_SLOT +: 16] = {
            b_high8_q[b_col],
            b_mid4_q[0][b_col],
            b_low4_q[0][b_col]
          };
      end else if (
        b_k < 2 && b_col < GROUP_COUNT * 2
      ) begin : g_b_w8
        always_comb
          b_local_o[B_SLOT +: 16] = {
            8'd0,
            b_mid4_q[b_k][b_col],
            b_low4_q[b_k][b_col]
          };
      end else begin : g_b_w4
        always_comb
          b_local_o[B_SLOT +: 16] = {
            12'd0,
            b_low4_q[b_k][b_col]
          };
      end
    end
  end

endmodule
