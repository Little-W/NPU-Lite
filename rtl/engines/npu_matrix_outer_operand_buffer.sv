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
   * The engine presents A in row-major order with K changing fastest and B
   * in K-major order with the column changing fastest.  Every generated
   * register bank below therefore has a constant destination.  The row and
   * column counters only enable one fixed bank; they are never used as an
   * array index on the left-hand side of an assignment.
   *
   * The banks keep only the bits used by each K position.  K0 can carry an
   * INT16 element, K1 can carry an INT8 element, and K2/K3 carry INT4
   * elements.  B uses the same widths while its active column count grows
   * from GROUP_COUNT to two or four times GROUP_COUNT.
   */
  logic [15:0] a_k0_q [0:GROUP_COUNT-1];
  logic [7:0]  a_k1_q [0:GROUP_COUNT-1];
  logic [3:0]  a_k2_q [0:GROUP_COUNT-1];
  logic [3:0]  a_k3_q [0:GROUP_COUNT-1];

  logic [15:0] b_k0_w16_q [0:GROUP_COUNT-1];
  logic [7:0]  b_k0_w8_q [0:GROUP_COUNT-1];
  logic [3:0]  b_k0_w4_q [0:GROUP_COUNT*2-1];
  logic [7:0]  b_k1_w8_q [0:GROUP_COUNT*2-1];
  logic [3:0]  b_k1_w4_q [0:GROUP_COUNT*2-1];
  logic [3:0]  b_k2_q [0:B_COL_COUNT-1];
  logic [3:0]  b_k3_q [0:B_COL_COUNT-1];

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

  for (genvar a_row = 0;
       a_row < GROUP_COUNT;
       a_row++) begin : g_a_storage
    always_ff @(posedge clk_i) begin
      if (clear_i) begin
        a_k0_q[a_row] <= 16'd0;
        a_k1_q[a_row] <= 8'd0;
        a_k2_q[a_row] <= 4'd0;
        a_k3_q[a_row] <= 4'd0;
      end else if (
        a_write_valid_i &&
        a_write_row_i == ROW_INDEX_W'(a_row)
      ) begin
        case (a_write_k_i)
          2'd0: a_k0_q[a_row] <= a_write_data_i;
          2'd1: a_k1_q[a_row] <= a_write_data_i[7:0];
          2'd2: a_k2_q[a_row] <= a_write_data_i[3:0];
          default: a_k3_q[a_row] <= a_write_data_i[3:0];
        endcase
      end
    end
  end

  /*
   * Columns below GROUP_COUNT hold all sixteen K0 bits.  The next
   * GROUP_COUNT columns need eight K0 bits, and the remaining columns need
   * four.  K1 has an eight-bit first half and a four-bit second half.
   */
  for (genvar b_col = 0;
       b_col < GROUP_COUNT;
       b_col++) begin : g_b_storage_w16
    always_ff @(posedge clk_i) begin
      if (clear_i) begin
        b_k0_w16_q[b_col] <= 16'd0;
        b_k1_w8_q[b_col] <= 8'd0;
        b_k2_q[b_col] <= 4'd0;
        b_k3_q[b_col] <= 4'd0;
      end else if (
        b_write_valid_i &&
        b_write_col_i == B_COL_INDEX_W'(b_col)
      ) begin
        case (b_write_k_i)
          2'd0: b_k0_w16_q[b_col] <= b_write_data_i;
          2'd1: b_k1_w8_q[b_col] <= b_write_data_i[7:0];
          2'd2: b_k2_q[b_col] <= b_write_data_i[3:0];
          default: b_k3_q[b_col] <= b_write_data_i[3:0];
        endcase
      end
    end
  end

  for (genvar b_col = GROUP_COUNT;
       b_col < GROUP_COUNT * 2;
       b_col++) begin : g_b_storage_w8
    localparam int unsigned B_LOCAL_COL = b_col - GROUP_COUNT;
    always_ff @(posedge clk_i) begin
      if (clear_i) begin
        b_k0_w8_q[B_LOCAL_COL] <= 8'd0;
        b_k1_w8_q[b_col] <= 8'd0;
        b_k2_q[b_col] <= 4'd0;
        b_k3_q[b_col] <= 4'd0;
      end else if (
        b_write_valid_i &&
        b_write_col_i == B_COL_INDEX_W'(b_col)
      ) begin
        case (b_write_k_i)
          2'd0: b_k0_w8_q[B_LOCAL_COL] <= b_write_data_i[7:0];
          2'd1: b_k1_w8_q[b_col] <= b_write_data_i[7:0];
          2'd2: b_k2_q[b_col] <= b_write_data_i[3:0];
          default: b_k3_q[b_col] <= b_write_data_i[3:0];
        endcase
      end
    end
  end

  for (genvar b_col = GROUP_COUNT * 2;
       b_col < B_COL_COUNT;
       b_col++) begin : g_b_storage_w4
    localparam int unsigned B_LOCAL_COL = b_col - GROUP_COUNT * 2;
    always_ff @(posedge clk_i) begin
      if (clear_i) begin
        b_k0_w4_q[B_LOCAL_COL] <= 4'd0;
        b_k1_w4_q[B_LOCAL_COL] <= 4'd0;
        b_k2_q[b_col] <= 4'd0;
        b_k3_q[b_col] <= 4'd0;
      end else if (
        b_write_valid_i &&
        b_write_col_i == B_COL_INDEX_W'(b_col)
      ) begin
        case (b_write_k_i)
          2'd0: b_k0_w4_q[B_LOCAL_COL] <= b_write_data_i[3:0];
          2'd1: b_k1_w4_q[B_LOCAL_COL] <= b_write_data_i[3:0];
          2'd2: b_k2_q[b_col] <= b_write_data_i[3:0];
          default: b_k3_q[b_col] <= b_write_data_i[3:0];
        endcase
      end
    end
  end

  for (genvar a_row = 0;
       a_row < GROUP_COUNT;
       a_row++) begin : g_a_output
    localparam integer A_BASE = a_row * 4 * 16;
    always_comb begin
      a_local_o[A_BASE + 0 * 16 +: 16] = a_k0_q[a_row];
      a_local_o[A_BASE + 1 * 16 +: 16] = {
        8'd0, a_k1_q[a_row]
      };
      a_local_o[A_BASE + 2 * 16 +: 16] = {
        12'd0, a_k2_q[a_row]
      };
      a_local_o[A_BASE + 3 * 16 +: 16] = {
        12'd0, a_k3_q[a_row]
      };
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
          b_local_o[B_SLOT +: 16] = b_k0_w16_q[b_col];
      end else if (
        b_k == 0 && b_col < GROUP_COUNT * 2
      ) begin : g_b_k0_w8
        always_comb
          b_local_o[B_SLOT +: 16] = {
            8'd0,
            b_k0_w8_q[b_col - GROUP_COUNT]
          };
      end else if (b_k == 0) begin : g_b_k0_w4
        always_comb
          b_local_o[B_SLOT +: 16] = {
            12'd0,
            b_k0_w4_q[b_col - GROUP_COUNT * 2]
          };
      end else if (
        b_k == 1 && b_col < GROUP_COUNT * 2
      ) begin : g_b_k1_w8
        always_comb
          b_local_o[B_SLOT +: 16] = {
            8'd0,
            b_k1_w8_q[b_col]
          };
      end else if (b_k == 1) begin : g_b_k1_w4
        always_comb
          b_local_o[B_SLOT +: 16] = {
            12'd0, b_k1_w4_q[b_col - GROUP_COUNT * 2]
          };
      end else if (b_k == 2) begin : g_b_k2
        always_comb
          b_local_o[B_SLOT +: 16] = {12'd0, b_k2_q[b_col]};
      end else begin : g_b_k3
        always_comb
          b_local_o[B_SLOT +: 16] = {12'd0, b_k3_q[b_col]};
      end
    end
  end

endmodule
