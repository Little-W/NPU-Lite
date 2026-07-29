/*
 * The flattened panel ports retain a regular sixteen-bit slot per entry.
 * INT8 and INT4 layouts intentionally read only the low bits of many slots.
 */
/* verilator lint_off UNUSEDSIGNAL */
module npu_matrix_outer_operand_packer #(
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
  localparam int unsigned B_COL_COUNT = GROUP_COUNT * 4,
  localparam int unsigned B_LOCAL_W = GROUP_COUNT * 256,
  localparam int unsigned BUNDLE_COUNT_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT + 1)
) (
  input  logic [1:0]    dtype_i,
  input  logic [BUNDLE_COUNT_W-1:0] col_bundle_count_i,
  input  logic [GROUP_OPERAND_W-1:0] a_local_i,
  input  logic [B_LOCAL_W-1:0] b_local_i,
  output logic [GROUP_OPERAND_W-1:0] operand_a_o,
  output logic [GROUP_OPERAND_W-1:0] operand_b_o
);
/* verilator lint_on UNUSEDSIGNAL */

  import npu_engine_pkg::*;

  /*
   * The local A buffer is flattened as A[row][k].  The local B buffer is
   * flattened as B[k][column].  Each entry occupies sixteen bits; narrower
   * data types use the low eight or four bits.
   *
   * Each supported group allocation is a power of two.  Group g uses row
   * floor(g / bundle_count) and bundle (g modulo bundle_count).
   */
  wire [63:0] a_int16 [0:GROUP_COUNT-1];
  wire [63:0] a_int8 [0:GROUP_COUNT-1];
  wire [63:0] a_int4 [0:GROUP_COUNT-1];
  wire [63:0] b_int16 [0:GROUP_COUNT-1];
  wire [63:0] b_int8 [0:GROUP_COUNT-1];
  wire [63:0] b_int4 [0:GROUP_COUNT-1];
  logic [63:0] a_selected [0:GROUP_COUNT-1];
  logic [63:0] b_selected [0:GROUP_COUNT-1];

  initial begin : check_operand_packer_parameters
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Outer operand packer supports 4 to 16 groups");
    if ((GROUP_COUNT & (GROUP_COUNT - 1)) != 0)
      $fatal(1, "Outer operand packer group count must be a power of 2");
  end

  for (genvar row = 0;
       row < GROUP_COUNT;
       row++) begin : g_a_row
    localparam integer A_BASE = row * 4 * 16;
    wire [15:0] a0 = a_local_i[A_BASE + 0 * 16 +: 16];
    wire [7:0] a1 = a_local_i[A_BASE + 1 * 16 +: 8];
    wire [3:0] a2 = a_local_i[A_BASE + 2 * 16 +: 4];
    wire [3:0] a3 = a_local_i[A_BASE + 3 * 16 +: 4];

    assign a_int16[row] = {48'd0, a0};
    assign a_int8[row] = {
      32'd0,
      a1, a0[7:0],
      a1, a0[7:0]
    };
    assign a_int4[row] = {
      4{a3, a2, a1[3:0], a0[3:0]}
    };
  end

  for (genvar bundle = 0;
       bundle < GROUP_COUNT;
       bundle++) begin : g_b_bundle
    localparam integer C16 = bundle;
    localparam integer C8 = bundle * 2;
    localparam integer C4 = bundle * 4;

    wire [15:0] b16_k0 =
      b_local_i[(0 * B_COL_COUNT + C16) * 16 +: 16];

    wire [7:0] b8_k0_c0 =
      b_local_i[(0 * B_COL_COUNT + C8 + 0) * 16 +: 8];
    wire [7:0] b8_k1_c0 =
      b_local_i[(1 * B_COL_COUNT + C8 + 0) * 16 +: 8];
    wire [7:0] b8_k0_c1 =
      b_local_i[(0 * B_COL_COUNT + C8 + 1) * 16 +: 8];
    wire [7:0] b8_k1_c1 =
      b_local_i[(1 * B_COL_COUNT + C8 + 1) * 16 +: 8];

    wire [3:0] b4_k0_c0 =
      b_local_i[(0 * B_COL_COUNT + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k1_c0 =
      b_local_i[(1 * B_COL_COUNT + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k2_c0 =
      b_local_i[(2 * B_COL_COUNT + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k3_c0 =
      b_local_i[(3 * B_COL_COUNT + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k0_c1 =
      b_local_i[(0 * B_COL_COUNT + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k1_c1 =
      b_local_i[(1 * B_COL_COUNT + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k2_c1 =
      b_local_i[(2 * B_COL_COUNT + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k3_c1 =
      b_local_i[(3 * B_COL_COUNT + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k0_c2 =
      b_local_i[(0 * B_COL_COUNT + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k1_c2 =
      b_local_i[(1 * B_COL_COUNT + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k2_c2 =
      b_local_i[(2 * B_COL_COUNT + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k3_c2 =
      b_local_i[(3 * B_COL_COUNT + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k0_c3 =
      b_local_i[(0 * B_COL_COUNT + C4 + 3) * 16 +: 4];
    wire [3:0] b4_k1_c3 =
      b_local_i[(1 * B_COL_COUNT + C4 + 3) * 16 +: 4];
    wire [3:0] b4_k2_c3 =
      b_local_i[(2 * B_COL_COUNT + C4 + 3) * 16 +: 4];
    wire [3:0] b4_k3_c3 =
      b_local_i[(3 * B_COL_COUNT + C4 + 3) * 16 +: 4];

    assign b_int16[bundle] = {48'd0, b16_k0};
    assign b_int8[bundle] = {
      32'd0,
      b8_k1_c1, b8_k0_c1,
      b8_k1_c0, b8_k0_c0
    };
    assign b_int4[bundle] = {
      b4_k3_c3, b4_k2_c3,
      b4_k1_c3, b4_k0_c3,
      b4_k3_c2, b4_k2_c2,
      b4_k1_c2, b4_k0_c2,
      b4_k3_c1, b4_k2_c1,
      b4_k1_c1, b4_k0_c1,
      b4_k3_c0, b4_k2_c0,
      b4_k1_c0, b4_k0_c0
    };
  end

  for (genvar index = 0;
       index < GROUP_COUNT;
       index++) begin : g_dtype_select
    always_comb begin
      case (dtype_i)
        NPU_DTYPE_INT16: begin
          a_selected[index] = a_int16[index];
          b_selected[index] = b_int16[index];
        end
        NPU_DTYPE_INT8: begin
          a_selected[index] = a_int8[index];
          b_selected[index] = b_int8[index];
        end
        default: begin
          a_selected[index] = a_int4[index];
          b_selected[index] = b_int4[index];
        end
      endcase
    end
  end

  for (genvar group = 0;
       group < GROUP_COUNT;
       group++) begin : g_group_select
    always_comb begin
      operand_a_o[group * 64 +: 64] = 64'd0;
      operand_b_o[group * 64 +: 64] = 64'd0;
      case (int'(col_bundle_count_i))
        1: begin
          operand_a_o[group * 64 +: 64] = a_selected[group];
          operand_b_o[group * 64 +: 64] = b_selected[0];
        end
        2: begin
          operand_a_o[group * 64 +: 64] =
            a_selected[group / 2];
          operand_b_o[group * 64 +: 64] =
            b_selected[group % 2];
        end
        4: begin
          operand_a_o[group * 64 +: 64] =
            a_selected[group / 4];
          operand_b_o[group * 64 +: 64] =
            b_selected[group % 4];
        end
        8: begin
          operand_a_o[group * 64 +: 64] =
            a_selected[group / 8];
          operand_b_o[group * 64 +: 64] =
            b_selected[group % 8];
        end
        16: begin
          operand_a_o[group * 64 +: 64] =
            a_selected[group / 16];
          operand_b_o[group * 64 +: 64] =
            b_selected[group % 16];
        end
        default: begin end
      endcase
    end
  end

endmodule
