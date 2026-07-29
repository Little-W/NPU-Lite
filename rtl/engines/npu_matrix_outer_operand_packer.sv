/*
 * The flattened panel ports retain a regular sixteen-bit slot per entry.
 * INT8 and INT4 layouts intentionally read only the low bits of many slots.
 */
/* verilator lint_off UNUSEDSIGNAL */
module npu_matrix_outer_operand_packer (
  input  logic [1:0]    dtype_i,
  input  logic [2:0]    col_bundle_count_i,
  input  logic [255:0]  a_local_i,
  input  logic [1023:0] b_local_i,
  output logic [255:0]  operand_a_o,
  output logic [255:0]  operand_b_o
);
/* verilator lint_on UNUSEDSIGNAL */

  import npu_engine_pkg::*;

  /*
   * The local A buffer is flattened as A[row][k].  The local B buffer is
   * flattened as B[k][column].  Each entry occupies sixteen bits; narrower
   * data types use the low eight or four bits.
   *
   * Only nine packing layouts exist: three data types multiplied by three
   * group allocations.  All product positions below are constant, so this
   * module uses fixed slices and concatenations instead of variable array
   * indices, variable part-selects, or run-time multiplication.
   */
  wire [63:0] a_int16 [0:3];
  wire [63:0] a_int8 [0:3];
  wire [63:0] a_int4 [0:3];
  wire [63:0] b_int16 [0:3];
  wire [63:0] b_int8 [0:3];
  wire [63:0] b_int4 [0:3];

  for (genvar row = 0; row < 4; row++) begin : g_a_row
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

  for (genvar bundle = 0; bundle < 4; bundle++) begin : g_b_bundle
    localparam integer C16 = bundle;
    localparam integer C8 = bundle * 2;
    localparam integer C4 = bundle * 4;

    wire [15:0] b16_k0 =
      b_local_i[(0 * 16 + C16) * 16 +: 16];

    wire [7:0] b8_k0_c0 =
      b_local_i[(0 * 16 + C8 + 0) * 16 +: 8];
    wire [7:0] b8_k1_c0 =
      b_local_i[(1 * 16 + C8 + 0) * 16 +: 8];
    wire [7:0] b8_k0_c1 =
      b_local_i[(0 * 16 + C8 + 1) * 16 +: 8];
    wire [7:0] b8_k1_c1 =
      b_local_i[(1 * 16 + C8 + 1) * 16 +: 8];

    wire [3:0] b4_k0_c0 =
      b_local_i[(0 * 16 + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k1_c0 =
      b_local_i[(1 * 16 + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k2_c0 =
      b_local_i[(2 * 16 + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k3_c0 =
      b_local_i[(3 * 16 + C4 + 0) * 16 +: 4];
    wire [3:0] b4_k0_c1 =
      b_local_i[(0 * 16 + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k1_c1 =
      b_local_i[(1 * 16 + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k2_c1 =
      b_local_i[(2 * 16 + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k3_c1 =
      b_local_i[(3 * 16 + C4 + 1) * 16 +: 4];
    wire [3:0] b4_k0_c2 =
      b_local_i[(0 * 16 + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k1_c2 =
      b_local_i[(1 * 16 + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k2_c2 =
      b_local_i[(2 * 16 + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k3_c2 =
      b_local_i[(3 * 16 + C4 + 2) * 16 +: 4];
    wire [3:0] b4_k0_c3 =
      b_local_i[(0 * 16 + C4 + 3) * 16 +: 4];
    wire [3:0] b4_k1_c3 =
      b_local_i[(1 * 16 + C4 + 3) * 16 +: 4];
    wire [3:0] b4_k2_c3 =
      b_local_i[(2 * 16 + C4 + 3) * 16 +: 4];
    wire [3:0] b4_k3_c3 =
      b_local_i[(3 * 16 + C4 + 3) * 16 +: 4];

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

  logic [255:0] a_rows;
  logic [255:0] b_bundles;
  always_comb begin
    case (dtype_i)
      NPU_DTYPE_INT16: begin
        a_rows = {
          a_int16[3], a_int16[2],
          a_int16[1], a_int16[0]
        };
        b_bundles = {
          b_int16[3], b_int16[2],
          b_int16[1], b_int16[0]
        };
      end
      NPU_DTYPE_INT8: begin
        a_rows = {
          a_int8[3], a_int8[2],
          a_int8[1], a_int8[0]
        };
        b_bundles = {
          b_int8[3], b_int8[2],
          b_int8[1], b_int8[0]
        };
      end
      default: begin
        a_rows = {
          a_int4[3], a_int4[2],
          a_int4[1], a_int4[0]
        };
        b_bundles = {
          b_int4[3], b_int4[2],
          b_int4[1], b_int4[0]
        };
      end
    endcase
  end

  always_comb begin
    case (col_bundle_count_i)
      3'd1: begin
        operand_a_o = a_rows;
        operand_b_o = {4{b_bundles[63:0]}};
      end
      3'd2: begin
        operand_a_o = {
          a_rows[127:64], a_rows[127:64],
          a_rows[63:0], a_rows[63:0]
        };
        operand_b_o = {
          b_bundles[127:64], b_bundles[63:0],
          b_bundles[127:64], b_bundles[63:0]
        };
      end
      default: begin
        operand_a_o = {4{a_rows[63:0]}};
        operand_b_o = b_bundles;
      end
    endcase
  end

endmodule
