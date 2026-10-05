/* Combinational signed/unsigned 4x8 base multiplier shared by Matrix modes. */
module npu_matrix_base_mul4x8 #(
  parameter integer A_SIGN_MODE = -1,
  parameter integer B_SIGN_MODE = -1
) (
  input  logic [3:0] a_i,
  input  logic [7:0] b_i,
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic       a_signed_i,
  input  logic       b_signed_i,
  /* verilator lint_on UNUSEDSIGNAL */
  output logic [11:0] product_o
);

  logic signed [4:0] a_extended;
  logic signed [8:0] b_extended;
  logic signed [11:0] full_product;

  generate
    if (A_SIGN_MODE == 1) begin : g_a_signed
      assign a_extended = $signed({a_i[3], a_i});
    end else if (A_SIGN_MODE == 0) begin : g_a_unsigned
      assign a_extended = $signed({1'b0, a_i});
    end else begin : g_a_dynamic
      assign a_extended = $signed({a_signed_i && a_i[3], a_i});
    end

    if (B_SIGN_MODE == 1) begin : g_b_signed
      assign b_extended = $signed({b_i[7], b_i});
    end else if (B_SIGN_MODE == 0) begin : g_b_unsigned
      assign b_extended = $signed({1'b0, b_i});
    end else begin : g_b_dynamic
      assign b_extended = $signed({b_signed_i && b_i[7], b_i});
    end
  endgenerate

  assign full_product = a_extended * b_extended;
  assign product_o = full_product;

endmodule
