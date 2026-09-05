/*
 * Combinational signed/unsigned 4x4 base multiplier.
 *
 * The 4-bit operand is extended by one sign-control bit before entering the
 * LUT multiplier.  Wider INT8 and INT16 paths reuse this cell; the explicit
 * attribute prevents inference of a DSP primitive.
 */
module npu_matrix_base_mul4 #(
  parameter integer A_SIGN_MODE = -1,
  parameter integer B_SIGN_MODE = -1
) (
  input  logic [3:0] a_i,
  input  logic [3:0] b_i,
  /* Fixed-sign instances intentionally leave one or both controls unused. */
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic       a_signed_i,
  input  logic       b_signed_i,
  /* verilator lint_on UNUSEDSIGNAL */
  output logic [7:0] product_o
);

  generate
    if (A_SIGN_MODE == 0 && B_SIGN_MODE == 0) begin : g_unsigned
      (* use_dsp = "no" *) logic [7:0] full_product;
      assign full_product = a_i * b_i;
      assign product_o = full_product;
    end else if (A_SIGN_MODE == 1 && B_SIGN_MODE == 1) begin : g_signed
      (* use_dsp = "no" *) logic signed [7:0] full_product;
      assign full_product = $signed(a_i) * $signed(b_i);
      assign product_o = full_product;
    end else begin : g_mixed_or_dynamic
      logic signed [4:0] a_extended;
      logic signed [4:0] b_extended;
      (* use_dsp = "no" *) logic signed [7:0] full_product;

      if (A_SIGN_MODE == 1) begin : g_a_signed
        assign a_extended = $signed({a_i[3], a_i});
      end else if (A_SIGN_MODE == 0) begin : g_a_unsigned
        assign a_extended = $signed({1'b0, a_i});
      end else begin : g_a_dynamic
        assign a_extended = $signed({a_signed_i && a_i[3], a_i});
      end

      if (B_SIGN_MODE == 1) begin : g_b_signed
        assign b_extended = $signed({b_i[3], b_i});
      end else if (B_SIGN_MODE == 0) begin : g_b_unsigned
        assign b_extended = $signed({1'b0, b_i});
      end else begin : g_b_dynamic
        assign b_extended = $signed({b_signed_i && b_i[3], b_i});
      end

      assign full_product = a_extended * b_extended;
      assign product_o = full_product;
    end
  endgenerate

endmodule
