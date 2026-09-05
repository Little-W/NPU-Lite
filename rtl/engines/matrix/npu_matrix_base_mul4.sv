/*
 * Combinational signed/unsigned 4x4 base multiplier.
 *
 * The only multiplication is an unsigned 4x4 LUT core.  Signed modes use
 * modulo-2^8 correction terms, so wider INT8 and INT16 paths can reuse this
 * cell without inferring a DSP primitive.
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

  logic       a_effective_signed;
  logic       b_effective_signed;
  logic [7:0] unsigned_product;
  logic [7:0] a_sign_correction;
  logic [7:0] b_sign_correction;

  generate
    if (A_SIGN_MODE == 1) begin : g_a_signed
      assign a_effective_signed = 1'b1;
    end else if (A_SIGN_MODE == 0) begin : g_a_unsigned
      assign a_effective_signed = 1'b0;
    end else begin : g_a_dynamic
      assign a_effective_signed = a_signed_i;
    end

    if (B_SIGN_MODE == 1) begin : g_b_signed
      assign b_effective_signed = 1'b1;
    end else if (B_SIGN_MODE == 0) begin : g_b_unsigned
      assign b_effective_signed = 1'b0;
    end else begin : g_b_dynamic
      assign b_effective_signed = b_signed_i;
    end
  endgenerate

  (* use_dsp = "no" *)
  assign unsigned_product = a_i * b_i;
  assign a_sign_correction =
    (a_effective_signed && a_i[3]) ? {b_i, 4'd0} : 8'd0;
  assign b_sign_correction =
    (b_effective_signed && b_i[3]) ? {a_i, 4'd0} : 8'd0;
  assign product_o =
    unsigned_product - a_sign_correction - b_sign_correction;

endmodule
