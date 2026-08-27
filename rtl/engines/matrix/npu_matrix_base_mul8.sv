module npu_matrix_base_mul8 #(
  /*
   * Eight-bit operands need one additional signed bit after extension.
   * The direct array fixes this parameter at nine, and the shared scalar
   * MAC uses the same default.  No implementation attribute is required.
   */
  parameter int unsigned EXT_W = 9,
  /*
   * -1 keeps the run-time sign input.  A value of 0 or 1 fixes the sign
   * interpretation at elaboration, allowing the direct PE to remove mode
   * selection that is structurally constant for a byte lane.
   */
  parameter integer A_SIGN_MODE = -1,
  parameter integer B_SIGN_MODE = -1
) (
  input  logic [7:0]  a_i,
  input  logic [7:0]  b_i,
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic        a_signed_i,
  input  logic        b_signed_i,
  /* verilator lint_on UNUSEDSIGNAL */
  output logic [15:0] product_o
);

  logic signed [EXT_W-1:0] a_ext;
  logic signed [EXT_W-1:0] b_ext;

  generate
    if (A_SIGN_MODE == 1) begin : g_a_signed
      assign a_ext = $signed({{(EXT_W-8){a_i[7]}}, a_i});
    end else if (A_SIGN_MODE == 0) begin : g_a_unsigned
      assign a_ext = $signed({{(EXT_W-8){1'b0}}, a_i});
    end else begin : g_a_dynamic
      assign a_ext = a_signed_i
        ? $signed({{(EXT_W-8){a_i[7]}}, a_i})
        : $signed({{(EXT_W-8){1'b0}}, a_i});
    end
    if (B_SIGN_MODE == 1) begin : g_b_signed
      assign b_ext = $signed({{(EXT_W-8){b_i[7]}}, b_i});
    end else if (B_SIGN_MODE == 0) begin : g_b_unsigned
      assign b_ext = $signed({{(EXT_W-8){1'b0}}, b_i});
    end else begin : g_b_dynamic
      assign b_ext = b_signed_i
        ? $signed({{(EXT_W-8){b_i[7]}}, b_i})
        : $signed({{(EXT_W-8){1'b0}}, b_i});
    end
    assign product_o = 16'(a_ext * b_ext);
  endgenerate

endmodule
