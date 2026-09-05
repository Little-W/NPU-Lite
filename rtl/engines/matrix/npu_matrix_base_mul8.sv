module npu_matrix_base_mul8 #(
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

  logic [7:0] digit_product [0:3];
  logic signed [15:0] term_uu;
  logic signed [15:0] term_us;
  logic signed [15:0] term_su;
  logic signed [15:0] term_ss;
  logic a_effective_signed;
  logic b_effective_signed;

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

    npu_matrix_base_mul4 #(
      .A_SIGN_MODE(0), .B_SIGN_MODE(0)
    ) u_uu (
      .a_i(a_i[3:0]), .b_i(b_i[3:0]),
      .a_signed_i(1'b0), .b_signed_i(1'b0),
      .product_o(digit_product[0])
    );
    npu_matrix_base_mul4 #(
      .A_SIGN_MODE(0), .B_SIGN_MODE(B_SIGN_MODE)
    ) u_us (
      .a_i(a_i[3:0]), .b_i(b_i[7:4]),
      .a_signed_i(1'b0), .b_signed_i(b_signed_i),
      .product_o(digit_product[1])
    );
    npu_matrix_base_mul4 #(
      .A_SIGN_MODE(A_SIGN_MODE), .B_SIGN_MODE(0)
    ) u_su (
      .a_i(a_i[7:4]), .b_i(b_i[3:0]),
      .a_signed_i(a_signed_i), .b_signed_i(1'b0),
      .product_o(digit_product[2])
    );
    npu_matrix_base_mul4 #(
      .A_SIGN_MODE(A_SIGN_MODE), .B_SIGN_MODE(B_SIGN_MODE)
    ) u_ss (
      .a_i(a_i[7:4]), .b_i(b_i[7:4]),
      .a_signed_i(a_signed_i), .b_signed_i(b_signed_i),
      .product_o(digit_product[3])
    );
  endgenerate

  assign term_uu = $signed({8'd0, digit_product[0]});
  assign term_us = $signed({{4{b_effective_signed &&
                                  digit_product[1][7]}},
                             digit_product[1], 4'd0});
  assign term_su = $signed({{4{a_effective_signed &&
                                  digit_product[2][7]}},
                             digit_product[2], 4'd0});
  assign term_ss = $signed({digit_product[3], 8'd0});
  assign product_o = 16'(term_uu + term_us + term_su + term_ss);

endmodule
