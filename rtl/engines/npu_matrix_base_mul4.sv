module npu_matrix_base_mul4 (
  input  logic [3:0] a_i,
  input  logic [3:0] b_i,
  input  logic       a_signed_i,
  input  logic       b_signed_i,
  output logic [7:0] product_o
);

  logic signed [4:0] a_ext;
  logic signed [4:0] b_ext;

  always_comb begin
    a_ext = a_signed_i
      ? $signed({a_i[3], a_i})
      : $signed({1'b0, a_i});
    b_ext = b_signed_i
      ? $signed({b_i[3], b_i})
      : $signed({1'b0, b_i});
  end

  assign product_o = 8'(a_ext * b_ext);

endmodule
