`timescale 1ns/1ps

module tb_npu_matrix_base_mul;
  logic [3:0] a4;
  logic [3:0] b4;
  logic       a4_signed;
  logic       b4_signed;
  logic [7:0] product4;

  npu_matrix_base_mul4 u_mul4 (
    .a_i(a4),
    .b_i(b4),
    .a_signed_i(a4_signed),
    .b_signed_i(b4_signed),
    .product_o(product4)
  );


  initial begin
    integer sign_mode;
    integer a_value;
    integer b_value;
    integer interpreted_a;
    integer interpreted_b;
    integer expected;

    a4 = '0;
    b4 = '0;
    a4_signed = 1'b0;
    b4_signed = 1'b0;

    for (sign_mode = 0; sign_mode < 4; sign_mode++) begin
      a4_signed = sign_mode[1];
      b4_signed = sign_mode[0];
      for (a_value = 0; a_value < 16; a_value++) begin
        for (b_value = 0; b_value < 16; b_value++) begin
          a4 = a_value[3:0];
          b4 = b_value[3:0];
          #1;
          interpreted_a = a4_signed && a_value >= 8
            ? a_value - 16 : a_value;
          interpreted_b = b4_signed && b_value >= 8
            ? b_value - 16 : b_value;
          expected = interpreted_a * interpreted_b;
          if (product4 !== expected[7:0])
            $fatal(1,
              "mul4 mode=%0d a=%0d b=%0d got=%0d expected=%0d",
              sign_mode, interpreted_a, interpreted_b,
              $signed(product4), expected);
        end
      end
    end

    $display("tb_npu_matrix_base_mul PASS mul4_cases=%0d",
             4 * 16 * 16);
    $finish;
  end
endmodule
