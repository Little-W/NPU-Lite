module npu_shared_mac_precision_compose (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic         product_valid_i,
  input  logic [1:0]   product_dtype_a_i,
  input  logic [1:0]   product_dtype_b_i,
  input  logic [127:0] base_products_i,

  output logic         logical_valid_o,
  output logic [1:0]   logical_dtype_a_o,
  output logic [1:0]   logical_dtype_b_o,
  output logic [639:0] logical_products_o
);

  import npu_engine_pkg::*;

  logic signed [39:0] logical_product_comb [0:15];

  function automatic logic signed [39:0] extend_base_product(
    input logic [7:0] product,
    input logic product_is_signed
  );
    if (product_is_signed)
      return $signed({{32{product[7]}}, product});
    return $signed({32'd0, product});
  endfunction

  function automatic logic signed [39:0] shifted_base_product(
    input logic [7:0] product,
    input logic product_is_signed,
    input integer shift_bits
  );
    return
      extend_base_product(product, product_is_signed) <<< shift_bits;
  endfunction

  always_comb begin : reassemble_products
    integer lane;
    integer base_index;
    integer a_digit;

    for (lane = 0; lane < 16; lane++)
      logical_product_comb[lane] = 40'sd0;
    base_index = 0;

    case ({product_dtype_a_i, product_dtype_b_i})
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        for (lane = 0; lane < 16; lane++)
          logical_product_comb[lane] =
            extend_base_product(
              base_products_i[lane * 8 +: 8], 1'b1
            );
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        for (lane = 0; lane < 4; lane++) begin
          base_index = lane * 4;
          logical_product_comb[lane] =
            (
              shifted_base_product(
                base_products_i[base_index * 8 +: 8],
                1'b0,
                0
              ) +
              shifted_base_product(
                base_products_i[(base_index + 1) * 8 +: 8],
                1'b1,
                4
              )
            ) +
            (
              shifted_base_product(
                base_products_i[(base_index + 2) * 8 +: 8],
                1'b1,
                4
              ) +
              shifted_base_product(
                base_products_i[(base_index + 3) * 8 +: 8],
                1'b1,
                8
              )
            );
        end
      end

      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        for (a_digit = 0; a_digit < 4; a_digit++) begin
          base_index = a_digit * 4;
          logical_product_comb[a_digit] =
            (
              shifted_base_product(
                base_products_i[base_index * 8 +: 8],
                a_digit == 3,
                4 * a_digit
              ) +
              shifted_base_product(
                base_products_i[(base_index + 1) * 8 +: 8],
                a_digit == 3,
                4 * (a_digit + 1)
              )
            ) +
            (
              shifted_base_product(
                base_products_i[(base_index + 2) * 8 +: 8],
                a_digit == 3,
                4 * (a_digit + 2)
              ) +
              shifted_base_product(
                base_products_i[(base_index + 3) * 8 +: 8],
                1'b1,
                4 * (a_digit + 3)
              )
            );
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        for (lane = 0; lane < 8; lane++) begin
          base_index = lane * 2;
          logical_product_comb[lane] =
            shifted_base_product(
              base_products_i[base_index * 8 +: 8],
              1'b1,
              0
            ) +
            shifted_base_product(
              base_products_i[(base_index + 1) * 8 +: 8],
              1'b1,
              4
            );
        end
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      logical_valid_o <= 1'b0;
    else
      logical_valid_o <= product_valid_i;
  end

  always_ff @(posedge clk_i) begin
    if (product_valid_i) begin
      logical_dtype_a_o <= product_dtype_a_i;
      logical_dtype_b_o <= product_dtype_b_i;
      for (integer product = 0; product < 16; product++)
        logical_products_o[product * 40 +: 40] <=
          logical_product_comb[product];
    end
  end

endmodule
