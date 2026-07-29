module npu_shared_mac_vector_product_pack (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic         result_valid_i,
  input  logic [1:0]   dtype_a_i,
  input  logic [1:0]   dtype_b_i,
  input  logic [639:0] logical_products_i,
  input  logic [31:0]  int16_product_i,

  output logic         pair_valid_o,
  output logic [4:0]   product_count_o,
  output logic [511:0] products_o
);

  import npu_engine_pkg::*;

  logic         pair_valid_comb;
  logic [4:0]   product_count_comb;
  logic [511:0] products_comb;

  function automatic logic pair_supported(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    return
      (dtype_a == NPU_DTYPE_INT16 &&
       dtype_b == NPU_DTYPE_INT16) ||
      (dtype_a == NPU_DTYPE_INT8 &&
       dtype_b == NPU_DTYPE_INT8) ||
      (dtype_a == NPU_DTYPE_INT4 &&
       dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT8 &&
       dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT4 &&
       dtype_b == NPU_DTYPE_INT8);
  endfunction

  always_comb begin : pack_products
    pair_valid_comb = pair_supported(dtype_a_i, dtype_b_i);
    product_count_comb = 5'd0;
    products_comb = 512'd0;

    case ({dtype_a_i, dtype_b_i})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        product_count_comb = 5'd1;
        products_comb[31:0] = int16_product_i;
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        product_count_comb = 5'd4;
        for (integer product = 0; product < 4; product++)
          products_comb[product * 32 +: 32] =
            logical_products_i[product * 40 +: 32];
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        product_count_comb = 5'd16;
        for (integer product = 0; product < 16; product++)
          products_comb[product * 32 +: 32] =
            logical_products_i[product * 40 +: 32];
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        product_count_comb = 5'd8;
        for (integer product = 0; product < 8; product++)
          products_comb[product * 32 +: 32] =
            logical_products_i[product * 40 +: 32];
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      pair_valid_o <= 1'b0;
      product_count_o <= 5'd0;
      products_o <= 512'd0;
    end else if (result_valid_i) begin
      pair_valid_o <= pair_valid_comb;
      product_count_o <= product_count_comb;
      products_o <= products_comb;
    end
  end

endmodule
