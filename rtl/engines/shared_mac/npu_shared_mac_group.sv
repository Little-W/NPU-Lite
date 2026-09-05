module npu_shared_mac_group #(
  parameter int unsigned VECTOR_PRODUCT_LIMIT = 16,
  localparam int unsigned ACTIVE_PRODUCT_W =
    (VECTOR_PRODUCT_LIMIT == 0) ? 32 :
    (VECTOR_PRODUCT_LIMIT > 16) ? 512 :
    VECTOR_PRODUCT_LIMIT * 32
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          req_valid_i,
  input  logic [1:0]    dtype_a_i,
  input  logic [1:0]    dtype_b_i,
  input  logic [63:0]   operand_a_i,
  input  logic [63:0]   operand_b_i,

  output logic          rsp_valid_o,
  output logic [1:0]    rsp_dtype_a_o,
  output logic [1:0]    rsp_dtype_b_o,
  output logic          rsp_pair_valid_o,
  output logic [4:0]    rsp_product_count_o,
  output logic [2:0]    rsp_dot_lane_count_o,
  output logic [63:0]   rsp_dot_contribution_o,
  output logic [511:0]  rsp_products_o
);

  logic         product_valid;
  logic [1:0]   product_dtype_a;
  logic [1:0]   product_dtype_b;
  logic [127:0] base_products;

  logic         logical_valid;
  logic [1:0]   logical_dtype_a;
  logic [1:0]   logical_dtype_b;
  logic [127:0] composed_products;

  logic         pair_valid;
  logic [4:0]   product_count;
  logic [2:0]   dot_lane_count;
  logic [63:0]  dot_contribution;
  logic [ACTIVE_PRODUCT_W-1:0] vector_products;
  logic [511:0] products;

  npu_shared_mac_base_mul_stage u_base_mul_stage (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .req_valid_i(req_valid_i),
    .dtype_a_i(dtype_a_i),
    .dtype_b_i(dtype_b_i),
    .operand_a_i(operand_a_i),
    .operand_b_i(operand_b_i),
    .product_valid_o(product_valid),
    .product_dtype_a_o(product_dtype_a),
    .product_dtype_b_o(product_dtype_b),
    .base_products_o(base_products)
  );

  npu_shared_mac_precision_compose u_precision_compose (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .product_valid_i(product_valid),
    .product_dtype_a_i(product_dtype_a),
    .product_dtype_b_i(product_dtype_b),
    .base_products_i(base_products),
    .logical_valid_o(logical_valid),
    .logical_dtype_a_o(logical_dtype_a),
    .logical_dtype_b_o(logical_dtype_b),
    .base_products_o(composed_products)
  );

  npu_shared_mac_matrix_sum_tree #(
    .VECTOR_PRODUCT_LIMIT(VECTOR_PRODUCT_LIMIT)
  ) u_matrix_sum_tree (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .result_valid_i(logical_valid),
    .dtype_a_i(logical_dtype_a),
    .dtype_b_i(logical_dtype_b),
    .base_products_i(composed_products),
    .dot_lane_count_o(dot_lane_count),
    .dot_contribution_o(dot_contribution),
    .vector_products_comb_o(vector_products)
  );

  npu_shared_mac_vector_product_pack #(
    .VECTOR_PRODUCT_LIMIT(VECTOR_PRODUCT_LIMIT)
  ) u_vector_product_pack (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .result_valid_i(logical_valid),
    .dtype_a_i(logical_dtype_a),
    .dtype_b_i(logical_dtype_b),
    .vector_products_i(vector_products),
    .pair_valid_o(pair_valid),
    .product_count_o(product_count),
    .products_o(products)
  );

  npu_shared_mac_result_register u_result_register (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .result_valid_i(logical_valid),
    .dtype_a_i(logical_dtype_a),
    .dtype_b_i(logical_dtype_b),
    .rsp_valid_o(rsp_valid_o),
    .rsp_dtype_a_o(rsp_dtype_a_o),
    .rsp_dtype_b_o(rsp_dtype_b_o)
  );

  assign rsp_pair_valid_o = pair_valid;
  assign rsp_product_count_o = product_count;
  assign rsp_dot_lane_count_o = dot_lane_count;
  assign rsp_dot_contribution_o = dot_contribution;
  assign rsp_products_o = products;

endmodule
