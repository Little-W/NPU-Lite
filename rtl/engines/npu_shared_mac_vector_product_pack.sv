module npu_shared_mac_vector_product_pack #(
  parameter int unsigned VECTOR_PRODUCT_LIMIT = 16,
  localparam int unsigned ACTIVE_PRODUCT_W =
    (VECTOR_PRODUCT_LIMIT == 0) ? 32 :
    (VECTOR_PRODUCT_LIMIT > 16) ? 512 :
    VECTOR_PRODUCT_LIMIT * 32
) (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic         result_valid_i,
  input  logic [1:0]   dtype_a_i,
  input  logic [1:0]   dtype_b_i,
  input  logic [ACTIVE_PRODUCT_W-1:0] vector_products_i,

  output logic         pair_valid_o,
  output logic [4:0]   product_count_o,
  output logic [511:0] products_o
);

  import npu_engine_pkg::*;

  logic         pair_valid_comb;
  logic [4:0]   product_count_comb;

  always_comb begin : pack_products
    pair_valid_comb = 1'b0;
    product_count_comb = 5'd0;

    case ({dtype_a_i, dtype_b_i})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        pair_valid_comb = 1'b1;
        product_count_comb = 5'd1;
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        pair_valid_comb = 1'b1;
        product_count_comb = 5'd4;
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        pair_valid_comb = 1'b1;
        product_count_comb = 5'd16;
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4},
      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        pair_valid_comb = 1'b1;
        product_count_comb = 5'd8;
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      pair_valid_o <= 1'b0;
      product_count_o <= 5'd0;
    end else if (result_valid_i) begin
      pair_valid_o <= pair_valid_comb;
      product_count_o <= product_count_comb;
    end
  end

  generate
    if (VECTOR_PRODUCT_LIMIT == 0) begin : g_no_vector_products
      wire unused_vector_products = ^vector_products_i;
      assign products_o = 512'd0;
    end else begin : g_vector_products
      logic [ACTIVE_PRODUCT_W-1:0] active_products_q;

      if (ACTIVE_PRODUCT_W == 512) begin : g_full_product_bus
        assign products_o = active_products_q;
      end else begin : g_partial_product_bus
        assign products_o = {
          {(512 - ACTIVE_PRODUCT_W){1'b0}},
          active_products_q
        };
      end

      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n)
          active_products_q <= '0;
        else if (result_valid_i)
          active_products_q <= vector_products_i;
      end
    end
  endgenerate

  initial begin : check_vector_product_limit
    if (VECTOR_PRODUCT_LIMIT > 16)
      $fatal(1, "VECTOR_PRODUCT_LIMIT must not exceed 16");
  end

endmodule
