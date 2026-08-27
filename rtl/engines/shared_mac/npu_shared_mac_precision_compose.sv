module npu_shared_mac_precision_compose (
  input  logic         clk_i,
  input  logic         reset_n,
  input  logic         product_valid_i,
  input  logic [1:0]   product_dtype_a_i,
  input  logic [1:0]   product_dtype_b_i,
  input  logic [63:0]  base_products_i,
  output logic         logical_valid_o,
  output logic [1:0]   logical_dtype_a_o,
  output logic [1:0]   logical_dtype_b_o,
  output logic [127:0] base_products_o
);

  import npu_engine_pkg::*;

  logic signed [31:0] int16_product_comb;
  logic [127:0] composed_products_comb;

  always_comb begin
    logic signed [31:0] term_uu;
    logic signed [31:0] term_us;
    logic signed [31:0] term_su;
    logic signed [31:0] term_ss;

    term_uu = $signed({16'd0, base_products_i[15:0]});
    term_us = $signed({{16{base_products_i[31]}},
                       base_products_i[31:16]}) <<< 8;
    term_su = $signed({{16{base_products_i[47]}},
                       base_products_i[47:32]}) <<< 8;
    term_ss = $signed({{16{base_products_i[63]}},
                       base_products_i[63:48]}) <<< 16;
    int16_product_comb = term_uu + term_us + term_su + term_ss;

    composed_products_comb = '0;
    case ({product_dtype_a_i, product_dtype_b_i})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
        composed_products_comb[31:0] = int16_product_comb;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}:
        for (integer lane = 0; lane < 4; lane++)
          composed_products_comb[lane * 16 +: 16] =
            base_products_i[lane * 16 +: 16];
      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      logical_valid_o <= 1'b0;
    else
      logical_valid_o <= product_valid_i &&
        ((product_dtype_a_i == NPU_DTYPE_INT8 &&
          product_dtype_b_i == NPU_DTYPE_INT8) ||
         (product_dtype_a_i == NPU_DTYPE_INT16 &&
          product_dtype_b_i == NPU_DTYPE_INT16));
  end

  always_ff @(posedge clk_i) begin
    if (product_valid_i) begin
      logical_dtype_a_o <= product_dtype_a_i;
      logical_dtype_b_o <= product_dtype_b_i;
      base_products_o <= composed_products_comb;
    end
  end

endmodule
