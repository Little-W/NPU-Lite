module npu_shared_mac_precision_compose (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          product_valid_i,
  input  logic [1:0]    product_dtype_a_i,
  input  logic [1:0]    product_dtype_b_i,
  input  logic [127:0]  base_products_i,
  output logic          logical_valid_o,
  output logic [1:0]    logical_dtype_a_o,
  output logic [1:0]    logical_dtype_b_o,
  output logic [127:0]  base_products_o
);

  import npu_engine_pkg::*;

  logic signed [15:0] byte_product_comb [0:3];
  logic signed [31:0] int16_product_comb;
  logic [127:0] composed_products_comb;

  always_comb begin : compose_products
    logic signed [15:0] term_uu;
    logic signed [15:0] term_us;
    logic signed [15:0] term_su;
    logic signed [15:0] term_ss;
    logic signed [31:0] word_uu;
    logic signed [31:0] word_us;
    logic signed [31:0] word_su;
    logic signed [31:0] word_ss;

    for (integer product = 0; product < 4; product++) begin
      term_uu = $signed({8'd0,
        base_products_i[(product * 4 + 0) * 8 +: 8]});
      term_us = $signed({
        {4{((product_dtype_a_i == NPU_DTYPE_INT8 || product[0]) &&
             base_products_i[(product * 4 + 1) * 8 + 7])}},
        base_products_i[(product * 4 + 1) * 8 +: 8], 4'd0
      });
      term_su = $signed({
        {4{((product_dtype_a_i == NPU_DTYPE_INT8 || product >= 2) &&
             base_products_i[(product * 4 + 2) * 8 + 7])}},
        base_products_i[(product * 4 + 2) * 8 +: 8], 4'd0
      });
      term_ss = $signed({
        base_products_i[(product * 4 + 3) * 8 +: 8], 8'd0
      });
      byte_product_comb[product] =
        term_uu + term_us + term_su + term_ss;
    end

    word_uu = $signed({16'd0, byte_product_comb[0]});
    word_us = $signed({{8{byte_product_comb[1][15]}},
                       byte_product_comb[1], 8'd0});
    word_su = $signed({{8{byte_product_comb[2][15]}},
                       byte_product_comb[2], 8'd0});
    word_ss = $signed({byte_product_comb[3], 16'd0});
    int16_product_comb = word_uu + word_us + word_su + word_ss;

    composed_products_comb = 128'd0;
    case ({product_dtype_a_i, product_dtype_b_i})
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}:
        composed_products_comb = base_products_i;
      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        for (integer product = 0; product < 4; product++)
          composed_products_comb[product * 16 +: 16] =
            byte_product_comb[product];
      end
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}:
        composed_products_comb[31:0] = int16_product_comb;
      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n)
      logical_valid_o <= 1'b0;
    else
      logical_valid_o <= product_valid_i &&
        ((product_dtype_a_i == NPU_DTYPE_INT4 &&
          product_dtype_b_i == NPU_DTYPE_INT4) ||
         (product_dtype_a_i == NPU_DTYPE_INT8 &&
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
