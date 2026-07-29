module npu_shared_mac_matrix_sum_tree (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic         result_valid_i,
  input  logic [1:0]   dtype_a_i,
  input  logic [1:0]   dtype_b_i,
  input  logic [639:0] logical_products_i,

  output logic [2:0]   dot_lane_count_o,
  output logic [63:0]  dot_contribution_o,
  output logic [31:0]  int16_product_comb_o
);

  import npu_engine_pkg::*;

  logic [2:0]  dot_lane_count_comb;
  logic [63:0] dot_contribution_comb;

  always_comb begin : sum_products
    logic signed [63:0] int16_product;
    logic signed [31:0] dot32 [0:1];
    logic signed [15:0] dot16 [0:3];

    dot_lane_count_comb = 3'd0;
    dot_contribution_comb = 64'd0;
    int16_product =
      {{24{logical_products_i[39]}},
        logical_products_i[0 * 40 +: 40]} +
      {{24{logical_products_i[79]}},
        logical_products_i[1 * 40 +: 40]} +
      {{24{logical_products_i[119]}},
        logical_products_i[2 * 40 +: 40]} +
      {{24{logical_products_i[159]}},
        logical_products_i[3 * 40 +: 40]};
    int16_product_comb_o = int16_product[31:0];
    for (integer lane = 0; lane < 2; lane++)
      dot32[lane] = 32'sd0;
    for (integer lane = 0; lane < 4; lane++)
      dot16[lane] = 16'sd0;

    case ({dtype_a_i, dtype_b_i})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        dot_lane_count_comb = 3'd1;
        dot_contribution_comb = int16_product;
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        dot_lane_count_comb = 3'd2;
        dot32[0] =
          $signed(logical_products_i[0 * 40 +: 32]) +
          $signed(logical_products_i[1 * 40 +: 32]);
        dot32[1] =
          $signed(logical_products_i[2 * 40 +: 32]) +
          $signed(logical_products_i[3 * 40 +: 32]);
        dot_contribution_comb = {dot32[1], dot32[0]};
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        dot_lane_count_comb = 3'd4;
        for (integer lane = 0; lane < 4; lane++) begin
          dot16[lane] =
            $signed(
              logical_products_i[(lane * 4) * 40 +: 16]
            ) +
            $signed(
              logical_products_i[(lane * 4 + 1) * 40 +: 16]
            ) +
            $signed(
              logical_products_i[(lane * 4 + 2) * 40 +: 16]
            ) +
            $signed(
              logical_products_i[(lane * 4 + 3) * 40 +: 16]
            );
          dot_contribution_comb[lane * 16 +: 16] =
            dot16[lane];
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4}: begin
        dot_lane_count_comb = 3'd4;
        for (integer lane = 0; lane < 4; lane++) begin
          dot16[lane] =
            $signed(
              logical_products_i[(lane * 2) * 40 +: 16]
            ) +
            $signed(
              logical_products_i[(lane * 2 + 1) * 40 +: 16]
            );
          dot_contribution_comb[lane * 16 +: 16] =
            dot16[lane];
        end
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        dot_lane_count_comb = 3'd2;
        dot32[0] =
          $signed(logical_products_i[0 * 40 +: 32]) +
          $signed(logical_products_i[1 * 40 +: 32]) +
          $signed(logical_products_i[2 * 40 +: 32]) +
          $signed(logical_products_i[3 * 40 +: 32]);
        dot32[1] =
          $signed(logical_products_i[4 * 40 +: 32]) +
          $signed(logical_products_i[5 * 40 +: 32]) +
          $signed(logical_products_i[6 * 40 +: 32]) +
          $signed(logical_products_i[7 * 40 +: 32]);
        dot_contribution_comb = {dot32[1], dot32[0]};
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      dot_lane_count_o <= 3'd0;
      dot_contribution_o <= 64'd0;
    end else if (result_valid_i) begin
      dot_lane_count_o <= dot_lane_count_comb;
      dot_contribution_o <= dot_contribution_comb;
    end
  end

endmodule
