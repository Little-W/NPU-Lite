module npu_shared_mac_group (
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

  import npu_engine_pkg::*;

  logic [3:0] base_a [0:15];
  logic [3:0] base_b [0:15];
  logic       base_a_signed [0:15];
  logic       base_b_signed [0:15];
  logic [7:0] base_product [0:15];

  logic [7:0] product_q [0:15];
  logic [1:0] product_dtype_a_q;
  logic [1:0] product_dtype_b_q;
  logic       product_valid_q;

  logic signed [39:0] logical_product_comb [0:15];
  logic signed [39:0] logical_product_q [0:15];
  logic [1:0] logical_dtype_a_q;
  logic [1:0] logical_dtype_b_q;
  logic       logical_valid_q;

  logic       pair_valid_comb;
  logic [4:0] product_count_comb;
  logic [2:0] dot_lane_count_comb;
  logic [63:0] dot_contribution_comb;
  logic [511:0] products_comb;

  function automatic logic pair_supported(
    input logic [1:0] dtype_a,
    input logic [1:0] dtype_b
  );
    return
      (dtype_a == NPU_DTYPE_INT16 && dtype_b == NPU_DTYPE_INT16) ||
      (dtype_a == NPU_DTYPE_INT8 && dtype_b == NPU_DTYPE_INT8) ||
      (dtype_a == NPU_DTYPE_INT4 && dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT8 && dtype_b == NPU_DTYPE_INT4) ||
      (dtype_a == NPU_DTYPE_INT4 && dtype_b == NPU_DTYPE_INT8);
  endfunction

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

  generate
    for (genvar base_index = 0;
         base_index < 16;
         base_index++) begin : g_base_multiplier
      npu_matrix_base_mul4 u_base_mul4 (
        .a_i(base_a[base_index]),
        .b_i(base_b[base_index]),
        .a_signed_i(base_a_signed[base_index]),
        .b_signed_i(base_b_signed[base_index]),
        .product_o(base_product[base_index])
      );
    end
  endgenerate

  /*
   * Sixteen 4x4 multipliers provide one INT16xINT16 product, four
   * INT8xINT8 products, sixteen INT4xINT4 products, or eight products for
   * either mixed INT8/INT4 ordering.
   */
  always_comb begin : configure_multipliers
    integer lane;
    integer a_digit;
    integer b_digit;
    logic [3:0] physical_index;

    for (integer clear_index = 0; clear_index < 16; clear_index++) begin
      base_a[clear_index] = 4'd0;
      base_b[clear_index] = 4'd0;
      base_a_signed[clear_index] = 1'b0;
      base_b_signed[clear_index] = 1'b0;
    end
    physical_index = 4'd0;

    case ({dtype_a_i, dtype_b_i})
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        for (lane = 0; lane < 16; lane++) begin
          base_a[lane] = operand_a_i[lane * 4 +: 4];
          base_b[lane] = operand_b_i[lane * 4 +: 4];
          base_a_signed[lane] = 1'b1;
          base_b_signed[lane] = 1'b1;
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        for (lane = 0; lane < 4; lane++) begin
          for (a_digit = 0; a_digit < 2; a_digit++) begin
            for (b_digit = 0; b_digit < 2; b_digit++) begin
              physical_index =
                4'(lane * 4 + a_digit * 2 + b_digit);
              base_a[physical_index] =
                operand_a_i[lane * 8 + a_digit * 4 +: 4];
              base_b[physical_index] =
                operand_b_i[lane * 8 + b_digit * 4 +: 4];
              base_a_signed[physical_index] = a_digit == 1;
              base_b_signed[physical_index] = b_digit == 1;
            end
          end
        end
      end

      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        for (a_digit = 0; a_digit < 4; a_digit++) begin
          for (b_digit = 0; b_digit < 4; b_digit++) begin
            physical_index = 4'(a_digit * 4 + b_digit);
            base_a[physical_index] =
              operand_a_i[a_digit * 4 +: 4];
            base_b[physical_index] =
              operand_b_i[b_digit * 4 +: 4];
            base_a_signed[physical_index] = a_digit == 3;
            base_b_signed[physical_index] = b_digit == 3;
          end
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4}: begin
        for (lane = 0; lane < 8; lane++) begin
          for (a_digit = 0; a_digit < 2; a_digit++) begin
            physical_index = 4'(lane * 2 + a_digit);
            base_a[physical_index] =
              operand_a_i[lane * 8 + a_digit * 4 +: 4];
            base_b[physical_index] =
              operand_b_i[lane * 4 +: 4];
            base_a_signed[physical_index] = a_digit == 1;
            base_b_signed[physical_index] = 1'b1;
          end
        end
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        for (lane = 0; lane < 8; lane++) begin
          for (b_digit = 0; b_digit < 2; b_digit++) begin
            physical_index = 4'(lane * 2 + b_digit);
            base_a[physical_index] =
              operand_a_i[lane * 4 +: 4];
            base_b[physical_index] =
              operand_b_i[lane * 8 + b_digit * 4 +: 4];
            base_a_signed[physical_index] = 1'b1;
            base_b_signed[physical_index] = b_digit == 1;
          end
        end
      end

      default: begin end
    endcase
  end

  always_comb begin : reassemble_products
    integer lane;
    integer base_index;
    integer a_digit;

    for (lane = 0; lane < 16; lane++)
      logical_product_comb[lane] = 40'sd0;
    base_index = 0;

    case ({product_dtype_a_q, product_dtype_b_q})
      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        for (lane = 0; lane < 16; lane++)
          logical_product_comb[lane] =
            extend_base_product(product_q[lane], 1'b1);
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        for (lane = 0; lane < 4; lane++) begin
          base_index = lane * 4;
          logical_product_comb[lane] =
            (
              shifted_base_product(
                product_q[base_index], 1'b0, 0
              ) +
              shifted_base_product(
                product_q[base_index + 1], 1'b1, 4
              )
            ) +
            (
              shifted_base_product(
                product_q[base_index + 2], 1'b1, 4
              ) +
              shifted_base_product(
                product_q[base_index + 3], 1'b1, 8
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
                product_q[base_index],
                a_digit == 3,
                4 * a_digit
              ) +
              shifted_base_product(
                product_q[base_index + 1],
                a_digit == 3,
                4 * (a_digit + 1)
              )
            ) +
            (
              shifted_base_product(
                product_q[base_index + 2],
                a_digit == 3,
                4 * (a_digit + 2)
              ) +
              shifted_base_product(
                product_q[base_index + 3],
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
              product_q[base_index], 1'b1, 0
            ) +
            shifted_base_product(
              product_q[base_index + 1], 1'b1, 4
            );
        end
      end

      default: begin end
    endcase
  end

  always_comb begin : pack_outputs
    logic signed [63:0] int16_product;
    logic signed [31:0] dot32 [0:1];
    logic signed [15:0] dot16 [0:3];

    pair_valid_comb =
      pair_supported(logical_dtype_a_q, logical_dtype_b_q);
    product_count_comb = 5'd0;
    dot_lane_count_comb = 3'd0;
    dot_contribution_comb = 64'd0;
    products_comb = 512'd0;
    int16_product =
      {{24{logical_product_q[0][39]}}, logical_product_q[0]} +
      {{24{logical_product_q[1][39]}}, logical_product_q[1]} +
      {{24{logical_product_q[2][39]}}, logical_product_q[2]} +
      {{24{logical_product_q[3][39]}}, logical_product_q[3]};
    for (integer lane = 0; lane < 2; lane++)
      dot32[lane] = 32'sd0;
    for (integer lane = 0; lane < 4; lane++)
      dot16[lane] = 16'sd0;

    case ({logical_dtype_a_q, logical_dtype_b_q})
      {NPU_DTYPE_INT16, NPU_DTYPE_INT16}: begin
        product_count_comb = 5'd1;
        dot_lane_count_comb = 3'd1;
        products_comb[31:0] = int16_product[31:0];
        dot_contribution_comb = int16_product;
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT8}: begin
        product_count_comb = 5'd4;
        dot_lane_count_comb = 3'd2;
        for (integer product = 0; product < 4; product++)
          products_comb[product * 32 +: 32] =
            logical_product_q[product][31:0];
        dot32[0] =
          $signed(logical_product_q[0][31:0]) +
          $signed(logical_product_q[1][31:0]);
        dot32[1] =
          $signed(logical_product_q[2][31:0]) +
          $signed(logical_product_q[3][31:0]);
        dot_contribution_comb = {dot32[1], dot32[0]};
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT4}: begin
        product_count_comb = 5'd16;
        dot_lane_count_comb = 3'd4;
        for (integer product = 0; product < 16; product++)
          products_comb[product * 32 +: 32] =
            logical_product_q[product][31:0];
        for (integer lane = 0; lane < 4; lane++) begin
          dot16[lane] =
            $signed(logical_product_q[lane * 4][15:0]) +
            $signed(logical_product_q[lane * 4 + 1][15:0]) +
            $signed(logical_product_q[lane * 4 + 2][15:0]) +
            $signed(logical_product_q[lane * 4 + 3][15:0]);
          dot_contribution_comb[lane * 16 +: 16] = dot16[lane];
        end
      end

      {NPU_DTYPE_INT8, NPU_DTYPE_INT4}: begin
        product_count_comb = 5'd8;
        dot_lane_count_comb = 3'd4;
        for (integer product = 0; product < 8; product++)
          products_comb[product * 32 +: 32] =
            logical_product_q[product][31:0];
        for (integer lane = 0; lane < 4; lane++) begin
          dot16[lane] =
            $signed(logical_product_q[lane * 2][15:0]) +
            $signed(logical_product_q[lane * 2 + 1][15:0]);
          dot_contribution_comb[lane * 16 +: 16] = dot16[lane];
        end
      end

      {NPU_DTYPE_INT4, NPU_DTYPE_INT8}: begin
        product_count_comb = 5'd8;
        dot_lane_count_comb = 3'd2;
        for (integer product = 0; product < 8; product++)
          products_comb[product * 32 +: 32] =
            logical_product_q[product][31:0];
        dot32[0] =
          $signed(logical_product_q[0][31:0]) +
          $signed(logical_product_q[1][31:0]) +
          $signed(logical_product_q[2][31:0]) +
          $signed(logical_product_q[3][31:0]);
        dot32[1] =
          $signed(logical_product_q[4][31:0]) +
          $signed(logical_product_q[5][31:0]) +
          $signed(logical_product_q[6][31:0]) +
          $signed(logical_product_q[7][31:0]);
        dot_contribution_comb = {dot32[1], dot32[0]};
      end

      default: begin end
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      product_valid_q <= 1'b0;
      logical_valid_q <= 1'b0;
      rsp_valid_o <= 1'b0;
      rsp_dtype_a_o <= NPU_DTYPE_INT16;
      rsp_dtype_b_o <= NPU_DTYPE_INT16;
      rsp_pair_valid_o <= 1'b0;
      rsp_product_count_o <= 5'd0;
      rsp_dot_lane_count_o <= 3'd0;
      rsp_dot_contribution_o <= 64'd0;
      rsp_products_o <= 512'd0;
    end else begin
      product_valid_q <= req_valid_i;
      logical_valid_q <= product_valid_q;
      rsp_valid_o <= logical_valid_q;

      if (req_valid_i) begin
        for (integer product = 0; product < 16; product++)
          product_q[product] <= base_product[product];
        product_dtype_a_q <= dtype_a_i;
        product_dtype_b_q <= dtype_b_i;
      end

      if (product_valid_q) begin
        for (integer product = 0; product < 16; product++)
          logical_product_q[product] <=
            logical_product_comb[product];
        logical_dtype_a_q <= product_dtype_a_q;
        logical_dtype_b_q <= product_dtype_b_q;
      end

      if (logical_valid_q) begin
        rsp_dtype_a_o <= logical_dtype_a_q;
        rsp_dtype_b_o <= logical_dtype_b_q;
        rsp_pair_valid_o <= pair_valid_comb;
        rsp_product_count_o <= product_count_comb;
        rsp_dot_lane_count_o <= dot_lane_count_comb;
        rsp_dot_contribution_o <= dot_contribution_comb;
        rsp_products_o <= products_comb;
      end
    end
  end

endmodule
